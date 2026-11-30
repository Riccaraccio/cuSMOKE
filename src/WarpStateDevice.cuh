#pragma once
// Warp-per-state device functions (M3.6, written at the user's request,
// 2026-11-17): the reactor RHS, its Jacobian and the sparse LU of one state,
// with a group of G lanes of a warp (G = 8, 16 or 32) sharing the work. Used by
// option C (rosw_batch, RoswBatch.cu) and by option A's warp-per-state kernels
// (WarpBatch.cu). The thread-per-state versions are device_batch_reactor_rhs
// (ReactorDevice.cuh), device_batch_reactor_jacobian (JacobianDevice.cuh) and
// assemble_lu / factor_lu / solve_lu (LUFactorDevice.cuh): the same formulas,
// but the loops over species and reactions split across the lanes.
// docs/rosenbrock.md, "Warp-per-state".
//
// Every function here must be called by all G lanes of the group with the same
// arguments (lane aside), and returns with the group synchronized
// (Lanes::sync), so that what one lane wrote is visible to the others. The
// groups of one warp are independent: they may run different states and take
// different branches (independent thread scheduling, sm_70 and later).
//
//   reactions   lane j % G takes reaction order[j] (WarpTables): rate constant, rate of progress
//               q_r (into a per-group buffer), and its scatter into J (global,
//               atomicAdd, through the precomputed map of WarpTables)
//   species     lane k % G takes species k: wdot_k gathered from q through the
//               transposed stoichiometry of WarpTables (no atomics), row k of J
//   LU factor   row by row as factor_lu, in a dense row in shared memory; the
//               updates of one (i, k) across lanes
//   LU solve    column by column; the rows a column reaches across lanes
// Summation orders differ from the thread version, so results agree with it to
// rounding, not bit for bit.
//
// Per-group scratch in shared memory, ns doubles each: c (concentrations), g
// (g/RT), h (h/RT, Jacobian only); ns+1 each: pinv (1/u_ii), row (the row
// being eliminated) and z (the solve's permuted vector). Per-group arrays in
// global memory, contiguous per group (stride 1): q [nr + nch], J [nnz(J)],
// a [nnz(L+U)].
//
// Header-only by project rule: include it from the .cu that defines the kernel.

#include "JacobianDevice.cuh"
#include "KineticsDevice.cuh"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "Radiation.cuh"
#include "ReactorDevice.cuh"
#include "ThermoDevice.cuh"
#include "ThermoView.cuh"
#include "WarpStateTables.cuh"
#include <cstddef>

namespace warp_state {

constexpr int kWarp = 32;  // the CUDA warp size; launchers check warpSize at run time
constexpr unsigned kFull = 0xffffffffu;

// The G lanes that share one state: lane in 0 .. G-1, and the group's mask in
// its warp, for the shuffles and the synchronizations.
template <int G>
struct Lanes {
  static_assert(G == 8 || G == 16 || G == 32, "a state takes 8, 16 or 32 lanes of a warp");
  static constexpr int size = G;
  int lane;
  unsigned mask;

  // Thread tid of a block: groups of G consecutive threads (G divides 32, so a
  // group never straddles two warps).
  __device__ static Lanes of(const int tid) {
    Lanes l;
    l.lane = tid % G;
    if constexpr (G == kWarp)
      l.mask = kFull;
    else
      l.mask = ((1u << G) - 1u) << ((tid % kWarp) - l.lane);
    return l;
  }

  __device__ void sync() const { __syncwarp(mask); }

  // Sum over the G lanes, the same value on every lane: an xor butterfly adds
  // the same two partial sums on both lanes of a pair (a + b == b + a), so
  // every lane holds the bitwise-identical result, and decisions taken on it
  // are uniform across the group.
  __device__ double sum(double v) const {
#pragma unroll
    for (int o = G / 2; o > 0; o >>= 1)
      v += __shfl_xor_sync(mask, v, o, G);
    return v;
  }

  __device__ bool any(const bool b) const { return __any_sync(mask, b); }

  // Lane 0's v, on every lane.
  __device__ int first(const int v) const { return __shfl_sync(mask, v, 0, G); }
};

// --- Per-state setup: c, g/RT (and h/RT) into shared memory -------------------

struct StateTerms {
  double T;
  TemperatureTerms tt;
  double lnP, ln_Patm_over_RT;
  double invMWmix;  // sum_k min(Y_k, 1) / MW_k
  double C;         // P / (R T invMWmix): c_k = C Y_k / MW_k (the rho of the rates)
  double c_tot;     // sum of c_k
};

// As the setup of state_formation_rates (and of device_batch_reactor_jacobian,
// when h is not null): Y_k <- min(Y_k, 1), T clamped. y: (Y_1 .. Y_ns, T),
// stride 1.
template <int G>
__device__ inline StateTerms warp_state_setup(const double* y, const double P,
                                              const MechanismView& m, const ThermoView& th,
                                              double* c, double* g, double* h,
                                              const Lanes<G>& ln) {
  const int ns = m.ns;
  StateTerms st;
  st.T = clmp(y[ns], 200.0, 5000.0);
  st.tt = temperature_terms(st.T);
  st.lnP = log(P);
  st.ln_Patm_over_RT = log(101325 / (R_kmol_K * st.T));

  double part = 0.;
  for (int k = ln.lane; k < ns; k += G)
    part += fmin(y[k], 1.0) / th.MW[k];
  st.invMWmix = ln.sum(part);
  st.C = P / (R_kmol_K * st.T * st.invMWmix);

  part = 0.;
  for (int k = ln.lane; k < ns; k += G) {
    c[k] = st.C * fmin(y[k], 1.0) / th.MW[k];
    part += c[k];
    if (h != nullptr) {
      const double* a = nasa_coeffs(th, k, st.T);
      h[k] = h_over_RT(a, st.T, st.tt.invT);
      g[k] = h[k] - s_over_R(a, st.T, st.tt.lnT);
    } else {
      g[k] = g_over_RT(th, k, st.tt);
    }
  }
  st.c_tot = ln.sum(part);
  ln.sync();
  return st;
}

// wdot of every species from the rates of progress q of every reaction
// (WarpTables::sp_*), in two passes: the lanes sum the chunks of the lists
// into part [nch], then each species adds its chunks (species_wdot). A
// species in hundreds of reactions (H, OH) would otherwise keep one lane busy
// while the others wait. Deterministic: no atomics.
template <int G>
__device__ inline void gather_chunks(const WarpTables& t, const double* q, double* part,
                                     const Lanes<G>& ln) {
  for (int c = ln.lane; c < t.nch; c += G) {
    double s = 0.;
    for (int j = t.ch_beg[c]; j < t.ch_end[c]; j++)
      s += t.sp_nu[j] * q[t.sp_rxn[j]];
    part[c] = s;
  }
  ln.sync();
}

__device__ inline double species_wdot(const WarpTables& t, const int k, const double* part) {
  double w = 0.;
  for (int c = t.ch_ptr[k]; c < t.ch_ptr[k + 1]; c++)
    w += part[c];
  return w;
}

// --- RHS ------------------------------------------------------------------------

// Rate of progress of reaction r, as section B of state_formation_rates.
__device__ inline double rate_of_progress(const MechanismView& m, const int r, const int fam,
                                          const StateTerms& st, const double* c, const double* g) {
  const TemperatureTerms& tt = st.tt;
  double k = forward_rate_constant(m.lnA[r], m.beta[r], m.EoverR[r], tt);
  const int kind = fam >> kFamShift, i = fam & kFamMask;
  if (kind == kFamTb) {
    k *= efficiency_sum(m.tb_ptr, m.tb_idx, m.tb_eff, i, c, st.c_tot);
  } else if (kind == kFamFo) {
    const double kinf = forward_rate_constant(m.fo_lnA[i], m.fo_beta[i], m.fo_EoverR[i], tt);
    const double M = efficiency_sum(m.fo_ptr, m.fo_idx, m.fo_eff, i, c, st.c_tot);
    const double Pr = reduced_pressure(k, M, kinf);
    const double* par = m.fo_par + 5 * i;
    double F = 1.;
    if (m.fo_type[i] == kFalloffTroe)
      F = troe_F(Pr, tt, par);
    else if (m.fo_type[i] == kFalloffSRI)
      F = sri_F(Pr, tt, par);
    k = falloff_k(kinf, Pr, F);
  } else if (kind == kFamPlog) {
    k = plog_k(m, i, tt, st.lnP);
  }

  const double fwd = conc_product(m.reac_ptr, m.reac_idx, m.reac_nu, r, c);
  double rev = 0.;
  if (m.reversible[r]) {
    const double dg = stoich_dot(m.prod_ptr, m.prod_idx, m.prod_nu, r, g)
                      - stoich_dot(m.reac_ptr, m.reac_idx, m.reac_nu, r, g);
    const double dn = nu_sum(m.prod_ptr, m.prod_nu, r) - nu_sum(m.reac_ptr, m.reac_nu, r);
    rev = inv_equilibrium_constant(dg, dn, st.ln_Patm_over_RT)
          * conc_product(m.prod_ptr, m.prod_idx, m.prod_nu, r, c);
  }
  return k * (fwd - rev);
}

// cp = sum_k Y_k cp_k(T) / sum_k Y_k at the bounded state, by a group: the cp of
// variable rho and cp (device_batch_reactor_rhs, variable_rho_cp). Its rho is
// the setup's C = P / (R T sum_k Y_k / MW_k).
template <int G>
__device__ inline double warp_variable_cp(const double* y, const StateTerms& st,
                                          const ThermoView& th, const int ns, const Lanes<G>& ln) {
  double part_cp = 0., part_y = 0.;
  for (int k = ln.lane; k < ns; k += G) {
    const double Yk = fmin(y[k], 1.0);
    part_cp += Yk * cp_over_R(th, k, st.tt) / th.MW[k];
    part_y += Yk;
  }
  const double cp_mw = ln.sum(part_cp);
  const double sum_y = ln.sum(part_y);
  return R_kmol_K * cp_mw / sum_y;
}

// device_batch_reactor_rhs for one state, by a group. y, dy: (Y, T), stride 1;
// they must not alias. q: [nr + nch] per-group scratch (global): the rates of
// progress, then the chunk sums. rad: the optically thin radiation of
// device_batch_reactor_rhs (default off), added by lane 0 after Q with the
// setup's 1/MW_mix (kPlanckMix needs only the 11 radiating species then).
// variable: rho and cp of the state, not the inputs (device_batch_reactor_rhs).
template <int G>
__device__ inline void warp_reactor_rhs(const double* y, double* dy, const double P,
                                        double rho, double cp, const MechanismView& m,
                                        const ThermoView& th, const WarpTables& t, double* c,
                                        double* g, double* q, const Lanes<G>& ln,
                                        const Radiation& rad = {}, const bool variable = false) {
  const int ns = m.ns;
  const StateTerms st = warp_state_setup(y, P, m, th, c, g, nullptr, ln);
  if (variable) {
    rho = st.C;
    cp = warp_variable_cp(y, st, th, ns, ln);
  }

  for (int j = ln.lane; j < m.nr; j += G) {
    const int r = t.order[j];
    q[r] = rate_of_progress(m, r, t.fam[r], st, c, g);
  }
  ln.sync();
  gather_chunks(t, q, q + m.nr, ln);

  double part = 0.;
  for (int k = ln.lane; k < ns; k += G) {
    const double w = species_wdot(t, k, q + m.nr);
    dy[k] = w * (th.MW[k] / rho);
    part -= w * h_over_RT(th, k, st.tt);
  }
  const double Q = ln.sum(part) * R_kmol_K * st.T;
  if (ln.lane == 0) {
    double Qrad = 0.;
    if (rad.enabled) {
      const double k = kPlanckMix(st.T, P, y, st.invMWmix, rad, th);
      Qrad = -4 * STEFAN_BOLTZMANN * k * (pow(st.T, 4) - pow(rad.T_env, 4));
    }
    dy[ns] = (Q + Qrad) / (rho * cp);
  }
  ln.sync();
}

// --- Jacobian -------------------------------------------------------------------

// Section B of device_batch_reactor_jacobian for reaction r: its columns of J
// (atomic adds: other lanes add other reactions into the same entries) and, as
// the return value, its rate of progress q_r. The scatter goes through the
// precomputed map (WarpTables::jr_*, je_*) instead of scatter_column's search
// of the pattern.
__device__ inline double jacobian_reaction(const MechanismView& m, const WarpTables& t, const int r,
                                           const StateTerms& st, const double* c, const double* g,
                                           const double* h, double* J) {
  const TemperatureTerms& tt = st.tt;
  double k = forward_rate_constant(m.lnA[r], m.beta[r], m.EoverR[r], tt);
  double dlnk_dT = arrhenius_dlnk_dT(m.beta[r], m.EoverR[r], tt);
  double M = 0., dk_dM = 0.;
  const double* eff = nullptr;
  int eff_n = 0;

  const int fam = t.fam[r];
  const int kind = fam >> kFamShift, i = fam & kFamMask;
  if (kind == kFamTb) {
    M = efficiency_sum(m.tb_ptr, m.tb_idx, m.tb_eff, i, c, st.c_tot);
    dk_dM = k;
    k *= M;
    eff = m.tb_eff + m.tb_ptr[i];
    eff_n = m.tb_ptr[i + 1] - m.tb_ptr[i];
  } else if (kind == kFamFo) {
    const double k0 = k, dlnk0 = dlnk_dT;
    const double kinf = forward_rate_constant(m.fo_lnA[i], m.fo_beta[i], m.fo_EoverR[i], tt);
    const double dlnkinf = arrhenius_dlnk_dT(m.fo_beta[i], m.fo_EoverR[i], tt);
    M = efficiency_sum(m.fo_ptr, m.fo_idx, m.fo_eff, i, c, st.c_tot);
    const double Pr = reduced_pressure(k0, M, kinf);
    const double* par = m.fo_par + 5 * i;
    BlendingDerivs F = {1., 0., 0.};
    if (m.fo_type[i] == kFalloffTroe)
      F = troe_F_derivs(Pr, tt, par);
    else if (m.fo_type[i] == kFalloffSRI)
      F = sri_F_derivs(Pr, tt, par);
    const double dlnk_dlnPr = 1.0 / (1.0 + Pr) + F.dlnF_dlnPr;
    k = falloff_k(kinf, Pr, F.F);
    dk_dM = k0 * F.F / (1.0 + Pr) * dlnk_dlnPr;
    dlnk_dT = dlnkinf + (dlnk0 - dlnkinf) * dlnk_dlnPr + F.dlnF_dT;
    eff = m.fo_eff + m.fo_ptr[i];
    eff_n = m.fo_ptr[i + 1] - m.fo_ptr[i];
  } else if (kind == kFamPlog) {
    k = plog_k_dlnk(m, i, tt, st.lnP, dlnk_dT);
  }

  const double fwd = conc_product(m.reac_ptr, m.reac_idx, m.reac_nu, r, c);
  const double n_fwd = nu_sum(m.reac_ptr, m.reac_nu, r);
  double invKc = 0., rev = 0., n_rev = 0., dlninvKc_dT = 0.;
  if (m.reversible[r]) {
    const double dg = stoich_dot(m.prod_ptr, m.prod_idx, m.prod_nu, r, g)
                      - stoich_dot(m.reac_ptr, m.reac_idx, m.reac_nu, r, g);
    const double dh = stoich_dot(m.prod_ptr, m.prod_idx, m.prod_nu, r, h)
                      - stoich_dot(m.reac_ptr, m.reac_idx, m.reac_nu, r, h);
    n_rev = nu_sum(m.prod_ptr, m.prod_nu, r);
    const double dn = n_rev - n_fwd;
    invKc = inv_equilibrium_constant(dg, dn, st.ln_Patm_over_RT);
    rev = invKc * conc_product(m.prod_ptr, m.prod_idx, m.prod_nu, r, c);
    dlninvKc_dT = (dn - dh) * tt.invT;
  }
  const double D = fwd - rev;

  // Each column: nu_kr * value into every row k the reaction touches. A
  // species in several lists gets one column per list; they add up in J.
  const int r0 = t.jr_ptr[r], nrows = t.jr_ptr[r + 1] - r0;
  const double* nu = t.jr_nu + r0;
  const int* E = t.je + t.je_ptr[r];
  auto put = [&](const double value) {
    for (int q = 0; q < nrows; q++) {
      const int e = E[q];
      if (e >= 0)
        atomicAdd(&J[e], nu[q] * value);
    }
    E += nrows;
  };
  for (int j = m.reac_ptr[r]; j < m.reac_ptr[r + 1]; j++)
    put(k * conc_product_deriv(m.reac_ptr, m.reac_idx, m.reac_nu, r, j, c));
  if (m.reversible[r])
    for (int j = m.prod_ptr[r]; j < m.prod_ptr[r + 1]; j++)
      put(-k * invKc * conc_product_deriv(m.prod_ptr, m.prod_idx, m.prod_nu, r, j, c));
  for (int j = 0; j < eff_n; j++)
    put(dk_dM * eff[j] * D);
  // T column, at fixed Y (device_batch_reactor_jacobian).
  put(k * dlnk_dT * D - k * rev * dlninvKc_dT
      - tt.invT * (k * (n_fwd * fwd - n_rev * rev) + dk_dM * M * D));
  return k * D;
}

// device_batch_reactor_jacobian for one state, by a group. y stride 1, J stride
// 1 (entry e at J[e]). ptr, idx: the pattern of J. q: [nr + nch] per-group
// scratch, as in warp_reactor_rhs. Like device_batch_reactor_jacobian, J has no
// radiation term. variable: the same formulas at the state's own rho and cp
// (warp_reactor_rhs with variable), without their derivatives: for a
// W-method that costs no steps (docs/jacobian.md, "Variable rho and cp").
template <int G>
__device__ inline void warp_reactor_jacobian(const double* y, const double P, double rho,
                                             double cp, const MechanismView& m,
                                             const ThermoView& th, const WarpTables& t,
                                             const int* ptr, const int* idx, double* J, double* c,
                                             double* g, double* h, double* q, const Lanes<G>& ln,
                                             const bool variable = false) {
  const int ns = m.ns;
  const int nnz = ptr[ns + 1];
  for (int e = ln.lane; e < nnz; e += G)
    J[e] = 0.;
  const StateTerms st = warp_state_setup(y, P, m, th, c, g, h, ln);  // ends with sync
  if (variable) {
    rho = st.C;
    cp = warp_variable_cp(y, st, th, ns, ln);
  }

  for (int j = ln.lane; j < m.nr; j += G) {
    const int r = t.order[j];
    q[r] = jacobian_reaction(m, t, r, st, c, g, h, J);
  }
  ln.sync();

  gather_chunks(t, q, q + m.nr, ln);

  // Section C: species rows to y, and the T row from them, entry by entry
  // (rows differ widely in length) through WarpTables::e_row, e_tpos; atomic
  // on the T row, where several rows add into the same entry.
  const double inv_rho_cp = 1.0 / (rho * cp);
  for (int e = ln.lane; e < ptr[ns]; e += G) {
    const int k = t.e_row[e], col = idx[e];
    double dw = J[e];
    if (col < ns)
      dw *= st.C / th.MW[col];
    if (!inside_clamp(y[col], col < ns))
      dw = 0.;
    J[e] = (th.MW[k] / rho) * dw;
    const int tp = t.e_tpos[e];
    if (tp >= 0)
      atomicAdd(&J[tp], -(R_kmol_K * st.T * h[k]) * dw * inv_rho_cp);
  }
  double part = 0.;
  for (int k = ln.lane; k < ns; k += G)
    part += cp_over_R(th, k, st.tt) * species_wdot(t, k, q + m.nr);
  const double cp_w = ln.sum(part);
  ln.sync();
  if (ln.lane == 0 && inside_clamp(y[ns], false))
    J[pattern_find(ptr, idx, ns, ns)] -= R_kmol_K * cp_w * inv_rho_cp;
  ln.sync();
}

// --- LU ---------------------------------------------------------------------------

// a = I - gamma J in lu order (assemble_lu), by a group. J and a stride 1.
template <int G>
__device__ inline void warp_assemble_lu(const LuScheduleView& lu, const double gamma,
                                        const double* J, double* a, const Lanes<G>& ln) {
  for (int p = ln.lane; p < lu.nnz_lu; p += G)
    a[p] = 0.;
  ln.sync();
  for (int e = ln.lane; e < lu.nnz_a; e += G)
    a[lu.from_a[e]] = -gamma * J[e];
  ln.sync();
  for (int i = ln.lane; i < lu.n; i += G)
    a[lu.diag[i]] += 1.;
  ln.sync();
}

// a = M in lu order, M = I - gamma J already formed in the pattern of J (as
// CVODE forms it), by a group. M and a stride 1.
template <int G>
__device__ inline void warp_scatter_lu(const LuScheduleView& lu, const double* M, double* a,
                                       const Lanes<G>& ln) {
  for (int p = ln.lane; p < lu.nnz_lu; p += G)
    a[p] = 0.;
  ln.sync();
  for (int e = ln.lane; e < lu.nnz_a; e += G)
    a[lu.from_a[e]] = M[e];
  ln.sync();
}

// factor_lu for one state, by a group, on a assembled in lu order (stride 1).
// Returns false (on every lane) if a pivot is zero or not finite.
//
// Row i is eliminated in a dense accumulator in shared memory (row, n
// doubles: column j of row i at row[j]), then written back to a: the updates
// a_ij -= l_ik u_kj become row[j] -= l_ik u_kj, with j from row k's pattern.
// Only the columns of row i's pattern are read or written, so row needs no
// clearing. Each entry gets its updates in factor_lu's order (k increasing).
//
// pinv: n doubles (shared scratch for option C, global for option A, which
// keeps it for the solves), 1/u_ii of every finished row, for the
// eliminations (l_ik = a_ik pinv_k) and the solves. A division costs about ten
// dependent FP64 operations, and every lane of the group would repeat it: one
// per row instead of one per elimination. This differs from factor_lu's
// a_ik / u_kk by rounding.
template <int G>
__device__ inline bool warp_factor_rows(const LuScheduleView& lu, double* a, double* pinv,
                                        double* row, const Lanes<G>& ln) {
  bool ok = true;
  for (int i = 0; i < lu.n; ++i) {
    const int p0 = lu.lu_ptr[i], pd = lu.diag[i], p1 = lu.lu_ptr[i + 1];
    for (int p = p0 + ln.lane; p < p1; p += G)
      row[lu.lu_idx[p]] = a[p];
    ln.sync();
    for (int p = p0; p < pd; ++p) {
      const int k = lu.lu_idx[p];
      const double l = row[k] * pinv[k];
      for (int q = lu.diag[k] + 1 + ln.lane; q < lu.lu_ptr[k + 1]; q += G)
        row[lu.lu_idx[q]] -= l * a[q];
      // Every lane has read row[k]; the updates of k touch columns > k only,
      // and the next eliminations read columns > k: l_ik can replace a_ik.
      ln.sync();
      row[k] = l;
    }
    ln.sync();
    for (int p = p0 + ln.lane; p < p1; p += G)
      a[p] = row[lu.lu_idx[p]];
    const double d = row[i];
    pinv[i] = 1.0 / d;  // every lane writes the same value
    ok &= (d != 0.) && isfinite(d);
    ln.sync();  // every lane has read row before the next row overwrites it
  }
  return ok;
}

// assemble_lu + factor_lu for one state, by a group (option C).
template <int G>
__device__ inline bool warp_factor_lu(const LuScheduleView& lu, const double gamma, const double* J,
                                      double* a, double* pinv, double* row, const Lanes<G>& ln) {
  warp_assemble_lu(lu, gamma, J, a, ln);
  return warp_factor_rows(lu, a, pinv, row, ln);
}

// solve_lu for one state, by a group: x = M^{-1} b (stride 1; x may be b),
// with the factors and pinv of warp_factor_rows. z: n doubles of shared
// scratch. Column-oriented: once z_i is final, the lanes subtract its column
// from the rows it reaches (WarpTables::lc_*, uc_*), each lane a different
// row, so no lane repeats another's arithmetic and no reduction is needed.
// The forward pass does solve_lu's operations in its order; the backward pass
// subtracts in decreasing column order and multiplies by pinv, so it differs
// from solve_lu by rounding.
template <int G>
__device__ inline void warp_solve_lu(const LuScheduleView& lu, const WarpTables& t, const double* a,
                                     const double* pinv, const double* b, double* x, double* z,
                                     const Lanes<G>& ln) {
  const int n = lu.n;
  for (int i = ln.lane; i < n; i += G)
    z[i] = b[lu.perm[i]];
  ln.sync();
  for (int i = 0; i < n; ++i) {  // L z' = P b, unit diagonal
    const double zi = z[i];
    for (int q = t.lc_ptr[i] + ln.lane; q < t.lc_ptr[i + 1]; q += G)
      z[t.lc_row[q]] -= a[t.lc_pos[q]] * zi;
    ln.sync();
  }
  for (int i = n - 1; i >= 0; --i) {  // U z = z'; z_i is final once columns > i are done
    const double zi = z[i] * pinv[i];
    for (int q = t.uc_ptr[i] + ln.lane; q < t.uc_ptr[i + 1]; q += G)
      z[t.uc_row[q]] -= a[t.uc_pos[q]] * zi;
    ln.sync();
  }
  for (int i = ln.lane; i < n; i += G)
    x[lu.perm[i]] = z[i] * pinv[i];
  ln.sync();
}

}  // namespace warp_state
