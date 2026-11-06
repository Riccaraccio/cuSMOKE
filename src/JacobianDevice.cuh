#pragma once
// Analytic Jacobian J = df/dy of the constant-pressure batch-reactor RHS
// (ReactorDevice.cuh) for one state, on the device (M3.4). Host interface:
// Jacobian.cuh. Formulation and derivation: docs/jacobian.md, "Device
// Jacobian".
//
// y = (Y_1 .. Y_ns, T); f_k = MW_k wdot_k / rho, f_T = Q / (rho cp) with rho
// and cp frozen inputs, as in batch_rhs. J is the FixedMW Jacobian: c_k =
// C Y_k / MW_k with the mixture density C = P MW_mix / (R T) and MW_mix held at
// its current value, so dc_k/dY_m = delta_km C / MW_m and dc_k/dT = -c_k / T.
// The rank-one term through MW_mix is dropped. c_tot = P / (R T) does not
// depend on Y, so dM/dc_m = eff_m - 1, the stored efficiency.
//
// Per reaction r, with q = k (fwd - rev), fwd = prod c^nu', rev = prod c^nu'' / Kc:
//   dq/dc_m  = k dfwd/dc_m - (k / Kc) d(prod c^nu'')/dc_m  [+ dk/dM (eff_m - 1) (fwd - rev)]
//   dq/dT|_Y = dk/dT|_{c,M} (fwd - rev) - k rev d ln(1/Kc)/dT
//              - (1/T) (k (n' fwd - n'' rev) + dk/dM M (fwd - rev))
// The last line is the change of every c (and of c_tot, hence M) as -c/T at
// fixed Y: by Euler's theorem sum_m c_m dfwd/dc_m = n' fwd, n' the reaction
// order. Each derivative is scattered as nu_kr dq/d(.) into row k of J, in
// units of wdot (per concentration for species columns); a last pass converts
// to y and builds the T row from the species rows.
//
// J is the derivative of the RHS as it is evaluated, bounds included (Y_k <=
// 1, T in [200, 5000] K): the rates are differentiated at the bounded state,
// and the column of every y_m outside its range is 0, since the RHS then uses
// the bound and does not depend on y_m. Y_k has no lower bound (signed
// concentrations, ReactorDevice.cuh), so a slightly negative species keeps
// its column.
//
// Header-only by project rule: include it from the .cu that defines the kernel.

#include "KineticsDevice.cuh"
#include "MechanismView.cuh"
#include "ReactorDevice.cuh"
#include "ThermoView.cuh"
#include <cstddef>

// --- Layer 1: derivatives of the rate-constant formulas ----------------------

// d ln k / dT of k = exp(lnA + beta ln T - (E/R) / T).
__host__ __device__ inline double arrhenius_dlnk_dT(const double beta, const double EoverR,
                                                    const TemperatureTerms& tt) {
  return (beta + EoverR * tt.invT) * tt.invT;
}

// A falloff blending factor F(Pr, T) and its logarithmic derivatives.
struct BlendingDerivs {
  double F;
  double dlnF_dlnPr;  // at fixed T
  double dlnF_dT;     // at fixed Pr
};

// Troe (troe_F, same branches): log10 F = log10 Fc / (1 + f^2), f = s / (n - 0.14 s),
// s = log10 Pr + C, C and n linear in log10 Fc. With d = n - 0.14 s:
//   df/ds = n / d^2,  df/dn = -s / d^2,  ds/dlog10Fc = -0.67,  dn/dlog10Fc = -1.27.
// dlnF/dlnPr = dlog10F/dlog10Pr. For Pr <= 1e-32 f is fixed (0 in Pr), and
// log10 Fc clamped at -300 does not depend on T.
__host__ __device__ inline BlendingDerivs troe_F_derivs(const double Pr, const TemperatureTerms& tt,
                                                        const double* par) {
  const double alpha = par[0];
  const double e3 = exp(-tt.T / par[1]), e1 = exp(-tt.T / par[2]);
  double Fcent = (1.0 - alpha) * e3 + alpha * e1;
  double dFcent = -(1.0 - alpha) * e3 / par[1] - alpha * e1 / par[2];
  if (par[3] != 0.0) {
    const double e2 = exp(-par[3] * tt.invT);
    Fcent += e2;
    dFcent += par[3] * tt.invT * tt.invT * e2;
  }
  const double ln10 = 2.302585092994045684;
  double logFc = -300.0, dlogFc_dT = 0.0;
  if (Fcent >= 1e-300) {
    logFc = log10(Fcent);
    dlogFc_dT = dFcent / (Fcent * ln10);
  }

  double log10F, dlog10F_dlogPr = 0.0, dlog10F_dlogFc;
  if (Pr > 1e-32) {
    const double n = 0.75 - 1.27 * logFc;
    const double C = -0.40 - 0.67 * logFc;
    const double s = log10(Pr) + C;
    const double d = n - 0.14 * s;
    const double f = s / d;
    const double g = 1.0 / (1.0 + f * f);
    log10F = logFc * g;
    const double dlog10F_df = -2.0 * logFc * f * g * g;
    const double df_ds = n / (d * d), df_dn = -s / (d * d);
    dlog10F_dlogPr = dlog10F_df * df_ds;
    dlog10F_dlogFc = g + dlog10F_df * (-0.67 * df_ds - 1.27 * df_dn);
  } else {
    const double f = 1.0 / 0.14;
    const double g = 1.0 / (1.0 + f * f);
    log10F = logFc * g;
    dlog10F_dlogFc = g;
  }
  return {exp(ln10 * log10F), dlog10F_dlogPr, ln10 * dlog10F_dlogFc * dlogFc_dT};
}

// SRI (sri_F): ln F = ln d + x ln X + e ln T, X = a exp(-b/T) + exp(-T/c),
// x = 1/(1 + lp^2), lp = log10 Pr, dx/dlp = -2 lp x^2. For Pr <= 1e-32 the Pr
// derivative is taken as 0 (it tends to 0; -2 lp x^2 is 0 * inf at Pr = 0).
// Untested, like sri_F: no test mechanism has SRI reactions.
__host__ __device__ inline BlendingDerivs sri_F_derivs(const double Pr, const TemperatureTerms& tt,
                                                       const double* par) {
  const double eb = par[0] * exp(-par[1] * tt.invT), ec = exp(-tt.T / par[2]);
  const double X = eb + ec;
  const double dX_dT = eb * par[1] * tt.invT * tt.invT - ec / par[2];
  const double lp = log10(Pr);
  const double x = 1.0 / (1.0 + lp * lp);
  double F = par[3] * exp(x * log(X));
  if (par[4] != 0.0)
    F *= exp(par[4] * tt.lnT);
  const double ln10 = 2.302585092994045684;
  const double dlnF_dlnPr = (Pr > 1e-32) ? log(X) * (-2.0 * lp * x * x) / ln10 : 0.0;
  return {F, dlnF_dlnPr, x * dX_dT / X + par[4] * tt.invT};
}

// --- Layer 2: one row of a table ---------------------------------------------

// plog_k and d ln k / dT. ln k is linear in ln P between two levels, so its T
// derivative is the same interpolation of the levels' d ln k / dT; a level
// with several Arrhenius sets has d ln k/dT = sum_s k_s dlnk_s/dT / sum_s k_s.
__device__ inline double plog_level_k_dlnk(const MechanismView& m, const int l,
                                           const TemperatureTerms& tt, double& dlnk_dT) {
  double k = 0., dk = 0.;
  for (int s = m.plog_lev_ptr[l]; s < m.plog_lev_ptr[l + 1]; s++) {
    const double ks = forward_rate_constant(m.plog_lnA[s], m.plog_beta[s], m.plog_EoverR[s], tt);
    k += ks;
    dk += ks * arrhenius_dlnk_dT(m.plog_beta[s], m.plog_EoverR[s], tt);
  }
  dlnk_dT = dk / k;
  return k;
}

__device__ inline double plog_k_dlnk(const MechanismView& m, const int i,
                                     const TemperatureTerms& tt, const double lnP,
                                     double& dlnk_dT) {
  const int first = m.plog_ptr[i];
  const int last = m.plog_ptr[i + 1] - 1;
  if (lnP <= m.plog_lnP[first])
    return plog_level_k_dlnk(m, first, tt, dlnk_dT);
  if (lnP >= m.plog_lnP[last])
    return plog_level_k_dlnk(m, last, tt, dlnk_dT);

  int l = first;
  for (int q = first + 1; q < last; q++)
    l += (lnP >= m.plog_lnP[q]);

  double d_lo, d_hi;
  const double k_lo = plog_level_k_dlnk(m, l, tt, d_lo);
  const double k_hi = plog_level_k_dlnk(m, l + 1, tt, d_hi);
  const double w = (lnP - m.plog_lnP[l]) / (m.plog_lnP[l + 1] - m.plog_lnP[l]);
  dlnk_dT = d_lo + (d_hi - d_lo) * w;
  return plog_interp(log(k_lo), log(k_hi), lnP, m.plog_lnP[l], m.plog_lnP[l + 1]);
}

// d/dc_{idx[j]} of conc_product(ptr, idx, nu, r, c): the product over the
// other entries of row r times nu_j c^(nu_j - 1). Each species appears once
// per row. Same order branches as conc_product.
__device__ inline double conc_product_deriv(const int* ptr, const int* idx, const double* nu,
                                            const int r, const int j, const double* c) {
  double prod = 1.;
  for (int i = ptr[r]; i < ptr[r + 1]; i++) {
    const double ci = c[idx[i]];
    const double nu_i = nu[i];
    if (i == j) {
      if (nu_i == 1.0)
        ;
      else if (nu_i == 2.0)
        prod *= 2.0 * ci;
      else if (nu_i == 3.0)
        prod *= 3.0 * ci * ci;
      else
        prod *= nu_i * pow(ci, nu_i - 1.0);  // inf at c = 0 for nu < 1
    } else {
      if (nu_i == 1.0)
        prod *= ci;
      else if (nu_i == 2.0)
        prod *= ci * ci;
      else if (nu_i == 3.0)
        prod *= ci * ci * ci;
      else if (nu_i == 0.5)
        prod *= sqrt(ci);
      else
        prod *= pow(ci, nu_i);
    }
  }
  return prod;
}

// Position of (row, col) in a CSR pattern with sorted columns, or -1.
__device__ inline int pattern_find(const int* ptr, const int* idx, const int row, const int col) {
  int lo = ptr[row], hi = ptr[row + 1] - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    const int v = idx[mid];
    if (v == col)
      return mid;
    if (v < col)
      lo = mid + 1;
    else
      hi = mid - 1;
  }
  return -1;
}

// J(k, col) += nu_kr value for every species k with a nonzero net coefficient
// nu_kr = nu''_kr - nu'_kr in reaction r. A species on both sides with the same
// coefficient (AR in H+O2+AR<=>HO2+AR) is skipped, as in the pattern. Entries
// absent from the pattern are skipped: with jacobian_pattern(Dropped) that drops
// the third-body columns.
__device__ inline void scatter_column(const MechanismView& m, const int r, const int col,
                                      const double value, const int* ptr, const int* idx, double* J,
                                      const std::size_t j_stride) {
  for (int i = m.reac_ptr[r]; i < m.reac_ptr[r + 1]; i++) {
    const int k = m.reac_idx[i];
    double nu = -m.reac_nu[i];
    for (int p = m.prod_ptr[r]; p < m.prod_ptr[r + 1]; p++)
      if (m.prod_idx[p] == k)
        nu += m.prod_nu[p];
    if (nu == 0.0)
      continue;
    const int e = pattern_find(ptr, idx, k, col);
    if (e >= 0)
      J[(std::size_t)e * j_stride] += nu * value;
  }
  for (int p = m.prod_ptr[r]; p < m.prod_ptr[r + 1]; p++) {
    const int k = m.prod_idx[p];
    bool reactant = false;
    for (int i = m.reac_ptr[r]; i < m.reac_ptr[r + 1]; i++)
      reactant |= (m.reac_idx[i] == k);
    if (reactant)
      continue;  // done above with its net coefficient
    const int e = pattern_find(ptr, idx, k, col);
    if (e >= 0)
      J[(std::size_t)e * j_stride] += m.prod_nu[p] * value;
  }
}

// --- Layer 3: one state ------------------------------------------------------

// True when the RHS uses y_m as it is: Y_k <= 1, T in [200, 5000] K (the
// bounds of device_batch_reactor_rhs). Outside, the RHS uses the bound, so it
// does not depend on y_m and column m of J is 0.
__device__ inline bool inside_clamp(const double v, const bool species) {
  return species ? (v <= 1.0) : (v >= 200.0 && v <= 5000.0);
}

// J of one state. y holds (Y_1 .. Y_ns, T) at y[k*y_stride]; P [Pa], rho
// [kg/m^3], cp [J/(kg K)] as in device_batch_reactor_rhs. ptr/idx: the
// pattern of J (jacobian_pattern, CSR over rows f_0 .. f_ns, sorted columns,
// diagonal present), on the device. Entry e of the pattern goes to
// J[e*j_stride]; every entry of the pattern is written. Requires m.ns <= MaxNs.
template <int MaxNs>
__device__ void device_batch_reactor_jacobian(const double* y, const std::size_t y_stride,
                                              const double P, const double rho, const double cp,
                                              const MechanismView& m, const ThermoView& th,
                                              const int* ptr, const int* idx, double* J,
                                              const std::size_t j_stride) {
  // --- A. Per-state setup, as state_formation_rates ---------------------------
  const int ns = m.ns;
  const double T = clmp(y[(std::size_t)ns * y_stride], 200.0, 5000.0);
  const TemperatureTerms tt = temperature_terms(T);
  const double lnP = log(P);
  const double ln_Patm_over_RT = log(101325 / (R_kmol_K * T));

  // c, g/RT, h/RT and the wdot accumulator (wdot enters dQ/dT through cp_k).
  double c[MaxNs], g[MaxNs], h[MaxNs], w[MaxNs];

  double invMWmix = 0.;
  for (int k = 0; k < ns; k++)
    invMWmix += fmin(y[(std::size_t)k * y_stride], 1.0) / th.MW[k];
  const double C = P / (R_kmol_K * T * invMWmix);  // mixture density, dc_k/dY_k = C / MW_k

  double c_tot = 0.;
  for (int k = 0; k < ns; k++) {
    c[k] = C * fmin(y[(std::size_t)k * y_stride], 1.0) / th.MW[k];
    c_tot += c[k];
    const double* a = nasa_coeffs(th, k, T);
    h[k] = h_over_RT(a, T, tt.invT);
    g[k] = h[k] - s_over_R(a, T, tt.lnT);
    w[k] = 0.;
  }

  const int nnz = ptr[ns + 1];
  for (int e = 0; e < nnz; e++)
    J[(std::size_t)e * j_stride] = 0.;

  // --- B. Reactions: J(k, m) = dwdot_k/dc_m, J(k, T) = dwdot_k/dT|_Y -----------
  int itb = 0, ifo = 0, ipl = 0;
  for (int r = 0; r < m.nr; r++) {
    // B1. Rate constant k, dk/dT at fixed c and M, and for the +M families
    // dk/dM, M and the efficiency list.
    double k = forward_rate_constant(m.lnA[r], m.beta[r], m.EoverR[r], tt);
    double dlnk_dT = arrhenius_dlnk_dT(m.beta[r], m.EoverR[r], tt);
    double M = 0., dk_dM = 0.;
    const int* eff_idx = nullptr;
    const double* eff = nullptr;
    int eff_n = 0;

    if (itb < m.ntb && m.tb_rxn[itb] == r) {
      M = efficiency_sum(m.tb_ptr, m.tb_idx, m.tb_eff, itb, c, c_tot);
      dk_dM = k;
      k *= M;
      eff_idx = m.tb_idx + m.tb_ptr[itb];
      eff = m.tb_eff + m.tb_ptr[itb];
      eff_n = m.tb_ptr[itb + 1] - m.tb_ptr[itb];
      itb++;
    } else if (ifo < m.nfo && m.fo_rxn[ifo] == r) {
      const double k0 = k, dlnk0 = dlnk_dT;
      const double kinf =
          forward_rate_constant(m.fo_lnA[ifo], m.fo_beta[ifo], m.fo_EoverR[ifo], tt);
      const double dlnkinf = arrhenius_dlnk_dT(m.fo_beta[ifo], m.fo_EoverR[ifo], tt);
      M = efficiency_sum(m.fo_ptr, m.fo_idx, m.fo_eff, ifo, c, c_tot);
      const double Pr = reduced_pressure(k0, M, kinf);
      const double* par = m.fo_par + 5 * ifo;

      BlendingDerivs F = {1., 0., 0.};  // Lindemann
      if (m.fo_type[ifo] == kFalloffTroe)
        F = troe_F_derivs(Pr, tt, par);
      else if (m.fo_type[ifo] == kFalloffSRI)
        F = sri_F_derivs(Pr, tt, par);

      // ln k = ln kinf + ln Pr - ln(1 + Pr) + ln F, ln Pr = ln k0 + ln M - ln kinf.
      const double dlnk_dlnPr = 1.0 / (1.0 + Pr) + F.dlnF_dlnPr;
      k = falloff_k(kinf, Pr, F.F);
      dk_dM = k0 * F.F / (1.0 + Pr) * dlnk_dlnPr;  // k dlnk/dlnPr / M, without dividing by M
      dlnk_dT = dlnkinf + (dlnk0 - dlnkinf) * dlnk_dlnPr + F.dlnF_dT;
      eff_idx = m.fo_idx + m.fo_ptr[ifo];
      eff = m.fo_eff + m.fo_ptr[ifo];
      eff_n = m.fo_ptr[ifo + 1] - m.fo_ptr[ifo];
      ifo++;
    } else if (ipl < m.nplog && m.plog_rxn[ipl] == r) {
      k = plog_k_dlnk(m, ipl, tt, lnP, dlnk_dT);
      ipl++;
    }

    // B2. fwd, rev = prod c^nu'' / Kc, and d ln(1/Kc)/dT = (dn - dh/RT) / T
    // (d(g/RT)/dT = -(h/RT) / T).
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
      invKc = inv_equilibrium_constant(dg, dn, ln_Patm_over_RT);
      rev = invKc * conc_product(m.prod_ptr, m.prod_idx, m.prod_nu, r, c);
      dlninvKc_dT = (dn - dh) * tt.invT;
    }
    const double D = fwd - rev;
    const double qr = k * D;

    for (int j = m.reac_ptr[r]; j < m.reac_ptr[r + 1]; j++)
      w[m.reac_idx[j]] -= m.reac_nu[j] * qr;
    for (int j = m.prod_ptr[r]; j < m.prod_ptr[r + 1]; j++)
      w[m.prod_idx[j]] += m.prod_nu[j] * qr;

    // B3. Columns. A species in several lists (reactant and product, or in
    // the efficiency list) gets one scatter per list; they add up in J.
    for (int j = m.reac_ptr[r]; j < m.reac_ptr[r + 1]; j++)
      scatter_column(m, r, m.reac_idx[j],
                     k * conc_product_deriv(m.reac_ptr, m.reac_idx, m.reac_nu, r, j, c), ptr, idx,
                     J, j_stride);
    if (m.reversible[r])
      for (int j = m.prod_ptr[r]; j < m.prod_ptr[r + 1]; j++)
        scatter_column(m, r, m.prod_idx[j],
                       -k * invKc * conc_product_deriv(m.prod_ptr, m.prod_idx, m.prod_nu, r, j, c),
                       ptr, idx, J, j_stride);
    for (int j = 0; j < eff_n; j++)
      scatter_column(m, r, eff_idx[j], dk_dM * eff[j] * D, ptr, idx, J, j_stride);

    // T column, at fixed Y: explicit T dependence of k and Kc, then every c
    // and M scaling as 1/T.
    const double dq_dT = k * dlnk_dT * D - k * rev * dlninvKc_dT
                         - tt.invT * (k * (n_fwd * fwd - n_rev * rev) + dk_dM * M * D);
    scatter_column(m, r, ns, dq_dT, ptr, idx, J, j_stride);
  }

  // --- C. To y: species rows, then the T row --------------------------------
  // f_k = MW_k wdot_k / rho: J(k, m) = MW_k / rho dwdot_k/dc_m C / MW_m,
  // J(k, T) = MW_k / rho dwdot_k/dT. f_T = -sum_k H_k wdot_k / (rho cp), H_k = R T h_k:
  // J(T, m) = -sum_k H_k dwdot_k/dy_m / (rho cp), plus at (T, T) -sum_k R cp_k wdot_k / (rho cp).
  // Row k and the T row are sorted and the T row is the union of the species
  // rows, so one forward walk of the T row finds each (T, m).
  const double inv_rho_cp = 1.0 / (rho * cp);
  const int t0 = ptr[ns], t1 = ptr[ns + 1];
  double cp_w = 0.;
  for (int k = 0; k < ns; k++) {
    const double sk = th.MW[k] / rho;
    const double Hk = R_kmol_K * T * h[k];
    int t = t0;
    for (int e = ptr[k]; e < ptr[k + 1]; e++) {
      const int col = idx[e];
      double dw = J[(std::size_t)e * j_stride];
      if (col < ns)
        dw *= C / th.MW[col];
      if (!inside_clamp(y[(std::size_t)col * y_stride], col < ns))
        dw = 0.;
      J[(std::size_t)e * j_stride] = sk * dw;
      while (t < t1 && idx[t] < col)
        t++;
      if (t < t1 && idx[t] == col)
        J[(std::size_t)t * j_stride] -= Hk * dw * inv_rho_cp;
    }
    cp_w += cp_over_R(th, k, tt) * w[k];
  }
  const int eTT = pattern_find(ptr, idx, ns, ns);
  if (inside_clamp(y[(std::size_t)ns * y_stride], false))
    J[(std::size_t)eTT * j_stride] -= R_kmol_K * cp_w * inv_rho_cp;
}
