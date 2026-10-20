#pragma once
// Device evaluation of reaction rate constants (M1.4).
//
// Layer 1: pure formulas, numbers in, one number out, no tables.
// __host__ __device__, so they can be checked on the CPU.
// Layer 2: read one row of a mechanism table (CSR) and reduce it to a number.
// __device__ only: the MechanismView pointers are device memory.
// Formulas follow OpenSMOKE++'s KineticsMap_CHEMKIN (line numbers below refer
// to its .hpp).
#include "ThermoDevice.cuh"
#include "MechanismView.cuh"

__host__ __device__ inline double forward_rate_constant (const double lnA, const double beta,
                                                         const double EoverR, const TemperatureTerms& tt)
{
  return exp(lnA + beta*tt.lnT - EoverR*tt.invT);
}

__host__ __device__ inline double inv_equilibrium_constant (const double delta_g_over_RT, const double delta_n,
                                                            const double ln_Patm_over_RT)
{
  return exp(delta_g_over_RT - delta_n*ln_Patm_over_RT);
}

// --- Falloff (KineticsMap_CHEMKIN.hpp:1430, :1901) -------------------------
// Usage, per falloff reaction:
//   Pr = reduced_pressure(k0, M, kinf);
//   F  = 1 (Lindemann) | troe_F(Pr, tt, par) | sri_F(Pr, tt, par);
//   k  = falloff_k(kinf, Pr, F);
// Pr comes first because F depends on it.

// Pr = k0 M / k_inf   (k0: the reaction's own Arrhenius, k_inf: fo_ Arrhenius)
__host__ __device__ inline double reduced_pressure(const double k0, const double M, const double kinf) {
  return k0 * M / kinf;
}

// k = k_inf Pr/(1+Pr) F. M is already inside Pr: do not multiply by M again.
__host__ __device__ inline double falloff_k(const double kinf, const double Pr, const double F) {
  return kinf * (Pr / (1.0 + Pr)) * F;
}

// Troe blending factor; par = fo_par + 5*i = (alpha, T***, T*, T**, unused).
//   F_cent  = (1-alpha) exp(-T/T***) + alpha exp(-T/T*) [+ exp(-T**/T) if T** != 0]
//   log10 F = log10 F_cent / (1 + (s/(n - 0.14 s))^2),  s = log10 Pr + C
// with n = 0.75 - 1.27 log10 F_cent and C = -0.4 - 0.67 log10 F_cent.
// The T** test reads the table only, so it is warp-uniform in thread-per-state;
// the Pr test depends on the state (rare: only for M ~ 0).
__host__ __device__ inline double troe_F(const double Pr, const TemperatureTerms& tt, const double* par) {
  const double alpha = par[0];
  double Fcent = (1.0 - alpha)*exp(-tt.T/par[1]) + alpha*exp(-tt.T/par[2]);
  if (par[3] != 0.0)
    Fcent += exp(-par[3]*tt.invT);
  // As OpenSMOKE++: clamp log10(F_cent) at -300 instead of taking log10(0).
  const double logFc = (Fcent < 1e-300) ? -300.0 : log10(Fcent);

  double log10F;
  if (Pr > 1e-32) {
    const double n = 0.75 - 1.27*logFc;
    const double C = -0.40 - 0.67*logFc;
    const double s = log10(Pr) + C;
    const double f = s / (n - 0.14*s);
    log10F = logFc / (1.0 + f*f);
  } else {
    // Limit s -> -inf: f -> -1/0.14 (OpenSMOKE++ does the same; avoids log10(0)).
    const double f = 1.0 / 0.14;
    log10F = logFc / (1.0 + f*f);
  }
  const double ln10 = 2.302585092994045684;
  return exp(ln10 * log10F);   // 10^log10F; differs from pow(10, x) by ~1 ulp
}

// SRI blending factor; par = fo_par + 5*i = (a, b, c, d, e).
//   F = d X^x T^e,  X = a exp(-b/T) + exp(-T/c),  x = 1/(1 + (log10 Pr)^2)
// Pr -> 0 gives x -> 0 and F -> d T^e without a NaN, as in OpenSMOKE++.
// Neither test mechanism (H2/CO, CRECK 2003) has SRI reactions: untested.
__host__ __device__ inline double sri_F(const double Pr, const TemperatureTerms& tt, const double* par) {
  const double X  = par[0]*exp(-par[1]*tt.invT) + exp(-tt.T/par[2]);
  const double lp = log10(Pr);
  const double x  = 1.0 / (1.0 + lp*lp);
  double F = par[3] * exp(x*log(X));      // X^x, X > 0
  if (par[4] != 0.0)
    F *= exp(par[4]*tt.lnT);              // T^e without pow (guide ch. 5)
  return F;
}

// --- PLOG (PressureLogarithmicRateExpression.hpp:135) ----------------------
// Interpolation between the two levels that bracket P: linear in ln P of ln k.
// lnk_lo/lnk_hi = ln of each level's summed rate constant. The caller picks
// the interval and handles P outside the table (that level's k, no
// extrapolation), so lnP_hi > lnP_lo here.
__host__ __device__ inline double plog_interp(const double lnk_lo, const double lnk_hi, const double lnP,
                                              const double lnP_lo, const double lnP_hi) {
  return exp(lnk_lo + (lnk_hi - lnk_lo)*(lnP - lnP_lo)/(lnP_hi - lnP_lo));
}

// --- Layer 2: one CSR row of a mechanism table ------------------------------
// The entries of row i are j = ptr[i] .. ptr[i+1]-1; idx[j] is a species
// index, and the value array (nu, eff) holds that species' coefficient. Each
// function reads ONE row, so it loops over a few species, never over reactions.
// The row number is the reaction r for the stoichiometry tables (reac_, prod_),
// and the family index (itb, ifo, ipl: position in tb_rxn, fo_rxn, plog_rxn)
// for the family tables. c and g are the thread's per-state arrays [ns].

// Third-body concentration of family row i (KineticsMap_CHEMKIN.hpp:1793):
//   M = c_tot + sum_j eff[j] c[idx[j]]     (eff is stored as eff - 1)
// Used for third-body reactions (tb_ptr, tb_idx, tb_eff, itb) and for the M of
// falloff reactions (fo_ptr, fo_idx, fo_eff, ifo). An empty row gives c_tot.
__device__ inline double efficiency_sum (const int* ptr, const int* idx, const double* eff,
                                         const int i, const double* c, const double c_tot)
{
  double M = c_tot;
  for (int j=ptr[i]; j<ptr[i+1]; j++) {
    M += eff[j]*c[idx[j]];
  }
  return M;
}

// Product of concentrations of reaction r (StoichiometricMap.hpp:666):
//   prod_j c[idx[j]]^nu[j]
// Reactants (reac_ptr, reac_idx, reac_nu) give the forward product, products
// (prod_*) the reverse one. Orders 1, 2, 3 and 1/2 by multiplication or sqrt,
// as OpenSMOKE++, pow otherwise. The branch reads nu from the table, so it is
// warp-uniform in thread-per-state. An empty row gives 1. A negative c gives
// NaN for sqrt/non-integer pow, as in OpenSMOKE++ (clip Y before, Phase 3).
__device__ inline double conc_product (const int* ptr, const int* idx, const double* nu,
                                       const int r, const double* c)
{
  double prod = 1.;
  for (int j=ptr[r]; j<ptr[r+1]; j++) {
    const double cr = c[idx[j]];
    const double nu_j = nu[j];
    if      (nu_j == 1.0) prod *= cr;
    else if (nu_j == 2.0) prod *= cr*cr;
    else if (nu_j == 3.0) prod *= cr*cr*cr;
    else if (nu_j == 0.5) prod *= sqrt(cr);
    else                  prod *= pow(cr, nu_j);
  }
  return prod;
}

// sum_j nu[j] x[idx[j]] over the row of reaction r. With x = g/RT:
//   delta_g_over_RT = stoich_dot(prod_ptr, prod_idx, prod_nu, r, g)
//                   - stoich_dot(reac_ptr, reac_idx, reac_nu, r, g)
// (products minus reactants), the input of inv_equilibrium_constant.
__device__ inline double stoich_dot (const int* ptr, const int* idx, const double* nu,
                                     const int r, const double* x)
{
  double sum = 0.;
  for (int j=ptr[r]; j<ptr[r+1]; j++)
    sum += nu[j]*x[idx[j]];
  return sum;
}

// sum_j nu[j] over the row of reaction r. Change of moles:
//   delta_n = nu_sum(prod_ptr, prod_nu, r) - nu_sum(reac_ptr, reac_nu, r)
// Independent of the state: could become a host-side table if profiling says so.
__device__ inline double nu_sum (const int* ptr, const double* nu, const int r)
{
  double sum = 0.;
  for (int j=ptr[r]; j<ptr[r+1]; j++)
    sum += nu[j];
  return sum;
}

// Rate constant of PLOG level l: the sum of its Arrhenius sets
// s = plog_lev_ptr[l] .. plog_lev_ptr[l+1]-1 (duplicate PLOG lines at one
// pressure are summed, as in OpenSMOKE++).
__device__ inline double plog_level_k (const MechanismView& m, const int l, const TemperatureTerms& tt)
{
  double k = 0.;
  for (int s=m.plog_lev_ptr[l]; s<m.plog_lev_ptr[l+1]; s++)
    k += forward_rate_constant(m.plog_lnA[s], m.plog_beta[s], m.plog_EoverR[s], tt);
  return k;
}

// Rate constant of PLOG row i (ipl) at lnP = ln(P / Pa), computed once per
// state (PressureLogarithmicRateExpression.hpp:135). Levels first .. last are
// in increasing plog_lnP:
//   lnP <= lnP_first  ->  k of the first level   (no extrapolation)
//   lnP >= lnP_last   ->  k of the last level
//   otherwise         ->  plog_interp between levels l and l+1, lnP_l <= lnP < lnP_l+1
// The interval search counts the interior levels at or below lnP instead of
// breaking out of a loop: every lane runs the same trip count (guide ch. 9).
// Only the end-of-table tests depend on the state.
__device__ inline double plog_k (const MechanismView& m, const int i, const TemperatureTerms& tt,
                                 const double lnP)
{
  const int first = m.plog_ptr[i];
  const int last  = m.plog_ptr[i+1] - 1;
  if (lnP <= m.plog_lnP[first])
    return plog_level_k(m, first, tt);
  if (lnP >= m.plog_lnP[last])
    return plog_level_k(m, last, tt);

  int l = first;
  for (int q=first+1; q<last; q++)
    l += (lnP >= m.plog_lnP[q]);

  return plog_interp(log(plog_level_k(m, l,   tt)), log(plog_level_k(m, l+1, tt)), lnP,
                     m.plog_lnP[l], m.plog_lnP[l+1]);
}
