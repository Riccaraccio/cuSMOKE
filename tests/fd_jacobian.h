#pragma once
// Finite-difference Jacobian of the batch-reactor RHS on the CPU (M3.4), the
// reference for the pattern (test_jacobian_fd) and for the device Jacobian
// (test_jacobian). Includes OpenSMOKE++ through opensmoke_reference.h: include
// it from exactly one host-only .cpp per executable.
//
// Two formulations of f(y), y = (Y_1 .. Y_ns, T), rho and cp frozen inputs:
//   Full     reactor_rhs: c_k = c_tot x_k with x from the normalized Y, as
//            batch_rhs. Its Jacobian has a dense rank-one part through MW_mix.
//   FixedMW  the same with the mixture molecular weight held at its value in
//            the base state: c_k = c_tot MW_mix Y_k / MW_k, c_tot = P / (R T).
//            Its Jacobian has exactly the pattern of jacobian_pattern(Exact).
// docs/jacobian.md, "Formulation". With `variable` (rho and cp of the state
// at each call, reactor_rhs), FixedMW also holds MW_mix in rho = c_tot MW_mix,
// so rho moves with T only, and cp = sum Y_k cp_k / sum Y_k with Y and T: the
// T row gains entries of species that are in no reaction (docs/jacobian.md,
// "Variable rho and cp").
#include "opensmoke_reference.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

enum class Formulation { Full, FixedMW };

// reactor_rhs with MW_mix given. Same clamps. With `variable`, rho and cp are
// ignored: rho = c_tot MW_mix with the given MW_mix, cp = sum_k Y_k cp_k /
// sum_k Y_k of the clamped Y. rad: radiation with x_k = MW_mix Y_k / MW_k,
// or nullptr (off; the GPU's J has no radiation term).
inline void reactor_rhs_fixed_mw(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                                 OpenSMOKE::KineticsMap_CHEMKIN& kin, double P, double rho,
                                 double cp, double MWmix, const double* y, double* dy,
                                 RhsScratch& w, bool variable = false,
                                 CpuRadiation* rad = nullptr) {
  const std::size_t ns = thermo.NumberOfSpecies();
  const double T = std::clamp(y[ns], T_min, T_max);
  thermo.SetTemperature(T);
  thermo.SetPressure(P);
  kin.SetTemperature(T);
  kin.SetPressure(P);
  const double cTot = P / (PhysicalConstants::R_J_kmol * T);
  for (std::size_t k = 0; k < ns; ++k)
    w.c[k] = cTot * MWmix * std::min(y[k], 1.) / thermo.MW(k);
  kin.ReactionRates(w.c.data(), cTot);
  kin.FormationRates(w.wdot.data());
  const double Q = kin.HeatRelease(w.wdot.data());
  if (variable || rad)
    for (std::size_t k = 0; k < ns; ++k)
      w.x[k] = MWmix * std::min(y[k], 1.) / thermo.MW(k);
  if (variable) {
    // x_k = MW_mix Y_k / MW_k, so sum x Cp / sum x MW = sum Y cp_k / sum Y
    // whatever MW_mix is: the sandbox's cp, with the T dependence of cp_k.
    rho = cTot * MWmix;
    cp = thermo.cpMolar_Mixture_From_MoleFractions(w.x.data())
         / thermo.MolecularWeight_From_MoleFractions(w.x.data());
  }
  const double Qrad = rad ? rad->divq(T, P, w.x.data()) : 0.;
  for (std::size_t k = 0; k < ns; ++k)
    dy[k] = thermo.MW(k) * w.wdot[k] / rho;
  dy[ns] = (Q + Qrad) / (rho * cp);
}

// Mixture molecular weight [kg/kmol] of the clamped Y.
inline double mixture_mw(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, const double* y) {
  const std::size_t ns = thermo.NumberOfSpecies();
  double s = 0.;
  for (std::size_t k = 0; k < ns; ++k)
    s += std::min(y[k], 1.) / thermo.MW(k);
  return 1. / s;
}

// Dense J[k*(ns+1) + m] = df_k/dy_m at y. Central differences with step
// h = eps^(1/3) max(|y_m|, floor) (floor 1e-6 for Y, 1 K for T: the rates are
// polynomials of degree <= 2 in each c_m, where both formulas below are exact,
// so a larger step only lowers the roundoff over h); where
// y_m - h < 0 (Y near zero, where the clamp would cut a central difference)
// the second-order forward formula (4 (f(h) - f0) - (f(2h) - f0)) / (2h),
// written with differences so that it is exactly 0 when f does not change
// (-3 f0 + 4 f1 - f2 is not: 3 f0 rounds).
// With scale (rhs_scales below) and noise given, noise[k*(ns+1) + m] receives
// eps (scale_k + max |f_k(stencil) - f_k(y0)|) / h_m: the roundoff of f_k
// over the step. The second term covers states where f_k's gross scale is 0
// at y0 but not at the perturbed points (a species absent at y0, formed by a
// reaction of another absent one).
inline void fd_jacobian(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                        OpenSMOKE::KineticsMap_CHEMKIN& kin, Formulation form, double P, double rho,
                        double cp, const double* y0, std::vector<double>& J,
                        const std::vector<double>* scale = nullptr,
                        std::vector<double>* noise = nullptr, bool variable = false,
                        CpuRadiation* rad = nullptr) {
  const int ns = static_cast<int>(thermo.NumberOfSpecies()), n = ns + 1;
  RhsScratch w(ns);
  const double MWmix = mixture_mw(thermo, y0);
  auto f = [&](const std::vector<double>& y, std::vector<double>& dy) {
    if (form == Formulation::Full)
      reactor_rhs(thermo, kin, P, rho, cp, y.data(), dy.data(), w, variable, rad);
    else
      reactor_rhs_fixed_mw(thermo, kin, P, rho, cp, MWmix, y.data(), dy.data(), w, variable, rad);
  };
  const double h0 = std::cbrt(std::numeric_limits<double>::epsilon());
  std::vector<double> y(y0, y0 + n), f0(n), f1(n), f2(n);
  J.assign(static_cast<std::size_t>(n) * n, 0.);
  if (noise)
    noise->assign(static_cast<std::size_t>(n) * n, 0.);
  const double eps = std::numeric_limits<double>::epsilon();
  f(y, f0);
  for (int m = 0; m < n; ++m) {
    const double h = h0 * std::max(std::abs(y0[m]), m < ns ? 1e-6 : 1.);
    if (y0[m] - h >= 0.) {
      y[m] = y0[m] + h;
      f(y, f1);
      y[m] = y0[m] - h;
      f(y, f2);
      for (int k = 0; k < n; ++k)
        J[k * n + m] = (f1[k] - f2[k]) / (2. * h);
    } else {
      y[m] = y0[m] + h;
      f(y, f1);
      y[m] = y0[m] + 2. * h;
      f(y, f2);
      for (int k = 0; k < n; ++k)
        J[k * n + m] = (4. * (f1[k] - f0[k]) - (f2[k] - f0[k])) / (2. * h);
    }
    if (noise && scale)
      for (int k = 0; k < n; ++k)
        (*noise)[k * n + m] =
            eps * ((*scale)[k] + std::max(std::abs(f1[k] - f0[k]), std::abs(f2[k] - f0[k]))) / h;
    y[m] = y0[m];
  }
}

// Gross scale of every f_k at y (opensmoke_reference.h): the gross rates
// through MW_k / rho for species, Q's scale through 1 / (rho cp) for T. f_k is
// a sum of terms of both signs, so its roundoff is about eps times this.
inline void rhs_scales(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                       OpenSMOKE::KineticsMap_CHEMKIN& kin, const MechanismTables& mt, double P,
                       double rho, double cp, const double* y, std::vector<double>& scale) {
  const int ns = mt.ns;
  Reference ref(ns, mt.nr);
  reference(thermo, kin, y[ns], P, y, ref);
  std::vector<double> wscale;
  wdot_scales(mt, ref, wscale);
  scale.resize(ns + 1);
  for (int k = 0; k < ns; ++k)
    scale[k] = thermo.MW(k) * wscale[k] / rho;
  scale[ns] = heat_release_scale(wscale, ref, y[ns]) / (rho * cp);
}

// Structural probe of the FixedMW f: delta[k*(ns+1) + m] = |change of f_k|
// as y_m moves by a large step (Y_m += max(0.5 Y_m, 1e-3), T += 10 K),
// divided by the gross scale of f_k (opensmoke_reference.h: the gross rates
// through MW_k / rho, or Q's scale through 1 / (rho cp)), the larger of the
// scales before and after the step. A finite difference with a small step
// misses entries below its resolution; this does not. A real dependence gives
// a change far above roundoff; a species with zero net coefficient in several
// reactions (AR in GRI's H+O2+AR<=>HO2+AR and others) moves by roundoff of
// its gross rate, about 1e-16.
inline void dependence_probe(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                             OpenSMOKE::KineticsMap_CHEMKIN& kin, const MechanismTables& mt,
                             double P, double rho, double cp, const double* y0,
                             std::vector<double>& delta) {
  const int ns = static_cast<int>(thermo.NumberOfSpecies()), n = ns + 1;
  auto scales = [&](const std::vector<double>& y, std::vector<double>& scale) {
    rhs_scales(thermo, kin, mt, P, rho, cp, y.data(), scale);
  };

  RhsScratch w(ns);
  const double MWmix = mixture_mw(thermo, y0);
  std::vector<double> y(y0, y0 + n), f0(n), f1(n), s0, s1;
  delta.assign(static_cast<std::size_t>(n) * n, 0.);
  scales(y, s0);
  reactor_rhs_fixed_mw(thermo, kin, P, rho, cp, MWmix, y.data(), f0.data(), w);
  for (int m = 0; m < n; ++m) {
    y[m] = (m < ns) ? y0[m] + std::max(0.5 * y0[m], 1e-3) : y0[m] + 10.;
    scales(y, s1);
    reactor_rhs_fixed_mw(thermo, kin, P, rho, cp, MWmix, y.data(), f1.data(), w);
    for (int k = 0; k < n; ++k) {
      const double d = std::abs(f1[k] - f0[k]), sc = std::max(s0[k], s1[k]);
      delta[k * n + m] = (sc > 0.) ? d / sc : (d > 0. ? 1. : 0.);
    }
    y[m] = y0[m];
  }
}

// Physical states, y[s*(ns+1) + k] with T last, inside the clamp. T 600-2800
// K, P log-uniform 0.1-100 atm. Composition, in turn over s % 2:
//   0: log-uniform over 1e-20..1, every species present, so that every
//      structural entry is generically nonzero;
//   1: like 0 with half the species exactly zero (one-sided differences).
// Normalized to sum 1.
inline std::vector<double> physical_states(int n, int ns, std::vector<double>& P,
                                           std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  std::vector<double> y(static_cast<std::size_t>(n) * (ns + 1));
  const double P_atm = 101325.;
  P.resize(n);
  for (int s = 0; s < n; ++s) {
    double* ys = &y[static_cast<std::size_t>(s) * (ns + 1)];
    P[s] = P_atm * std::pow(10., -1. + 3. * u(rng));
    ys[ns] = 600. + 2200. * u(rng);
    double sum = 0.;
    for (int k = 0; k < ns; ++k) {
      ys[k] = std::pow(10., -20. * u(rng));
      if (s % 2 == 1 && u(rng) < 0.5)
        ys[k] = 0.;
      sum += ys[k];
    }
    if (sum == 0.)
      ys[0] = sum = 1.;
    for (int k = 0; k < ns; ++k)
      ys[k] /= sum;
  }
  return y;
}
