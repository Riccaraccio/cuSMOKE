#pragma once
// OpenSMOKE++ reference values for one state and the error scales the GPU is
// judged by, shared by the tests that compare against OpenSMOKE++
// (test_kineticsload, test_reactor_rhs). Includes OpenSMOKE++: include it from
// exactly one host-only .cpp per executable (CLAUDE.md).
//
// Errors are measured against the GROSS rates, not the net value. Near
// equilibrium q = forward - backward cancels, and wdot_k and Q are sums of
// terms of both signs, so a net value can be ~0 while each term is large;
// rounding in the terms then shows up as a huge relative error of the net. So:
//   q_r:    |q - q_ref| / (|forward_r| + |backward_r|)
//   wdot_k: |wdot - wdot_ref| / sum_r |nu_kr| (|forward_r| + |backward_r|)
//   Q:      |Q - Q_ref| / sum_k scale(wdot_k) |h_k|
// with the forward/backward rates from OpenSMOKE++.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"

// OpenSMOKE++'s values for one state, plus the gross rates the errors are scaled by.
struct Reference {
  std::vector<double> q, fwd, bwd;  // [nr]
  std::vector<double> wdot, h, c;   // [ns]; h = h_k/RT; c [kmol/m^3]
  std::vector<double> x;            // [ns] mole fractions
  double Q = 0., cTot = 0., MW = 0.;  // MW: mixture [kg/kmol]

  Reference(int ns, int nr) : fwd(nr), bwd(nr), wdot(ns), x(ns) {}
};

// The call sequence of OpenSMOKE++'s reactors: thermo and kinetics maps at T and
// P, concentrations from mole fractions, then rates. Leaves the thermo map at T.
inline void reference(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                      OpenSMOKE::KineticsMap_CHEMKIN& kin, double T, double P, const double* y,
                      Reference& ref) {
  const std::size_t ns = thermo.NumberOfSpecies();
  thermo.SetTemperature(T);
  thermo.SetPressure(P);
  kin.SetTemperature(T);
  kin.SetPressure(P);

  std::vector<double> c(ns);
  thermo.MoleFractions_From_MassFractions(ref.x.data(), ref.MW, y);
  const double cTot = P / (PhysicalConstants::R_J_kmol * T);
  for (std::size_t k = 0; k < ns; ++k)
    c[k] = cTot * ref.x[k];

  kin.ReactionRates(c.data(), cTot);
  ref.q = kin.GiveMeReactionRates();
  kin.GetForwardReactionRates(ref.fwd.data());
  // GetBackwardReactionRates writes the reversible reactions only (and *r = 0):
  // clear the buffer so irreversible reactions read 0.
  std::fill(ref.bwd.begin(), ref.bwd.end(), 0.);
  kin.GetBackwardReactionRates(ref.bwd.data());
  kin.FormationRates(ref.wdot.data());
  ref.Q = kin.HeatRelease(ref.wdot.data());
  ref.h = thermo.Species_H_over_RT();
  ref.c = c;
  ref.cTot = cTot;
}

// Error scale of every wdot_k: its gross production + destruction,
// sum_r |nu_kr| (|forward_r| + |backward_r|) [kmol/m^3/s].
inline void wdot_scales(const MechanismTables& mt, const Reference& ref,
                        std::vector<double>& wscale) {
  wscale.assign(mt.ns, 0.);
  for (int r = 0; r < mt.nr; ++r) {
    const double gross = std::abs(ref.fwd[r]) + std::abs(ref.bwd[r]);
    for (int j = mt.reac_ptr[r]; j < mt.reac_ptr[r + 1]; ++j)
      wscale[mt.reac_idx[j]] += std::abs(mt.reac_nu[j]) * gross;
    for (int j = mt.prod_ptr[r]; j < mt.prod_ptr[r + 1]; ++j)
      wscale[mt.prod_idx[j]] += std::abs(mt.prod_nu[j]) * gross;
  }
}

// Error scale of Q [W/m^3]: sum_k scale(wdot_k) |h_k/RT| R T.
inline double heat_release_scale(const std::vector<double>& wscale, const Reference& ref,
                                 double T) {
  double s = 0.;
  for (std::size_t k = 0; k < wscale.size(); ++k)
    s += wscale[k] * std::abs(ref.h[k]);
  return s * PhysicalConstants::R_J_kmol * T;
}

// |got - want| / scale. A zero scale means every term is zero, so the value
// must be exactly zero too.
inline double scaled_error(double got, double want, double scale) {
  if (scale == 0.)
    return (got == want) ? 0. : std::numeric_limits<double>::infinity();
  return std::abs(got - want) / scale;
}
