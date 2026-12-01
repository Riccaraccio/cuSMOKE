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
#include "opensmoke/MechanismFromOpenSMOKE.h"
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

// OpenSMOKE++'s values for one state, plus the gross rates the errors are scaled by.
struct Reference {
  std::vector<double> q, fwd, bwd;    // [nr]
  std::vector<double> wdot, h, c;     // [ns]; h = h_k/RT; c [kmol/m^3]
  std::vector<double> x;              // [ns] mole fractions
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

// --- Batch reactor on the CPU (M3.1 reference, M3.2 integration) -------------
// The reactor of ReactorDevice.cuh written out with OpenSMOKE++'s rates:
//   T <- clamp(T, T_min, T_max), Y_k <- min(Y_k, 1)
//   wdot_k, Q from OpenSMOKE++ at the clamped (T, P, Y)
//   dY_k/dt = MW_k wdot_k / rho,  dT/dt = Q / (rho cp)
// with rho and cp frozen inputs, or, with `variable` (the sandbox's VARPROP,
// docs/layout.md, "Variable rho and cp"), those of the clamped state at each
// call, by the sandbox's OpenSMOKE++ calls (basilisk-sandbox src/reactors.h):
//   rho = c_tot MW_mix,  MW_mix = 1 / sum_k Y_k / MW_k
//   cp  = sum_k x_k Cp_k / sum_k x_k MW_k = sum_k Y_k cp_k / sum_k Y_k
// (Y signed, not normalized). With a CpuRadiation (below), dT/dt also has the
// optically thin radiation: (Q + divq_rad) / (rho cp). test_reactor_rhs checks
// the GPU against this function, and make_reference integrates it.
const double T_min = 200., T_max = 5000.;  // clamp of ReactorDevice.cuh

struct RhsScratch {
  std::vector<double> yc, x, c, wdot;
  explicit RhsScratch(int ns) : yc(ns), x(ns), c(ns), wdot(ns) {}
};

// Optically thin radiation on the CPU, by OpenSMOKE++'s own kPlanckMix
// (TransportPropertiesMap_CHEMKIN), as the sandbox computes it (radiation.h,
// opensmoke_optically_thin, added to the energy equation by reactors.h):
//   divq_rad = -4 sigma kP (T^4 - T_env^4)   [W/m^3]
// at the clamped T, with the mole fractions of the bounded Y, sigma the
// sandbox's STEFAN_BOLTZMANN. The GPU's kPlanckMix (src/Radiation.cuh) is a
// port of the same function; test_reactor_rhs compares the two. One per
// thread: the map keeps state.
struct CpuRadiation {
  static constexpr double sigma = 5.669e-8;  // W/(m^2 K^4), basilisk-sandbox radiation.h
  std::unique_ptr<OpenSMOKE::TransportPropertiesMap_CHEMKIN> transport;
  double T_env = 300.;  // K

  CpuRadiation(boost::property_tree::ptree& ptree, double T_env_K)
      : transport(new OpenSMOKE::TransportPropertiesMap_CHEMKIN(ptree)), T_env(T_env_K) {}

  // divq_rad at T [K], P [Pa] and mole fractions x.
  double divq(double T, double P, const double* x) {
    transport->SetTemperature(T);
    transport->SetPressure(P);
    const double kP = transport->kPlanckMix(x);
    return -4. * sigma * kP * (std::pow(T, 4.) - std::pow(T_env, 4.));
  }
};

// y and dy: (Y_1 .. Y_ns, T), contiguous. y is only read. With `variable`,
// rho and cp are ignored. rad: radiation, or nullptr (off).
inline void reactor_rhs(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                        OpenSMOKE::KineticsMap_CHEMKIN& kin, double P, double rho, double cp,
                        const double* y, double* dy, RhsScratch& w, bool variable = false,
                        CpuRadiation* rad = nullptr) {
  const std::size_t ns = thermo.NumberOfSpecies();
  const double T = std::clamp(y[ns], T_min, T_max);
  for (std::size_t k = 0; k < ns; ++k)
    w.yc[k] = std::min(y[k], 1.);  // no lower bound, as ReactorDevice.cuh

  // The call sequence of reference() above.
  thermo.SetTemperature(T);
  thermo.SetPressure(P);
  kin.SetTemperature(T);
  kin.SetPressure(P);
  double MW = 0.;
  thermo.MoleFractions_From_MassFractions(w.x.data(), MW, w.yc.data());
  const double cTot = P / (PhysicalConstants::R_J_kmol * T);
  for (std::size_t k = 0; k < ns; ++k)
    w.c[k] = cTot * w.x[k];
  kin.ReactionRates(w.c.data(), cTot);
  kin.FormationRates(w.wdot.data());
  const double Q = kin.HeatRelease(w.wdot.data());
  if (variable) {
    rho = cTot * MW;
    cp = thermo.cpMolar_Mixture_From_MoleFractions(w.x.data())
         / thermo.MolecularWeight_From_MoleFractions(w.x.data());
  }

  const double Qrad = rad ? rad->divq(T, P, w.x.data()) : 0.;

  for (std::size_t k = 0; k < ns; ++k)
    dy[k] = thermo.MW(k) * w.wdot[k] / rho;
  dy[ns] = (Q + Qrad) / (rho * cp);
}

// Mixture density [kg/m^3] and mass-based cp [J/(kg K)] at (T, P, Y). Y must
// be non-negative with a positive sum; it need not sum to 1 (the mole
// fractions are normalized). Leaves the thermo map at T and P.
inline void mixture_rho_cp(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, double T, double P,
                           const double* Y, double& rho, double& cp) {
  const std::size_t ns = thermo.NumberOfSpecies();
  std::vector<double> x(ns);
  double MW = 0.;
  thermo.SetTemperature(T);
  thermo.SetPressure(P);
  thermo.MoleFractions_From_MassFractions(x.data(), MW, Y);
  rho = P * MW / (PhysicalConstants::R_J_kmol * T);
  cp = thermo.cpMolar_Mixture_From_MoleFractions(x.data()) / MW;
}

// |got - want| / scale. A zero scale means every term is zero, so the value
// must be exactly zero too.
inline double scaled_error(double got, double want, double scale) {
  if (scale == 0.)
    return (got == want) ? 0. : std::numeric_limits<double>::infinity();
  return std::abs(got - want) / scale;
}
