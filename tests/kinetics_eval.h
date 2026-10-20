#pragma once
// Batched kinetics on the GPU from host arrays (M1.4-M1.5 tests): uploads the
// states into a BatchState, runs formation_rates with a q_out buffer and
// downloads everything. No CUDA types here, so host-only tests (.cpp, e.g. the
// translation unit that includes OpenSMOKE++) can call it; implemented in
// kinetics_eval.cu.

#include <vector>

struct MechanismView;
struct ThermoView;

// All arrays state-major (AoS), as the callers' code expects.
struct KineticsResults {
  std::vector<double> q;     // [n * nr]  rate of progress, q[s*nr + r]  [kmol/m^3/s]
  std::vector<double> wdot;  // [n * ns]  formation rates, wdot[s*ns + k]  [kmol/m^3/s]
  std::vector<double> Q;     // [n]       heat release [W/m^3]
};

// T[n] [K], P[n] [Pa], Y[n * ns] with Y[s*ns + k]. n == 0 returns empty results
// without a launch.
KineticsResults eval_kinetics(const MechanismView& m, const ThermoView& th,
                              const std::vector<double>& T, const std::vector<double>& P,
                              const std::vector<double>& Y);
