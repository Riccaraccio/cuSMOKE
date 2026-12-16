#pragma once
// Reactor RHS on the GPU from host arrays (for the tests): uploads the states,
// runs batch_rhs (src/Reactor.cuh) and downloads dy. No CUDA types here, so
// host-only tests (.cpp, e.g. the translation unit that includes OpenSMOKE++)
// can call it; implemented in rhs_eval.cu.

#include "Radiation.h"
#include <vector>

struct MechanismView;
struct ThermoView;

// y[n * (ns+1)] state-major (y[s*(ns+1) + k], T last); P, rho, cp [n].
// Returns dy in the same layout. Entries the kernel does not write come back
// as NaN. rho and cp empty: variable rho and cp (batch_rhs with null
// pointers). rad: batch_rhs's radiation (default off). n == 0 returns an
// empty vector without a launch.
std::vector<double> eval_reactor_rhs(const MechanismView& m, const ThermoView& th,
                                     const std::vector<double>& y, const std::vector<double>& P,
                                     const std::vector<double>& rho, const std::vector<double>& cp,
                                     const Radiation& rad = {});
