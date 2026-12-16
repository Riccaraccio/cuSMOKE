#pragma once
// Species thermo evaluated on the GPU at a list of temperatures (for the tests).
// No device code here, so host-only tests (.cpp, e.g. the translation unit
// that includes OpenSMOKE++) can call it; implemented in thermo_eval.cu.

#include "ThermoView.cuh"
#include <vector>

// Dimensionless cp/R, h/RT, s/R, g/RT, each [ns * nT], species-major: species
// k at T[i] is at k*nT + i.
struct ThermoResults {
  std::vector<double> cp, h, s, g;
};

// One thread per temperature. Empty T returns empty results without a launch.
ThermoResults eval_thermo(const ThermoView& th, const std::vector<double>& T);
