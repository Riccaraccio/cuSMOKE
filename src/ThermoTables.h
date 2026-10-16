#pragma once
// Host-side species thermodynamic tables (M1.3): the input to Thermo
// (ThermoView.cuh). No CUDA and no OpenSMOKE++ here, so host-only code
// (adapters, a C API) can build them. Layout: docs/layout.md.
//
// NASA-7 polynomials, raw coefficients a1..a7 per species and temperature range:
//   cp/R = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4
//   h/RT = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T
//   s/R  = a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7
// The high-temperature set applies when T > T_mid (strictly, as OpenSMOKE++
// does), the low-temperature set otherwise. Outside [T_low, T_high] the
// polynomials are extrapolated, not clamped (as OpenSMOKE++ does).

#include <vector>

struct ThermoTables {
  int ns = 0;   // number of species

  std::vector<double> nasa_low;   // [7 * ns] a1..a7 of species k at 7*k .. 7*k+6, T <= T_mid
  std::vector<double> nasa_high;  // [7 * ns] same layout, T > T_mid
  std::vector<double> T_low;      // [ns] K, lower validity limit (informative only)
  std::vector<double> T_mid;      // [ns] K, switch between the two sets
  std::vector<double> T_high;     // [ns] K, upper validity limit (informative only)
  std::vector<double> MW;         // [ns] kg/kmol
};
