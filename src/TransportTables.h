#pragma once
// Host-side transport tables (Phase 2, GPU transport for the premixed flame):
// the input to Transport (TransportView.cuh). No CUDA and no OpenSMOKE++ here.
// The fits are OpenSMOKE++'s (TransportPropertiesMap_CHEMKIN, from the
// preprocessor's kinetics.xml), rearranged so that kernels read them coalesced.
// Layout and formulas: docs/flame-transport.md, "GPU transport".
//
// With L = ln T [K] and P_bar = P / 1e5 [Pa]:
//   lambda_k = exp(c0 + c1 L + c2 L^2 + c3 L^3)           W/(m K)
//   1/D_kj   = P_bar / exp(c0 + c1 L + c2 L^2 + c3 L^3)    s/m^2, k != j
//   theta_lj = c0 + c1 T + c2 T^2 + c3 T^3                 for the light species l
// The light species are those with MW <= 5 kg/kmol (OpenSMOKE++'s
// MAX_MW_THERMALDIFFUSION_RATIOS), in mechanism order.

#include <vector>

struct TransportTables {
  int ns = 0;  // number of species

  std::vector<double> MW;          // [ns] kg/kmol
  std::vector<double> lambda_fit;  // [4 ns] coefficient c_m of species k at m*ns + k
  std::vector<double> diff_fit;    // [4 ns ns] c_m of the pair (k, j) at m*ns*ns + k*ns + j;
                                   // symmetric (both halves hold the same numbers), diagonal 0
  std::vector<int> light;          // [nl] species with thermal diffusion ratios, ascending
  std::vector<double> teta_fit;    // [4 nl ns] c_m of (light species l, species j) at
                                   // m*nl*ns + l*ns + j

  int nl() const { return static_cast<int>(light.size()); }
};
