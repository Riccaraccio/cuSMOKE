#pragma once
// Device formulas of the GPU transport (Phase 2). Included by Transport.cu
// only. docs/flame-transport.md, "GPU transport".
//
// Every path that computes 1/D_kj (the per-state kernel, the per-group matrix)
// goes through inv_diffusivity with explicit __fma_rn / __ddiv_rn, so the
// compiler cannot contract them differently in different kernels: a state's
// diffusion coefficients come out bit for bit the same whichever path computed
// them (Transport.cu, "Bitwise paths").

#include "TransportView.cuh"

namespace transport_device {

// ln T, (ln T)^2, (ln T)^3, with explicit rounding.
struct LogT {
  double L, L2, L3;
};
__device__ inline LogT log_powers(double T) {
  LogT p;
  p.L = log(T);
  p.L2 = __dmul_rn(p.L, p.L);
  p.L3 = __dmul_rn(p.L, p.L2);
  return p;
}

// c0 + c1 x + c2 x2 + c3 x3 for coefficient arrays with stride `stride`
// between c_m and c_{m+1}.
__device__ inline double cubic(const double* __restrict__ c, std::size_t stride, double x,
                               double x2, double x3) {
  return __fma_rn(c[3 * stride], x3, __fma_rn(c[2 * stride], x2, __fma_rn(c[stride], x, c[0])));
}

// 1/D_kj = P_bar / exp(fit(ln T)) [s/m^2]; 0 on the diagonal. (k, j) and
// (j, k) read equal coefficients (the table is symmetric), so either order
// gives the same value.
__device__ inline double inv_diffusivity(const TransportView& tv, int k, int j, const LogT& p,
                                         double P_bar) {
  if (k == j)
    return 0.;
  const std::size_t nn = static_cast<std::size_t>(tv.ns) * tv.ns;
  const double s = cubic(tv.diff_fit + static_cast<std::size_t>(k) * tv.ns + j, nn, p.L, p.L2, p.L3);
  return __ddiv_rn(P_bar, exp(s));
}

// Butterfly sum over the 32 lanes of a full warp: every lane gets the sum, in
// an order fixed by the lane numbering (deterministic).
__device__ inline double warp_sum(double v) {
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// OpenSMOKE++'s shift of the mole fractions in the mixture rule of the
// diffusion coefficients (TransportPropertiesMap_CHEMKIN::threshold_).
constexpr double x_threshold = 1.e-14;

}  // namespace transport_device
