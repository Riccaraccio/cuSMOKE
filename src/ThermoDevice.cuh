#pragma once
// Device evaluation of species thermodynamics from NASA-7 polynomials (M1.3).
// Design notes: docs/layout.md, "Device evaluation".
//
// Header-only by project rule (no separable compilation): include it from the
// .cu that defines the kernel, never from a host-only .cpp (ThermoView.cuh is
// also compiled by the host compiler, which does not know __device__).
//
// Usage, once per state, then per species:
//   const double invT = 1.0 / T, lnT = log(T);      // per state, before the species loop
//   for (int k = 0; k < th.ns; ++k) {
//     const double* a = nasa_coeffs(th, k, T);      // per species: pick the range
//     ... cp_over_R(a, T), h_over_RT(a, T, invT), s_over_R(a, T, lnT) ...
//   }
// The functions are stateless: no caching, the caller reuses what it computed.
// Horner form; the constant factors of h and s are multiplications (a3/3 would
// compile to an FP64 division per call). Agrees with OpenSMOKE++'s
// explicit-power evaluation to a few ulp.
//
// Two layers. The functions below take raw coefficients (work on the host too,
// no view needed). At the end, a convenience layer takes (view, k, terms):
//   const TemperatureTerms tt = temperature_terms(T);   // per state
//   ... cp_over_R(th, k, tt), h_over_RT(th, k, tt) ...  // per species
// Same per-state cost; each call selects the range again, so when one species
// needs several properties, call nasa_coeffs once and use the raw layer.
#include "ThermoView.cuh"

#include <cmath>

// The 7 NASA coefficients a1..a7 of species k valid at temperature T: the high
// set when T > T_mid[k] (strictly, as OpenSMOKE++), the low set otherwise.
// Selects an address, not a code path, so lanes of a warp on both sides of
// T_mid do not diverge. The only place that knows the table layout.
__device__ inline const double* nasa_coeffs(const ThermoView& th, int k, double T) {
  return (T > th.T_mid[k] ? th.nasa_high : th.nasa_low) + 7 * k;
}

// cp/R = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4   (a: from nasa_coeffs)
__host__ __device__ inline double cp_over_R(const double* a, const double T) {
  return a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])));
}

// h/RT = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T   (invT = 1/T, per state)
__host__ __device__ inline double h_over_RT(const double* a, const double T, const double invT) {
  return a[0] + T * (a[1] / 2 + T * (a[2] * (1.0 / 3.0) + T * (a[3] / 4 + T * a[4] * (1.0 / 5.0))))
         + a[5] * invT;
}

// s/R = a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7   (lnT = log(T), per state)
// Standard-state entropy at 1 atm; the pressure term is the caller's.
__host__ __device__ inline double s_over_R(const double* a, const double T, const double lnT) {
  return a[0] * lnT + T * (a[1] + T * (a[2] / 2 + T * (a[3] * (1.0 / 3.0) + T * a[4] / 4))) + a[6];
}

// g/RT = h/RT - s/R (standard state). Evaluates both polynomials: when a kernel
// also needs h and s, subtract those instead of calling this.
__host__ __device__ inline double g_over_RT(const double* a, const double T, const double invT,
                                            const double lnT) {
  return h_over_RT(a, T, invT) - s_over_R(a, T, lnT);
}

// --- Convenience layer: species k of a view --------------------------------

// The per-state terms the polynomials need: one division and one log, computed
// once per state and shared by all species.
struct TemperatureTerms {
  double T, invT, lnT;
};

__host__ __device__ inline TemperatureTerms temperature_terms(double T) {
  return {T, 1.0 / T, log(T)};
}

// Species k of th at tt.T. Each call repeats nasa_coeffs (a cached load of
// T_mid[k] and a compare).
__device__ inline double cp_over_R(const ThermoView& th, int k, const TemperatureTerms& tt) {
  return cp_over_R(nasa_coeffs(th, k, tt.T), tt.T);
}

__device__ inline double h_over_RT(const ThermoView& th, int k, const TemperatureTerms& tt) {
  return h_over_RT(nasa_coeffs(th, k, tt.T), tt.T, tt.invT);
}

__device__ inline double s_over_R(const ThermoView& th, int k, const TemperatureTerms& tt) {
  return s_over_R(nasa_coeffs(th, k, tt.T), tt.T, tt.lnT);
}

__device__ inline double g_over_RT(const ThermoView& th, int k, const TemperatureTerms& tt) {
  return g_over_RT(nasa_coeffs(th, k, tt.T), tt.T, tt.invT, tt.lnT);
}
