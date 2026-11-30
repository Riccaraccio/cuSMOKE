#pragma once
// Constant-pressure gas batch reactor on the device (M3.1): the right-hand
// side f(y) of one state, for every Phase 3 integrator (the batch kernel that
// CVODE calls in option A, and the per-state integrator of option C).
//
// The same reactor as Basilisk's gas_batch_nonisothermal_constantpressure
// (basilisk-sandbox src/reactors.h), with these bounds on the inputs:
//   Y_k <- min(Y_k, 1), T <- clamp(T, 200 K, 5000 K)
//   No lower bound on Y_k: the rates use the signed concentrations, so a
//   species an integrator leaves slightly below 0 keeps its consumption terms
//   and decays back towards 0, as it does from above. Clipping at 0 (as
//   Basilisk does) made such a value permanent, paid by the other species of
//   its element (docs/cvode_batch.md, "Direct sparse LU"). A non-integer
//   reaction order of a negative concentration gives NaN (conc_product); the
//   test mechanisms have none on the rate-determining side.
//   wdot_k, Q from state_formation_rates (KineticsDevice.cuh) on those values
//   dY_k/dt = MW_k wdot_k / rho                        [1/s]
//   dT/dt   = Q / (rho cp)                             [K/s]
// rho [kg/m^3] and cp [J/(kg K), mass-based] are inputs, frozen over the
// step as in Basilisk without VARPROP, or, with `variable` (VARPROP, written
// at the user's request 2026-11-30; docs/layout.md, "Variable rho and cp"),
// those of the bounded state at this call:
//   rho = P / (R T sum_k Y_k / MW_k)       (the density of the concentrations)
//   cp  = sum_k Y_k cp_k(T) / sum_k Y_k   (OpenSMOKE++'s, Y not normalized)
// y is the integrator's state and is only read: the clipped values live in a
// local copy.
//
// Header-only by project rule (no separable compilation): include it from the
// .cu that defines the kernel.

#include "KineticsDevice.cuh"
#include "MechanismView.cuh"
#include "Radiation.cuh"
#include "ThermoView.cuh"
#include <cmath>

constexpr double STEFAN_BOLTZMANN = 5.669e-8;

template <typename T>
__host__ __device__ inline double clmp(T v, T min, T max) {
  return (v > max) ? max : ((v < min) ? min : v);
}

// rho and cp of the variable mode at the bounded state (T clamped, Y_k <=
// 1): what device_batch_reactor_rhs uses with `variable`. For the callers
// that evaluate the Jacobian at the state's own rho and cp (option C).
__device__ inline void variable_rho_cp(const double* y, const std::size_t y_stride, const double P,
                                       const ThermoView& th, const int ns, double& rho,
                                       double& cp) {
  const double T = clmp(y[ns * y_stride], 200.0, 5000.0);
  double inv_mw = 0., sum_y = 0., cp_mw = 0.;
  for (int k = 0; k < ns; k++) {
    const double Yk = fmin(y[k * y_stride], 1.0);
    inv_mw += Yk / th.MW[k];
    sum_y += Yk;
    cp_mw += Yk * cp_over_R(nasa_coeffs(th, k, T), T) / th.MW[k];
  }
  rho = P / (R_kmol_K * T * inv_mw);
  cp = R_kmol_K * cp_mw / sum_y;
}

// One state. y holds (Y_1 .. Y_ns, T) at y[k*y_stride]; dy receives
// (dY_1/dt .. dY_ns/dt, dT/dt) at dy[k*dy_stride]. P [Pa]. t is unused (the
// system is autonomous) and kept for the integrators' f(t, y) signature.
// Requires m.ns <= MaxNs: the local copy of Y and state_formation_rates'
// per-thread arrays are sized by MaxNs.
template <int MaxNs>
__device__ void device_batch_reactor_rhs(const double t, const double* y, double* dy,
                                         const double P, const double rho, const double cp,
                                         const MechanismView& m, const ThermoView& th,
                                         const std::size_t y_stride, const std::size_t dy_stride,
                                         const Radiation& rad = {}, const bool variable = false) {
  const int ns = m.ns;
  double T = clmp(y[ns * y_stride], 200.0, 5000.0);

  double Yc[MaxNs];
  for (int k = 0; k < ns; k++)
    Yc[k] = fmin(y[k * y_stride], 1.0);

  const double Q = state_formation_rates<MaxNs>(T, P, Yc, 1, m, th, dy, dy_stride);
  double rho_s = rho, cp_s = cp;
  if (variable)
    variable_rho_cp(y, y_stride, P, th, ns, rho_s, cp_s);

  for (int k = 0; k < ns; k++) {
    dy[k * dy_stride] *= th.MW[k] / rho_s;
  }

  double Qrad = 0.;
  if (rad.enabled == true) {
    const double k = kPlanckMix(T, P, Yc, rad, th);
    Qrad = -4 * STEFAN_BOLTZMANN * k * (pow(T, 4) - pow(rad.T_env, 4));
  }

  dy[ns * dy_stride] = (Q + Qrad) / (rho_s * cp_s);
}
