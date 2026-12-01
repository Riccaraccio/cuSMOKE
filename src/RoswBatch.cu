// M3.6, option C: a Rosenbrock-W integrator per state on the GPU (RoswBatch.h).
//
// The port of tests/rosw_method.h (rosw_integrate), thread-per-state; the
// test compares this function with it state by state (docs/rosenbrock.md,
// "GPU test"). Per-state scratch: J and the LU factors a in global memory,
// entry-major (entry p of state s at p*n + s); the vectors of length ns+1
// (f0, rhs, y_new, err, u, z) are local arrays of the thread.
//
// Each call of the CPU method has a device function that works on one state
// through pointers and strides:
//   p.rhs       device_batch_reactor_rhs       ReactorDevice.cuh
//   p.jacobian  device_batch_reactor_jacobian  JacobianDevice.cuh
//   p.factor    assemble_lu + factor_lu        LUFactorDevice.cuh
//   p.solve     solve_lu                       LUFactorDevice.cuh
// The first two are templates on MaxNs: dispatch on m.ns as Reactor.cu does.
#include "RoswBatch.h"
#include "JacobianDevice.cuh"
#include "JacobianPattern.h"
#include "LUFactorDevice.cuh"
#include "LaunchConfig.cuh"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "ReactorDevice.cuh"
#include "WarpStateDevice.cuh"
#include "WarpStateTables.cuh"
#include "ThermoDevice.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

__device__ inline bool factor_device(const double* J, double g, const LuScheduleView lu,
                                     const std::size_t j_stride, const std::size_t a_stride,
                                     double* __restrict__ a) {
  assemble_lu(lu, g, J, j_stride, a, a_stride);
  bool factored = factor_lu(lu, a, a_stride);
  for (int i = 0; i < lu.nnz_lu; ++i)
    factored &= std::isfinite(a[i * a_stride]);

  return factored;
}

__device__ inline double rosw_norm_device(int size, const double* v, const double* y,
                                          const double* y2, const RoswBatchOptions& o) {
  double s = 0;
  for (int j = 0; j < size; ++j) {
    const double w = ((j < size - 1) ? o.atol_Y : o.atol_T)
                     + o.rtol * std::fmax(std::fabs(y[j]), std::fabs(y2[j]));
    s += (v[j] / w) * (v[j] / w);
  }
  return std::sqrt(s / size);
}

__device__ inline double rosw_initial_step_device(int size, const double* y, const double* f0,
                                                  double span, const RoswBatchOptions& o) {
  const double d0 = rosw_norm_device(size, y, y, y, o), d1 = rosw_norm_device(size, f0, y, y, o);
  if (!(d1 > 0.) || !std::isfinite(d1))
    return span;
  if (d0 < 1e-5)
    return std::fmin(span, 1e-6);
  return std::fmin(span, 0.01 * d0 / d1);
}

// Launch shape of the warp kernel (default since 2026-11-20, A30 job 662801,
// docs/profiling.md, "Option C launch shape on the A30"): one-warp blocks,
// and __launch_bounds__ asking for 16 of them per SM, which caps the kernel
// at 128 registers (65,536 / (16 * 32)). The bound is a compiler hint, not a
// device limit; the grid still comes from the occupancy API (warp_launch).
// The former default: -DROSW_WARPS_PER_BLOCK=4 -DROSW_MIN_BLOCKS_PER_SM=0.
#ifndef ROSW_WARPS_PER_BLOCK
#define ROSW_WARPS_PER_BLOCK 1  // warp-per-state: warps of a block, fewer if shared memory is short
#endif
#ifndef ROSW_MIN_BLOCKS_PER_SM
#define ROSW_MIN_BLOCKS_PER_SM 16  // 0: no register cap
#endif
#if ROSW_MIN_BLOCKS_PER_SM > 0
#define ROSW_WARP_LAUNCH_BOUNDS \
  __launch_bounds__(ROSW_WARPS_PER_BLOCK * 32, ROSW_MIN_BLOCKS_PER_SM)
#else
#define ROSW_WARP_LAUNCH_BOUNDS
#endif

// Backoff of Jacobian reuse after a failed reuse, in accepted steps: the
// values of ros34pw2::BACKOFF_FIRST and BACKOFF_MAX in tests/rosw_method.h.
constexpr int ROSW_BACKOFF_FIRST = 8, ROSW_BACKOFF_MAX = 512;

struct RoswBatchDeviceStats {
  int status;
  int steps;
  int rejected;
  int jacobians;
};

namespace ros34pw2_device {
__constant__ double GAMMA = 0.43586652150845900;
__constant__ double a[16] = {0.,
                             0.,
                             0.,
                             0.,
                             2.0,
                             0.,
                             0.,
                             0.,
                             1.41921731745576518,
                             -0.259232211672969781,
                             0.,
                             0.,
                             4.18476048231916131,
                             -0.285192017355495986,
                             2.29428036027904225,
                             0.};

// c = diag(1/gamma) - Gamma^-1, strictly lower part.
__constant__ double c[16] = {0.,
                             0.,
                             0.,
                             0.,
                             -4.58856072055808362,
                             0.,
                             0.,
                             0.,
                             -4.18476048231916131,
                             0.285192017355495986,
                             0.,
                             0.,
                             -6.36817920012835970,
                             -6.79562094446683673,
                             2.87009860433105501,
                             0.};
// clang-format on

// m = b^T Gamma^-1: y_new = y + sum_k m_k u_k. Stiffly accurate: m is row 4
// of a with a 1 for u_4, so y_new = Y_4 + u_4.
__constant__ double m[4] = {4.18476048231916131, -0.285192017355495986, 2.29428036027904225, 1.0};

// e = m - m_hat (m_hat = b_hat^T Gamma^-1): err = sum_k e_k u_k.
__constant__ double e[4] = {0.27774994764797034, -1.4032398951759986, 1.7726301276675511, 0.5};

// Step-size control: h_new = h * clamp(SAFETY * E^(-1/3), FAC_MIN, FAC_MAX),
// 1/3 = 1/(embedded order + 1). No growth on the step after a rejection.
// FAC_FAIL shrinks h after a failed factor() or a non-finite value.
__constant__ double SAFETY = 0.9, FAC_MIN = 0.2, FAC_MAX = 5., FAC_FAIL = 0.25;
}  // namespace ros34pw2_device

template <int MaxNs>
__device__ int rosw_step_device(MechanismView m, ThermoView th, LuScheduleView lu,
                                double* __restrict__ a, const double P, const double rho,
                                const double cp, const bool variable, const Radiation& rad,
                                const int n, const int nstates, const double* f0,
                                double* rhs, double* u, const std::size_t us, double t,
                                const double* y, double h, double* y_new, double* err) {
  namespace rw = ros34pw2_device;
  double z[MaxNs + 1];
  for (int i = 0; i < 4; ++i) {
    const double* f = (i == 0) ? f0 : rhs;
    if (i > 0) {
      for (int j = 0; j < n; ++j) {
        double Yj = y[j];
        for (int k = 0; k < i; ++k)
          Yj += rw::a[i * 4 + k] * u[(k * n + j) * us];
        y_new[j] = Yj;
      }
      device_batch_reactor_rhs<MaxNs>(t, y_new, rhs, P, rho, cp, m, th, 1, 1, rad, variable);
    }

    for (int j = 0; j < n; ++j) {
      double r = h * rw::GAMMA * f[j];
      for (int k = 0; k < i; ++k)
        r += rw::GAMMA * rw::c[i * 4 + k] * u[(k * n + j) * us];
      u[(i * n + j) * us] = r;
    }
    solve_lu(lu, a, nstates, u + i * n * us, u + i * n * us, us, z, 1);  // in place
  }

  for (int j = 0; j < n; ++j) {
    double Yj = y[j], ej = 0.;
    for (int k = 0; k < 4; ++k) {
      Yj += rw::m[k] * u[(k * n + j) * us];
      ej += rw::e[k] * u[(k * n + j) * us];
    }
    if (!std::isfinite(Yj) || !std::isfinite(ej))
      return rosw_non_finite;
    y_new[j] = Yj;
    err[j] = ej;
  }

  return rosw_success;
}

template <int MaxNs>
__global__ void rosw_integrate_kernel(const MechanismView m, const ThermoView th, const int n,
                                      const double t0, const double t1_batch, const double* t1v,
                                      double* y, const RoswBatchOptions o,
                                      RoswBatchDeviceStats* status,
                                      const double* Pv, const double* rhov, const double* cpv,
                                      const int* ptr, const int* idx, double* J,
                                      const LuScheduleView lu, double* __restrict__ a,
                                      double* __restrict__ ug) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;
  const double t1 = t1v ? t1v[s] : t1_batch;  // the state's own end time, if given

  RoswBatchDeviceStats stats = {rosw_success, 0, 0, 0};
  const double span = t1 - t0;
  const int ns = m.ns;
  const double h_max = (o.h_max > 0.) ? std::fmin(o.h_max, span) : span;
  const int jacobian_age = o.jacobian_age;
  const double eps = DBL_EPSILON;

  double y_new[MaxNs + 1], err[MaxNs + 1], rhs[MaxNs + 1];
  double* u = ug + s;
  double t = t0;
  double* ys = y + (std::size_t)(ns + 1) * s;
  double* Js = J + s;
  const double P = Pv[s];
  const double rho = rhov[s];
  const double cp = cpv[s];
  // Variable rho and cp (docs/layout.md): the RHS evaluates its own, J takes
  // those of the state where it is evaluated (docs/jacobian.md).
  const bool variable = o.variable_properties;
  // Radiation (RoswBatchOptions::radiation) in every RHS call; not in J.
  const Radiation& rad = o.radiation;

  double f0[MaxNs + 1];
  device_batch_reactor_rhs<MaxNs>(t, ys, f0, P, rho, cp, m, th, 1, 1, rad, variable);
  double h = (o.h0 > 0) ? o.h0 : rosw_initial_step_device(ns + 1, ys, f0, span, o);
  h = std::fmin(h, h_max);
  // Jacobian reuse (jacobian_age > 1; with 1 none of this ever triggers):
  //   age      accepted steps since J was evaluated: J is stale when age > 0
  //   wait     accepted steps still to take with a fresh J after a failed reuse
  //   backoff  the last wait: ROSW_BACKOFF_FIRST, doubled on every failed reuse up to
  //            ROSW_BACKOFF_MAX, halved on every accepted step on a stale J
  // The same rules as rosw_integrate (tests/rosw_method.h), except the warp vote below.
  int age = jacobian_age;
  int wait = 0, backoff = 0;
  bool grow = true;

  while (t < t1) {
    const bool last = (t + 1.01 * h >= t1);
    const double hs = last ? t1 - t : h;

    // Step too small
    if (hs < std::fmax(o.h_min, 10. * eps * std::fmax(std::fabs(t), std::fabs(t1)))) {
      stats.status = rosw_step_too_small;
      status[s] = stats;
      return;
    }

    // Too many steps
    if (stats.steps + stats.rejected >= o.max_steps) {
      stats.status = rosw_too_many_steps;
      status[s] = stats;
      return;
    }

    // When one lane of a warp evaluates J, the others wait for it: with
    // share_jacobian they refresh theirs in the same pass, for free.
    bool need_j = (age >= jacobian_age || wait > 0);
    if (o.share_jacobian && jacobian_age > 1)
      need_j = __any_sync(__activemask(), need_j);
    if (need_j) {
      age = 0;
      double rho_j = rho, cp_j = cp;
      if (variable)
        variable_rho_cp(ys, 1, P, th, ns, rho_j, cp_j);
      device_batch_reactor_jacobian<MaxNs>(ys, 1, P, rho_j, cp_j, m, th, ptr, idx, Js, n);
      ++stats.jacobians;
    }

    stats.status = rosw_singular_matrix;
    if (factor_device(Js, ros34pw2_device::GAMMA * hs, lu, n, n, a + s))
      stats.status = rosw_step_device<MaxNs>(m, th, lu, a + s, P, rho, cp, variable, rad, ns + 1,
                                             n, f0, rhs, u, n, t, ys, hs, y_new, err);
    const double E =
        (stats.status == rosw_success) ? rosw_norm_device(ns + 1, err, ys, y_new, o) : INFINITY;

    if (E <= 1.) {
      const bool stale = age > 0;
      t = last ? t1 : t + hs;
      for (int j = 0; j < ns + 1; ++j)
        ys[j] = y_new[j];
      ++stats.steps;
      ++age;
      if (wait > 0)
        --wait;
      if (stale)
        backoff /= 2;
      if (t < t1)
        device_batch_reactor_rhs<MaxNs>(t, ys, f0, P, rho, cp, m, th, 1, 1, rad, variable);
      const double fac = (E > 0.) ? ros34pw2_device::SAFETY * rcbrt(E) : ros34pw2_device::FAC_MAX;
      h = hs * clmp(fac, ros34pw2_device::FAC_MIN, grow ? ros34pw2_device::FAC_MAX : 1.);
      grow = true;
    } else {
      ++stats.rejected;
      // A stale J may have caused the rejection: evaluate it at this y, retry
      // with the same h (the error test failed with a J of an earlier y, not
      // necessarily because h is too large), and back off from reusing J.
      const bool stale = age > 0;
      if (stale) {
        age = jacobian_age;
        backoff = backoff ? min(2 * backoff, ROSW_BACKOFF_MAX) : ROSW_BACKOFF_FIRST;
        wait = backoff;
      }
      if (stale && stats.status == rosw_success)
        h = hs;
      else if (stats.status == rosw_success)
        h = hs * fmax(ros34pw2_device::FAC_MIN, ros34pw2_device::SAFETY * rcbrt(E));
      else
        h = hs * ros34pw2_device::FAC_FAIL;

      grow = false;
    }
    h = fmin(h, h_max);
  }

  stats.status = rosw_success;
  status[s] = stats;
}

template <int MaxNs>
void launch_rosw_batch(MechanismView m, ThermoView th, int n, double t0, double t1,
                       const double* t1v, double* y,
                       RoswBatchOptions o, RoswBatchDeviceStats* status, const double* P,
                       const double* rho, const double* cp, const int* ptr, const int* idx,
                       double* J, LuScheduleView lu, double* a, double* u) {
  const int block = block_size_for(rosw_integrate_kernel<MaxNs>, n);
  const int grid = (n + block - 1) / block;
  rosw_integrate_kernel<MaxNs>
      <<<grid, block>>>(m, th, n, t0, t1, t1v, y, o, status, P, rho, cp, ptr, idx, J, lu, a, u);
  CUDA_CHECK(cudaGetLastError());
}

// --- Warp-per-state (RoswBatchOptions::warp_per_state) ---------------------------
//
// A group of G lanes (RoswBatchOptions::lanes_per_state: 8, 16 or 32, the
// whole warp) integrates one state at a time, and takes the next state from a
// global counter when it is done: a persistent grid of as many groups as the
// GPU holds at once, so a group never waits for other states, and the
// per-state scratch exists once per group, not once per state. The method and
// its decisions are those of rosw_integrate_kernel, with the RHS, J and the LU
// shared by the lanes (WarpStateDevice.cuh); every reduction gives the same
// value on every lane, so the group takes every branch together.
//
// Per group, global memory, contiguous (stride 1): q [nr + nch + 1], J
// [nnz(J)], a [nnz(L+U)], and the vectors f0, f, Y, err, u_1..u_4 [ns+1 each].
// Shared memory, per group: pinv [ns+1], then one region of 3 ns doubles
// that holds, in turn, c, g, h [ns each] (inside an RHS or Jacobian call), row
// [ns+1] (inside the factor) and z [ns+1] (inside a solve). pinv lives from
// the factor through the stages' solves, across their RHS calls; each of the
// other buffers is dead outside its call, and every call ends with ln.sync(),
// so the next one may overwrite the region. 4 ns + 1 doubles (6 ns + 3
// before 2026-11-19).

namespace ws = warp_state;

template <int G>
__device__ inline double warp_norm(const int nv, const double* v, const double* y, const double* y2,
                                   const RoswBatchOptions& o, const ws::Lanes<G>& ln) {
  double s = 0.;
  for (int j = ln.lane; j < nv; j += G) {
    const double w = ((j < nv - 1) ? o.atol_Y : o.atol_T) + o.rtol * fmax(fabs(y[j]), fabs(y2[j]));
    s += (v[j] / w) * (v[j] / w);
  }
  return sqrt(ln.sum(s) / nv);
}

struct WarpScratch {
  double *c, *g, *h, *pinv, *row, *z;  // shared
  double *q, *J, *a;                   // global
  double *f0, *f, *Y, *err, *u;
};

// rosw_step_device by a group: the four stages into sc.u, y_new into sc.Y,
// the error estimate into sc.err.
template <int G>
__device__ inline int rosw_step_warp(const MechanismView& m, const ThermoView& th,
                                     const LuScheduleView& lu, const ws::WarpTables& tb,
                                     const double P, const double rho, const double cp,
                                     const bool variable, const Radiation& rad, const double* y,
                                     const double h, const WarpScratch& sc,
                                     const ws::Lanes<G>& ln) {
  namespace rw = ros34pw2_device;
  const int nv = m.ns + 1;
  double* u = sc.u;
  for (int i = 0; i < 4; ++i) {
    const double* f = (i == 0) ? sc.f0 : sc.f;
    if (i > 0) {
      for (int j = ln.lane; j < nv; j += G) {
        double Yj = y[j];
        for (int k = 0; k < i; ++k)
          Yj += rw::a[i * 4 + k] * u[k * nv + j];
        sc.Y[j] = Yj;
      }
      ln.sync();
      ws::warp_reactor_rhs(sc.Y, sc.f, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, ln, rad, variable);
    }
    for (int j = ln.lane; j < nv; j += G) {
      double r = h * rw::GAMMA * f[j];
      for (int k = 0; k < i; ++k)
        r += rw::GAMMA * rw::c[i * 4 + k] * u[k * nv + j];
      u[i * nv + j] = r;
    }
    ln.sync();
    ws::warp_solve_lu(lu, tb, sc.a, sc.pinv, u + i * nv, u + i * nv, sc.z, ln);
  }

  bool bad = false;
  for (int j = ln.lane; j < nv; j += G) {
    double Yj = y[j], ej = 0.;
    for (int k = 0; k < 4; ++k) {
      Yj += rw::m[k] * u[k * nv + j];
      ej += rw::e[k] * u[k * nv + j];
    }
    bad |= !isfinite(Yj) || !isfinite(ej);
    sc.Y[j] = Yj;
    sc.err[j] = ej;
  }
  bad = ln.any(bad);
  ln.sync();
  return bad ? rosw_non_finite : rosw_success;
}

// One state over [t0, t1] by a group: rosw_integrate_kernel's loop.
template <int G>
__device__ inline RoswBatchDeviceStats rosw_integrate_warp(
    const MechanismView& m, const ThermoView& th, const LuScheduleView& lu,
    const ws::WarpTables& tb, const int* ptr, const int* idx, const double t0, const double t1,
    double* ys, const double P, const double rho, const double cp, const RoswBatchOptions& o,
    const WarpScratch& sc, const ws::Lanes<G>& ln) {
  namespace rw = ros34pw2_device;
  RoswBatchDeviceStats stats = {rosw_success, 0, 0, 0};
  const int nv = m.ns + 1;
  const double span = t1 - t0;
  const double h_max = (o.h_max > 0.) ? fmin(o.h_max, span) : span;
  const int jacobian_age = o.jacobian_age;
  const bool variable = o.variable_properties;
  const Radiation& rad = o.radiation;  // in every RHS call; not in J

  double t = t0;
  ws::warp_reactor_rhs(ys, sc.f0, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, ln, rad, variable);
  double h = o.h0;
  if (!(h > 0.)) {
    const double d0 = warp_norm(nv, ys, ys, ys, o, ln);
    const double d1 = warp_norm(nv, sc.f0, ys, ys, o, ln);
    if (!(d1 > 0.) || !isfinite(d1))
      h = span;
    else if (d0 < 1e-5)
      h = fmin(span, 1e-6);
    else
      h = fmin(span, 0.01 * d0 / d1);
  }
  h = fmin(h, h_max);
  int age = jacobian_age, wait = 0, backoff = 0;
  bool grow = true;

  while (t < t1) {
    const bool last = (t + 1.01 * h >= t1);
    const double hs = last ? t1 - t : h;
    if (hs < fmax(o.h_min, 10. * DBL_EPSILON * fmax(fabs(t), fabs(t1)))) {
      stats.status = rosw_step_too_small;
      return stats;
    }
    if (stats.steps + stats.rejected >= o.max_steps) {
      stats.status = rosw_too_many_steps;
      return stats;
    }

    if (age >= jacobian_age || wait > 0) {
      age = 0;
      ws::warp_reactor_jacobian(ys, P, rho, cp, m, th, tb, ptr, idx, sc.J, sc.c, sc.g, sc.h, sc.q,
                                ln, variable);
      ++stats.jacobians;
    }

    int st = rosw_singular_matrix;
    if (ws::warp_factor_lu(lu, rw::GAMMA * hs, sc.J, sc.a, sc.pinv, sc.row, ln))
      st = rosw_step_warp(m, th, lu, tb, P, rho, cp, variable, rad, ys, hs, sc, ln);
    const double E = (st == rosw_success) ? warp_norm(nv, sc.err, ys, sc.Y, o, ln) : INFINITY;

    if (E <= 1.) {
      const bool stale = age > 0;
      t = last ? t1 : t + hs;
      for (int j = ln.lane; j < nv; j += G)
        ys[j] = sc.Y[j];
      ln.sync();
      ++stats.steps;
      ++age;
      if (wait > 0)
        --wait;
      if (stale)
        backoff /= 2;
      if (t < t1)
        ws::warp_reactor_rhs(ys, sc.f0, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, ln, rad, variable);
      const double fac = (E > 0.) ? rw::SAFETY * rcbrt(E) : rw::FAC_MAX;
      h = hs * clmp(fac, rw::FAC_MIN, grow ? rw::FAC_MAX : 1.);
      grow = true;
    } else {
      ++stats.rejected;
      const bool stale = age > 0;
      if (stale) {
        age = jacobian_age;
        backoff = backoff ? min(2 * backoff, ROSW_BACKOFF_MAX) : ROSW_BACKOFF_FIRST;
        wait = backoff;
      }
      if (stale && st == rosw_success)
        h = hs;
      else if (st == rosw_success)
        h = hs * fmax(rw::FAC_MIN, rw::SAFETY * rcbrt(E));
      else
        h = hs * rw::FAC_FAIL;
      grow = false;
    }
    h = fmin(h, h_max);
  }
  stats.status = rosw_success;
  return stats;
}

// Persistent grid: group w of the grid owns the scratch at w, and integrates
// the states it draws from *next until there are none left.
template <int G>
__global__ void ROSW_WARP_LAUNCH_BOUNDS rosw_warp_kernel(
    const MechanismView m, const ThermoView th, const int n, const double t0, const double t1,
    const double* t1v, double* y, const RoswBatchOptions o, RoswBatchDeviceStats* status, const double* Pv,
    const double* rhov, const double* cpv, const int* ptr, const int* idx, const ws::WarpTables tb,
    const LuScheduleView lu, double* q, double* J, double* a, double* vec, int* next) {
  extern __shared__ double smem[];
  const ws::Lanes<G> ln = ws::Lanes<G>::of(threadIdx.x);
  const int gb = threadIdx.x / G;  // group of the block
  const std::size_t gw = (std::size_t)blockIdx.x * (blockDim.x / G) + gb;
  const int ns = m.ns, nv = ns + 1;

  WarpScratch sc;
  double* sh = smem + (std::size_t)gb * (nv + 3 * ns);
  sc.pinv = sh;
  sc.c = sh + nv;  // the shared region: c g h, or row, or z
  sc.g = sc.c + ns;
  sc.h = sc.g + ns;
  sc.row = sc.c;
  sc.z = sc.c;
  sc.q = q + gw * ((std::size_t)m.nr + tb.nch + 1);
  sc.J = J + gw * lu.nnz_a;
  sc.a = a + gw * lu.nnz_lu;
  double* v = vec + gw * 8 * nv;
  sc.f0 = v;
  sc.f = v + nv;
  sc.Y = v + 2 * nv;
  sc.err = v + 3 * nv;
  sc.u = v + 4 * nv;

  while (true) {
    int s = 0;
    if (ln.lane == 0)
      s = atomicAdd(next, 1);
    s = ln.first(s);
    if (s >= n)
      return;
    const RoswBatchDeviceStats st =
        rosw_integrate_warp(m, th, lu, tb, ptr, idx, t0, t1v ? t1v[s] : t1, y + (std::size_t)nv * s, Pv[s],
                            rhov[s], cpv[s], o, sc, ln);
    if (ln.lane == 0)
      status[s] = st;
  }
}

// Shared memory per group, groups per block and blocks of the persistent
// grid, from the device's limits. A block has up to ROSW_WARPS_PER_BLOCK
// warps, 32/G groups each, fewer warps if shared memory is short.
struct WarpLaunch {
  int groups_per_block, blocks;
  std::size_t shared_bytes;  // per block
};

template <int G>
static WarpLaunch warp_launch(int ns, int n) {
  int dev, warp, sms, max_shared;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));
  if (warp != ws::kWarp)
    throw std::runtime_error("rosw_batch: warp-per-state needs a warp of 32 threads");
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  const std::size_t per_group =
      sizeof(double) * ((std::size_t)ns + 1 + 3 * (std::size_t)ns);  // pinv; c g h | row | z
  const int per_warp = ws::kWarp / G;                                // groups
  const int warps =
      (int)std::min<std::size_t>(ROSW_WARPS_PER_BLOCK, max_shared / (per_group * per_warp));
  if (warps < 1)
    throw std::invalid_argument("rosw_batch: too many species for " + std::to_string(G)
                                + " lanes per state (shared memory)");
  WarpLaunch l;
  l.groups_per_block = warps * per_warp;
  l.shared_bytes = per_group * l.groups_per_block;
  int per_sm;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, rosw_warp_kernel<G>,
                                                           warps * ws::kWarp, l.shared_bytes));
  if (per_sm < 1)
    throw std::runtime_error("rosw_batch: the warp-per-state kernel does not fit on an SM");
  const int needed = (n + l.groups_per_block - 1) / l.groups_per_block;
  l.blocks = std::min(per_sm * sms, needed);
  return l;
}

// --- Host side: the workspace and the entry points ---------------------------
//
// RoswWorkspace keeps every device buffer of a call (RoswBatch.h), so that a
// caller that integrates one batch per time step (the C API, M4.3) allocates
// only while its batches grow. rosw_batch builds a workspace per call, as it
// allocated per call before.

namespace {

// A device buffer that only grows: reserve(b) keeps the allocation if it holds
// b bytes, else replaces it with one of b + 25%. The contents are not kept.
struct DeviceBuffer {
  void* p = nullptr;
  std::size_t bytes = 0;

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { cuda_free_noexit(p); }

  template <class T>
  T* get() const {
    return static_cast<T*>(p);
  }
  void reserve(std::size_t b) {
    if (b <= bytes)
      return;
    CUDA_CHECK(cudaFree(p));
    p = nullptr;
    bytes = 0;
    const std::size_t want = b + b / 4;
    CUDA_CHECK(cudaMalloc(&p, want));
    bytes = want;
  }
};

}  // namespace

struct RoswWorkspace::Impl {
  // The pattern of J (row pointers, column indices) and the warp kernel's
  // tables (built by its first call), for the views and the pattern of `key`.
  struct Key {
    const void* mech = nullptr;     // m.lnA: the Mechanism's allocation
    const void* lu = nullptr;       // lu.perm: the LuSchedule's
    const void* pattern = nullptr;  // the SparsePattern itself
    int nnz = -1;
    bool operator==(const Key& o) const {
      return mech == o.mech && lu == o.lu && pattern == o.pattern && nnz == o.nnz;
    }
  };
  Key key;
  DeviceBuffer ptr, idx;
  std::unique_ptr<WarpStateTables> tables;

  DeviceBuffer stats;  // RoswBatchDeviceStats [n]
  std::vector<RoswBatchDeviceStats> stats_h;
  // Thread-per-state: J [nnz n], a [nnz_lu n], u [4 (ns+1) n], entry-major.
  // Warp-per-state: per group, q [nq], J [nnz], a [nnz_lu], vec [8 (ns+1)];
  // next, the state queue. J and a serve both kernels.
  DeviceBuffer J, a, u, q, vec, next;

  // Uploads the pattern, and drops the tables, if the views are not those of
  // the last call.
  void bind(const MechanismView& m, const SparsePattern& pattern, const LuScheduleView& lu) {
    const Key k{m.lnA, lu.perm, &pattern, pattern.nnz()};
    if (k == key)
      return;
    key = Key{};
    tables.reset();
    ptr.reserve(sizeof(int) * pattern.ptr.size());
    CUDA_CHECK(cudaMemcpy(ptr.p, pattern.ptr.data(), sizeof(int) * pattern.ptr.size(),
                          cudaMemcpyHostToDevice));
    idx.reserve(sizeof(int) * std::max<std::size_t>(pattern.idx.size(), 1));
    CUDA_CHECK(cudaMemcpy(idx.p, pattern.idx.data(), sizeof(int) * pattern.idx.size(),
                          cudaMemcpyHostToDevice));
    key = k;
  }

  std::size_t device_bytes() const {
    std::size_t b = 0;
    for (const DeviceBuffer* d : {&ptr, &idx, &stats, &J, &a, &u, &q, &vec, &next})
      b += d->bytes;
    return b;  // WarpStateTables keeps no count of its own: not included
  }
};

RoswWorkspace::RoswWorkspace() : impl_(new Impl) {}
RoswWorkspace::~RoswWorkspace() = default;
std::size_t RoswWorkspace::device_bytes() const { return impl_->device_bytes(); }

template <int G>
static void run_rosw_warp(const MechanismView& m, const ThermoView& th,
                          const SparsePattern& pattern, const LuScheduleView& lu, int n, double dt,
                          double* y_d, const RoswBatchOptions& opt, RoswBatchDeviceStats* stats_d,
                          const double* P_d, const double* rho_d, const double* cp_d,
                          const double* dt_d, RoswWorkspace::Impl& w) {
  const int nv = m.ns + 1;
  const WarpLaunch l = warp_launch<G>(m.ns, n);
  const std::size_t groups = (std::size_t)l.blocks * l.groups_per_block;
  if (!w.tables)
    w.tables.reset(new WarpStateTables(m, pattern, lu));
  const ws::WarpTables tb = w.tables->view();

  const std::size_t nq = (std::size_t)m.nr + tb.nch + 1;  // q, then the chunk sums
  w.q.reserve(sizeof(double) * nq * groups);
  w.J.reserve(sizeof(double) * lu.nnz_a * groups);
  w.a.reserve(sizeof(double) * lu.nnz_lu * groups);
  w.vec.reserve(sizeof(double) * 8 * nv * groups);
  w.next.reserve(sizeof(int));
  CUDA_CHECK(cudaMemset(w.next.p, 0, sizeof(int)));

  rosw_warp_kernel<G><<<l.blocks, l.groups_per_block * G, l.shared_bytes>>>(
      m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, w.ptr.get<int>(),
      w.idx.get<int>(),
      tb, lu, w.q.get<double>(), w.J.get<double>(), w.a.get<double>(), w.vec.get<double>(),
      w.next.get<int>());
  CUDA_CHECK(cudaGetLastError());
}

void rosw_batch_device(const MechanismView& m, const ThermoView& th, const SparsePattern& pattern,
                       const LuScheduleView& lu, int n, double dt, double* y_d, const double* P_d,
                       const double* rho_d, const double* cp_d, const RoswBatchOptions& opt,
                       RoswWorkspace& workspace, RoswBatchStats& stats, const double* dt_d) {
  if (n < 0 || !(dt > 0.))
    throw std::invalid_argument("rosw_batch: n < 0 or dt <= 0");
  if (pattern.n != m.ns + 1 || lu.n != m.ns + 1 || lu.nnz_a != pattern.nnz())
    throw std::invalid_argument(
        "rosw_batch: the pattern or the LU schedule is not the mechanism's");
  if (!(opt.rtol > 0.) || !(opt.atol_Y > 0.) || !(opt.atol_T > 0.) || opt.max_steps < 1
      || opt.jacobian_age < 1)
    throw std::invalid_argument("rosw_batch: invalid options");
  check_radiation(opt.radiation, m.ns, "rosw_batch");

  if (m.ns > 640 && !opt.warp_per_state)
    throw std::invalid_argument("rosw_batch: too many species for thread-per-state");
  const int lanes = (opt.lanes_per_state == 0) ? ws::auto_lanes(m.nr) : opt.lanes_per_state;
  if (opt.warp_per_state && lanes != 8 && lanes != 16 && lanes != 32)
    throw std::invalid_argument("rosw_batch: lanes_per_state must be 0, 8, 16 or 32");

  stats.status.assign(n, rosw_success);
  stats.steps.assign(n, 0);
  stats.rejected.assign(n, 0);
  stats.jacobians.assign(n, 0);
  if (n == 0)
    return;

  RoswWorkspace::Impl& w = workspace.impl();
  w.bind(m, pattern, lu);

  // Sizes in size_t: n * (ns+1) and nnz * n overflow int at large batches.
  const int ns = m.ns;
  const std::size_t ny = (std::size_t)n * (ns + 1);
  const std::size_t nnz = pattern.nnz();

  w.stats.reserve(sizeof(RoswBatchDeviceStats) * n);
  RoswBatchDeviceStats* stats_d = w.stats.get<RoswBatchDeviceStats>();

  // Thread-per-state: entry-major scratch, entry p of state s at p*n + s.
  double *J_d = nullptr, *a_d = nullptr, *u_d = nullptr;
  if (!opt.warp_per_state) {
    w.J.reserve(sizeof(double) * nnz * n);
    w.a.reserve(sizeof(double) * (std::size_t)lu.nnz_lu * n);
    // the four stages: u_k[j] of state s at (k*(ns+1) + j)*n + s
    w.u.reserve(sizeof(double) * 4 * ny);
    J_d = w.J.get<double>();
    a_d = w.a.get<double>();
    u_d = w.u.get<double>();
  }
  const int* ptr_d = w.ptr.get<int>();
  const int* idx_d = w.idx.get<int>();

  if (opt.warp_per_state && lanes == 8)
    run_rosw_warp<8>(m, th, pattern, lu, n, dt, y_d, opt, stats_d, P_d, rho_d, cp_d, dt_d, w);
  else if (opt.warp_per_state && lanes == 16)
    run_rosw_warp<16>(m, th, pattern, lu, n, dt, y_d, opt, stats_d, P_d, rho_d, cp_d, dt_d, w);
  else if (opt.warp_per_state)
    run_rosw_warp<32>(m, th, pattern, lu, n, dt, y_d, opt, stats_d, P_d, rho_d, cp_d, dt_d, w);
  else if (ns <= 32)
    launch_rosw_batch<32>(m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d, u_d);
  else if (ns <= 64)
    launch_rosw_batch<64>(m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d, u_d);
  else if (ns <= 128)
    launch_rosw_batch<128>(m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);
  else if (ns <= 256)
    launch_rosw_batch<256>(m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);
  else if (ns <= 640)
    launch_rosw_batch<640>(m, th, n, 0., dt, dt_d, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);
  CUDA_CHECK(cudaDeviceSynchronize());

  w.stats_h.resize(n);
  CUDA_CHECK(cudaMemcpy(w.stats_h.data(), stats_d, sizeof(RoswBatchDeviceStats) * n,
                        cudaMemcpyDeviceToHost));
  for (int s = 0; s < n; ++s) {
    stats.status[s] = w.stats_h[s].status;
    stats.steps[s] = w.stats_h[s].steps;
    stats.rejected[s] = w.stats_h[s].rejected;
    stats.jacobians[s] = w.stats_h[s].jacobians;
  }
}

RoswBatchStats rosw_batch(const MechanismView& m, const ThermoView& th,
                          const SparsePattern& pattern, const LuScheduleView& lu, int n, double dt,
                          double* y, const double* P, const double* rho, const double* cp,
                          const RoswBatchOptions& opt, const double* dt_per_state) {
  RoswBatchStats stats;
  if (dt_per_state)
    for (int s = 0; s < n; ++s)
      if (!(dt_per_state[s] > 0.) || !std::isfinite(dt_per_state[s]))
        throw std::invalid_argument("rosw_batch: dt_per_state[" + std::to_string(s)
                                    + "] = " + std::to_string(dt_per_state[s]));
  if (n <= 0) {  // n < 0 and dt are rejected by rosw_batch_device, with no allocation
    RoswWorkspace none;
    rosw_batch_device(m, th, pattern, lu, n, dt, nullptr, nullptr, nullptr, nullptr, opt, none,
                      stats);
    return stats;
  }
  const std::size_t ny = (std::size_t)n * (m.ns + 1);
  DeviceBuffer y_d, aux_d;  // aux: P, rho, cp
  y_d.reserve(sizeof(double) * ny);
  aux_d.reserve(sizeof(double) * 4 * n);  // P, rho, cp, dt per state
  double* P_d = aux_d.get<double>();
  CUDA_CHECK(cudaMemcpy(y_d.p, y, sizeof(double) * ny, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(P_d, P, sizeof(double) * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(P_d + n, rho, sizeof(double) * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(P_d + 2 * n, cp, sizeof(double) * n, cudaMemcpyHostToDevice));
  if (dt_per_state)
    CUDA_CHECK(
        cudaMemcpy(P_d + 3 * n, dt_per_state, sizeof(double) * n, cudaMemcpyHostToDevice));

  RoswWorkspace w;
  rosw_batch_device(m, th, pattern, lu, n, dt, y_d.get<double>(), P_d, P_d + n, P_d + 2 * n, opt,
                    w, stats, dt_per_state ? P_d + 3 * n : nullptr);
  CUDA_CHECK(cudaMemcpy(y, y_d.p, sizeof(double) * ny, cudaMemcpyDeviceToHost));
  return stats;
}
