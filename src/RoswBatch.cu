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
#include "RoswWarpDevice.cuh"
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

#ifndef ROSW_WARPS_PER_BLOCK
#define ROSW_WARPS_PER_BLOCK 4  // warp-per-state: warps of a block, fewer if shared memory is short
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
                                const double cp, const int n, const int nstates, const double* f0,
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
      device_batch_reactor_rhs<MaxNs>(t, y_new, rhs, P, rho, cp, m, th, 1, 1);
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
                                      const double t0, const double t1, double* y,
                                      const RoswBatchOptions o, RoswBatchDeviceStats* status,
                                      const double* Pv, const double* rhov, const double* cpv,
                                      const int* ptr, const int* idx, double* J,
                                      const LuScheduleView lu, double* __restrict__ a,
                                      double* __restrict__ ug) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;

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

  double f0[MaxNs + 1];
  device_batch_reactor_rhs<MaxNs>(t, ys, f0, P, rho, cp, m, th, 1, 1);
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
      device_batch_reactor_jacobian<MaxNs>(ys, 1, P, rho, cp, m, th, ptr, idx, Js, n);
      ++stats.jacobians;
    }

    stats.status = rosw_singular_matrix;
    if (factor_device(Js, ros34pw2_device::GAMMA * hs, lu, n, n, a + s))
      stats.status = rosw_step_device<MaxNs>(m, th, lu, a + s, P, rho, cp, ns + 1, n, f0, rhs, u, n,
                                             t, ys, hs, y_new, err);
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
        device_batch_reactor_rhs<MaxNs>(t, ys, f0, P, rho, cp, m, th, 1, 1);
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
void launch_rosw_batch(MechanismView m, ThermoView th, int n, double t0, double t1, double* y,
                       RoswBatchOptions o, RoswBatchDeviceStats* status, double* P, double* rho,
                       double* cp, int* ptr, int* idx, double* J, LuScheduleView lu, double* a,
                       double* u) {
  const int block = block_size_for(rosw_integrate_kernel<MaxNs>, n);
  const int grid = (n + block - 1) / block;
  rosw_integrate_kernel<MaxNs>
      <<<grid, block>>>(m, th, n, t0, t1, y, o, status, P, rho, cp, ptr, idx, J, lu, a, u);
  CUDA_CHECK(cudaGetLastError());
}

// --- Warp-per-state (RoswBatchOptions::warp_per_state) ---------------------------
//
// One warp integrates one state at a time, and takes the next state from a
// global counter when it is done: a persistent grid of as many warps as the GPU
// holds at once, so a warp never waits for other states, and the per-state
// scratch exists once per warp, not once per state. The method and its
// decisions are those of rosw_integrate_kernel, with the RHS, J and the LU
// shared by the lanes (RoswWarpDevice.cuh); every reduction gives the same
// value on every lane, so the warp takes every branch together.
//
// Per warp, global memory, contiguous (stride 1): J [nnz(J)], a [nnz(L+U)],
// and the vectors f0, f, Y, err, u_1..u_4 [ns+1 each]. Shared memory, per warp:
// c, g, h, w [ns each] and z [ns+1] (RoswWarpDevice.cuh).

namespace ws = warp_state;

__device__ inline double warp_norm(const int nv, const double* v, const double* y, const double* y2,
                                   const RoswBatchOptions& o, const int lane) {
  double s = 0.;
  for (int j = lane; j < nv; j += ws::kWarp) {
    const double w = ((j < nv - 1) ? o.atol_Y : o.atol_T) + o.rtol * fmax(fabs(y[j]), fabs(y2[j]));
    s += (v[j] / w) * (v[j] / w);
  }
  return sqrt(ws::warp_sum(s) / nv);
}

struct WarpScratch {
  double *c, *g, *h, *pinv, *row, *z;  // shared
  double *q, *J, *a;                   // global
  double *f0, *f, *Y, *err, *u;
};

// rosw_step_device by a warp: the four stages into sc.u, y_new into sc.Y,
// the error estimate into sc.err.
__device__ inline int rosw_step_warp(const MechanismView& m, const ThermoView& th,
                                     const LuScheduleView& lu, const ws::WarpTables& tb,
                                     const double P, const double rho, const double cp,
                                     const double* y, const double h, const WarpScratch& sc,
                                     const int lane) {
  namespace rw = ros34pw2_device;
  const int nv = m.ns + 1;
  double* u = sc.u;
  for (int i = 0; i < 4; ++i) {
    const double* f = (i == 0) ? sc.f0 : sc.f;
    if (i > 0) {
      for (int j = lane; j < nv; j += ws::kWarp) {
        double Yj = y[j];
        for (int k = 0; k < i; ++k)
          Yj += rw::a[i * 4 + k] * u[k * nv + j];
        sc.Y[j] = Yj;
      }
      __syncwarp();
      ws::warp_reactor_rhs(sc.Y, sc.f, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, lane);
    }
    for (int j = lane; j < nv; j += ws::kWarp) {
      double r = h * rw::GAMMA * f[j];
      for (int k = 0; k < i; ++k)
        r += rw::GAMMA * rw::c[i * 4 + k] * u[k * nv + j];
      u[i * nv + j] = r;
    }
    __syncwarp();
    ws::warp_solve_lu(lu, tb, sc.a, sc.pinv, u + i * nv, sc.z, lane);
  }

  bool bad = false;
  for (int j = lane; j < nv; j += ws::kWarp) {
    double Yj = y[j], ej = 0.;
    for (int k = 0; k < 4; ++k) {
      Yj += rw::m[k] * u[k * nv + j];
      ej += rw::e[k] * u[k * nv + j];
    }
    bad |= !isfinite(Yj) || !isfinite(ej);
    sc.Y[j] = Yj;
    sc.err[j] = ej;
  }
  bad = __any_sync(ws::kFull, bad);
  __syncwarp();
  return bad ? rosw_non_finite : rosw_success;
}

// One state over [t0, t1] by a warp: rosw_integrate_kernel's loop.
__device__ inline RoswBatchDeviceStats rosw_integrate_warp(
    const MechanismView& m, const ThermoView& th, const LuScheduleView& lu,
    const ws::WarpTables& tb, const int* ptr, const int* idx, const double t0, const double t1,
    double* ys, const double P, const double rho, const double cp, const RoswBatchOptions& o,
    const WarpScratch& sc, const int lane) {
  namespace rw = ros34pw2_device;
  RoswBatchDeviceStats stats = {rosw_success, 0, 0, 0};
  const int nv = m.ns + 1;
  const double span = t1 - t0;
  const double h_max = (o.h_max > 0.) ? fmin(o.h_max, span) : span;
  const int jacobian_age = o.jacobian_age;

  double t = t0;
  ws::warp_reactor_rhs(ys, sc.f0, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, lane);
  double h = o.h0;
  if (!(h > 0.)) {
    const double d0 = warp_norm(nv, ys, ys, ys, o, lane);
    const double d1 = warp_norm(nv, sc.f0, ys, ys, o, lane);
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
                                lane);
      ++stats.jacobians;
    }

    int st = rosw_singular_matrix;
    if (ws::warp_factor_lu(lu, rw::GAMMA * hs, sc.J, sc.a, sc.pinv, sc.row, lane))
      st = rosw_step_warp(m, th, lu, tb, P, rho, cp, ys, hs, sc, lane);
    const double E = (st == rosw_success) ? warp_norm(nv, sc.err, ys, sc.Y, o, lane) : INFINITY;

    if (E <= 1.) {
      const bool stale = age > 0;
      t = last ? t1 : t + hs;
      for (int j = lane; j < nv; j += ws::kWarp)
        ys[j] = sc.Y[j];
      __syncwarp();
      ++stats.steps;
      ++age;
      if (wait > 0)
        --wait;
      if (stale)
        backoff /= 2;
      if (t < t1)
        ws::warp_reactor_rhs(ys, sc.f0, P, rho, cp, m, th, tb, sc.c, sc.g, sc.q, lane);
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

// Persistent grid: warp w of the grid owns the scratch at w, and integrates
// the states it draws from *next until there are none left.
__global__ void rosw_warp_kernel(const MechanismView m, const ThermoView th, const int n,
                                 const double t0, const double t1, double* y,
                                 const RoswBatchOptions o, RoswBatchDeviceStats* status,
                                 const double* Pv, const double* rhov, const double* cpv,
                                 const int* ptr, const int* idx, const ws::WarpTables tb,
                                 const LuScheduleView lu, double* q, double* J, double* a,
                                 double* vec, int* next) {
  extern __shared__ double smem[];
  const int lane = threadIdx.x % ws::kWarp;
  const int wb = threadIdx.x / ws::kWarp;
  const std::size_t gw = (std::size_t)blockIdx.x * (blockDim.x / ws::kWarp) + wb;
  const int ns = m.ns, nv = ns + 1;

  WarpScratch sc;
  double* sh = smem + (std::size_t)wb * (3 * ns + 3 * nv);
  sc.c = sh;
  sc.g = sh + ns;
  sc.h = sh + 2 * ns;
  sc.pinv = sh + 3 * ns;
  sc.row = sc.pinv + nv;
  sc.z = sc.row + nv;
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
    if (lane == 0)
      s = atomicAdd(next, 1);
    s = __shfl_sync(ws::kFull, s, 0);
    if (s >= n)
      return;
    const RoswBatchDeviceStats st =
        rosw_integrate_warp(m, th, lu, tb, ptr, idx, t0, t1, y + (std::size_t)nv * s, Pv[s],
                            rhov[s], cpv[s], o, sc, lane);
    if (lane == 0)
      status[s] = st;
  }
}

// Shared memory per warp, warps per block and blocks of the persistent grid,
// from the device's limits.
struct WarpLaunch {
  int warps_per_block, blocks;
  std::size_t shared_bytes;  // per block
};

static WarpLaunch warp_launch(int ns, int n) {
  int dev, warp, sms, max_shared;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev));
  if (warp != ws::kWarp)
    throw std::runtime_error("rosw_batch: warp-per-state needs a warp of 32 threads");
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  const std::size_t per_warp =
      sizeof(double) * (3 * (std::size_t)ns + 3 * (ns + 1));  // c g h pinv row z
  WarpLaunch l;
  l.warps_per_block = (int)std::min<std::size_t>(ROSW_WARPS_PER_BLOCK, max_shared / per_warp);
  if (l.warps_per_block < 1)
    throw std::invalid_argument("rosw_batch: too many species for warp-per-state");
  l.shared_bytes = per_warp * l.warps_per_block;
  int per_sm;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &per_sm, rosw_warp_kernel, l.warps_per_block * ws::kWarp, l.shared_bytes));
  if (per_sm < 1)
    throw std::runtime_error("rosw_batch: the warp-per-state kernel does not fit on an SM");
  const int needed = (n + l.warps_per_block - 1) / l.warps_per_block;
  l.blocks = std::min(per_sm * sms, needed);
  return l;
}

template <class T>
static std::vector<T> to_host(const T* d, std::size_t count) {
  std::vector<T> h(count);
  if (count > 0)
    CUDA_CHECK(cudaMemcpy(h.data(), d, sizeof(T) * count, cudaMemcpyDeviceToHost));
  return h;
}

template <class T>
static T* to_device(const std::vector<T>& h, std::vector<void*>& owned) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, sizeof(T) * std::max<std::size_t>(h.size(), 1)));
  if (!h.empty())
    CUDA_CHECK(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
  owned.push_back(d);
  return d;
}

// The tables of ws::WarpTables, from the mechanism (read back from the device:
// rosw_batch has only its view) and the pattern of J. Device buffers go into
// owned, for the caller to free.
static ws::WarpTables build_warp_tables(const MechanismView& m, const SparsePattern& pattern,
                                        const LuScheduleView& lu, std::vector<void*>& owned) {
  const int ns = m.ns, nr = m.nr;
  const auto reac_ptr = to_host(m.reac_ptr, nr + 1), prod_ptr = to_host(m.prod_ptr, nr + 1);
  const auto reac_idx = to_host(m.reac_idx, m.reac_nnz), prod_idx = to_host(m.prod_idx, m.prod_nnz);
  const auto reac_nu = to_host(m.reac_nu, m.reac_nnz), prod_nu = to_host(m.prod_nu, m.prod_nnz);
  const auto reversible = to_host(m.reversible, nr);
  const auto tb_rxn = to_host(m.tb_rxn, m.ntb), tb_ptr = to_host(m.tb_ptr, m.ntb + 1);
  const auto tb_idx = to_host(m.tb_idx, m.tb_nnz);
  const auto fo_rxn = to_host(m.fo_rxn, m.nfo), fo_ptr = to_host(m.fo_ptr, m.nfo + 1);
  const auto fo_idx = to_host(m.fo_idx, m.fo_nnz);
  const auto plog_rxn = to_host(m.plog_rxn, m.nplog);

  std::vector<int> fam(nr, 0);
  for (int i = 0; i < m.ntb; ++i)
    fam[tb_rxn[i]] = (ws::kFamTb << ws::kFamShift) | i;
  for (int i = 0; i < m.nfo; ++i)
    fam[fo_rxn[i]] = (ws::kFamFo << ws::kFamShift) | i;
  for (int i = 0; i < m.nplog; ++i)
    fam[plog_rxn[i]] = (ws::kFamPlog << ws::kFamShift) | i;

  // Rows of each reaction: net coefficients, scatter_column's order.
  std::vector<int> jr_ptr(nr + 1, 0), jr_k;
  std::vector<double> jr_nu;
  for (int r = 0; r < nr; ++r) {
    for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i) {
      const int k = reac_idx[i];
      double nu = -reac_nu[i];
      for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p)
        if (prod_idx[p] == k)
          nu += prod_nu[p];
      if (nu != 0.) {
        jr_k.push_back(k);
        jr_nu.push_back(nu);
      }
    }
    for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p) {
      const int k = prod_idx[p];
      bool reactant = false;
      for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i)
        reactant |= (reac_idx[i] == k);
      if (!reactant) {
        jr_k.push_back(k);
        jr_nu.push_back(prod_nu[p]);
      }
    }
    jr_ptr[r + 1] = (int)jr_k.size();
  }

  // The same coefficients by species: wdot_k = sum nu q_r.
  std::vector<int> sp_ptr(ns + 1, 0);
  for (const int k : jr_k)
    ++sp_ptr[k + 1];
  for (int k = 0; k < ns; ++k)
    sp_ptr[k + 1] += sp_ptr[k];
  std::vector<int> sp_rxn(jr_k.size()), fill(sp_ptr.begin(), sp_ptr.end() - 1);
  std::vector<double> sp_nu(jr_k.size());
  for (int r = 0; r < nr; ++r)
    for (int i = jr_ptr[r]; i < jr_ptr[r + 1]; ++i) {
      const int at = fill[jr_k[i]]++;
      sp_rxn[at] = r;
      sp_nu[at] = jr_nu[i];
    }

  // Entries of J per (column, row) of each reaction, jacobian_reaction's order.
  auto find = [&](int row, int col) {
    const auto b = pattern.idx.begin() + pattern.ptr[row],
               e = pattern.idx.begin() + pattern.ptr[row + 1];
    const auto it = std::lower_bound(b, e, col);
    return (it != e && *it == col) ? (int)(it - pattern.idx.begin()) : -1;
  };
  std::vector<int> je_ptr(nr + 1, 0), je;
  for (int r = 0; r < nr; ++r) {
    std::vector<int> cols;
    for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i)
      cols.push_back(reac_idx[i]);
    if (reversible[r])
      for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p)
        cols.push_back(prod_idx[p]);
    const int kind = fam[r] >> ws::kFamShift, fi = fam[r] & ws::kFamMask;
    if (kind == ws::kFamTb)
      for (int j = tb_ptr[fi]; j < tb_ptr[fi + 1]; ++j)
        cols.push_back(tb_idx[j]);
    else if (kind == ws::kFamFo)
      for (int j = fo_ptr[fi]; j < fo_ptr[fi + 1]; ++j)
        cols.push_back(fo_idx[j]);
    cols.push_back(ns);
    for (const int col : cols)
      for (int i = jr_ptr[r]; i < jr_ptr[r + 1]; ++i)
        je.push_back(find(jr_k[i], col));
    je_ptr[r + 1] = (int)je.size();
  }

  // The species lists in chunks (gather_chunks).
  std::vector<int> ch_beg, ch_end, ch_ptr(ns + 1, 0);
  for (int k = 0; k < ns; ++k) {
    for (int j = sp_ptr[k]; j < sp_ptr[k + 1]; j += ws::kChunk) {
      ch_beg.push_back(j);
      ch_end.push_back(std::min(j + ws::kChunk, sp_ptr[k + 1]));
    }
    ch_ptr[k + 1] = (int)ch_beg.size();
  }

  // Row and T-row entry of each entry of the species rows of J.
  std::vector<int> e_row(pattern.ptr[ns]), e_tpos(pattern.ptr[ns]);
  for (int k = 0; k < ns; ++k)
    for (int e = pattern.ptr[k]; e < pattern.ptr[k + 1]; ++e) {
      e_row[e] = k;
      e_tpos[e] = find(ns, pattern.idx[e]);
    }

  // Reactions by code path, for warps of homogeneous reactions.
  const auto fo_type = to_host(m.fo_type, m.nfo);
  const auto plog_ptr = to_host(m.plog_ptr, m.nplog + 1);
  std::vector<std::array<int, 7>> key(nr);
  for (int r = 0; r < nr; ++r) {
    const int kind = fam[r] >> ws::kFamShift, fi = fam[r] & ws::kFamMask;
    int sub = 0, neff = 0;
    if (kind == ws::kFamTb)
      neff = tb_ptr[fi + 1] - tb_ptr[fi];
    else if (kind == ws::kFamFo) {
      sub = fo_type[fi];
      neff = fo_ptr[fi + 1] - fo_ptr[fi];
    } else if (kind == ws::kFamPlog)
      sub = plog_ptr[fi + 1] - plog_ptr[fi];
    key[r] = {
        kind, sub, reversible[r], reac_ptr[r + 1] - reac_ptr[r], prod_ptr[r + 1] - prod_ptr[r],
        neff, r};
  }
  std::vector<int> order(nr);
  for (int r = 0; r < nr; ++r)
    order[r] = r;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return key[x] < key[y]; });

  // L and U by columns, from the schedule's rows.
  const auto lu_ptr = to_host(lu.lu_ptr, lu.n + 1), lu_idx = to_host(lu.lu_idx, lu.nnz_lu);
  const auto diag = to_host(lu.diag, lu.n);
  std::vector<int> lc_ptr(lu.n + 1, 0), uc_ptr(lu.n + 1, 0);
  for (int i = 0; i < lu.n; ++i)
    for (int p = lu_ptr[i]; p < lu_ptr[i + 1]; ++p)
      if (p < diag[i])
        ++lc_ptr[lu_idx[p] + 1];
      else if (p > diag[i])
        ++uc_ptr[lu_idx[p] + 1];
  for (int i = 0; i < lu.n; ++i) {
    lc_ptr[i + 1] += lc_ptr[i];
    uc_ptr[i + 1] += uc_ptr[i];
  }
  std::vector<int> lc_row(lc_ptr[lu.n]), lc_pos(lc_ptr[lu.n]), uc_row(uc_ptr[lu.n]),
      uc_pos(uc_ptr[lu.n]);
  std::vector<int> lf(lc_ptr.begin(), lc_ptr.end() - 1), uf(uc_ptr.begin(), uc_ptr.end() - 1);
  for (int i = 0; i < lu.n; ++i)
    for (int p = lu_ptr[i]; p < lu_ptr[i + 1]; ++p) {
      const int col = lu_idx[p];
      if (p < diag[i]) {
        lc_row[lf[col]] = i;
        lc_pos[lf[col]++] = p;
      } else if (p > diag[i]) {
        uc_row[uf[col]] = i;
        uc_pos[uf[col]++] = p;
      }
    }

  ws::WarpTables t;
  t.lc_ptr = to_device(lc_ptr, owned);
  t.lc_row = to_device(lc_row, owned);
  t.lc_pos = to_device(lc_pos, owned);
  t.uc_ptr = to_device(uc_ptr, owned);
  t.uc_row = to_device(uc_row, owned);
  t.uc_pos = to_device(uc_pos, owned);
  t.fam = to_device(fam, owned);
  t.order = to_device(order, owned);
  t.nch = (int)ch_beg.size();
  t.ch_beg = to_device(ch_beg, owned);
  t.ch_end = to_device(ch_end, owned);
  t.ch_ptr = to_device(ch_ptr, owned);
  t.e_row = to_device(e_row, owned);
  t.e_tpos = to_device(e_tpos, owned);
  t.sp_ptr = to_device(sp_ptr, owned);
  t.sp_rxn = to_device(sp_rxn, owned);
  t.sp_nu = to_device(sp_nu, owned);
  t.jr_ptr = to_device(jr_ptr, owned);
  t.jr_nu = to_device(jr_nu, owned);
  t.je_ptr = to_device(je_ptr, owned);
  t.je = to_device(je, owned);
  return t;
}

static void run_rosw_warp(const MechanismView& m, const ThermoView& th,
                          const SparsePattern& pattern, const LuScheduleView& lu, int n, double dt,
                          double* y_d, const RoswBatchOptions& opt, RoswBatchDeviceStats* stats_d,
                          const double* P_d, const double* rho_d, const double* cp_d,
                          const int* ptr_d, const int* idx_d) {
  const int nv = m.ns + 1;
  const WarpLaunch l = warp_launch(m.ns, n);
  const std::size_t warps = (std::size_t)l.blocks * l.warps_per_block;

  std::vector<void*> owned;
  const ws::WarpTables tb = build_warp_tables(m, pattern, lu, owned);

  double *q_d, *J_d, *a_d, *vec_d;
  const std::size_t nq = (std::size_t)m.nr + tb.nch + 1;  // q, then the chunk sums
  CUDA_CHECK(cudaMalloc(&q_d, sizeof(double) * nq * warps));
  CUDA_CHECK(cudaMalloc(&J_d, sizeof(double) * lu.nnz_a * warps));
  CUDA_CHECK(cudaMalloc(&a_d, sizeof(double) * lu.nnz_lu * warps));
  CUDA_CHECK(cudaMalloc(&vec_d, sizeof(double) * 8 * nv * warps));
  int* next_d;
  CUDA_CHECK(cudaMalloc(&next_d, sizeof(int)));
  CUDA_CHECK(cudaMemset(next_d, 0, sizeof(int)));

  rosw_warp_kernel<<<l.blocks, l.warps_per_block * ws::kWarp, l.shared_bytes>>>(
      m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, tb, lu, q_d, J_d, a_d,
      vec_d, next_d);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  for (void* p : owned)
    CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaFree(q_d));
  CUDA_CHECK(cudaFree(J_d));
  CUDA_CHECK(cudaFree(a_d));
  CUDA_CHECK(cudaFree(vec_d));
  CUDA_CHECK(cudaFree(next_d));
}

RoswBatchStats rosw_batch(const MechanismView& m, const ThermoView& th,
                          const SparsePattern& pattern, const LuScheduleView& lu, int n, double dt,
                          double* y, const double* P, const double* rho, const double* cp,
                          const RoswBatchOptions& opt) {
  if (n < 0 || !(dt > 0.))
    throw std::invalid_argument("rosw_batch: n < 0 or dt <= 0");
  if (pattern.n != m.ns + 1 || lu.n != m.ns + 1 || lu.nnz_a != pattern.nnz())
    throw std::invalid_argument(
        "rosw_batch: the pattern or the LU schedule is not the mechanism's");
  if (!(opt.rtol > 0.) || !(opt.atol_Y > 0.) || !(opt.atol_T > 0.) || opt.max_steps < 1
      || opt.jacobian_age < 1)
    throw std::invalid_argument("rosw_batch: invalid options");

  if (m.ns > 640 && !opt.warp_per_state)
    throw std::invalid_argument("rosw_batch: too many species for thread-per-state");

  RoswBatchStats stats;
  stats.status.assign(n, rosw_success);
  stats.steps.assign(n, 0);
  stats.rejected.assign(n, 0);
  stats.jacobians.assign(n, 0);
  if (n == 0)
    return stats;

  // Sizes in size_t: n * (ns+1) and nnz * n overflow int at large batches.
  const int ns = m.ns;
  const std::size_t ny = (std::size_t)n * (ns + 1);
  const std::size_t nnz = pattern.nnz();

  double* y_d;
  CUDA_CHECK(cudaMalloc(&y_d, sizeof(double) * ny));
  CUDA_CHECK(cudaMemcpy(y_d, y, sizeof(double) * ny, cudaMemcpyHostToDevice));

  double* rho_d;
  CUDA_CHECK(cudaMalloc(&rho_d, sizeof(double) * n));
  CUDA_CHECK(cudaMemcpy(rho_d, rho, sizeof(double) * n, cudaMemcpyHostToDevice));

  double* P_d;
  CUDA_CHECK(cudaMalloc(&P_d, sizeof(double) * n));
  CUDA_CHECK(cudaMemcpy(P_d, P, sizeof(double) * n, cudaMemcpyHostToDevice));

  double* cp_d;
  CUDA_CHECK(cudaMalloc(&cp_d, sizeof(double) * n));
  CUDA_CHECK(cudaMemcpy(cp_d, cp, sizeof(double) * n, cudaMemcpyHostToDevice));

  int* ptr_d;
  CUDA_CHECK(cudaMalloc(&ptr_d, sizeof(int) * pattern.ptr.size()));
  CUDA_CHECK(cudaMemcpy(ptr_d, pattern.ptr.data(), sizeof(int) * pattern.ptr.size(),
                        cudaMemcpyHostToDevice));

  int* idx_d;
  CUDA_CHECK(cudaMalloc(&idx_d, sizeof(int) * nnz));
  CUDA_CHECK(cudaMemcpy(idx_d, pattern.idx.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));

  RoswBatchDeviceStats* stats_d;
  CUDA_CHECK(cudaMalloc(&stats_d, sizeof(RoswBatchDeviceStats) * n));

  // Thread-per-state: entry-major scratch, entry p of state s at p*n + s.
  double *J_d = nullptr, *a_d = nullptr, *u_d = nullptr;
  if (!opt.warp_per_state) {
    CUDA_CHECK(cudaMalloc(&J_d, sizeof(double) * nnz * n));
    CUDA_CHECK(cudaMalloc(&a_d, sizeof(double) * (std::size_t)lu.nnz_lu * n));
    // the four stages: u_k[j] of state s at (k*(ns+1) + j)*n + s
    CUDA_CHECK(cudaMalloc(&u_d, sizeof(double) * 4 * ny));
  }

  if (opt.warp_per_state)
    run_rosw_warp(m, th, pattern, lu, n, dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d);
  else if (ns <= 32)
    launch_rosw_batch<32>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d, u_d);
  else if (ns <= 64)
    launch_rosw_batch<64>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d, u_d);
  else if (ns <= 128)
    launch_rosw_batch<128>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);
  else if (ns <= 256)
    launch_rosw_batch<256>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);
  else if (ns <= 640)
    launch_rosw_batch<640>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d, u_d);

  // Blocking copies: they wait for the kernel.
  CUDA_CHECK(cudaMemcpy(y, y_d, sizeof(double) * ny, cudaMemcpyDeviceToHost));
  std::vector<RoswBatchDeviceStats> stats_h(n);
  CUDA_CHECK(cudaMemcpy(stats_h.data(), stats_d, sizeof(RoswBatchDeviceStats) * n,
                        cudaMemcpyDeviceToHost));
  for (int s = 0; s < n; ++s) {
    stats.status[s] = stats_h[s].status;
    stats.steps[s] = stats_h[s].steps;
    stats.rejected[s] = stats_h[s].rejected;
    stats.jacobians[s] = stats_h[s].jacobians;
  }

  CUDA_CHECK(cudaFree(y_d));
  CUDA_CHECK(cudaFree(rho_d));
  CUDA_CHECK(cudaFree(P_d));
  CUDA_CHECK(cudaFree(cp_d));
  CUDA_CHECK(cudaFree(ptr_d));
  CUDA_CHECK(cudaFree(idx_d));
  CUDA_CHECK(cudaFree(J_d));
  CUDA_CHECK(cudaFree(a_d));
  CUDA_CHECK(cudaFree(u_d));
  CUDA_CHECK(cudaFree(stats_d));

  return stats;
}
