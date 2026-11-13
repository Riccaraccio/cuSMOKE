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
#include "ThermoDevice.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cuda_runtime.h>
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
                                double* rhs, double* u, double t, const double* y, double h,
                                double* y_new, double* err) {
  namespace rw = ros34pw2_device;
  double z[MaxNs + 1];
  for (int i = 0; i < 4; ++i) {
    const double* f = (i == 0) ? f0 : rhs;
    if (i > 0) {
      for (int j = 0; j < n; ++j) {
        double Yj = y[j];
        for (int k = 0; k < i; ++k)
          Yj += rw::a[i * 4 + k] * u[k * n + j];
        y_new[j] = Yj;
      }
      device_batch_reactor_rhs<MaxNs>(t, y_new, rhs, P, rho, cp, m, th, 1, 1);
    }

    for (int j = 0; j < n; ++j) {
      double r = h * rw::GAMMA * f[j];
      for (int k = 0; k < i; ++k)
        r += rw::GAMMA * rw::c[i * 4 + k] * u[k * n + j];
      rhs[j] = r;
    }
    solve_lu(lu, a, nstates, rhs, u + i * n, 1, z, 1);
  }

  for (int j = 0; j < n; ++j) {
    double Yj = y[j], ej = 0.;
    for (int k = 0; k < 4; ++k) {
      Yj += rw::m[k] * u[k * n + j];
      ej += rw::e[k] * u[k * n + j];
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
                                      const LuScheduleView lu, double* __restrict__ a) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;

  RoswBatchDeviceStats stats = {rosw_success, 0, 0, 0};
  const double span = t1 - t0;
  const int ns = m.ns;
  const double h_max = (o.h_max > 0.) ? std::fmin(o.h_max, span) : span;
  const int jacobian_age = o.jacobian_age;
  const double eps = DBL_EPSILON;

  double y_new[MaxNs + 1], err[MaxNs + 1], rhs[MaxNs + 1], u[4 * (MaxNs + 1)];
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
  int age = jacobian_age;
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

    if (age >= jacobian_age) {
      age = 0;
      device_batch_reactor_jacobian<MaxNs>(ys, 1, P, rho, cp, m, th, ptr, idx, Js, n);
      ++stats.jacobians;
    }

    stats.status = rosw_singular_matrix;
    if (factor_device(Js, ros34pw2_device::GAMMA * hs, lu, n, n, a + s))
      stats.status = rosw_step_device<MaxNs>(m, th, lu, a + s, P, rho, cp, ns + 1, n, f0, rhs, u, t,
                                             ys, hs, y_new, err);
    const double E =
        (stats.status == rosw_success) ? rosw_norm_device(ns + 1, err, ys, y_new, o) : INFINITY;

    if (E <= 1.) {
      t = last ? t1 : t + hs;
      for (int j = 0; j < ns + 1; ++j)
        ys[j] = y_new[j];
      ++stats.steps;
      ++age;
      if (t < t1)
        device_batch_reactor_rhs<MaxNs>(t, ys, f0, P, rho, cp, m, th, 1, 1);
      const double fac = (E > 0.) ? ros34pw2_device::SAFETY * rcbrt(E) : ros34pw2_device::FAC_MAX;
      h = hs * clmp(fac, ros34pw2_device::FAC_MIN, grow ? ros34pw2_device::FAC_MAX : 1.);
      grow = true;
    } else {
      ++stats.rejected;
      if (stats.status == rosw_success)
        h = hs * fmax(ros34pw2_device::FAC_MIN, ros34pw2_device::SAFETY * rcbrt(E));
      else
        h = hs * ros34pw2_device::FAC_FAIL;

      if (age > 0)
        age = jacobian_age;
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
                       double* cp, int* ptr, int* idx, double* J, LuScheduleView lu, double* a) {
  const int block = block_size_for(rosw_integrate_kernel<MaxNs>, n);
  const int grid = (n + block - 1) / block;
  rosw_integrate_kernel<MaxNs>
      <<<grid, block>>>(m, th, n, t0, t1, y, o, status, P, rho, cp, ptr, idx, J, lu, a);
  CUDA_CHECK(cudaGetLastError());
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

  if (m.ns > 640)
    throw std::invalid_argument("rosw_batch: too many species");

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

  // Entry-major scratch: entry p of state s at p*n + s.
  double* J_d;
  CUDA_CHECK(cudaMalloc(&J_d, sizeof(double) * nnz * n));

  double* a_d;
  CUDA_CHECK(cudaMalloc(&a_d, sizeof(double) * (std::size_t)lu.nnz_lu * n));

  RoswBatchDeviceStats* stats_d;
  CUDA_CHECK(cudaMalloc(&stats_d, sizeof(RoswBatchDeviceStats) * n));

  if (ns <= 32)
    launch_rosw_batch<32>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d);
  else if (ns <= 64)
    launch_rosw_batch<64>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                          lu, a_d);
  else if (ns <= 128)
    launch_rosw_batch<128>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d);
  else if (ns <= 256)
    launch_rosw_batch<256>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d);
  else if (ns <= 640)
    launch_rosw_batch<640>(m, th, n, 0., dt, y_d, opt, stats_d, P_d, rho_d, cp_d, ptr_d, idx_d, J_d,
                           lu, a_d);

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
  CUDA_CHECK(cudaFree(stats_d));

  return stats;
}
