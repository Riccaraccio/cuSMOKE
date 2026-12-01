// GPU side of warp_batch_eval.h: option A's thread-per-state kernels and
// WarpBatch on the same states.
#include "warp_batch_eval.h"
#include "Jacobian.cuh"
#include "JacobianPattern.h"
#include "LUFactor.cuh"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "Reactor.cuh"
#include "ReactorDevice.cuh"
#include "ThermoView.cuh"
#include "WarpBatch.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// device_batch_reactor_rhs with radiation, one thread per state (written
// before batch_rhs took a Radiation; it does the same).
template <int MaxNs>
__global__ void rhs_rad_kernel(const int n, const double* y, double* dy, const double* P,
                               const double* rho, const double* cp, const MechanismView m,
                               const ThermoView th, const Radiation rad) {
  const std::size_t s = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= (std::size_t)n)
    return;
  const std::size_t nv = m.ns + 1;
  device_batch_reactor_rhs<MaxNs>(0., y + s * nv, dy + s * nv, P[s], rho[s], cp[s], m, th, 1, 1,
                                  rad);
}

void rhs_rad(const int n, const double* y, double* dy, const double* P, const double* rho,
             const double* cp, const MechanismView& m, const ThermoView& th,
             const Radiation& rad) {
  const int block = 64, grid = (n + block - 1) / block;
  if (m.ns <= 32)
    rhs_rad_kernel<32><<<grid, block>>>(n, y, dy, P, rho, cp, m, th, rad);
  else if (m.ns <= 64)
    rhs_rad_kernel<64><<<grid, block>>>(n, y, dy, P, rho, cp, m, th, rad);
  else if (m.ns <= 128)
    rhs_rad_kernel<128><<<grid, block>>>(n, y, dy, P, rho, cp, m, th, rad);
  else if (m.ns <= 256)
    rhs_rad_kernel<256><<<grid, block>>>(n, y, dy, P, rho, cp, m, th, rad);
  else if (m.ns <= 640)
    rhs_rad_kernel<640><<<grid, block>>>(n, y, dy, P, rho, cp, m, th, rad);
  else
    throw std::invalid_argument("rhs_rad: too many species");
  CUDA_CHECK(cudaGetLastError());
}

// M = I - gamma J in the pattern of J, state-major, as CVODE forms it
// (SUNMatScaleAddI). diag[e] = 1 if entry e is on the diagonal.
__global__ void newton_matrix_kernel(const std::size_t total, const int nnz, const double* J,
                                     const double gamma, const int* diag, double* M) {
  const std::size_t i = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total)
    M[i] = -gamma * J[i] + (diag[i % nnz] ? 1. : 0.);
}

void newton_matrix(const int n, const int nnz, const double* J, const double gamma,
                   const int* diag, double* M) {
  const std::size_t total = (std::size_t)n * nnz;
  const int block = 256;
  newton_matrix_kernel<<<(unsigned)((total + block - 1) / block), block>>>(total, nnz, J, gamma,
                                                                           diag, M);
  CUDA_CHECK(cudaGetLastError());
}

template <class T>
T* dev(std::size_t count) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, sizeof(T) * (count > 0 ? count : 1)));
  // All bytes 0xFF: NaN for doubles, so an entry a kernel misses shows.
  CUDA_CHECK(cudaMemset(d, 0xFF, sizeof(T) * (count > 0 ? count : 1)));
  return d;
}

template <class T>
T* up(const std::vector<T>& h) {
  T* d = dev<T>(h.size());
  CUDA_CHECK(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
  return d;
}

template <class T>
std::vector<T> down(const T* d, std::size_t count) {
  std::vector<T> h(count);
  CUDA_CHECK(cudaMemcpy(h.data(), d, sizeof(T) * count, cudaMemcpyDeviceToHost));
  return h;
}

std::vector<int> diagonal_flags(const SparsePattern& jp) {
  std::vector<int> d(jp.nnz(), 0);
  for (int i = 0; i < jp.n; ++i)
    for (int e = jp.ptr[i]; e < jp.ptr[i + 1]; ++e)
      if (jp.idx[e] == i)
        d[e] = 1;
  return d;
}

}  // namespace

WarpEval eval_warp_batch(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
                         const LuScheduleView& lu, const int lanes, const std::vector<double>& y,
                         const std::vector<double>& P, const std::vector<double>& rho,
                         const std::vector<double>& cp, const Radiation& rad, const double gamma,
                         const std::vector<double>& b) {
  const int n = (int)P.size();
  const std::size_t nv = m.ns + 1, ny = (std::size_t)n * nv, nnz = jp.nnz();
  const std::size_t nJ = (std::size_t)n * nnz, nlu = (std::size_t)n * lu.nnz_lu;
  const WarpBatch wb(m, th, jp, lu, lanes);  // throws first if the lanes do not fit

  double *y_d = up(y), *P_d = up(P), *rho_d = up(rho), *cp_d = up(cp), *b_d = up(b);
  int *ptr_d = up(jp.ptr), *idx_d = up(jp.idx), *diag_d = up(diagonal_flags(jp));
  double *f_t = dev<double>(ny), *f_w = dev<double>(ny), *fr_t = dev<double>(ny),
         *fr_w = dev<double>(ny);
  double *J_t = dev<double>(nJ), *J_w = dev<double>(nJ), *M = dev<double>(nJ);
  double *a_t = dev<double>(nlu), *a_w = dev<double>(nlu), *pinv = dev<double>(ny);
  double *x_t = dev<double>(ny), *x_w = dev<double>(ny), *x_i = dev<double>(ny);
  int *ok_t = dev<int>(n), *ok_w = dev<int>(n);
  double *a_f = dev<double>(nlu), *pinv_f = dev<double>(ny), *x_fw = dev<double>(ny),
         *x_ft = dev<double>(ny);
  int *ok_fw = dev<int>(n), *ok_ft = dev<int>(n);

  batch_rhs(0., n, y_d, f_t, P_d, rho_d, cp_d, m, th);
  wb.rhs(0., n, y_d, f_w, P_d, rho_d, cp_d);
  rhs_rad(n, y_d, fr_t, P_d, rho_d, cp_d, m, th, rad);
  wb.rhs(0., n, y_d, fr_w, P_d, rho_d, cp_d, rad);

  batch_jacobian(n, y_d, P_d, rho_d, cp_d, m, th, ptr_d, idx_d, J_t, nnz, 1);
  wb.jacobian(n, y_d, P_d, rho_d, cp_d, J_w);

  newton_matrix(n, (int)nnz, J_t, gamma, diag_d, M);
  batch_lu_factor(n, lu, M, nnz, 1, a_t, 1, n, ok_t);
  batch_lu_solve(n, lu, a_t, 1, n, b_d, x_t);
  wb.lu_factor(n, M, a_w, pinv, ok_w);
  wb.lu_solve(n, a_w, pinv, b_d, x_w);
  CUDA_CHECK(cudaMemcpy(x_i, b_d, sizeof(double) * ny, cudaMemcpyDeviceToDevice));
  wb.lu_solve(n, a_w, pinv, x_i, x_i);
  wb.lu_setup(n, gamma, J_t, a_f, pinv_f, ok_fw);
  wb.lu_solve(n, a_f, pinv_f, b_d, x_fw);
  batch_lu_setup(n, lu, gamma, J_t, nnz, 1, a_f, 1, n, ok_ft);
  batch_lu_solve(n, lu, a_f, 1, n, b_d, x_ft);
  CUDA_CHECK(cudaDeviceSynchronize());  // reports execution errors here

  WarpEval r;
  r.f_t = down(f_t, ny);
  r.f_w = down(f_w, ny);
  r.fr_t = down(fr_t, ny);
  r.fr_w = down(fr_w, ny);
  r.J_t = down(J_t, nJ);
  r.J_w = down(J_w, nJ);
  r.x_t = down(x_t, ny);
  r.x_w = down(x_w, ny);
  r.ok_t = down(ok_t, n);
  r.ok_w = down(ok_w, n);
  const std::vector<double> xi = down(x_i, ny);
  r.in_place_same = std::memcmp(xi.data(), r.x_w.data(), sizeof(double) * ny) == 0;
  r.x_fw = down(x_fw, ny);
  r.x_ft = down(x_ft, ny);
  r.ok_fw = down(ok_fw, n);
  r.ok_ft = down(ok_ft, n);

  for (double* p : {y_d, P_d, rho_d, cp_d, b_d, f_t, f_w, fr_t, fr_w, J_t, J_w, M, a_t, a_w, pinv,
                    x_t, x_w, x_i, a_f, pinv_f, x_fw, x_ft})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {ptr_d, idx_d, diag_d, ok_t, ok_w, ok_fw, ok_ft})
    CUDA_CHECK(cudaFree(p));
  return r;
}

WarpTimes time_warp_batch(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
                          const LuScheduleView& lu, const int lanes, const std::vector<double>& y,
                          const std::vector<double>& P, const std::vector<double>& rho,
                          const std::vector<double>& cp, const double gamma, const int reps) {
  const int n = (int)P.size();
  const std::size_t nv = m.ns + 1, ny = (std::size_t)n * nv, nnz = jp.nnz();
  const std::size_t nJ = (std::size_t)n * nnz, nlu = (std::size_t)n * lu.nnz_lu;
  const WarpBatch wb(m, th, jp, lu, lanes);

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  auto time = [&](auto&& call) {
    call();  // warm-up
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i)
      call();
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return (double)ms / reps;
  };

  WarpTimes t{};
  double *y_d = up(y), *P_d = up(P), *rho_d = up(rho), *cp_d = up(cp);
  int *ptr_d = up(jp.ptr), *idx_d = up(jp.idx), *diag_d = up(diagonal_flags(jp));
  double* f = dev<double>(ny);
  t.rhs[0] = time([&] { batch_rhs(0., n, y_d, f, P_d, rho_d, cp_d, m, th); });
  t.rhs[1] = time([&] { wb.rhs(0., n, y_d, f, P_d, rho_d, cp_d); });

  // Jacobian: two buffers of n * nnz(J); the second becomes M.
  double *Je = dev<double>(nJ), *Js = dev<double>(nJ);
  t.jac[0] = time([&] {
    batch_jacobian(n, y_d, P_d, rho_d, cp_d, m, th, ptr_d, idx_d, Je, 1, n);
    entry_to_state_major(n, nnz, Je, n, Js);
  });
  t.jac[1] = time([&] { wb.jacobian(n, y_d, P_d, rho_d, cp_d, Js); });
  CUDA_CHECK(cudaFree(Je));
  double* M = Js;
  newton_matrix(n, (int)nnz, Js, gamma, diag_d, M);  // elementwise, in place

  // LU: one factor buffer, thread then warp.
  double *a = dev<double>(nlu), *pinv = dev<double>(ny), *x = dev<double>(ny);
  int* ok = dev<int>(n);
  t.fac[0] = time([&] { batch_lu_factor(n, lu, M, nnz, 1, a, 1, n, ok); });
  t.sol[0] = time([&] { batch_lu_solve(n, lu, a, 1, n, f, x); });
  t.fac[1] = time([&] { wb.lu_factor(n, M, a, pinv, ok); });
  t.sol[1] = time([&] { wb.lu_solve(n, a, pinv, f, x); });
  CUDA_CHECK(cudaDeviceSynchronize());

  for (double* p : {y_d, P_d, rho_d, cp_d, f, Js, a, pinv, x})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {ptr_d, idx_d, diag_d, ok})
    CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return t;
}
