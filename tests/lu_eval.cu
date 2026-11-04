// GPU side of lu_eval.h: upload, J on the device (batch_jacobian), the device
// LU (batch_lu_setup, batch_lu_solve; LUFactor.cuh), download. Also checks
// batch_lu_factor, the setup from an assembled M = I - gamma J (CVODE's path):
// M is built on the host from the same J as SUNMatScaleAddI does (-gamma J,
// then + 1 on the diagonal), and its factors must equal batch_lu_setup's bit
// for bit.
//
// The device layouts of J and of the LU values are the strides below
// (state-major; entry-major is (1, n), docs/jacobian.md). The downloads reorder to the host
// layouts of lu_eval.h, so test_lu does not change with them. b and x keep the
// batch_rhs layout, state-major, as CVODE's vectors.
#include "lu_eval.h"
#include "Jacobian.cuh"
#include "JacobianPattern.h"
#include "LUFactor.cuh"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <cstring>
#include <stdexcept>

// Host copy of a device array of n states with `nnz` entries each, entry e of
// state s at d[s*state_stride + e*entry_stride], into h[s*nnz + e].
static std::vector<double> download(const double* d, int n, std::size_t nnz,
                                    std::size_t state_stride, std::size_t entry_stride) {
  std::vector<double> raw(static_cast<std::size_t>(n) * nnz), h(raw.size());
  CUDA_CHECK(cudaMemcpy(raw.data(), d, raw.size() * sizeof(double), cudaMemcpyDeviceToHost));
  for (std::size_t s = 0; s < static_cast<std::size_t>(n); ++s)
    for (std::size_t e = 0; e < nnz; ++e)
      h[s * nnz + e] = raw[s * state_stride + e * entry_stride];
  return h;
}

LuEval eval_lu(const MechanismView& m, const ThermoView& th, const SparsePattern& jp,
               const LuScheduleView& lu, const std::vector<double>& y,
               const std::vector<double>& P, const std::vector<double>& rho,
               const std::vector<double>& cp, double gamma, const std::vector<double>& b) {
  LuEval r;
  const int n = static_cast<int>(P.size());
  if (n == 0)
    return r;
  const std::size_t ny = y.size(), bytes_n = n * sizeof(double);
  const std::size_t nnz_j = jp.nnz(), nnz_lu = lu.nnz_lu;

  // Device layouts. Entry e of state s at
  // [s*state_stride + e*entry_stride]: state-major is (nnz, 1), entry-major (1, n).
  const std::size_t j_state = nnz_j, j_entry = 1;
  const std::size_t a_state = nnz_lu, a_entry = 1;

  double *d_y, *d_b, *d_x, *d_J, *d_a, *d_P, *d_rho, *d_cp;
  int *d_ptr, *d_idx, *d_ok;
  CUDA_CHECK(cudaMalloc(&d_y, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_b, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_x, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_J, n * nnz_j * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_a, n * nnz_lu * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_P, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_rho, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_cp, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_ptr, jp.ptr.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_idx, jp.idx.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_ok, n * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_y, y.data(), ny * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), ny * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_P, P.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rho, rho.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cp, cp.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ptr, jp.ptr.data(), jp.ptr.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_idx, jp.idx.data(), jp.idx.size() * sizeof(int), cudaMemcpyHostToDevice));
  // All bytes 0xFF is a NaN: a value the kernels miss fails the comparison.
  CUDA_CHECK(cudaMemset(d_a, 0xFF, n * nnz_lu * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_x, 0xFF, ny * sizeof(double)));

  batch_jacobian(n, d_y, d_P, d_rho, d_cp, m, th, d_ptr, d_idx, d_J, j_state, j_entry);

  batch_lu_setup(n, lu, gamma, d_J, j_state, j_entry, d_a, a_state, a_entry, d_ok);
  batch_lu_solve(n, lu, d_a, a_state, a_entry, d_b, d_x);
  CUDA_CHECK(cudaDeviceSynchronize());   // reports execution errors here

  r.J = download(d_J, n, nnz_j, j_state, j_entry);
  r.lu = download(d_a, n, nnz_lu, a_state, a_entry);
  r.x.resize(ny);
  CUDA_CHECK(cudaMemcpy(r.x.data(), d_x, ny * sizeof(double), cudaMemcpyDeviceToHost));
  r.pivot_ok.resize(n);
  CUDA_CHECK(cudaMemcpy(r.pivot_ok.data(), d_ok, n * sizeof(int), cudaMemcpyDeviceToHost));
  {
    std::vector<double> M(r.J.size());
    for (std::size_t s = 0; s < static_cast<std::size_t>(n); ++s)
      for (int row = 0; row < jp.n; ++row)
        for (int e = jp.ptr[row]; e < jp.ptr[row + 1]; ++e) {
          const double v = -gamma * r.J[s * nnz_j + e];
          M[s * nnz_j + e] = (jp.idx[e] == row) ? v + 1. : v;
        }
    double* d_M;
    CUDA_CHECK(cudaMalloc(&d_M, M.size() * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_M, M.data(), M.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_a, 0xFF, n * nnz_lu * sizeof(double)));
    batch_lu_factor(n, lu, d_M, nnz_j, 1, d_a, a_state, a_entry);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<double> a2 = download(d_a, n, nnz_lu, a_state, a_entry);
    CUDA_CHECK(cudaFree(d_M));
    if (std::memcmp(a2.data(), r.lu.data(), a2.size() * sizeof(double)) != 0)
      throw std::runtime_error("batch_lu_factor and batch_lu_setup give different factors");
  }
  for (double* p : {d_y, d_b, d_x, d_J, d_a, d_P, d_rho, d_cp})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {d_ptr, d_idx, d_ok})
    CUDA_CHECK(cudaFree(p));
  return r;
}
