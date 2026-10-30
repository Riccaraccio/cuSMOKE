// GPU side of jacobian_eval.h: upload, device Jacobian, download.
//
// Skeleton for M3.4: the transfers are done; the launch of your Jacobian is
// the TODO below. Until then eval_jacobian returns an empty vector and
// test_jacobian reports "not implemented" (its ctest entries are DISABLED).
#include "jacobian_eval.h"
#include "JacobianPattern.h"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cstddef>

std::vector<double> eval_jacobian(const MechanismView& m, const ThermoView& th,
                                  const SparsePattern& pattern, const std::vector<double>& y,
                                  const std::vector<double>& P, const std::vector<double>& rho,
                                  const std::vector<double>& cp) {
  const int n = static_cast<int>(P.size());
  if (n == 0)
    return {};
  const std::size_t ny = y.size(), bytes_n = n * sizeof(double);
  const std::size_t nnz = pattern.nnz(), nJ = nnz * n;

  double *d_y, *d_J, *d_P, *d_rho, *d_cp;
  int *d_ptr, *d_idx;
  CUDA_CHECK(cudaMalloc(&d_y, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_J, nJ * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_P, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_rho, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_cp, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_ptr, pattern.ptr.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_idx, pattern.idx.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_y, y.data(), ny * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_P, P.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rho, rho.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cp, cp.data(), bytes_n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ptr, pattern.ptr.data(), pattern.ptr.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_idx, pattern.idx.data(), pattern.idx.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  // All bytes 0xFF is a NaN: an entry the kernel misses fails the comparison.
  CUDA_CHECK(cudaMemset(d_J, 0xFF, nJ * sizeof(double)));

  // TODO(M3.4): launch your batch Jacobian here, e.g.
  //   batch_jacobian(n, d_y, d_J, d_P, d_rho, d_cp, m, th, d_ptr, d_idx);
  // and delete the `implemented` flag. If your device layout of J is not
  // J[s*nnz + e] (entry-major J[e*n + s] coalesces better, docs/jacobian.md),
  // reorder after the download so the test gets the host layout.
  const bool implemented = false;
  (void)m;
  (void)th;
  CUDA_CHECK(cudaDeviceSynchronize());   // reports execution errors here

  std::vector<double> J;
  if (implemented) {
    J.resize(nJ);
    CUDA_CHECK(cudaMemcpy(J.data(), d_J, nJ * sizeof(double), cudaMemcpyDeviceToHost));
  }
  for (double* p : {d_y, d_J, d_P, d_rho, d_cp})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {d_ptr, d_idx})
    CUDA_CHECK(cudaFree(p));
  return J;
}
