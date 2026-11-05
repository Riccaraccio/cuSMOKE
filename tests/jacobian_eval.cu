// GPU side of jacobian_eval.h: upload, device Jacobian (batch_jacobian,
// Jacobian.cuh), download. The Jacobian is computed in both layouts,
// state-major (what the test reads) and entry-major, which must agree bit for
// bit: the strides change where entries go, not how they are computed. The
// entry-major one is also copied to state-major with entry_to_state_major
// (CVODE's path, CvodeBatch.cu), which must give the state-major one exactly.
#include "jacobian_eval.h"
#include "Jacobian.cuh"
#include "JacobianPattern.h"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cstddef>
#include <cstring>
#include <stdexcept>

std::vector<double> eval_jacobian(const MechanismView& m, const ThermoView& th,
                                  const SparsePattern& pattern, const std::vector<double>& y,
                                  const std::vector<double>& P, const std::vector<double>& rho,
                                  const std::vector<double>& cp) {
  const int n = static_cast<int>(P.size());
  if (n == 0)
    return {};
  const std::size_t ny = y.size(), bytes_n = n * sizeof(double);
  const std::size_t nnz = pattern.nnz(), nJ = nnz * n;

  double *d_y, *d_J, *d_Je, *d_Jt, *d_P, *d_rho, *d_cp;
  int *d_ptr, *d_idx;
  CUDA_CHECK(cudaMalloc(&d_y, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_J, nJ * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_Je, nJ * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_Jt, nJ * sizeof(double)));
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
  CUDA_CHECK(cudaMemset(d_Je, 0xFF, nJ * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_Jt, 0xFF, nJ * sizeof(double)));

  batch_jacobian(n, d_y, d_P, d_rho, d_cp, m, th, d_ptr, d_idx, d_J, nnz, 1);   // J[s*nnz + e]
  batch_jacobian(n, d_y, d_P, d_rho, d_cp, m, th, d_ptr, d_idx, d_Je, 1, n);   // J[e*n + s]
  entry_to_state_major(n, nnz, d_Je, n, d_Jt);                                   // J[s*nnz + e]
  CUDA_CHECK(cudaDeviceSynchronize());   // reports execution errors here

  std::vector<double> J(nJ), Je(nJ), Jt(nJ);
  CUDA_CHECK(cudaMemcpy(J.data(), d_J, nJ * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(Je.data(), d_Je, nJ * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(Jt.data(), d_Jt, nJ * sizeof(double), cudaMemcpyDeviceToHost));
  for (double* p : {d_y, d_J, d_Je, d_Jt, d_P, d_rho, d_cp})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {d_ptr, d_idx})
    CUDA_CHECK(cudaFree(p));

  for (std::size_t s = 0; s < static_cast<std::size_t>(n); ++s)
    for (std::size_t e = 0; e < nnz; ++e)
      if (std::memcmp(&J[s * nnz + e], &Je[e * n + s], sizeof(double)) != 0)
        throw std::runtime_error("batch_jacobian: entry-major and state-major layouts differ");
  if (std::memcmp(J.data(), Jt.data(), nJ * sizeof(double)) != 0)
    throw std::runtime_error("entry_to_state_major: the copy differs from the state-major J");
  return J;
}
