// GPU side of rhs_eval.h: upload, batch_rhs, download.
#include "rhs_eval.h"
#include "Reactor.cuh"
#include "cuCommon.cuh"
#include <cstddef>

std::vector<double> eval_reactor_rhs(const MechanismView& m, const ThermoView& th,
                                     const std::vector<double>& y, const std::vector<double>& P,
                                     const std::vector<double>& rho,
                                     const std::vector<double>& cp, const Radiation& rad) {
  const int n = static_cast<int>(P.size());
  if (n == 0)
    return {};
  const std::size_t ny = y.size(), bytes_n = n * sizeof(double);

  double *d_y, *d_dy, *d_P, *d_rho, *d_cp;
  CUDA_CHECK(cudaMalloc(&d_y, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_dy, ny * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_P, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_rho, bytes_n));
  CUDA_CHECK(cudaMalloc(&d_cp, bytes_n));
  CUDA_CHECK(cudaMemcpy(d_y, y.data(), ny * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_P, P.data(), bytes_n, cudaMemcpyHostToDevice));
  const bool variable = rho.empty() && cp.empty();
  if (!variable) {
    CUDA_CHECK(cudaMemcpy(d_rho, rho.data(), bytes_n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cp, cp.data(), bytes_n, cudaMemcpyHostToDevice));
  }
  // All bytes 0xFF is a NaN: an entry the kernel misses fails the comparison.
  CUDA_CHECK(cudaMemset(d_dy, 0xFF, ny * sizeof(double)));

  batch_rhs(0., n, d_y, d_dy, d_P, variable ? nullptr : d_rho, variable ? nullptr : d_cp, m, th,
            rad);
  CUDA_CHECK(cudaDeviceSynchronize());  // reports execution errors here

  std::vector<double> dy(ny);
  CUDA_CHECK(cudaMemcpy(dy.data(), d_dy, ny * sizeof(double), cudaMemcpyDeviceToHost));
  for (double* p : {d_y, d_dy, d_P, d_rho, d_cp})
    CUDA_CHECK(cudaFree(p));
  return dy;
}
