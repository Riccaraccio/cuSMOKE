// GPU side of thermo_eval.h: the evaluation kernel and its host wrapper.
#include "thermo_eval.h"
#include "ThermoDevice.cuh"
#include "cuCommon.cuh"
#include <cstddef>

__global__ void compute_properties (ThermoView t, const double* Ts, int nT,
                                    double* cpoR, double* hoRT,
                                    double* soR, double* goRT)
{
  const int tid = blockIdx.x*blockDim.x + threadIdx.x;
  if (tid >= nT)
    return;

  const double T = Ts[tid];
  const double invT = 1.0/T;
  const double lnT = std::log(T);

  for (int k=0; k<t.ns; k++) {
    // Widen before multiplying: k*nT in int overflows once ns*nT > 2^31.
    const std::size_t idx = static_cast<std::size_t>(k)*nT + tid;
    const double* a = nasa_coeffs(t, k, T);
    cpoR[idx] = cp_over_R(a, T);
    hoRT[idx] = h_over_RT(a, T, invT);
    soR[idx]  = s_over_R(a, T, lnT);
    goRT[idx] = g_over_RT(a, T, invT, lnT);
  }
}

ThermoResults eval_thermo(const ThermoView& th, const std::vector<double>& T) {
  const int nT = static_cast<int>(T.size());
  const std::size_t n = static_cast<std::size_t>(th.ns) * nT;  // per property
  ThermoResults r;
  if (nT == 0)
    return r;
  r.cp.resize(n);
  r.h.resize(n);
  r.s.resize(n);
  r.g.resize(n);

  // One allocation: T, then cp, h, s, g.
  double* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, (nT + 4 * n) * sizeof(double)));
  double* d_T = d;
  double* d_cp = d_T + nT;
  double* d_h = d_cp + n;
  double* d_s = d_h + n;
  double* d_g = d_s + n;
  CUDA_CHECK(cudaMemcpy(d_T, T.data(), nT * sizeof(double), cudaMemcpyHostToDevice));

  const int block = 128;
  const int grid = (nT + block - 1) / block;
  compute_properties<<<grid, block>>>(th, d_T, nT, d_cp, d_h, d_s, d_g);
  CUDA_CHECK(cudaGetLastError());  // launch errors; the first copy reports execution errors

  CUDA_CHECK(cudaMemcpy(r.cp.data(), d_cp, n * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.h.data(), d_h, n * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.s.data(), d_s, n * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.g.data(), d_g, n * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d));
  return r;
}
