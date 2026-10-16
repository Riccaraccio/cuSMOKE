#include "table_check.h"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"

#include <cuda_runtime.h>

// Copies one table. A grid-stride loop, so any grid covers any length.
template <typename T>
__global__ void copy_table(const T* __restrict__ src, T* __restrict__ dst, int n) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    dst[i] = src[i];
}

template <typename T>
static std::vector<T> copy_back_impl(const T* d_table, std::size_t n) {
  std::vector<T> h(n);
  if (n == 0)
    return h;
  T* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(T)));
  const int threads = 128;
  copy_table<<<static_cast<int>((n + threads - 1) / threads), threads>>>(d_table, d_out,
                                                                         static_cast<int>(n));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_out));
  return h;
}

std::vector<double> copy_back(const double* d_table, std::size_t n) {
  return copy_back_impl(d_table, n);
}

std::vector<int> copy_back(const int* d_table, std::size_t n) {
  return copy_back_impl(d_table, n);
}

bool round_trip_all(const MechanismView& v, const MechanismTables& t) {
  bool ok = true;
  ok &= round_trip("lnA",          v.lnA,          t.lnA);
  ok &= round_trip("beta",         v.beta,         t.beta);
  ok &= round_trip("EoverR",       v.EoverR,       t.EoverR);
  ok &= round_trip("reac_ptr",     v.reac_ptr,     t.reac_ptr);
  ok &= round_trip("reac_idx",     v.reac_idx,     t.reac_idx);
  ok &= round_trip("reac_nu",      v.reac_nu,      t.reac_nu);
  ok &= round_trip("prod_ptr",     v.prod_ptr,     t.prod_ptr);
  ok &= round_trip("prod_idx",     v.prod_idx,     t.prod_idx);
  ok &= round_trip("prod_nu",      v.prod_nu,      t.prod_nu);
  ok &= round_trip("reversible",   v.reversible,   t.reversible);
  ok &= round_trip("tb_rxn",       v.tb_rxn,       t.tb_rxn);
  ok &= round_trip("tb_ptr",       v.tb_ptr,       t.tb_ptr);
  ok &= round_trip("tb_idx",       v.tb_idx,       t.tb_idx);
  ok &= round_trip("tb_eff",       v.tb_eff,       t.tb_eff);
  ok &= round_trip("fo_rxn",       v.fo_rxn,       t.fo_rxn);
  ok &= round_trip("fo_type",      v.fo_type,      t.fo_type);
  ok &= round_trip("fo_lnA",       v.fo_lnA,       t.fo_lnA);
  ok &= round_trip("fo_beta",      v.fo_beta,      t.fo_beta);
  ok &= round_trip("fo_EoverR",    v.fo_EoverR,    t.fo_EoverR);
  ok &= round_trip("fo_par",       v.fo_par,       t.fo_par);
  ok &= round_trip("fo_ptr",       v.fo_ptr,       t.fo_ptr);
  ok &= round_trip("fo_idx",       v.fo_idx,       t.fo_idx);
  ok &= round_trip("fo_eff",       v.fo_eff,       t.fo_eff);
  ok &= round_trip("plog_rxn",     v.plog_rxn,     t.plog_rxn);
  ok &= round_trip("plog_ptr",     v.plog_ptr,     t.plog_ptr);
  ok &= round_trip("plog_lnP",     v.plog_lnP,     t.plog_lnP);
  ok &= round_trip("plog_lev_ptr", v.plog_lev_ptr, t.plog_lev_ptr);
  ok &= round_trip("plog_lnA",     v.plog_lnA,     t.plog_lnA);
  ok &= round_trip("plog_beta",    v.plog_beta,    t.plog_beta);
  ok &= round_trip("plog_EoverR",  v.plog_EoverR,  t.plog_EoverR);
  return ok;
}

bool round_trip_all(const ThermoView& v, const ThermoTables& t) {
  bool ok = true;
  ok &= round_trip("nasa_low",  v.nasa_low,  t.nasa_low);
  ok &= round_trip("nasa_high", v.nasa_high, t.nasa_high);
  ok &= round_trip("T_low",     v.T_low,     t.T_low);
  ok &= round_trip("T_mid",     v.T_mid,     t.T_mid);
  ok &= round_trip("T_high",    v.T_high,    t.T_high);
  ok &= round_trip("MW",        v.MW,        t.MW);
  return ok;
}
