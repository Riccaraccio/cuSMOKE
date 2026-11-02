// GPU side of lu_eval.h: upload, J on the device, the device LU, download.
//
// Skeleton for M3.5: the transfers and the Jacobian are done; your LU is the
// TODO below. Until then eval_lu returns J only and test_lu reports "not
// implemented" (its ctest entries are DISABLED).
//
// The device layouts of J and of the LU values are yours to choose (M3.5,
// docs/jacobian.md): set the strides below. The downloads reorder to the host
// layouts of lu_eval.h, so test_lu does not change with them. b and x keep the
// batch_rhs layout, state-major, as CVODE's vectors.
#include "lu_eval.h"
#include "Jacobian.cuh"
#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "cuCommon.cuh"
#include <cstddef>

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

  // Device layouts (M3.5: your choice). Entry e of state s at
  // [s*state_stride + e*entry_stride]: state-major is (nnz, 1), entry-major (1, n).
  const std::size_t j_state = nnz_j, j_entry = 1;
  const std::size_t a_state = nnz_lu, a_entry = 1;

  double *d_y, *d_b, *d_x, *d_J, *d_a, *d_P, *d_rho, *d_cp;
  int *d_ptr, *d_idx;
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

  // TODO(M3.5): your device LU, with the schedule `lu` (LuScheduleView):
  //   1. assemble a = P (I - gamma J) P^T in lu order from d_J: zero every
  //      position (the fill), a[from_a[e]] = -gamma J[e], then a[diag[i]] += 1
  //   2. factor a in place by the schedule (LuSymbolic in JacobianPattern.h,
  //      tests/lu_reference.h on the CPU)
  //   3. solve with d_b into d_x, in unpermuted indices
  // then delete the `implemented` flag.
  const bool implemented = false;
  (void)gamma;
  CUDA_CHECK(cudaDeviceSynchronize());   // reports execution errors here

  r.J = download(d_J, n, nnz_j, j_state, j_entry);
  if (implemented) {
    r.lu = download(d_a, n, nnz_lu, a_state, a_entry);
    r.x.resize(ny);
    CUDA_CHECK(cudaMemcpy(r.x.data(), d_x, ny * sizeof(double), cudaMemcpyDeviceToHost));
  }
  for (double* p : {d_y, d_b, d_x, d_J, d_a, d_P, d_rho, d_cp})
    CUDA_CHECK(cudaFree(p));
  for (int* p : {d_ptr, d_idx})
    CUDA_CHECK(cudaFree(p));
  return r;
}
