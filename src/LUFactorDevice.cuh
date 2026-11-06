#pragma once
// Fixed-pattern sparse LU of the Newton matrix M = I - gamma J for one state,
// on the device (M3.5): assemble, factor, solve, by the schedule of
// LuSymbolic (JacobianPattern.h) uploaded as a LuScheduleView. The same
// arithmetic as tests/lu_reference.h, which test_lu checks it against.
// Design: docs/jacobian.md, "Elimination schedule" and "Checking the device LU".
//
// Each function works on one state through pointers and strides, so the
// caller picks the layout and the thread mapping: with thread-per-state and
// entry-major arrays (entry p of state s at p*n + s) pass the state's base
// pointer and stride n; state-major, stride 1. Every index is the schedule's:
// a holds L + U of B = P M P^T in lu order (L's unit diagonal not stored,
// U's diagonal at diag[i]); b and x are in the unpermuted order of y.
//
// No pivoting: factor_lu reports a zero or non-finite pivot, and the caller
// decides (an integrator rejects the step and retries with a smaller one).
//
// Header-only by project rule: include it from the .cu that defines the kernel.

#include "LuScheduleView.cuh"
#include <cstddef>

// a = P (I - gamma J) P^T in lu order, one state. J: entry e of the
// Jacobian pattern at J[e*j_stride]. a: position p at a[p*a_stride];
// every position is written (the fill becomes 0). The ordering is symmetric,
// so A's diagonal lands on lu's diagonal: the identity goes to diag[i].
__device__ inline void assemble_lu(const LuScheduleView& lu, double gamma,
                                   const double* __restrict__ J, std::size_t j_stride,
                                   double* __restrict__ a, std::size_t a_stride) {
  for (int p = 0; p < lu.nnz_lu; ++p)
    a[(std::size_t)p * a_stride] = 0.;
  for (int e = 0; e < lu.nnz_a; ++e)
    a[(std::size_t)lu.from_a[e] * a_stride] = -gamma * J[(std::size_t)e * j_stride];
  for (int i = 0; i < lu.n; ++i)
    a[(std::size_t)lu.diag[i] * a_stride] += 1.;
}

// a = P M P^T in lu order from a matrix M already assembled in the Jacobian
// pattern (entry e at M[e*m_stride]; e.g. I - gamma J formed by CVODE in a
// SUNMatrix_cuSparse). Every position is written (the fill becomes 0).
__device__ inline void scatter_lu(const LuScheduleView& lu, const double* __restrict__ M,
                                  std::size_t m_stride, double* __restrict__ a,
                                  std::size_t a_stride) {
  for (int p = 0; p < lu.nnz_lu; ++p)
    a[(std::size_t)p * a_stride] = 0.;
  for (int e = 0; e < lu.nnz_a; ++e)
    a[(std::size_t)lu.from_a[e] * a_stride] = M[(std::size_t)e * m_stride];
}

// In-place LU of a, row by row (Doolittle, IKJ):
//   for each row i, for each (i, k) left of the diagonal, k increasing:
//     l_ik = a_ik / u_kk                      (stored in place of a_ik)
//     a_ij -= l_ik u_kj  for every j > k in U row k
// The k loop runs over the positions lu_ptr[i] .. diag[i]-1. U row k past its
// diagonal starts at diag[k]+1, and update u of position p reads
// u_kj at diag[k] + 1 + (u - upd_ptr[p]) and writes a_ij at upd_dst[u]
// (LuSchedule checks that the counts match). Row k < i is final when row i
// reads it. Returns false if a pivot u_ii is zero or not finite.
//
// The updates go in batches of LU_UPDATE_BATCH: all loads of a batch, then
// all stores. Both sides are in the same array a, so the compiler cannot
// prove that a store a_ij does not alias the next load u_kj, and with one
// update at a time it waits for each update's loads before issuing the next
// (one memory round trip per update per warp; docs/profiling.md, "Option A
// kernels"). They never alias: the sources are in row k, the destinations in
// row i > k, and the destinations of one p are distinct columns of row i.
#ifndef LU_UPDATE_BATCH
#define LU_UPDATE_BATCH 4
#endif
__device__ inline bool factor_lu(const LuScheduleView& lu, double* __restrict__ a,
                                 std::size_t a_stride) {
  constexpr int B = LU_UPDATE_BATCH;
  bool ok = true;
  for (int i = 0; i < lu.n; ++i) {
    for (int p = lu.lu_ptr[i]; p < lu.diag[i]; ++p) {
      const int k = lu.lu_idx[p];
      const double l = a[(std::size_t)p * a_stride] / a[(std::size_t)lu.diag[k] * a_stride];
      a[(std::size_t)p * a_stride] = l;
      const int u0 = lu.upd_ptr[p], u1 = lu.upd_ptr[p + 1];
      const int q0 = lu.diag[k] + 1 - u0;  // u_kj of update u at q0 + u
      int u = u0;
      for (; u + B <= u1; u += B) {
        std::size_t dst[B];
        double src[B], val[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
          dst[b] = (std::size_t)lu.upd_dst[u + b] * a_stride;
          src[b] = a[(std::size_t)(q0 + u + b) * a_stride];
          val[b] = a[dst[b]];
        }
#pragma unroll
        for (int b = 0; b < B; ++b)
          a[dst[b]] = val[b] - l * src[b];
      }
      for (; u < u1; ++u)
        a[(std::size_t)lu.upd_dst[u] * a_stride] -= l * a[(std::size_t)(q0 + u) * a_stride];
    }
    const double d = a[(std::size_t)lu.diag[i] * a_stride];
    ok &= (d != 0.) && isfinite(d);
  }
  return ok;
}

// x = M^{-1} b with the factors of factor_lu. b and x: component i of y at
// b[i*x_stride], x[i*x_stride], unpermuted; x may be b (solve in place).
// z: n doubles of work at z[i*z_stride] (a local array, or global memory),
// distinct from b and x: it holds the permuted vector.
//   forward  L z' = P b    z'_i = b[perm[i]] - sum_{k<i} l_ik z'_k
//   back     U z  = z'     z_i  = (z'_i - sum_{j>i} u_ij z_j) / u_ii
//   x[perm[i]] = z_i
__device__ inline void solve_lu(const LuScheduleView& lu, const double* __restrict__ a,
                                std::size_t a_stride, const double* b, double* x,
                                std::size_t x_stride, double* __restrict__ z,
                                std::size_t z_stride) {
  const int n = lu.n;
  for (int i = 0; i < n; ++i) {
    double v = b[(std::size_t)lu.perm[i] * x_stride];
    for (int p = lu.lu_ptr[i]; p < lu.diag[i]; ++p)
      v -= a[(std::size_t)p * a_stride] * z[(std::size_t)lu.lu_idx[p] * z_stride];
    z[(std::size_t)i * z_stride] = v;
  }
  for (int i = n - 1; i >= 0; --i) {
    double v = z[(std::size_t)i * z_stride];
    for (int p = lu.diag[i] + 1; p < lu.lu_ptr[i + 1]; ++p)
      v -= a[(std::size_t)p * a_stride] * z[(std::size_t)lu.lu_idx[p] * z_stride];
    z[(std::size_t)i * z_stride] = v / a[(std::size_t)lu.diag[i] * a_stride];
  }
  for (int i = 0; i < n; ++i)
    x[(std::size_t)lu.perm[i] * x_stride] = z[(std::size_t)i * z_stride];
}
