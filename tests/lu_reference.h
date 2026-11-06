#pragma once
// CPU reference for the fixed-pattern LU of JacobianPattern.h: assemble
// I - gamma J into lu order, factor by the elimination schedule, solve. The
// tests check the schedule with it; M3.5's device LU is checked against it.
// No CUDA, no OpenSMOKE++.
#include "JacobianPattern.h"
#include <algorithm>
#include <cmath>
#include <vector>

// a[p] for every position p of s.lu: A's entries (in A's pattern order)
// scattered to their LU positions, zero at the fill.
inline std::vector<double> scatter_to_lu(const LuSymbolic& s, const double* a_vals) {
  std::vector<double> a(s.lu.nnz(), 0.);
  for (std::size_t e = 0; e < s.from_a.size(); ++e)
    a[s.from_a[e]] = a_vals[e];
  return a;
}

// M = I - gamma J, J in jacobian pattern order (pattern has the diagonal).
inline std::vector<double> assemble_newton(const SparsePattern& jp, const LuSymbolic& s,
                                           const double* J, double gamma) {
  std::vector<double> a(s.lu.nnz(), 0.);
  for (int r = 0; r < jp.n; ++r)
    for (int e = jp.ptr[r]; e < jp.ptr[r + 1]; ++e)
      a[s.from_a[e]] = (jp.idx[e] == r ? 1. : 0.) - gamma * J[e];
  return a;
}

// In-place numeric LU by the schedule of LuSymbolic. Returns the smallest
// |u_ii| / max_j |a_ij| (row i of the matrix before factoring) over i: the
// pivot size relative to its row, 0 if a pivot is exactly zero.
inline double lu_factor_reference(const LuSymbolic& s, std::vector<double>& a) {
  std::vector<double> rowmax(s.n, 0.);
  for (int i = 0; i < s.n; ++i)
    for (int p = s.lu.ptr[i]; p < s.lu.ptr[i + 1]; ++p)
      rowmax[i] = std::max(rowmax[i], std::abs(a[p]));
  for (int i = 0; i < s.n; ++i) {
    for (int p = s.lu.ptr[i]; p < s.diag[i]; ++p) {
      const int k = s.lu.idx[p];
      a[p] /= a[s.diag[k]];
      for (int u = s.upd_ptr[p]; u < s.upd_ptr[p + 1]; ++u)
        a[s.upd_dst[u]] -= a[p] * a[s.diag[k] + 1 + (u - s.upd_ptr[p])];
    }
  }
  double worst = 1e300;
  for (int i = 0; i < s.n; ++i)
    worst = std::min(worst, rowmax[i] > 0. ? std::abs(a[s.diag[i]]) / rowmax[i] : 0.);
  return worst;
}

// Solve A x = b with the factors of lu_factor_reference; b and x in A's
// (unpermuted) indices.
inline std::vector<double> lu_solve_reference(const LuSymbolic& s, const std::vector<double>& a,
                                              const std::vector<double>& b) {
  std::vector<double> z(s.n);
  for (int i = 0; i < s.n; ++i) {
    double v = b[s.perm[i]];
    for (int p = s.lu.ptr[i]; p < s.diag[i]; ++p)
      v -= a[p] * z[s.lu.idx[p]];
    z[i] = v;
  }
  for (int i = s.n - 1; i >= 0; --i) {
    double v = z[i];
    for (int p = s.diag[i] + 1; p < s.lu.ptr[i + 1]; ++p)
      v -= a[p] * z[s.lu.idx[p]];
    z[i] = v / a[s.diag[i]];
  }
  std::vector<double> x(s.n);
  for (int i = 0; i < s.n; ++i)
    x[s.perm[i]] = z[i];
  return x;
}
