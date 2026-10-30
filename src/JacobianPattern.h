#pragma once
// Host, once per mechanism (M3.4 plumbing): the sparsity pattern of the
// batch-reactor Jacobian J = df/dy, a fill-reducing ordering, the symbolic LU
// factorization of P (I - gamma J) P^T and its elimination schedule. CUDA-free,
// so a C API or a host-only test can use it. Design and measured fill:
// docs/jacobian.md.
//
// y = (Y_1 .. Y_ns, T), the batch_rhs layout of one state, so n = ns + 1.
// Entry (k, m) is in the pattern when f_k can depend on y_m:
//   species row k, species column m: some reaction r with a net stoichiometric
//     coefficient for k (nu''_kr - nu'_kr != 0) whose rate depends on m. The
//     rate of r depends on its reactants, on its products if reversible, and,
//     with ThirdBody::Exact, on every species of its efficiency list whose
//     efficiency differs from 1 (third body and falloff).
//   species row k, T column: k has a net coefficient in some reaction.
//   T row: m is in the T row if some species row has m, since Q = -sum h_k wdot_k.
//   the diagonal always (the matrix to factor is I - gamma J).
// This is the pattern of the Jacobian with the mixture molecular weight held
// fixed, c_k = rho Y_k / MW_k with c_tot = P / (R T): the exact
// mass-fraction Jacobian adds a dense rank-one term through MW_mix
// (docs/jacobian.md, "Formulation"). The efficiency list counts as
// (eff - 1) because c_tot does not depend on Y at constant P.
#include <cstdint>
#include <vector>
#include "MechanismTables.h"

// Sparsity pattern of a square n x n matrix, CSR, column indices strictly
// increasing within a row.
struct SparsePattern {
  int n = 0;
  std::vector<int> ptr;  // [n + 1]
  std::vector<int> idx;  // [ptr[n]]

  int nnz() const { return ptr.empty() ? 0 : ptr[n]; }
  // Position of (r, c) in idx, or -1 if absent. Binary search in row r.
  int find(int r, int c) const;
};

enum class ThirdBody {
  Exact,    // rows of third-body and falloff reactions depend on the efficiency species
  Dropped,  // only on reactants and products: [M] treated as constant
};

SparsePattern jacobian_pattern(const MechanismTables& mt, ThirdBody tb);

// Minimum degree on the graph of A + A^T (exact elimination game, ties broken
// by the lowest original index, so the result is deterministic). Returns perm
// with perm[new] = old.
std::vector<int> minimum_degree_order(const SparsePattern& a);

// The identity permutation of size n, for comparisons.
std::vector<int> natural_order(int n);

// Symbolic LU of B = P A P^T without pivoting, with B_ij = A_{perm[i], perm[j]}:
// the exact fill of B's own (unsymmetric) structure, 6-18% fewer nonzeros
// than that of B + B^T on the CRECK mechanisms (docs/jacobian.md).
//
// lu holds L (strictly lower, unit diagonal not stored) and U (upper, with the
// diagonal) of B in one CSR; diag[i] is the position of (i, i).
//
// Elimination schedule, row by row (IKJ / Doolittle), for numeric values a[]
// stored in lu order:
//   for i = 0 .. n-1:
//     for p = lu.ptr[i] .. diag[i]-1:            // (i, k), k = lu.idx[p] < i, increasing
//       k = lu.idx[p]
//       a[p] /= a[diag[k]]                        // l_ik
//       for u = upd_ptr[p] .. upd_ptr[p+1]-1:     // j over U row k, j > k
//         q = diag[k] + 1 + (u - upd_ptr[p])      // (k, j)
//         a[upd_dst[u]] -= a[p] * a[q]            // (i, j)
// upd_ptr is indexed by lu position and is empty for p >= diag[row].
// Forward solve L z = b then back solve U x = z on lu, in permuted indices:
// solve A x = b as b'_i = b[perm[i]], then x[perm[i]] = x'_i.
struct LuSymbolic {
  int n = 0;
  std::vector<int> perm, iperm;   // [n] perm[new] = old, iperm[old] = new
  SparsePattern lu;               // L + U of B
  std::vector<int> diag;          // [n]
  std::vector<int> from_a;        // [nnz(A)] position in lu of each entry of A, in A's order
  std::vector<int> upd_ptr;       // [nnz(lu) + 1]
  std::vector<int> upd_dst;       // [upd_ptr[nnz(lu)]]

  int fill() const;                       // nnz(lu) - nnz(A)
  std::int64_t factor_flops() const;      // divisions + 2 per update
  std::int64_t solve_flops() const;       // one forward + one back solve
};

LuSymbolic symbolic_lu(const SparsePattern& a, const std::vector<int>& perm);
