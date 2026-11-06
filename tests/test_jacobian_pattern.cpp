// M3.4 plumbing: jacobian_pattern, minimum_degree_order and symbolic_lu
// (src/JacobianPattern.h) without OpenSMOKE++ or a GPU.
//   1. The pattern of a hand-written mechanism, third body exact and dropped,
//      against the entries derived by hand.
//   2. On random sparse matrices with one dense row and column (like T), in
//      natural and minimum-degree order: the schedule's LU (tests/lu_reference.h)
//      against a dense LU without pivoting of the same permuted matrix, every
//      dense nonzero inside the symbolic pattern, and a solve.
//   3. symbolic_lu rejects a non-permutation.
#include "JacobianPattern.h"
#include "lu_reference.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

// Species A B C D N (N inert), y = (A, B, C, D, N, T).
//   r0  A + B  => C               irreversible
//   r1  C     <=> 2 D
//   r2  A + M <=> D + M           third body: N eff 2, B eff 1 (listed, no effect)
//   r3  B + C  => B + D           B on both sides: no net change of B
//   r4  A (+M) <=> C (+M)         falloff: B eff 3
MechanismTables hand_mechanism() {
  MechanismTables t;
  t.ns = 5;
  t.nr = 5;
  t.lnA.assign(t.nr, 0.);
  t.beta.assign(t.nr, 0.);
  t.EoverR.assign(t.nr, 0.);
  t.reac_ptr = {0, 2, 3, 4, 6, 7};
  t.reac_idx = {0, 1, 2, 0, 1, 2, 0};
  t.reac_nu = {1, 1, 1, 1, 1, 1, 1};
  t.prod_ptr = {0, 1, 2, 3, 5, 6};
  t.prod_idx = {2, 3, 3, 1, 3, 2};
  t.prod_nu = {1, 2, 1, 1, 1, 1};
  t.reversible = {0, 1, 1, 0, 1};
  t.tb_rxn = {2};
  t.tb_ptr = {0, 2};
  t.tb_idx = {4, 1};
  t.tb_eff = {1., 0.};
  t.fo_rxn = {4};
  t.fo_type = {kFalloffLindemann};
  t.fo_lnA = {0.};
  t.fo_beta = {0.};
  t.fo_EoverR = {0.};
  t.fo_par.assign(5, 0.);
  t.fo_ptr = {0, 1};
  t.fo_idx = {1};
  t.fo_eff = {2.};
  t.plog_ptr = {0};
  t.plog_lev_ptr = {0};
  return t;
}

std::vector<std::set<int>> rows_of(const SparsePattern& p) {
  std::vector<std::set<int>> r(p.n);
  for (int i = 0; i < p.n; ++i)
    r[i].insert(p.idx.begin() + p.ptr[i], p.idx.begin() + p.ptr[i + 1]);
  return r;
}

void test_hand_mechanism() {
  const MechanismTables mt = hand_mechanism();
  const std::vector<std::set<int>> exact = {{0, 1, 2, 3, 4, 5}, {0, 1, 5}, {0, 1, 2, 3, 5},
                                            {0, 1, 2, 3, 4, 5}, {4},       {0, 1, 2, 3, 4, 5}};
  const std::vector<std::set<int>> dropped = {{0, 1, 2, 3, 5}, {0, 1, 5}, {0, 1, 2, 3, 5},
                                              {0, 1, 2, 3, 5}, {4},       {0, 1, 2, 3, 5}};
  check(rows_of(jacobian_pattern(mt, ThirdBody::Exact)) == exact,
        "hand mechanism, third body exact");
  check(rows_of(jacobian_pattern(mt, ThirdBody::Dropped)) == dropped,
        "hand mechanism, third body dropped");
}

// Random n x n pattern: diagonal, off-diagonal entries with probability
// density, and row and column `dense` full.
SparsePattern random_pattern(int n, double density, int dense, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0., 1.);
  SparsePattern p;
  p.n = n;
  p.ptr.push_back(0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j)
      if (i == j || i == dense || j == dense || u(rng) < density)
        p.idx.push_back(j);
    p.ptr.push_back(static_cast<int>(p.idx.size()));
  }
  return p;
}

// Dense LU without pivoting, in place, row-major n x n.
void dense_lu(std::vector<double>& m, int n) {
  for (int k = 0; k < n; ++k)
    for (int i = k + 1; i < n; ++i) {
      const double l = m[i * n + k] / m[k * n + k];
      m[i * n + k] = l;
      for (int j = k + 1; j < n; ++j)
        m[i * n + j] -= l * m[k * n + j];
    }
}

void test_random(int n, double density, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1., 1.);
  const SparsePattern a = random_pattern(n, density, 0, rng);

  // Diagonally dominant values: no pivoting needed.
  std::vector<double> vals(a.nnz());
  for (int r = 0; r < n; ++r) {
    double off = 0.;
    for (int e = a.ptr[r]; e < a.ptr[r + 1]; ++e)
      if (a.idx[e] != r)
        off += std::abs(vals[e] = u(rng));
    vals[a.find(r, r)] = 1. + off;
  }

  int fill[2];
  const std::vector<int> orders[2] = {natural_order(n), minimum_degree_order(a)};
  for (int o = 0; o < 2; ++o) {
    const LuSymbolic s = symbolic_lu(a, orders[o]);
    fill[o] = s.fill();

    std::vector<double> lu = scatter_to_lu(s, vals.data());
    lu_factor_reference(s, lu);

    std::vector<double> dense(static_cast<std::size_t>(n) * n, 0.);
    for (int r = 0; r < n; ++r)
      for (int e = a.ptr[r]; e < a.ptr[r + 1]; ++e)
        dense[s.iperm[r] * n + s.iperm[a.idx[e]]] = vals[e];
    dense_lu(dense, n);

    double scale = 0., err = 0.;
    int outside = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        const int p = s.lu.find(i, j);
        const double d = dense[i * n + j];
        scale = std::max(scale, std::abs(d));
        if (p < 0)
          outside += (d != 0.);
        else
          err = std::max(err, std::abs(lu[p] - d));
      }
    check(outside == 0, "dense LU nonzero outside the symbolic pattern");
    check(err <= 1e-13 * scale, "schedule LU differs from dense LU");

    std::vector<double> x(n), b(n, 0.);
    for (double& v : x)
      v = u(rng);
    for (int r = 0; r < n; ++r)
      for (int e = a.ptr[r]; e < a.ptr[r + 1]; ++e)
        b[r] += vals[e] * x[a.idx[e]];
    const std::vector<double> xs = lu_solve_reference(s, lu, b);
    double xerr = 0.;
    for (int i = 0; i < n; ++i)
      xerr = std::max(xerr, std::abs(xs[i] - x[i]));
    check(xerr <= 1e-12, "solve");
    if (err > 1e-13 * scale || xerr > 1e-12)
      std::printf("  n %d seed %llu %s: LU err %.2e (scale %.2e), solve err %.2e\n", n,
                  static_cast<unsigned long long>(seed), o ? "MD" : "natural", err, scale, xerr);
  }
  // Row and column 0 are full: natural order fills the whole matrix.
  check(fill[0] == n * n - a.nnz(), "natural order with a dense first row fills completely");
  check(fill[1] < fill[0], "minimum degree fills less than natural order");
  std::printf("  n %3d density %.2f seed %llu: nnz %5d, fill natural %5d, minimum degree %5d\n", n,
              density, static_cast<unsigned long long>(seed), a.nnz(), fill[0], fill[1]);
}

void test_bad_perm() {
  std::mt19937_64 rng(7);
  const SparsePattern a = random_pattern(6, 0.3, 0, rng);
  bool threw = false;
  try {
    symbolic_lu(a, {0, 1, 2, 3, 4, 4});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "symbolic_lu accepts a non-permutation");
}

}  // namespace

int main() {
  test_hand_mechanism();
  for (std::uint64_t seed = 1; seed <= 4; ++seed)
    test_random(40, 0.08, seed);
  test_random(120, 0.03, 5);
  test_bad_perm();
  if (failures) {
    std::printf("test_jacobian_pattern: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_jacobian_pattern: all checks passed\n");
  return 0;
}
