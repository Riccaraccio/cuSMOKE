// Jacobian pattern, minimum-degree ordering and symbolic LU (JacobianPattern.h).
#include "JacobianPattern.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

int SparsePattern::find(int r, int c) const {
  const auto first = idx.begin() + ptr[r];
  const auto last = idx.begin() + ptr[r + 1];
  const auto it = std::lower_bound(first, last, c);
  return (it != last && *it == c) ? static_cast<int>(it - idx.begin()) : -1;
}

namespace {

SparsePattern from_rows(const std::vector<std::set<int>>& rows) {
  SparsePattern p;
  p.n = static_cast<int>(rows.size());
  p.ptr.assign(p.n + 1, 0);
  for (int r = 0; r < p.n; ++r) {
    p.ptr[r + 1] = p.ptr[r] + static_cast<int>(rows[r].size());
    p.idx.insert(p.idx.end(), rows[r].begin(), rows[r].end());
  }
  return p;
}

void check_pattern(const SparsePattern& a) {
  if (a.n <= 0 || static_cast<int>(a.ptr.size()) != a.n + 1 || a.ptr[0] != 0
      || static_cast<int>(a.idx.size()) != a.ptr[a.n])
    throw std::invalid_argument("SparsePattern: malformed CSR");
  for (int r = 0; r < a.n; ++r)
    for (int j = a.ptr[r]; j < a.ptr[r + 1]; ++j)
      if (a.idx[j] < 0 || a.idx[j] >= a.n || (j > a.ptr[r] && a.idx[j] <= a.idx[j - 1]))
        throw std::invalid_argument("SparsePattern: column indices out of range or unsorted");
}

void check_perm(const std::vector<int>& perm, int n) {
  if (static_cast<int>(perm.size()) != n)
    throw std::invalid_argument("symbolic_lu: permutation of the wrong size");
  std::vector<char> seen(n, 0);
  for (int v : perm) {
    if (v < 0 || v >= n || seen[v])
      throw std::invalid_argument("symbolic_lu: not a permutation");
    seen[v] = 1;
  }
}

// Dense symmetric adjacency of A + A^T without the diagonal, in the index
// space given by map (map[old] = index in the graph).
std::vector<std::uint8_t> symmetric_graph(const SparsePattern& a, const std::vector<int>& map) {
  const std::size_t n = a.n;
  std::vector<std::uint8_t> g(n * n, 0);
  for (int r = 0; r < a.n; ++r)
    for (int j = a.ptr[r]; j < a.ptr[r + 1]; ++j) {
      const std::size_t u = map[r], v = map[a.idx[j]];
      if (u != v)
        g[u * n + v] = g[v * n + u] = 1;
    }
  return g;
}

}  // namespace

SparsePattern jacobian_pattern(const MechanismTables& mt, ThirdBody tb) {
  const int ns = mt.ns, n = ns + 1, T = ns;
  if (ns <= 0 || static_cast<int>(mt.reac_ptr.size()) != mt.nr + 1
      || static_cast<int>(mt.prod_ptr.size()) != mt.nr + 1)
    throw std::invalid_argument("jacobian_pattern: malformed MechanismTables");

  // Efficiency species (eff != 1) of each reaction, from either family.
  std::vector<std::vector<int>> eff(mt.nr);
  if (tb == ThirdBody::Exact) {
    auto collect = [&](const std::vector<int>& rxn, const std::vector<int>& ptr,
                       const std::vector<int>& idx, const std::vector<double>& e) {
      for (std::size_t i = 0; i < rxn.size(); ++i)
        for (int j = ptr[i]; j < ptr[i + 1]; ++j)
          if (e[j] != 0.)
            eff[rxn[i]].push_back(idx[j]);
    };
    collect(mt.tb_rxn, mt.tb_ptr, mt.tb_idx, mt.tb_eff);
    collect(mt.fo_rxn, mt.fo_ptr, mt.fo_idx, mt.fo_eff);
  }

  std::vector<std::set<int>> rows(n);
  std::vector<double> net(ns, 0.);
  for (int r = 0; r < mt.nr; ++r) {
    // Species the rate of r depends on.
    std::vector<int> dep;
    for (int j = mt.reac_ptr[r]; j < mt.reac_ptr[r + 1]; ++j)
      dep.push_back(mt.reac_idx[j]);
    if (mt.reversible[r])
      for (int j = mt.prod_ptr[r]; j < mt.prod_ptr[r + 1]; ++j)
        dep.push_back(mt.prod_idx[j]);
    dep.insert(dep.end(), eff[r].begin(), eff[r].end());

    // Species with a net coefficient in r. A species on both sides with the
    // same coefficient is not changed by r.
    std::vector<int> touched;
    for (int j = mt.reac_ptr[r]; j < mt.reac_ptr[r + 1]; ++j) {
      net[mt.reac_idx[j]] -= mt.reac_nu[j];
      touched.push_back(mt.reac_idx[j]);
    }
    for (int j = mt.prod_ptr[r]; j < mt.prod_ptr[r + 1]; ++j) {
      net[mt.prod_idx[j]] += mt.prod_nu[j];
      touched.push_back(mt.prod_idx[j]);
    }
    for (int k : touched) {
      if (net[k] != 0.) {
        rows[k].insert(dep.begin(), dep.end());
        rows[k].insert(T);
      }
    }
    for (int k : touched)
      net[k] = 0.;
  }
  for (int k = 0; k < ns; ++k)
    rows[T].insert(rows[k].begin(), rows[k].end());
  for (int i = 0; i < n; ++i)
    rows[i].insert(i);
  rows[T].insert(T);
  return from_rows(rows);
}

std::vector<int> natural_order(int n) {
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  return p;
}

std::vector<int> minimum_degree_order(const SparsePattern& a) {
  check_pattern(a);
  const int n = a.n;
  std::vector<std::uint8_t> g = symmetric_graph(a, natural_order(n));
  std::vector<int> degree(n, 0);
  for (int u = 0; u < n; ++u)
    for (int v = 0; v < n; ++v)
      degree[u] += g[static_cast<std::size_t>(u) * n + v];

  std::vector<char> done(n, 0);
  std::vector<int> perm;
  perm.reserve(n);
  std::vector<int> nbr;
  for (int step = 0; step < n; ++step) {
    int p = -1;
    for (int u = 0; u < n; ++u)
      if (!done[u] && (p < 0 || degree[u] < degree[p]))
        p = u;
    perm.push_back(p);
    done[p] = 1;

    // Eliminate p: its remaining neighbours become a clique.
    nbr.clear();
    for (int v = 0; v < n; ++v)
      if (!done[v] && g[static_cast<std::size_t>(p) * n + v])
        nbr.push_back(v);
    for (int v : nbr)
      --degree[v];
    for (std::size_t i = 0; i < nbr.size(); ++i)
      for (std::size_t j = i + 1; j < nbr.size(); ++j) {
        const std::size_t u = nbr[i], v = nbr[j];
        if (!g[u * n + v]) {
          g[u * n + v] = g[v * n + u] = 1;
          ++degree[u];
          ++degree[v];
        }
      }
  }
  return perm;
}

LuSymbolic symbolic_lu(const SparsePattern& a, const std::vector<int>& perm) {
  check_pattern(a);
  check_perm(perm, a.n);
  const int n = a.n;
  LuSymbolic s;
  s.n = n;
  s.perm = perm;
  s.iperm.assign(n, 0);
  for (int i = 0; i < n; ++i)
    s.iperm[perm[i]] = i;

  // Row by row, in the order the numeric factorization runs: row i of L + U
  // is row i of B plus, for every k < i in it (taken in increasing order, as
  // each merge can add more), row k of U. Exact for LU without pivoting, and
  // closed under the updates of the schedule by construction.
  std::vector<std::vector<int>> brow(n);
  for (int r = 0; r < n; ++r)
    for (int j = a.ptr[r]; j < a.ptr[r + 1]; ++j)
      brow[s.iperm[r]].push_back(s.iperm[a.idx[j]]);
  s.lu.n = n;
  s.lu.ptr.assign(n + 1, 0);
  s.diag.assign(n, 0);
  std::vector<char> mark(n, 0);
  for (int i = 0; i < n; ++i) {
    mark[i] = 1;
    for (int j : brow[i])
      mark[j] = 1;
    for (int k = 0; k < i; ++k)
      if (mark[k])
        for (int q = s.diag[k] + 1; q < s.lu.ptr[k + 1]; ++q)
          mark[s.lu.idx[q]] = 1;
    for (int j = 0; j < n; ++j) {
      if (!mark[j])
        continue;
      if (j == i)
        s.diag[i] = static_cast<int>(s.lu.idx.size());
      s.lu.idx.push_back(j);
      mark[j] = 0;
    }
    s.lu.ptr[i + 1] = static_cast<int>(s.lu.idx.size());
  }

  s.from_a.resize(a.nnz());
  for (int r = 0; r < n; ++r)
    for (int j = a.ptr[r]; j < a.ptr[r + 1]; ++j)
      s.from_a[j] = s.lu.find(s.iperm[r], s.iperm[a.idx[j]]);

  // Updates of each (i, k), k < i: a_ij -= l_ik u_kj for j over U row k.
  std::vector<int> pos(n, -1);  // pos[j] = position of (i, j) in row i
  s.upd_ptr.assign(s.lu.nnz() + 1, 0);
  for (int i = 0; i < n; ++i) {
    for (int p = s.lu.ptr[i]; p < s.lu.ptr[i + 1]; ++p)
      pos[s.lu.idx[p]] = p;
    for (int p = s.lu.ptr[i]; p < s.lu.ptr[i + 1]; ++p) {
      if (p < s.diag[i]) {
        const int k = s.lu.idx[p];
        for (int q = s.diag[k] + 1; q < s.lu.ptr[k + 1]; ++q) {
          const int dst = pos[s.lu.idx[q]];
          if (dst < 0)
            throw std::logic_error("symbolic_lu: fill not closed");
          s.upd_dst.push_back(dst);
        }
      }
      s.upd_ptr[p + 1] = static_cast<int>(s.upd_dst.size());
    }
    for (int p = s.lu.ptr[i]; p < s.lu.ptr[i + 1]; ++p)
      pos[s.lu.idx[p]] = -1;
  }
  return s;
}

int LuSymbolic::fill() const {
  return lu.nnz() - static_cast<int>(from_a.size());
}

std::int64_t LuSymbolic::factor_flops() const {
  std::int64_t lower = 0;
  for (int i = 0; i < n; ++i)
    lower += diag[i] - lu.ptr[i];
  return lower + 2 * static_cast<std::int64_t>(upd_dst.size());
}

std::int64_t LuSymbolic::solve_flops() const {
  // Two flops per off-diagonal entry, one division per row.
  return 2 * static_cast<std::int64_t>(lu.nnz() - n) + n;
}
