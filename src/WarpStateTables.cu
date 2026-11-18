// Host side of WarpStateTables.cuh: the tables of the warp-per-state device
// functions, built from the mechanism, the pattern of J and the LU schedule
// (moved from RoswBatch.cu, 2026-11-17, so that option A can use them).
#include "WarpStateTables.cuh"
#include "cuCommon.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace {

template <class T>
std::vector<T> to_host(const T* d, std::size_t count) {
  std::vector<T> h(count);
  if (count > 0)
    CUDA_CHECK(cudaMemcpy(h.data(), d, sizeof(T) * count, cudaMemcpyDeviceToHost));
  return h;
}

template <class T>
T* to_device(const std::vector<T>& h, std::vector<void*>& owned) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, sizeof(T) * std::max<std::size_t>(h.size(), 1)));
  if (!h.empty())
    CUDA_CHECK(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
  owned.push_back(d);
  return d;
}

// The tables, from the mechanism (read back from the device: callers have only
// its view) and the pattern of J. Device buffers go into owned.
warp_state::WarpTables build_warp_tables(const MechanismView& m, const SparsePattern& pattern,
                                        const LuScheduleView& lu, std::vector<void*>& owned) {
  const int ns = m.ns, nr = m.nr;
  const auto reac_ptr = to_host(m.reac_ptr, nr + 1), prod_ptr = to_host(m.prod_ptr, nr + 1);
  const auto reac_idx = to_host(m.reac_idx, m.reac_nnz), prod_idx = to_host(m.prod_idx, m.prod_nnz);
  const auto reac_nu = to_host(m.reac_nu, m.reac_nnz), prod_nu = to_host(m.prod_nu, m.prod_nnz);
  const auto reversible = to_host(m.reversible, nr);
  const auto tb_rxn = to_host(m.tb_rxn, m.ntb), tb_ptr = to_host(m.tb_ptr, m.ntb + 1);
  const auto tb_idx = to_host(m.tb_idx, m.tb_nnz);
  const auto fo_rxn = to_host(m.fo_rxn, m.nfo), fo_ptr = to_host(m.fo_ptr, m.nfo + 1);
  const auto fo_idx = to_host(m.fo_idx, m.fo_nnz);
  const auto plog_rxn = to_host(m.plog_rxn, m.nplog);

  std::vector<int> fam(nr, 0);
  for (int i = 0; i < m.ntb; ++i)
    fam[tb_rxn[i]] = (warp_state::kFamTb << warp_state::kFamShift) | i;
  for (int i = 0; i < m.nfo; ++i)
    fam[fo_rxn[i]] = (warp_state::kFamFo << warp_state::kFamShift) | i;
  for (int i = 0; i < m.nplog; ++i)
    fam[plog_rxn[i]] = (warp_state::kFamPlog << warp_state::kFamShift) | i;

  // Rows of each reaction: net coefficients, scatter_column's order.
  std::vector<int> jr_ptr(nr + 1, 0), jr_k;
  std::vector<double> jr_nu;
  for (int r = 0; r < nr; ++r) {
    for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i) {
      const int k = reac_idx[i];
      double nu = -reac_nu[i];
      for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p)
        if (prod_idx[p] == k)
          nu += prod_nu[p];
      if (nu != 0.) {
        jr_k.push_back(k);
        jr_nu.push_back(nu);
      }
    }
    for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p) {
      const int k = prod_idx[p];
      bool reactant = false;
      for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i)
        reactant |= (reac_idx[i] == k);
      if (!reactant) {
        jr_k.push_back(k);
        jr_nu.push_back(prod_nu[p]);
      }
    }
    jr_ptr[r + 1] = (int)jr_k.size();
  }

  // The same coefficients by species: wdot_k = sum nu q_r.
  std::vector<int> sp_ptr(ns + 1, 0);
  for (const int k : jr_k)
    ++sp_ptr[k + 1];
  for (int k = 0; k < ns; ++k)
    sp_ptr[k + 1] += sp_ptr[k];
  std::vector<int> sp_rxn(jr_k.size()), fill(sp_ptr.begin(), sp_ptr.end() - 1);
  std::vector<double> sp_nu(jr_k.size());
  for (int r = 0; r < nr; ++r)
    for (int i = jr_ptr[r]; i < jr_ptr[r + 1]; ++i) {
      const int at = fill[jr_k[i]]++;
      sp_rxn[at] = r;
      sp_nu[at] = jr_nu[i];
    }

  // Entries of J per (column, row) of each reaction, jacobian_reaction's order.
  auto find = [&](int row, int col) {
    const auto b = pattern.idx.begin() + pattern.ptr[row],
               e = pattern.idx.begin() + pattern.ptr[row + 1];
    const auto it = std::lower_bound(b, e, col);
    return (it != e && *it == col) ? (int)(it - pattern.idx.begin()) : -1;
  };
  std::vector<int> je_ptr(nr + 1, 0), je;
  for (int r = 0; r < nr; ++r) {
    std::vector<int> cols;
    for (int i = reac_ptr[r]; i < reac_ptr[r + 1]; ++i)
      cols.push_back(reac_idx[i]);
    if (reversible[r])
      for (int p = prod_ptr[r]; p < prod_ptr[r + 1]; ++p)
        cols.push_back(prod_idx[p]);
    const int kind = fam[r] >> warp_state::kFamShift, fi = fam[r] & warp_state::kFamMask;
    if (kind == warp_state::kFamTb)
      for (int j = tb_ptr[fi]; j < tb_ptr[fi + 1]; ++j)
        cols.push_back(tb_idx[j]);
    else if (kind == warp_state::kFamFo)
      for (int j = fo_ptr[fi]; j < fo_ptr[fi + 1]; ++j)
        cols.push_back(fo_idx[j]);
    cols.push_back(ns);
    for (const int col : cols)
      for (int i = jr_ptr[r]; i < jr_ptr[r + 1]; ++i)
        je.push_back(find(jr_k[i], col));
    je_ptr[r + 1] = (int)je.size();
  }

  // The species lists in chunks (gather_chunks).
  std::vector<int> ch_beg, ch_end, ch_ptr(ns + 1, 0);
  for (int k = 0; k < ns; ++k) {
    for (int j = sp_ptr[k]; j < sp_ptr[k + 1]; j += warp_state::kChunk) {
      ch_beg.push_back(j);
      ch_end.push_back(std::min(j + warp_state::kChunk, sp_ptr[k + 1]));
    }
    ch_ptr[k + 1] = (int)ch_beg.size();
  }

  // Row and T-row entry of each entry of the species rows of J.
  std::vector<int> e_row(pattern.ptr[ns]), e_tpos(pattern.ptr[ns]);
  for (int k = 0; k < ns; ++k)
    for (int e = pattern.ptr[k]; e < pattern.ptr[k + 1]; ++e) {
      e_row[e] = k;
      e_tpos[e] = find(ns, pattern.idx[e]);
    }

  // Reactions by code path, for warps of homogeneous reactions.
  const auto fo_type = to_host(m.fo_type, m.nfo);
  const auto plog_ptr = to_host(m.plog_ptr, m.nplog + 1);
  std::vector<std::array<int, 7>> key(nr);
  for (int r = 0; r < nr; ++r) {
    const int kind = fam[r] >> warp_state::kFamShift, fi = fam[r] & warp_state::kFamMask;
    int sub = 0, neff = 0;
    if (kind == warp_state::kFamTb)
      neff = tb_ptr[fi + 1] - tb_ptr[fi];
    else if (kind == warp_state::kFamFo) {
      sub = fo_type[fi];
      neff = fo_ptr[fi + 1] - fo_ptr[fi];
    } else if (kind == warp_state::kFamPlog)
      sub = plog_ptr[fi + 1] - plog_ptr[fi];
    key[r] = {
        kind, sub, reversible[r], reac_ptr[r + 1] - reac_ptr[r], prod_ptr[r + 1] - prod_ptr[r],
        neff, r};
  }
  std::vector<int> order(nr);
  for (int r = 0; r < nr; ++r)
    order[r] = r;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return key[x] < key[y]; });

  // L and U by columns, from the schedule's rows.
  const auto lu_ptr = to_host(lu.lu_ptr, lu.n + 1), lu_idx = to_host(lu.lu_idx, lu.nnz_lu);
  const auto diag = to_host(lu.diag, lu.n);
  std::vector<int> lc_ptr(lu.n + 1, 0), uc_ptr(lu.n + 1, 0);
  for (int i = 0; i < lu.n; ++i)
    for (int p = lu_ptr[i]; p < lu_ptr[i + 1]; ++p)
      if (p < diag[i])
        ++lc_ptr[lu_idx[p] + 1];
      else if (p > diag[i])
        ++uc_ptr[lu_idx[p] + 1];
  for (int i = 0; i < lu.n; ++i) {
    lc_ptr[i + 1] += lc_ptr[i];
    uc_ptr[i + 1] += uc_ptr[i];
  }
  std::vector<int> lc_row(lc_ptr[lu.n]), lc_pos(lc_ptr[lu.n]), uc_row(uc_ptr[lu.n]),
      uc_pos(uc_ptr[lu.n]);
  std::vector<int> lf(lc_ptr.begin(), lc_ptr.end() - 1), uf(uc_ptr.begin(), uc_ptr.end() - 1);
  for (int i = 0; i < lu.n; ++i)
    for (int p = lu_ptr[i]; p < lu_ptr[i + 1]; ++p) {
      const int col = lu_idx[p];
      if (p < diag[i]) {
        lc_row[lf[col]] = i;
        lc_pos[lf[col]++] = p;
      } else if (p > diag[i]) {
        uc_row[uf[col]] = i;
        uc_pos[uf[col]++] = p;
      }
    }

  warp_state::WarpTables t;
  t.lc_ptr = to_device(lc_ptr, owned);
  t.lc_row = to_device(lc_row, owned);
  t.lc_pos = to_device(lc_pos, owned);
  t.uc_ptr = to_device(uc_ptr, owned);
  t.uc_row = to_device(uc_row, owned);
  t.uc_pos = to_device(uc_pos, owned);
  t.fam = to_device(fam, owned);
  t.order = to_device(order, owned);
  t.nch = (int)ch_beg.size();
  t.ch_beg = to_device(ch_beg, owned);
  t.ch_end = to_device(ch_end, owned);
  t.ch_ptr = to_device(ch_ptr, owned);
  t.e_row = to_device(e_row, owned);
  t.e_tpos = to_device(e_tpos, owned);
  t.sp_ptr = to_device(sp_ptr, owned);
  t.sp_rxn = to_device(sp_rxn, owned);
  t.sp_nu = to_device(sp_nu, owned);
  t.jr_ptr = to_device(jr_ptr, owned);
  t.jr_nu = to_device(jr_nu, owned);
  t.je_ptr = to_device(je_ptr, owned);
  t.je = to_device(je, owned);
  return t;
}

}  // namespace

WarpStateTables::WarpStateTables(const MechanismView& m, const SparsePattern& pattern,
                                 const LuScheduleView& lu) {
  if (pattern.n != m.ns + 1 || lu.n != pattern.n || lu.nnz_a != pattern.nnz())
    throw std::invalid_argument(
        "WarpStateTables: the pattern or the LU schedule is not the mechanism's");
  try {
    t_ = build_warp_tables(m, pattern, lu, owned_);
  } catch (...) {
    for (void* p : owned_)
      cuda_free_noexit(p);
    throw;
  }
}

WarpStateTables::~WarpStateTables() {
  for (void* p : owned_)
    cuda_free_noexit(p);
}
