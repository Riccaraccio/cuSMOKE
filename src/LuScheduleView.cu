#include "LuScheduleView.cuh"
#include "DeviceTables.h"
#include "cuCommon.cuh"

#include <stdexcept>
#include <string>
#include <vector>

// --- Validation ---------------------------------------------------------------
// Throws std::invalid_argument on the first violation; the constructor
// prefixes "LuSchedule: ". The device loop trusts these properties: it indexes
// U row k as diag[k] + 1 + (u - upd_ptr[p]) and writes to upd_dst[u].

static void fail(const std::string& msg) {
  throw std::invalid_argument(msg);
}

static void validate(const LuSymbolic& s) {
  const int n = s.n;
  if (n <= 0)
    fail("n must be > 0");
  if (s.lu.n != n)
    fail("lu.n = " + std::to_string(s.lu.n) + ", expected " + std::to_string(n));

  check_size("perm", s.perm, n);
  check_size("iperm", s.iperm, n);
  check_index("perm", s.perm, n);
  for (int i = 0; i < n; ++i)
    if (s.iperm[s.perm[i]] != i)
      fail("iperm is not the inverse of perm at " + std::to_string(i));

  const std::size_t nnz = check_ptr("lu.ptr", s.lu.ptr, n, /*nonempty=*/true);
  check_size("lu.idx", s.lu.idx, nnz);
  check_index("lu.idx", s.lu.idx, n);
  check_size("diag", s.diag, n);
  for (int i = 0; i < n; ++i) {
    for (int p = s.lu.ptr[i] + 1; p < s.lu.ptr[i + 1]; ++p)
      if (s.lu.idx[p] <= s.lu.idx[p - 1])
        fail("lu.idx must increase within row " + std::to_string(i));
    const int d = s.diag[i];
    if (d < s.lu.ptr[i] || d >= s.lu.ptr[i + 1] || s.lu.idx[d] != i)
      fail("diag[" + std::to_string(i) + "] is not the position of (i, i)");
  }

  check_index("from_a", s.from_a, static_cast<int>(nnz));

  const std::size_t nupd = check_ptr("upd_ptr", s.upd_ptr, nnz);
  check_size("upd_dst", s.upd_dst, nupd);
  check_index("upd_dst", s.upd_dst, static_cast<int>(nnz));
  for (int i = 0; i < n; ++i)
    for (int p = s.lu.ptr[i]; p < s.lu.ptr[i + 1]; ++p) {
      const int k = s.lu.idx[p];
      // (i, k) with k < i updates row i along U row k past its diagonal.
      const int expected = (p < s.diag[i]) ? s.lu.ptr[k + 1] - s.diag[k] - 1 : 0;
      if (s.upd_ptr[p + 1] - s.upd_ptr[p] != expected)
        fail("position " + std::to_string(p) + " has " + std::to_string(s.upd_ptr[p + 1] - s.upd_ptr[p])
             + " updates, expected " + std::to_string(expected));
    }
}

LuSchedule::LuSchedule(const LuSymbolic& s) {
  try {
    validate(s);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("LuSchedule: ") + e.what());
  }

  std::vector<char> h;
  const std::size_t o_perm    = append(h, s.perm);
  const std::size_t o_iperm   = append(h, s.iperm);
  const std::size_t o_lu_ptr  = append(h, s.lu.ptr);
  const std::size_t o_lu_idx  = append(h, s.lu.idx);
  const std::size_t o_diag    = append(h, s.diag);
  const std::size_t o_from_a  = append(h, s.from_a);
  const std::size_t o_upd_ptr = append(h, s.upd_ptr);
  const std::size_t o_upd_dst = append(h, s.upd_dst);
  bytes_ = h.size();

  CUDA_CHECK(cudaMalloc(&d_base_, bytes_));
  CUDA_CHECK(cudaMemcpy(d_base_, h.data(), bytes_, cudaMemcpyHostToDevice));

  v_.n      = s.n;
  v_.nnz_a  = static_cast<int>(s.from_a.size());
  v_.nnz_lu = s.lu.nnz();
  v_.n_upd  = static_cast<int>(s.upd_dst.size());

  v_.perm    = at<int>(d_base_, o_perm);
  v_.iperm   = at<int>(d_base_, o_iperm);
  v_.lu_ptr  = at<int>(d_base_, o_lu_ptr);
  v_.lu_idx  = at<int>(d_base_, o_lu_idx);
  v_.diag    = at<int>(d_base_, o_diag);
  v_.from_a  = at<int>(d_base_, o_from_a);
  v_.upd_ptr = at<int>(d_base_, o_upd_ptr);
  v_.upd_dst = at<int>(d_base_, o_upd_dst);
}

LuSchedule::~LuSchedule() {
  cuda_free_noexit(d_base_);
}

LuScheduleView LuSchedule::view() const {
  return v_;
}

std::size_t LuSchedule::bytes() const {
  return bytes_;
}
