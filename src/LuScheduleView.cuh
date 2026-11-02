#pragma once
// The fixed-pattern sparse LU schedule on the GPU (M3.5 plumbing).
//
// LuSymbolic (JacobianPattern.h, host, once per mechanism) --LuSchedule(sym)-->
// one device allocation --view()--> LuScheduleView, passed by value to
// kernels. Same pattern as Mechanism (MechanismView.cuh). Field meanings and
// the elimination loop: LuSymbolic in JacobianPattern.h; docs/jacobian.md,
// "Elimination schedule". The tables are shared by every state and only read.

#include "JacobianPattern.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

// Non-owning view of a LuSchedule's device memory, passed BY VALUE to kernels.
// Valid only while the LuSchedule it came from is alive. Indices are those of
// LuSymbolic: B = P A P^T with B_ij = A_{perm[i], perm[j]}, positions in lu
// order (row by row of L + U, unit diagonal of L not stored).
struct LuScheduleView {
  int n;        // matrix size, ns + 1
  int nnz_a;    // entries of A, the Jacobian pattern
  int nnz_lu;   // entries of L + U
  int n_upd;    // update operations, upd_ptr[nnz_lu]

  const int* __restrict__ perm;     // [n] perm[new] = old
  const int* __restrict__ iperm;    // [n] iperm[old] = new
  const int* __restrict__ lu_ptr;   // [n + 1]
  const int* __restrict__ lu_idx;   // [nnz_lu] column, increasing within a row
  const int* __restrict__ diag;     // [n] position of (i, i)
  const int* __restrict__ from_a;   // [nnz_a] position in lu of entry e of A (A's
                                    // diagonal lands on lu's diagonal)
  const int* __restrict__ upd_ptr;  // [nnz_lu + 1] updates of position p (empty for p >= diag[row])
  const int* __restrict__ upd_dst;  // [n_upd] destination position of each update
};
static_assert(std::is_trivially_copyable_v<LuScheduleView>,
              "LuScheduleView is passed by value to kernels");

// Owns the single device allocation holding the schedule. The constructor
// validates, allocates and uploads. Not copyable: it owns a device pointer.
class LuSchedule {
public:
  // Throws std::invalid_argument if sym is inconsistent (see .cu).
  explicit LuSchedule(const LuSymbolic& sym);
  ~LuSchedule();
  LuSchedule(const LuSchedule&) = delete;
  LuSchedule& operator=(const LuSchedule&) = delete;

  LuScheduleView view() const;

  // Size of the device allocation in bytes, including alignment padding.
  std::size_t bytes() const;

private:
  LuScheduleView v_{};
  char* d_base_ = nullptr;
  std::size_t bytes_ = 0;
};
