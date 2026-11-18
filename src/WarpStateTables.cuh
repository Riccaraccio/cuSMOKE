#pragma once
// Read-only tables of the warp-per-state device functions (WarpStateDevice.cuh),
// shared by option C (rosw_batch, RoswBatch.cu) and option A's warp-per-state
// kernels (WarpBatch.cuh). Built on the host once per mechanism, pattern of J
// and LU schedule (WarpStateTables.cu); kernels receive the view
// warp_state::WarpTables by value. Same pattern as LuSchedule / LuScheduleView.
// Written at the user's request (2026-11-17); docs/rosenbrock.md,
// "Warp-per-state", and docs/layout.md.

#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"

#include <type_traits>
#include <vector>

namespace warp_state {

// Family of each reaction in WarpTables::fam: 0 none, else kind << 24 | index
// in that family's table, kind 1 third body, 2 falloff, 3 PLOG. The thread
// version walks the families with one counter each; a lane that takes every
// G-th reaction cannot, so it looks the index up.
constexpr int kFamShift = 24, kFamMask = (1 << kFamShift) - 1;
constexpr int kFamTb = 1, kFamFo = 2, kFamPlog = 3;

// Longest list a lane sums in one go when it gathers wdot (gather_chunks).
constexpr int kChunk = 16;

// Lanes per state when the caller leaves the choice (lanes 0): 8 for a
// mechanism of fewer than 128 reactions (under 4 per lane of a full warp),
// else 32. Measured with option C on the laptop (GTX 1650 Ti, Release,
// 2026-11-17, docs/rosenbrock.md, "Lanes per state"): H2/CO (62 reactions)
// is fastest with 8, GRI (325) and Solid-gas-88 (1328) with 32; 16 won once,
// by 2% over 8. One measured mechanism below the cut and two above: where
// exactly it lies between 62 and 325 reactions is a guess.
inline int auto_lanes(const int nr) {
  return nr < 128 ? 8 : 32;
}

// Non-owning view, passed by value to kernels.
//   fam                     [nr] family of reaction r (above)
//   sp_ptr, sp_rxn, sp_nu   wdot_k = sum_j sp_nu[j] q[sp_rxn[j]], j in sp_ptr[k] ..
//                           sp_ptr[k+1]-1: the net coefficient nu''_kr - nu'_kr of
//                           every reaction r that changes species k
//   jr_ptr, jr_nu           the rows of J that reaction r touches: the species
//                           with a nonzero net coefficient (jr_nu), in
//                           scatter_column's order (reactants, then products
//                           that are not reactants)
//   je_ptr, je              entry of J of (row i of reaction r, column c) at
//                           je[je_ptr[r] + c * nrows + i], -1 if not in the
//                           pattern; columns c in jacobian_reaction's order:
//                           reactants, products (reversible only), efficiency
//                           species, T
//   lc_ptr, lc_row, lc_pos  L by columns (strictly lower): column i has the rows
//                           j > i at lc_row[q], their values at a[lc_pos[q]],
//                           q in lc_ptr[i] .. lc_ptr[i+1]-1
//   uc_ptr, uc_row, uc_pos  U by columns, strictly upper (rows j < i), the same way
//   order                   [nr] the reactions sorted by the code path they take
//                           (family, falloff type, PLOG levels, reversibility,
//                           numbers of species): lane j % G takes reaction
//                           order[j], so the reactions a group evaluates
//                           together mostly take the same branches
//   ch_beg, ch_end, ch_ptr  the sp_* lists cut in chunks of at most kChunk entries:
//                           chunk c covers sp_* entries ch_beg[c] .. ch_end[c]-1,
//                           species k has chunks ch_ptr[k] .. ch_ptr[k+1]-1; nch
//                           chunks in all (gather_chunks)
//   e_row, e_tpos           for each entry e of the species rows of J (e <
//                           ptr[ns]): its row, and the entry of the T row in its
//                           column (-1 if none): section C of the Jacobian
struct WarpTables {
  const int* fam;
  const int* order;
  int nch;
  const int *ch_beg, *ch_end, *ch_ptr;
  const int *e_row, *e_tpos;
  const int *lc_ptr, *lc_row, *lc_pos;
  const int *uc_ptr, *uc_row, *uc_pos;
  const int *sp_ptr, *sp_rxn;
  const double* sp_nu;
  const int* jr_ptr;
  const double* jr_nu;
  const int *je_ptr, *je;
};
static_assert(std::is_trivially_copyable_v<WarpTables>, "WarpTables is passed by value to kernels");

}  // namespace warp_state

// Owns the device buffers of a warp_state::WarpTables. The constructor reads
// the mechanism and the LU schedule back from the device (callers hold only
// their views), builds the tables on the host and uploads them. pattern must
// be the pattern of J the LU schedule was built from. Not copyable.
class WarpStateTables {
public:
  WarpStateTables(const MechanismView& m, const SparsePattern& pattern, const LuScheduleView& lu);
  ~WarpStateTables();
  WarpStateTables(const WarpStateTables&) = delete;
  WarpStateTables& operator=(const WarpStateTables&) = delete;

  warp_state::WarpTables view() const { return t_; }

private:
  warp_state::WarpTables t_{};
  std::vector<void*> owned_;
};
