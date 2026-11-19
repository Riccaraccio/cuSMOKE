#pragma once
// Option A's batch kernels, warp-per-state (written at the user's request,
// 2026-11-17): the RHS, the Jacobian and the sparse LU of every state of a
// batch, with a group of 8, 16 or 32 lanes per state (WarpStateDevice.cuh, the
// device functions option C uses). Same results as batch_rhs (Reactor.cuh),
// batch_jacobian (Jacobian.cuh) and batch_lu_factor / batch_lu_solve
// (LUFactor.cuh) up to rounding; every layout is state-major, CVODE's own
// (docs/layout.md, "Option A warp-per-state"), so the Jacobian needs no
// entry_to_state_major copy and the LU reads and writes CVODE's vectors and
// matrix contiguously. cvode_batch's default since 2026-11-18
// (CvodeDirectLu::lanes, CvodeBatch.h). test_warp_batch checks
// the kernels against the thread-per-state ones and times both.
//
// The grid holds as many groups as fit on the GPU at once (or fewer, for a
// small batch); each group takes states s, s + groups, ... All work is
// launched on the caller's stream, without synchronizing.

#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "Radiation.h"
#include "ThermoView.cuh"
#include "WarpStateTables.cuh"

#include <cuda_runtime.h>
#include <cstddef>

class WarpBatch {
public:
  // pattern: the pattern of J that lu was built from (as WarpStateTables).
  // lanes: lanes per state, 8, 16 or 32. Throws std::invalid_argument if lanes
  // is none of those or a group's shared memory does not fit in a block.
  WarpBatch(const MechanismView& m, const ThermoView& th, const SparsePattern& pattern,
            const LuScheduleView& lu, int lanes = 32);
  ~WarpBatch();
  WarpBatch(const WarpBatch&) = delete;
  WarpBatch& operator=(const WarpBatch&) = delete;

  // batch_rhs: y, dy [n * (ns+1)] state-major, T last; P, rho, cp [n]. rad:
  // the optically thin radiation of device_batch_reactor_rhs (default off).
  void rhs(double t, int n, const double* y, double* dy, const double* P, const double* rho,
           const double* cp, const Radiation& rad = {}, cudaStream_t stream = 0) const;

  // batch_jacobian, state-major: entry e of state s at J[s * nnz(J) + e], the
  // layout of CVODE's block SUNMatrix_cuSparse. rad: accepted for the RHS's
  // sake, not used yet: like batch_jacobian, J has no radiation term (an
  // approximate J, which a Newton iteration tolerates).
  void jacobian(int n, const double* y, const double* P, const double* rho, const double* cp,
                double* J, const Radiation& rad = {}, cudaStream_t stream = 0) const;

  // batch_lu_factor from M = I - gamma J, formed by the caller in the pattern
  // of J, state-major (M[s * nnz(J) + e], as CVODE forms it). Writes the
  // factors a [n * nnz(L+U)], state-major (a[s * nnz(L+U) + p]), the pivot
  // reciprocals pinv [n * (ns+1)] (1/u_ii, for lu_solve) and, if pivot_ok is
  // not null, pivot_ok[s] = 1 if every pivot of state s is finite and nonzero.
  void lu_factor(int n, const double* M, double* a, double* pinv, int* pivot_ok = nullptr,
                 cudaStream_t stream = 0) const;

  // lu_factor with M = I - gamma J assembled inside the kernel (as
  // batch_lu_setup does) from J in the pattern of J, state-major (the layout
  // of jacobian). Same factors as lu_factor on M = -gamma J + I formed
  // elementwise, bit for bit up to the sign of zeros. Spares CVODE's
  // SUNMatScaleAddI and its copies of J (cvode_batch, CvodeDirectLu::fused_setup).
  void lu_setup(int n, double gamma, const double* J, double* a, double* pinv,
                int* pivot_ok = nullptr, cudaStream_t stream = 0) const;

  // x = M^{-1} b with the factors of lu_factor or lu_setup; b, x [n * (ns+1)] state-major.
  // x may be b.
  void lu_solve(int n, const double* a, const double* pinv, const double* b, double* x,
                cudaStream_t stream = 0) const;

  int lanes() const { return lanes_; }

  // Launch configuration of one kernel: groups per block, the most blocks the
  // GPU holds at once, dynamic shared memory per block.
  struct Launch {
    int groups_per_block = 0, max_blocks = 0;
    std::size_t shared_bytes = 0;
  };

private:
  MechanismView m_;
  ThermoView th_;
  LuScheduleView lu_;
  WarpStateTables tables_;
  int lanes_;
  int nnz_j_;
  int* ptr_d_ = nullptr;  // the pattern of J on the device
  int* idx_d_ = nullptr;
  double* q_d_ = nullptr;  // rates of progress and chunk sums, per resident group
  Launch rhs_l_, jac_l_, fac_l_, facj_l_, sol_l_;
};
