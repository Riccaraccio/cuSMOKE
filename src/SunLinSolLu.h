#pragma once
// A SUNLinearSolver for CVODE (option A, M3.5): the Newton systems
// (I - gamma J) x = b of the whole batch solved directly with the
// fixed-pattern sparse LU (LUFactor.cuh), one state per thread, or with the
// warp-per-state kernels of WarpBatch (WarpBatch.cuh).
//
// Type SUNLINEARSOLVER_DIRECT, so CVODE manages the matrix: it calls the
// Jacobian function into a block-diagonal SUNMatrix_cuSparse (one block per
// state, the pattern of jacobian_pattern), keeps a copy of J and reuses it
// over steps, forms M = I - gamma J in that matrix, and corrects the solution
// by 2 / (1 + gamrat) when gamma has changed since the last setup. This
// solver only factors M (setup) and solves (solve).
//
// With gamma set (cvode_batch's fused setup, CvodeDirectLu::fused_setup),
// CVODE instead calls cvode_batch's linear-system function, which leaves J
// in the matrix and stores gamma at *gamma; setup then assembles
// M = I - gamma J inside the factor kernel. That spares CVODE's
// SUNMatScaleAddI and its two copies of J per setup (one kernel each on a
// SUNMatrix_cuSparse; 13 to 16% of option A's GPU time on the Fatehi cells,
// bench/README.md, "Nsight Systems on the A30").
//
// (A SUNLINEARSOLVER_MATRIX_EMBEDDED solver would get neither: CVODE never
// calls its setup, src/cvode/cvode_ls.c in SUNDIALS 7.9, so it would have to
// re-evaluate J and refactor at every Newton iteration.)
//
// Implemented in SunLinSolLu.cu; used by cvode_batch (CvodeBatch.h).
#include <sundials/sundials_linearsolver.h>

struct LuScheduleView;
class WarpBatch;

// n states; lu: the schedule of symbolic_lu(pattern, perm) on the device
// (LuSchedule), for the same pattern as the SUNMatrix. warp: nullptr for the
// thread-per-state kernels (factors entry-major), or a WarpBatch built on the
// same pattern and schedule, which must outlive the solver (factors
// state-major, plus the pivot reciprocals). Allocates the factors (n *
// lu.nnz_lu doubles), the pivot reciprocals (warp only, n * lu.n) and the
// pivot flags on the device; SUNLinSolFree releases them. gamma: nullptr if
// the matrix holds M = I - gamma J at setup (CVODE's default linear system),
// or where the caller's linear-system function stores gamma, the matrix then
// holding J; it must outlive the solver. Returns nullptr on failure.
SUNLinearSolver SUNLinSol_cuSmokeLU(int n, const LuScheduleView& lu, SUNContext ctx,
                                    const WarpBatch* warp = nullptr,
                                    const double* gamma = nullptr);
