#pragma once
// Option A (M3.3): one CVODE instance over a whole batch of constant-pressure
// reactors on the GPU. NVECTOR_CUDA holds the state in the layout of
// batch_rhs (docs/layout.md, "Batch reactor state"), batch_rhs is f, and the
// Newton systems are solved directly with the fixed-pattern sparse LU (M3.5,
// CvodeDirectLu), or matrix-free with SPGMR (M3.3, the low-memory option). The harness, baseline
// and fallback of Phase 3 (CUDA_SUMMER_PROJECT_PLAN.md). Implemented in CvodeBatch.cu; checked
// against the M3.2 CPU reference by tests/test_cvode_batch.cpp.

struct MechanismView;
struct ThermoView;
struct SparsePattern;
struct LuScheduleView;

// CVODE tolerances: rtol |y_i| + atol_i per component, atol_Y for every Y_k,
// atol_T [K] for T. nonnegative: CVODE keeps every Y_k >= 0
// (CVodeSetConstraints), as the M3.2 reference does. Off by default: the RHS
// has no lower bound on Y_k (ReactorDevice.cuh), so a species left slightly
// below 0 decays back, and the direct LU is more accurate without the
// constraint, which also stalled it on some batches (docs/cvode_batch.md).
// dgmax_lsetup and lsetup_frequency: when CVODE redoes the linear-solver
// setup (with the direct LU, a new factorization): when gamma has changed by
// more than dgmax_lsetup (CVodeSetDeltaGammaMaxLSetup) or every
// lsetup_frequency steps (CVodeSetLSetupFrequency). 0: CVODE's defaults
// (0.3 and 20). For the experiment in docs/snapshot.md.
struct CvodeTolerances {
  double rtol = 1e-7, atol_Y = 1e-12, atol_T = 1e-6;
  bool nonnegative = false;
  double dgmax_lsetup = 0.;
  int lsetup_frequency = 0;
};

// Counters of the one CVODE run (the batch shares them: one step size, one
// Newton iteration for every state).
struct CvodeStats {
  long steps = 0;             // CVodeGetNumSteps
  long rhs_evals = 0;         // CVodeGetNumRhsEvals (batch_rhs launches by CVODE)
  long lin_rhs_evals = 0;     // CVodeGetNumLinRhsEvals (batch_rhs launches for the
                              // difference-quotient Jacobian-vector products of SPGMR)
  long newton_iters = 0;      // CVodeGetNumNonlinSolvIters
  long linear_iters = 0;      // CVodeGetNumLinIters (GMRES iterations)
  long error_test_fails = 0;  // CVodeGetNumErrTestFails
  long newton_fails = 0;      // CVodeGetNumNonlinSolvConvFails
  long linear_fails = 0;      // CVodeGetNumLinConvFails (GMRES did not converge; for the
                              // direct LU: failed solves)
  long jac_evals = 0;         // CVodeGetNumJacEvals (batch_jacobian launches; 0 for SPGMR)
  long lin_setups = 0;        // CVodeGetNumLinSolvSetups (LU factorizations with the direct LU)
  long constraint_fails = 0;  // CVodeGetNumConstraintFails (steps cut because some Y_k < 0)
  long constraint_corrections = 0;  // CVodeGetNumConstraintCorrections
};

// Direct sparse LU for the Newton systems instead of SPGMR (M3.5): J into a
// block-diagonal SUNMatrix_cuSparse with this pattern, M = I - gamma J formed
// by CVODE, factored and solved by SUNLinSol_cuSmokeLU (SunLinSolLu.h).
// lanes: the kernels of the RHS, J and the LU. 8, 16 or 32 (default): the
// warp-per-state kernels of WarpBatch (WarpBatch.cuh), with that many lanes
// per state, everything state-major (docs/layout.md, "Option A
// warp-per-state"; faster on the A30 at every operation at the Fatehi batch
// size, docs/cvode_batch.md, "Warp-per-state kernels"). 0: the
// thread-per-state kernels (batch_rhs, batch_jacobian entry-major +
// entry_to_state_major, batch_lu_factor / batch_lu_solve).
struct CvodeDirectLu {
  const SparsePattern* pattern = nullptr;  // host: jacobian_pattern(mt, ThirdBody::Exact)
  const LuScheduleView* lu = nullptr;      // device: LuSchedule(symbolic_lu(*pattern, perm)).view()
  int lanes = 32;
  // true: cvode_batch's linear-system function keeps J in the matrix and the
  // LU setup assembles I - gamma J in its kernel (SunLinSolLu.h); false:
  // CVODE's default, which copies J and forms I - gamma J with
  // SUNMatScaleAddI before every setup. Same factors either way.
  bool fused_setup = true;
};

// Advances n reactors over dt with one CVODE (BDF) on the GPU.
//   y          host, [n * (ns+1)], state-major, T last: the initial states in,
//              the states at dt out
//   P, rho, cp host, [n]: Pa, kg/m^3, J/(kg K); rho and cp frozen over dt
//   direct     the direct sparse LU (the solver to use, M3.5), or nullptr for
//              matrix-free SPGMR without preconditioner (M3.3: slower on every
//              test batch with chemistry, kept as the low-memory option for
//              large mechanisms; docs/cvode_batch.md). SPGMR always uses the
//              thread-per-state batch_rhs.
// Throws std::runtime_error if CVODE fails, std::invalid_argument if
// direct->lanes is not 0, 8, 16 or 32 or WarpBatch does not fit.
CvodeStats cvode_batch(const MechanismView& m, const ThermoView& th, int n, double dt, double* y,
                       const double* P, const double* rho, const double* cp,
                       const CvodeTolerances& tol, const CvodeDirectLu* direct);
