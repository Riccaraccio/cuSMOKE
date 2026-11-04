#pragma once
// Option A (M3.3): one CVODE instance over a whole batch of constant-pressure
// reactors on the GPU. NVECTOR_CUDA holds the state in the layout of
// batch_rhs (docs/layout.md, "Batch reactor state"), batch_rhs is f, and the
// Newton systems are solved matrix-free with SPGMR (M3.3) or directly with the
// fixed-pattern sparse LU (M3.5, CvodeDirectLu). The harness, baseline and
// fallback of Phase 3 (CUDA_SUMMER_PROJECT_PLAN.md). Implemented in
// CvodeBatch.cu; checked against the M3.2 CPU reference by
// tests/test_cvode_batch.cpp.

struct MechanismView;
struct ThermoView;
struct SparsePattern;
struct LuScheduleView;

// CVODE tolerances: rtol |y_i| + atol_i per component, atol_Y for every Y_k,
// atol_T [K] for T. nonnegative: CVODE keeps every Y_k >= 0
// (CVodeSetConstraints), as the M3.2 reference does by default. Without it, a
// Newton overshoot of a fast species below 0 persists (the RHS clamp removes
// its consumption) and is paid by other species of its element
// (docs/reference.md, "Negative mass fractions"; docs/cvode_batch.md).
struct CvodeTolerances {
  double rtol = 1e-7, atol_Y = 1e-12, atol_T = 1e-6;
  bool nonnegative = true;
};

// Counters of the one CVODE run (the batch shares them: one step size, one
// Newton iteration for every state).
struct CvodeStats {
  long steps = 0;              // CVodeGetNumSteps
  long rhs_evals = 0;          // CVodeGetNumRhsEvals (batch_rhs launches by CVODE)
  long lin_rhs_evals = 0;      // CVodeGetNumLinRhsEvals (batch_rhs launches for the
                               // difference-quotient Jacobian-vector products of SPGMR)
  long newton_iters = 0;       // CVodeGetNumNonlinSolvIters
  long linear_iters = 0;       // CVodeGetNumLinIters (GMRES iterations)
  long error_test_fails = 0;   // CVodeGetNumErrTestFails
  long newton_fails = 0;       // CVodeGetNumNonlinSolvConvFails
  long linear_fails = 0;       // CVodeGetNumLinConvFails (GMRES did not converge; for the
                               // direct LU: failed solves)
  long jac_evals = 0;          // CVodeGetNumJacEvals (batch_jacobian launches; 0 for SPGMR)
  long lin_setups = 0;         // CVodeGetNumLinSolvSetups (LU factorizations with the direct LU)
  long constraint_fails = 0;   // CVodeGetNumConstraintFails (steps cut because some Y_k < 0)
  long constraint_corrections = 0;   // CVodeGetNumConstraintCorrections
};

// Direct sparse LU for the Newton systems instead of SPGMR (M3.5): J from
// batch_jacobian into a block-diagonal SUNMatrix_cuSparse with this pattern,
// M = I - gamma J formed by CVODE, factored and solved by SUNLinSol_cuSmokeLU
// (SunLinSolLu.h).
struct CvodeDirectLu {
  const SparsePattern* pattern = nullptr;   // host: jacobian_pattern(mt, ThirdBody::Exact)
  const LuScheduleView* lu = nullptr;       // device: LuSchedule(symbolic_lu(*pattern, perm)).view()
};

// Advances n reactors over dt with one CVODE (BDF) on the GPU.
//   y          host, [n * (ns+1)], state-major, T last: the initial states in,
//              the states at dt out
//   P, rho, cp host, [n]: Pa, kg/m^3, J/(kg K); rho and cp frozen over dt
//   direct     nullptr: SPGMR; otherwise the direct sparse LU
// Throws std::runtime_error if CVODE fails.
CvodeStats cvode_batch(const MechanismView& m, const ThermoView& th, int n, double dt, double* y,
                       const double* P, const double* rho, const double* cp,
                       const CvodeTolerances& tol, const CvodeDirectLu* direct = nullptr);
