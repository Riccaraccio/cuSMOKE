#pragma once
// Option A (M3.3): one CVODE instance over a whole batch of constant-pressure
// reactors on the GPU. NVECTOR_CUDA holds the state in the layout of
// batch_rhs (docs/layout.md, "Batch reactor state"), batch_rhs is f, and the
// Newton systems are solved matrix-free with SPGMR. The harness, baseline and
// fallback of Phase 3 (CUDA_SUMMER_PROJECT_PLAN.md). Implemented in
// CvodeBatch.cu; checked against the M3.2 CPU reference by
// tests/test_cvode_batch.cpp.

struct MechanismView;
struct ThermoView;

// CVODE tolerances: rtol |y_i| + atol_i per component, atol_Y for every Y_k,
// atol_T [K] for T.
struct CvodeTolerances {
  double rtol = 1e-7, atol_Y = 1e-12, atol_T = 1e-6;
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
  long linear_fails = 0;       // CVodeGetNumLinConvFails (GMRES did not converge)
};

// Advances n reactors over dt with one CVODE (BDF) on the GPU.
//   y          host, [n * (ns+1)], state-major, T last: the initial states in,
//              the states at dt out
//   P, rho, cp host, [n]: Pa, kg/m^3, J/(kg K); rho and cp frozen over dt
// Throws std::runtime_error if CVODE fails.
CvodeStats cvode_batch(const MechanismView& m, const ThermoView& th, int n, double dt, double* y,
                       const double* P, const double* rho, const double* cp,
                       const CvodeTolerances& tol);
