// M3.0: SUNDIALS CVODE with NVECTOR_CUDA, linked the way cuSMOKE links it.
// Integrates n independent linear chains A -> B -> C,
//   dA/dt = -a A,   dB/dt = a A - b_s B,   A(0) = 1, B(0) = 0,
// with stiffness b_s/a from 10 to 1e5 across the batch, and compares the end
// state with the exact solution. Twice: matrix-free (SPGMR, Jacobian-vector
// products by finite differences, as in M3.3), and with the block-diagonal
// Jacobian in SUNMatrix_cuSparse block-CSR solved by cuSolverSp batched QR (as
// in M3.5). It tests the toolchain, not cuSMOKE: it fails if SUNDIALS was built
// without CUDA or with 64-bit indices, or if a solver module does not link.
//
// The vector is state-major (A_s, B_s at 2s, 2s+1) because block-CSR needs each
// state's unknowns contiguous. The batch reactor's layout is an M3.1 decision;
// this test does not make it.
//
// Usage: test_sundials [n states, default 1000]
#include "cuCommon.cuh"
#include <cvode/cvode.h>
#include <nvector/nvector_cuda.h>
#include <sunlinsol/sunlinsol_cusolversp_batchqr.h>
#include <sunlinsol/sunlinsol_spgmr.h>
#include <sunmatrix/sunmatrix_cusparse.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

static_assert(sizeof(sunindextype) == 4,
              "SUNDIALS must be built with SUNDIALS_INDEX_SIZE=32 (SUNMatrix_cuSparse needs it)");
static_assert(std::is_same<sunrealtype, double>::value,
              "SUNDIALS must be built in double precision");

// SUNDIALS functions return 0 on success; constructors return nullptr on failure.
#define SUN_CHECK(call)                                                                    \
  do {                                                                                     \
    const int r_ = (call);                                                                 \
    if (r_ != 0) {                                                                         \
      std::fprintf(stderr, "%s failed with %d at %s:%d\n", #call, r_, __FILE__, __LINE__); \
      std::exit(EXIT_FAILURE);                                                             \
    }                                                                                      \
  } while (0)

template <class T>
T not_null(T p, const char* what) {
  if (!p) {
    std::fprintf(stderr, "%s returned nullptr\n", what);
    std::exit(EXIT_FAILURE);
  }
  return p;
}

constexpr double a = 1.0;      // A -> B rate [1/s], the same in every state
constexpr double t_end = 1.0;  // [s]
constexpr int block = 256;     // threads per block for the two kernels below

struct Problem {
  int n;            // states
  const double* b;  // B -> C rate of each state [1/s], device, [n]
};

__global__ void rhs_kernel(int n, const double* b, const double* y, double* ydot) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;
  const double A = y[2 * s], B = y[2 * s + 1];
  ydot[2 * s] = -a * A;
  ydot[2 * s + 1] = a * A - b[s] * B;
}

// Block s of the Jacobian, pattern (0,0) (1,0) (1,1): values -a, a, -b_s.
__global__ void jac_kernel(int n, const double* b, double* J) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n)
    return;
  J[3 * s] = -a;
  J[3 * s + 1] = a;
  J[3 * s + 2] = -b[s];
}

// CVODE callbacks. The kernels go to the default stream, the same one the
// NVECTOR_CUDA operations use, so no synchronization is needed. A negative
// return value tells CVODE the failure is unrecoverable.
int rhs(sunrealtype, N_Vector y, N_Vector ydot, void* user) {
  const Problem& p = *static_cast<const Problem*>(user);
  rhs_kernel<<<(p.n + block - 1) / block, block>>>(p.n, p.b, N_VGetDeviceArrayPointer_Cuda(y),
                                                   N_VGetDeviceArrayPointer_Cuda(ydot));
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int jac(sunrealtype, N_Vector, N_Vector, SUNMatrix J, void* user, N_Vector, N_Vector, N_Vector) {
  const Problem& p = *static_cast<const Problem*>(user);
  jac_kernel<<<(p.n + block - 1) / block, block>>>(p.n, p.b, SUNMatrix_cuSparse_Data(J));
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

struct Result {
  long nst, nfe, nni, nli;
  double err_A, err_B;  // largest relative error over the batch
};

Result integrate(SUNContext ctx, const Problem& p, const std::vector<double>& b_host, bool direct,
                 cusparseHandle_t cusp, cusolverSpHandle_t cusol) {
  N_Vector y = not_null(N_VNew_Cuda(2 * p.n, ctx), "N_VNew_Cuda");
  double* yh = N_VGetHostArrayPointer_Cuda(y);
  for (int s = 0; s < p.n; s++) {
    yh[2 * s] = 1.0;
    yh[2 * s + 1] = 0.0;
  }
  N_VCopyToDevice_Cuda(y);

  void* cv = not_null(CVodeCreate(CV_BDF, ctx), "CVodeCreate");
  SUN_CHECK(CVodeInit(cv, rhs, 0.0, y));
  SUN_CHECK(CVodeSStolerances(cv, 1e-8, 1e-14));
  SUN_CHECK(CVodeSetUserData(cv, const_cast<Problem*>(&p)));
  // CVODE's default limit of 500 steps per call is too low for SPGMR without a
  // preconditioner: one Krylov space must resolve every state's eigenvalues at
  // once, so its step count grows with the batch (laptop, 2026-10-26: 296 steps
  // for 2 states, 3569 for 1000; batched QR 295 and 496). M3.3 will see this.
  SUN_CHECK(CVodeSetMaxNumSteps(cv, 100000));

  SUNMatrix J = nullptr;
  SUNLinearSolver ls;
  if (direct) {
    // One sparsity pattern shared by all n blocks: row pointers and column
    // indices of a single 2x2 block, values stored block after block.
    J = not_null(SUNMatrix_cuSparse_NewBlockCSR(p.n, 2, 2, 3, cusp, ctx),
                 "SUNMatrix_cuSparse_NewBlockCSR");
    SUN_CHECK(SUNMatrix_cuSparse_SetFixedPattern(J, SUNTRUE));
    int rowptrs[3] = {0, 1, 3};
    int colvals[3] = {0, 0, 1};
    SUN_CHECK(SUNMatrix_cuSparse_CopyToDevice(J, nullptr, rowptrs, colvals));
    ls = not_null(SUNLinSol_cuSolverSp_batchQR(y, J, cusol, ctx), "SUNLinSol_cuSolverSp_batchQR");
    SUN_CHECK(CVodeSetLinearSolver(cv, ls, J));
    SUN_CHECK(CVodeSetJacFn(cv, jac));
  } else {
    ls = not_null(SUNLinSol_SPGMR(y, SUN_PREC_NONE, 0, ctx), "SUNLinSol_SPGMR");
    SUN_CHECK(CVodeSetLinearSolver(cv, ls, nullptr));
  }

  sunrealtype t;
  SUN_CHECK(CVode(cv, t_end, y, &t, CV_NORMAL));
  N_VCopyFromDevice_Cuda(y);  // synchronizes

  Result r{};
  SUN_CHECK(CVodeGetNumSteps(cv, &r.nst));
  SUN_CHECK(CVodeGetNumRhsEvals(cv, &r.nfe));
  SUN_CHECK(CVodeGetNumNonlinSolvIters(cv, &r.nni));
  SUN_CHECK(CVodeGetNumLinIters(cv, &r.nli));

  // A = exp(-a t), B = a/(b - a) (exp(-a t) - exp(-b t)).
  for (int s = 0; s < p.n; s++) {
    const double bs = b_host[s];
    const double A = std::exp(-a * t);
    const double B = a / (bs - a) * (std::exp(-a * t) - std::exp(-bs * t));
    r.err_A = std::max(r.err_A, std::abs(yh[2 * s] - A) / A);
    r.err_B = std::max(r.err_B, std::abs(yh[2 * s + 1] - B) / B);
  }

  CVodeFree(&cv);
  SUN_CHECK(SUNLinSolFree(ls));
  if (J)
    SUNMatDestroy(J);
  N_VDestroy(y);
  return r;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 1000;
  if (n < 2) {
    std::fprintf(stderr, "usage: %s [n states >= 2]\n", argv[0]);
    return 1;
  }

  // b_s log-spaced from 10 to 1e5: the batch mixes mildly and very stiff states.
  std::vector<double> b_host(n);
  for (int s = 0; s < n; s++)
    b_host[s] = std::pow(10.0, 1.0 + 4.0 * s / (n - 1));
  double* b_dev;
  CUDA_CHECK(cudaMalloc(&b_dev, n * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(b_dev, b_host.data(), n * sizeof(double), cudaMemcpyHostToDevice));
  const Problem p{n, b_dev};

  SUNContext ctx;
  SUN_CHECK(SUNContext_Create(SUN_COMM_NULL, &ctx));
  cusparseHandle_t cusp;
  cusolverSpHandle_t cusol;
  if (cusparseCreate(&cusp) != CUSPARSE_STATUS_SUCCESS
      || cusolverSpCreate(&cusol) != CUSOLVER_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuSPARSE/cuSOLVER handle creation failed\n");
    return 1;
  }

  std::printf("SUNDIALS %s, CVODE BDF, %d states, b/a from 10 to 1e5, t = %g s\n", SUNDIALS_VERSION,
              n, t_end);
  std::printf("%-22s %6s %6s %6s %6s %10s %10s\n", "linear solver", "nst", "nfe", "nni", "nli",
              "max err A", "max err B");

  // The tolerance is loose against rtol = 1e-8 on purpose: CVODE controls the
  // local error, and the global error is typically 10-100x larger.
  const double tol = 1e-5;
  bool ok = true;
  for (bool direct : {false, true}) {
    const Result r = integrate(ctx, p, b_host, direct, cusp, cusol);
    std::printf("%-22s %6ld %6ld %6ld %6ld %10.2e %10.2e\n",
                direct ? "cuSolverSp batch QR" : "SPGMR (matrix-free)", r.nst, r.nfe, r.nni, r.nli,
                r.err_A, r.err_B);
    ok = ok && r.err_A < tol && r.err_B < tol;
  }

  cusolverSpDestroy(cusol);
  cusparseDestroy(cusp);
  SUN_CHECK(SUNContext_Free(&ctx));
  CUDA_CHECK(cudaFree(b_dev));

  std::printf(ok ? "sundials test passed\n" : "FAILED: relative error above %g\n", tol);
  return ok ? 0 : 1;
}
