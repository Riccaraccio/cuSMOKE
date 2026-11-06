#pragma once
// M3.6 plumbing: what a Rosenbrock-W step may ask of the problem, for one
// state on the CPU. The method itself (tableau, stages, error estimate, step
// control) is the user's, in tests/rosw_method.h. No CUDA, no OpenSMOKE++.
// docs/rosenbrock.md.
//
// The problem is y' = f(t, y), y of size n. The stepper sees it only through
// four calls, each counted in `counters`:
//   rhs(t, y, f)        f = f(t, y)
//   jacobian(t, y, J)   J ~ df/dy at (t, y), one value per entry of pattern()
//                       (CSR, row = component of f, column = component of y).
//                       It may be approximate (FixedMW, third body dropped,
//                       lagged): a W-method keeps its order with any J.
//   factor(J, g)        factors M = I - g J by the fixed schedule of lu()
//                       (no pivoting). false if a pivot is zero or not finite.
//   solve(b, x)         x = M^-1 b with the factors of the last factor().
//                       b and x may be the same array.
// The GPU kernel will make the same four calls per state, to
// device_batch_reactor_rhs (src/ReactorDevice.cuh),
// device_batch_reactor_jacobian (src/JacobianDevice.cuh), assemble_lu +
// factor_lu and solve_lu (src/LUFactorDevice.cuh), so a CPU step written
// against this interface ports call for call.
#include "JacobianPattern.h"
#include "lu_reference.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

struct RoswCounters {
  long rhs = 0;       // rhs() calls (the stepper's own; a finite-difference J has its own cost)
  long jacobian = 0;  // jacobian() calls
  long factor = 0;    // factor() calls, failed ones included
  long solve = 0;     // solve() calls
  double min_pivot = INFINITY;  // smallest last_pivot() over the factor() calls
};

class RoswProblem {
public:
  // jp: the pattern J is given in, with the diagonal. lu: symbolic_lu(jp, perm).
  // Both must outlive the problem.
  RoswProblem(const SparsePattern& jp, const LuSymbolic& lu) : jp_(jp), lu_(lu) {
    if (jp.n != lu.n || static_cast<int>(lu.from_a.size()) != jp.nnz())
      throw std::invalid_argument("RoswProblem: the LU schedule is not of this pattern");
  }
  virtual ~RoswProblem() = default;
  RoswProblem(const RoswProblem&) = delete;
  RoswProblem& operator=(const RoswProblem&) = delete;

  int n() const { return jp_.n; }
  int nnz() const { return jp_.nnz(); }  // size of the J array
  const SparsePattern& pattern() const { return jp_; }
  const LuSymbolic& lu() const { return lu_; }

  void rhs(double t, const double* y, double* f) {
    ++counters.rhs;
    eval_rhs(t, y, f);
  }

  void jacobian(double t, const double* y, double* J) {
    ++counters.jacobian;
    eval_jacobian(t, y, J);
  }

  bool factor(const double* J, double g) {
    ++counters.factor;
    a_ = assemble_newton(jp_, lu_, J, g);
    last_pivot_ = lu_factor_reference(lu_, a_);
    counters.min_pivot = std::min(counters.min_pivot, last_pivot_);
    factored_ = last_pivot_ > 0.
                && std::all_of(a_.begin(), a_.end(), [](double v) { return std::isfinite(v); });
    return factored_;
  }

  void solve(const double* b, double* x) {
    if (!factored_)
      throw std::logic_error("RoswProblem::solve: no successful factor() before it");
    ++counters.solve;
    b_.assign(b, b + n());
    const std::vector<double> x_ = lu_solve_reference(lu_, a_, b_);
    std::copy(x_.begin(), x_.end(), x);
  }

  // Smallest |u_ii| / max_j |m_ij| of the last factor() (lu_factor_reference):
  // how close the last M came to needing a pivot.
  double last_pivot() const { return last_pivot_; }

  RoswCounters counters;

protected:
  virtual void eval_rhs(double t, const double* y, double* f) = 0;
  virtual void eval_jacobian(double t, const double* y, double* J) = 0;

private:
  const SparsePattern& jp_;
  const LuSymbolic& lu_;
  std::vector<double> a_, b_;  // factors in lu order; solve's copy of b
  double last_pivot_ = 0.;
  bool factored_ = false;
};

// The full n x n pattern, for small test problems and for an exact (dense)
// Jacobian. Factor it with symbolic_lu(p, natural_order(n)).
inline SparsePattern dense_pattern(int n) {
  SparsePattern p;
  p.n = n;
  p.ptr.resize(n + 1);
  p.idx.reserve(static_cast<std::size_t>(n) * n);
  for (int r = 0; r < n; ++r) {
    p.ptr[r] = r * n;
    for (int c = 0; c < n; ++c)
      p.idx.push_back(c);
  }
  p.ptr[n] = n * n;
  return p;
}
