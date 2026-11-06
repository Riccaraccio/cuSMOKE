// M3.6 plumbing: checks the user's rosw_step and rosw_integrate
// (tests/rosw_method.h) on the Kaps problem, which has an exact solution for
// every eps:
//   y1' = -(2 + 1/eps) y1 + y2^2 / eps,   y2' = y1 - y2 - y2^2,   y(0) = (1, 1)
//   y1 = exp(-2t),  y2 = exp(-t)
// No OpenSMOKE++, no GPU. docs/rosenbrock.md, "Order test".
//
// 1. Order with a fixed step, eps = 1 (not stiff), for four Jacobians:
//      exact      df/dy at y
//      perturbed  df/dy + a fixed matrix of the same size as J's entries
//      frozen     df/dy at y(0) for every step (a lagged J)
//      zero       J = 0 (the method becomes explicit)
//    Global error at t = 1 for N = 8 .. 256 steps, observed order
//    log2(e_N / e_2N). A W-method of order 3 keeps order 3 with all four; a
//    classical Rosenbrock method keeps it only with the exact J (--exact-only
//    checks just that). Pass: the two finest orders >= 2.7 for each J tested.
// 2. Local error of one step from y(0), exact J: |y_new - y(h)| should fall
//    as h^4 and the estimate |err| as h^3 (order 3, embedded order 2).
//    Pass: slopes >= 3.7 and >= 2.7 over the four smallest h.
// 3. Order with a fixed step, eps = 1e-6 (stiff), exact J: printed only.
//    Rosenbrock methods can lose order on stiff problems; this shows how much.
// 4. Adaptive rosw_integrate over [0, 1], eps = 1 and 1e-6, rtol 1e-6,
//    atol 1e-10: status success and the end error <= 100 tolerance units.
//
// Exit codes: 0 passed, 1 failed, 77 (ctest: skipped) while rosw_step or
// rosw_integrate returns NotImplemented. Run the binary directly to see
// which parts ran.
#include "rosw_method.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

enum class JacMode { Exact, Perturbed, Frozen, Zero };

const char* jac_name(JacMode m) {
  switch (m) {
    case JacMode::Exact:
      return "exact";
    case JacMode::Perturbed:
      return "perturbed";
    case JacMode::Frozen:
      return "frozen";
    case JacMode::Zero:
      return "zero";
  }
  return "?";
}

void exact_solution(double t, double* y) {
  y[0] = std::exp(-2. * t);
  y[1] = std::exp(-t);
}

// Dense 2 x 2 pattern, row-major: J = (J00, J01, J10, J11).
class Kaps : public RoswProblem {
public:
  Kaps(const SparsePattern& jp, const LuSymbolic& lu, double eps, JacMode mode)
      : RoswProblem(jp, lu), eps_(eps), mode_(mode) {}

protected:
  void eval_rhs(double, const double* y, double* f) override {
    f[0] = -(2. + 1. / eps_) * y[0] + y[1] * y[1] / eps_;
    f[1] = y[0] - y[1] - y[1] * y[1];
  }

  void eval_jacobian(double, const double* y, double* J) override {
    static const double y_start[2] = {1., 1.};
    const double* at = (mode_ == JacMode::Frozen) ? y_start : y;
    J[0] = -(2. + 1. / eps_);
    J[1] = 2. * at[1] / eps_;
    J[2] = 1.;
    J[3] = -1. - 2. * at[1];
    if (mode_ == JacMode::Perturbed) {
      const double S[4] = {0.3, -0.7, 0.5, 0.2};
      for (int e = 0; e < 4; ++e)
        J[e] += S[e];
    } else if (mode_ == JacMode::Zero) {
      for (int e = 0; e < 4; ++e)
        J[e] = 0.;
    }
  }

private:
  double eps_;
  JacMode mode_;
};

struct Setup {
  SparsePattern jp = dense_pattern(2);
  LuSymbolic lu = symbolic_lu(jp, natural_order(2));
};

double max_abs_diff(const double* a, const double* b) {
  return std::max(std::abs(a[0] - b[0]), std::abs(a[1] - b[1]));
}

// N fixed steps over [0, 1]; the max-norm error at t = 1, or -1 on failure.
double fixed_step_error(const Setup& s, double eps, JacMode mode, int N, RoswStatus& status) {
  Kaps p(s.jp, s.lu, eps, mode);
  double y[2], y_new[2], err[2], ex[2];
  exact_solution(0., y);
  const double h = 1. / N;
  for (int i = 0; i < N; ++i) {
    status = rosw_step(p, i * h, y, h, y_new, err);
    if (status != RoswStatus::Success)
      return -1.;
    y[0] = y_new[0];
    y[1] = y_new[1];
  }
  exact_solution(1., ex);
  return max_abs_diff(y, ex);
}

// Least-squares slope of log(e) against log(h).
double slope(const std::vector<double>& h, const std::vector<double>& e) {
  const int n = static_cast<int>(h.size());
  double sx = 0., sy = 0., sxx = 0., sxy = 0.;
  for (int i = 0; i < n; ++i) {
    const double x = std::log(h[i]), y = std::log(e[i]);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

// Part 1 / 3. Returns false on a failed check; sets not_implemented.
bool order_table(const Setup& s, double eps, JacMode mode, bool check, bool& not_implemented) {
  const int Ns[] = {8, 16, 32, 64, 128, 256};
  std::vector<double> e;
  std::printf("  J %-9s", jac_name(mode));
  for (int N : Ns) {
    RoswStatus st = RoswStatus::Success;
    const double err = fixed_step_error(s, eps, mode, N, st);
    if (st == RoswStatus::NotImplemented) {
      not_implemented = true;
      std::printf(" rosw_step not implemented\n");
      return true;
    }
    if (st != RoswStatus::Success) {
      std::printf(" N %d: %s\n", N, rosw_status_name(st));
      return !check;
    }
    e.push_back(err);
  }
  for (double x : e)
    std::printf(" %9.2e", x);
  std::printf("  | orders");
  std::vector<double> order;
  for (std::size_t i = 0; i + 1 < e.size(); ++i) {
    order.push_back(std::log2(e[i] / e[i + 1]));
    std::printf(" %5.2f", order.back());
  }
  const std::size_t m = order.size();
  const bool ok = order[m - 1] >= 2.7 && order[m - 2] >= 2.7;
  std::printf("%s\n", check ? (ok ? "  ok" : "  FAIL (< 2.7)") : "");
  return !check || ok;
}

// Part 2.
bool local_error(const Setup& s, bool& not_implemented) {
  Kaps p(s.jp, s.lu, 1., JacMode::Exact);
  std::vector<double> hs, true_err, est;
  std::printf("  %10s %12s %12s\n", "h", "|y_new-y(h)|", "|err|");
  for (int j = 0; j < 7; ++j) {
    const double h = 0.4 * std::ldexp(1., -j);
    double y[2], y_new[2], err[2], ex[2];
    exact_solution(0., y);
    const RoswStatus st = rosw_step(p, 0., y, h, y_new, err);
    if (st == RoswStatus::NotImplemented) {
      not_implemented = true;
      std::printf("  rosw_step not implemented\n");
      return true;
    }
    if (st != RoswStatus::Success) {
      std::printf("  h %g: %s\n", h, rosw_status_name(st));
      return false;
    }
    exact_solution(h, ex);
    hs.push_back(h);
    true_err.push_back(max_abs_diff(y_new, ex));
    est.push_back(std::max(std::abs(err[0]), std::abs(err[1])));
    std::printf("  %10.4g %12.3e %12.3e\n", h, true_err.back(), est.back());
  }
  const std::vector<double> h4(hs.end() - 4, hs.end()), t4(true_err.end() - 4, true_err.end()),
      e4(est.end() - 4, est.end());
  const double st = slope(h4, t4), se = slope(h4, e4);
  const bool ok = st >= 3.7 && se >= 2.7;
  std::printf(
      "  slopes over the 4 smallest h: local error %.2f (want >= 3.7), estimate %.2f "
      "(want >= 2.7)  %s\n",
      st, se, ok ? "ok" : "FAIL");
  return ok;
}

// Part 4.
bool adaptive(const Setup& s, double eps, bool& not_implemented) {
  Kaps p(s.jp, s.lu, eps, JacMode::Exact);
  const double atol[2] = {1e-10, 1e-10};
  RoswOptions o;
  o.rtol = 1e-6;
  o.atol = atol;
  double y[2], ex[2];
  exact_solution(0., y);
  const RoswStats st = rosw_integrate(p, 0., 1., y, o);
  if (st.status == RoswStatus::NotImplemented) {
    not_implemented = true;
    std::printf("  eps %-6g rosw_integrate not implemented\n", eps);
    return true;
  }
  exact_solution(1., ex);
  double units = 0.;
  for (int k = 0; k < 2; ++k)
    units = std::max(units, std::abs(y[k] - ex[k]) / (o.rtol * std::abs(ex[k]) + atol[k]));
  if (std::isnan(units))
    units = INFINITY;
  const bool ok = st.status == RoswStatus::Success && units <= 100.;
  std::printf(
      "  eps %-6g %s, steps %ld, rejected %ld, rhs %ld, J %ld, factor %ld, solve %ld, "
      "error %.2f tolerance units  %s\n",
      eps, rosw_status_name(st.status), st.steps, st.rejected, p.counters.rhs, p.counters.jacobian,
      p.counters.factor, p.counters.solve, units, ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  bool exact_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--exact-only") == 0) {
      exact_only = true;
    } else {
      std::fprintf(stderr, "usage: %s [--exact-only]\n", argv[0]);
      return 2;
    }
  }
  const Setup s;
  bool ok = true, ni = false;

  std::printf("rosw_order: 1. fixed step, eps = 1, global error at t = 1 for N = 8 .. 256\n");
  for (JacMode m : {JacMode::Exact, JacMode::Perturbed, JacMode::Frozen, JacMode::Zero}) {
    const bool check = !exact_only || m == JacMode::Exact;
    ok = order_table(s, 1., m, check, ni) && ok;
    if (ni)
      break;
  }
  std::printf("rosw_order: 2. one step from y(0), eps = 1, exact J\n");
  if (!ni)
    ok = local_error(s, ni) && ok;
  else
    std::printf("  skipped: rosw_step not implemented\n");
  std::printf("rosw_order: 3. fixed step, eps = 1e-6 (stiff), exact J (no check)\n");
  if (!ni)
    order_table(s, 1e-6, JacMode::Exact, false, ni);
  else
    std::printf("  skipped: rosw_step not implemented\n");
  std::printf("rosw_order: 4. rosw_integrate over [0, 1], rtol 1e-6, atol 1e-10\n");
  bool ni_integrate = false;
  for (double eps : {1., 1e-6})
    ok = adaptive(s, eps, ni_integrate) && ok;

  if (!ok) {
    std::printf("rosw_order: FAILED\n");
    return 1;
  }
  if (ni || ni_integrate) {
    std::printf("rosw_order: SKIPPED, tests/rosw_method.h is not complete yet\n");
    return 77;
  }
  std::printf("rosw_order: passed\n");
  return 0;
}
