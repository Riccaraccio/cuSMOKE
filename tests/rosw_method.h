#pragma once
// M3.6: Rosenbrock-W integration of one state on the CPU, the twin of the
// option C kernel. docs/rosenbrock.md.
//
// The method (ROS34PW2 in the transformed form, the stages, the error
// estimate, step-size control) was written by the user. The workspace, the
// reuse of f and J after a rejection, the starting step and the Jacobian reuse
// across steps were added at the user's request (2026-11-09).
//
// The harness around it is plumbing: rosw_problem.h (what a step may call),
// test_rosw_order (order of the step on a problem with an exact solution),
// test_rosw_cpu (the reference batches). The signatures of rosw_step and
// rosw_integrate are what the two tests call. Change them together with
// tests/test_rosw_order.cpp and tests/test_rosw_cpu.cpp.
#include "rosw_problem.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

enum class RoswStatus {
  Success,
  NotImplemented,
  SingularMatrix,  // factor() failed: a zero or non-finite pivot
  NonFinite,       // NaN or inf in a stage or in the error estimate
  StepTooSmall,    // h fell below RoswOptions::h_min
  TooManySteps,    // RoswOptions::max_steps reached before t1
};

inline const char* rosw_status_name(RoswStatus s) {
  switch (s) {
    case RoswStatus::Success:
      return "success";
    case RoswStatus::NotImplemented:
      return "not implemented";
    case RoswStatus::SingularMatrix:
      return "singular matrix";
    case RoswStatus::NonFinite:
      return "non-finite value";
    case RoswStatus::StepTooSmall:
      return "step too small";
    case RoswStatus::TooManySteps:
      return "too many steps";
  }
  return "?";
}

struct RoswOptions {
  double rtol = 1e-7;
  const double* atol = nullptr;  // [n] per component (test_rosw_cpu: atol_Y for Y_k, atol_T for T)
  double h0 = 0.;                // first step; 0: estimated from f(t0, y0) (rosw_initial_step)
  double h_min = 0.;             // 0: the integrator's own floor
  double h_max = 0.;             // 0: t1 - t0
  long max_steps = 100000;       // accepted + rejected
  int jacobian_age = 1;          // accepted steps one J may serve; 1: a fresh J every step
};

struct RoswStats {
  RoswStatus status = RoswStatus::NotImplemented;
  long steps = 0;      // accepted steps
  long rejected = 0;   // steps rejected by the error test, a failed factor() or a non-finite value
  double h_last = 0.;  // step proposed after the last accepted one: a first step for the next call
};

// ROS34PW2 (Rang and Angermann 2005; PETSc TSROSWRA34PW2) in the transformed
// form u_i = sum_j Gamma_ij k_j (Hairer and Wanner IV.7):
//   (I - h gamma J) u_i = h gamma f(y + sum_{k<i} a_ik u_k) + gamma sum_{k<i} c_ik u_k
// Order 3, embedded order 2, L-stable, stiffly accurate. Row-major 4 x 4.
namespace ros34pw2 {

inline constexpr double GAMMA = 0.43586652150845900;

// clang-format off
// a = A Gamma^-1, strictly lower part.
inline constexpr double a[16] = {
    0., 0., 0., 0.,
    2.0, 0., 0., 0.,
    1.41921731745576518, -0.259232211672969781, 0., 0.,
    4.18476048231916131, -0.285192017355495986, 2.29428036027904225, 0.};

// c = diag(1/gamma) - Gamma^-1, strictly lower part.
inline constexpr double c[16] = {
    0., 0., 0., 0.,
    -4.58856072055808362, 0., 0., 0.,
    -4.18476048231916131, 0.285192017355495986, 0., 0.,
    -6.36817920012835970, -6.79562094446683673, 2.87009860433105501, 0.};
// clang-format on

// m = b^T Gamma^-1: y_new = y + sum_k m_k u_k. Stiffly accurate: m is row 4
// of a with a 1 for u_4, so y_new = Y_4 + u_4.
inline constexpr double m[4] = {4.18476048231916131, -0.285192017355495986, 2.29428036027904225,
                                1.0};

// e = m - m_hat (m_hat = b_hat^T Gamma^-1): err = sum_k e_k u_k.
inline constexpr double e[4] = {0.27774994764797034, -1.4032398951759986, 1.7726301276675511, 0.5};

// Step-size control: h_new = h * clamp(SAFETY * E^(-1/3), FAC_MIN, FAC_MAX),
// 1/3 = 1/(embedded order + 1). No growth on the step after a rejection.
// FAC_FAIL shrinks h after a failed factor() or a non-finite value.
inline constexpr double SAFETY = 0.9, FAC_MIN = 0.2, FAC_MAX = 5., FAC_FAIL = 0.25;

// Jacobian reuse (jacobian_age > 1): after a failed reuse, a fresh J for the
// next BACKOFF_FIRST accepted steps, doubled on every further failure up to
// BACKOFF_MAX, halved on every accepted step on a reused J (2026-11-17,
// docs/rosenbrock.md, "Jacobian reuse").
inline constexpr int BACKOFF_FIRST = 8, BACKOFF_MAX = 512;

}  // namespace ros34pw2

// The buffers of one state, allocated once per integration: on the GPU, the
// per-state scratch. f0 = f(t, y) at the start of the step, J its Jacobian
// (possibly older: a W-method keeps its order with any J), u the four stages.
struct RoswWork {
  std::vector<double> f0, f, Y, rhs, u, J;
  explicit RoswWork(const RoswProblem& p)
      : f0(p.n()), f(p.n()), Y(p.n()), rhs(p.n()), u(4 * p.n()), J(p.nnz()) {}
};

// The four stages of a step of size h from (t, y), given w.f0 = f(t, y) and a
// successful p.factor(J, GAMMA * h). y_new: the step's solution; err: the
// difference from the embedded solution. 3 rhs and 4 solve calls.
inline RoswStatus rosw_stages(RoswProblem& p, double t, const double* y, double h, RoswWork& w,
                              double* y_new, double* err) {
  namespace rw = ros34pw2;
  const int n = p.n();
  double* u = w.u.data();
  for (int i = 0; i < 4; ++i) {
    // Y_i = y + sum_{k<i} a_ik u_k, and f(Y_i); Y_1 = y, so f(Y_1) = f0.
    const double* f = w.f0.data();
    if (i > 0) {
      for (int j = 0; j < n; ++j) {
        double Yj = y[j];
        for (int k = 0; k < i; ++k)
          Yj += rw::a[i * 4 + k] * u[k * n + j];
        w.Y[j] = Yj;
      }
      p.rhs(t, w.Y.data(), w.f.data());
      f = w.f.data();
    }
    // (I - h gamma J) u_i = h gamma f(Y_i) + gamma sum_{k<i} c_ik u_k
    for (int j = 0; j < n; ++j) {
      double r = h * rw::GAMMA * f[j];
      for (int k = 0; k < i; ++k)
        r += rw::GAMMA * rw::c[i * 4 + k] * u[k * n + j];
      w.rhs[j] = r;
    }
    p.solve(w.rhs.data(), u + i * n);
  }

  for (int j = 0; j < n; ++j) {
    double yj = y[j], ej = 0.;
    for (int k = 0; k < 4; ++k) {
      yj += rw::m[k] * u[k * n + j];
      ej += rw::e[k] * u[k * n + j];
    }
    if (!std::isfinite(yj) || !std::isfinite(ej))
      return RoswStatus::NonFinite;
    y_new[j] = yj;
    err[j] = ej;
  }
  return RoswStatus::Success;
}

// One step of size h from (t, y), accepted or not: y_new is the step's
// solution, err the difference between it and the embedded solution (the
// local error estimate, before any norm). Evaluates f and J at (t, y) and
// factors I - gamma h J itself. y, y_new, err: [p.n()]; y_new and err must not
// alias y. test_rosw_order calls it with fixed h to measure the order.
inline RoswStatus rosw_step(RoswProblem& p, double t, const double* y, double h, double* y_new,
                            double* err) {
  RoswWork w(p);
  p.rhs(t, y, w.f0.data());
  p.jacobian(t, y, w.J.data());
  if (!p.factor(w.J.data(), ros34pw2::GAMMA * h))
    return RoswStatus::SingularMatrix;
  return rosw_stages(p, t, y, h, w, y_new, err);
}

// Weighted RMS norm of v, with weights atol_j + rtol max(|y_j|, |y2_j|).
inline double rosw_norm(int n, const double* v, const double* y, const double* y2,
                        const RoswOptions& o) {
  double s = 0.;
  for (int j = 0; j < n; ++j) {
    const double w = o.atol[j] + o.rtol * std::max(std::fabs(y[j]), std::fabs(y2[j]));
    s += (v[j] / w) * (v[j] / w);
  }
  return std::sqrt(s / n);
}

// Starting step from the time scale of the initial state (Hairer, Norsett and
// Wanner I, II.4, first part): h = 0.01 |y| / |f(y)| in the weighted norm. A
// state that barely moves (cold) gets the whole interval; one with a fast
// component gets a step that resolves it. The controller corrects the rest.
inline double rosw_initial_step(int n, const double* y, const double* f0, double span,
                                const RoswOptions& o) {
  const double d0 = rosw_norm(n, y, y, y, o), d1 = rosw_norm(n, f0, y, y, o);
  if (!(d1 > 0.) || !std::isfinite(d1))
    return span;  // f = 0: nothing to resolve
  if (d0 < 1e-5)
    return std::min(span, 1e-6);  // y ~ 0: no scale (Hairer's fallback)
  return std::min(span, 0.01 * d0 / d1);
}

// Integrates y from t0 to t1 in place with adaptive steps and ends exactly at
// t1. The error of a step is rosw_norm of err, weights atol_j + rtol max(|y_j|,
// |y_new_j|); the step is accepted when it is <= 1.
//
// Cost per attempt: 1 factor, 3 rhs, 4 solve. Per accepted step, 1 rhs (f0 at
// the new y), and 1 jacobian every o.jacobian_age accepted steps. A rejection
// keeps f0 and J (they belong to y, which has not moved); only a J reused from
// an earlier y is re-evaluated, in case it caused the rejection.
//
// A rejection on a reused J (a failed reuse) is retried with the same h and a
// fresh J: the error test failed with the J of an earlier y, not necessarily
// because h is too large. It also backs off from reuse: a fresh J for the next
// `wait` accepted steps (ros34pw2::BACKOFF_*). With jacobian_age 1 neither
// rule triggers. The option C kernel (src/RoswBatch.cu) follows the same rules.
inline RoswStats rosw_integrate(RoswProblem& p, double t0, double t1, double* y,
                                const RoswOptions& o) {
  namespace rw = ros34pw2;
  const int n = p.n();
  const double span = t1 - t0;
  const double h_max = (o.h_max > 0.) ? std::min(o.h_max, span) : span;
  const int jacobian_age = std::max(o.jacobian_age, 1);
  const double eps = std::numeric_limits<double>::epsilon();

  RoswStats s;
  RoswWork w(p);
  std::vector<double> y_new(n), err(n);

  double t = t0;
  p.rhs(t, y, w.f0.data());
  double h = (o.h0 > 0.) ? o.h0 : rosw_initial_step(n, y, w.f0.data(), span, o);
  h = std::min(h, h_max);
  int age = jacobian_age;  // accepted steps since J was evaluated: >= jacobian_age, evaluate
  int wait = 0;            // accepted steps still to take with a fresh J after a failed reuse
  int backoff = 0;         // the last wait
  bool grow = true;        // false on the step after a rejection

  while (t < t1) {
    // The step that reaches t1 (or nearly: no sliver left) ends exactly on it.
    const bool last = (t + 1.01 * h >= t1);
    const double hs = last ? t1 - t : h;
    if (hs < std::max(o.h_min, 10. * eps * std::max(std::fabs(t), std::fabs(t1)))) {
      s.status = RoswStatus::StepTooSmall;
      return s;
    }
    if (s.steps + s.rejected >= o.max_steps) {
      s.status = RoswStatus::TooManySteps;
      return s;
    }

    if (age >= jacobian_age || wait > 0) {
      p.jacobian(t, y, w.J.data());
      age = 0;
    }
    RoswStatus st = RoswStatus::SingularMatrix;
    if (p.factor(w.J.data(), rw::GAMMA * hs))
      st = rosw_stages(p, t, y, hs, w, y_new.data(), err.data());
    const double E =
        (st == RoswStatus::Success) ? rosw_norm(n, err.data(), y, y_new.data(), o) : INFINITY;

    if (E <= 1.) {
      const bool stale = age > 0;
      t = last ? t1 : t + hs;
      std::copy(y_new.begin(), y_new.end(), y);
      ++s.steps;
      ++age;
      if (wait > 0)
        --wait;
      if (stale)
        backoff /= 2;
      if (t < t1)
        p.rhs(t, y, w.f0.data());
      const double fac = (E > 0.) ? rw::SAFETY * std::pow(E, -1. / 3.) : rw::FAC_MAX;
      h = hs * std::clamp(fac, rw::FAC_MIN, grow ? rw::FAC_MAX : 1.);
      grow = true;
    } else {
      ++s.rejected;
      const bool stale = age > 0;  // J came from an earlier y: evaluate it at this one
      if (stale) {
        age = jacobian_age;
        backoff = backoff ? std::min(2 * backoff, rw::BACKOFF_MAX) : rw::BACKOFF_FIRST;
        wait = backoff;
      }
      if (stale && st == RoswStatus::Success)  // failed reuse: same h, fresh J
        h = hs;
      else if (st == RoswStatus::Success)  // error test failed
        h = hs * std::max(rw::FAC_MIN, rw::SAFETY * std::pow(E, -1. / 3.));
      else  // singular matrix or non-finite value
        h = hs * rw::FAC_FAIL;
      grow = false;
    }
    h = std::min(h, h_max);
  }

  s.h_last = h;
  s.status = RoswStatus::Success;
  return s;
}
