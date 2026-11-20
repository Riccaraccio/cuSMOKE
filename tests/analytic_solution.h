#pragma once
// Exact end states of the toy mechanism tests/kinetics/analytic for the
// batch-reactor model of src/ReactorDevice.cuh (docs/analytic.md). No CUDA,
// OpenSMOKE++ or SUNDIALS here: plain math in long double.
//
// The model, for species of equal molecular weight MW and NASA polynomials
// with a2..a5 = 0 and a common a1 (cp = a1 R at every T):
//   dY_k/dt = MW wdot_k / rho0,  dT/dt = Q / (rho0 cp0)
// with rho0 and cp0 frozen (the dataset's), while wdot uses the ideal-gas
// concentrations c_k = rho(T) Y_k / MW, rho(T) = P MW / (R T). For a
// first-order reaction with rate constant k(T), every Y_k then obeys
//   dY/dt = -k(T) phi (T0 / T) Y,   phi = P MW / (R T0 rho0)  (1 when rho0 is
// the ideal-gas density at the initial state).
//
// Chains Ai => Bi => Ci (constant k, no heat of reaction: T stays at T0):
// linear, closed form (Bateman).
//
// Runaway X => Y (Arrhenius, exothermic): h = R (a1 T + a6), so
// Q = R (a6_X - a6_Y) r and T is linear in Y_X,
//   T = T0 + beta (X0 - X),   beta = R (a6_X - a6_Y) / (MW cp0).
// With s = ln(X0 / X), ds/dt = phi (T0 / T) k(T), so the time to reach s is
//   t(s) = integral_0^s T(u) / (phi T0 k(T(u))) du,  T(u) = T0 + beta X0 (1 - e^-u),
// a smooth integrand. runaway_exact finds s with t(s) = dt by composite
// Gauss-Legendre quadrature over panels small in u and in T, and Newton in
// the panel where t crosses dt.
#include <algorithm>
#include <cmath>
#include <stdexcept>

constexpr double analytic_R = 8314.4621;  // J/(kmol K), as R_kmol_K (KineticsDevice.cuh)

struct ChainEnd {
  double A, B, C;
};

// Ai => Bi (k1) => Ci (k2), mass fractions, after time t. k1 != k2.
inline ChainEnd chain_exact(double A0, double B0, double C0, double k1, double k2, double t) {
  using L = long double;
  if (k1 == k2)
    throw std::invalid_argument("chain_exact: k1 == k2");
  const L K1 = k1, K2 = k2, T = t, d = K1 - K2;
  const L eA = std::exp(-K1 * T), eB = std::exp(-K2 * T);
  const L gap = -eB * std::expm1(-d * T);  // eB - eA, without cancellation
  const L oneA = -std::expm1(-K1 * T), oneB = -std::expm1(-K2 * T);  // 1 - eA, 1 - eB
  ChainEnd e;
  e.A = static_cast<double>(A0 * eA);
  e.B = static_cast<double>(B0 * eB + A0 * K1 / d * gap);
  e.C = static_cast<double>(C0 + B0 * oneB + A0 * (K1 * oneB - K2 * oneA) / d);
  return e;
}

struct RunawayParams {
  double lnA = 0., beta_T = 0., EoverR = 0.;  // k = exp(lnA + beta_T ln T - EoverR / T)
  double T0 = 0., X0 = 0., Y0 = 0.;           // initial T [K], Y_X, Y_Y
  double phi = 1.;                            // P MW / (R T0 rho0)
  double beta = 0.;                           // dT/d(X0 - X) [K]
};

struct RunawayEnd {
  double X, Y, T;
  double s;  // ln(X0 / X)
};

// Panel controls of the quadrature: a panel spans at most du_max in u and
// dT_max in T. Halving both changes the end states by about 1e-16
// (make_analytic checks it on every batch).
struct RunawayQuadrature {
  double du_max = 0.05, dT_max = 2.;
};

namespace analytic_detail {

// 16-point Gauss-Legendre rule on [-1, 1], positive half: the roots of P_16
// by Newton from the Chebyshev guesses, in long double, computed once.
struct GaussLegendre16 {
  long double x[8], w[8];
  GaussLegendre16() {
    const int n = 16;
    const long double pi = 3.141592653589793238462643383279502884L;
    for (int i = 0; i < n / 2; ++i) {
      long double z = std::cos(pi * (i + 0.75L) / (n + 0.5L)), dp = 0.L;
      for (int it = 0; it < 100; ++it) {
        long double p0 = 1.L, p1 = z;  // P_0, P_1
        for (int j = 2; j <= n; ++j) {
          const long double p2 = ((2 * j - 1) * z * p1 - (j - 1) * p0) / j;
          p0 = p1;
          p1 = p2;
        }
        dp = n * (z * p1 - p0) / (z * z - 1.L);  // P_16'(z)
        const long double dz = p1 / dp;
        z -= dz;
        if (std::abs(dz) < 1e-21L)
          break;
      }
      x[n / 2 - 1 - i] = z;  // ascending
      w[n / 2 - 1 - i] = 2.L / ((1.L - z * z) * dp * dp);
    }
  }
};

inline const GaussLegendre16& gl16() {
  static const GaussLegendre16 r;
  return r;
}

struct Integrand {
  long double lnA, bT, E, T0, q, inv_phi_T0;
  long double T(long double u) const { return T0 - q * std::expm1(-u); }
  long double operator()(long double u) const {
    const long double Tu = T(u);
    return Tu * inv_phi_T0 * std::exp(-(lnA + bT * std::log(Tu) - E / Tu));
  }
  long double integral(long double a, long double b) const {
    const GaussLegendre16& gl = gl16();
    const long double m = 0.5L * (a + b), h = 0.5L * (b - a);
    long double s = 0.L;
    for (int i = 0; i < 8; ++i)
      s += gl.w[i] * ((*this)(m - h * gl.x[i]) + (*this)(m + h * gl.x[i]));
    return s * h;
  }
};

}  // namespace analytic_detail

inline RunawayEnd runaway_exact(const RunawayParams& p, double dt,
                                const RunawayQuadrature& qd = RunawayQuadrature()) {
  using L = long double;
  if (!(p.X0 > 0.) || !(p.T0 > 0.) || !(dt > 0.) || !(p.phi > 0.))
    throw std::invalid_argument("runaway_exact: X0, T0, dt and phi must be positive");
  const analytic_detail::Integrand g{p.lnA, p.beta_T, p.EoverR, p.T0, (L)p.beta * p.X0,
                                     1.L / ((L)p.phi * p.T0)};
  const L target = dt;
  L u = 0.L, t = 0.L;
  for (;;) {
    // Past u_sat, T equals T0 + q to well below a rounding error of T: the
    // integrand is constant and the rest is closed form.
    const L slope = std::abs(g.q) * std::exp(-u);  // dT/du
    if (slope < 1e-18L * g.T0) {
      u += (target - t) / g(u);
      break;
    }
    const L du = std::min<L>(qd.du_max, qd.dT_max / slope);
    const L dtp = g.integral(u, u + du);
    if (t + dtp < target) {
      t += dtp;
      u += du;
      continue;
    }
    // t crosses dt in [u, u + du]: Newton on F(v) = t + int_u^v g - dt.
    L v = u + du * (target - t) / dtp;
    for (int it = 0; it < 60; ++it) {
      const L F = t + g.integral(u, v) - target;
      const L step = F / g(v);
      v = std::clamp(v - step, u, u + du);
      if (std::abs(step) <= 1e-19L * (1.L + v))
        break;
    }
    u = v;
    break;
  }
  RunawayEnd e;
  e.s = static_cast<double>(u);
  const L burnt = -std::expm1(-u);  // 1 - X/X0
  e.X = static_cast<double>((L)p.X0 * std::exp(-u));
  e.Y = static_cast<double>((L)p.Y0 + (L)p.X0 * burnt);
  e.T = static_cast<double>(g.T0 + g.q * burnt);
  return e;
}
