#pragma once
// Batch-reactor datasets (M3.2): states in, states after dt, read and written
// by make_reference (CPU reference), the integrator tests (M3.3, M3.6) and
// compare_batch. No CUDA, OpenSMOKE++ or SUNDIALS here. Format and use:
// docs/reference.md.
//
// One file holds one batch: n states with the same dt, in the integrator
// layout of docs/layout.md ("Batch reactor state"): y[s*(ns+1) + k] = Y_k,
// T last. P, rho and cp are per state. With `properties frozen` (the
// default) rho and cp are frozen over dt (the physics of ReactorDevice.cuh);
// with `properties variable` the RHS evaluates them from the state at every
// call (the sandbox's VARPROP, docs/layout.md, "Variable rho and cp"), and
// the file's rho and cp are those of y0, for information. With `radiation
// T_env` dT/dt has the optically thin radiation to surroundings at T_env [K]
// (src/Radiation.h; `radiation off` or no key: none). y1 is what some
// integrator produced from y0 at the tolerances recorded in the file.
//
// File: a text header, one "key value" per line, then the line "data" and the
// arrays in binary (host byte order, no padding), in this order:
//   kind[n] int32, steps[n] int64, P[n], rho[n], cp[n], y0[n*(ns+1)],
//   y1[n*(ns+1)] double
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// What a state is, for reporting errors per kind.
enum StateKind : std::int32_t {
  kind_unknown = -1,  // e.g. from a Basilisk snapshot
  kind_cold = 0,      // unburnt mixture, nothing happens over dt
  kind_ignition = 1,  // ignites within dt
  kind_burning = 2,   // after ignition: steep rise to near equilibrium
  kind_gated = 3,     // a snapshot cell whose solve the run's frozen-cell gate
                      // skipped (one explicit Euler step in the run)
};

// Every kind, in the order the reports print them.
constexpr StateKind all_state_kinds[] = {kind_cold, kind_ignition, kind_burning, kind_gated,
                                         kind_unknown};

inline const char* kind_name(int k) {
  switch (k) {
    case kind_cold:
      return "cold";
    case kind_ignition:
      return "ignition";
    case kind_burning:
      return "burning";
    case kind_gated:
      return "gated";
    default:
      return "unknown";
  }
}

// Integrator tolerances: CVODE-style, per component rtol |y| + atol, with
// one atol for every Y_k and one for T [K].
struct Tolerances {
  double rtol = 0., atol_Y = 0., atol_T = 0.;
};

struct BatchDataset {
  std::string mechanism;   // label, e.g. the mechanism folder name
  std::string batch;       // label, e.g. "cold", "mixed"
  std::string integrator;  // what produced y1, e.g. "CVODE serial (CPU)"
  int ns = 0, n = 0;
  double dt = 0.;                    // [s]
  Tolerances tol;                    // tolerances y1 was computed with
  bool variable_properties = false;  // header `properties variable`: rho, cp per RHS call
  double radiation_T_env = 0.;       // header `radiation T_env` [K]; 0: no radiation
  std::vector<std::string> species;  // [ns]
  std::vector<std::int32_t> kind;    // [n] StateKind
  std::vector<std::int64_t> steps;   // [n] integrator steps per state, 0 if unknown
  std::vector<double> P, rho, cp;    // [n] Pa, kg/m^3, J/(kg K)
  std::vector<double> y0, y1;        // [n*(ns+1)] state-major, T last

  std::size_t nv() const { return static_cast<std::size_t>(ns) + 1; }

  // Sizes every array for n states of ns species (contents zero).
  void resize(int n_states, int n_species) {
    n = n_states;
    ns = n_species;
    species.resize(ns);
    kind.assign(n, kind_unknown);
    steps.assign(n, 0);
    P.assign(n, 0.);
    rho.assign(n, 0.);
    cp.assign(n, 0.);
    y0.assign(n * nv(), 0.);
    y1.assign(n * nv(), 0.);
  }
};

namespace dataset_detail {

template <class T>
void write_array(std::ofstream& f, const std::vector<T>& v) {
  f.write(reinterpret_cast<const char*>(v.data()),
          static_cast<std::streamsize>(v.size() * sizeof(T)));
}

template <class T>
void read_array(std::ifstream& f, std::vector<T>& v, const std::string& path) {
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f)
    throw std::runtime_error(path + ": file ends before the data does");
}

}  // namespace dataset_detail

inline void write_dataset(const std::string& path, const BatchDataset& d) {
  std::ofstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path + " for writing");
  f.precision(17);
  f << "cusmoke-batch 1\n"
    << "mechanism " << d.mechanism << "\n"
    << "batch " << d.batch << "\n"
    << "integrator " << d.integrator << "\n"
    << "ns " << d.ns << "\n"
    << "n " << d.n << "\n"
    << "dt " << d.dt << "\n"
    << "rtol " << d.tol.rtol << "\n"
    << "atol_Y " << d.tol.atol_Y << "\n"
    << "atol_T " << d.tol.atol_T << "\n"
    << "properties " << (d.variable_properties ? "variable" : "frozen") << "\n";
  if (d.radiation_T_env > 0.)
    f << "radiation " << d.radiation_T_env << "\n";
  else
    f << "radiation off\n";
  f << "species";
  for (const std::string& s : d.species)
    f << ' ' << s;
  f << "\ndata\n";
  using dataset_detail::write_array;
  write_array(f, d.kind);
  write_array(f, d.steps);
  write_array(f, d.P);
  write_array(f, d.rho);
  write_array(f, d.cp);
  write_array(f, d.y0);
  write_array(f, d.y1);
  if (!f)
    throw std::runtime_error("write to " + path + " failed");
}

inline BatchDataset read_dataset(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  std::string line;
  if (!std::getline(f, line) || line != "cusmoke-batch 1")
    throw std::runtime_error(path + ": not a cusmoke-batch 1 file");

  BatchDataset d;
  std::vector<std::string> species;
  while (std::getline(f, line) && line != "data") {
    std::istringstream is(line);
    std::string key;
    is >> key;
    std::string rest;
    std::getline(is >> std::ws, rest);
    std::istringstream v(rest);
    if (key == "mechanism")
      d.mechanism = rest;
    else if (key == "batch")
      d.batch = rest;
    else if (key == "integrator")
      d.integrator = rest;
    else if (key == "ns")
      v >> d.ns;
    else if (key == "n")
      v >> d.n;
    else if (key == "dt")
      v >> d.dt;
    else if (key == "rtol")
      v >> d.tol.rtol;
    else if (key == "atol_Y")
      v >> d.tol.atol_Y;
    else if (key == "atol_T")
      v >> d.tol.atol_T;
    else if (key == "properties") {
      if (rest != "frozen" && rest != "variable")
        throw std::runtime_error(path + ": properties '" + rest + "' (frozen or variable)");
      d.variable_properties = (rest == "variable");
    } else if (key == "radiation") {
      if (rest != "off") {
        char* end = nullptr;
        d.radiation_T_env = std::strtod(rest.c_str(), &end);
        if (end == rest.c_str() || *end != '\0' || !std::isfinite(d.radiation_T_env)
            || !(d.radiation_T_env > 0.))
          throw std::runtime_error(path + ": radiation '" + rest + "' (off or T_env in K)");
      }
    } else if (key == "species")
      for (std::string s; v >> s;)
        species.push_back(s);
    else
      throw std::runtime_error(path + ": unknown header key '" + key + "'");
  }
  if (line != "data" || d.ns <= 0 || d.n < 0 || static_cast<int>(species.size()) != d.ns)
    throw std::runtime_error(path + ": incomplete header");

  const Tolerances tol = d.tol;
  const double dt = d.dt;
  d.resize(d.n, d.ns);  // keeps variable_properties and radiation_T_env
  d.tol = tol;
  d.dt = dt;
  d.species = species;
  using dataset_detail::read_array;
  read_array(f, d.kind, path);
  read_array(f, d.steps, path);
  read_array(f, d.P, path);
  read_array(f, d.rho, path);
  read_array(f, d.cp, path);
  read_array(f, d.y0, path);
  read_array(f, d.y1, path);
  if (f.peek() != std::char_traits<char>::eof())
    throw std::runtime_error(path + ": extra bytes after the data");
  return d;
}

inline const char* properties_name(bool variable) { return variable ? "variable" : "frozen"; }

// Throws unless d has the properties a program implements: a GPU integrator
// that freezes rho and cp must not be judged against a variable-property
// reference, nor the other way round.
inline void require_properties(const BatchDataset& d, bool variable, const std::string& path) {
  if (d.variable_properties != variable)
    throw std::runtime_error(path + ": a dataset with " + properties_name(d.variable_properties)
                             + " rho and cp, this run has " + properties_name(variable)
                             + " ones");
}

inline std::string radiation_name(double T_env) {
  if (!(T_env > 0.))
    return "no radiation";
  char buf[64];
  std::snprintf(buf, sizeof buf, "radiation to %g K", T_env);
  return buf;
}

// Throws if d has radiation and the program does not implement it (option A).
inline void require_no_radiation(const BatchDataset& d, const std::string& path) {
  if (d.radiation_T_env > 0.)
    throw std::runtime_error(path + ": a dataset with radiation, which this program does not have");
}

// The first n states of d (all of them for n < 0 or n >= d.n).
inline BatchDataset first_states(const BatchDataset& d, int n) {
  if (n < 0 || n >= d.n)
    return d;
  BatchDataset s = d;
  const std::size_t nv = d.nv();
  s.n = n;
  s.kind.resize(n);
  s.steps.resize(n);
  s.P.resize(n);
  s.rho.resize(n);
  s.cp.resize(n);
  s.y0.resize(n * nv);
  s.y1.resize(n * nv);
  return s;
}

// --- Comparison ---------------------------------------------------------------
// Error of y against ref.y1 in units of the tolerance `tol`, per state:
//   e_s = max_k |y_k - yref_k| / (rtol |yref_k| + atol_k)
// with atol_k = atol_Y for the species and atol_T for T. A max norm: stricter
// than CVODE's weighted RMS norm, which averages over components. e_s <= 1
// means every component is within the tolerance. NaN in y gives e_s = inf.
// Species are compared clamped to [0, 1], the values the RHS (and Basilisk)
// use: below 0 the clamped RHS has no consumption term, so an integrator's
// negative noise stays where it lands and differs between two correct
// integrators (docs/reference.md).

struct StateError {
  double units = 0.;  // e_s
  int component = 0;  // the k that set it (ns for T)
};

inline std::vector<StateError> tolerance_units(const BatchDataset& ref,
                                               const std::vector<double>& y,
                                               const Tolerances& tol) {
  if (y.size() != ref.y1.size())
    throw std::invalid_argument("tolerance_units: y and the reference differ in size");
  std::vector<StateError> e(ref.n);
  const std::size_t nv = ref.nv();
  for (int s = 0; s < ref.n; ++s) {
    for (std::size_t k = 0; k < nv; ++k) {
      const std::size_t i = s * nv + k;
      const bool T = (k + 1 == nv);
      const double a = T ? y[i] : std::clamp(y[i], 0., 1.);
      const double b = T ? ref.y1[i] : std::clamp(ref.y1[i], 0., 1.);
      double u = std::abs(a - b) / (tol.rtol * std::abs(b) + (T ? tol.atol_T : tol.atol_Y));
      if (std::isnan(u))
        u = std::numeric_limits<double>::infinity();
      if (u > e[s].units) {
        e[s].units = u;
        e[s].component = static_cast<int>(k);
      }
    }
  }
  return e;
}

// Prints the distribution of e_s, per state kind, and the worst states.
// Returns the largest e_s.
inline double print_comparison(const BatchDataset& ref, const std::vector<double>& y,
                               const Tolerances& tol, int worst = 5) {
  const std::vector<StateError> e = tolerance_units(ref, y, tol);
  const std::size_t nv = ref.nv();
  std::printf(
      "error in units of the tolerance (rtol %.1e, atol_Y %.1e, atol_T %.1e K), "
      "max over components per state:\n",
      tol.rtol, tol.atol_Y, tol.atol_T);
  std::printf("  %-9s %6s %10s %10s %10s %10s %8s\n", "kind", "states", "median", "p99", "max",
              "mean", "over 1");
  auto row = [&](const char* name, int kind) {
    std::vector<double> u;
    for (int s = 0; s < ref.n; ++s)
      if (kind == -2 || ref.kind[s] == kind)
        u.push_back(e[s].units);
    if (u.empty())
      return;
    std::sort(u.begin(), u.end());
    double mean = 0.;
    for (double x : u)
      mean += x;
    mean /= u.size();
    const auto over = std::count_if(u.begin(), u.end(), [](double x) { return !(x <= 1.); });
    std::printf("  %-9s %6zu %10.2e %10.2e %10.2e %10.2e %8ld\n", name, u.size(), u[u.size() / 2],
                u[std::min(u.size() - 1, (u.size() * 99) / 100)], u.back(), mean,
                static_cast<long>(over));
  };
  for (int kind : all_state_kinds)
    row(kind_name(kind), kind);
  row("all", -2);

  std::vector<int> order(ref.n);
  for (int s = 0; s < ref.n; ++s)
    order[s] = s;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return e[a].units > e[b].units; });
  const int m = std::min(worst, ref.n);
  if (m > 0)
    std::printf("  worst states:\n");
  for (int j = 0; j < m; ++j) {
    const int s = order[j];
    const int k = e[s].component;
    const std::size_t i = s * nv + k;
    std::printf("    state %d (%s, T %.1f -> %.1f K, P %.3g Pa): %.2e on %s (%.10g vs %.10g)\n", s,
                kind_name(ref.kind[s]), ref.y0[s * nv + ref.ns], ref.y1[s * nv + ref.ns], ref.P[s],
                e[s].units, k == ref.ns ? "T" : ref.species[k].c_str(), y[i], ref.y1[i]);
  }
  double emax = 0.;
  for (const StateError& x : e)
    emax = std::max(emax, x.units);
  return emax;
}
