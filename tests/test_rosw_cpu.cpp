// M3.6 plumbing: the user's CPU Rosenbrock-W (tests/rosw_method.h) on a
// reference batch (M3.2, batch_dataset.h). Every state is integrated over dt
// with rosw_integrate on a ReactorProblem (rosw_reactor.h); end states are
// compared with the reference in tolerance units, and per-state counters
// with serial CVODE at the same tolerances (the M3.6 deliverable: per-state
// step counts close to the CPU's). docs/rosenbrock.md, "Reactor test".
//
//   test_rosw_cpu <kinetics-folder> <reference> [options]
//
// Options:
//   --rtol R --atol-Y A --atol-T A   tolerances (default 1e-7, 1e-12, 1e-6 K:
//                  option A's CvodeTolerances, so the two compare like for like)
//   --jacobian fixedmw|dropped|full  the J the stepper gets (default fixedmw,
//                  the GPU kernel's; rosw_reactor.h)
//   --jacobian-age K  accepted steps one J may serve (default 1: a fresh J
//                  every step; RoswOptions::jacobian_age)
//   --max E        largest error accepted, in tolerance units (default 10)
//   --states N     only the first N states of the batch
//   --threads T    OpenMP threads (default: all)
//   --cvode 0|1    also integrate every state with serial CVODE
//                  (cpu_integrator.h, BDF, no Y >= 0 constraint) for its step
//                  counts (default 1)
//   --out FILE     write the end states as a dataset (for compare_batch)
//   --verbose 1    one line per state
//
// Exit codes: 0 passed, 1 failed (a state failed or the error is over --max),
// 2 usage, 77 (ctest: skipped) while rosw_integrate returns NotImplemented.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "batch_dataset.h"
#include "cpu_integrator.h"
#include "rosw_method.h"
#include "rosw_reactor.h"  // the only OpenSMOKE++ include (with cpu_integrator.h, same headers)

namespace {

struct Options {
  std::string folder, reference, out;
  Tolerances tol{1e-7, 1e-12, 1e-6};
  RoswJacobian jac = RoswJacobian::FixedMW;
  double max_units = 10.;
  int states = -1, threads = 1, jacobian_age = 1;
  bool cvode = true, verbose = false;
};

bool parse(int argc, char** argv, Options& o) {
  if (argc < 3 || (argc - 3) % 2 != 0)
    return false;
  o.folder = argv[1];
  o.reference = argv[2];
#ifdef _OPENMP
  o.threads = omp_get_max_threads();
#endif
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rtol")
      o.tol.rtol = std::atof(v.c_str());
    else if (a == "--atol-Y")
      o.tol.atol_Y = std::atof(v.c_str());
    else if (a == "--atol-T")
      o.tol.atol_T = std::atof(v.c_str());
    else if (a == "--jacobian") {
      if (!parse_rosw_jacobian(v, o.jac))
        return false;
    } else if (a == "--jacobian-age")
      o.jacobian_age = std::atoi(v.c_str());
    else if (a == "--max")
      o.max_units = std::atof(v.c_str());
    else if (a == "--states")
      o.states = std::atoi(v.c_str());
    else if (a == "--threads")
      o.threads = std::atoi(v.c_str());
    else if (a == "--cvode")
      o.cvode = (v == "1");
    else if (a == "--out")
      o.out = v;
    else if (a == "--verbose")
      o.verbose = (v == "1");
    else
      return false;
  }
  return o.tol.rtol > 0. && o.tol.atol_Y > 0. && o.tol.atol_T > 0. && o.threads > 0
         && o.jacobian_age >= 1;
}

// One OpenSMOKE++ map pair per thread: the maps keep state (make_reference.cpp
// does the same).
struct Worker {
  std::unique_ptr<OpenSMOKE::ThermodynamicsMap_CHEMKIN> thermo;
  std::unique_ptr<OpenSMOKE::KineticsMap_CHEMKIN> kin;
  std::unique_ptr<ReactorProblem> problem;
  std::unique_ptr<CpuIntegrator> cvode;
};

struct Result {
  RoswStats st;
  RoswCounters c;
  long cvode_steps = -1;  // -1: not run or failed
  double seconds = 0., cvode_seconds = 0.;
};

// The first n states of d.
BatchDataset first_states(const BatchDataset& d, int n) {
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

template <class T>
T median_of(std::vector<T> v) {
  if (v.empty())
    return T{};
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <class T>
T max_of(const std::vector<T>& v) {
  return v.empty() ? T{} : *std::max_element(v.begin(), v.end());
}

// Counters per state kind: median and max over the states of the kind.
void print_counters(const BatchDataset& d, const std::vector<Result>& r, bool cvode) {
  std::printf("per-state counters (median / max over the states of a kind; steps = accepted):\n");
  std::printf("  %-9s %6s %5s %13s %11s %11s %11s %11s", "kind", "states", "fail", "steps",
              "rejected", "J", "factor", "rhs");
  if (cvode)
    std::printf(" %13s %13s", "CVODE steps", "steps/CVODE");
  std::printf("\n");
  auto row = [&](const char* name, int kind) {
    std::vector<long> steps, rej, jac, fac, rhs, cv;
    std::vector<double> ratio;
    long fail = 0;
    for (int s = 0; s < d.n; ++s) {
      if (kind != -2 && d.kind[s] != kind)
        continue;
      if (r[s].st.status != RoswStatus::Success) {
        ++fail;
        continue;
      }
      steps.push_back(r[s].st.steps);
      rej.push_back(r[s].st.rejected);
      jac.push_back(r[s].c.jacobian);
      fac.push_back(r[s].c.factor);
      rhs.push_back(r[s].c.rhs);
      if (r[s].cvode_steps > 0) {
        cv.push_back(r[s].cvode_steps);
        ratio.push_back(static_cast<double>(r[s].st.steps) / r[s].cvode_steps);
      }
    }
    const std::size_t total = steps.size() + static_cast<std::size_t>(fail);
    if (total == 0)
      return;
    std::printf("  %-9s %6zu %5ld %6ld/%-6ld %5ld/%-5ld %5ld/%-5ld %5ld/%-5ld %5ld/%-5ld", name,
                total, fail, median_of(steps), max_of(steps), median_of(rej), max_of(rej),
                median_of(jac), max_of(jac), median_of(fac), max_of(fac), median_of(rhs),
                max_of(rhs));
    if (cvode)
      std::printf(" %6ld/%-6ld %6.2f/%-6.2f", median_of(cv), max_of(cv), median_of(ratio),
                  max_of(ratio));
    std::printf("\n");
  };
  for (int kind : {kind_cold, kind_ignition, kind_burning, kind_unknown})
    row(kind_name(kind), kind);
  row("all", -2);
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> <reference> [--rtol R] [--atol-Y A] [--atol-T A]\n"
                 "       [--jacobian fixedmw|dropped|full] [--jacobian-age K] [--max E]\n"
                 "       [--states N] [--threads T] [--cvode 0|1] [--out FILE] [--verbose 1]\n"
                 "       (docs/rosenbrock.md)\n",
                 argv[0]);
    return 2;
  }
#ifndef _OPENMP
  o.threads = 1;
#endif
  try {
    boost::filesystem::path folder = o.folder;
    OpenSMOKE::CheckKineticsFolder(folder);
    std::vector<Worker> workers(o.threads);
    std::unique_ptr<RoswLinearAlgebra> la;
    {
      boost::property_tree::ptree ptree;  // large for big mechanisms: freed after setup
      boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
      for (Worker& w : workers) {
        w.thermo.reset(new OpenSMOKE::ThermodynamicsMap_CHEMKIN(ptree, false));
        w.kin.reset(new OpenSMOKE::KineticsMap_CHEMKIN(*w.thermo, ptree, false));
      }
      la.reset(new RoswLinearAlgebra(tables_from_opensmoke(*workers[0].kin, ptree), o.jac));
    }
    for (Worker& w : workers) {
      w.problem.reset(new ReactorProblem(*w.thermo, *w.kin, *la, o.jac));
      if (o.cvode)
        w.cvode.reset(new CpuIntegrator(*w.thermo, *w.kin, o.tol, false));
    }

    const BatchDataset ref = first_states(read_dataset(o.reference), o.states);
    const int ns = ref.ns;
    if (ns != static_cast<int>(workers[0].thermo->NumberOfSpecies())
        || ref.species != workers[0].thermo->NamesOfSpecies())
      throw std::runtime_error(o.reference + ": species differ from the mechanism's");
    const std::size_t nv = ref.nv();
    std::printf("rosw_cpu: %s, batch %s, %d states, ns = %d, dt = %g s, %d threads\n",
                ref.mechanism.c_str(), ref.batch.c_str(), ref.n, ns, ref.dt, o.threads);
    std::printf(
        "rosw_cpu: jacobian %s (finite differences, 2n = %zu RHS evaluations each), "
        "nnz(J) %d, nnz(L+U) %d, jacobian age %d\n",
        rosw_jacobian_name(o.jac), 2 * nv, la->pattern.nnz(), la->lu.lu.nnz(), o.jacobian_age);
    std::printf("rosw_cpu: rtol %.1e, atol_Y %.1e, atol_T %.1e K; reference: %s at rtol %.1e\n",
                o.tol.rtol, o.tol.atol_Y, o.tol.atol_T, ref.integrator.c_str(), ref.tol.rtol);

    std::vector<double> atol(nv, o.tol.atol_Y);
    atol[ns] = o.tol.atol_T;
    RoswOptions ro;
    ro.rtol = o.tol.rtol;
    ro.atol = atol.data();
    ro.jacobian_age = o.jacobian_age;

    std::vector<double> y = ref.y0;
    std::vector<Result> res(ref.n);
    std::string thrown;  // the first exception from a state
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(o.threads) schedule(dynamic, 1)
    for (int s = 0; s < ref.n; ++s) {
      int j = 0;
#ifdef _OPENMP
      j = omp_get_thread_num();
#endif
      Worker& w = workers[j];
      Result& r = res[s];
      double* ys = &y[s * nv];
      w.problem->set_state(ref.P[s], ref.rho[s], ref.cp[s]);
      const auto a = std::chrono::steady_clock::now();
      try {
        r.st = rosw_integrate(*w.problem, 0., ref.dt, ys, ro);
      } catch (const std::exception& e) {  // not across the OpenMP region: rethrown below
#pragma omp critical
        if (thrown.empty())
          thrown = "state " + std::to_string(s) + ": " + e.what();
      }
      const auto b = std::chrono::steady_clock::now();
      r.c = w.problem->counters;
      r.seconds = std::chrono::duration<double>(b - a).count();
      if (w.cvode && r.st.status != RoswStatus::NotImplemented) {
        std::vector<double> y1(nv);
        try {
          r.cvode_steps =
              w.cvode
                  ->integrate(&ref.y0[s * nv], ref.P[s], ref.rho[s], ref.cp[s], ref.dt, y1.data())
                  .steps;
        } catch (const std::exception&) {
          r.cvode_steps = -1;
        }
        r.cvode_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
      }
    }
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!thrown.empty())
      throw std::runtime_error(thrown);

    if (ref.n > 0 && res[0].st.status == RoswStatus::NotImplemented) {
      std::printf(
          "rosw_cpu: SKIPPED, rosw_integrate is not implemented yet (tests/rosw_method.h)\n");
      return 77;
    }

    if (o.verbose)
      for (int s = 0; s < ref.n; ++s)
        std::printf(
            "  state %4d %-8s %-16s steps %6ld rejected %5ld J %5ld rhs %6ld CVODE %6ld "
            "min pivot %.1e\n",
            s, kind_name(ref.kind[s]), rosw_status_name(res[s].st.status), res[s].st.steps,
            res[s].st.rejected, res[s].c.jacobian, res[s].c.rhs, res[s].cvode_steps,
            res[s].c.min_pivot);

    print_counters(ref, res, o.cvode);
    double secs = 0., cvode_secs = 0., min_pivot = INFINITY;
    long failed = 0;
    for (const Result& r : res) {
      secs += r.seconds;
      cvode_secs += r.cvode_seconds;
      min_pivot = std::min(min_pivot, r.c.min_pivot);
      failed += (r.st.status != RoswStatus::Success);
    }
    std::printf(
        "wall %.2f s; summed over states: Rosenbrock-W %.2f s, CVODE %.2f s (both "
        "dominated by the finite-difference Jacobian: not a speed comparison)\n",
        wall, secs, cvode_secs);
    std::printf("smallest pivot / row max over every factorization: %.2e\n", min_pivot);
    if (failed > 0) {
      std::printf("failed states (first 5 of %ld):\n", failed);
      int shown = 0;
      for (int s = 0; s < ref.n && shown < 5; ++s)
        if (res[s].st.status != RoswStatus::Success) {
          std::printf("  state %d (%s, T0 %.1f K, P %.3g Pa): %s after %ld steps, %ld rejected\n",
                      s, kind_name(ref.kind[s]), ref.y0[s * nv + ns], ref.P[s],
                      rosw_status_name(res[s].st.status), res[s].st.steps, res[s].st.rejected);
          ++shown;
        }
    }

    const double emax = print_comparison(ref, y, o.tol);
    if (!o.out.empty()) {
      BatchDataset out = ref;
      out.y1 = y;
      out.tol = o.tol;
      out.integrator = std::string("Rosenbrock-W CPU (test_rosw_cpu, jacobian ")
                       + rosw_jacobian_name(o.jac) + ")";
      for (int s = 0; s < ref.n; ++s)
        out.steps[s] = res[s].st.steps;
      write_dataset(o.out, out);
      std::printf("rosw_cpu: wrote %s\n", o.out.c_str());
    }
    const bool ok = failed == 0 && emax <= o.max_units;
    std::printf("rosw_cpu: %s (largest error %.2e tolerance units, limit %.2e; %ld failed)\n",
                ok ? "passed" : "FAILED", emax, o.max_units, failed);
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rosw_cpu: %s\n", e.what());
    return 1;
  }
}
