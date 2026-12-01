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
//   --frozen-jacobian 1   with a variable-property reference: every J by the
//                  frozen-property formulas at the rho and cp of its state
//                  (ReactorProblem::set_properties), the J of a kernel that
//                  does not differentiate rho and cp
//   --radiation-jacobian 1   with a radiation reference: every J by the
//                  difference quotient of the RHS with radiation, instead of
//                  without (the GPU kernels' J; docs/rosenbrock.md, "Radiation")
//
// rho and cp are frozen or variable as the reference's (`properties` in its
// header), and radiation on or off as its (`radiation`), for the twin and
// for serial CVODE.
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
#include "rosw_twin.h"  // the only OpenSMOKE++ include (with cpu_integrator.h, same headers)

namespace {

struct Options {
  std::string folder, reference, out;
  Tolerances tol{1e-7, 1e-12, 1e-6};
  RoswJacobian jac = RoswJacobian::FixedMW;
  double max_units = 10.;
  int states = -1, threads = 1, jacobian_age = 1;
  bool cvode = true, verbose = false, frozen_jacobian = false, radiation_jacobian = false;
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
    else if (a == "--frozen-jacobian")
      o.frozen_jacobian = (v == "1");
    else if (a == "--radiation-jacobian")
      o.radiation_jacobian = (v == "1");
    else
      return false;
  }
  return o.tol.rtol > 0. && o.tol.atol_Y > 0. && o.tol.atol_T > 0. && o.threads > 0
         && o.jacobian_age >= 1;
}

// One state: the twin's integration (rosw_twin.h) and serial CVODE's.
struct Result {
  RoswStats st;
  RoswCounters c;
  long cvode_steps = -1;  // -1: not run or failed
  double seconds = 0., cvode_seconds = 0.;
};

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
  for (int kind : all_state_kinds)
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
                 "       [--frozen-jacobian 1] [--radiation-jacobian 1]   (docs/rosenbrock.md)\n",
                 argv[0]);
    return 2;
  }
  try {
    const BatchDataset ref = first_states(read_dataset(o.reference), o.states);
    if (o.frozen_jacobian && !ref.variable_properties)
      throw std::runtime_error("--frozen-jacobian 1 needs a variable-property reference");
    if (o.radiation_jacobian && !(ref.radiation_T_env > 0.))
      throw std::runtime_error("--radiation-jacobian 1 needs a reference with radiation");
    RoswTwin twin(o.folder, o.jac, o.threads);
    twin.set_frozen_jacobian(o.frozen_jacobian);
    twin.set_radiation_jacobian(o.radiation_jacobian);
    twin.prepare_radiation(ref.radiation_T_env);  // for serial CVODE too
    const RoswLinearAlgebra& la = twin.linear_algebra();
    std::vector<std::unique_ptr<CpuIntegrator>> cvode(twin.threads());
    if (o.cvode)
      for (int j = 0; j < twin.threads(); ++j)
        cvode[j].reset(new CpuIntegrator(twin.thermo(j), twin.kinetics(j), o.tol, false,
                                         ref.variable_properties, twin.radiation(j)));

    twin.check_species(ref, o.reference);
    const int ns = ref.ns;
    const std::size_t nv = ref.nv();
    std::printf("rosw_cpu: %s, batch %s, %d states, ns = %d, dt = %g s, %d threads\n",
                ref.mechanism.c_str(), ref.batch.c_str(), ref.n, ns, ref.dt, twin.threads());
    std::printf(
        "rosw_cpu: jacobian %s (finite differences, 2n = %zu RHS evaluations each), "
        "nnz(J) %d, nnz(L+U) %d, jacobian age %d\n",
        rosw_jacobian_name(o.jac), 2 * nv, la.pattern.nnz(), la.lu.lu.nnz(), o.jacobian_age);
    std::printf("rosw_cpu: rtol %.1e, atol_Y %.1e, atol_T %.1e K; reference: %s at rtol %.1e\n",
                o.tol.rtol, o.tol.atol_Y, o.tol.atol_T, ref.integrator.c_str(), ref.tol.rtol);
    std::printf("rosw_cpu: %s rho and cp%s; %s%s\n", properties_name(ref.variable_properties),
                o.frozen_jacobian ? ", J by the frozen-property formulas" : "",
                radiation_name(ref.radiation_T_env).c_str(),
                ref.radiation_T_env > 0. ? (o.radiation_jacobian ? ", in J" : ", not in J") : "");

    std::vector<double> atol(nv, o.tol.atol_Y);
    atol[ns] = o.tol.atol_T;
    RoswOptions ro;
    ro.rtol = o.tol.rtol;
    ro.atol = atol.data();
    ro.jacobian_age = o.jacobian_age;

    std::vector<double> y;
    std::vector<Result> res(ref.n);
    const auto t0 = std::chrono::steady_clock::now();
    {
      const std::vector<TwinResult> tw = twin.integrate(ref, ro, y);
      for (int s = 0; s < ref.n; ++s) {
        res[s].st = tw[s].st;
        res[s].c = tw[s].c;
        res[s].seconds = tw[s].seconds;
      }
    }
    if (o.cvode && ref.n > 0 && res[0].st.status != RoswStatus::NotImplemented) {
#pragma omp parallel for num_threads(twin.threads()) schedule(dynamic, 1)
      for (int s = 0; s < ref.n; ++s) {
        int j = 0;
#ifdef _OPENMP
        j = omp_get_thread_num();
#endif
        Result& r = res[s];
        std::vector<double> y1(nv);
        const auto a = std::chrono::steady_clock::now();
        try {
          r.cvode_steps =
              cvode[j]
                  ->integrate(&ref.y0[s * nv], ref.P[s], ref.rho[s], ref.cp[s], ref.dt, y1.data())
                  .steps;
        } catch (const std::exception&) {
          r.cvode_steps = -1;
        }
        r.cvode_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
      }
    }
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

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
