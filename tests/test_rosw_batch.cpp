// M3.6 plumbing: option C on the GPU (rosw_batch, src/RoswBatch.h; the kernel
// is the user's) on a reference batch (M3.2, batch_dataset.h). The end states
// are compared with the reference in tolerance units, and each state's work
// (accepted steps, rejected attempts, Jacobians) with the CPU twin: the
// user's rosw_integrate on the same state at the same tolerances
// (rosw_twin.h, FixedMW Jacobian by finite differences). The M3.6
// deliverable: end states within tolerance, per-state step counts close to
// the CPU's. docs/rosenbrock.md, "GPU test".
//
//   test_rosw_batch <kinetics-folder> <reference> [options]
//
// Options:
//   --rtol R --atol-Y A --atol-T A   tolerances (default 1e-7, 1e-12, 1e-6 K:
//                  RoswBatchOptions, the same as options A's and the twin's)
//   --jacobian-age K  accepted steps one J may serve (default: RoswBatchOptions,
//                  20), for both
//   --warp 0|1     RoswBatchOptions::warp_per_state: one warp per state (default 1)
//                  or one thread per state
//   --lanes G      RoswBatchOptions::lanes_per_state with --warp 1: 8, 16 or 32,
//                  or 0 (default) for warp_state::auto_lanes
//   --share-jacobian 0|1  RoswBatchOptions::share_jacobian (default: 0 with
//                  the twin, which cannot share J across a warp; 1 with --twin 0)
//   --max E        largest error accepted against the reference, in tolerance
//                  units (default 10; CMake passes a limit per batch)
//   --work-tol X   largest relative difference accepted between the device
//                  and the twin, on the batch's accepted steps and on its
//                  attempts (accepted + rejected); default 0.02
//   --states N     only the first N states of the batch
//   --threads T    OpenMP threads of the twin (default: all)
//   --twin 0|1     run the twin and compare the work (default 1)
//   --out FILE     write the device's end states as a dataset (compare_batch)
//   --verbose 1    one line per state
//   --check-the-check  no GPU: two CPU stand-ins take the device's place, and
//                  the first must pass, the second fail. The first is the
//                  twin with every J perturbed by --noise (relative, random;
//                  default 1e-6): a correct kernel, whose analytic J differs
//                  from the twin's difference quotient. The second is the
//                  twin with a J that is re-evaluated only after a rejection:
//                  a kernel that forgets to refresh J still converges (a
//                  W-method), so only the work comparison can catch it. Needs
//                  a batch with chemistry: on a cold one both take one step.
//
// --work-tol, measured on 200 states of H2/CO ignition, H2/CO burning and GRI
// mixed (2026-11-10): the perturbed stand-in is within 0.05% of the twin up
// to --noise 1e-3 (at 1e-6, 199 or 200 states of 200 take exactly the twin's
// steps); the stale one is 24% to 1180% off, with end-state errors like the
// twin's.
//
// Exit codes: 0 passed, 1 failed, 2 usage, 77 (ctest: skipped) while
// rosw_batch reports rosw_not_implemented.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "RoswBatch.h"
#include "ThermoView.cuh"
#include "batch_dataset.h"
#include "rosw_twin.h"  // the only OpenSMOKE++ include in this executable
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string folder, reference, out;
  RoswBatchOptions rosw;
  double max_units = 10., work_tol = 0.02, noise = 1e-6;
  int states = -1, threads = 1;
  bool twin = true, verbose = false, check = false;
  bool share_set = false;  // --share-jacobian given
};

bool parse(int argc, char** argv, Options& o) {
  if (argc < 3)
    return false;
  o.folder = argv[1];
  o.reference = argv[2];
#ifdef _OPENMP
  o.threads = omp_get_max_threads();
#endif
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--check-the-check") {
      o.check = true;
      continue;
    }
    if (i + 1 >= argc)
      return false;
    const std::string v = argv[++i];
    if (a == "--rtol")
      o.rosw.rtol = std::atof(v.c_str());
    else if (a == "--atol-Y")
      o.rosw.atol_Y = std::atof(v.c_str());
    else if (a == "--atol-T")
      o.rosw.atol_T = std::atof(v.c_str());
    else if (a == "--jacobian-age")
      o.rosw.jacobian_age = std::atoi(v.c_str());
    else if (a == "--warp")
      o.rosw.warp_per_state = (v == "1");
    else if (a == "--lanes")
      o.rosw.lanes_per_state = std::atoi(v.c_str());
    else if (a == "--share-jacobian") {
      o.rosw.share_jacobian = (v == "1");
      o.share_set = true;
    } else if (a == "--max")
      o.max_units = std::atof(v.c_str());
    else if (a == "--work-tol")
      o.work_tol = std::atof(v.c_str());
    else if (a == "--noise")
      o.noise = std::atof(v.c_str());
    else if (a == "--states")
      o.states = std::atoi(v.c_str());
    else if (a == "--threads")
      o.threads = std::atoi(v.c_str());
    else if (a == "--twin")
      o.twin = (v == "1");
    else if (a == "--out")
      o.out = v;
    else if (a == "--verbose")
      o.verbose = (v == "1");
    else
      return false;
  }
  if (!o.share_set)
    o.rosw.share_jacobian = !o.twin;
  return o.rosw.rtol > 0. && o.rosw.atol_Y > 0. && o.rosw.atol_T > 0. && o.rosw.jacobian_age >= 1
         && o.threads > 0 && o.work_tol >= 0. && o.noise >= 0.;
}

// What one integrator made of the batch: the device, the twin or a stand-in.
struct Run {
  std::vector<double> y;  // end states, the layout of BatchDataset::y1
  RoswBatchStats st;
};

// The twin's results in the form rosw_batch returns. RoswBatchStatus has the
// values of RoswStatus in the same order.
Run as_run(const std::vector<TwinResult>& tw, std::vector<double> y) {
  Run r;
  r.y = std::move(y);
  for (const TwinResult& t : tw) {
    r.st.status.push_back(static_cast<int>(t.st.status));
    r.st.steps.push_back(static_cast<int>(t.st.steps));
    r.st.rejected.push_back(static_cast<int>(t.st.rejected));
    r.st.jacobians.push_back(static_cast<int>(t.c.jacobian));
  }
  return r;
}

// Per state kind, the work of `run` beside the twin's: median / max over the
// states both integrated. Then the batch totals and their ratios, which the
// verdict uses. Returns the larger of the two relative differences (accepted
// steps, attempts).
double print_work(const char* who, const BatchDataset& d, const Run& run, const Run& twin) {
  std::printf(
      "per-state work, %s | CPU twin (median/max over the states of a kind; "
      "same = states with the twin's steps and rejections):\n",
      who);
  std::printf("  %-9s %6s %23s %15s %23s %6s\n", "kind", "states", "accepted steps", "rejected",
              "Jacobians", "same");
  long tot[2][3] = {{0, 0, 0}, {0, 0, 0}};  // [run, twin][steps, attempts, Jacobians]
  long both = 0;
  int worst_state = -1, worst_diff = 0;
  auto row = [&](const char* name, int kind) {
    std::vector<int> v[2][3];
    long same = 0;
    for (int s = 0; s < d.n; ++s) {
      if (kind != -2 && d.kind[s] != kind)
        continue;
      if (run.st.status[s] != rosw_success || twin.st.status[s] != rosw_success)
        continue;
      const RoswBatchStats* st[2] = {&run.st, &twin.st};
      for (int w = 0; w < 2; ++w) {
        v[w][0].push_back(st[w]->steps[s]);
        v[w][1].push_back(st[w]->rejected[s]);
        v[w][2].push_back(st[w]->jacobians[s]);
      }
      same += (run.st.steps[s] == twin.st.steps[s] && run.st.rejected[s] == twin.st.rejected[s]);
      if (kind != -2)
        continue;
      ++both;
      for (int w = 0; w < 2; ++w) {
        tot[w][0] += st[w]->steps[s];
        tot[w][1] += st[w]->steps[s] + st[w]->rejected[s];
        tot[w][2] += st[w]->jacobians[s];
      }
      const int diff = std::abs(run.st.steps[s] - twin.st.steps[s]);
      if (diff > worst_diff) {
        worst_diff = diff;
        worst_state = s;
      }
    }
    if (v[0][0].empty())
      return;
    std::printf("  %-9s %6zu", name, v[0][0].size());
    for (int c = 0; c < 3; ++c)
      std::printf(c == 1 ? " %3d/%-3d|%3d/%-3d" : " %5d/%-5d|%5d/%-5d", median_of(v[0][c]),
                  max_of(v[0][c]), median_of(v[1][c]), max_of(v[1][c]));
    std::printf(" %6ld\n", same);
  };
  for (int kind : all_state_kinds)
    row(kind_name(kind), kind);
  row("all", -2);

  auto rel = [](long a, long b) { return b > 0 ? static_cast<double>(a) / b - 1. : 0.; };
  const double d_steps = rel(tot[0][0], tot[1][0]), d_att = rel(tot[0][1], tot[1][1]);
  std::printf(
      "  totals over the %ld states both integrated: accepted steps %ld | %ld (%+.2f%%), "
      "attempts %ld | %ld (%+.2f%%), Jacobians %ld | %ld (%+.2f%%)\n",
      both, tot[0][0], tot[1][0], 100. * d_steps, tot[0][1], tot[1][1], 100. * d_att, tot[0][2],
      tot[1][2], 100. * rel(tot[0][2], tot[1][2]));
  if (worst_state >= 0)
    std::printf("  largest difference in accepted steps: state %d (%s), %d | %d\n", worst_state,
                kind_name(d.kind[worst_state]), run.st.steps[worst_state],
                twin.st.steps[worst_state]);
  return std::max(std::fabs(d_steps), std::fabs(d_att));
}

// Prints everything about one run and returns whether it passes: no failed
// state, the error against the reference within o.max_units and, with a twin,
// the work within o.work_tol of the twin's.
bool judge(const char* who, const BatchDataset& ref, const Run& run, const Run* twin,
           const Options& o) {
  const std::size_t nv = ref.nv();
  long failed = 0;
  for (int s = 0; s < ref.n; ++s)
    failed += (run.st.status[s] != rosw_success);
  if (failed > 0) {
    std::printf("%s: failed states (first 5 of %ld):\n", who, failed);
    int shown = 0;
    for (int s = 0; s < ref.n && shown < 5; ++s)
      if (run.st.status[s] != rosw_success) {
        std::printf("  state %d (%s, T0 %.1f K, P %.3g Pa): %s after %d steps, %d rejected\n", s,
                    kind_name(ref.kind[s]), ref.y0[s * nv + ref.ns], ref.P[s],
                    rosw_batch_status_name(run.st.status[s]), run.st.steps[s], run.st.rejected[s]);
        ++shown;
      }
  }
  if (o.verbose)
    for (int s = 0; s < ref.n; ++s) {
      std::printf("  state %4d %-8s %-16s steps %6d rejected %4d J %6d", s, kind_name(ref.kind[s]),
                  rosw_batch_status_name(run.st.status[s]), run.st.steps[s], run.st.rejected[s],
                  run.st.jacobians[s]);
      if (twin)
        std::printf(" | twin %-16s steps %6d rejected %4d J %6d",
                    rosw_batch_status_name(twin->st.status[s]), twin->st.steps[s],
                    twin->st.rejected[s], twin->st.jacobians[s]);
      std::printf("\n");
    }

  double work = 0.;
  if (twin)
    work = print_work(who, ref, run, *twin);
  const Tolerances tol{o.rosw.rtol, o.rosw.atol_Y, o.rosw.atol_T};
  const double emax = print_comparison(ref, run.y, tol);

  const bool ok = failed == 0 && emax <= o.max_units && work <= o.work_tol;
  std::printf("rosw_batch: %s %s (largest error %.2e tolerance units, limit %.2e; %ld failed", who,
              ok ? "passes" : "FAILS", emax, o.max_units, failed);
  if (twin)
    std::printf("; work off the twin's by %.2f%%, limit %.2f%%", 100. * work, 100. * o.work_tol);
  std::printf(")\n");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> <reference> [--rtol R] [--atol-Y A] [--atol-T A]\n"
                 "       [--jacobian-age K] [--share-jacobian 0|1] [--warp 0|1] [--lanes G]\n"
                 "       [--max E] [--work-tol X] "
                 "[--states N] [--threads T]\n"
                 "       [--twin 0|1] [--out FILE] [--verbose 1] [--check-the-check [--noise X]]\n"
                 "       (docs/rosenbrock.md)\n",
                 argv[0]);
    return 2;
  }
  try {
    RoswTwin twin(o.folder, RoswJacobian::FixedMW, o.threads);
    const RoswLinearAlgebra& la = twin.linear_algebra();
    const BatchDataset ref = first_states(read_dataset(o.reference), o.states);
    twin.check_species(ref, o.reference);
    // The physics of ref, on both sides. With variable rho and cp the kernel's
    // J is the frozen-property one at the state's rho and cp: so is the twin's.
    o.rosw.variable_properties = ref.variable_properties;
    twin.set_frozen_jacobian(ref.variable_properties);
    // With radiation, neither J has the radiation term (the twin's default).
    if (ref.radiation_T_env > 0.)
      o.rosw.radiation = radiation_from_names(ref.species, ref.radiation_T_env);
    const std::size_t nv = ref.nv();
    std::printf("rosw_batch: %s, batch %s, %d states, ns = %d, dt = %g s; %s rho and cp, %s\n",
                ref.mechanism.c_str(), ref.batch.c_str(), ref.n, ref.ns, ref.dt,
                properties_name(ref.variable_properties),
                radiation_name(ref.radiation_T_env).c_str());
    std::printf(
        "rosw_batch: nnz(J) %d, nnz(L+U) %d, jacobian age %d%s%s; rtol %.1e, atol_Y %.1e, "
        "atol_T %.1e K; reference: %s at rtol %.1e\n",
        la.pattern.nnz(), la.lu.lu.nnz(), o.rosw.jacobian_age,
        o.rosw.warp_per_state                              ? ", warp per state, lanes "
        : o.rosw.jacobian_age > 1 && o.rosw.share_jacobian ? " (shared across a warp)"
                                                           : "",
        !o.rosw.warp_per_state         ? ""
        : o.rosw.lanes_per_state == 0 ? "auto"
                                      : std::to_string(o.rosw.lanes_per_state).c_str(),
        o.rosw.rtol, o.rosw.atol_Y, o.rosw.atol_T, ref.integrator.c_str(), ref.tol.rtol);

    // The twin's options: those of the device.
    std::vector<double> atol(nv, o.rosw.atol_Y);
    atol[ref.ns] = o.rosw.atol_T;
    RoswOptions ro;
    ro.rtol = o.rosw.rtol;
    ro.atol = atol.data();
    ro.max_steps = o.rosw.max_steps;
    ro.jacobian_age = o.rosw.jacobian_age;
    auto run_twin = [&](const RoswOptions& opt, double noise) {
      std::vector<double> y;
      const std::vector<TwinResult> tw = twin.integrate(ref, opt, y, noise);
      return as_run(tw, std::move(y));
    };

    if (o.check) {
      const Run base = run_twin(ro, 0.);
      if (ref.n > 0 && base.st.status[0] == rosw_not_implemented) {
        std::printf("rosw_batch: SKIPPED, rosw_integrate is not implemented (rosw_method.h)\n");
        return 77;
      }
      const bool good = judge("stand-in with a perturbed J", ref, run_twin(ro, o.noise), &base, o);
      RoswOptions stale = ro;
      stale.jacobian_age = static_cast<int>(ro.max_steps);
      const bool bad = judge("stand-in with a stale J", ref, run_twin(stale, 0.), &base, o);
      const bool ok = good && !bad;
      std::printf("rosw_batch: check of the check %s (perturbed J %s, stale J %s)\n",
                  ok ? "passed" : "FAILED", good ? "passes" : "fails", bad ? "passes" : "fails");
      return ok ? 0 : 1;
    }

    Run dev;
    dev.y = ref.y0;
    {
      const Mechanism mech(twin.mechanism_tables());
      const Thermo thermo(twin.thermo_tables());
      const LuSchedule sched(la.lu);
      const auto t0 = std::chrono::steady_clock::now();
      dev.st = rosw_batch(mech.view(), thermo.view(), la.pattern, sched.view(), ref.n, ref.dt,
                          dev.y.data(), ref.P.data(), ref.rho.data(), ref.cp.data(), o.rosw);
      const double wall =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const std::size_t n = ref.n;
      if (dev.st.status.size() != n || dev.st.steps.size() != n || dev.st.rejected.size() != n
          || dev.st.jacobians.size() != n)
        throw std::runtime_error("rosw_batch returned statistics of the wrong size");
      if (std::count(dev.st.status.begin(), dev.st.status.end(), rosw_not_implemented) > 0) {
        std::printf("rosw_batch: SKIPPED, rosw_batch is not implemented yet (src/RoswBatch.cu)\n");
        return 77;
      }
      std::printf("rosw_batch: %.3f s wall (transfers and integration)\n", wall);
      // The device's work alone, also without the twin (bench/run_ode_bench.sh
      // reads it): accepted steps per state, the slowest state's being the
      // longest chain a thread runs.
      std::vector<int> steps = dev.st.steps;
      long tot_steps = 0, tot_att = 0, tot_jac = 0;
      for (std::size_t s = 0; s < n; ++s) {
        tot_steps += dev.st.steps[s];
        tot_att += dev.st.steps[s] + dev.st.rejected[s];
        tot_jac += dev.st.jacobians[s];
      }
      if (n > 0) {
        std::sort(steps.begin(), steps.end());
        std::printf(
            "rosw_batch: device work: accepted steps per state median %d max %d; totals: accepted "
            "steps %ld, attempts %ld, Jacobians %ld\n",
            steps[n / 2], steps[n - 1], tot_steps, tot_att, tot_jac);
      }
    }

    bool ok;
    if (o.twin) {
      const Run tw = run_twin(ro, 0.);
      ok = judge("device", ref, dev, &tw, o);
    } else {
      ok = judge("device", ref, dev, nullptr, o);
    }

    if (!o.out.empty()) {
      BatchDataset out = ref;
      out.y1 = dev.y;
      out.tol = Tolerances{o.rosw.rtol, o.rosw.atol_Y, o.rosw.atol_T};
      out.integrator = "cuSMOKE rosw_batch (option C, GPU)";
      for (int s = 0; s < ref.n; ++s)
        out.steps[s] = dev.st.steps[s];
      write_dataset(o.out, out);
      std::printf("rosw_batch: wrote %s\n", o.out.c_str());
    }
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rosw_batch: %s\n", e.what());
    return 1;
  }
}
