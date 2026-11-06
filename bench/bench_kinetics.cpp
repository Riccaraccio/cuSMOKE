// Kinetics benchmark: GPU formation_rates (src/Kinetics.cu) against OpenSMOKE++
// on the CPU, serial and OpenMP, for one mechanism and a range of batch sizes.
// First baseline for M1.7; the method follows guide ch. 11.
//
//   bench_kinetics <kinetics-folder> [--n 64,256,...] [--reps R] [--cpu-reps R]
//                  [--threads T] [--cpu-budget S] [--label NAME] [--csv FILE]
//
// Per batch size N (default 64, 256, 1024, 4096, 16384, 65536):
//   GPU kernel  formation_rates alone, cudaEvent, median of --reps (default 5)
//   GPU e2e     upload + formation_rates + download, wall clock, median
//   CPU 1 / T   OpenSMOKE++ per state: SetTemperature/SetPressure,
//               concentrations, ReactionRates, FormationRates, HeatRelease;
//               1 thread and T OpenMP threads (default: all, OMP_NUM_THREADS),
//               one map pair per thread as OpenSMOKE++'s own parametric
//               sweeps (BatchReactor.cpp). Median of --cpu-reps (default 3);
//               each measurement repeats the batch until it lasts >= 100 ms.
// CPU cost per state does not depend on N, so for large N the CPU runs only
// its first n_cpu states, chosen so one measurement takes about --cpu-budget
// seconds (default 2) and at least 4 states per thread; the CSV records n_cpu.
// States/s are n/time for each side; speedup = GPU states/s / CPU-T states/s.
//
// States are random (fixed seed): T 300-3000 K, P 0.1-100 atm log-uniform, Y
// uniform and normalized. A different T per state means OpenSMOKE++ cannot reuse
// cached rate constants, as in a real CFD or flame batch.
//
// The GPU wdot is checked against the CPU wdot of the same states (error
// relative to the state's largest |wdot|); a warning is printed above 1e-8.
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable; the GPU side lives in bench_gpu.cu.
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include "MechanismView.cuh"
#include "ThermoView.cuh"
#include "bench_gpu.h"
#include "opensmoke/MechanismFromOpenSMOKE.h"  // the only OpenSMOKE++ include in this executable
#include "opensmoke/ThermoFromOpenSMOKE.h"

#ifndef CUSMOKE_BUILD_TYPE
#define CUSMOKE_BUILD_TYPE "unknown"
#endif
// OPENSMOKE_USE_MKL comes from OpenSMOKE_Definitions.h (0 unless the build sets
// it: CMake option CUSMOKE_OPENSMOKE_MKL). Recorded in the "build" column.
#if OPENSMOKE_USE_MKL == 1
#define BUILD_INFO CUSMOKE_BUILD_TYPE "+MKL"
#else
#define BUILD_INFO CUSMOKE_BUILD_TYPE
#endif

namespace {

struct Options {
  std::string folder, label, csv;
  std::vector<int> n = {64, 256, 1024, 4096, 16384, 65536};
  int reps = 5, cpu_reps = 3, threads = 1;
  double cpu_budget = 2.;
};

struct States {
  std::vector<double> T, P, Y;  // Y[s*ns + k]
};

States random_states(int n, int ns, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0., 1.);
  States st;
  st.T.resize(n);
  st.P.resize(n);
  st.Y.resize(static_cast<std::size_t>(n) * ns);
  for (int s = 0; s < n; ++s) {
    st.T[s] = 300. + 2700. * u(rng);
    st.P[s] = 101325. * std::pow(10., -1. + 3. * u(rng));
    double* y = &st.Y[static_cast<std::size_t>(s) * ns];
    double sum = 0.;
    for (int k = 0; k < ns; ++k)
      sum += (y[k] = u(rng));
    for (int k = 0; k < ns; ++k)
      y[k] /= sum;
  }
  return st;
}

// One OpenSMOKE++ map pair and scratch per thread: the maps keep state
// (temperature, cached constants), so threads must not share them.
struct CpuWorker {
  std::unique_ptr<OpenSMOKE::ThermodynamicsMap_CHEMKIN> thermo;
  std::unique_ptr<OpenSMOKE::KineticsMap_CHEMKIN> kin;
  std::vector<double> x, c, R;
};

// The reference call sequence of test_kineticsload, for state s.
void cpu_state(CpuWorker& w, const States& st, int ns, int s, double* wdot) {
  const double T = st.T[s], P = st.P[s];
  w.thermo->SetTemperature(T);
  w.thermo->SetPressure(P);
  w.kin->SetTemperature(T);
  w.kin->SetPressure(P);
  double MW = 0.;
  w.thermo->MoleFractions_From_MassFractions(w.x.data(), MW,
                                             &st.Y[static_cast<std::size_t>(s) * ns]);
  const double cTot = P / (PhysicalConstants::R_J_kmol * T);
  for (int k = 0; k < ns; ++k)
    w.c[k] = cTot * w.x[k];
  w.kin->ReactionRates(w.c.data(), cTot);
  w.kin->FormationRates(w.R.data());
  volatile double Q = w.kin->HeatRelease(w.R.data());  // keep the call
  (void)Q;
  std::copy(w.R.begin(), w.R.end(), wdot);
}

// States 0 .. n-1 with `threads` threads; wall-clock milliseconds.
double cpu_run(std::vector<CpuWorker>& workers, int threads, const States& st, int ns, int n,
               std::vector<double>& wdot) {
#if !defined(_OPENMP)
  (void)threads;
#endif
  const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int s = 0; s < n; ++s) {
    int j = 0;
#if defined(_OPENMP)
    j = omp_get_thread_num();
#endif
    cpu_state(workers[j], st, ns, s, &wdot[static_cast<std::size_t>(s) * ns]);
  }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t h = v.size() / 2;
  return (v.size() % 2) ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

// Milliseconds per pass over states 0 .. n-1, median of `reps` measurements.
// A small batch takes well under a millisecond, where OpenMP thread wake-up and
// timer noise dominate, so each measurement repeats the pass until it lasts at
// least min_ms and divides by the number of passes.
double cpu_time(std::vector<CpuWorker>& workers, int threads, const States& st, int ns, int n,
                int reps, std::vector<double>& wdot) {
  const double min_ms = 100.;
  const double first = cpu_run(workers, threads, st, ns, n, wdot);  // also a warm-up
  const int passes = std::max(1, static_cast<int>(std::ceil(min_ms / std::max(first, 1e-3))));
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    double total = 0.;
    for (int p = 0; p < passes; ++p)
      total += cpu_run(workers, threads, st, ns, n, wdot);
    t.push_back(total / passes);
  }
  return median(t);
}

std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("model name", 0) == 0)
      return line.substr(line.find(':') + 2);
  return "unknown CPU";
}

std::string host_name() {
  char buf[256] = {};
  return (gethostname(buf, sizeof buf - 1) == 0) ? buf : "unknown";
}

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, ',');)
    v.push_back(std::atoi(item.c_str()));
  return v;
}

bool parse(int argc, char** argv, Options& o) {
  if (argc < 2)
    return false;
  o.folder = argv[1];
#if defined(_OPENMP)
  o.threads = omp_get_max_threads();
#endif
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc)
      return false;
    const std::string v = argv[++i];
    if (a == "--n")
      o.n = parse_list(v);
    else if (a == "--reps")
      o.reps = std::atoi(v.c_str());
    else if (a == "--cpu-reps")
      o.cpu_reps = std::atoi(v.c_str());
    else if (a == "--threads")
      o.threads = std::atoi(v.c_str());
    else if (a == "--cpu-budget")
      o.cpu_budget = std::atof(v.c_str());
    else if (a == "--label")
      o.label = v;
    else if (a == "--csv")
      o.csv = v;
    else
      return false;
  }
  if (o.label.empty()) {  // the mechanism folder's name, not "kinetics-compiled"
    boost::filesystem::path p(o.folder);
    if (p.filename() == "kinetics-compiled" || p.filename() == ".")
      p = p.parent_path();
    o.label = p.filename().string();
  }
  return o.reps > 0 && o.cpu_reps > 0 && o.threads > 0 && !o.n.empty();
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse(argc, argv, opt)) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> [--n 64,256,...] [--reps R] [--cpu-reps R] "
                 "[--threads T] [--cpu-budget S] [--label NAME] [--csv FILE]\n",
                 argv[0]);
    return 2;
  }
#if !defined(_OPENMP)
  if (opt.threads > 1)
    std::fprintf(stderr, "warning: built without OpenMP, CPU runs serial only\n");
  opt.threads = 1;
#endif

  // Mechanism: device tables, and one OpenSMOKE++ map pair per CPU thread.
  boost::filesystem::path folder = opt.folder;
  OpenSMOKE::CheckKineticsFolder(folder);
  std::vector<CpuWorker> workers(opt.threads);
  MechanismTables mt;
  ThermoTables tt;
  {
    boost::property_tree::ptree ptree;  // large for big mechanisms: freed after setup
    boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
    for (CpuWorker& w : workers) {
      w.thermo.reset(new OpenSMOKE::ThermodynamicsMap_CHEMKIN(ptree, false));
      w.kin.reset(new OpenSMOKE::KineticsMap_CHEMKIN(*w.thermo, ptree, false));
    }
    mt = tables_from_opensmoke(*workers[0].kin, ptree);
    tt = thermo_tables_from_opensmoke(ptree);
  }
  const int ns = mt.ns, nr = mt.nr;
  for (CpuWorker& w : workers) {
    w.x.resize(ns);
    w.c.resize(ns);
    w.R.resize(ns);
  }
  Mechanism mech(mt);
  Thermo thermo(tt);

  const std::string gpu = gpu_description(), cpu = cpu_model(), host = host_name();
  std::printf("bench_kinetics: %s (ns = %d, nr = %d)\n", opt.label.c_str(), ns, nr);
  std::printf(
      "  host %s\n  GPU  %s\n  CPU  %s, %d OpenMP threads\n  build %s, OpenSMOKE++ "
      "%s MKL, GPU reps %d, CPU reps %d, CPU budget %.1f s\n",
      host.c_str(), gpu.c_str(), cpu.c_str(), opt.threads, CUSMOKE_BUILD_TYPE,
      (OPENSMOKE_USE_MKL == 1) ? "with" : "without", opt.reps, opt.cpu_reps, opt.cpu_budget);

  const int n_max = *std::max_element(opt.n.begin(), opt.n.end());
  const States st = random_states(n_max, ns, 20261020);
  std::vector<double> wdot_cpu(static_cast<std::size_t>(n_max) * ns), wdot_gpu;

  // Serial cost per state, to size the CPU runs (also warms up the maps).
  const int n_probe = std::min(n_max, 32);
  cpu_run(workers, 1, st, ns, n_probe, wdot_cpu);
  const double ms_per_state = cpu_run(workers, 1, st, ns, n_probe, wdot_cpu) / n_probe;

  std::FILE* csv = nullptr;
  if (!opt.csv.empty()) {
    std::ifstream probe(opt.csv);
    const bool fresh = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
    csv = std::fopen(opt.csv.c_str(), "a");
    if (!csv) {
      std::fprintf(stderr, "cannot open %s\n", opt.csv.c_str());
      return 1;
    }
    if (fresh)
      std::fprintf(csv,
                   "host,gpu,cpu,threads,build,label,ns,nr,n,gpu_kernel_ms,gpu_e2e_ms,"
                   "gpu_kernel_states_s,gpu_e2e_states_s,cpu1_n,cpu1_states_s,cpuT_n,"
                   "cpuT_states_s,speedup_kernel,speedup_e2e,max_rel_diff\n");
  }

  std::printf("\n%8s %11s %11s | %12s %12s %12s %12s | %8s %8s | %8s\n", "N", "kernel ms", "e2e ms",
              "kernel st/s", "e2e st/s", "CPU1 st/s", "CPUT st/s", "x kernel", "x e2e", "diff");
  for (const int n : opt.n) {
    if (n <= 0)
      continue;
    const std::vector<double> T(st.T.begin(), st.T.begin() + n), P(st.P.begin(), st.P.begin() + n);
    const std::vector<double> Y(st.Y.begin(), st.Y.begin() + static_cast<std::size_t>(n) * ns);
    const GpuTiming g = time_gpu(mech.view(), thermo.view(), T, P, Y, opt.reps, wdot_gpu);

    // CPU on the first n_cpu states (see the header), serial and threaded.
    const int budget_states = static_cast<int>(opt.cpu_budget * 1e3 / ms_per_state);
    const int n1 = std::max(1, std::min(n, budget_states));
    const int nT = std::min(n, std::max(4 * opt.threads, budget_states * opt.threads));
    const double t1 = cpu_time(workers, 1, st, ns, n1, opt.cpu_reps, wdot_cpu);
    const double tT = cpu_time(workers, opt.threads, st, ns, nT, opt.cpu_reps, wdot_cpu);

    // Same states on both sides: the threaded run computed states 0 .. nT-1.
    double diff = 0.;
    for (int s = 0; s < nT; ++s) {
      const double* a = &wdot_gpu[static_cast<std::size_t>(s) * ns];
      const double* b = &wdot_cpu[static_cast<std::size_t>(s) * ns];
      double scale = 0., worst = 0.;
      for (int k = 0; k < ns; ++k) {
        scale = std::max(scale, std::abs(b[k]));
        worst = std::max(worst, std::abs(a[k] - b[k]));
      }
      diff = std::max(diff, (scale > 0.) ? worst / scale : worst);
    }

    const double gk = n / (g.kernel_ms * 1e-3), ge = n / (g.e2e_ms * 1e-3);
    const double c1 = n1 / (t1 * 1e-3), cT = nT / (tT * 1e-3);
    std::printf("%8d %11.3f %11.3f | %12.4g %12.4g %12.4g %12.4g | %8.2f %8.2f | %8.1e%s\n", n,
                g.kernel_ms, g.e2e_ms, gk, ge, c1, cT, gk / cT, ge / cT, diff,
                (diff > 1e-8) ? "  WARNING: GPU and CPU disagree" : "");
    if (csv)
      std::fprintf(csv,
                   "\"%s\",\"%s\",\"%s\",%d,%s,%s,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%d,%.6g,%d,"
                   "%.6g,%.4g,%.4g,%.2e\n",
                   host.c_str(), gpu.c_str(), cpu.c_str(), opt.threads, BUILD_INFO,
                   opt.label.c_str(), ns, nr, n, g.kernel_ms, g.e2e_ms, gk, ge, n1, c1, nT, cT,
                   gk / cT, ge / cT, diff);
  }
  if (csv)
    std::fclose(csv);
  return 0;
}
