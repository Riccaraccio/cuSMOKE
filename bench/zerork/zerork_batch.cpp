// zerork_batch: integrates the y0 states of a cuSMOKE dataset (tests/batch_dataset.h)
// over its dt with Zero-RK's CFD plugin (CPU), and writes them as the y1 of a new
// dataset, so compare_batch and the bench scripts read Zero-RK's results like any
// other integrator's. Plumbing for the Zero-RK comparison (bench/zerork/PLAN.md).
//
//   zerork_batch <in.bin> <mech.CKI> <thermo.TMD> <out.bin> [options]
//
//   --cv 0|1           constant pressure (0, default) or constant volume (1)
//   --solver S         sparse (default: CVODE + SPGMR, analytic preconditioner
//                      with drop threshold) or dense (direct, finite-difference J)
//   --rtol R           relative tolerance (default 1e-8)
//   --atol A           absolute tolerance, every variable (default 1e-20)
//   --threshold X      preconditioner_threshold (default 6.4e-5; required by the
//                      plugin, which otherwise ignores its whole options file)
//   --set key=value    any other plugin option, written into the options file
//                      (repeatable; see generateZeroRKCFDPluginIFP.py)
//   --repeat K         solve K times from y0, report every time and the fastest
//   --dt T             integrate over T [s] instead of the dataset's dt (datasets
//                      made by make_reference with a tiny dt, to skip its work)
//   --log-dir D        where the options file and Zero-RK's logs go (default .)
//
// The solve is timed alone (wall clock around zerork_reactor_solve, after a
// barrier; the slowest rank's time); mechanism parsing is not. With P MPI ranks
// (mpirun -np P), rank r takes states r, r+P, r+2P, ... (the hard states near
// ignition spread evenly), the plugin balances the load across ranks as in a
// CFD code (its load_balance option), and rank 0 gathers and writes all
// states in their order. The physics is Zero-RK's (rho and
// cp follow the state), not the frozen-rho/cp chemistry step of cuSMOKE: the
// dataset's rho and cp are copied through unused. Constant volume changes P; the
// dataset keeps the initial P.
#include <mpi.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "batch_dataset.h"
#include "zerork/mechanism.h"
#include "zerork_cfd_plugin.h"

namespace {

struct Options {
  std::string in, mech, thermo, out, solver = "sparse", log_dir = ".";
  int cv = 0, repeat = 1;
  double rtol = 1e-8, atol = 1e-20, threshold = 6.4e-5, dt = 0.;
  std::vector<std::string> extra;  // key=value
};

[[noreturn]] void usage(const char* msg) {
  std::fprintf(stderr,
               "zerork_batch: %s\nusage: zerork_batch <in.bin> <mech.CKI> <thermo.TMD> <out.bin>"
               " [--cv 0|1] [--solver sparse|dense] [--rtol R] [--atol A] [--threshold X]"
               " [--set key=value]... [--repeat K] [--dt T] [--log-dir D]\n",
               msg);
  std::exit(2);
}

Options parse(int argc, char** argv) {
  Options o;
  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) {
      pos.push_back(a);
      continue;
    }
    if (i + 1 >= argc) usage(("missing value for " + a).c_str());
    std::string v = argv[++i];
    if (a == "--cv") o.cv = std::stoi(v);
    else if (a == "--solver") o.solver = v;
    else if (a == "--rtol") o.rtol = std::stod(v);
    else if (a == "--atol") o.atol = std::stod(v);
    else if (a == "--threshold") o.threshold = std::stod(v);
    else if (a == "--set") o.extra.push_back(v);
    else if (a == "--repeat") o.repeat = std::stoi(v);
    else if (a == "--dt") o.dt = std::stod(v);
    else if (a == "--log-dir") o.log_dir = v;
    else usage(("unknown option " + a).c_str());
  }
  if (pos.size() != 4) usage("need <in.bin> <mech.CKI> <thermo.TMD> <out.bin>");
  o.in = pos[0], o.mech = pos[1], o.thermo = pos[2], o.out = pos[3];
  if (o.solver != "sparse" && o.solver != "dense") usage("--solver is sparse or dense");
  if (o.cv != 0 && o.cv != 1) usage("--cv is 0 or 1");
  if (o.repeat < 1) usage("--repeat must be >= 1");
  return o;
}

std::string upper(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

void check(zerork_status_t st, const char* what) {
  if (st != ZERORK_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " failed, status " +
                                                            std::to_string(static_cast<int>(st)));
}

// Every option explicitly: the plugin's defaults are tuned for its CFD use.
std::string write_options(const Options& o, int rank) {
  const std::string path = o.log_dir + "/zerork_options.yml";
  if (rank != 0) return path;  // rank 0 writes it, the others wait at a barrier
  std::ofstream f(path);
  const bool dense = o.solver == "dense";
  f << "mechanism_parsing_log: " << o.log_dir << "/zerork_mech.cklog\n"
    << "reactor_timing_log: " << o.log_dir << "/zerork_timing.log\n"
    << "preconditioner_threshold: " << o.threshold << "\n"
    << "relative_tolerance: " << o.rtol << "\n"
    << "absolute_tolerance: " << o.atol << "\n"
    << "dense: " << (dense ? 1 : 0) << "\n"
    << "analytic: " << (dense ? 0 : 1) << "\n"
    << "iterative: " << (dense ? 0 : 1) << "\n"
    << "gpu: 0\n"
    << "integrator: 0\n"
    << "max_steps: 1000000\n"
    << "verbosity: 0\n";
  for (const auto& kv : o.extra) {
    const auto eq = kv.find('=');
    if (eq == std::string::npos) usage(("--set needs key=value, got " + kv).c_str());
    f << kv.substr(0, eq) << ": " << kv.substr(eq + 1) << "\n";
  }
  if (!f) throw std::runtime_error("cannot write " + path);
  return path;
}

int run(const Options& o) {
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  BatchDataset d = read_dataset(o.in);
  if (o.dt > 0.) d.dt = o.dt;
  const int n = d.n, ns = d.ns;
  const std::size_t nv = d.nv();
  // This rank's states: r, r + size, r + 2 size, ...
  std::vector<int> mine;
  for (int s = rank; s < n; s += size) mine.push_back(s);
  const int nl = static_cast<int>(mine.size());

  // Species map: dataset index -> Zero-RK index, by name.
  const std::string mech_log = o.log_dir + "/zerork_species_" + std::to_string(rank) + ".cklog";
  zerork::mechanism mech(o.mech.c_str(), o.thermo.c_str(), mech_log.c_str(), 0);
  const int nz = mech.getNumSpecies();
  if (nz != ns)
    throw std::runtime_error("species count: dataset " + std::to_string(ns) + ", Zero-RK " +
                             std::to_string(nz));
  std::map<std::string, int> zidx;
  for (int j = 0; j < nz; ++j) zidx[upper(mech.getSpeciesName(j))] = j;
  std::vector<int> to_z(ns);
  int reordered = 0;
  for (int k = 0; k < ns; ++k) {
    auto it = zidx.find(upper(d.species[k]));
    if (it == zidx.end()) throw std::runtime_error("species " + d.species[k] + " not in Zero-RK");
    to_z[k] = it->second;
    reordered += it->second != k;
  }

  const std::string opt_file = write_options(o, rank);
  MPI_Barrier(MPI_COMM_WORLD);
  zerork_handle h = zerork_reactor_init();
  if (!h) throw std::runtime_error("zerork_reactor_init failed");
  check(zerork_reactor_read_options_file(opt_file.c_str(), h), "zerork_reactor_read_options_file");
  check(zerork_reactor_set_mechanism_files(o.mech.c_str(), o.thermo.c_str(), h),
        "zerork_reactor_set_mechanism_files");
  check(zerork_reactor_set_int_option("constant_volume", o.cv, h), "set constant_volume");
  auto c0 = std::chrono::steady_clock::now();
  check(zerork_reactor_load_mechanism(h), "zerork_reactor_load_mechanism");
  const double t_load =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();

  std::vector<double> T(nl), P(nl), mf(static_cast<std::size_t>(nl) * nz);
  std::vector<double> times;
  for (int r = 0; r < o.repeat; ++r) {
    for (int i = 0; i < nl; ++i) {
      const int s = mine[i];
      const double* y = &d.y0[s * nv];
      T[i] = y[ns];
      P[i] = d.P[s];
      for (int k = 0; k < ns; ++k) mf[static_cast<std::size_t>(i) * nz + to_z[k]] = y[k];
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto t0 = std::chrono::steady_clock::now();
    check(zerork_reactor_solve(0, 0.0, d.dt, nl, T.data(), P.data(), mf.data(), h),
          "zerork_reactor_solve");
    double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tmax = t;
    MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    times.push_back(tmax);
  }
  zerork_reactor_free(h);

  // The plugin returns this rank's states in T, P, mf (in place): one row of
  // [T, mf (Zero-RK order)] per state, gathered on rank 0.
  const int row = nz + 1;
  std::vector<double> local(static_cast<std::size_t>(nl) * row);
  for (int i = 0; i < nl; ++i) {
    local[static_cast<std::size_t>(i) * row] = T[i];
    for (int j = 0; j < nz; ++j)
      local[static_cast<std::size_t>(i) * row + 1 + j] = mf[static_cast<std::size_t>(i) * nz + j];
  }
  std::vector<int> counts(size), displs(size);
  for (int r = 0; r < size; ++r) {
    const int c = (n - r + size - 1) / size;  // states r, r + size, ... below n
    counts[r] = std::max(c, 0) * row;
    displs[r] = r ? displs[r - 1] + counts[r - 1] : 0;
  }
  std::vector<double> all(rank == 0 ? static_cast<std::size_t>(n) * row : 0);
  MPI_Gatherv(local.data(), nl * row, MPI_DOUBLE, all.data(), counts.data(), displs.data(),
              MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank != 0) return 0;

  int unchanged = 0;
  for (int r = 0; r < size; ++r) {
    for (int i = 0; i * size + r < n; ++i) {
      const int s = i * size + r;
      const double* v = &all[displs[r] + static_cast<std::size_t>(i) * row];
      double* y1 = &d.y1[s * nv];
      for (int k = 0; k < ns; ++k) y1[k] = v[1 + to_z[k]];
      y1[ns] = v[0];
      unchanged += v[0] == d.y0[s * nv + ns];
    }
  }
  d.integrator = "Zero-RK cfd_plugin CVODE " + o.solver + (o.cv ? " constant-V" : " constant-P");
  d.tol = {o.rtol, o.atol, o.atol};
  std::fill(d.steps.begin(), d.steps.end(), 0);
  write_dataset(o.out, d);

  const double best = *std::min_element(times.begin(), times.end());
  std::printf("zerork_batch: %d states on %d ranks, %d species (%d reordered), dt %g s, %s, %s, rtol %g, atol %g\n",
              n, size, ns, reordered, d.dt, o.cv ? "constant volume" : "constant pressure",
              o.solver.c_str(), o.rtol, o.atol);
  std::printf("mechanism load %.3f s\nsolve times [s]:", t_load);
  for (double t : times) std::printf(" %.4f", t);
  std::printf("\nsolve %.4f s (fastest of %d), %.4f ms per state\n", best, o.repeat,
              1e3 * best / std::max(n, 1));
  if (unchanged) std::printf("note: %d states with T exactly unchanged\n", unchanged);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);  // the plugin is built with MPI
  int rc = 0;
  try {
    rc = run(parse(argc, argv));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "zerork_batch: %s\n", e.what());
    rc = 1;
  }
  MPI_Finalize();
  return rc;
}
