// M3.2: CPU reference dataset for the batch-reactor integrators. Builds a
// test batch of states, integrates each one over dt with serial CVODE on the
// CPU (cpu_integrator.h) at tight tolerances, checks element conservation,
// and writes states in -> states after dt (batch_dataset.h). Method, batches
// and file format: docs/reference.md.
//
//   make_reference <kinetics-folder> <batch> <out-file> [options]
//   make_reference <kinetics-folder> --from <dataset> <out-file> [options]
//   make_reference <kinetics-folder> --cells <cells.bin> <out-file> --dt S [options]
//
// <batch>:
//   cold      unburnt fuel/air, T 300-800 K, phi 0.5-2: nothing happens over dt
//   ignition  states that ignite within dt (from ignition trajectories)
//   burning   states after ignition: the steep rise and the approach to
//             equilibrium (same trajectories)
//   mixed     99% cold + 1% ignition, shuffled
//   sweep     fresh mixture at --phi, T0 evenly spaced from --T-min to
//             --T-max, P = --P, not shuffled: the states of OpenSMOKE++'s
//             BatchReactor parametric analysis over temperature (M3.8
//             calibration, bench/opensmoke_calibration.sh)
// --from re-integrates the initial states of an existing dataset (other
// tolerances, or a Basilisk snapshot written in the same format); with --n N,
// only its first N states (the batches are shuffled, so the first N are a
// random sample: smaller batches of one pool, M3.8).
// --cells takes the initial states from the gas cells of a Basilisk snapshot
// in the format of the sandbox's export.py (little endian: int64 ncells,
// int32 nsp, nsp names of 32 bytes, then per cell the doubles x, y, w, T,
// Y[nsp]), rho and cp frozen from the state as for the generated batches.
// --dt is the interval of one chemistry call of the run (dt/2 with the
// Strang split). A dump of the sandbox's CHEMISTRY_DUMP has two more files
// next to <name>.cells, found by name:
//   <name>.meta  per cell P, the gate flag, CPU time, RHS evaluations
//                (4 doubles): P of each state from it, kind "gated" for the
//                cells the run's gate skipped, "unknown" for the others.
//                Without it: every state at --P, kind unknown.
//   <name>.end   the run's end states, same format and cells as .cells: the
//                replay is compared with them (the run as the reference),
//                and --run-out writes them as a dataset.
//
// Options:
//   --n N          states (default 200; with --from, the first N of the dataset)
//   --dt S         interval [s] (default 1e-5)
//   --rtol R --atol-Y A --atol-T A   CVODE tolerances of the reference
//                  (default 1e-12, 1e-16, 1e-10 K; docs/reference.md)
//   --fuel NAME    fuel species (default CH4 if the mechanism has it, else H2)
//   --seed S       random seed (default 20261028)
//   --P PA         pressure of the sweep states, and of the --cells states
//                  without a .meta file [Pa]
//                  (default 101325)
//   --meta FILE|none  the .meta file of --cells (default <name>.meta if it
//                  exists; none: ignore it)
//   --end FILE|none   the run's end states of --cells (default <name>.end if
//                  it exists; none: ignore it)
//   --run-out FILE --cells with end states: also write the run's dataset,
//                  y0 as <out-file>, y1 the run's end states, for
//                  compare_batch and the GPU tests
//   --threads T    OpenMP threads (default: all)
//   --max-trajectories M  ignition trajectories at most (default 32)
//   --phi F --T-min T --T-max T   sweep: equivalence ratio, T0 range [K]
//                  (default 1, 1000, 1600)
//   --shuffle 1    with --from: shuffle the states (--seed) before taking the
//                  first --n (snapshot cells come in the grid's order)
//   --unconstrained 1     reference without CVODE's Y_k >= 0 constraint (the
//                  setup of the GPU integrators, for step counts; its Y_k
//                  can go negative and drift, docs/reference.md)
//   --properties frozen|variable   rho and cp of the reference integration:
//                  frozen at the initial state (default), or the state's at
//                  every RHS call (the sandbox's VARPROP). The initial states
//                  are the same either way (the ignition trajectories that
//                  pick them always refresh rho and cp per chunk), so the two
//                  datasets of one seed compare with compare_batch.
//   --radiation T_env|off   the optically thin radiation of the sandbox
//                  (OpenSMOKE++'s kPlanckMix, opensmoke_reference.h) to
//                  surroundings at T_env [K] in the reference integration
//                  (default off). The initial states are the same either way.
//
// Host-only translation unit: OpenSMOKE++ may be included in only one per
// executable (CLAUDE.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "batch_dataset.h"
#include "cpu_integrator.h"  // the only OpenSMOKE++ include in this executable

namespace {

const double P_atm = 101325.;  // Pa

struct Options {
  std::string folder, batch, from, cells, out, fuel;
  std::string meta = "auto", end = "auto", run_out;  // --cells only
  bool P_given = false, n_given = false;
  int n = 200, threads = 1, max_trajectories = 32;
  bool unconstrained = false, shuffle = false, variable = false;
  double dt = 1e-5, P = P_atm;
  double radiation_T_env = 0.;  // K; 0: no radiation
  double phi = 1., T_min = 1000., T_max = 1600.;  // sweep
  Tolerances tol{1e-12, 1e-16, 1e-10};
  std::uint64_t seed = 20261028;
};

bool parse(int argc, char** argv, Options& o) {
  if (argc < 4)
    return false;
  o.folder = argv[1];
  int i = 2;
  if (std::string(argv[2]) == "--from" || std::string(argv[2]) == "--cells") {
    if (argc < 5)
      return false;
    (std::string(argv[2]) == "--from" ? o.from : o.cells) = argv[3];
    o.out = argv[4];
    i = 5;
  } else {
    o.batch = argv[2];
    o.out = argv[3];
    i = 4;
    if (o.batch != "cold" && o.batch != "ignition" && o.batch != "burning" && o.batch != "mixed"
        && o.batch != "sweep")
      return false;
  }
#ifdef _OPENMP
  o.threads = omp_get_max_threads();
#endif
  for (; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--n")
      o.n = std::atoi(v.c_str()), o.n_given = true;
    else if (a == "--dt")
      o.dt = std::atof(v.c_str());
    else if (a == "--rtol")
      o.tol.rtol = std::atof(v.c_str());
    else if (a == "--atol-Y")
      o.tol.atol_Y = std::atof(v.c_str());
    else if (a == "--atol-T")
      o.tol.atol_T = std::atof(v.c_str());
    else if (a == "--fuel")
      o.fuel = v;
    else if (a == "--seed")
      o.seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--P")
      o.P = std::atof(v.c_str()), o.P_given = true;
    else if (a == "--meta")
      o.meta = v;
    else if (a == "--end")
      o.end = v;
    else if (a == "--run-out")
      o.run_out = v;
    else if (a == "--threads")
      o.threads = std::atoi(v.c_str());
    else if (a == "--max-trajectories")
      o.max_trajectories = std::atoi(v.c_str());
    else if (a == "--unconstrained")
      o.unconstrained = (v == "1");
    else if (a == "--phi")
      o.phi = std::atof(v.c_str());
    else if (a == "--T-min")
      o.T_min = std::atof(v.c_str());
    else if (a == "--T-max")
      o.T_max = std::atof(v.c_str());
    else if (a == "--shuffle")
      o.shuffle = (v == "1");
    else if (a == "--properties" && (v == "frozen" || v == "variable"))
      o.variable = (v == "variable");
    else if (a == "--radiation") {
      o.radiation_T_env = (v == "off") ? 0. : std::atof(v.c_str());
      if (v != "off" && !(std::isfinite(o.radiation_T_env) && o.radiation_T_env > 0.))
        return false;
    }
    else
      return false;
  }
  if (o.cells.empty() && (o.meta != "auto" || o.end != "auto" || !o.run_out.empty()))
    return false;  // --meta, --end and --run-out go with --cells
  return i == argc && o.n > 0 && o.dt > 0. && o.P > 0. && o.threads > 0 && o.max_trajectories > 0
         && o.tol.rtol > 0. && o.tol.atol_Y > 0. && o.tol.atol_T > 0.;
}

// Tolerances of the ignition trajectories, which only pick the initial
// states (with Y_k >= 0); the reference integration uses Options::tol.
const Tolerances sampling_tol{1e-8, 1e-12, 1e-6};

// One OpenSMOKE++ map pair and integrators per thread: the maps keep state, so
// threads must not share them (bench_kinetics.cpp does the same).
struct Worker {
  std::unique_ptr<OpenSMOKE::ThermodynamicsMap_CHEMKIN> thermo;
  std::unique_ptr<OpenSMOKE::KineticsMap_CHEMKIN> kin;
  std::unique_ptr<CpuRadiation> rad;      // --radiation, or nullptr
  std::unique_ptr<CpuIntegrator> integ;   // reference, Options::tol
  std::unique_ptr<CpuIntegrator> sample;  // trajectories, sampling_tol
};

using State = std::vector<double>;  // (Y_1 .. Y_ns, T)

// rho and cp of a state, from its clamped and renormalized composition (an
// integrator's output may have Y_k slightly below 0).
void frozen_properties(Worker& w, const double* y, double P, double& rho, double& cp) {
  const int ns = w.thermo->NumberOfSpecies();
  std::vector<double> Y(y, y + ns);
  double sum = 0.;
  for (double& v : Y)
    sum += (v = std::max(v, 0.));
  for (double& v : Y)
    v /= sum;
  mixture_rho_cp(*w.thermo, y[ns], P, Y.data(), rho, cp);
}

// One chemistry step of a CFD code: rho and cp of y at the start, frozen over h.
// At the sampling tolerances.
void advance(Worker& w, State& y, double P, double h) {
  double rho, cp;
  frozen_properties(w, y.data(), P, rho, cp);
  w.sample->integrate(y.data(), P, rho, cp, h, y.data());
}

// Fuel/air (O2 + 3.76 N2 by moles) at equivalence ratio phi, temperature T.
State fresh_mixture(Worker& w, const std::string& fuel, double phi, double T) {
  const int ns = w.thermo->NumberOfSpecies();
  const std::vector<double> x =
      w.thermo->GetMoleFractionsFromEquivalenceRatio(phi, {fuel}, {1.}, {"O2", "N2"}, {0.21, 0.79});
  if (static_cast<int>(x.size()) != ns)
    throw std::runtime_error("GetMoleFractionsFromEquivalenceRatio: unexpected size");
  State y(ns + 1);
  double MW = 0.;
  w.thermo->MassFractions_From_MoleFractions(y.data(), MW, x.data());
  y[ns] = T;
  return y;
}

// States of one ignition trajectory, from fresh mixture at T0: `ignition`
// ignite within dt (at dt/8 .. dt before the crossing time tau), `burning`
// follow tau at 0 and at dt/64 * 2^(j/2), j = 0 .. 14 (up to ~2 dt after: the
// steep rise and the approach to equilibrium, whatever the ignition's speed
// relative to dt). Ignition = T crosses T0 + 400 K. Integrated
// in chunks with rho and cp refreshed at each (as a CFD code would), so the
// states are the ones such a code would hand over.
struct Trajectory {
  double P = 0., tau = 0.;
  std::vector<State> ignition, burning;
};

bool ignition_trajectory(Worker& w, const std::string& fuel, double phi, double T0, double P,
                         double dt, Trajectory& tr) {
  const int ns = w.thermo->NumberOfSpecies();
  const double T_ign = T0 + 400., t_max = 1.;
  const int n_ignition = 8, n_burning = 16;
  tr.P = P;
  tr.ignition.clear();
  tr.burning.clear();

  // Checkpoints (t, y), increasing in t, all before ignition.
  std::vector<std::pair<double, State>> cps{{0., fresh_mixture(w, fuel, phi, T0)}};
  auto state_at = [&](double t) {
    auto it = std::upper_bound(cps.begin(), cps.end(), t,
                               [](double v, const auto& c) { return v < c.first; });
    const auto& c = *(it - 1);  // latest checkpoint with c.first <= t
    State y = c.second;
    if (t > c.first)
      advance(w, y, P, t - c.first);
    return y;
  };

  // 1. March with growing chunks until T crosses T_ign.
  double h = dt / 8., t = 0.;
  for (;;) {
    State y = cps.back().second;
    advance(w, y, P, h);
    if (y[ns] > T_ign)
      break;
    t += h;
    if (t > t_max)
      return false;  // too slow to ignite: the caller draws another mixture
    cps.emplace_back(t, std::move(y));
    h *= 1.25;
  }
  // 2. Bisect the crossing time to dt/64; the unignited midpoints become
  // checkpoints, so each trial integrates a shorter interval.
  double lo = t, hi = t + h;
  while (hi - lo > dt / 64.) {
    const double mid = 0.5 * (lo + hi);
    State y = state_at(mid);
    if (y[ns] > T_ign) {
      hi = mid;
    } else {
      lo = mid;
      cps.emplace_back(mid, std::move(y));
    }
  }
  tr.tau = hi;
  // 3. Ignition states, then 4. burning states.
  for (int j = 1; j <= n_ignition; ++j)
    tr.ignition.push_back(state_at(std::max(0., tr.tau - j * dt / n_ignition)));
  State y = state_at(tr.tau);
  double offset = 0.;
  for (int j = 0; j < n_burning; ++j) {
    const double next = (j == 0) ? 0. : dt / 64. * std::pow(2., 0.5 * (j - 1));
    if (next > offset)
      advance(w, y, P, next - offset);
    offset = next;
    tr.burning.push_back(y);
  }
  return true;
}

double log_uniform(std::mt19937_64& rng, double a, double b) {
  return a * std::pow(b / a, std::uniform_real_distribution<double>(0., 1.)(rng));
}
double uniform(std::mt19937_64& rng, double a, double b) {
  return std::uniform_real_distribution<double>(a, b)(rng);
}

// Runs body(worker, i) for i in [0, count) on the workers, one per thread;
// rethrows the first exception after the loop.
template <class F>
void parallel_for(std::vector<Worker>& workers, int count, F body) {
  std::string error;
  int threads = static_cast<int>(workers.size());
  (void)threads;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (int i = 0; i < count; ++i) {
    int j = 0;
#ifdef _OPENMP
    j = omp_get_thread_num();
#endif
    try {
      body(workers[j], i);
    } catch (const std::exception& e) {
#pragma omp critical
      if (error.empty())
        error = "item " + std::to_string(i) + ": " + e.what();
    }
  }
  if (!error.empty())
    throw std::runtime_error(error);
}

// The test batch: initial states, kinds, pressures.
void build_batch(const Options& o, std::vector<Worker>& workers, BatchDataset& d) {
  Worker& w0 = workers[0];
  std::mt19937_64 rng(o.seed);

  if (o.batch == "sweep") {
    for (int s = 0; s < o.n; ++s) {
      const double T = o.n > 1 ? o.T_min + (o.T_max - o.T_min) * s / (o.n - 1) : o.T_min;
      const State y = fresh_mixture(w0, o.fuel, o.phi, T);
      std::copy(y.begin(), y.end(), &d.y0[s * d.nv()]);
      d.P[s] = o.P;
      d.kind[s] = kind_unknown;
      frozen_properties(w0, &d.y0[s * d.nv()], d.P[s], d.rho[s], d.cp[s]);
    }
    return;
  }

  int n_cold = 0, n_ign = 0, n_burn = 0;
  if (o.batch == "cold")
    n_cold = o.n;
  else if (o.batch == "ignition")
    n_ign = o.n;
  else if (o.batch == "burning")
    n_burn = o.n;
  else {  // mixed
    n_ign = std::max(1, static_cast<int>(std::lround(0.01 * o.n)));
    n_cold = o.n - n_ign;
  }

  std::vector<State> y0;
  std::vector<double> P;
  std::vector<std::int32_t> kind;
  for (int s = 0; s < n_cold; ++s) {
    const double p = log_uniform(rng, 1. * P_atm, 20. * P_atm);
    y0.push_back(fresh_mixture(w0, o.fuel, uniform(rng, 0.5, 2.), uniform(rng, 300., 800.)));
    P.push_back(p);
    kind.push_back(kind_cold);
  }

  if (n_ign + n_burn > 0) {
    // Trajectories: 8 ignition or 16 burning states each; capped, with states
    // reused beyond the pool. Each trajectory draws from its own seed, so the
    // result does not depend on the number of threads.
    const int m = std::min(o.max_trajectories, std::max((n_ign + 7) / 8, (n_burn + 15) / 16));
    std::vector<Trajectory> tr(m);
    const std::uint64_t base = rng();
    parallel_for(workers, m, [&](Worker& w, int i) {
      std::mt19937_64 r(base + i);
      for (int attempt = 0; attempt < 20; ++attempt) {
        const double phi = uniform(r, 0.6, 1.6), T0 = uniform(r, 1100., 1500.);
        const double p = log_uniform(r, 1. * P_atm, 20. * P_atm);
        if (ignition_trajectory(w, o.fuel, phi, T0, p, o.dt, tr[i]))
          return;
      }
      throw std::runtime_error("no mixture ignited within 1 s in 20 attempts");
    });
    double tau_min = 1e300, tau_max = 0.;
    for (const Trajectory& t : tr) {
      tau_min = std::min(tau_min, t.tau);
      tau_max = std::max(tau_max, t.tau);
    }
    std::printf("make_reference: %d ignition trajectories, tau %.3g .. %.3g s\n", m, tau_min,
                tau_max);

    auto draw = [&](int count, bool ignition, std::int32_t k) {
      std::vector<std::pair<int, int>> pool;  // (trajectory, state)
      for (int i = 0; i < m; ++i)
        for (std::size_t j = 0; j < (ignition ? tr[i].ignition : tr[i].burning).size(); ++j)
          pool.emplace_back(i, static_cast<int>(j));
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int c = 0; c < count; ++c) {
        const auto [i, j] = pool[c % pool.size()];
        y0.push_back(ignition ? tr[i].ignition[j] : tr[i].burning[j]);
        P.push_back(tr[i].P);
        kind.push_back(k);
      }
    };
    draw(n_ign, true, kind_ignition);
    draw(n_burn, false, kind_burning);
  }

  // Shuffle (matters for mixed: igniting states scattered through the batch).
  std::vector<int> order(o.n);
  for (int s = 0; s < o.n; ++s)
    order[s] = s;
  std::shuffle(order.begin(), order.end(), rng);
  for (int s = 0; s < o.n; ++s) {
    const int src = order[s];
    std::copy(y0[src].begin(), y0[src].end(), &d.y0[s * d.nv()]);
    d.P[s] = P[src];
    d.kind[s] = kind[src];
    frozen_properties(w0, &d.y0[s * d.nv()], d.P[s], d.rho[s], d.cp[s]);
  }
}

std::string mechanism_label(const std::string& folder) {
  boost::filesystem::path p = boost::filesystem::absolute(folder).lexically_normal();
  if (p.filename() == "." || p.filename().empty())
    p = p.parent_path();
  if (p.filename() == "kinetics-compiled" || p.filename() == "kinetics")
    p = p.parent_path();
  return p.filename().string();
}

// A file of gas cells in the format of the sandbox's export.py (header of
// this file): the .cells and .end files of a dump. Rows are x, y, w, T,
// Y[nsp], with the file's species in its own order.
struct CellFile {
  std::vector<std::string> species;
  std::vector<double> rows;  // [ncells * (4 + nsp)]
  int n = 0;
  std::size_t width() const { return 4 + species.size(); }
};

CellFile read_cell_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  std::int64_t ncells = 0;
  std::int32_t nsp = 0;
  f.read(reinterpret_cast<char*>(&ncells), sizeof ncells);
  f.read(reinterpret_cast<char*>(&nsp), sizeof nsp);
  if (!f || ncells <= 0 || nsp <= 0 || ncells > std::numeric_limits<int>::max())
    throw std::runtime_error(path + ": bad header");
  CellFile c;
  c.n = static_cast<int>(ncells);
  c.species.resize(nsp);
  for (std::string& name : c.species) {
    char buf[33] = {0};
    f.read(buf, 32);
    if (!f)
      throw std::runtime_error(path + ": file ends in the species names");
    name = buf;
  }
  c.rows.resize(c.n * c.width());
  f.read(reinterpret_cast<char*>(c.rows.data()),
         static_cast<std::streamsize>(c.rows.size() * sizeof(double)));
  if (!f)
    throw std::runtime_error(path + ": file ends before the cells do");
  if (f.peek() != std::char_traits<char>::eof())
    throw std::runtime_error(path + ": extra bytes after the cells");
  return c;
}

// The index in the mechanism of each species of a cell file. A species of the
// mechanism that the file lacks stays 0 in the states.
std::vector<int> species_map(const CellFile& c, Worker& w0, const std::string& path) {
  std::vector<int> map(c.species.size());
  for (std::size_t k = 0; k < c.species.size(); ++k) {
    const int j = w0.thermo->IndexOfSpeciesWithoutError(c.species[k]);  // 1-based, 0 if absent
    if (j <= 0)
      throw std::runtime_error(path + ": species '" + c.species[k] + "' is not in the mechanism");
    map[k] = j - 1;
  }
  return map;
}

// The default .meta and .end files of a .cells file: <name>.meta and
// <name>.end if they exist. "none" turns one off.
std::string companion(const std::string& cells, const std::string& opt, const char* ext) {
  if (opt == "none")
    return "";
  if (opt != "auto")
    return opt;
  const std::string suffix = ".cells";
  if (cells.size() <= suffix.size() || cells.compare(cells.size() - suffix.size(), suffix.size(), suffix) != 0)
    return "";
  const std::string p = cells.substr(0, cells.size() - suffix.size()) + ext;
  return boost::filesystem::exists(p) ? p : "";
}

// The initial states of --cells: the gas cells of a Basilisk snapshot or
// dump (format in the header of this file), with P and the gate flag from
// the .meta file when there is one. Returns the run's end states in the
// layout of y1 (raw, Y_k < 0 kept) when there is a .end file, else empty.
std::vector<double> read_cells(const Options& o, Worker& w0, BatchDataset& d) {
  const CellFile c = read_cell_file(o.cells);
  const std::vector<int> map = species_map(c, w0, o.cells);
  const int ns = w0.thermo->NumberOfSpecies();
  const std::size_t nsp = c.species.size(), wdt = c.width();

  const std::string meta_path = companion(o.cells, o.meta, ".meta");
  std::vector<double> meta;
  if (!meta_path.empty()) {
    if (o.P_given)
      throw std::runtime_error("--P and a .meta file (" + meta_path
                               + ") both give P: pass --meta none to use --P");
    std::ifstream f(meta_path, std::ios::binary);
    meta.resize(4 * static_cast<std::size_t>(c.n));
    f.read(reinterpret_cast<char*>(meta.data()),
           static_cast<std::streamsize>(meta.size() * sizeof(double)));
    if (!f || f.peek() != std::char_traits<char>::eof())
      throw std::runtime_error(meta_path + ": not 4 doubles for each of the "
                               + std::to_string(c.n) + " cells");
  }

  d.resize(c.n, ns);
  d.species = w0.thermo->NamesOfSpecies();
  for (int s = 0; s < d.n; ++s) {
    const double* row = &c.rows[s * wdt];
    double* y = &d.y0[s * d.nv()];
    // Y_k < 0 after the transport of the run (25 of 8195 cells, down to -3e-4,
    // in the Fatehi snapshot at 15.2 s) to 0: the sandbox's reactor clamps
    // them in its right-hand side, and the constrained reference needs Y >= 0.
    for (std::size_t k = 0; k < nsp; ++k)
      y[map[k]] = std::max(row[4 + k], 0.);
    y[ns] = row[3];
    if (meta.empty()) {
      d.P[s] = o.P;
      d.kind[s] = kind_unknown;
    } else {
      d.P[s] = meta[4 * s];
      d.kind[s] = meta[4 * s + 1] > 0.5 ? kind_gated : kind_unknown;
      if (!(d.P[s] > 0.))
        throw std::runtime_error(meta_path + ": cell " + std::to_string(s) + " has P <= 0");
    }
    frozen_properties(w0, y, d.P[s], d.rho[s], d.cp[s]);
  }

  const std::string end_path = companion(o.cells, o.end, ".end");
  std::vector<double> y_run;
  if (!end_path.empty()) {
    const CellFile e = read_cell_file(end_path);
    if (e.n != c.n || e.species != c.species)
      throw std::runtime_error(end_path + ": not the cells and species of " + o.cells);
    y_run.assign(d.y1.size(), 0.);
    for (int s = 0; s < d.n; ++s) {
      const double* row = &e.rows[s * wdt];
      const double* row0 = &c.rows[s * wdt];
      if (row[0] != row0[0] || row[1] != row0[1] || row[2] != row0[2])
        throw std::runtime_error(end_path + ": cell " + std::to_string(s)
                                 + " is not at the place of the same cell of " + o.cells);
      double* y = &y_run[s * d.nv()];
      for (std::size_t k = 0; k < nsp; ++k)
        y[map[k]] = row[4 + k];
      y[ns] = row[3];
    }
  }

  std::printf("make_reference: %d cells of %s; P %s; end states %s\n", d.n, o.cells.c_str(),
              meta.empty() ? ("--P " + std::to_string(o.P) + " Pa for every cell").c_str()
                           : ("per cell from " + meta_path).c_str(),
              end_path.empty() ? "none" : end_path.c_str());
  if (!meta.empty()) {
    double pmin = d.P[0], pmax = d.P[0];
    for (double p : d.P)
      pmin = std::min(pmin, p), pmax = std::max(pmax, p);
    const long gated = std::count(d.kind.begin(), d.kind.end(), kind_gated);
    std::printf("  P %.6g to %.6g Pa, %ld cells skipped by the run's gate (kind gated)\n", pmin,
                pmax, gated);
  }
  return y_run;
}

double median(std::vector<double> v) {
  if (v.empty())
    return 0.;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) {
    std::fprintf(stderr,
                 "usage: %s <kinetics-folder> <cold|ignition|burning|mixed|sweep> <out-file> [options]\n"
                 "       %s <kinetics-folder> --from <dataset> <out-file> [options]\n"
                 "       %s <kinetics-folder> --cells <cells.bin> <out-file> --dt S [options]\n"
                 "options: --n N --dt S --rtol R --atol-Y A --atol-T A --fuel NAME --seed S\n"
                 "         --P PA --threads T --max-trajectories M --properties frozen|variable\n"
                 "         --radiation T_env|off\n"
                 "         (docs/reference.md)\n",
                 argv[0], argv[0], argv[0]);
    return 2;
  }
#ifndef _OPENMP
  o.threads = 1;
#endif
  try {
    boost::filesystem::path folder = o.folder;
    OpenSMOKE::CheckKineticsFolder(folder);
    std::vector<Worker> workers(o.threads);
    {
      boost::property_tree::ptree ptree;  // large for big mechanisms: freed after setup
      boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
      for (Worker& w : workers) {
        w.thermo.reset(new OpenSMOKE::ThermodynamicsMap_CHEMKIN(ptree, false));
        w.kin.reset(new OpenSMOKE::KineticsMap_CHEMKIN(*w.thermo, ptree, false));
        if (o.radiation_T_env > 0.)
          w.rad.reset(new CpuRadiation(ptree, o.radiation_T_env));
        w.integ.reset(new CpuIntegrator(*w.thermo, *w.kin, o.tol, !o.unconstrained, o.variable,
                                        w.rad.get()));
        w.sample.reset(new CpuIntegrator(*w.thermo, *w.kin, sampling_tol));
      }
    }
    OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo = *workers[0].thermo;
    const int ns = thermo.NumberOfSpecies();

    BatchDataset d;
    std::vector<double> y_run;  // --cells: the run's end states, if dumped
    const auto t0 = std::chrono::steady_clock::now();
    if (!o.from.empty()) {
      d = read_dataset(o.from);
      if (d.ns != ns || d.species != thermo.NamesOfSpecies())
        throw std::runtime_error(o.from + ": species differ from the mechanism's");
      if (o.shuffle) {  // e.g. snapshot cells, which come in the grid's order
        std::vector<int> order(d.n);
        for (int s = 0; s < d.n; ++s)
          order[s] = s;
        std::mt19937_64 rng(o.seed);
        std::shuffle(order.begin(), order.end(), rng);
        const BatchDataset src = d;
        const std::size_t nv = d.nv();
        for (int s = 0; s < d.n; ++s) {
          const int f = order[s];
          d.kind[s] = src.kind[f];
          d.steps[s] = src.steps[f];
          d.P[s] = src.P[f];
          d.rho[s] = src.rho[f];
          d.cp[s] = src.cp[f];
          std::copy(&src.y0[f * nv], &src.y0[f * nv] + nv, &d.y0[s * nv]);
          std::copy(&src.y1[f * nv], &src.y1[f * nv] + nv, &d.y1[s * nv]);
        }
      }
      if (o.n_given) {
        if (o.n > d.n)
          throw std::runtime_error("--n " + std::to_string(o.n) + " above the " + std::to_string(d.n)
                                   + " states of " + o.from);
        d = first_states(d, o.n);
      }
      d.integrator.clear();
    } else if (!o.cells.empty()) {
      y_run = read_cells(o, workers[0], d);
      d.mechanism = mechanism_label(o.folder);
      d.batch = "snapshot";
      d.dt = o.dt;
      std::printf("make_reference: %s, ns = %d, %d states, dt = %g s, %d threads\n",
                  d.mechanism.c_str(), ns, d.n, d.dt, o.threads);
      if (!o.run_out.empty() && y_run.empty())
        throw std::runtime_error("--run-out needs the run's end states (a .end file)");
    } else {
      if (o.fuel.empty())
        o.fuel = thermo.IndexOfSpeciesWithoutError("CH4") > 0 ? "CH4" : "H2";
      d.resize(o.n, ns);
      d.species = thermo.NamesOfSpecies();
      d.mechanism = mechanism_label(o.folder);
      d.batch = o.batch;
      d.dt = o.dt;
      std::printf(
          "make_reference: %s, ns = %d, batch %s, %d states, dt = %g s, fuel %s, "
          "%d threads\n",
          d.mechanism.c_str(), ns, d.batch.c_str(), d.n, d.dt, o.fuel.c_str(), o.threads);
      build_batch(o, workers, d);
    }
    const auto t1 = std::chrono::steady_clock::now();

    // Reference integration, one state per task.
    d.tol = o.tol;
    d.variable_properties = o.variable;
    d.radiation_T_env = o.radiation_T_env;
    d.integrator = std::string("CVODE " SUNDIALS_VERSION " BDF, dense DQ Jacobian, serial CPU")
                   + (o.unconstrained ? "" : ", Y >= 0 constraint")
                   + (o.variable ? ", variable rho and cp" : "")
                   + (o.radiation_T_env > 0. ? ", radiation" : "");
    const std::size_t nv = d.nv();
    std::vector<double> rhs_evals(d.n);
    parallel_for(workers, d.n, [&](Worker& w, int s) {
      const IntegrationStats st =
          w.integ->integrate(&d.y0[s * nv], d.P[s], d.rho[s], d.cp[s], d.dt, &d.y1[s * nv]);
      d.steps[s] = st.steps;
      rhs_evals[s] = static_cast<double>(st.rhs_evals);
    });
    const auto t2 = std::chrono::steady_clock::now();

    // Checks: finite end states, and element conservation. The ODE conserves
    // every element exactly (sum_k a_ke wdot_k = 0 for any state, clamped or
    // not), so a drift beyond the integrator's error means a bug. Element e
    // in kmol/kg: z_e = sum_k a_ke Y_k / MW_k. The drift of each element is
    // relative to all the atoms of the state, sum_e z_e: an element that is
    // absent (carbon in an H2/air state of the H2/CO mechanism) sits at
    // atol_Y noise, which is no drift.
    const Eigen::MatrixXd& a = thermo.atomic_composition();  // [ns x elements]
    const int ne = static_cast<int>(a.cols());
    double worst_z = 0.;
    int bad = 0;
    for (int s = 0; s < d.n; ++s) {
      const double* y0 = &d.y0[s * nv];
      const double* y1 = &d.y1[s * nv];
      for (std::size_t k = 0; k < nv; ++k)
        bad += !std::isfinite(y1[k]);
      double atoms = 0., drift = 0.;
      for (int e = 0; e < ne; ++e) {
        double z0 = 0., z1 = 0.;
        for (int k = 0; k < ns; ++k) {
          z0 += a(k, e) * y0[k] / thermo.MW(k);
          z1 += a(k, e) * y1[k] / thermo.MW(k);
        }
        atoms += std::abs(z0);
        drift = std::max(drift, std::abs(z1 - z0));
      }
      worst_z = std::max(worst_z, drift / atoms);
    }

    std::printf("make_reference: batch %.3f s, integration %.3f s (%d threads)\n",
                std::chrono::duration<double>(t1 - t0).count(),
                std::chrono::duration<double>(t2 - t1).count(), o.threads);
    std::printf("  %-9s %6s %10s %10s %10s %12s %12s\n", "kind", "states", "T0 med", "dT med",
                "dT max", "steps med", "steps max");
    for (int kind : all_state_kinds) {
      std::vector<double> T0, dT, st, nfe;
      for (int s = 0; s < d.n; ++s) {
        if (d.kind[s] != kind)
          continue;
        T0.push_back(d.y0[s * nv + ns]);
        dT.push_back(d.y1[s * nv + ns] - d.y0[s * nv + ns]);
        st.push_back(static_cast<double>(d.steps[s]));
        nfe.push_back(rhs_evals[s]);
      }
      if (T0.empty())
        continue;
      std::printf("  %-9s %6zu %10.1f %10.3g %10.3g %12.0f %12.0f\n", kind_name(kind), T0.size(),
                  median(T0), median(dT), *std::max_element(dT.begin(), dT.end()), median(st),
                  *std::max_element(st.begin(), st.end()));
    }
    std::printf("make_reference: element drift max %.1e (relative), %d non-finite values\n",
                worst_z, bad);

    write_dataset(o.out, d);
    std::printf("make_reference: wrote %s\n", o.out.c_str());

    // --cells with the run's end states: this replay against the run, the run
    // as the reference, in units of this replay's tolerances. Not a pass or
    // fail: the physics differ (docs/reference.md, "Cells of a Basilisk run").
    if (!y_run.empty()) {
      BatchDataset r = d;
      r.y1 = y_run;
      std::fill(r.steps.begin(), r.steps.end(), 0);
      r.integrator = "Basilisk run (CHEMISTRY_DUMP .end: OpenSMOKE++ solve, or the explicit "
                     "step of the frozen-cell gate)";
      int diverged = 0;
      for (int s = 0; s < r.n; ++s)
        diverged += !std::all_of(&r.y1[s * nv], &r.y1[(s + 1) * nv],
                                 [](double v) { return std::isfinite(v); });
      std::printf("make_reference: this replay against the run's end states (%d cells where "
                  "the run's solve diverged)\n",
                  diverged);
      print_comparison(r, d.y1, o.tol);
      if (!o.run_out.empty()) {
        write_dataset(o.run_out, r);
        std::printf("make_reference: wrote the run's end states to %s\n", o.run_out.c_str());
      }
    }

    // A drift beyond the integrator's error means a bug. At loose tolerances
    // CVODE's Newton iterations stop at about rtol, and the drift follows
    // (9e-8 at rtol 1e-7 on the chain2 batch of make_analytic).
    const double drift_tol = std::max(1e-10, 10. * d.tol.rtol);
    if (bad > 0 || !(worst_z <= drift_tol)) {
      std::fprintf(stderr,
                   "make_reference: FAILED (element drift above %.0e or non-finite "
                   "values)\n",
                   drift_tol);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "make_reference: %s\n", e.what());
    return 1;
  }
  return 0;
}
