// cusmoke_batchreactor (M3.9): a parametric sweep of constant-pressure batch
// reactors on the GPU, from an OpenSMOKE++ BatchReactor input file, with the
// ignition delay times and final states written in OpenSMOKE++'s formats.
// docs/batchreactor.md.
//
//   cusmoke_batchreactor --input input.dic [options]
//
// The input is OpenSMOKE++'s (Dictionary BatchReactor; the same file runs
// OpenSMOKEpp_BatchReactor.sh), restricted to:
//   @KineticsFolder       a preprocessed mechanism (kinetics.xml)
//   @Type                 NonIsothermal-ConstantPressure only
//   @InitialStatus        T, P and composition (OpenSMOKE++'s gas status)
//   @EndTime, @StartTime
//   @OdeParameters        @RelativeTolerance and @AbsoluteTolerance are used
//   @ParametricAnalysis   @Type temperature, pressure or temperature-pressure
//   @IgnitionDelayTimes   OpenSMOKE++'s analyzer, the same criteria
//   @Options              @OutputFolder, @OutputSpecies
//   @Volume               V0 of the output files (default 1 m3)
// and two keywords of its own, which OpenSMOKE++ does not know:
//   @EquivalenceRatios    a list of phi: the sweep is repeated for each, with
//                         the fuel and oxidizer of @InitialStatus (which then
//                         needs @EquivalenceRatio)
//   @Pressures            values then units (Pa, bar, atm), e.g. 1 10 40 atm:
//                         the sweep is repeated at each pressure
// The cases are numbered phi first, then pressure, then the parametric points.
// (@ParametricAnalysis temperature-pressure with @Combinations needs lists of
// the same length; @Pressures does not.)
//
// How it integrates. Every case advances through output intervals of its own
// length; each interval is one call of option C (rosw_batch, src/RoswBatch.h)
// for every case still running, with rho and cp of the case's state at the
// start of the interval, frozen over it (as make_reference's ignition
// trajectories and a CFD chemistry step). rosw_batch takes one dt for the
// batch, so each case's own length w enters through its frozen density: the
// RHS is MW_k wdot_k / rho and Q / (rho cp), and wdot uses the ideal-gas
// concentrations, not rho, so rho / w integrates the case over w with
// dt = 1. The interval lengths adapt to the temperature: at most --dT-max K
// per interval (an interval that rose more than twice that is redone
// shorter), growing by at most 1.5x, from --dt-first to --dt-max (fractions of
// the span). After each interval the state goes to OpenSMOKE++'s
// IgnitionDelayTimes_Analyzer, as OpenSMOKE++'s BatchReactor does after each of
// its solver's steps. Refreshing rho and cp per interval is a first-order
// splitting of the constant-pressure reactor; --dT-max sets its error (the
// convergence study is in docs/batchreactor.md). With --properties variable
// rho and cp are those of the state at every RHS call (the exact
// constant-pressure reactor, the sandbox's VARPROP): no splitting, and
// --dT-max only sets how often the analyzer and the profiles see the state.
// rho / w cannot carry w when rho is not an input, so there the GPU engine
// gives each case its own interval (rosw_batch's dt_per_state).
//
// Options:
//   --input FILE        the input dictionary file (required)
//   --dictionary NAME   the main dictionary (default BatchReactor)
//   --output DIR        output folder (default: @Options @OutputFolder, else Output)
//   --engine E          gpu (option C, default), twin (the CPU Rosenbrock-W of
//                       tests/rosw_method.h on the same intervals), or both:
//                       gpu writes the files, and the ignition delays of the
//                       two must agree within --tol (relative), else exit 1
//   --tol X             default 1e-3
//   --dT-max K          default 5
//   --dt-first F        first interval, fraction of the span (default 1e-6)
//   --dt-max F          longest interval, fraction of the span (default 0.01)
//   --profiles 1        also write Case<k>/Output.out (t, T, P, V, rho, MW, x)
//   --atol-T X          absolute tolerance on T (default: @AbsoluteTolerance)
//   --jacobian-age A    option C's Jacobian reuse (default 20)
//   --lanes L           option C's lanes per state (default 0: auto)
//   --threads N         host threads (properties, the twin; default 1)
//   --properties P      frozen (default: per interval, as above) or variable
//                       (per RHS call)
//
// Exit status: 0, or 1 if a case failed or --engine both disagreed.
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "RoswBatch.h"
#include "ThermoView.cuh"
#include "rosw_twin.h"  // the only OpenSMOKE++ include in this executable, with the next three
#include "idealreactors/batch/BatchReactor_Options.h"
#include "idealreactors/utilities/Utilities"
#include "math/external-ode-solvers/ODE_Parameters.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// The keywords of the main dictionary this tool reads: OpenSMOKE++'s
// BatchReactor grammar (OpenSMOKEppSolvers src/batchreactor/Grammar_BatchReactor.h),
// restricted, plus @EquivalenceRatios and @Pressures.
class Grammar_cuSMOKE_BatchReactor : public OpenSMOKE::OpenSMOKE_DictionaryGrammar {
protected:
  void DefineRules() override {
    using OpenSMOKE::OpenSMOKE_DictionaryKeyWord;
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@KineticsFolder", OpenSMOKE::SINGLE_PATH,
                                           "Folder of the preprocessed mechanism (kinetics.xml)", true));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@Type", OpenSMOKE::SINGLE_STRING,
                                           "Batch reactor type: NonIsothermal-ConstantPressure", true));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@InitialStatus", OpenSMOKE::SINGLE_DICTIONARY,
                                           "Initial temperature, pressure and composition", true));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@EndTime", OpenSMOKE::SINGLE_MEASURE, "End time", true));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@StartTime", OpenSMOKE::SINGLE_MEASURE,
                                           "Start time (default 0)", false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@Volume", OpenSMOKE::SINGLE_MEASURE,
                                           "Initial volume (default 1 m3)", false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@OdeParameters", OpenSMOKE::SINGLE_DICTIONARY,
                                           "Tolerances (@RelativeTolerance, @AbsoluteTolerance)", false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@ParametricAnalysis", OpenSMOKE::SINGLE_DICTIONARY,
                                           "Parametric analysis: temperature, pressure, temperature-pressure",
                                           false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@IgnitionDelayTimes", OpenSMOKE::SINGLE_DICTIONARY,
                                           "Ignition delay time criteria", false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@Options", OpenSMOKE::SINGLE_DICTIONARY,
                                           "Output options (@OutputFolder, @OutputSpecies)", false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@Pressures", OpenSMOKE::VECTOR_STRING,
                                           "cuSMOKE: the sweep repeated for each pressure (1 10 atm)",
                                           false));
    AddKeyWord(OpenSMOKE_DictionaryKeyWord("@EquivalenceRatios", OpenSMOKE::VECTOR_DOUBLE,
                                           "cuSMOKE: the sweep repeated for each equivalence ratio", false));
  }
};

double time_in_s(OpenSMOKE::OpenSMOKE_Dictionary& d, const std::string& key) {
  double v;
  std::string u;
  d.ReadMeasure(key, v, u);
  if (u == "s")
    return v;
  if (u == "ms")
    return v / 1000.;
  if (u == "min")
    return v * 60.;
  if (u == "h")
    return v * 3600.;
  throw std::runtime_error(key + ": unknown time units " + u);
}

// Fuel and oxidizer mole fractions of a gas status dictionary that has
// @EquivalenceRatio (Grammar_GasStatus.h, GetGasStatusFromDictionary: the
// same keywords; the grammar is already set by that call).
void fuel_and_oxidizer(OpenSMOKE::OpenSMOKE_Dictionary& d,
                       OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                       std::vector<std::string>& fuel, std::vector<double>& xf,
                       std::vector<std::string>& ox, std::vector<double>& xo) {
  auto moles_of_masses = [&](const std::vector<std::string>& names, std::vector<double>& v) {
    const int ns = static_cast<int>(thermo.NumberOfSpecies());
    std::vector<double> w(ns, 0.), x(ns);
    for (std::size_t i = 0; i < names.size(); ++i)
      w[thermo.IndexOfSpecies(names[i]) - 1] = v[i];
    const double sum = std::accumulate(w.begin(), w.end(), 0.);
    for (double& e : w)
      e /= sum;
    double MW;
    thermo.MoleFractions_From_MassFractions(x.data(), MW, w.data());
    for (std::size_t i = 0; i < names.size(); ++i)
      v[i] = x[thermo.IndexOfSpecies(names[i]) - 1];
  };
  if (!d.CheckOption("@EquivalenceRatio"))
    throw std::runtime_error("@EquivalenceRatios needs @EquivalenceRatio in @InitialStatus");
  if (d.CheckOption("@FuelMoleFractions"))
    d.ReadOption("@FuelMoleFractions", fuel, xf);
  else if (d.CheckOption("@FuelMoles"))
    d.ReadOption("@FuelMoles", fuel, xf);
  else if (d.CheckOption("@FuelMassFractions")) {
    d.ReadOption("@FuelMassFractions", fuel, xf);
    moles_of_masses(fuel, xf);
  } else if (d.CheckOption("@FuelMasses")) {
    d.ReadOption("@FuelMasses", fuel, xf);
    moles_of_masses(fuel, xf);
  } else
    throw std::runtime_error("@EquivalenceRatio without a fuel composition");
  if (d.CheckOption("@OxidizerMoleFractions"))
    d.ReadOption("@OxidizerMoleFractions", ox, xo);
  else if (d.CheckOption("@OxidizerMoles"))
    d.ReadOption("@OxidizerMoles", ox, xo);
  else if (d.CheckOption("@OxidizerMassFractions")) {
    d.ReadOption("@OxidizerMassFractions", ox, xo);
    moles_of_masses(ox, xo);
  } else if (d.CheckOption("@OxidizerMasses")) {
    d.ReadOption("@OxidizerMasses", ox, xo);
    moles_of_masses(ox, xo);
  } else {
    ox = {"O2", "N2"};
    xo = {0.21, 0.79};
  }
  for (std::vector<double>* v : {&xf, &xo}) {
    const double sum = std::accumulate(v->begin(), v->end(), 0.);
    for (double& e : *v)
      e /= sum;
  }
}

// One reactor of the sweep.
struct Case {
  double phi = 0., T0 = 0., P = 0., rho0 = 0.;
  std::vector<double> y;  // (Y_1 .. Y_ns, T)
  double t = 0., dt = 0.;
  bool done = false, failed = false;
  std::string why;
  long intervals = 0, redone = 0, steps = 0, rejected = 0;
  std::unique_ptr<OpenSMOKE::IgnitionDelayTimes_Analyzer> idt;
  std::unique_ptr<OpenSMOKE::OutputFileColumns> profile;
};

// One call of an engine: the listed cases advanced over their own dt.
struct Advanced {
  std::vector<int> ok, steps, rejected;
  std::vector<std::string> why;
};

// Option C on the GPU: every case over dt = 1 with rho / w (the header), or,
// with variable rho and cp, over its own w (dt_per_state).
class GpuEngine {
public:
  GpuEngine(const RoswTwin& twin, const RoswBatchOptions& o)
      : mech_(twin.mechanism_tables()),
        thermo_(twin.thermo_tables()),
        sched_(twin.linear_algebra().lu),
        pattern_(twin.linear_algebra().pattern),
        o_(o) {}

  void advance(int n, double* y, const double* P, const double* rho, const double* cp,
               const double* w, Advanced& a) {
    const auto t0 = std::chrono::steady_clock::now();
    RoswBatchStats st;
    if (o_.variable_properties) {  // rho and cp unused: the RHS evaluates its own
      st = rosw_batch(mech_.view(), thermo_.view(), pattern_, sched_.view(), n, 1., y, P, rho, cp,
                      o_, w);
    } else {
      std::vector<double> rho_w(n);
      for (int i = 0; i < n; ++i)
        rho_w[i] = rho[i] / w[i];
      st = rosw_batch(mech_.view(), thermo_.view(), pattern_, sched_.view(), n, 1., y, P,
                      rho_w.data(), cp, o_);
    }
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++calls;
    a.ok.assign(n, 0);
    a.steps = st.steps;
    a.rejected = st.rejected;
    a.why.assign(n, "");
    for (int i = 0; i < n; ++i) {
      a.ok[i] = st.status[i] == rosw_success;
      if (!a.ok[i])
        a.why[i] = rosw_batch_status_name(st.status[i]);
    }
  }

  double seconds = 0.;
  long calls = 0;

private:
  const Mechanism mech_;
  const Thermo thermo_;
  const LuSchedule sched_;
  const SparsePattern& pattern_;
  RoswBatchOptions o_;
};

// The same intervals on the CPU twin of option C (rosw_integrate on a
// ReactorProblem, finite-difference J), over the physical w.
class TwinEngine {
public:
  TwinEngine(RoswTwin& twin, const RoswBatchOptions& o, int nv)
      : atol_(nv, o.atol_Y), variable_(o.variable_properties) {
    atol_[nv - 1] = o.atol_T;
    ro_.rtol = o.rtol;
    ro_.atol = atol_.data();
    ro_.max_steps = o.max_steps;
    ro_.jacobian_age = o.jacobian_age;
    for (int j = 0; j < twin.threads(); ++j)
      problems_.emplace_back(new ReactorProblem(twin.thermo(j), twin.kinetics(j),
                                                twin.linear_algebra(), RoswJacobian::FixedMW));
  }

  void advance(int n, double* y, const double* P, const double* rho, const double* cp,
               const double* w, Advanced& a) {
    const int nv = static_cast<int>(atol_.size());
    a.ok.assign(n, 0);
    a.steps.assign(n, 0);
    a.rejected.assign(n, 0);
    a.why.assign(n, "");
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(static_cast<int>(problems_.size())) schedule(dynamic, 1)
    for (int i = 0; i < n; ++i) {
      int j = 0;
#ifdef _OPENMP
      j = omp_get_thread_num();
#endif
      ReactorProblem& p = *problems_[j];
      p.set_state(P[i], rho[i], cp[i]);
      p.set_properties(variable_);
      const RoswStats st = rosw_integrate(p, 0., w[i], &y[static_cast<std::size_t>(i) * nv], ro_);
      a.ok[i] = st.status == RoswStatus::Success;
      a.steps[i] = static_cast<int>(st.steps);
      a.rejected[i] = static_cast<int>(st.rejected);
      if (!a.ok[i])
        a.why[i] = rosw_status_name(st.status);
    }
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++calls;
  }

  double seconds = 0.;
  long calls = 0;

private:
  std::vector<double> atol_;
  bool variable_;
  RoswOptions ro_;
  std::vector<std::unique_ptr<ReactorProblem>> problems_;
};

struct Options {
  std::string input, dictionary = "BatchReactor", output, engine = "gpu";
  double tol = 1e-3, dT_max = 5., dt_first = 1e-6, dt_max = 0.01, atol_T = -1.;
  bool profiles = false, variable = false;
  int jacobian_age = 20, lanes = 0, threads = 1;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc)
      throw std::invalid_argument("missing value after " + a);
    const std::string v = argv[++i];
    if (a == "--input")
      o.input = v;
    else if (a == "--dictionary")
      o.dictionary = v;
    else if (a == "--output")
      o.output = v;
    else if (a == "--engine")
      o.engine = v;
    else if (a == "--tol")
      o.tol = std::stod(v);
    else if (a == "--dT-max")
      o.dT_max = std::stod(v);
    else if (a == "--dt-first")
      o.dt_first = std::stod(v);
    else if (a == "--dt-max")
      o.dt_max = std::stod(v);
    else if (a == "--profiles")
      o.profiles = std::stoi(v) != 0;
    else if (a == "--atol-T")
      o.atol_T = std::stod(v);
    else if (a == "--jacobian-age")
      o.jacobian_age = std::stoi(v);
    else if (a == "--lanes")
      o.lanes = std::stoi(v);
    else if (a == "--threads")
      o.threads = std::stoi(v);
    else if (a == "--properties") {
      if (v != "frozen" && v != "variable")
        throw std::invalid_argument("--properties is frozen or variable");
      o.variable = v == "variable";
    } else
      throw std::invalid_argument("unknown option " + a);
  }
  if (o.input.empty())
    throw std::invalid_argument("--input is required");
  if (o.engine != "gpu" && o.engine != "twin" && o.engine != "both")
    throw std::invalid_argument("--engine is gpu, twin or both");
  if (!(o.dT_max > 0.) || !(o.dt_first > 0.) || !(o.dt_max >= o.dt_first) || o.dt_max > 1.)
    throw std::invalid_argument("need dT-max > 0 and 0 < dt-first <= dt-max <= 1");
  return o;
}

// rho and cp of y from its clamped, renormalized composition (make_reference's
// frozen_properties), and its mole fractions and molecular weight.
void properties(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo, const double* y, int ns, double P,
                double& rho, double& cp, double* x, double& MW) {
  std::vector<double> Y(y, y + ns);
  double sum = 0.;
  for (double& v : Y)
    sum += (v = std::max(v, 0.));
  for (double& v : Y)
    v /= sum;
  mixture_rho_cp(thermo, y[ns], P, Y.data(), rho, cp);
  thermo.MoleFractions_From_MassFractions(x, MW, Y.data());
}

// Every case from y0 to t_end. ana: the analyzer dictionary, or null.
template <class Engine>
void run(Engine& eng, RoswTwin& twin, std::vector<Case>& cases, double t_start, double t_end,
         const Options& o, double V0, OpenSMOKE::OpenSMOKE_Dictionary* ana,
         const std::vector<int>& out_species, const boost::filesystem::path& out_dir) {
  OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo0 = twin.thermo(0);
  const int ns = static_cast<int>(thermo0.NumberOfSpecies());
  const int nv = ns + 1;
  const double span = t_end - t_start;
  const double grow = 1.5, redo = 2.;
  std::vector<double> x(ns);
  for (std::size_t k = 0; k < cases.size(); ++k) {
    Case& c = cases[k];
    c.t = t_start;
    c.dt = o.dt_first * span;
    if (ana) {
      c.idt.reset(new OpenSMOKE::IgnitionDelayTimes_Analyzer());
      c.idt->SetupFromDictionary(*ana, thermo0);
    }
    double rho, cp, MW;
    properties(thermo0, c.y.data(), ns, c.P, rho, cp, x.data(), MW);
    c.rho0 = rho;
    if (c.idt)
      c.idt->Analyze(c.t, c.y[ns], c.P, x.data());
    if (o.profiles) {
      const boost::filesystem::path dir = out_dir / ("Case" + std::to_string(k));
      boost::filesystem::create_directories(dir);
      c.profile.reset(new OpenSMOKE::OutputFileColumns());
      c.profile->Open(dir / "Output.out");
      for (const char* h : {"time[s]", "T[K]", "P[Pa]", "V[m3]", "rho[kg/m3]", "MW[kg/kmol]"})
        c.profile->AddColumn(h, 14);
      for (int k2 : out_species)
        c.profile->AddColumn(thermo0.NamesOfSpecies()[k2] + "_x", 14);
      c.profile->Complete();
    }
  }
  auto write_profile = [&](Case& c, double rho, double MW, const double* xs) {
    if (!c.profile)
      return;
    OpenSMOKE::OutputFileColumns& f = *c.profile;
    f << c.t;
    f << c.y[ns];
    f << c.P;
    f << V0 * c.rho0 / rho;
    f << rho;
    f << MW;
    for (int k2 : out_species)
      f << xs[k2];
    f.NewRow();
  };
  for (Case& c : cases) {
    if (!c.profile)
      continue;
    double rho, cp, MW;
    properties(thermo0, c.y.data(), ns, c.P, rho, cp, x.data(), MW);
    write_profile(c, rho, MW, x.data());
  }

  const long max_rounds = 1000000;
  for (long round = 0; round < max_rounds; ++round) {
    std::vector<int> act;
    for (std::size_t k = 0; k < cases.size(); ++k)
      if (!cases[k].done)
        act.push_back(static_cast<int>(k));
    const int n = static_cast<int>(act.size());
    if (n == 0)
      return;
    std::vector<double> y(static_cast<std::size_t>(n) * nv), P(n), rho(n), cp(n), w(n);
    const int threads = twin.threads();
    (void)threads;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < n; ++i) {
      int j = 0;
#ifdef _OPENMP
      j = omp_get_thread_num();
#endif
      Case& c = cases[act[i]];
      std::copy(c.y.begin(), c.y.end(), &y[static_cast<std::size_t>(i) * nv]);
      P[i] = c.P;
      std::vector<double> xs(ns);
      double MW;
      properties(twin.thermo(j), c.y.data(), ns, c.P, rho[i], cp[i], xs.data(), MW);
      c.dt = std::min(c.dt, t_end - c.t);
      w[i] = c.dt;
    }
    Advanced a;
    eng.advance(n, y.data(), P.data(), rho.data(), cp.data(), w.data(), a);
    for (int i = 0; i < n; ++i) {
      Case& c = cases[act[i]];
      const double* yi = &y[static_cast<std::size_t>(i) * nv];
      c.steps += a.steps[i];
      c.rejected += a.rejected[i];
      const double dT = std::abs(yi[ns] - c.y[ns]);
      const double floor = 1e-14 * span;
      if (!a.ok[i] || !(dT <= redo * o.dT_max)) {  // redo shorter (NaN included)
        if (c.dt <= floor) {
          c.done = c.failed = true;
          c.why = a.ok[i] ? "interval below 1e-14 of the span" : a.why[i];
          continue;
        }
        c.dt = std::max(floor, c.dt * (a.ok[i] ? std::max(0.1, 0.8 * o.dT_max / dT) : 0.25));
        ++c.redone;
        continue;
      }
      std::copy(yi, yi + nv, c.y.begin());
      c.t = (c.dt == t_end - c.t) ? t_end : c.t + c.dt;
      ++c.intervals;
      double r, cpi, MW;
      properties(thermo0, c.y.data(), ns, c.P, r, cpi, x.data(), MW);
      if (c.idt)
        c.idt->Analyze(c.t, c.y[ns], c.P, x.data());
      write_profile(c, r, MW, x.data());
      const double f = dT > 0. ? std::min(grow, std::max(0.2, 0.9 * o.dT_max / dT)) : grow;
      c.dt = std::min(c.dt * f, o.dt_max * span);
      if (c.t >= t_end)
        c.done = true;
    }
  }
  throw std::runtime_error("more than 1e6 rounds of intervals");
}

// The analyzer's ignition delays compared by --engine both: temperature slope
// and increase, species slope and max. Not the time of the largest T: at
// constant pressure T creeps up to equilibrium after ignition, so where its
// maximum falls is rounding noise, for OpenSMOKE++ too.
std::vector<std::pair<std::string, double>> delays(const OpenSMOKE::IgnitionDelayTimes_Analyzer& a,
                                                   const std::vector<std::string>& species) {
  std::vector<std::pair<std::string, double>> v{{"T(slope)", a.temperature_slope_tau()},
                                                {"T(increase)", a.temperature_increase_tau()}};
  for (std::size_t i = 0; i < a.species_slope_tau().size(); ++i)
    v.emplace_back(species[i] + "(slope)", a.species_slope_tau()[i]);
  for (std::size_t i = 0; i < a.species_max_tau().size(); ++i)
    v.emplace_back(species[i] + "(max)", a.species_max_tau()[i]);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse(argc, argv);

    OpenSMOKE::OpenSMOKE_DictionaryManager dicts;
    dicts.ReadDictionariesFromFile(o.input);
    OpenSMOKE::OpenSMOKE_Dictionary& main_dict = dicts(o.dictionary);
    Grammar_cuSMOKE_BatchReactor grammar;
    main_dict.SetGrammar(grammar);

    boost::filesystem::path kin;
    main_dict.ReadPath("@KineticsFolder", kin);
    std::string type;
    main_dict.ReadString("@Type", type);
    if (type != "NonIsothermal-ConstantPressure")
      throw std::runtime_error("@Type " + type + ": only NonIsothermal-ConstantPressure is supported");
    const double t_end = time_in_s(main_dict, "@EndTime");
    const double t_start = main_dict.CheckOption("@StartTime") ? time_in_s(main_dict, "@StartTime") : 0.;
    if (!(t_end > t_start))
      throw std::runtime_error("@EndTime must be after @StartTime");
    double V0 = 1.;
    if (main_dict.CheckOption("@Volume")) {
      std::string u;
      main_dict.ReadMeasure("@Volume", V0, u);
      if (u == "dm3" || u == "l")
        V0 /= 1e3;
      else if (u == "cm3")
        V0 /= 1e6;
      else if (u == "mm3")
        V0 /= 1e9;
      else if (u != "m3")
        throw std::runtime_error("@Volume: unknown units " + u);
    }

    std::printf("cusmoke_batchreactor: %s, mechanism %s, engine %s\n", o.input.c_str(),
                kin.string().c_str(), o.engine.c_str());
    RoswTwin twin(kin.string(), RoswJacobian::FixedMW, o.threads);
    OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo = twin.thermo(0);
    const int ns = static_cast<int>(thermo.NumberOfSpecies());

    // Initial status, and the fuel and oxidizer for @EquivalenceRatios.
    std::string status_name;
    main_dict.ReadDictionary("@InitialStatus", status_name);
    double T0, P0;
    OpenSMOKE::OpenSMOKEVectorDouble omega;
    OpenSMOKE::GetGasStatusFromDictionary(dicts(status_name), thermo, T0, P0, omega);
    std::vector<double> phis;
    std::vector<std::string> fuel, ox;
    std::vector<double> xf, xo;
    if (main_dict.CheckOption("@EquivalenceRatios")) {
      main_dict.ReadOption("@EquivalenceRatios", phis);
      fuel_and_oxidizer(dicts(status_name), thermo, fuel, xf, ox, xo);
    }
    auto composition = [&](double phi, std::vector<double>& Y) {
      Y.assign(ns, 0.);
      if (phis.empty()) {
        for (int k = 0; k < ns; ++k)
          Y[k] = omega[k + 1];
        return;
      }
      const std::vector<double> x = thermo.GetMoleFractionsFromEquivalenceRatio(phi, fuel, xf, ox, xo);
      double MW;
      thermo.MassFractions_From_MoleFractions(Y.data(), MW, x.data());
    };

    // Tolerances.
    OpenSMOKE::ODE_Parameters ode;
    if (main_dict.CheckOption("@OdeParameters")) {
      std::string name;
      main_dict.ReadDictionary("@OdeParameters", name);
      ode.SetupFromDictionary(dicts(name));
    }
    RoswBatchOptions ro;
    ro.rtol = ode.relative_tolerance();
    ro.atol_Y = ode.absolute_tolerance();
    ro.atol_T = o.atol_T > 0. ? o.atol_T : ode.absolute_tolerance();
    ro.jacobian_age = o.jacobian_age;
    ro.lanes_per_state = o.lanes;
    ro.variable_properties = o.variable;

    // Parametric analysis: (T0, P) per point.
    std::vector<std::pair<double, double>> points;
    if (main_dict.CheckOption("@ParametricAnalysis")) {
      std::string name;
      main_dict.ReadDictionary("@ParametricAnalysis", name);
      OpenSMOKE::ParametricAnalysis_Options pa;
      pa.SetupFromDictionary(dicts(name));
      using PA = OpenSMOKE::ParametricAnalysis_Options;
      for (int i = 0; i < pa.number_of_points(); ++i) {
        switch (pa.parameter_type()) {
          case PA::PARAMETER_TYPE_TEMPERATURE:
            points.emplace_back(pa.list_of_values()(i, 0), P0);
            break;
          case PA::PARAMETER_TYPE_PRESSURE:
            points.emplace_back(T0, pa.list_of_values()(i, 0));
            break;
          case PA::PARAMETER_TYPE_TEMPERATURE_PRESSURE:
            points.emplace_back(pa.list_of_values()(i, 0), pa.list_of_values()(i, 1));
            break;
          default:
            throw std::runtime_error(
                "@ParametricAnalysis: only temperature, pressure and temperature-pressure");
        }
      }
    } else
      points.emplace_back(T0, P0);
    // @Pressures: the points repeated at each pressure (cuSMOKE).
    if (main_dict.CheckOption("@Pressures")) {
      std::vector<std::string> v;
      main_dict.ReadOption("@Pressures", v);
      if (v.size() < 2)
        throw std::runtime_error("@Pressures: values then units, e.g. 1 10 40 atm");
      const std::string u = v.back();
      const double f = u == "Pa" ? 1. : u == "bar" ? 1e5 : u == "atm" ? 101325. : 0.;
      if (f == 0.)
        throw std::runtime_error("@Pressures: unknown units " + u);
      for (const auto& p : points)
        if (p.second != P0)
          throw std::runtime_error("@Pressures with a parametric analysis over pressure");
      std::vector<std::pair<double, double>> all;
      for (std::size_t i = 0; i + 1 < v.size(); ++i)
        for (const auto& p : points)
          all.emplace_back(p.first, std::stod(v[i]) * f);
      points = all;
    }

    // Output.
    OpenSMOKE::BatchReactor_Options bo;
    if (main_dict.CheckOption("@Options")) {
      std::string name;
      main_dict.ReadDictionary("@Options", name);
      bo.SetupFromDictionary(dicts(name));
    }
    const boost::filesystem::path out_dir = o.output.empty() ? bo.output_path() : o.output;
    boost::filesystem::create_directories(out_dir);
    std::vector<int> out_species;
    for (const std::string& s : bo.output_species())
      out_species.push_back(static_cast<int>(thermo.IndexOfSpecies(s)) - 1);
    if (out_species.empty()) {
      out_species.resize(ns);
      std::iota(out_species.begin(), out_species.end(), 0);
    }
    OpenSMOKE::OpenSMOKE_Dictionary* ana = nullptr;
    if (main_dict.CheckOption("@IgnitionDelayTimes")) {
      std::string name;
      main_dict.ReadDictionary("@IgnitionDelayTimes", name);
      ana = &dicts(name);
    }

    // The cases: phi outer, then pressure (@Pressures), then the parametric
    // points (Case<k> = k).
    auto make_cases = [&]() {
      std::vector<Case> cs;
      const std::vector<double> ph = phis.empty() ? std::vector<double>{0.} : phis;
      for (double phi : ph)
        for (const auto& p : points) {
          Case c;
          c.phi = phi;
          c.T0 = p.first;
          c.P = p.second;
          composition(phi, c.y);
          c.y.push_back(c.T0);
          cs.push_back(std::move(c));
        }
      return cs;
    };
    std::printf("  %zu cases (%zu phi x %zu (P, T0) points), %d species, t %g to %g s, rtol %g, atol_Y %g, "
                "atol_T %g, Jacobian age %d, dT-max %g K, %s rho and cp\n",
                phis.empty() ? points.size() : phis.size() * points.size(),
                phis.empty() ? std::size_t(1) : phis.size(), points.size(), ns, t_start, t_end,
                ro.rtol, ro.atol_Y, ro.atol_T, ro.jacobian_age, o.dT_max,
                o.variable ? "variable" : "frozen");

    std::vector<Case> cases;
    std::vector<Case> twin_cases;
    const auto w0 = std::chrono::steady_clock::now();
    if (o.engine == "gpu" || o.engine == "both") {
      cases = make_cases();
      GpuEngine eng(twin, ro);
      run(eng, twin, cases, t_start, t_end, o, V0, ana, out_species, out_dir);
      std::printf("  gpu: %ld calls of rosw_batch, %.3f s in them, %.3f s in all\n", eng.calls,
                  eng.seconds,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
    }
    if (o.engine == "twin" || o.engine == "both") {
      const auto w1 = std::chrono::steady_clock::now();
      twin_cases = make_cases();
      TwinEngine eng(twin, ro, ns + 1);
      // The twin writes the files only when it runs alone.
      run(eng, twin, twin_cases, t_start, t_end, o, V0, ana, out_species,
          o.engine == "twin" ? out_dir : out_dir / "twin");
      std::printf("  twin: %ld rounds, %.3f s in the integrator, %.3f s in all (%d threads)\n",
                  eng.calls, eng.seconds,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - w1).count(),
                  twin.threads());
      if (o.engine == "twin")
        cases = std::move(twin_cases);
    }

    // ParametricAnalysis.out, ParametricAnalysisIDT.out (OpenSMOKE++'s
    // columns) and cuSMOKE.out (phi and the integration's counters).
    std::vector<double> x(ns);
    OpenSMOKE::OutputFileColumns fpa, fidt, fcu;
    fpa.Open(out_dir / "ParametricAnalysis.out");
    const char* head[] = {"t[s]", "T0[K]", "P0[Pa]", "V0[m3]", "T[K]", "P[Pa]", "V[m3]", "rho[kg/m3]",
                          "MW[kg/kmol]"};
    for (const char* h : head)
      fpa.AddColumn(h, 12);
    for (int k : out_species)
      fpa.AddColumn(thermo.NamesOfSpecies()[k] + "_x", 12);
    for (int k : out_species)
      fpa.AddColumn(thermo.NamesOfSpecies()[k] + "_w", 12);
    fpa.Complete();
    if (ana) {
      fidt.Open(out_dir / "ParametricAnalysisIDT.out");
      for (const char* h : head)
        fidt.AddColumn(h, 12);
      cases[0].idt->PrintHeaderLine(fidt, 12);
      fidt.Complete();
    }
    fcu.Open(out_dir / "cuSMOKE.out");
    for (const char* h : {"case[-]", "phi[-]", "T0[K]", "P0[Pa]", "failed[-]", "intervals[-]",
                          "redone[-]", "steps[-]", "rejected[-]"})
      fcu.AddColumn(h, 12);
    fcu.Complete();
    int failed = 0;
    for (std::size_t k = 0; k < cases.size(); ++k) {
      Case& c = cases[k];
      if (c.failed) {
        ++failed;
        std::printf("  case %zu (phi %g, T0 %g K, P %g Pa) FAILED at t = %g s: %s\n", k, c.phi, c.T0,
                    c.P, c.t, c.why.c_str());
      }
      double rho, cp, MW;
      properties(thermo, c.y.data(), ns, c.P, rho, cp, x.data(), MW);
      std::vector<double> Y(c.y.begin(), c.y.begin() + ns);
      for (OpenSMOKE::OutputFileColumns* f : {&fpa, &fidt}) {
        if (f == &fidt && !ana)
          continue;
        *f << c.t;
        *f << c.T0;
        *f << c.P;
        *f << V0;
        *f << c.y[ns];
        *f << c.P;
        *f << V0 * c.rho0 / rho;
        *f << rho;
        *f << MW;
      }
      for (int s : out_species)
        fpa << x[s];
      for (int s : out_species)
        fpa << Y[s];
      fpa.NewRow();
      if (ana) {
        c.idt->Print(fidt);
        fidt.NewRow();
      }
      fcu << static_cast<double>(k);
      fcu << c.phi;
      fcu << c.T0;
      fcu << c.P;
      fcu << (c.failed ? 1. : 0.);
      fcu << static_cast<double>(c.intervals);
      fcu << static_cast<double>(c.redone);
      fcu << static_cast<double>(c.steps);
      fcu << static_cast<double>(c.rejected);
      fcu.NewRow();
    }
    fpa.Close();
    if (ana)
      fidt.Close();
    fcu.Close();
    long iv = 0, rd = 0, st = 0;
    for (const Case& c : cases) {
      iv += c.intervals;
      rd += c.redone;
      st += c.steps;
    }
    std::printf("  intervals %ld (+%ld redone), integrator steps %ld; %d failed; files in %s\n", iv,
                rd, st, failed, out_dir.string().c_str());

    bool agree = true;
    if (o.engine == "both" && ana) {
      std::vector<std::string> species;
      if (ana->CheckOption("@Species"))
        ana->ReadOption("@Species", species);
      std::vector<std::pair<std::string, double>> worst;  // per criterion
      double largest = 0.;
      for (std::size_t k = 0; k < cases.size(); ++k) {
        const auto a = delays(*cases[k].idt, species), b = delays(*twin_cases[k].idt, species);
        worst.resize(a.size());
        for (std::size_t j = 0; j < a.size(); ++j) {
          worst[j].first = a[j].first;
          const double s = std::max(std::abs(a[j].second), std::abs(b[j].second));
          const double e = s > 0. ? std::abs(a[j].second - b[j].second) / s : 0.;
          worst[j].second = std::max(worst[j].second, e);
          largest = std::max(largest, e);
        }
      }
      agree = largest <= o.tol;
      std::printf("  gpu against twin, largest relative difference of the ignition delays:");
      for (const auto& w : worst)
        std::printf(" %s %.2g", w.first.c_str(), w.second);
      std::printf("; limit %g: %s\n", o.tol, agree ? "passed" : "FAILED");
    }
    return (failed == 0 && agree) ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cusmoke_batchreactor: %s\n", e.what());
    return 2;
  }
}
