#pragma once
// M3.6 plumbing: the CPU twin of option C over a whole dataset. Every state
// is integrated over dt with the user's rosw_integrate (rosw_method.h) on a
// ReactorProblem (rosw_reactor.h), OpenMP over states. Shared by
// test_rosw_cpu (the twin against the reference and serial CVODE) and
// test_rosw_batch (the GPU kernel against the twin). docs/rosenbrock.md.
//
// Includes OpenSMOKE++ through rosw_reactor.h: include it from exactly one
// host-only .cpp per executable (CLAUDE.md).
#include "batch_dataset.h"
#include "rosw_method.h"
#include "rosw_reactor.h"
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// One state's integration by the twin.
struct TwinResult {
  RoswStats st;
  RoswCounters c;
  double seconds = 0.;
};

class RoswTwin {
public:
  // Reads <folder>/kinetics.xml. One pair of OpenSMOKE++ maps and one
  // ReactorProblem per thread: the maps keep state (make_reference.cpp does
  // the same). Without OpenMP, one thread whatever `threads` says.
  RoswTwin(const std::string& folder, RoswJacobian jac, int threads) {
#ifndef _OPENMP
    threads = 1;
#endif
    if (threads < 1)
      throw std::invalid_argument("RoswTwin: threads < 1");
    boost::filesystem::path path = folder;
    OpenSMOKE::CheckKineticsFolder(path);
    xml_ = (path / "kinetics.xml").string();
    boost::property_tree::ptree ptree;  // large for big mechanisms: freed after setup
    boost::property_tree::read_xml(xml_, ptree);
    workers_.resize(threads);
    for (Worker& w : workers_) {
      w.thermo.reset(new OpenSMOKE::ThermodynamicsMap_CHEMKIN(ptree, false));
      w.kin.reset(new OpenSMOKE::KineticsMap_CHEMKIN(*w.thermo, ptree, false));
    }
    mt_ = tables_from_opensmoke(*workers_[0].kin, ptree);
    tt_ = thermo_tables_from_opensmoke(ptree);
    la_.reset(new RoswLinearAlgebra(mt_, jac));
    for (Worker& w : workers_)
      w.problem.reset(new ReactorProblem(*w.thermo, *w.kin, *la_, jac));
  }

  int threads() const { return static_cast<int>(workers_.size()); }
  const MechanismTables& mechanism_tables() const { return mt_; }
  const ThermoTables& thermo_tables() const { return tt_; }
  const RoswLinearAlgebra& linear_algebra() const { return *la_; }  // pattern of J, LU schedule
  // Thread j's maps, for a caller that runs something else on the same thread
  // (test_rosw_cpu: serial CVODE).
  OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo(int j) { return *workers_[j].thermo; }
  OpenSMOKE::KineticsMap_CHEMKIN& kinetics(int j) { return *workers_[j].kin; }

  // With variable-property datasets: true gives every J the frozen-property
  // formulas at the rho and cp of its state (ReactorProblem::set_properties).
  void set_frozen_jacobian(bool f) { frozen_jacobian_ = f; }

  // With radiation datasets: true puts the radiation term in every J too
  // (ReactorProblem::set_radiation); false (default) leaves it out, as the
  // GPU kernels do.
  void set_radiation_jacobian(bool r) { radiation_jacobian_ = r; }

  // Per-thread radiation (OpenSMOKE++'s transport maps, read from
  // kinetics.xml again) for surroundings at T_env [K]; T_env <= 0 drops it.
  // integrate() calls it with the dataset's T_env; a caller that runs
  // something else on the twin's threads (test_rosw_cpu: serial CVODE) may
  // call it first and take radiation(j).
  void prepare_radiation(double T_env) {
    if (!(T_env > 0.)) {
      for (Worker& w : workers_)
        w.rad.reset();
      return;
    }
    if (workers_[0].rad && workers_[0].rad->T_env == T_env)
      return;
    boost::property_tree::ptree ptree;
    boost::property_tree::read_xml(xml_, ptree);
    for (Worker& w : workers_)
      w.rad.reset(new CpuRadiation(ptree, T_env));
  }
  CpuRadiation* radiation(int j) { return workers_[j].rad.get(); }

  // Throws if the dataset's species are not the mechanism's, in order.
  void check_species(const BatchDataset& d, const std::string& name) const {
    if (d.ns != static_cast<int>(workers_[0].thermo->NumberOfSpecies())
        || d.species != workers_[0].thermo->NamesOfSpecies())
      throw std::runtime_error(name + ": species differ from the mechanism's");
  }

  // Integrates every state of d from d.y0 over d.dt, with d's properties
  // (frozen or variable rho and cp) and radiation. y: the end states, in the layout of d.y1. jacobian_noise > 0: every J is perturbed by that
  // relative amount (ReactorProblem::set_jacobian_noise, seeded by the state
  // index, so the result does not depend on the thread that ran it).
  std::vector<TwinResult> integrate(const BatchDataset& d, const RoswOptions& o,
                                    std::vector<double>& y, double jacobian_noise = 0.) {
    const std::size_t nv = d.nv();
    y = d.y0;
    prepare_radiation(d.radiation_T_env);
    std::vector<TwinResult> res(d.n);
    std::string thrown;  // the first exception from a state
#pragma omp parallel for num_threads(threads()) schedule(dynamic, 1)
    for (int s = 0; s < d.n; ++s) {
      int j = 0;
#ifdef _OPENMP
      j = omp_get_thread_num();
#endif
      ReactorProblem& p = *workers_[j].problem;
      TwinResult& r = res[s];
      p.set_state(d.P[s], d.rho[s], d.cp[s]);
      p.set_properties(d.variable_properties, frozen_jacobian_);
      p.set_radiation(workers_[j].rad.get(), radiation_jacobian_);
      p.set_jacobian_noise(jacobian_noise, static_cast<std::uint64_t>(s));
      const auto a = std::chrono::steady_clock::now();
      try {
        r.st = rosw_integrate(p, 0., d.dt, &y[s * nv], o);
      } catch (const std::exception& e) {  // not across the OpenMP region: rethrown below
#pragma omp critical
        if (thrown.empty())
          thrown = "state " + std::to_string(s) + ": " + e.what();
      }
      r.c = p.counters;
      r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    }
    if (!thrown.empty())
      throw std::runtime_error(thrown);
    return res;
  }

private:
  struct Worker {
    std::unique_ptr<OpenSMOKE::ThermodynamicsMap_CHEMKIN> thermo;
    std::unique_ptr<OpenSMOKE::KineticsMap_CHEMKIN> kin;
    std::unique_ptr<ReactorProblem> problem;
    std::unique_ptr<CpuRadiation> rad;  // nullptr: no radiation
  };
  std::string xml_;  // <folder>/kinetics.xml
  std::vector<Worker> workers_;
  MechanismTables mt_;
  ThermoTables tt_;
  std::unique_ptr<RoswLinearAlgebra> la_;
  bool frozen_jacobian_ = false, radiation_jacobian_ = false;
};

// Median (upper, for an even count) and maximum of a list; T{} if empty.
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
