// cuSMOKE C API (M4.3, include/cusmoke/cusmoke.h; docs/capi.md).
//
// Plumbing around option C (and, for cusmoke_source_terms, the reactor RHS
// alone, Phase 2): the mechanism is read once with OpenSMOKE++ and
// uploaded (Mechanism, Thermo, LuSchedule); each call packs the cells into
// pinned host buffers, copies them to persistent device buffers and runs
// rosw_batch_device with a persistent RoswWorkspace. Nothing is allocated
// per call once the buffers have served the largest batch.
//
// The only translation unit of libcusmoke_c that includes OpenSMOKE++ (through
// MechanismFromOpenSMOKE.h; CLAUDE.md). The library is shared and exports the
// cusmoke_* functions only (CMakeLists.txt), so its OpenSMOKE++, Boost and
// CUDA runtime symbols never meet those of the program that loads it.
//
// No exception crosses the C boundary: every entry point catches and turns
// it into a cusmoke_status. CUDA errors of this file throw; those inside the
// library's own classes (CUDA_CHECK, src/cuCommon.cuh) still exit.
#include "cusmoke/cusmoke.h"

#include "JacobianPattern.h"
#include "LuScheduleView.cuh"
#include "MechanismView.cuh"
#include "Reactor.cuh"
#include "RoswBatch.h"
#include "ThermoView.cuh"
#include "Transport.cuh"
#include "TransportView.cuh"
#include "WarpBatch.cuh"
#include "WarpStateTables.cuh"
#include "cuCommon.cuh"
#include "opensmoke/MechanismFromOpenSMOKE.h"
#include "opensmoke/RadiationFromOpenSMOKE.h"
#include "opensmoke/ThermoFromOpenSMOKE.h"
#include "opensmoke/TransportFromOpenSMOKE.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

static_assert((int)CUSMOKE_CELL_SUCCESS == rosw_success
                  && (int)CUSMOKE_CELL_SINGULAR_MATRIX == rosw_singular_matrix
                  && (int)CUSMOKE_CELL_NON_FINITE == rosw_non_finite
                  && (int)CUSMOKE_CELL_STEP_TOO_SMALL == rosw_step_too_small
                  && (int)CUSMOKE_CELL_TOO_MANY_STEPS == rosw_too_many_steps,
              "cusmoke_cell_status must keep the values of RoswBatchStatus");

namespace {

thread_local std::string last_error;

// Errors by kind, mapped to a cusmoke_status at the boundary.
struct InvalidArgument : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct MechanismError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct CudaError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw CudaError(std::string(what) + ": " + cudaGetErrorString(e));
}

// Runs f, turning what it throws into a status and last_error.
template <class F>
cusmoke_status guarded(const char* fn, F&& f) {
  try {
    f();
    return CUSMOKE_SUCCESS;
  } catch (const InvalidArgument& e) {
    last_error = std::string(fn) + ": " + e.what();
    return CUSMOKE_ERROR_INVALID_ARGUMENT;
  } catch (const MechanismError& e) {
    last_error = std::string(fn) + ": " + e.what();
    return CUSMOKE_ERROR_MECHANISM;
  } catch (const CudaError& e) {
    last_error = std::string(fn) + ": " + e.what();
    return CUSMOKE_ERROR_CUDA;
  } catch (const std::invalid_argument& e) {  // from rosw_batch_device and the tables
    last_error = std::string(fn) + ": " + e.what();
    return CUSMOKE_ERROR_INVALID_ARGUMENT;
  } catch (const std::bad_alloc&) {
    last_error = std::string(fn) + ": out of host memory";
    return CUSMOKE_ERROR_INTERNAL;
  } catch (const std::exception& e) {
    last_error = std::string(fn) + ": " + e.what();
    return CUSMOKE_ERROR_INTERNAL;
  } catch (...) {
    last_error = std::string(fn) + ": unknown exception";
    return CUSMOKE_ERROR_INTERNAL;
  }
}

// Makes the handle's device current for the scope, and restores the caller's.
class DeviceScope {
public:
  explicit DeviceScope(int device) {
    cuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (device != previous_)
      cuda(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceScope() { cudaSetDevice(previous_); }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

private:
  int previous_ = 0;
};

// Buffers that only grow (contents not kept). Device and pinned host.
template <bool Pinned>
class Buffer {
public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { release(); }

  double* data() const { return p_; }
  std::size_t bytes() const { return count_ * sizeof(double); }
  void reserve(std::size_t count) {
    if (count <= count_)
      return;
    release();
    void* p = nullptr;
    if (Pinned)
      cuda(cudaMallocHost(&p, count * sizeof(double)), "cudaMallocHost");
    else
      cuda(cudaMalloc(&p, count * sizeof(double)), "cudaMalloc");
    p_ = static_cast<double*>(p);
    count_ = count;
  }

private:
  void release() {
    if (p_) {
      if (Pinned)
        cudaFreeHost(p_);
      else
        cuda_free_noexit(p_);
    }
    p_ = nullptr;
    count_ = 0;
  }
  double* p_ = nullptr;
  std::size_t count_ = 0;
};

constexpr double R_kmol_K = 8314.4621;  // J/(kmol K), as KineticsDevice.cuh and OpenSMOKE++

using Clock = std::chrono::steady_clock;
double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

}  // namespace

struct cusmoke_s {
  int device = 0;
  int ns = 0, nr = 0;
  std::vector<std::string> names;
  ThermoTables tt;  // host copy: MW and NASA-7 for cusmoke_mixture_properties
  SparsePattern pattern;
  std::unique_ptr<Mechanism> mech;
  std::unique_ptr<Thermo> thermo;
  std::unique_ptr<LuSchedule> sched;
  std::unique_ptr<WarpBatch> warp;  // cusmoke_source_terms' kernels, made on first use
  RoswBatchOptions ro;

  // Per call: y and dy [cap (ns+1)], aux = P, rho, cp [3 cap], on the device
  // and pinned on the host. The workspace after the buffers: it is destroyed
  // first, as are all of them before the mechanism.
  int cap = 0;
  Buffer<false> y_d, dy_d, aux_d;
  Buffer<true> y_h, aux_h;
  // cusmoke_source_terms: rho = cp = 1 for every state, filled once per growth,
  // and the events that time its copies and kernel
  Buffer<false> ones_d;
  int ones_n = 0;
  cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};

  ~cusmoke_s() {
    for (cudaEvent_t& e : ev)
      if (e)
        cudaEventDestroy(e);
  }

  void reserve_ones(int n) {
    if (n <= ones_n)
      return;
    ones_d.reserve(cap);
    const std::vector<double> ones(cap, 1.);
    cuda(cudaMemcpy(ones_d.data(), ones.data(), sizeof(double) * cap, cudaMemcpyHostToDevice),
         "copy ones");
    ones_n = cap;
  }
  RoswWorkspace ws;
  RoswBatchStats st;

  // cusmoke_transport_properties: the fits read at init (trt.ns == 0 if
  // kinetics.xml has none this reads: transport_error says why), uploaded on
  // first use; outputs lambda, gamma, theta of a chunk of states, device and
  // pinned host.
  TransportTables trt;
  std::string transport_error;
  std::unique_ptr<Transport> transport;
  TransportWorkspace tws;
  Buffer<false> tr_d;
  Buffer<true> tr_h;

  int nv() const { return ns + 1; }

  void reserve(int n) {
    if (n <= cap)
      return;
    const int c = std::max(n, cap + cap / 4);  // grow by 25% at least: AMR batches drift
    const std::size_t nv = this->nv();
    y_d.reserve(c * nv);
    aux_d.reserve(3 * (std::size_t)c);
    y_h.reserve(c * nv);
    aux_h.reserve(3 * (std::size_t)c);
    cap = c;
  }

  // rho and cp of one cell (cusmoke_mixture_properties). Throws
  // InvalidArgument for a cell with no positive mass fraction.
  void properties(const double* y, double P, double& rho, double& cp, int cell) const {
    const double T = y[ns];
    double sum = 0., inv_mw = 0., cp_mass = 0.;
    for (int k = 0; k < ns; ++k) {
      const double Y = std::max(y[k], 0.);
      if (Y == 0.)
        continue;
      const double* a = (T > tt.T_mid[k]) ? &tt.nasa_high[7 * k] : &tt.nasa_low[7 * k];
      const double cp_R = a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])));
      sum += Y;
      inv_mw += Y / tt.MW[k];
      cp_mass += Y * cp_R / tt.MW[k];
    }
    if (!(sum > 0.) || !(inv_mw > 0.))
      throw InvalidArgument("cell " + std::to_string(cell) + ": no positive mass fraction");
    // Normalized: Y_k / sum. MW_mix = sum / inv_mw.
    rho = P * sum / (R_kmol_K * T * inv_mw);
    cp = R_kmol_K * cp_mass / sum;
  }

  void check_cell(const double* y, double P, int i) const {
    const double T = y[ns];
    if (!(std::isfinite(T) && T > 0.))
      throw InvalidArgument("cell " + std::to_string(i) + ": T = " + std::to_string(T));
    if (!(std::isfinite(P) && P > 0.))
      throw InvalidArgument("cell " + std::to_string(i) + ": P = " + std::to_string(P));
    for (int k = 0; k < ns; ++k)
      if (!std::isfinite(y[k]))
        throw InvalidArgument("cell " + std::to_string(i) + ": Y of " + names[k]
                              + " is not finite");
  }
};

extern "C" {

cusmoke_options cusmoke_default_options(void) {
  const RoswBatchOptions r;
  cusmoke_options o;
  o.rtol = r.rtol;
  o.atol_Y = r.atol_Y;
  o.atol_T = r.atol_T;
  o.max_steps = r.max_steps;
  o.jacobian_age = r.jacobian_age;
  o.warp_per_state = r.warp_per_state ? 1 : 0;
  o.lanes_per_state = r.lanes_per_state;
  o.h_min = r.h_min;
  o.h_max = r.h_max;
  o.h0 = r.h0;
  o.device = -1;
  o.variable_properties = r.variable_properties ? 1 : 0;
  o.radiation_T_env = 0.;
  return o;
}

cusmoke_status cusmoke_init(const char* kinetics_folder, const cusmoke_options* opt,
                            cusmoke_t* handle) {
  if (handle)
    *handle = nullptr;
  return guarded("cusmoke_init", [&] {
    if (!kinetics_folder || !handle)
      throw InvalidArgument("kinetics_folder and handle must not be NULL");
    const cusmoke_options o = opt ? *opt : cusmoke_default_options();
    if (!(o.rtol > 0.) || !(o.atol_Y > 0.) || !(o.atol_T > 0.) || o.max_steps < 1
        || o.jacobian_age < 1 || (o.warp_per_state != 0 && o.warp_per_state != 1)
        || (o.variable_properties != 0 && o.variable_properties != 1)
        || !(o.radiation_T_env >= 0.) || !std::isfinite(o.radiation_T_env)
        || !(o.h_min >= 0.) || !(o.h_max >= 0.) || !(o.h0 >= 0.))
      throw InvalidArgument("invalid options");
    if (o.lanes_per_state != 0 && o.lanes_per_state != 8 && o.lanes_per_state != 16
        && o.lanes_per_state != 32)
      throw InvalidArgument("lanes_per_state must be 0, 8, 16 or 32");

    // The device first: every allocation below lands on it.
    int devices = 0;
    cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    int device = o.device;
    if (device < 0)
      cuda(cudaGetDevice(&device), "cudaGetDevice");
    if (device >= devices)
      throw InvalidArgument("device " + std::to_string(device) + " of "
                            + std::to_string(devices));
    DeviceScope scope(device);

    // OpenSMOKE++'s maps exit() on a missing file: check first.
    const std::filesystem::path xml = std::filesystem::path(kinetics_folder) / "kinetics.xml";
    if (!std::filesystem::is_regular_file(xml))
      throw MechanismError("no " + xml.string());

    std::unique_ptr<cusmoke_s> h(new cusmoke_s);
    h->device = device;
    {
      boost::property_tree::ptree ptree;  // large for big mechanisms: freed after setup
      try {
        boost::property_tree::read_xml(xml.string(), ptree);
        OpenSMOKE::ThermodynamicsMap_CHEMKIN thermo(ptree, false);
        OpenSMOKE::KineticsMap_CHEMKIN kin(thermo, ptree, false);
        const MechanismTables mt = tables_from_opensmoke(kin, ptree);
        h->tt = thermo_tables_from_opensmoke(ptree);
        try {
          h->trt = transport_tables_from_opensmoke(ptree);
        } catch (const std::exception& e) {
          h->trt = TransportTables();
          h->transport_error = e.what();
        }
        h->names = species_names_from_opensmoke(ptree);
        if (o.radiation_T_env > 0.)
          h->ro.radiation = radiation_from_opensmoke(ptree, o.radiation_T_env);
        h->ns = mt.ns;
        h->nr = mt.nr;
        h->pattern = jacobian_pattern(mt, ThirdBody::Exact);
        const LuSymbolic lu = symbolic_lu(h->pattern, minimum_degree_order(h->pattern));
        h->mech.reset(new Mechanism(mt));
        h->thermo.reset(new Thermo(h->tt));
        h->sched.reset(new LuSchedule(lu));
      } catch (const CudaError&) {
        throw;
      } catch (const std::exception& e) {
        throw MechanismError(xml.string() + ": " + e.what());
      }
    }
    if (h->ns < 1 || (int)h->names.size() != h->ns || h->tt.ns != h->ns)
      throw MechanismError("inconsistent species count in " + xml.string());

    RoswBatchOptions& r = h->ro;
    r.rtol = o.rtol;
    r.atol_Y = o.atol_Y;
    r.atol_T = o.atol_T;
    r.max_steps = o.max_steps;
    r.jacobian_age = o.jacobian_age;
    r.warp_per_state = o.warp_per_state == 1;
    r.lanes_per_state = o.lanes_per_state;
    r.h_min = o.h_min;
    r.h_max = o.h_max;
    r.h0 = o.h0;
    r.variable_properties = o.variable_properties != 0;
    if (!r.warp_per_state && h->ns > 640)
      throw InvalidArgument("thread-per-state takes at most 640 species, the mechanism has "
                            + std::to_string(h->ns));
    *handle = h.release();
  });
}

void cusmoke_free(cusmoke_t handle) {
  if (!handle)
    return;
  try {
    DeviceScope scope(handle->device);
    delete handle;
  } catch (...) {
    // The device is gone (process exit): the runtime has released the memory.
  }
}

const char* cusmoke_last_error(void) { return last_error.c_str(); }

int cusmoke_num_species(cusmoke_t h) { return h ? h->ns : 0; }

int cusmoke_num_reactions(cusmoke_t h) { return h ? h->nr : 0; }

const char* cusmoke_species_name(cusmoke_t h, int k) {
  return (h && k >= 0 && k < h->ns) ? h->names[k].c_str() : nullptr;
}

int cusmoke_species_index(cusmoke_t h, const char* name) {
  if (!h || !name)
    return -1;
  for (int k = 0; k < h->ns; ++k)
    if (h->names[k] == name)
      return k;
  return -1;
}

double cusmoke_molecular_weight(cusmoke_t h, int k) {
  return (h && k >= 0 && k < h->ns) ? h->tt.MW[k] : 0.;
}

cusmoke_status cusmoke_reserve(cusmoke_t h, int n) {
  return guarded("cusmoke_reserve", [&] {
    if (!h || n < 0)
      throw InvalidArgument("NULL handle or n < 0");
    DeviceScope scope(h->device);
    h->reserve(n);
  });
}

cusmoke_status cusmoke_mixture_properties(cusmoke_t h, int n, const double* y, const double* P,
                                          double* rho, double* cp) {
  return guarded("cusmoke_mixture_properties", [&] {
    if (!h || n < 0 || (n > 0 && (!y || !P || !rho || !cp)))
      throw InvalidArgument("NULL handle or array, or n < 0");
    const std::size_t nv = h->nv();
    for (int i = 0; i < n; ++i) {
      h->check_cell(y + i * nv, P[i], i);
      h->properties(y + i * nv, P[i], rho[i], cp[i], i);
    }
  });
}

cusmoke_status cusmoke_integrate(cusmoke_t h, int n, double dt, double* y, const double* P,
                                 const double* rho, const double* cp, double* sources,
                                 int* status, cusmoke_stats* stats) {
  if (stats)
    std::memset(stats, 0, sizeof(*stats));
  return guarded("cusmoke_integrate", [&] {
    const auto t_call = Clock::now();
    if (!h)
      throw InvalidArgument("NULL handle");
    if (n < 0 || !(dt > 0.) || !std::isfinite(dt))
      throw InvalidArgument("n = " + std::to_string(n) + ", dt = " + std::to_string(dt));
    if (n > 0 && (!y || !P))
      throw InvalidArgument("y and P must not be NULL");
    if (n == 0) {
      if (stats)
        stats->seconds = since(t_call);
      return;
    }
    DeviceScope scope(h->device);
    h->reserve(n);
    const std::size_t nv = h->nv();
    const std::size_t ny = n * nv;

    // Check every cell and pack P, rho, cp before anything changes.
    auto t = Clock::now();
    double* Ph = h->aux_h.data();
    double* rhoh = Ph + n;
    double* cph = Ph + 2 * (std::size_t)n;
    for (int i = 0; i < n; ++i) {
      const double* yi = y + i * nv;
      h->check_cell(yi, P[i], i);
      Ph[i] = P[i];
      h->properties(yi, P[i], rhoh[i], cph[i], i);  // also checks sum max(Y_k, 0)/MW_k > 0
      if (rho)
        rhoh[i] = rho[i];
      if (cp)
        cph[i] = cp[i];
      if (!(std::isfinite(rhoh[i]) && rhoh[i] > 0.) || !(std::isfinite(cph[i]) && cph[i] > 0.))
        throw InvalidArgument("cell " + std::to_string(i) + ": rho = " + std::to_string(rhoh[i])
                              + ", cp = " + std::to_string(cph[i]));
    }
    std::memcpy(h->y_h.data(), y, sizeof(double) * ny);
    double seconds_host = since(t);

    t = Clock::now();
    double* y_d = h->y_d.data();
    double* aux_d = h->aux_d.data();
    cuda(cudaMemcpy(y_d, h->y_h.data(), sizeof(double) * ny, cudaMemcpyHostToDevice), "copy y");
    cuda(cudaMemcpy(aux_d, Ph, sizeof(double) * 3 * n, cudaMemcpyHostToDevice), "copy P, rho, cp");
    double seconds_transfer = since(t);

    t = Clock::now();
    const double* P_d = aux_d;
    const double* rho_d = aux_d + n;
    const double* cp_d = aux_d + 2 * (std::size_t)n;
    rosw_batch_device(h->mech->view(), h->thermo->view(), h->pattern, h->sched->view(), n, dt, y_d,
                      P_d, rho_d, cp_d, h->ro, h->ws, h->st);
    const double seconds_solve = since(t);

    double seconds_sources = 0.;
    if (sources) {
      t = Clock::now();
      h->dy_d.reserve(h->cap * nv);
      batch_rhs(0., n, y_d, h->dy_d.data(), P_d, rho_d, cp_d, h->mech->view(), h->thermo->view(),
                h->ro.radiation);
      cuda(cudaGetLastError(), "batch_rhs");
      cuda(cudaDeviceSynchronize(), "batch_rhs");
      seconds_sources = since(t);
    }

    t = Clock::now();
    cuda(cudaMemcpy(h->y_h.data(), y_d, sizeof(double) * ny, cudaMemcpyDeviceToHost), "copy y");
    seconds_transfer += since(t);
    t = Clock::now();
    std::memcpy(y, h->y_h.data(), sizeof(double) * ny);
    seconds_host += since(t);

    if (sources) {
      t = Clock::now();
      cuda(cudaMemcpy(h->y_h.data(), h->dy_d.data(), sizeof(double) * ny, cudaMemcpyDeviceToHost),
           "copy dy");
      seconds_transfer += since(t);
      t = Clock::now();
      const double* dy = h->y_h.data();
      for (int i = 0; i < n; ++i) {
        for (std::size_t k = 0; k + 1 < nv; ++k)
          sources[i * nv + k] = rhoh[i] * dy[i * nv + k];
        sources[i * nv + nv - 1] = rhoh[i] * cph[i] * dy[i * nv + nv - 1];
      }
      seconds_host += since(t);
    }

    const RoswBatchStats& st = h->st;
    if (status)
      std::copy(st.status.begin(), st.status.end(), status);
    if (stats) {
      stats->n = n;
      for (int i = 0; i < n; ++i) {
        stats->failed += st.status[i] != rosw_success;
        stats->steps += st.steps[i];
        stats->rejected += st.rejected[i];
        stats->jacobians += st.jacobians[i];
        stats->max_cell_steps = std::max(stats->max_cell_steps, st.steps[i]);
      }
      stats->seconds_host = seconds_host;
      stats->seconds_transfer = seconds_transfer;
      stats->seconds_solve = seconds_solve;
      stats->seconds_sources = seconds_sources;
      stats->device_bytes =
          h->y_d.bytes() + h->dy_d.bytes() + h->aux_d.bytes() + h->ws.device_bytes();
      stats->seconds = since(t_call);
    }
  });
}

cusmoke_status cusmoke_source_terms(cusmoke_t h, int n, const double* y, const double* P,
                                    double* sources, cusmoke_stats* stats) {
  if (stats)
    std::memset(stats, 0, sizeof(*stats));
  return guarded("cusmoke_source_terms", [&] {
    const auto t_call = Clock::now();
    if (!h || n < 0 || (n > 0 && (!y || !P || !sources)))
      throw InvalidArgument("NULL handle or array, or n < 0");
    if (n == 0) {
      if (stats)
        stats->seconds = since(t_call);
      return;
    }
    DeviceScope scope(h->device);
    h->reserve(n);
    h->reserve_ones(n);
    h->dy_d.reserve(h->cap * h->nv());
    if (!h->ev[0])
      for (cudaEvent_t& e : h->ev)
        cuda(cudaEventCreate(&e), "cudaEventCreate");
    if (h->ro.warp_per_state && !h->warp) {
      const int lanes = h->ro.lanes_per_state ? h->ro.lanes_per_state
                                              : warp_state::auto_lanes(h->nr);
      h->warp.reset(new WarpBatch(h->mech->view(), h->thermo->view(), h->pattern,
                                  h->sched->view(), lanes));
    }
    const std::size_t nv = h->nv();
    const std::size_t ny = n * nv;

    // Check the states and stage them, with P after them in the same pinned
    // buffer (aux_h): rho = cp = 1 come from ones_d, so the reactor RHS returns
    // MW_k wdot_k and Q themselves (the rates take their concentrations from
    // P, T and Y only; rho and cp only divide, and a division by 1 is exact).
    auto t = Clock::now();
    double* Ph = h->aux_h.data();
    for (int i = 0; i < n; ++i) {
      const double* yi = y + i * nv;
      h->check_cell(yi, P[i], i);
      double inv_mw = 0.;
      for (int k = 0; k < h->ns; ++k)
        inv_mw += std::min(yi[k], 1.) / h->tt.MW[k];
      if (!(inv_mw > 0.))
        throw InvalidArgument("cell " + std::to_string(i) + ": sum_k Y_k/MW_k <= 0");
      Ph[i] = P[i];
    }
    std::memcpy(h->y_h.data(), y, sizeof(double) * ny);
    double seconds_host = since(t);

    // Copies and kernel queued on the default stream, one synchronization:
    // per call the latency of the copies is paid once, not per copy.
    double* y_d = h->y_d.data();
    double* P_d = h->aux_d.data();
    double* dy_d = h->dy_d.data();
    const double* one_d = h->ones_d.data();
    cuda(cudaEventRecord(h->ev[0]), "cudaEventRecord");
    cuda(cudaMemcpyAsync(y_d, h->y_h.data(), sizeof(double) * ny, cudaMemcpyHostToDevice),
         "copy y");
    cuda(cudaMemcpyAsync(P_d, Ph, sizeof(double) * n, cudaMemcpyHostToDevice), "copy P");
    cuda(cudaEventRecord(h->ev[1]), "cudaEventRecord");
    if (h->ro.warp_per_state) {
      h->warp->rhs(0., n, y_d, dy_d, P_d, one_d, one_d, h->ro.radiation);
      cuda(cudaGetLastError(), "WarpBatch::rhs");
    } else {
      batch_rhs(0., n, y_d, dy_d, P_d, one_d, one_d, h->mech->view(), h->thermo->view(),
                h->ro.radiation);
      cuda(cudaGetLastError(), "batch_rhs");
    }
    cuda(cudaEventRecord(h->ev[2]), "cudaEventRecord");
    cuda(cudaMemcpyAsync(h->y_h.data(), dy_d, sizeof(double) * ny, cudaMemcpyDeviceToHost),
         "copy sources");
    cuda(cudaEventRecord(h->ev[3]), "cudaEventRecord");
    cuda(cudaEventSynchronize(h->ev[3]), "source terms");
    float ms_in = 0.f, ms_kernel = 0.f, ms_out = 0.f;
    cuda(cudaEventElapsedTime(&ms_in, h->ev[0], h->ev[1]), "cudaEventElapsedTime");
    cuda(cudaEventElapsedTime(&ms_kernel, h->ev[1], h->ev[2]), "cudaEventElapsedTime");
    cuda(cudaEventElapsedTime(&ms_out, h->ev[2], h->ev[3]), "cudaEventElapsedTime");

    t = Clock::now();
    std::memcpy(sources, h->y_h.data(), sizeof(double) * ny);
    seconds_host += since(t);

    if (stats) {
      stats->n = n;
      stats->seconds_host = seconds_host;
      // GPU-side times of the copies and the kernel (events); the rest of the
      // wall clock of the device part is launch and synchronization latency
      stats->seconds_transfer = 1e-3 * (ms_in + ms_out);
      stats->seconds_sources = 1e-3 * ms_kernel;
      stats->seconds_solve = 0.;
      stats->device_bytes = h->y_d.bytes() + h->dy_d.bytes() + h->aux_d.bytes()
                            + h->ones_d.bytes() + h->ws.device_bytes();
      stats->seconds = since(t_call);
    }
  });
}

int cusmoke_transport_num_light(cusmoke_t h) {
  return (h && h->trt.ns > 0) ? h->trt.nl() : -1;
}

int cusmoke_transport_light_species(cusmoke_t h, int l) {
  return (h && h->trt.ns > 0 && l >= 0 && l < h->trt.nl()) ? h->trt.light[l] : -1;
}

cusmoke_status cusmoke_transport_properties(cusmoke_t h, int n, const double* y, const double* P,
                                            double* lambda, double* gamma, double* theta,
                                            cusmoke_stats* stats) {
  if (stats)
    std::memset(stats, 0, sizeof(*stats));
  return guarded("cusmoke_transport_properties", [&] {
    const auto t_call = Clock::now();
    if (!h || n < 0 || (n > 0 && (!y || !P || !lambda || !gamma)))
      throw InvalidArgument("NULL handle or array, or n < 0");
    if (h->trt.ns != h->ns)
      throw MechanismError("no transport data: " + h->transport_error);
    if (n == 0) {
      if (stats)
        stats->seconds = since(t_call);
      return;
    }
    DeviceScope scope(h->device);
    if (!h->transport) {
      try {
        h->transport.reset(new Transport(h->trt));
      } catch (const std::invalid_argument& e) {
        throw MechanismError(e.what());
      }
    }
    if (!h->ev[0])
      for (cudaEvent_t& e : h->ev)
        cuda(cudaEventCreate(&e), "cudaEventCreate");

    const int ns = h->ns, nl = h->trt.nl();
    const std::size_t nv = h->nv();
    const std::size_t nout = 1 + ns + (theta ? nl : 0);  // lambda, gamma, theta per state
    // States per chunk: the per-state device arrays (y, P, outputs, and the
    // workspace's x', MW') within 512 MiB
    const std::size_t per_state = sizeof(double) * (nv + 1 + nout + ns + 1);
    const int chunk = static_cast<int>(
        std::min<std::size_t>(n, std::max<std::size_t>(1, (std::size_t(512) << 20) / per_state)));
    h->reserve(chunk);
    h->tr_d.reserve(chunk * nout);
    h->tr_h.reserve(chunk * nout);

    double seconds_host = 0.;
    float ms_in = 0.f, ms_kernel = 0.f, ms_out = 0.f;
    long long shared = 0;
    for (int c0 = 0; c0 < n; c0 += chunk) {
      const int nc = std::min(chunk, n - c0);
      auto t = Clock::now();
      double* Ph = h->aux_h.data();
      for (int i = 0; i < nc; ++i) {
        const double* yi = y + (std::size_t)(c0 + i) * nv;
        h->check_cell(yi, P[c0 + i], c0 + i);
        double inv_mw = 0.;
        for (int k = 0; k < ns; ++k)
          inv_mw += yi[k] / h->tt.MW[k];
        if (!(inv_mw > 0.))
          throw InvalidArgument("state " + std::to_string(c0 + i) + ": sum_k Y_k/MW_k <= 0");
        Ph[i] = P[c0 + i];
      }
      std::memcpy(h->y_h.data(), y + (std::size_t)c0 * nv, sizeof(double) * nc * nv);
      seconds_host += since(t);

      double* y_d = h->y_d.data();
      double* P_d = h->aux_d.data();
      double* lam_d = h->tr_d.data();
      double* gam_d = lam_d + nc;
      double* tet_d = theta ? gam_d + (std::size_t)nc * ns : nullptr;
      cuda(cudaEventRecord(h->ev[0]), "cudaEventRecord");
      cuda(cudaMemcpyAsync(y_d, h->y_h.data(), sizeof(double) * nc * nv, cudaMemcpyHostToDevice),
           "copy y");
      cuda(cudaMemcpyAsync(P_d, Ph, sizeof(double) * nc, cudaMemcpyHostToDevice), "copy P");
      cuda(cudaEventRecord(h->ev[1]), "cudaEventRecord");
      transport_properties(h->transport->view(), nc, y_d, P_d, h->y_h.data(), Ph, lam_d, gam_d,
                           tet_d, h->tws);
      cuda(cudaEventRecord(h->ev[2]), "cudaEventRecord");
      cuda(cudaMemcpyAsync(h->tr_h.data(), lam_d, sizeof(double) * nc * nout,
                           cudaMemcpyDeviceToHost),
           "copy transport");
      cuda(cudaEventRecord(h->ev[3]), "cudaEventRecord");
      cuda(cudaEventSynchronize(h->ev[3]), "transport");
      float a = 0.f, b = 0.f, c = 0.f;
      cuda(cudaEventElapsedTime(&a, h->ev[0], h->ev[1]), "cudaEventElapsedTime");
      cuda(cudaEventElapsedTime(&b, h->ev[1], h->ev[2]), "cudaEventElapsedTime");
      cuda(cudaEventElapsedTime(&c, h->ev[2], h->ev[3]), "cudaEventElapsedTime");
      ms_in += a;
      ms_kernel += b;
      shared += h->tws.grouped_states;
      ms_out += c;

      t = Clock::now();
      const double* out = h->tr_h.data();
      std::memcpy(lambda + c0, out, sizeof(double) * nc);
      std::memcpy(gamma + (std::size_t)c0 * ns, out + nc, sizeof(double) * nc * ns);
      if (theta)
        std::memcpy(theta + (std::size_t)c0 * nl, out + nc + (std::size_t)nc * ns,
                    sizeof(double) * nc * nl);
      seconds_host += since(t);
    }

    if (stats) {
      stats->n = n;
      stats->seconds_host = seconds_host;
      stats->seconds_transfer = 1e-3 * (ms_in + ms_out);
      stats->seconds_transport = 1e-3 * ms_kernel;
      stats->transport_shared = shared;
      stats->device_bytes = h->y_d.bytes() + h->dy_d.bytes() + h->aux_d.bytes()
                            + h->ones_d.bytes() + h->ws.device_bytes() + h->tr_d.bytes()
                            + h->tws.device_bytes();
      stats->seconds = since(t_call);
    }
  });
}

}  // extern "C"
