// M1.2: mechanism tables host -> device -> copy kernel -> host, compared bit for bit.
// Loads the mechanism with OpenSMOKE++ (folder given as argv[1] by CMake), builds
// MechanismTables with the adapter, uploads through Mechanism, and checks:
//   1. every table survives the round trip, read through the view's pointers;
//   2. the view's sizes match the tables;
//   3. the adapter agrees with OpenSMOKE++'s public interface (lists,
//      efficiencies, k_inf, and the PLOG rate constant at every pressure level).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "cuCommon.cuh"
#include "MechanismView.cu"
#include "opensmoke/MechanismFromOpenSMOKE.h"

// --- Round trip -----------------------------------------------------------------

// Copies one table. A grid-stride loop, so any grid covers any length.
template <typename T>
__global__ void copy_table(const T* __restrict__ src, T* __restrict__ dst, int n) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    dst[i] = src[i];
}

template <typename T>
static std::vector<T> download(const T* d, std::size_t n) {
  std::vector<T> h(n);
  if (n > 0)
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

// Bit for bit: a copy must preserve every byte (including -0.0 and NaN payloads,
// which == would not distinguish). Prints the first differing index.
template <typename T>
static bool same(const char* name, const std::vector<T>& got, const std::vector<T>& want) {
  std::size_t i = 0;
  while (i < got.size() && i < want.size() && std::memcmp(&got[i], &want[i], sizeof(T)) == 0)
    ++i;
  if (i == got.size() && i == want.size())
    return true;
  std::fprintf(stderr, "FAIL %s: differs at index %zu (sizes %zu, expected %zu)\n",
               name, i, got.size(), want.size());
  return false;
}

// Copies the device table that the view hands to kernels into a fresh buffer
// with a kernel, downloads it, and compares it with the host table.
template <typename T>
static bool round_trip(const char* name, const T* d_table, const std::vector<T>& want) {
  const std::size_t n = want.size();
  if (n == 0)
    return true;
  T* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(T)));
  const int threads = 128;
  copy_table<<<static_cast<int>((n + threads - 1) / threads), threads>>>(d_table, d_out,
                                                                         static_cast<int>(n));
  CUDA_CHECK(cudaGetLastError());
  const bool ok = same(name, download(d_out, n), want);
  CUDA_CHECK(cudaFree(d_out));
  return ok;
}

static bool same_count(const char* name, int got, std::size_t want) {
  if (got >= 0 && static_cast<std::size_t>(got) == want)
    return true;
  std::fprintf(stderr, "FAIL view.%s = %d, expected %zu\n", name, got, want);
  return false;
}

// --- Cross-checks against OpenSMOKE++ ---------------------------------------------

static bool close(const char* what, std::size_t i, double got, double want, double rtol) {
  if (std::fabs(got - want) <= rtol * std::max(1., std::fabs(want)))
    return true;
  std::fprintf(stderr, "FAIL %s [%zu]: %.17g, OpenSMOKE++ %.17g\n", what, i, got, want);
  return false;
}

// 1-based OpenSMOKE++ index list vs our 0-based one.
static bool same_list(const char* name, const std::vector<int>& ours,
                      const std::vector<unsigned int>& theirs) {
  std::vector<int> t(theirs.begin(), theirs.end());
  for (int& x : t)
    --x;
  return same(name, ours, t);
}

static bool cross_check(OpenSMOKE::ThermodynamicsMap_CHEMKIN& thermo,
                        OpenSMOKE::KineticsMap_CHEMKIN& kin, const MechanismTables& t) {
  bool ok = true;

  for (int r = 0; r < t.nr; ++r) {
    ok &= close("lnA", r, t.lnA[r], std::log(kin.A(r)), 1e-14);
    ok &= close("beta", r, t.beta[r], kin.Beta(r), 0.);
    ok &= close("EoverR", r, t.EoverR[r], kin.E_over_R(r), 0.);
  }

  std::vector<int> rev;
  for (int r = 0; r < t.nr; ++r)
    if (t.reversible[r])
      rev.push_back(r);
  ok &= same_list("reversible", rev, kin.IndicesOfReversibleReactions());

  // Third body: lists, species, and efficiencies via ThirdBody(j, k) (absolute).
  ok &= same_list("tb_rxn", t.tb_rxn, kin.IndicesOfThirdbodyReactions());
  for (std::size_t i = 0; i < t.tb_rxn.size(); ++i) {
    const std::vector<unsigned int>& sp = kin.IndicesOfThirdbodySpecies()[i];
    ok &= same_list("tb_idx", std::vector<int>(t.tb_idx.begin() + t.tb_ptr[i],
                                               t.tb_idx.begin() + t.tb_ptr[i + 1]), sp);
    for (int j = t.tb_ptr[i]; j < t.tb_ptr[i + 1]; ++j)
      ok &= close("tb_eff", j, t.tb_eff[j] + 1., kin.ThirdBody(t.tb_rxn[i], t.tb_idx[j]), 1e-15);
  }

  // Falloff: lists, species, efficiencies, k_inf.
  ok &= same_list("fo_rxn", t.fo_rxn, kin.IndicesOfFalloffReactions());
  for (std::size_t i = 0; i < t.fo_rxn.size(); ++i) {
    const std::vector<unsigned int>& sp = kin.FallOffIndicesOfThirdbodySpecies()[i];
    ok &= same_list("fo_idx", std::vector<int>(t.fo_idx.begin() + t.fo_ptr[i],
                                               t.fo_idx.begin() + t.fo_ptr[i + 1]), sp);
    for (int j = t.fo_ptr[i]; j < t.fo_ptr[i + 1]; ++j)
      ok &= close("fo_eff", j, t.fo_eff[j] + 1., kin.ThirdBody(t.fo_rxn[i], t.fo_idx[j]), 1e-15);
    ok &= close("fo_lnA", i, t.fo_lnA[i], std::log(kin.A_falloff_inf(i)), 1e-14);
    ok &= close("fo_beta", i, t.fo_beta[i], kin.Beta_falloff_inf(i), 0.);
    ok &= close("fo_EoverR", i, t.fo_EoverR[i], kin.E_over_R_falloff_inf(i), 0.);
  }

  // PLOG: at each pressure level the interpolation weight is zero, so OpenSMOKE++'s
  // k equals the sum of that level's Arrhenius sets. This checks the unit
  // conversions of P, A and E without reimplementing the interpolation.
  const double T = 1000.;
  for (std::size_t i = 0; i < t.plog_rxn.size(); ++i)
    for (int l = t.plog_ptr[i]; l < t.plog_ptr[i + 1]; ++l) {
      const double P = std::exp(t.plog_lnP[l]);
      thermo.SetTemperature(T);
      thermo.SetPressure(P);
      kin.SetTemperature(T);
      kin.SetPressure(P);
      kin.KineticConstants();
      double k = 0.;
      for (int s = t.plog_lev_ptr[l]; s < t.plog_lev_ptr[l + 1]; ++s)
        k += std::exp(t.plog_lnA[s] + t.plog_beta[s] * std::log(T) - t.plog_EoverR[s] / T);
      ok &= close("PLOG k at level", l, k, kin.KArrhenius()[t.plog_rxn[i]], 1e-12 * k);
    }

  return ok;
}

int main(int argc, char** argv) {
  // Folder with the OpenSMOKE++ preprocessor output (kinetics.xml); CMake passes it.
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <kinetics-folder>\n", argv[0]);
    return 2;
  }
  boost::filesystem::path path_kinetics_input = argv[1];
  OpenSMOKE::CheckKineticsFolder(path_kinetics_input);

  boost::property_tree::ptree ptree;
  boost::property_tree::read_xml((path_kinetics_input / "kinetics.xml").string(), ptree);
  OpenSMOKE::ThermodynamicsMap_CHEMKIN thermodynamicsMap(ptree, false);
  OpenSMOKE::KineticsMap_CHEMKIN kineticsMap(thermodynamicsMap, ptree, false);

  const MechanismTables mt = tables_from_opensmoke(kineticsMap, ptree);
  Mechanism mech(mt);
  const MechanismView mv = mech.view();
  std::printf("mechload: ns = %d, nr = %d, reac/prod entries = %d/%d, third body = %d, "
              "falloff = %d, PLOG = %d (%d levels, %d sets), device tables %zu bytes\n",
              mv.ns, mv.nr, mv.reac_nnz, mv.prod_nnz, mv.ntb, mv.nfo, mv.nplog,
              mv.plog_nlev, mv.plog_nset, mech.bytes());

  bool ok = true;

  // 1. Every table, through the pointers kernels will use.
  ok &= round_trip("lnA",          mv.lnA,          mt.lnA);
  ok &= round_trip("beta",         mv.beta,         mt.beta);
  ok &= round_trip("EoverR",       mv.EoverR,       mt.EoverR);
  ok &= round_trip("reac_ptr",     mv.reac_ptr,     mt.reac_ptr);
  ok &= round_trip("reac_idx",     mv.reac_idx,     mt.reac_idx);
  ok &= round_trip("reac_nu",      mv.reac_nu,      mt.reac_nu);
  ok &= round_trip("prod_ptr",     mv.prod_ptr,     mt.prod_ptr);
  ok &= round_trip("prod_idx",     mv.prod_idx,     mt.prod_idx);
  ok &= round_trip("prod_nu",      mv.prod_nu,      mt.prod_nu);
  ok &= round_trip("reversible",   mv.reversible,   mt.reversible);
  ok &= round_trip("tb_rxn",       mv.tb_rxn,       mt.tb_rxn);
  ok &= round_trip("tb_ptr",       mv.tb_ptr,       mt.tb_ptr);
  ok &= round_trip("tb_idx",       mv.tb_idx,       mt.tb_idx);
  ok &= round_trip("tb_eff",       mv.tb_eff,       mt.tb_eff);
  ok &= round_trip("fo_rxn",       mv.fo_rxn,       mt.fo_rxn);
  ok &= round_trip("fo_type",      mv.fo_type,      mt.fo_type);
  ok &= round_trip("fo_lnA",       mv.fo_lnA,       mt.fo_lnA);
  ok &= round_trip("fo_beta",      mv.fo_beta,      mt.fo_beta);
  ok &= round_trip("fo_EoverR",    mv.fo_EoverR,    mt.fo_EoverR);
  ok &= round_trip("fo_par",       mv.fo_par,       mt.fo_par);
  ok &= round_trip("fo_ptr",       mv.fo_ptr,       mt.fo_ptr);
  ok &= round_trip("fo_idx",       mv.fo_idx,       mt.fo_idx);
  ok &= round_trip("fo_eff",       mv.fo_eff,       mt.fo_eff);
  ok &= round_trip("plog_rxn",     mv.plog_rxn,     mt.plog_rxn);
  ok &= round_trip("plog_ptr",     mv.plog_ptr,     mt.plog_ptr);
  ok &= round_trip("plog_lnP",     mv.plog_lnP,     mt.plog_lnP);
  ok &= round_trip("plog_lev_ptr", mv.plog_lev_ptr, mt.plog_lev_ptr);
  ok &= round_trip("plog_lnA",     mv.plog_lnA,     mt.plog_lnA);
  ok &= round_trip("plog_beta",    mv.plog_beta,    mt.plog_beta);
  ok &= round_trip("plog_EoverR",  mv.plog_EoverR,  mt.plog_EoverR);

  // 2. Sizes the kernels will loop over.
  ok &= same_count("ns",        mv.ns,        static_cast<std::size_t>(mt.ns));
  ok &= same_count("nr",        mv.nr,        mt.lnA.size());
  ok &= same_count("reac_nnz",  mv.reac_nnz,  mt.reac_idx.size());
  ok &= same_count("prod_nnz",  mv.prod_nnz,  mt.prod_idx.size());
  ok &= same_count("ntb",       mv.ntb,       mt.tb_rxn.size());
  ok &= same_count("tb_nnz",    mv.tb_nnz,    mt.tb_idx.size());
  ok &= same_count("nfo",       mv.nfo,       mt.fo_rxn.size());
  ok &= same_count("fo_nnz",    mv.fo_nnz,    mt.fo_idx.size());
  ok &= same_count("nplog",     mv.nplog,     mt.plog_rxn.size());
  ok &= same_count("plog_nlev", mv.plog_nlev, mt.plog_lnP.size());
  ok &= same_count("plog_nset", mv.plog_nset, mt.plog_lnA.size());

  // 3. The adapter against OpenSMOKE++ itself.
  ok &= cross_check(thermodynamicsMap, kineticsMap, mt);

  if (!ok) {
    std::fprintf(stderr, "mechload: FAILED\n");
    return 1;
  }
  return 0;
}
