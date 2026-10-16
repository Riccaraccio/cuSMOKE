#pragma once
// Read-only mechanism data on the GPU (M1.2). Layout: docs/layout.md.
//
// MechanismTables (host std::vectors) --Mechanism(tables)--> one device
// allocation --view()--> MechanismView, passed by value to kernels.
//
// The device buffer holds every table back to back, each starting at a
// 256-byte-aligned byte offset, so int and double tables can share it.
// Mechanism is the only code that knows the offsets.
//
// Reaction families. Every reaction has Arrhenius parameters and reactant and
// product stoichiometry. A reaction may additionally belong to AT MOST ONE of:
//   - third body (+M):  k = k_Arrhenius * M
//   - falloff (+M):     lnA/beta/EoverR of the reaction are k0 (LOW); fo_* holds k_inf
//   - PLOG:             lnA/beta/EoverR of the reaction are unused; plog_* replaces them
// Each family is a sorted list of reaction indices (*_rxn) plus per-entry data.
// Third-body efficiencies are stored as (eff - 1):  M = c_tot + sum_j (eff_j - 1) c_{k_j}.
// Units are OpenSMOKE++'s: kmol, m^3, s, K.

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>
#include <vector>

// Falloff blending function, stored in fo_type.
enum FalloffType : int {
  kFalloffLindemann = 0,  // F = 1
  kFalloffTroe      = 1,  // fo_par = (alpha, T***, T*, T**, 0); T** == 0 means "no T** term"
  kFalloffSRI       = 2,  // fo_par = (a, b, c, d, e); d = 1, e = 0 when not given
};

// Host-side input: one std::vector per table, in mechanism order. No CUDA and
// no OpenSMOKE++ here; an adapter (or anything else) fills it.
struct MechanismTables {
  int ns = 0;   // number of species
  int nr = 0;   // number of reactions

  // Arrhenius, all reactions: k = exp(lnA + beta ln T - EoverR / T)
  std::vector<double> lnA;      // [nr]
  std::vector<double> beta;     // [nr]
  std::vector<double> EoverR;   // [nr]  K

  // Stoichiometry, CSR over reactions: entries ptr[r] .. ptr[r+1]-1.
  std::vector<int>    reac_ptr; // [nr + 1], reac_ptr[0] == 0, non-decreasing
  std::vector<int>    reac_idx; // [reac_ptr[nr]], each in [0, ns)
  std::vector<double> reac_nu;  // [reac_ptr[nr]]
  std::vector<int>    prod_ptr; // [nr + 1]
  std::vector<int>    prod_idx; // [prod_ptr[nr]]
  std::vector<double> prod_nu;  // [prod_ptr[nr]]

  // 1: reverse rate from the equilibrium constant; 0: irreversible.
  std::vector<int>    reversible;  // [nr]

  // Third-body reactions (+M, not falloff). CSR over the ntb entries of tb_rxn.
  std::vector<int>    tb_rxn;   // [ntb] reaction index, strictly increasing
  std::vector<int>    tb_ptr;   // [ntb + 1]
  std::vector<int>    tb_idx;   // [tb_ptr[ntb]] species
  std::vector<double> tb_eff;   // [tb_ptr[ntb]] efficiency - 1

  // Falloff reactions (+M). k_inf here; k0 is the reaction's own lnA/beta/EoverR.
  std::vector<int>    fo_rxn;     // [nfo] reaction index, strictly increasing
  std::vector<int>    fo_type;    // [nfo] FalloffType
  std::vector<double> fo_lnA;     // [nfo] k_inf
  std::vector<double> fo_beta;    // [nfo]
  std::vector<double> fo_EoverR;  // [nfo] K
  std::vector<double> fo_par;     // [5 * nfo] (a, b, c, d, e) of falloff i at 5*i .. 5*i+4
  std::vector<int>    fo_ptr;     // [nfo + 1] efficiencies, CSR over falloff reactions
  std::vector<int>    fo_idx;     // [fo_ptr[nfo]] species
  std::vector<double> fo_eff;     // [fo_ptr[nfo]] efficiency - 1

  // PLOG reactions: each has pressure levels (increasing), each level one or
  // more Arrhenius sets whose rate constants are summed (CHEMKIN duplicates).
  std::vector<int>    plog_rxn;     // [nplog] reaction index, strictly increasing
  std::vector<int>    plog_ptr;     // [nplog + 1] -> levels; levels of PLOG i: plog_ptr[i] .. plog_ptr[i+1]-1
  std::vector<double> plog_lnP;     // [nlev] ln(P / Pa)
  std::vector<int>    plog_lev_ptr; // [nlev + 1] -> Arrhenius sets of each level
  std::vector<double> plog_lnA;     // [nset]
  std::vector<double> plog_beta;    // [nset]
  std::vector<double> plog_EoverR;  // [nset] K
};

// Non-owning view of a Mechanism's device memory, passed BY VALUE to kernels.
// Plain-old-data: never owns memory, no constructors/destructors. Valid only
// while the Mechanism it came from is alive. Field meanings: MechanismTables.
struct MechanismView {
  int ns, nr;
  int reac_nnz, prod_nnz;   // reac_ptr[nr], prod_ptr[nr]
  int ntb, tb_nnz;          // third body: reactions, efficiency entries
  int nfo, fo_nnz;          // falloff: reactions, efficiency entries
  int nplog, plog_nlev, plog_nset;  // PLOG: reactions, pressure levels, Arrhenius sets

  const double* __restrict__ lnA;     // [nr] store ln(A): k = exp(lnA + b lnT - E/RT)
  const double* __restrict__ beta;    // [nr]
  const double* __restrict__ EoverR;  // [nr]  E/R in K, pre-divided once on the host
  // Stoichiometry in CSR form: the products of reaction r are entries
  // prod_ptr[r] .. prod_ptr[r+1]-1. No fixed "max species per reaction".
  const int*    __restrict__ reac_ptr;  // [nr + 1]
  const int*    __restrict__ reac_idx;  // [reac_nnz]
  const double* __restrict__ reac_nu;   // [reac_nnz]
  const int*    __restrict__ prod_ptr;  // [nr + 1]
  const int*    __restrict__ prod_idx;  // [prod_nnz] species index
  const double* __restrict__ prod_nu;   // [prod_nnz] coefficient (may be non-integer)
  const int*    __restrict__ reversible; // [nr]

  const int*    __restrict__ tb_rxn;    // [ntb]
  const int*    __restrict__ tb_ptr;    // [ntb + 1]
  const int*    __restrict__ tb_idx;    // [tb_nnz]
  const double* __restrict__ tb_eff;    // [tb_nnz]

  const int*    __restrict__ fo_rxn;    // [nfo]
  const int*    __restrict__ fo_type;   // [nfo]
  const double* __restrict__ fo_lnA;    // [nfo]
  const double* __restrict__ fo_beta;   // [nfo]
  const double* __restrict__ fo_EoverR; // [nfo]
  const double* __restrict__ fo_par;    // [5 * nfo]
  const int*    __restrict__ fo_ptr;    // [nfo + 1]
  const int*    __restrict__ fo_idx;    // [fo_nnz]
  const double* __restrict__ fo_eff;    // [fo_nnz]

  const int*    __restrict__ plog_rxn;     // [nplog]
  const int*    __restrict__ plog_ptr;     // [nplog + 1]
  const double* __restrict__ plog_lnP;     // [plog_nlev]
  const int*    __restrict__ plog_lev_ptr; // [plog_nlev + 1]
  const double* __restrict__ plog_lnA;     // [plog_nset]
  const double* __restrict__ plog_beta;    // [plog_nset]
  const double* __restrict__ plog_EoverR;  // [plog_nset]
};
static_assert(std::is_trivially_copyable_v<MechanismView>,
              "MechanismView is passed by value to kernels");

// Owns the single device allocation holding all tables. The mechanism is
// static, so the constructor validates, allocates and uploads in one go;
// there is no separate upload(). Not copyable: it owns a device pointer.
class Mechanism {
public:
  // Throws std::invalid_argument if the tables are inconsistent (see .cu).
  explicit Mechanism(const MechanismTables& t);
  ~Mechanism();
  Mechanism(const Mechanism&) = delete;
  Mechanism& operator=(const Mechanism&) = delete;

  // Device pointers and sizes for a kernel launch.
  MechanismView view() const;

  // Size of the device allocation in bytes, including alignment padding.
  std::size_t bytes() const;

#ifdef CUSMOKE_WITH_OPENSMOKE
  //TODO initalize from opensmoke kinetic map directly (see test/test_mechload.cu)
#endif

private:
  MechanismView v_{};          // pointers into d_base_
  char* d_base_ = nullptr;     // the single device allocation
  std::size_t bytes_ = 0;
};
