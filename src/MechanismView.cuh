#pragma once
// Read-only mechanism data on the GPU (M1.2). Layout: docs/layout.md.
//
// MechanismTables (host std::vectors) --Mechanism(tables)--> one device
// allocation --view()--> MechanismView, passed by value to kernels.
//
// The device buffer holds every table back to back, each starting at a
// 256-byte-aligned byte offset, so int and double tables can share it.
// Mechanism is the only code that knows the offsets. The reaction-family
// conventions are documented in MechanismTables.h.

#include "MechanismTables.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

// Non-owning view of a Mechanism's device memory, passed BY VALUE to kernels.
// Plain-old-data: never owns memory, no constructors/destructors. Valid only
// while the Mechanism it came from is alive. Field meanings: MechanismTables.
struct MechanismView {
  int ns, nr;
  int reac_nnz, prod_nnz;           // reac_ptr[nr], prod_ptr[nr]
  int ntb, tb_nnz;                  // third body: reactions, efficiency entries
  int nfo, fo_nnz;                  // falloff: reactions, efficiency entries
  int nplog, plog_nlev, plog_nset;  // PLOG: reactions, pressure levels, Arrhenius sets

  const double* __restrict__ lnA;     // [nr] store ln(A): k = exp(lnA + b lnT - E/RT)
  const double* __restrict__ beta;    // [nr]
  const double* __restrict__ EoverR;  // [nr]  E/R in K, pre-divided once on the host
  // Stoichiometry in CSR form: the products of reaction r are entries
  // prod_ptr[r] .. prod_ptr[r+1]-1. No fixed "max species per reaction".
  const int* __restrict__ reac_ptr;    // [nr + 1]
  const int* __restrict__ reac_idx;    // [reac_nnz]
  const double* __restrict__ reac_nu;  // [reac_nnz]
  const int* __restrict__ prod_ptr;    // [nr + 1]
  const int* __restrict__ prod_idx;    // [prod_nnz] species index
  const double* __restrict__ prod_nu;  // [prod_nnz] coefficient (may be non-integer)
  const int* __restrict__ reversible;  // [nr]

  const int* __restrict__ tb_rxn;     // [ntb]
  const int* __restrict__ tb_ptr;     // [ntb + 1]
  const int* __restrict__ tb_idx;     // [tb_nnz]
  const double* __restrict__ tb_eff;  // [tb_nnz]

  const int* __restrict__ fo_rxn;        // [nfo]
  const int* __restrict__ fo_type;       // [nfo]
  const double* __restrict__ fo_lnA;     // [nfo]
  const double* __restrict__ fo_beta;    // [nfo]
  const double* __restrict__ fo_EoverR;  // [nfo]
  const double* __restrict__ fo_par;     // [5 * nfo]
  const int* __restrict__ fo_ptr;        // [nfo + 1]
  const int* __restrict__ fo_idx;        // [fo_nnz]
  const double* __restrict__ fo_eff;     // [fo_nnz]

  const int* __restrict__ plog_rxn;        // [nplog]
  const int* __restrict__ plog_ptr;        // [nplog + 1]
  const double* __restrict__ plog_lnP;     // [plog_nlev]
  const int* __restrict__ plog_lev_ptr;    // [plog_nlev + 1]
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

private:
  MechanismView v_{};       // pointers into d_base_
  char* d_base_ = nullptr;  // the single device allocation
  std::size_t bytes_ = 0;
};
