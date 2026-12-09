#pragma once
// Transport fits on the GPU (Phase 2, GPU transport for the premixed flame).
//
// TransportTables (host std::vectors) --Transport(tables)--> one device
// allocation --view()--> TransportView, passed by value to kernels. Fit
// layout and formulas: TransportTables.h.

#include "TransportTables.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

// Non-owning view of a Transport's device memory, passed BY VALUE to kernels.
struct TransportView {
  int ns;
  int nl;  // light species (thermal diffusion ratios)

  const double* __restrict__ MW;          // [ns] kg/kmol
  const double* __restrict__ lambda_fit;  // [4 ns]
  const double* __restrict__ diff_fit;    // [4 ns ns], symmetric
  const int* __restrict__ light;          // [nl]
  const double* __restrict__ teta_fit;    // [4 nl ns]
};
static_assert(std::is_trivially_copyable_v<TransportView>,
              "TransportView is passed by value to kernels");

// Owns the single device allocation holding the transport fits. Not copyable.
class Transport {
public:
  // Throws std::invalid_argument if the tables are inconsistent (see .cu).
  explicit Transport(const TransportTables& t);
  ~Transport();
  Transport(const Transport&) = delete;
  Transport& operator=(const Transport&) = delete;

  TransportView view() const { return v_; }
  std::size_t bytes() const { return bytes_; }

private:
  TransportView v_{};
  char* d_base_ = nullptr;
  std::size_t bytes_ = 0;
};
