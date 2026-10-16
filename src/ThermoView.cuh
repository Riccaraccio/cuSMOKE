#pragma once
// Species thermodynamic data on the GPU (M1.3). Layout: docs/layout.md.
//
// ThermoTables (host std::vectors) --Thermo(tables)--> one device allocation
// --view()--> ThermoView, passed by value to kernels. Coefficient layout and
// the T_mid rule are documented in ThermoTables.h.

#include "ThermoTables.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

// Non-owning view of a Thermo's device memory, passed BY VALUE to kernels.
// Plain-old-data: never owns memory, no constructors/destructors. Valid only
// while the Thermo it came from is alive. Field meanings: ThermoTables.
struct ThermoView {
  int ns;

  const double* __restrict__ nasa_low;   // [7 * ns] a1..a7 of species k at 7*k, T <= T_mid
  const double* __restrict__ nasa_high;  // [7 * ns] a1..a7 of species k at 7*k, T > T_mid
  const double* __restrict__ T_low;      // [ns] K
  const double* __restrict__ T_mid;      // [ns] K
  const double* __restrict__ T_high;     // [ns] K
  const double* __restrict__ MW;         // [ns] kg/kmol
};
static_assert(std::is_trivially_copyable_v<ThermoView>,
              "ThermoView is passed by value to kernels");

// Owns the single device allocation holding all thermo tables. The data is
// static, so the constructor validates, allocates and uploads in one go.
// Not copyable: it owns a device pointer.
class Thermo {
public:
  // Throws std::invalid_argument if the tables are inconsistent (see .cu).
  explicit Thermo(const ThermoTables& t);
  ~Thermo();
  Thermo(const Thermo&) = delete;
  Thermo& operator=(const Thermo&) = delete;

  // Device pointers and sizes for a kernel launch.
  ThermoView view() const;

  // Size of the device allocation in bytes, including alignment padding.
  std::size_t bytes() const;

private:
  ThermoView v_{};          // pointers into d_base_
  char* d_base_ = nullptr;  // the single device allocation
  std::size_t bytes_ = 0;
};
