#pragma once
// GPU transport properties (Phase 2): what OpenSMOKE++'s
// TransportPropertiesMap_CHEMKIN gives the premixed flame, for a batch of
// states. docs/flame-transport.md, "GPU transport".
//
// Per state (T, P, Y), with X the mole fractions from Y as given:
//   lambda    mixture thermal conductivity [W/(m K)], ThermalConductivity
//   gamma_k   mixture-averaged diffusion coefficients [m^2/s],
//             MassDiffusionCoefficients (no bundling)
//   theta_l   thermal diffusion ratios of the light species,
//             ThermalDiffusionRatios (entry light[l] of OpenSMOKE++'s array)
//
// Runs of consecutive states with bitwise equal T and P (a flame Jacobian's
// columns at one grid point) share their 1/D_kj matrix: it is computed once
// per run and multiplied by the run's mole fractions as a matrix product.
// Other states compute 1/D_kj on the fly. Both paths give the same bits for
// the same state (Transport.cu), so a state's result never depends on its
// neighbours in the batch.

#include "TransportView.cuh"

#include <cstddef>
#include <vector>

// Device scratch of transport_properties; grows on demand, never shrinks.
class TransportWorkspace {
public:
  TransportWorkspace() = default;
  ~TransportWorkspace();
  TransportWorkspace(const TransportWorkspace&) = delete;
  TransportWorkspace& operator=(const TransportWorkspace&) = delete;

  std::size_t device_bytes() const;

  // Counters of the last call.
  int groups = 0;          // runs of equal (T, P) that took the matrix path
  int grouped_states = 0;  // states in them
  int single_states = 0;   // states that took the per-state path

  // Internal: grows the buffer to hold count elements of T.
  template <class T>
  T* grow(int which, std::size_t count);

private:
  static constexpr int nbuf = 6;
  void* p_[nbuf] = {};
  std::size_t bytes_[nbuf] = {};
};

// Transport properties of n states on the device, on the default stream
// (returns after queuing the kernels; the caller synchronizes).
//   y_d      [n (ns+1)] device: Y_k for k < ns, T in slot ns (cuSMOKE's batch layout)
//   P_d      [n] device, Pa
//   y_h, P_h the same on the host (only T and P are read: to find the runs)
//   lambda_d [n] device out
//   gamma_d  [n ns] device out
//   teta_d   [n nl] device out, or nullptr
// group_min: shortest run that takes the matrix path (results do not depend on
// it). matrix_bytes: the most device memory the run matrices may take at once.
// Throws std::runtime_error if device memory runs out.
void transport_properties(const TransportView& tv, int n, const double* y_d, const double* P_d,
                          const double* y_h, const double* P_h, double* lambda_d, double* gamma_d,
                          double* teta_d, TransportWorkspace& ws, int group_min = 8,
                          std::size_t matrix_bytes = std::size_t(256) << 20);
