#pragma once
// Batched gas-phase kinetics on the GPU (M1.4-M1.5): for every state of a
// batch, the species formation rates wdot and the heat release Q, from the
// mechanism and thermo tables already on the device. Implemented in
// Kinetics.cu; device formulas in KineticsDevice.cuh.
//
// Units are OpenSMOKE++'s: T [K], P [Pa], Y [-] in; wdot [kmol/m^3/s],
// Q [W/m^3] (positive when exothermic) out.
#include "BatchState.cuh"
#include "MechanismView.cuh"
#include "ThermoView.cuh"

// One thread per state: reads T, P, Y of states 0 .. b.n-1 and writes their
// wdot and Q into b (padding states are not touched). Launches on `stream`
// and returns without synchronizing: the results are ready once `stream` is
// synchronized (on the default stream, e.g. by BatchState::download). Throws
// std::invalid_argument if b.ns > 640, the largest compiled size of the
// per-thread arrays.
//
// q_out, optional (device memory, [nr * b.ld] doubles): rate of progress of
// reaction r in state s [kmol/m^3/s] at r*ld + s. For validation; nullptr in
// production.
void formation_rates(const BatchView& b, const MechanismView& m, const ThermoView& th,
                     double* q_out = nullptr, cudaStream_t stream = 0);
