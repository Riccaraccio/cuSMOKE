#pragma once
// Constant-pressure gas batch reactor on the GPU (M3.1): host interface of the
// right-hand side f(t, y) for a batch of states. Physics and clamping:
// ReactorDevice.cuh. Kernel: Reactor.cu.
#include "MechanismView.cuh"
#include "Radiation.h"
#include "ThermoView.cuh"
#include <cuda_runtime.h>

// f(t, y) for n states. Every pointer is on the device:
//   y, dy       [n * (ns+1)]  state-major: y[s*(ns+1) + k] = Y_k for k < ns,
//                             y[s*(ns+1) + ns] = T [K]; dy likewise (1/s, K/s)
//   P, rho, cp  [n]           per state: Pa, kg/m^3, J/(kg K) (rho and cp frozen
//                             over the step). rho = cp = nullptr: variable rho
//                             and cp, those of each state at this call
//                             (ReactorDevice.cuh); one null alone throws
//                             std::invalid_argument
//   rad                       the optically thin radiation in dT/dt (default
//                             off; ReactorDevice.cuh)
// No padding states: exactly n states, as in a CVODE vector. y is only read.
// Launches on `stream` and returns without synchronizing; n == 0 launches
// nothing.
void batch_rhs(double t, int n, const double* y, double* dy, const double* P, const double* rho,
               const double* cp, const MechanismView& m, const ThermoView& th,
               const Radiation& rad = {}, cudaStream_t stream = 0);
