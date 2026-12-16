# Comparison with Zero-RK

Zero-RK (LLNL, <https://github.com/LLNL/zero-rk>) is the open-source code
closest to cuSMOKE: CVODE on many reactors, a CPU path and a GPU path, behind a
C API for CFD codes (`applications/cfd_plugin/`). This folder holds the driver,
the build notes (`BUILD.md`) and the scripts of the comparison.

| # | CPU / GPU | Reactor | Pair | Status |
|---|---|---|---|---|
| 1 | CPU | constant volume | OpenSMOKE++ BatchReactor (analytic `J`) vs Zero-RK CPU | done, below |
| 2 | CPU | constant pressure | Zero-RK CPU vs `make_reference` (cuSMOKE's CPU baseline) | not run |
| 3 | GPU | constant pressure | Zero-RK GPU vs cuSMOKE options C and A | run on the A30, data in `bench/results/zrk_gpu/`, not written up |

Raw data in `bench/results/osm_vs_zrk_*` and `bench/results/zrk_gpu/`
(git-ignored).

## Files

| File | Role |
|---|---|
| `zerork_batch.cpp`, `CMakeLists.txt` | Driver: reads a dataset, maps species by name, calls `zerork_reactor_solve`, writes `y1` as a dataset, prints the solve time. Its own CMake project (`-DZERORK_ROOT=`) |
| `opensmoke_vs_zerork.sh`, `sge_osm_vs_zrk.sh`, `analyze_cluster.py` | Pair 1, laptop and cluster |
| `zerork_gpu_bench.sh`, `sge_zrk_gpu.sh`, `dataset_head.py`, `analyze_gpu.py` | Pair 3 (`BUILD.md`, "Pair 3 tools") |
| `build_zerork_*.sh`, `build_opensmoke_cluster.sh`, `cluster_env.sh`, `tester_example.sh` | Builds (`BUILD.md`) |
| `make_parity_source.py`, `match_opensmoke_calorie.py` | Zero-RK with OpenSMOKE++'s constants ("Parity") |

## What Zero-RK is

From its source (`master`, `applications/cfd_plugin/`):

- **API** (`zerork_cfd_plugin.h`): `zerork_reactor_init`, options file or
  `zerork_reactor_set_{int,double,string}_option`, CHEMKIN mechanism + thermo,
  `zerork_reactor_solve(n_cycle, time, dt, n_reactors, T, P, mf, handle)` with
  `mf[k*stride + j]` (reactor-major, as our datasets). SI units.
- **Reactor**: `constant_volume` 1 (default) or 0. At constant pressure the RHS
  recomputes the density and `cp` at every call: not cuSMOKE's frozen-`rho`/`cp`
  chemistry step.
- **Integrator**: CVODE (also Seulex, Sodex, Radau). Linear solver: SPGMR left
  preconditioned by a thresholded sparse reactor Jacobian (default), or dense
  direct; on the GPU with MAGMA, batched dense LU. Analytic Jacobian by default.
- **GPU structure**: one CVODE over a group of reactors (species-major
  `j*num_reactors + k`), so it shares option A's step size over the group;
  groups sorted by cost (`sort_reactors`, `n_reactors_min` / `n_reactors_max`,
  256 / 2048). That is option B of `docs/integrator-choice.md`, which cuSMOKE
  did not build. Its default sparse GPU path (cuSolverRf) segfaults on our
  builds, in its own example too; the MAGMA dense paths run (`BUILD.md`, "GPU").
- **Parallelism**: MPI ranks, each on the CPU or a GPU, with load balancing. No
  OpenMP.
- **Tolerances**: `relative_tolerance` (1e-8), `absolute_tolerance` (1e-20), one
  absolute tolerance for every variable. Set every option explicitly: the
  defaults are tuned for its CFD use. Every options file needs
  `preconditioner_threshold`, or the plugin silently ignores the whole file.
- **Build**: the GPU library needs SUNDIALS 5, so Zero-RK builds its own
  (`BUILD.md`).

OpenSMOKE++'s BatchReactor has an analytic Jacobian only at constant volume
(`BatchReactor_NonIsothermal_ConstantVolume.hpp`; the constant-pressure one
stops with "not yet available"), which is why pair 1 is at constant volume.
`@AnalyticalJacobian true` turns it on.

## Method

1. **Same states and mechanism.** Zero-RK reads the CHEMKIN files of
   `tests/kinetics/<mech>/`, OpenSMOKE++ and cuSMOKE the preprocessed
   `kinetics-compiled/`; species are mapped by name.
2. **Parity first**: at rtol 1e-12 the codes must agree on the end states
   before any timing ("Parity").
3. **Each code against a tight run of its own model.** The codes scale their
   error norms differently, and cuSMOKE freezes `rho` and `cp` over `dt` while
   Zero-RK and OpenSMOKE++ update them, so each is measured against its own run
   at rtol 1e-12, and the model difference is reported once.
4. **Only the solve is timed**: no mechanism parsing or setup.

## Pair 1: OpenSMOKE++ against Zero-RK CPU, constant volume

Fresh stoichiometric fuel/air, T0 1000-1600 K, 1 atm, dt 1 ms, atol 1e-12.
Zero-RK sparse is its default; OpenSMOKE++ with its analytic Jacobian is its
fastest setup (MKL build).

**Cluster** (job 664709, node-c-1, EPYC 9684X, 16 cores bound; the node busy
with other jobs), time per state, wall time of the batch / N. OpenSMOKE++'s time
is a process time minus a start-up run, which varied from 0.3 to 21 s on this
node; only runs where its net time is at least 5 times its start-up are kept,
which leaves out H2, GRI and the smaller CRECK 114 runs.

| Mechanism | N | P | rtol | Zero-RK sparse | OpenSMOKE++ analytic | OpenSMOKE++ / Zero-RK |
|---|---|---|---|---|---|---|
| CRECK 114 | 160 | 1 | 1e-10 | 30.84 ms | 51.62 ms | 1.67 |
| CRECK 114 | 16000 | 16 | 1e-10 | 2.03 ms | 3.19 ms | 1.57 |
| CRECK 368 | 160 | 1 | 1e-6 | 105.92 ms | 146.13 ms | 1.38 |
| CRECK 368 | 160 | 1 | 1e-8 | 128.52 ms | 233.57 ms | 1.82 |
| CRECK 368 | 160 | 1 | 1e-10 | 147.25 ms | 265.63 ms | 1.80 |
| CRECK 368 | 1600 | 16 | 1e-10 | 9.73 ms | 19.77 ms | 2.03 |
| CRECK 368 | 16000 | 16 | 1e-6 | 7.03 ms | 9.24 ms | 1.31 |
| CRECK 368 | 16000 | 16 | 1e-8 | 9.26 ms | 15.35 ms | 1.66 |
| CRECK 368 | 16000 | 16 | 1e-10 | 10.57 ms | 19.39 ms | 1.84 |
| CRECK 621 | 160 | 1 | 1e-6 | 234.06 ms | 454.21 ms | 1.94 |
| CRECK 621 | 160 | 1 | 1e-8 | 273.45 ms | 620.87 ms | 2.27 |
| CRECK 621 | 160 | 1 | 1e-10 | 312.30 ms | 762.03 ms | 2.44 |
| CRECK 621 | 1600 | 16 | 1e-8 | 21.96 ms | 52.48 ms | 2.39 |
| CRECK 621 | 1600 | 16 | 1e-10 | 22.67 ms | 59.42 ms | 2.62 |

**Laptop** (i7-1065G7, one core per run, fastest of 3; load not controlled, so
ratios within a run are fair, absolute times less so):

| rtol | GRI: OpenSMOKE++ analytic | GRI: Zero-RK dense | GRI: Zero-RK sparse | CRECK 114: OpenSMOKE++ analytic | CRECK 114: Zero-RK dense | CRECK 114: Zero-RK sparse |
|---|---|---|---|---|---|---|
| 1e-6 | **4.22 ms** | 5.41 ms | 7.53 ms | **17.3 ms** | 43.2 ms | 25.8 ms |
| 1e-8 | **5.43 ms** | 6.67 ms | 8.12 ms | 37.3 ms | 51.9 ms | **32.3 ms** |
| 1e-10 | **6.07 ms** | 7.18 ms | 9.66 ms | 45.9 ms | 64.1 ms | **36.0 ms** |
| 1e-12 | 17.04 ms | **11.48 ms** | 16.21 ms | 121.6 ms | 94.5 ms | **63.5 ms** |

- **The order flips with the mechanism's size.** On GRI, OpenSMOKE++ with its
  analytic Jacobian is the fastest from rtol 1e-6 to 1e-10 (Zero-RK dense
  1.2-1.3 times slower, sparse 1.5-1.8). On CRECK 114 Zero-RK sparse overtakes
  it from rtol 1e-8 down; on CRECK 368 and 621 Zero-RK is faster at every rtol,
  1.3-1.8 and 1.9-2.6 times, and the gap grows as rtol tightens.
- Zero-RK's sparse path is slower than its dense one at 53 species and 1.5-1.8
  times faster at 114. OpenSMOKE++'s Eigen sparse solvers and Pardiso are slower
  than its dense LU at 114 species. The analytic Jacobian saves OpenSMOKE++
  10-28% on GRI.
- **Accuracy is comparable** at equal rtol: medians over states, in each run's
  tolerance units against its own code's tight run, within 1.6 times on GRI;
  CRECK 368 Zero-RK 8.0, 20.3, 28.0 at rtol 1e-6, 1e-8, 1e-10 against
  OpenSMOKE++ 9.2, 33.2, 67.6; CRECK 621 18.2, 33.6, 59.2 against 12.1, 28.5,
  94.0. Every code's maximum (1e3 to 1e5) is on the states that ignite at the
  end of `dt`.
- Both use 16 cores well (CRECK 368: Zero-RK 15.1 times, OpenSMOKE++ 15.8 times
  from 1 to 16 cores). Zero-RK on 1 and 16 ranks gives bit-identical states.

## Parity

At rtol 1e-12, stock Zero-RK and OpenSMOKE++ differed by a median 1.5e-4 K and up
to 28.7 K at the end of `dt` (GRI, 1000 states): not the solvers, three constants.

| Constant | OpenSMOKE++ (and cuSMOKE) | Zero-RK, CHEMKIN | Effect |
|---|---|---|---|
| calorie in activation energies | 4.18443 J/cal | 4.184 J/cal | every E/R 1.03e-4 larger |
| atomic masses H, C, N, O | 1.008, 12.011, 14.007, 15.999 | 1.00794, 12.0107, 14.0067, 15.9994 | MW 2e-5 to 6e-5 |
| gas constant | 8314.4621 | 8314.462618 | 6.2e-8 |

With OpenSMOKE++'s constants patched into Zero-RK (`make_parity_source.py`,
`BUILD.md`, "Two more CPU builds") the two agree on GRI to 1.9e-9 K (median) and
2.3e-6 K (largest), mass fractions to 3.1e-10; on CRECK 114 (1037 PLOG
reactions) to 2.75e-9 K median, 1.4e-4 K largest (a state igniting at the end of
`dt`), mass fractions to 3.5e-8. cuSMOKE uses OpenSMOKE++'s tables, so the same
holds against cuSMOKE. Cross-code accuracy needs the parity build; timings use
stock Zero-RK (the constants do not change the work).

The calorie of OpenSMOKE++ (4.18443 J/cal) is not one of the standard ones
(thermochemical 4.184, international 4.1868): it is a property of OpenSMOKE++,
inherited by every code that reads its preprocessed tables.
