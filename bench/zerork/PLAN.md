# Comparison with Zero-RK (plan, 2026-11-20)

Zero-RK (LLNL, <https://github.com/LLNL/zero-rk>) is the open-source code
closest to cuSMOKE: CVODE on many reactors, a CPU path and a GPU path, behind a
C API for CFD codes (`applications/cfd_plugin/`). This folder will hold the
driver, the build notes and the scripts of the comparison; nothing is built
yet. It starts after the M3.8 speedup curve (`bench/speedup_bench.sh`) is
done: don't build Zero-RK on the laptop while a benchmark runs there.

Three pairings, in this order:

| # | CPU / GPU | Reactor | Pair | Question |
|---|---|---|---|---|
| 1 | CPU | constant volume | OpenSMOKE++ BatchReactor (analytic `J`) vs Zero-RK CPU | How does the CPU code people use compare with the best open CPU solver? |
| 2 | CPU | constant pressure | Zero-RK CPU vs `make_reference` (cuSMOKE's CPU baseline) | How strong is the baseline the speedups are measured against? |
| 3 | GPU | constant pressure | Zero-RK GPU vs cuSMOKE options C and A | Does C beat the other GPU code, and its option B? |

Pairs 1 and 2 share Zero-RK CPU, so the three CPU codes end up on one scale.

## What Zero-RK is (from its source, `master`, read 2026-11-20)

Checked in `applications/cfd_plugin/`; "unverified" marks what was not read.

- **API** (`zerork_cfd_plugin.h`): `zerork_reactor_init`,
  `zerork_reactor_read_options_file`, `zerork_reactor_set_mechanism_files`
  (CHEMKIN mechanism + thermo), `zerork_reactor_load_mechanism`,
  `zerork_reactor_solve(n_cycle, time, dt, n_reactors, T, P, mf, handle)`
  with `mf[k*stride + j]` (reactor-major, as our datasets),
  `zerork_reactor_set_{int,double,string}_option`, `zerork_reactor_free`.
  The setters take the options-file names (the tester sets
  `constant_volume` that way). Units SI (`P` in Pa). Unverified: whether
  `T`, `P`, `mf` are overwritten in place.
- **Reactor**: `constant_volume` (default 1 = constant volume; 0 = constant
  pressure). At constant pressure the GPU RHS recomputes the density from
  `T, P, Y` and `cp` at every call (`reactor_constant_pressure_gpu.cu`): it
  is not our frozen-`rho`/`cp` chemistry step. `dpdt` advances `P`; leave it
  zero.
- **Integrator**: `integrator` 0 = CVODE (also Seulex, Sodex, Radau). Linear
  solver: `iterative` 1 (default) = SPGMR, left preconditioned by the
  reactor Jacobian (`ReactorJacobianSetupAndFactor`; SuperLU on the CPU
  probably, unverified); `dense` 1 + `iterative` 0 = dense direct; on the GPU
  with MAGMA, batched dense LU (`ZRKLinSol_MagmaDense`, one NEQ×NEQ block per
  reactor). `analytic` 1 (default). `cusolver_rf_manager.cu` is compiled in;
  where it is used is unverified.
- **GPU structure**: one CVODE over a group of reactors (`solver_cvode.cpp`:
  one `CVodeInit` on a state vector of `num_variables × num_reactors`,
  species-major `j*num_reactors + k`), so it shares option A's step size
  over the group. Groups: `sort_reactors` (default 1, by cost),
  `n_reactors_min` / `n_reactors_max` (options-file defaults 256 / 2048).
  That is option B of `docs/integrator-choice.md`, which we did not build.
- **Parallelism**: MPI ranks (`ENABLE_MPI`, default on), each on the CPU or a
  GPU, with load balancing (`load_balance`, `initial_gpu_multiplier`,
  `ZERORK_GPUS_PER_NODE`). No OpenMP in the plugin.
- **Tolerances**: `relative_tolerance` (default 1e-8),
  `absolute_tolerance` (default 1e-20), `abstol_dens`; `max_dt` 0.05,
  `max_steps` 5000. One absolute tolerance for every variable, temperature
  included (unverified), as OpenSMOKE++; `make_reference` has `atol_Y` and
  `atol_T`.
- **Build**: CMake ≥ 3.15. `ENABLE_GPU` (default off), `ENABLE_MAGMA`
  (default on with the GPU). `CMAKE_CUDA_ARCHITECTURES` defaults to 90: pass
  75 (laptop) or 80 (A30). The GPU library needs **SUNDIALS 5**
  (`SUNDIALS_VERSION` 2–5; nveccuda, MAGMA dense): it cannot share our
  SUNDIALS 7.9 install, so let Zero-RK build its own (or install 5.8 in a
  separate prefix). SuperLU, BLAS/LAPACK, MAGMA for the GPU. Whether
  SUNDIALS 5.8 builds with CUDA 12.6 is not known yet.

## OpenSMOKE++ BatchReactor (checked in `~/OpenSMOKEpp/source`)

- The analytic Jacobian exists only for `NonIsothermal-ConstantVolume`
  (`idealreactors/batch/BatchReactor_NonIsothermal_ConstantVolume.hpp:651`,
  `:754`); the constant-pressure one stops with "not yet available"
  (`BatchReactor_NonIsothermal_ConstantPressure.hpp:636-643`). This is why
  pair 1 is at constant volume.
- Switch: `@AnalyticalJacobian true` in the ODE parameters
  (`math/external-ode-solvers/ODE_Parameters.hpp:238`). A `@SparseSolver`
  other than `none` forces it on; any `@OdeSolver` other than `OpenSMOKE`
  forces it off.

## Common ground for every pair

1. **Same states.** The datasets of `tests/batch_dataset.h` (cold, ignition,
   burning, mixed, the Fatehi cells) and the calibration sweep of
   `bench/opensmoke_calibration.sh` (fresh mixture, `T0` over a range).
2. **Same mechanism.** Zero-RK reads the CHEMKIN files of
   `tests/kinetics/<mech>/`; OpenSMOKE++ and cuSMOKE the preprocessed
   `kinetics-compiled/`. Map species by name (the orders may differ).
   **Parity first**: at rtol 1e-12, Zero-RK and OpenSMOKE++ must agree on the
   end states of a constant-volume batch, before any timing. Most likely to
   differ: PLOG, Troe/SRI, duplicates, third-body efficiencies (CRECK).
3. **Error against time, not time at equal rtol.** The codes scale their
   error norms differently, so the same nominal rtol is not the same
   accuracy. Sweep rtol 1e-4 to 1e-10 (as `bench/analytic_sweep.sh`) and plot
   the error in tolerance units against wall time.
4. **Each code against a tight run of its own model.** cuSMOKE and
   `make_reference` freeze `rho` and `cp` over `dt`; Zero-RK and OpenSMOKE++
   update them. Measure cuSMOKE and `make_reference` against the existing
   tight reference, Zero-RK and OpenSMOKE++ against Zero-RK at rtol 1e-12 (or
   OpenSMOKE++, if parity holds), and report the model difference (end `T`
   and the main species) once, in its own table.
5. **Each code in its recommended setup**, its options written into the CSV.
   Also one run of Zero-RK with dense direct linear algebra, to tell the
   algorithm from the implementation.
6. **Same cores.** Serial against serial; then the same number of cores
   (OpenMP threads for `make_reference`, MPI ranks for Zero-RK).
7. **Only the solve is timed**: no mechanism parsing, no setup, as
   `CUDA_MODULE_LOADING=EAGER` does for cuSMOKE.

## Pair 1: OpenSMOKE++ vs Zero-RK CPU, constant volume

- OpenSMOKE++: `NonIsothermal-ConstantVolume`, `@OdeSolver OpenSMOKE`,
  `@AnalyticalJacobian true`; dense, then a `@SparseSolver` if the build has
  one beyond Eigen's (SuperLU, UMFPACK, MKL Pardiso). Also the
  finite-difference `J`, to see what the analytic one buys.
- Zero-RK CPU: `constant_volume 1`, defaults (SPGMR + preconditioner), then
  dense direct; one rank.
- Where: extend `bench/opensmoke_calibration.sh` (uncommitted in the main
  checkout as of 2026-11-20) with `--type cv|cp`, `--analytic 1`,
  `--sparse-solver S`, and a Zero-RK run on the same sweep.

## Pair 2: Zero-RK CPU vs `make_reference`, constant pressure

- Zero-RK CPU: `constant_volume 0`, defaults and dense direct.
- `make_reference`: its best setup (`Y >= 0` constrained, as
  `cpu_cvode_nonneg`), serial and on T threads.
- Expected: `make_reference` (dense LU, difference-quotient `J`) loses, by
  little on H2/CO and by a lot on CRECK 368/621, where its LU grows as `n³`.
  If so, the speedup plots get one more line: GPU over the fastest CPU code.

## Pair 3: Zero-RK GPU vs cuSMOKE C and A, constant pressure

- A30 (sm_80), Release; laptop only for a smoke test (FP64 at 1:32, 4 GB).
- Zero-RK GPU only (one rank, `gpu` on, no CPU ranks), defaults; then MAGMA
  dense direct; then `n_reactors_max` swept (256 to 16,384) with and without
  `sort_reactors`. The hybrid CPU + GPU run (MPI over the node) is its own
  data point, against cuSMOKE plus nothing on the CPU: say so.
- cuSMOKE: C (warp-per-state, age 20) and A (fused setup), the defaults.
- Same N range, mechanisms and batches as `bench/speedup_bench.sh`; plus the
  Fatehi replays.

### What we expect (hypotheses for the bench to test, no numbers)

1. **Zero-RK GPU behaves like option A on each group, so the step inflation
   `I` is the axis.** On the synthetic ignition and burning batches, A's `I`
   is 14 to 18 (`docs/integrator-choice.md`); sorting by cost and groups of
   at most 2048 should lower it for Zero-RK. Expected: Zero-RK ahead of A on
   the mixed and ignition batches at large N, behind C there, because C has
   no `I`.
2. **On homogeneous work (Fatehi cells, `I` 2 to 3.4) the per-step cost
   decides.** There A and C are within 16% of each other (job 662801), and
   Zero-RK's RHS kernels (`*_mr_dev`, species-major over reactors, coalesced)
   may be faster than ours; this is the case most likely to go to Zero-RK.
3. **Large mechanisms favour cuSMOKE's sparse direct LU** over a batched dense
   LU (`n³` work and `n²` memory per reactor: on CRECK 621 about 3 MB of `J`
   per reactor, so `n_reactors_max` must stay small on a 24 GB A30). Zero-RK's
   default is not dense but SPGMR with a factored preconditioner, whose GPU
   implementation is unverified: this expectation holds only if the
   preconditioner is dense or on the CPU.
4. **Memory**: like A, Zero-RK keeps per-reactor state for a whole group; C's
   does not grow with N. At CRECK 368/621 and 16,000 states, Zero-RK's group
   size will be capped by memory.
5. **Accuracy**: at the same nominal rtol the errors will differ (norms,
   physics); only the error-against-time plots compare them.

## Steps

1. [x] Build Zero-RK CPU on the laptop (`-j2`), with its own SUNDIALS 5
       (2026-11-20, `BUILD.md`): 145/145 of its tests pass, its
       `cfd_plugin_tester` example reproduces `outputs.ref`, and
       `tester_example.sh` runs it on our hydrogen and GRI CHEMKIN files.
       Required in every options file: `preconditioner_threshold`, or the
       plugin silently ignores the whole file.
2. [x] `bench/zerork/zerork_batch.cpp` (plumbing, 2026-11-20): reads a
       dataset, maps species by name, calls `zerork_reactor_solve`, writes
       `y1` as a dataset, prints the solve time. Its own CMake project
       (`bench/zerork/CMakeLists.txt`, `-DZERORK_ROOT=`), not an option of
       cuSMOKE's.
3. [~] Parity: Zero-RK vs OpenSMOKE++ at constant volume, rtol 1e-12. GRI
       done (RESULTS.md): the codes differ by three constants (calorie,
       atomic masses, R); with OpenSMOKE++'s patched in, they agree to
       1.9e-9 K median. To do: H2/CO and the CRECK mechanisms (PLOG).
4. [x] Pair 1, closed 2026-11-23 (the user: "it's enough"). Laptop: GRI
       (OpenSMOKE++ with its analytic J fastest from rtol 1e-6 to 1e-10),
       CRECK 114 (Zero-RK sparse fastest from rtol 1e-8 down; OpenSMOKE++'s
       Eigen sparse solvers and Pardiso slower than its dense LU). Cluster,
       job 664709 (RESULTS.md): Zero-RK 1.3-1.8 times faster on CRECK 368,
       1.9-2.6 on CRECK 621, 1.6 on CRECK 114 at rtol 1e-10, accuracy
       comparable. Not done, by choice: OpenSMOKE++'s times on H2, GRI and the
       smaller CRECK 114 runs on the cluster (start-up noise; would need a
       timer inside a patched BatchReactor.cpp), plots.
5. [ ] Pair 2: Zero-RK CPU in `bench/speedup_bench.sh` as one more CPU
       column, rtol sweep, model-difference table.
6. [~] Zero-RK GPU build: laptop (sm_75) smoke test, then bovisa3 (sm_80,
       deployed by rsync as the CPU build), MAGMA included.
       `build_zerork_gpu.sh` (2026-11-23). Laptop built 2026-11-23
       (`~/opt/zerork-gpu`): the MAGMA dense paths run on the GPU, Zero-RK's
       default sparse GPU path (cuSolverRf) segfaults, in its own example
       too (BUILD.md, "GPU"). Cluster built 2026-11-23 (`$R/gpu`, sm_80).
7. [~] Pair 3 on the A30: speedup curve, `n_reactors_max` sweep, Fatehi
       replays, error against time. Prepared 2026-11-23: `zerork_batch --gpu`,
       `zerork_gpu_bench.sh`, `dataset_head.py`, `analyze_gpu.py`,
       `sge_zrk_gpu.sh` (`MODE=curve`, `MODE=accuracy`), on the M3.8 pools of
       job 664416 (BUILD.md, "Pair 3 tools"). Plumbing checked on the laptop
       with the CPU build, then with the GPU build (GRI, N up to 300); not
       run on the A30 yet.
8. [ ] Write up in `docs/zerork.md`; the M3.8 plots get the Zero-RK lines.

## Risks

- SUNDIALS 5 + CUDA 12.6 + MAGMA may not build as is (Zero-RK's GPU path
  pins SUNDIALS 5).
- Mechanism parity on CRECK may need fixes on either side before any timing
  means something.
- Zero-RK uses a fast `exp` by default (`ZERORK_EXP_LIBC=OFF`): if the parity
  check stalls above ~1e-10, use a second build with libc's `exp`.
- Zero-RK's defaults are tuned for its CFD use (tolerances 1e-8 / 1e-20,
  `max_dt` 0.05): set every option explicitly and record it.
