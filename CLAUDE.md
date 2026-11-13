# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

cuSMOKE is a standalone CUDA library for batched chemistry: many states `(T, P, Y[Ns])` in,
species formation rates and heat release out (Phase 1), then batched stiff
integration of many batch reactors with SUNDIALS CVODE (Phase 3). Consumers, in
order: the premixed flame 1D (Phase 2), a GPU batch reactor (Phase 3), and the
Basilisk chemistry step through a C API (Phase 4). Validated against OpenSMOKE++ and benchmarked against
its CPU OpenMP sweep. Roadmap: `~/CUDA_SUMMER_PROJECT_PLAN.md`.

The user writes the CUDA kernels; this project is for learning. Plumbing (parsers,
CPU references, harnesses, scripts, the C API) may be written on request. Don't
write finished kernels for milestone deliverables; review and explain instead.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # add -DCMAKE_CUDA_COMPILER=... if nvcc is not on PATH
cmake --build build -j
ctest --test-dir build --output-on-failure
ctest --test-dir build -R roundtrip --output-on-failure   # one test, by CTest name
ctest --test-dir build -R _gri30 --output-on-failure     # every test of one mechanism
bench/run_bench.sh build                                  # CPU vs GPU timing, see bench/README.md
```

Run `ctest` after every change. Each test executable returns non-zero on failure.
`-DCUSMOKE_USE_SUNDIALS=ON -DSUNDIALS_ROOT=<prefix>` (default OFF) adds the SUNDIALS CVODE integration (Phase 3): `test_sundials`, `make_reference` (M3.2 reference datasets) and `cusmoke_cvode` (M3.3); SUNDIALS must be built with CUDA, 32-bit indices and static libraries (`docs/sundials.md`).
With `CUSMOKE_WITH_OPENSMOKE=ON` (the default), configure needs OpenSMOKE++ (`-DOpenSMOKEpp_ROOT=...` or the env var of that name), Eigen3 and Boost (filesystem, regex); the `opensmoke` INTERFACE target carries them. `-DCUSMOKE_WITH_OPENSMOKE=OFF` builds the core library and the OpenSMOKE++-free tests only.
The default architecture is `75`; pass `-DCMAKE_CUDA_ARCHITECTURES="..."` for other GPUs.
The configure step prints `cuSMOKE: nvcc <version> at <path>`; check it to confirm which toolkit was picked up.

## Architecture

- `src/` holds the internal CUDA headers and sources and builds the static library `cusmoke`.
  `include/cusmoke/` is the CUDA-free public interface (still empty).
  Internal headers are a PRIVATE include directory, so a test that uses internal classes must add `src/` to its own includes (see `test_roundtrip` in `CMakeLists.txt`).
- `cusmoke_flags` (INTERFACE target) carries the shared compile flags, the `include/` path and static cudart. Link every new target to it, directly or through `cusmoke`.
- `BatchState` (`src/BatchState.cuh`) owns a single device allocation holding all per-state arrays as SoA rows of `ld` doubles: `[T | P | Y | wdot | Q]`.
  Callers pass AoS (`Y[s*ns + k]`). `upload`/`download` repack on the host through staging buffers allocated once.
  Kernels receive a `BatchView`, a trivially copyable struct of raw pointers and sizes, passed by value.
- `ld` is `n` rounded up to a multiple of 32. Padding states `n..ld-1` hold a benign valid state (T = 1000 K, P = 1 atm, Y = 1/ns), so kernels may compute them without producing inf/NaN.
  Compute device indices in `size_t` (`k*ld + s` overflows `int` at CRECK scale).
- `Mechanism` (`src/MechanismView.cuh`) takes a `MechanismTables` (`src/MechanismTables.h`, CUDA-free host vectors) and owns one device allocation holding all mechanism tables (Arrhenius, stoichiometry CSR, third body, falloff, PLOG) at 256-byte-aligned byte offsets; kernels receive a `MechanismView`. Layout and conventions: `docs/layout.md`.
- `Thermo` (`src/ThermoView.cuh`) does the same for the NASA-7 species tables (`src/ThermoTables.h`); kernels receive a `ThermoView`. `src/DeviceTables.h` holds the shared packing (`append`, `at`) and validation helpers.
- `formation_rates` (`src/Kinetics.cuh`, kernel in `src/Kinetics.cu`) computes `wdot` and `Q` for every state of a `BatchView`, thread-per-state, from a `MechanismView` and a `ThermoView`; the device formulas are in `src/KineticsDevice.cuh`, whose `state_formation_rates` evaluates one whole state through pointers and strides, so other kernels (the reactor RHS) can call it with their own layout. Checked against OpenSMOKE++ by `tests/test_kineticsload.cpp` (GPU side in `tests/kinetics_eval.cu`). Design: `docs/layout.md`, "Kinetics evaluation".
  The block size comes from `block_size_for` (`src/LaunchConfig.cuh`, shared by every thread-per-state kernel; wave-aware, from the occupancy API and SM count, queried once per kernel and device and cached; checked by `tests/test_launch_config.cu`). Nsight findings and before/after numbers: `docs/profiling.md`.
- `batch_rhs` (`src/Reactor.cuh`, kernel in `src/Reactor.cu`) is the constant-pressure batch-reactor RHS `f(t, y)` for every Phase 3 integrator: state-major `y[s*(ns+1) + k]` with T last, per-state `P`, `rho`, `cp`, no padding states (a CVODE vector), launched on the caller's stream. Device formulas and bounds in `src/ReactorDevice.cuh` (`T` clamped to [200, 5000] K, `Y_k <= 1`, no lower bound on `Y_k` since 2026-11-04: signed concentrations; the CPU twins follow), which calls `state_formation_rates`. Checked against a CPU reference on OpenSMOKE++ by `tests/test_reactor_rhs.cpp` (GPU side `tests/rhs_eval.cu`; the OpenSMOKE++ reference and error scales shared with `test_kineticsload` are in `tests/opensmoke_reference.h`). Design: `docs/layout.md`, "Batch reactor state".
- M3.2 CPU reference (`docs/reference.md`): `tests/make_reference.cpp` builds test batches (cold, ignition, burning, mixed) and integrates each state over `dt` with serial CVODE (`tests/cpu_integrator.h`, `Y_k >= 0` constrained) on `reactor_rhs` (`tests/opensmoke_reference.h`, the CPU twin of the GPU RHS, also used by `test_reactor_rhs`). It writes a dataset (`tests/batch_dataset.h`: header + binary, `y0`/`y1` in the `batch_rhs` layout). `compare_batch` reports errors in tolerance units, with species clamped to [0, 1]. ctest generates H2/CO and GRI batches into `build/reference/` as fixtures (`reference_<batch>_<mech>`); CRECK 114 takes minutes, so generate it by hand. `make_reference --cells` imports the gas cells of a Basilisk snapshot or of the sandbox's `CHEMISTRY_DUMP` (export.py format); the first real-workload replay (Fatehi case, 2026-11-13, laptop and A30, run's tolerances rtol 1.19e-5, atol 1e-10) is in `docs/snapshot.md`, its data in `bench/results/fatehi_20261113/` (git-ignored).
- `cvode_batch` (`src/CvodeBatch.h`, `src/CvodeBatch.cu`, written by the user; library `cusmoke_cvode`, SUNDIALS only) is option A, M3.3: one CVODE over the batch on the GPU (BDF). `tests/test_cvode_batch.cpp` checks it against the reference with per-batch error limits (ctest `cvode_batch_<batch>_<mech>`, direct LU, no constraint). Counters and findings: `docs/cvode_batch.md`. Its linear solver (M3.5, written at the user's request, 2026-11-04) is the direct sparse LU by default: `CvodeDirectLu` → `SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.{h,cu}`, a `SUNLINEARSOLVER_DIRECT` solver on a block-CSR `SUNMatrix_cuSparse`, in `cusmoke_cvode`; `jac` runs `batch_jacobian` entry-major into a scratch buffer and copies it into the state-major matrix with `entry_to_state_major`, `src/Jacobian.cuh`). Matrix-free SPGMR stays as an option (`direct = nullptr`, `test_cvode_batch --solver spgmr`, no ctest: slower everywhere, kept as the low-memory fallback). `CvodeTolerances::nonnegative` (default off; `--nonnegative 1`) sets CVODE's `Y_k >= 0` constraint. `bench/run_ode_bench.sh` times the GPU against CPU CVODE (`make_reference`, OpenMP) on the same RHS and tolerances; `bench/sge_ode_bench.sh` runs it on the cluster, `bench/ncu_budget.py` turns an ncu duration log into a time budget per kernel.
- M3.4 host side (`docs/jacobian.md`): `src/JacobianPattern.h` (CUDA-free, in `cusmoke`) gives the pattern of `J = df/dy` (the fixed-`MW_mix` Jacobian; third body exact or dropped), a minimum-degree ordering, the symbolic LU without pivoting and its row-by-row elimination schedule (`LuSymbolic`). `tests/lu_reference.h` is the CPU LU by that schedule. ctest `jacobian_pattern` (no OpenSMOKE++) and `jacobian_fd_<mech>` (pattern against the RHS, fill and FLOPs, LU without pivoting against Eigen; `tests/fd_jacobian.h` holds the finite-difference Jacobian). `tests/check_lu_fill.py` repeats the fill against SciPy/SuperLU by hand.
- M3.4 device Jacobian (plumbing at the user's request, 2026-10-30; `docs/jacobian.md`, "Device Jacobian"): `batch_jacobian` (`src/Jacobian.cuh`, kernel in `src/Jacobian.cu`, formulas in `src/JacobianDevice.cuh`) writes the analytic FixedMW Jacobian of every `batch_rhs` state (columns of clamped `y_m` zeroed, as the RHS) into a `jacobian_pattern`, thread-per-state, with caller strides for state-major or entry-major `J`. Checked by ctest `jacobian_<mech>` (`tests/test_jacobian.cpp`, GPU side `tests/jacobian_eval.cu`, which also requires both layouts to agree bit for bit). The device layout of `J` is the user's decision, with the M3.5 LU.
- M3.5 plumbing: `LuSchedule` (`src/LuScheduleView.cuh`, in `cusmoke`) uploads a `LuSymbolic` once and gives kernels a `LuScheduleView`. `tests/test_lu.cpp` (GPU side `tests/lu_eval.cu`) checks the device LU of `I - gamma J` against `tests/lu_reference.h` and a dense solve. The device LU was written as plumbing at the user's request (2026-11-04): per-state `assemble_lu`, `factor_lu`, `solve_lu` (with strides) in `src/LUFactorDevice.cuh`, and the batched `batch_lu_setup` (assemble + factor, per-state pivot flag) and `batch_lu_solve` (`src/LUFactor.cuh`, kernels in `src/LUFactor.cu`), thread-per-state. ctest `lu_<mech>`. The factors `a` are entry-major (`(1, n)`, since 2026-11-05, in `SunLinSolLu.cu` and `lu_eval.cu`; `docs/layout.md`, "LU factors of option A"); J and M stay state-major. `lu_check_<mech>` (`--check-the-check`) validates the test's thresholds with CPU variants. Docs: `docs/jacobian.md`, "Checking the device LU".
- M3.6 CPU harness (plumbing, 2026-11-06; `docs/rosenbrock.md`): the Rosenbrock-W method itself is the user's, in `tests/rosw_method.h` (ROS34PW2, `rosw_step`, `rosw_integrate`, written 2026-11-09; the workspace `RoswWork`, `rosw_stages`, reuse of `f` and `J` after a rejection, the starting step and `RoswOptions::jacobian_age` were added at the user's request). The GPU kernel is the user's. `tests/rosw_problem.h` (`RoswProblem`) is the interface a step may call: `rhs`, `jacobian`, `factor` (`I - gJ` by the M3.4 schedule, `lu_reference.h`), `solve`, counted, one call per GPU device function. ctest `rosw_order` (`tests/test_rosw_order.cpp`, no OpenSMOKE++) measures the order on the Kaps problem with exact, perturbed, frozen and zero Jacobians. ctest `rosw_cpu_<batch>_<mech>` (`tests/test_rosw_cpu.cpp`, SUNDIALS only) runs the reference batches through `ReactorProblem` (`tests/rosw_reactor.h`; finite-difference `J`: `fixedmw` the GPU's, `dropped`, `full` dense exact) and compares per-state steps with serial CVODE. `tests/rosw_twin.h` (`RoswTwin`) runs the CPU method over a whole dataset, for this test and the GPU one.
- M3.6 GPU test (plumbing, 2026-11-10; `docs/rosenbrock.md`, "GPU test"): `rosw_batch` (`src/RoswBatch.h`, in `cusmoke`) is the signature of option C on the GPU: host arrays in the `batch_rhs` layout, per-state status, steps, rejections and Jacobians out. The kernel in `src/RoswBatch.cu` is the user's (2026-11-13; thread-per-state, `J` and the LU factors entry-major in global memory, the vectors local: `docs/layout.md`, "Per-state work of option C"); it matches the CPU twin step for step on the H2/CO and GRI batches. ctest `rosw_batch_<batch>_<mech>` (`tests/test_rosw_batch.cpp`) checks the end states against the reference and the batch's steps and attempts against the CPU twin (`--work-tol`, 2%). `rosw_batch_check_<batch>_hydrogen` (`--check-the-check`) validates the test with CPU stand-ins: a perturbed `J` must pass, a stale `J` fail.
- `src/opensmoke/ThermoFromOpenSMOKE.h` (`thermo_tables_from_opensmoke`) reads the NASA block of `kinetics.xml` with Boost.PropertyTree only.
- `src/opensmoke/MechanismFromOpenSMOKE.h` (`tables_from_opensmoke`, target `cusmoke_opensmoke`) is the only code that includes OpenSMOKE++, and must stay header-only: OpenSMOKE++ defines non-inline functions in its headers, so only one translation unit per executable may include it.
  Code that includes OpenSMOKE++ is host-only `.cpp`; device code it needs goes in a separate `.cu` (see `tests/test_mechload.cpp` + `tests/table_check.cu`).
- `CUDA_CHECK` lives in `src/cuCommon.cuh`.
- `tests/kinetics/<mech>/` holds mechanism inputs (CHEMKIN `.CKI`/`.TMD`/`.TRA`, `input.dic`) and the OpenSMOKE++ preprocessor output in `kinetics-compiled/` (`kinetics.xml`, `reaction_names.xml`). Tests on real mechanisms are named `<program>_<mechanism>` and run for every mechanism in `CUSMOKE_TEST_MECHANISMS` (`CMakeLists.txt`) whose `kinetics-compiled/` exists; the two large CRECK outputs are git-ignored and must be regenerated with the preprocessor.
- `cusmoke_sundials` (INTERFACE target, only with `CUSMOKE_USE_SUNDIALS`) links CVODE, NVECTOR_CUDA, SPGMR, SUNMatrix_cuSparse and cuSolverSp batch QR, all static. `tests/test_sundials.cu` checks the toolchain on a linear batch with an exact solution.
- `bench/bench_kinetics` times `formation_rates` against OpenSMOKE++ (serial and OpenMP); `bench/run_bench.sh` runs it on every mechanism and writes `bench/results/` (git-ignored).

## Rules

- Call `enable_language(CUDA)` and set `CMAKE_CUDA_ARCHITECTURES` before any `add_library` or `add_executable`.
- Never add `--use_fast_math`, globally or per target. Validation requires ~1e-10 relative agreement with OpenSMOKE++.
- Public headers in `include/cusmoke/` stay CUDA-free (no `cuda_runtime.h`, no `cudaStream_t`). Only raw pointers and sizes cross the interface; device state hides behind an opaque handle.
- Keep device functions header-only (`.cuh` included by the `.cu` that defines the kernel). Leave `CUDA_SEPARABLE_COMPILATION` off.
- Check every CUDA API call, and call `cudaGetLastError()` after each launch.
- Code must run on GPUs other than `sm_75`. Don't hardcode architecture limits (shared memory, registers, threads per SM); query them at runtime.
- The memory layout is defined in `docs/layout.md`. Follow it, and update the doc when the layout changes.
- Never invent performance numbers. Report only measured ones, with the GPU and build type.
