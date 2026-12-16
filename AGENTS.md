# AGENTS.md

Guidance for coding agents working in this repository. Claude Code reads it through a local,
git-ignored `CLAUDE.md` that contains `@AGENTS.md`; personal notes go in `CLAUDE.local.md`.

cuSMOKE is a standalone CUDA library for batched chemistry: species formation rates and heat
release for many states `(T, P, Y[Ns])`, and batched stiff integration of many constant-pressure
batch reactors. Consumers: OpenSMOKE++'s premixed flame 1D, a GPU batch-reactor sweep, and the
Basilisk chemistry step through a C API. Validated against OpenSMOKE++ and benchmarked against
CPU CVODE with OpenMP. Design write-ups, results and measurements are in `docs/`.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # add -DCMAKE_CUDA_COMPILER=... if nvcc is not on PATH
cmake --build build -j
ctest --test-dir build --output-on-failure
ctest --test-dir build -R roundtrip --output-on-failure   # one test, by CTest name
ctest --test-dir build -R _gri30 --output-on-failure     # every test of one mechanism
```

Run `ctest` after every change. Each test executable returns non-zero on failure.

- `-DCUSMOKE_USE_SUNDIALS=ON -DSUNDIALS_ROOT=<prefix>` (default OFF) adds everything that needs CVODE: `make_reference`, option A (`cusmoke_cvode`) and their tests. SUNDIALS must be built with CUDA, 32-bit indices and static libraries (`docs/sundials.md`).
- `CUSMOKE_WITH_OPENSMOKE=ON` (default) needs OpenSMOKE++ (`-DOpenSMOKEpp_ROOT=...` or that env var), Eigen3 and Boost (filesystem, regex), carried by the `opensmoke` INTERFACE target. `OFF` builds the core library and the OpenSMOKE++-free tests only.
- Default architecture `75`; pass `-DCMAKE_CUDA_ARCHITECTURES="..."` for other GPUs. Configure prints `cuSMOKE: nvcc <version> at <path>`: check which toolkit was picked up.

## Architecture

### Core (`src/`, static library `cusmoke`)

- `include/cusmoke/cusmoke.h` is the only public header (the C API). Internal headers are a PRIVATE include directory: a test using internal classes adds `src/` to its includes (see `test_roundtrip` in `CMakeLists.txt`). Link every new target to `cusmoke_flags` (shared flags, `include/`, static cudart), directly or through `cusmoke`.
- `BatchState` (`src/BatchState.cuh`): one device allocation, SoA rows of `ld` doubles `[T | P | Y | wdot | Q]`; callers pass AoS (`Y[s*ns + k]`), repacked on the host. Kernels get a `BatchView` by value. `ld` is `n` rounded up to 32; padding states hold a benign valid state. Compute device indices in `size_t` (`k*ld + s` overflows `int` at CRECK scale).
- `Mechanism` (`src/MechanismView.cuh`, from `MechanismTables`) and `Thermo` (`src/ThermoView.cuh`, NASA-7) each own one device allocation of 256-byte-aligned tables; kernels get a `MechanismView` / `ThermoView`. Shared packing in `src/DeviceTables.h`. Layout: `docs/layout.md`.
- `formation_rates` (`src/Kinetics.cu`): `wdot` and `Q`, thread-per-state. Device formulas in `src/KineticsDevice.cuh`; `state_formation_rates` evaluates one state through pointers and strides and is reused by every RHS. Block sizes come from `block_size_for` (`src/LaunchConfig.cuh`, occupancy-based, cached).
- `CUDA_CHECK` lives in `src/cuCommon.cuh` and throws `CudaError` (the C API returns it as `CUSMOKE_ERROR_CUDA`); destructors use `cuda_free_noexit`.
- OpenSMOKE++: `src/opensmoke/MechanismFromOpenSMOKE.h` (`tables_from_opensmoke`) is header-only because OpenSMOKE++ defines non-inline functions in its headers: only one translation unit per executable may include it. Such code is host-only `.cpp`; device code it needs goes in a separate `.cu` (e.g. `tests/test_mechload.cpp` + `tests/table_check.cu`). `src/opensmoke/ThermoFromOpenSMOKE.h` reads NASA data with Boost.PropertyTree only.

### Batch reactor and integrators

- `batch_rhs` (`src/Reactor.cu`, formulas in `src/ReactorDevice.cuh`): constant-pressure RHS, state-major `y[s*(ns+1) + k]` with T last, per-state `P`, `rho`, `cp`, no padding (a CVODE vector), on the caller's stream. `T` clamped to [200, 5000] K, `Y_k <= 1`, no lower bound (signed concentrations). Optional optically thin radiation (`src/Radiation.{h,cuh}`) and variable rho/cp (`rho = cp = nullptr`; `docs/layout.md`, "Variable rho and cp"). CPU twin: `reactor_rhs` in `tests/opensmoke_reference.h`.
- Jacobian (`docs/jacobian.md`): `src/JacobianPattern.h` (CUDA-free) gives the pattern of the fixed-`MW_mix` Jacobian, a minimum-degree ordering and the symbolic LU without pivoting (`LuSymbolic`). `batch_jacobian` (`src/Jacobian.cu`) writes the analytic `J` with caller strides (state- or entry-major); `J` has no radiation term and keeps frozen formulas under variable properties. `LuSchedule` (`src/LuScheduleView.cuh`) and `batch_lu_setup`/`batch_lu_solve` (`src/LUFactor.cu`, per-state device functions in `src/LUFactorDevice.cuh`) factor `I - gamma J`.
- Warp-per-state device functions (`src/WarpStateDevice.cuh`, host tables `src/WarpStateTables.cuh`): 8, 16 or 32 lanes per state, shared by options C and A. `WarpBatch` (`src/WarpBatch.cuh`) runs RHS, `J`, LU factor and solve with them, all state-major.
- **Option C**, the production integrator (`docs/integrator-choice.md`, `docs/rosenbrock.md`): `rosw_batch` (`src/RoswBatch.{h,cu}`), Rosenbrock-W ROS34PW2. Warp-per-state kernel by default (persistent grid with a state queue, one-warp blocks: `ROSW_WARPS_PER_BLOCK`, `ROSW_MIN_BLOCKS_PER_SM`), thread-per-state kernel as an option. Adaptive Jacobian reuse, `jacobian_age` default 20. Per-state `dt` supported. `rosw_batch_device` + `RoswWorkspace` keep buffers across calls. The warp kernel is not bit-reproducible (atomics in the `J` scatter); the thread kernel is. CPU twin: `tests/rosw_method.h` through `RoswProblem` (`tests/rosw_problem.h`), `ReactorProblem` (`tests/rosw_reactor.h`), `RoswTwin` (`tests/rosw_twin.h`). Per-state work layout: `docs/layout.md`, "Per-state work of option C".
- **Option A**, baseline and fallback (`docs/cvode_batch.md`): `cvode_batch` (`src/CvodeBatch.{h,cu}`, library `cusmoke_cvode`, SUNDIALS only), one BDF CVODE over the whole batch. Linear solver by default `SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.{h,cu}`, direct sparse LU on a block-CSR `SUNMatrix_cuSparse`, `WarpBatch` kernels; `CvodeDirectLu::lanes = 0` uses the thread kernels; `fused_setup` on by default); matrix-free SPGMR is the low-memory fallback. No radiation and no variable properties (`test_cvode_batch` refuses such datasets). Option B (grouped CVODEs) is not built.

### Consumers

- C API (`docs/capi.md`): `include/cusmoke/cusmoke.h` (C99, CUDA-free, opaque `cusmoke_t`), implemented in `src/capi/cusmoke_capi.cpp` (the library's one OpenSMOKE++ translation unit) as `libcusmoke_c.so`, exporting only `cusmoke_*` (`-fvisibility=hidden`, `--exclude-libs,ALL`, `src/capi/cusmoke_c.map`) so it links next to Basilisk's `libopensmoke.so`; `libcusmoke.a` is position-independent for it. Option C on persistent buffers; cells in the `batch_rhs` layout; `cusmoke_source_terms` for the flame.
- `cusmoke_batchreactor` (`apps/batchreactor.cpp`, `docs/batchreactor.md`): parametric sweep of batch reactors with option C from an OpenSMOKE++ BatchReactor `input.dic`, ignition delays and OpenSMOKE++'s output files; `--engine twin|both` runs the CPU twin. Ignition maps: `bench/ignition_map.sh`, `bench/plot_ignition_*.py`.
- Premixed flame (`docs/premixed-flame.md`, `docs/flame-transport.md`): OpenSMOKE++'s `PremixedLaminarFlame1D` with GPU chemistry through the C API, in the worktrees `~/OpenSMOKEppSolvers-cusmoke` (CMake `OPENSMOKE_USE_CUSMOKE`, `@cuSMOKE*` and `@SplitJacobian*` keys) and `~/OpenSMOKEpp-cusmoke` (split-Jacobian hook, `source/math/SplitJacobianHook.h`). Scripts in `bench/flame/`.

### Tests and reference data

- `tests/kinetics/<mech>/`: CHEMKIN inputs and the OpenSMOKE++ preprocessor output in `kinetics-compiled/`. Tests on real mechanisms are `<program>_<mech>` or `<program>_<batch>_<mech>`, for every mechanism in `CUSMOKE_TEST_MECHANISMS` whose `kinetics-compiled/` exists; the two large CRECK outputs are git-ignored and must be regenerated. Variants are marked in the name (`_thread_`, `_radiation_`, `_variable_`, `_lanes16_`, `_age1_`); `*_check_*` tests (`--check-the-check`) validate a test's thresholds with CPU stand-ins.
- Tests that need OpenSMOKE++ and the GPU pair a host `.cpp` with a GPU-side `.cu` (e.g. `test_jacobian.cpp` + `jacobian_eval.cu`). CPU references: `tests/opensmoke_reference.h` (RHS, radiation, error scales), `tests/cpu_integrator.h` (serial CVODE), `tests/fd_jacobian.h`, `tests/lu_reference.h`.
- Datasets (`docs/reference.md`, `tests/batch_dataset.h`: header + binary, `y0`/`y1` in the `batch_rhs` layout; header keys `radiation`, `properties`): `make_reference` builds the cold, ignition, burning and mixed batches (ctest fixtures `reference_<batch>_<mech>` in `build/reference/`; CRECK 114 by hand, it takes minutes) and imports Basilisk cells with `--cells`; `compare_batch` reports errors in tolerance units. `make_analytic` writes batches of the toy mechanism `tests/kinetics/analytic`, whose solution is exact (`docs/analytic.md`; not in `CUSMOKE_TEST_MECHANISMS`).

### Benchmarks (`bench/`)

- `run_bench.sh` (rates), `run_ode_bench.sh` (integrators vs CPU CVODE, `CUDA_MODULE_LOADING=EAGER`), `speedup_bench.sh` (`docs/speedup.md`), `flames/` (laminar-flame snapshots, `docs/flames.md`), `flame/` (1D flame), `zerork/` (Zero-RK comparison: `README.md`, `BUILD.md`). `sge_*.sh` run them on the cluster's A30. Raw data goes to `bench/results/` (git-ignored); findings go in `docs/` (Nsight: `docs/profiling.md`).

## Rules

- Call `enable_language(CUDA)` and set `CMAKE_CUDA_ARCHITECTURES` before any `add_library` or `add_executable`.
- Never add `--use_fast_math`, globally or per target. Validation requires ~1e-10 relative agreement with OpenSMOKE++.
- Public headers in `include/cusmoke/` stay CUDA-free (no `cuda_runtime.h`, no `cudaStream_t`). Only raw pointers and sizes cross the interface; device state hides behind an opaque handle.
- Keep device functions header-only (`.cuh` included by the `.cu` that defines the kernel). Leave `CUDA_SEPARABLE_COMPILATION` off.
- Check every CUDA API call, and call `cudaGetLastError()` after each launch.
- Code must run on GPUs other than `sm_75`. Don't hardcode architecture limits (shared memory, registers, threads per SM); query them at runtime.
- The memory layout is defined in `docs/layout.md`. Follow it, and update the doc when the layout changes.
- Never invent performance numbers. Report only measured ones, with the GPU and build type.
- Keep this file a map of the code. Results belong in `docs/`, kept current: replace superseded
  measurements instead of appending dated sections (history is in git).
