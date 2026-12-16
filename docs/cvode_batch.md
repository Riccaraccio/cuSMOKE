# Option A: one CVODE over the batch

`cvode_batch` (`src/CvodeBatch.h`, `src/CvodeBatch.cu`, library
`cusmoke_cvode`, SUNDIALS only) integrates a whole batch as one ODE system on
the GPU: CVODE BDF on `NVECTOR_CUDA`, per-component `atol` (`atol_Y` on
species, `atol_T` on `T`), stop time `dt`. The Newton systems are solved by
the direct sparse LU (`SUNLinSol_cuSmokeLU`) on `WarpBatch`'s warp-per-state
kernels, with the `I - gamma J` assembly fused into the factor; matrix-free
SPGMR is the low-memory fallback. It is the baseline and fallback integrator
(`docs/integrator-choice.md`). No radiation and no variable properties.

`tests/test_cvode_batch.cpp` runs it on a reference dataset
(`docs/reference.md`) and compares the end states in tolerance units. The
`cvode_batch_<batch>_<mech>` tests use the per-batch limits of
`CMakeLists.txt` (cold 100, ignition 6e5, burning 3e3, mixed 6e4), explained
in `docs/reference.md`, "How accurate an integrator can be".

One CVODE for the whole batch takes the step size of the stiffest state: the
mixed batches (99% cold) take hundreds of steps where the cold states alone
take 3 to 5. That step inflation is option A's structural cost, and the reason
option C exists.

## Direct sparse LU

The design, from CVODE's `cvode_ls.c` (SUNDIALS 7.9):

- **The solver is of type `SUNLINEARSOLVER_DIRECT`, with a matrix.** CVODE
  calls the Jacobian function into a block-diagonal `SUNMatrix_cuSparse` (one
  block per state, the `jacobian_pattern`, values state-major) and reuses `J`
  over steps. `SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.{h,cu}`) factors in setup
  and solves; a flagged pivot is returned as `SUNLS_LUFACT_FAIL`, which CVODE
  treats as recoverable (smaller step). CVODE scales the solution by
  `2 / (1 + gamrat)` when `gamma` has changed since the last setup.
- **Not matrix-embedded.** CVODE never calls the setup of a
  `SUNLINEARSOLVER_MATRIX_EMBEDDED` solver and does not scale its solution, so
  such a solver would rebuild `J` and refactor at every Newton iteration.
- **Fused setup** (`CvodeDirectLu::fused_setup`, default on; `test_cvode_batch
  --fused 0` restores CVODE's path). CVODE's default linear system forms
  `M = I - gamma J` with `SUNMatScaleAddI` and copies `J` into a saved matrix
  after every evaluation and back at every setup that reuses it.
  `cvode_batch` gives CVODE its own linear-system function
  (`CVodeSetLinSysFn`, `linsys` in `src/CvodeBatch.cu`): it evaluates `J` into
  the matrix only when CVODE asks for a fresh one, and stores `gamma` where
  `SUNLinSol_cuSmokeLU` reads it to assemble `I - gamma J` inside the factor
  kernel (`warp_assemble_lu`, the assembly option C uses, or `batch_lu_setup`
  for the thread kernels). CVODE does not count Jacobian evaluations made by a
  user's linear-system function, so `cvode_batch` counts them itself for
  `CvodeStats::jac_evals`. The factors equal the unfused ones up to rounding
  (nvcc contracts `-gamma J + 1` to an FMA; the fused assembly rounds twice);
  `test_warp_batch` checks them by the same backward-error bound.
- **Kernels.** `CvodeDirectLu::lanes` = 32 (default; 8 and 16 also accepted)
  runs the RHS, `J`, the factor and the solve on `WarpBatch`, all state-major
  (`docs/layout.md`, "Option A warp-per-state"); `J` goes straight into CVODE's
  matrix. `lanes = 0` keeps the thread-per-state path: `batch_rhs`,
  `batch_jacobian` into an entry-major scratch then `entry_to_state_major`,
  and entry-major factors (`docs/layout.md`, "LU factors of option A"; ctest
  `cvode_batch_thread_ignition_<mech>`). `WarpBatch` and its tables are built
  at each `cvode_batch` call.

`NVECTOR_CUDA`'s reductions sum with atomics, in no fixed order, so repeated
runs differ slightly, and their step counts with them.

### Why the RHS has no lower bound on Y

A RHS that clips `Y_k` to [0, 1] went wrong with the LU in three steps, all on
the H2/CO ignition and burning batches:

1. **Jacobian of the unclipped rates.** Runs hit CVODE's 100,000-step limit
   with every Newton iteration failing: a radical slightly below 0 no longer
   entered the clipped RHS, but the Jacobian kept its derivative, so
   `M_kk = 1 + gamma |J_kk|` where the true value is 1. (The FixedMW
   approximation was not the cause: at the initial states the contraction
   factor of the Newton iteration with the FixedMW against the full Jacobian
   is at most 0.16.)
2. **Negative values made permanent.** With the clip and those columns zeroed,
   neither the RHS nor `J` pulls a negative species back: an H2/CO burning
   state ended with OCHO at -9.8e-9, paid by CO and CO2, 1.5e6 tolerance units
   from the reference. The `Y_k >= 0` constraint prevented that but stalled on
   larger batches (H2/CO mixed, 1000 states: 5 of 6 runs).
3. **No lower bound.** With signed concentrations a negative species keeps
   its consumption and decays back. Without the constraint the LU passes all
   8 batches with smaller errors, and the stalling cases ran 24 times without
   a stall.

The constraint stays available (`CvodeTolerances::nonnegative`,
`--nonnegative 1`), off by default.

## SPGMR

Matrix-free SPGMR without a preconditioner (`direct = nullptr`,
`test_cvode_batch --solver spgmr`, no ctest), with fused vector operations and
classical Gram-Schmidt. It is slower than the LU on every batch with chemistry
(laptop, 200 states: GRI burning 58.6 s against 9.2 s; H2/CO ignition 380 s
against 4.7 s without the RHS's lower bound), and it takes 2 to 4.6 linear
iterations per Newton iteration with frequent linear convergence failures. It
is kept for its memory: per state it needs a few dozen vectors of `ns + 1`
values, where the LU needs CVODE's matrix, the saved `J` and the factors,
about 1.5 MB per state at CRECK 621 (arithmetic). A block-Jacobi
preconditioner built from the LU would be the way to make it competitive.

## Warp-per-state kernels (`WarpBatch`)

Device time per call (CUDA events, one warm-up call, mean of 20;
`test_warp_batch --time 20`), thread-per-state kernels against `WarpBatch`
with 32 lanes, on the A30 (sm_80, Release, minimum of three passes over the
sweep). Synthetic states: `--states 256 --n N`; Fatehi: the 8071 cells of
half 134065-2 (Solid-gas-88, radiation on). ms per call, thread / warp, faster
side in bold:

| Workload | States | RHS (ms) | J (ms) | LU factor (ms) | LU solve (ms) |
|---|---|---|---|---|---|
| H2/CO | 1000 | 0.167 / **0.040** | 1.15 / **0.148** | 0.217 / **0.064** | 0.054 / **0.023** |
| H2/CO | 16,000 | **0.233** / 0.333 | 1.84 / **1.57** | **0.638** / 0.715 | **0.162** / 0.200 |
| H2/CO | 64,000 | **0.684** / 1.33 | 6.23 / **6.17** | **1.88** / 2.73 | **0.464** / 0.755 |
| GRI 3.0 | 1000 | 0.818 / **0.120** | 7.62 / **0.669** | 2.98 / **0.428** | 0.263 / **0.061** |
| GRI 3.0 | 16,000 | 1.16 / **1.09** | 12.6 / **8.87** | 6.61 / **4.90** | **0.819** / 0.921 |
| GRI 3.0 | 64,000 | **3.62** / 4.40 | 42.4 / **34.4** | 23.0 / **19.8** | **2.50** / 3.47 |
| CRECK 114 | 1000 | 3.79 / **0.701** | 40.2 / **3.31** | 20.4 / **2.83** | 2.27 / **0.299** |
| CRECK 114 | 16,000 | **5.17** / 8.18 | 62.1 / **44.3** | 41.2 / **32.6** | **2.79** / 3.25 |
| CRECK 114 | 64,000 | **15.7** / 32.9 | 201 / **175** | 186 / **132** | **8.64** / 12.2 |
| CRECK 368 | 1000 | 23.7 / **6.25** | 338 / **27.8** | 398 / **38.0** | 15.4 / **2.91** |
| CRECK 368 | 4000 | 24.8 / **17.8** | 387 / **103** | 423 / **127** | 15.7 / **14.4** |
| CRECK 621 | 1000 | 47.3 / **16.1** | 678 / **55.0** | 1000 / **125** | 29.0 / **5.58** |
| CRECK 621 | 4000 | **48.4** / 49.5 | 761 / **225** | 1059 / **387** | 29.8 / **27.5** |
| Fatehi 134065-2 | 8071 | 2.76 / **2.13** | 34.6 / **16.0** | 19.5 / **9.64** | 1.71 / **1.12** |

- The thread kernels are latency-bound up to several thousand states (from
  1000 to 4000 states their time hardly grows). There the warp kernels win
  every operation, by 2.3 to 12× at 1000 states.
- At 16,000 states and more the thread kernels fill the GPU and win the RHS
  and the solve back; `J` and the factor stay faster with the warp on GRI and
  CRECK 114 at every size.
- On Fatehi, the real workload, `WarpBatch` wins all four operations: RHS
  1.30×, `J` 2.17×, factor 2.02×, solve 1.53×.
- 32 lanes is the fastest group for every operation from 4000 states on CRECK
  114, 368, 621 and Fatehi, so it is the default (a fixed 32, not option C's
  `auto_lanes`). H2/CO prefers 8 or 16 lanes at 16,000 states and more.

Integrated in `cvode_batch` on the A30, `WarpBatch` took option A from 5.29 s
to 3.78 s on the six Fatehi halves, and won 27 of 36 synthetic points against
the thread kernels, by up to 5× (CRECK 114 at 1000 states); the thread kernels
stay ahead on CRECK 114 at 16,000 states with chemistry. On the laptop (FP64
at 1:32) the thread kernels win the RHS and the solve from 4000 states on.

The fused setup then saved 14 to 19% on the Fatehi halves on the A30 (same
steps; 0.604 against 0.700 s on 134065-2) and 4 to 8% on synthetic batches of
4000 states, where `scaleAddIKernelBCSR` had been 13 to 16% of the GPU time.
