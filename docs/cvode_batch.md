# Option A: one CVODE over the batch (M3.3)

`cvode_batch` (`src/CvodeBatch.h`, `src/CvodeBatch.cu`, library
`cusmoke_cvode`) integrates a whole batch as one ODE system on the GPU:
CVODE BDF on `NVECTOR_CUDA`, `batch_rhs` as `f` on the default stream (the
one `NVECTOR_CUDA` uses), matrix-free SPGMR without a preconditioner, with
fused vector operations and classical Gram-Schmidt, per-component `atol`
(`atol_Y` on species, `atol_T` on `T`), and stop time `dt`.
`tests/test_cvode_batch.cpp` runs it on a reference dataset (M3.2,
`docs/reference.md`) and compares the end states in tolerance units. The
`cvode_batch_<batch>_<mech>` tests use the per-batch limits of
`CMakeLists.txt`, explained in `docs/reference.md`, "How accurate an
integrator can be".

## Counters on the test batches

2026-10-30, ctest `cvode_batch_*` (fixtures from `make_reference --n 200`):
200 states, `dt` = 1e-5 s, rtol 1e-7, `atol_Y` 1e-12, `atol_T` 1e-6 K.
GTX 1650 Ti Max-Q, driver 576.88, CUDA 12.6, Release, WSL2.

| Batch | Steps | f evals | J·v evals | Newton iters | Linear iters | Error test fails | Newton fails | Linear fails | Max error (tol units) | Wall |
|---|---|---|---|---|---|---|---|---|---|---|
| H2/CO cold | 5 | 10 | 24 | 7 | 24 | 0 | 0 | 3 | 53 | 0.18 s |
| H2/CO ignition | 946 | 1,572 | 3,864 | 1,569 | 3,864 | 9 | 4 | 144 | 119 | 20.4 s |
| H2/CO burning | 842 | 1,377 | 4,997 | 1,374 | 4,997 | 1 | 145 | 609 | 61 | 19.6 s |
| H2/CO mixed | 319 | 551 | 1,078 | 548 | 1,078 | 9 | 0 | 5 | 236 | 3.9 s |
| GRI 3.0 cold | 3 | 6 | 0 | 3 | 0 | 0 | 0 | 0 | 0.17 | 0.05 s |
| GRI 3.0 ignition | 1,514 | 1,970 | 8,788 | 1,967 | 8,788 | 0 | 93 | 1,308 | 85 | 39.3 s |
| GRI 3.0 burning | 2,441 | 3,026 | 13,792 | 3,023 | 13,792 | 1 | 213 | 2,263 | 158 | 70.0 s |
| GRI 3.0 mixed | 355 | 484 | 2,000 | 481 | 2,000 | 0 | 47 | 219 | 256 | 10.6 s |

"J·v evals" are the extra `batch_rhs` launches of SPGMR's difference
quotients; a run makes `f evals + J·v evals` launches in all. Wall time is
`test_cvode_batch`'s own (setup, transfers and integration). It is about
twice the 2026-10-29 runs in `docs/profiling.md` (H2/CO ignition 10.2–11.0 s
then, 963–995 steps; 946 now); the cause was not investigated.

What the counters say:

- The linear solver is the weak part. SPGMR without a preconditioner takes
  2.0–4.6 iterations per Newton iteration, and on the burning batches it
  records 0.72 (H2/CO, 609 in 842 steps) to 0.93 (GRI, 2,263 in 2,441)
  linear convergence failures per step. A block-diagonal direct solve
  (M3.5) replaces the Krylov iterations with one factorization per Jacobian
  update and one solve per Newton iteration.
- One CVODE for the whole batch takes the step size of the stiffest state:
  the mixed batches (99% cold) still take 319 and 355 steps, against 3–5 for
  the cold batches alone. That is the cost option B (sorted groups) and C
  (per-state steps) remove (M3.7).
- At 200 states the time per step is set by launches and synchronizations,
  not by `batch_rhs` (CPU-side trace in `docs/profiling.md`). The GPU-side
  trace of the plan's deliverable needs Nsight Systems with GPU activity,
  which does not work under WSL2 here: to do on the A30.

## Direct sparse LU (M3.5)

Since 2026-11-04 the direct sparse LU is `cvode_batch`'s solver (ctest
`cvode_batch_<batch>_<mech>`), without the `Y_k >= 0` constraint. SPGMR stays
as an option (`direct = nullptr`, `test_cvode_batch --solver spgmr`), with no
ctest. The design, from CVODE's `cvode_ls.c` (SUNDIALS 7.9):

- **The solver is of type `SUNLINEARSOLVER_DIRECT`, with a matrix.** CVODE
  calls the Jacobian function (`batch_jacobian`) into a block-diagonal
  `SUNMatrix_cuSparse` (one block per state, the `jacobian_pattern`, values
  state-major), keeps a copy of `J` and reuses it over steps, forms `M = I -
  gamma J` with `SUNMatScaleAddI` (the pattern has the diagonal), and scales
  the solution by `2 / (1 + gamrat)` when `gamma` has changed since the last
  setup (BDF, matrix-based solvers). Since 2026-11-19 `cvode_batch` replaces
  that default linear system with its own (`CvodeDirectLu::fused_setup`,
  "Fused setup" below): `J` stays in the matrix and the LU setup assembles
  `M` itself.
- **`jac` writes `J` entry-major into a scratch buffer** (`n × nnz(J)`
  doubles) and `entry_to_state_major` (`src/Jacobian.cuh`) copies it into
  the state-major matrix: `batch_jacobian` accumulates every reaction into
  `J`, which is 4-7 times faster entry-major (`docs/profiling.md`, "Option A
  kernels").
- **`SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.{h,cu}`)** factors `M` in setup
  (`batch_lu_factor`, the LU from an assembled `M`; the `n` pivot flags are
  copied back) and solves with `batch_lu_solve`. The factors are entry-major
  (`docs/layout.md`, "LU factors of option A"). A flagged pivot is returned
  as `SUNLS_LUFACT_FAIL`, which CVODE treats as recoverable (smaller step).
- **Not matrix-embedded.** CVODE never calls the setup of a
  `SUNLINEARSOLVER_MATRIX_EMBEDDED` solver (`cvLsSetup` returns at once,
  `cvLsInitialize` disables it) and does not scale its solution, so such a
  solver would rebuild `J` and refactor at every Newton iteration.

### How the RHS bounds were settled

The RHS of M3.1 clipped `Y_k` to [0, 1]. With the LU, that went wrong in
three steps, all on the H2/CO ignition and burning batches:

1. **Jacobian of the unclipped rates.** The first version hit CVODE's
   100,000-step limit, with no pivot ever flagged but every Newton iteration
   failing. A radical slightly below 0 no longer entered the clipped RHS,
   but the Jacobian kept its derivative, so `M_kk = 1 + gamma |J_kk|` where
   the true value is 1, and Newton stalled. Zeroing those columns fixed it.
   The FixedMW approximation was not the cause: at the initial states the
   contraction factor of the Newton iteration with the FixedMW against the
   full Jacobian, `rho(I - M_fixed^-1 M_full)`, is at most 0.16 (H2/CO
   burning, `gamma` 1e-6 s).
2. **Negative values made permanent.** With the clip and those zero columns,
   neither the RHS nor `J` pulls a negative species back. An H2/CO burning
   state ended with OCHO at -9.8e-9, paid by +7.5e-9 of CO and CO2 against
   1e-23 in the reference: 1.5e6 tolerance units. The `Y_k >= 0` constraint
   prevented that and passed all 8 batches, but stalled on larger ones: H2/CO
   mixed with 1000 states stalled in 5 of 6 runs, one measured at 13,944
   steps, 13,485 constraint failures and 13,494 Jacobian evaluations (143.6
   s), where a run that did not stall took 920 steps.
3. **No lower bound.** With signed concentrations a negative species keeps
   its consumption and decays back. Without the constraint the LU passes all
   8 batches with smaller errors, and the two stalling cases ran 24 times
   (6 runs each with and without the constraint) without a stall:
   H2/CO mixed 1000 in 767-824 steps and 2.0-2.5 s, with 0 constraint
   failures even when constrained.

NVECTOR_CUDA's reductions use atomics, so repeated runs differ slightly;
that is why the same states stalled in some runs and not in others.

### Counters (2026-11-04)

GTX 1650 Ti Max-Q, CUDA 12.6, Release, 200 states, dt 1e-5 s, rtol 1e-7.
Max error against the M3.2 reference in tolerance units; ctest limits: cold
100, ignition 6e5, burning 3e3, mixed 6e4. Final setup (no lower bound, no
constraint) against the clipped RHS with the constraint:

| Batch | Steps | Max error | Wall | Clipped + constrained: steps | Max error | Wall |
|---|---|---|---|---|---|---|
| H2/CO cold | 4 | 0.014 | 0.033 s | 4 | 0.014 | 0.025 s |
| H2/CO ignition | 1,639 | 145 | 4.1 s | 1,293 | 1,090 | 4.0 s |
| H2/CO burning | 441 | 11.8 | 1.1 s | 326 | 189 | 1.3 s |
| H2/CO mixed | 608 | 600 | 1.4 s | 501 | 8,090 | 1.4 s |
| GRI 3.0 cold | 3 | 0.0017 | 0.059 s | 3 | 0.0017 | 0.074 s |
| GRI 3.0 ignition | 1,522 | 175 | 8.1 s | 1,795 | 174 | 10.8 s |
| GRI 3.0 burning | 1,492 | 19.6 | 8.4 s | 1,576 | 110 | 9.4 s |
| GRI 3.0 mixed | 49 | 942 | 0.27 s | 49 | 942 | 0.27 s |

### SPGMR

SPGMR (no preconditioner) is slower than the LU on every batch with
chemistry, and without the RHS's lower bound much slower on H2/CO (whole
ctest processes, 2026-11-04, unconstrained):

| Batch | SPGMR, clipped RHS | SPGMR, no lower bound | LU, clipped + constrained |
|---|---|---|---|
| H2/CO ignition | 13.5 s | 380 s | 4.7 s |
| H2/CO burning | 12.8 s | 306 s, over its limit | 1.6 s |
| H2/CO mixed | 3.2 s | 12.9 s | 1.7 s |
| GRI 3.0 ignition | 30.9 s | 28.9 s | 10.5 s |
| GRI 3.0 burning | 49.6 s | 58.6 s | 9.2 s |
| GRI 3.0 mixed | 8.7 s | 29.0 s | 0.56 s |

Its counters with the new RHS were not taken, so why it slows down is not
known. A guess to check: without the bound, a reaction with two negative
reactants has a positive rate that drives them further negative, and
SPGMR's inexact Newton steps leave more such excursions than the LU. With
the `Y_k >= 0` constraint and the clipped RHS, SPGMR took 13,367 steps (227 s)
on H2/CO ignition. It is kept for its memory: per state it needs a few
dozen vectors of `ns + 1` values, where the LU needs `A`, CVODE's saved `J`
and the factors, about 1.5 MB at CRECK 621 (58,350 + 58,350 + 70,887
doubles; arithmetic, not measured). A block-Jacobi preconditioner built
from the LU would be the way to make it competitive.

GPU against CPU: `bench/run_ode_bench.sh`, `bench/README.md`.

## Warp-per-state kernels (`WarpBatch`, 2026-11-17)

`WarpBatch` (`src/WarpBatch.cuh`; layout in `docs/layout.md`, "Option A
warp-per-state") runs option A's four batch operations with a group of 8, 16
or 32 lanes per state. It is not wired into `cvode_batch` yet. These numbers
decide whether it should be, and with how many lanes.

Laptop (GTX 1650 Ti Max-Q, sm_75, FP64 at 1:32, Release), 2026-11-17/18,
`test_warp_batch --time 20`: device time per call (CUDA events, one warm-up
call, mean of 20), thread-per-state kernels against `WarpBatch` with 32 lanes.
Synthetic states: `--states 256 --n N` (256 physical states, repeated). Fatehi:
the 8071 cells of `bench/results/fatehi_20261116/datasets/replay-134065-2.bin`
(Solid-gas-88, 7 radiating species, radiation on in the RHS). Faster side in
bold.

| Workload | States | RHS (ms) | J (ms) | LU factor (ms) | LU solve (ms) |
|---|---|---|---|---|---|
| H2/CO | 1000 | **0.39** / 0.55 | 1.58 / **1.07** | 0.38 / **0.29** | 0.071 / **0.059** |
| H2/CO | 4000 | **0.73** / 2.11 | **2.46** / 4.23 | **0.73** / 1.12 | **0.13** / 0.25 |
| H2/CO | 16,000 | **2.63** / 7.69 | **8.81** / 15.5 | 7.10 / **5.04** | **0.92** / 0.98 |
| GRI 3.0 | 1000 | 1.99 / **1.09** | 9.38 / **6.33** | 3.18 / **1.73** | **0.29** / 0.52 |
| GRI 3.0 | 4000 | **2.92** / 4.18 | **15.7** / 24.1 | 7.98 / **7.50** | **0.80** / 2.05 |
| GRI 3.0 | 16,000 | **11.2** / 16.5 | **51.7** / 97.8 | 57.2 / **29.3** | **4.03** / 8.14 |
| CRECK 114 | 1000 | 7.64 / **4.18** | 47.5 / **30.3** | 18.8 / **10.7** | **0.91** / 3.08 |
| CRECK 114 | 4000 | **12.3** / 16.1 | **72.2** / 121 | 64.3 / **40.6** | **2.75** / 11.9 |
| CRECK 114 | 16,000 | **48.3** / 62.7 | **238** / 507 | 334 / **157** | **12.6** / 47.1 |
| Fatehi 134065-2 | 8071 | **14.0** / 20.5 | **81.7** / 162 | 90.9 / **46.3** | **4.32** / 13.9 |

Lanes: 32 is the fastest group for every operation at 4000 states or more
on GRI, CRECK 114 and Fatehi, so it is `WarpBatch`'s default (a fixed 32, not
option C's `auto_lanes`). On H2/CO, 16 lanes is faster than 32 for `J` and the
factor (12.4 and 3.27 ms at 16,000), and 8 for the RHS (3.55 ms), but the
thread kernels still win there except for the factor.

What the table says, on this GPU:

- At 1000 states the warp kernels win `J` and the factor everywhere, and the
  RHS on GRI and CRECK 114: 1000 threads do not fill the GPU, and the warp
  kernels spread each state over 32 lanes. The solve already loses on GRI
  and CRECK 114.
- From 4000 states on, the thread kernels fill the GPU and win the RHS
  (1.3-2.9x), `J` (1.5-2.1x) and the solve (2-4.3x, except H2/CO at
  16,000: even). The likely reason (not
  profiled for these kernels) is the one found for option C: with FP64 at
  1:32, the per-lane work the warp repeats or leaves idle costs as much as
  useful work.
- The LU factor is the exception: the warp factor wins at every size on the
  larger mechanisms (1.9-2.1x at 16,000 states and on Fatehi). The thread
  factor grows faster than the batch (H2/CO: 0.73 to 7.10 ms for 4x the
  states), which points at its memory traffic rather than its arithmetic;
  not checked.

So on the laptop, replacing all of option A's kernels with `WarpBatch`
would slow the RHS and the solve, which CVODE calls at every Newton
iteration, to speed up `J` and the factor, which it calls rarely; only
`lu_factor` is a clear candidate there.

### On the A30

A30 (sm_80, FP64 at 1:2, node-c-2), Release, job 652679 (2026-11-18), the
same test and options as the laptop, plus 64,000 states and CRECK 368 and 621
(1000 and 4000 states); three passes over the whole sweep, minimum of the
three (the first pass ran up to 1.55x slower on H2/CO, thread and warp alike,
while the clock rose from idle; passes 2 and 3 agree within a few percent).
Raw output: `bench/results/warp_a_a30/` (git-ignored). The ctests
`warp_batch_*` (all five mechanisms) and `rosw_batch_lanes16_*` pass on the
A30. ms per call, thread / `WarpBatch` with 32 lanes, faster side in bold:

| Workload | States | RHS (ms) | J (ms) | LU factor (ms) | LU solve (ms) |
|---|---|---|---|---|---|
| H2/CO | 1000 | 0.167 / **0.040** | 1.15 / **0.148** | 0.217 / **0.064** | 0.054 / **0.023** |
| H2/CO | 4000 | 0.179 / **0.087** | 1.22 / **0.407** | 0.331 / **0.190** | 0.057 / **0.043** |
| H2/CO | 16,000 | **0.233** / 0.333 | 1.84 / **1.57** | **0.638** / 0.715 | **0.162** / 0.200 |
| H2/CO | 64,000 | **0.684** / 1.33 | 6.23 / **6.17** | **1.88** / 2.73 | **0.464** / 0.755 |
| GRI 3.0 | 1000 | 0.818 / **0.120** | 7.62 / **0.669** | 2.98 / **0.428** | 0.263 / **0.061** |
| GRI 3.0 | 4000 | 0.847 / **0.293** | 9.04 / **2.23** | 4.36 / **1.24** | 0.660 / **0.246** |
| GRI 3.0 | 16,000 | 1.16 / **1.09** | 12.6 / **8.87** | 6.61 / **4.90** | **0.819** / 0.921 |
| GRI 3.0 | 64,000 | **3.62** / 4.40 | 42.4 / **34.4** | 23.0 / **19.8** | **2.50** / 3.47 |
| CRECK 114 | 1000 | 3.79 / **0.701** | 40.2 / **3.31** | 20.4 / **2.83** | 2.27 / **0.299** |
| CRECK 114 | 4000 | 4.22 / **2.05** | 45.8 / **11.9** | 33.2 / **8.20** | 2.34 / **0.923** |
| CRECK 114 | 16,000 | **5.17** / 8.18 | 62.1 / **44.3** | 41.2 / **32.6** | **2.79** / 3.25 |
| CRECK 114 | 64,000 | **15.7** / 32.9 | 201 / **175** | 186 / **132** | **8.64** / 12.2 |
| CRECK 368 | 1000 | 23.7 / **6.25** | 338 / **27.8** | 398 / **38.0** | 15.4 / **2.91** |
| CRECK 368 | 4000 | 24.8 / **17.8** | 387 / **103** | 423 / **127** | 15.7 / **14.4** |
| CRECK 621 | 1000 | 47.3 / **16.1** | 678 / **55.0** | 1000 / **125** | 29.0 / **5.58** |
| CRECK 621 | 4000 | **48.4** / 49.5 | 761 / **225** | 1059 / **387** | 29.8 / **27.5** |
| Fatehi 134065-2 | 8071 | 2.76 / **2.13** | 34.6 / **16.0** | 19.5 / **9.64** | 1.71 / **1.12** |

- The thread kernels are latency-bound up to several thousand states: from
  1000 to 4000 states their time hardly grows (GRI RHS 0.818 to 0.847 ms,
  CRECK 114 `J` 40.2 to 45.8 ms). There the warp kernels win every
  operation, by 2.3-12x at 1000 states (at 4000, CRECK 621's RHS is even).
- At 16,000 states and more the thread kernels fill the GPU and win the
  RHS and the solve back: from 16,000 on H2/CO and CRECK 114, at 64,000 on
  GRI too (its RHS at 16,000 is still even); up to 2.1x on the CRECK 114 RHS
  at 64,000. `J` and the factor stay faster with the warp on
  GRI and CRECK 114 at every size (1.15-1.4x at 64,000).
- Fatehi, the real workload, sits in between: 8071 cells of an 87-species
  mechanism. `WarpBatch` wins all four operations there: RHS 1.30x, `J`
  2.17x, factor 2.02x, solve 1.53x.
- Lanes: 32 is the fastest group for every operation on CRECK 114, 368, 621
  and Fatehi at 4000 states or more, except the CRECK 114 RHS at 16,000 and
  64,000 (16 lanes, 4-5% faster, still behind the thread kernel); the
  default stays 32. H2/CO prefers
  8 or 16 lanes at 16,000 states and more (with 8 lanes: RHS 0.182 ms,
  `J` 1.30 ms, ahead of the thread kernels), as it did for option C
  (`docs/rosenbrock.md`, "Lanes per state").

So on the A30, at the Fatehi batch size, wiring all of `WarpBatch` into
`cvode_batch` speeds up every kernel option A calls; on much larger batches
of a mid-size mechanism (CRECK 114 at 16,000 states or more), the RHS and
the solve would be slower with the warp, while `J` and the factor would
still gain. The integrated time also depends on how often CVODE calls each
of them, which these per-call numbers do not measure.

### In `cvode_batch` (2026-11-18)

On these numbers the user chose to wire `WarpBatch` into `cvode_batch`, as
the default: `CvodeDirectLu::lanes` = 32 (8 and 16 also accepted;
`test_cvode_batch --lanes`). Then `rhs` calls `WarpBatch::rhs`, `jac`
writes `J` state-major straight into CVODE's `SUNMatrix_cuSparse` (no
entry-major scratch, no `entry_to_state_major`), and `SUNLinSol_cuSmokeLU`
factors and solves with `WarpBatch` (factors state-major, plus `1/u_ii`,
`n (ns+1)` doubles). `lanes = 0` keeps the thread-per-state path (ctest
`cvode_batch_thread_ignition_<mech>`); SPGMR always uses `batch_rhs`, since
`WarpBatch` is built on the LU's pattern and schedule. `WarpBatch` and its
tables are built at each `cvode_batch` call, as option C builds its own.

The two paths take different step sequences: one step size for the batch,
and rounding in the RHS moves accept/reject decisions. On the GRI ignition
reference batch (200 states, laptop, one run each) the warp path took 1595
steps (106 error-test failures) against 1522 (82), with the same worst
states and errors within 5% of each other in tolerance units (174 against
177 on the worst state). The benches report the steps of each.

The integrated comparison against option C and the CPU on the A30 is job
652698, in `bench/README.md`, "Option A warp-per-state against option C and
the CPU". On the Fatehi replays `WarpBatch` takes option A from 5.29 s to
3.78 s (option C at age 20: 3.68 s). On the synthetic batches it wins 27 of
36 points against the thread kernels, by up to 5× (CRECK 114 at 1000 states).
The thread kernels stay ahead on CRECK 114 at 16,000 states with chemistry.

### Fused setup (2026-11-19)

The A30 trace of job 652750 put SUNDIALS' `scaleAddIKernelBCSR` at 13 to 16%
of option A's GPU time on the Fatehi cells, half the cost of the factor, only
to form `M = I - gamma J` (`bench/README.md`, "Nsight Systems on the A30").
CVODE's default linear system (`cvLsLinSys`) also copies `J` into a saved
matrix after every evaluation and back into `A` at every setup that reuses
it: one more kernel per setup.

`cvode_batch` now gives CVODE its own linear-system function
(`CVodeSetLinSysFn`, `linsys` in `src/CvodeBatch.cu`). It evaluates `J` into
`A` only when CVODE asks for a fresh one (`jok` false), leaves `A` alone
otherwise (nothing else writes it: the direct solver ignores `A` in solve),
and stores `gamma` in `UserData`. `SUNLinSol_cuSmokeLU`, given that address,
assembles `I - gamma J` inside the factor kernel: `WarpBatch::lu_setup`
(`warp_assemble_lu`, the assembly option C uses) or `batch_lu_setup` for the
thread kernels. CVODE does not count Jacobian evaluations made by a user's
linear-system function, so `cvode_batch` counts them itself for
`CvodeStats::jac_evals`. `CvodeDirectLu::fused_setup` (default true;
`test_cvode_batch --fused 0`) restores CVODE's path.

The factors are the same up to rounding: nvcc contracts the elementwise
`-gamma J + 1` of the diagonal to an FMA, the fused assembly rounds twice.
`test_warp_batch` checks the fused setups by the same backward-error bound as
the factor of `M` (ctest `warp_batch_<mech>`, all five mechanisms pass).

Fatehi half 134065-2 (8071 cells, Solid-gas-88, run's tolerances), laptop
(GTX 1650 Ti Max-Q, Release, WSL2), 32 lanes, three runs each, alternating:

| Setup | Wall (min of 3) | Runs | Steps | Setups | Jacobians |
|---|---|---|---|---|---|
| fused | 4.98 s | 5.03, 4.98, 4.99 s | 81 | 18 | 2 |
| CVODE's `SUNMatScaleAddI` | 5.60 s | 5.60, 5.62, 5.61 s | 81 | 18 | 2 |

11% less wall time, same counters. On the GRI burning reference batch (200
states) the laptop's run-to-run scatter (3.8 to 7.9 s for the same setup)
hides the difference; there, even the counters change from run to run,
because `NVECTOR_CUDA`'s reductions sum with atomics, in no fixed order.

On the A30 (job 662801, node-c-2, sm_80, Release, 32 lanes,
`CUDA_MODULE_LOADING=EAGER`; runs alternate, data in
`bench/results/ode_final_662801/`), fastest of 3 on Fatehi and of 2 on the
synthetic batches (4,000 states, rtol 1e-7):

| Workload | Fused | `SUNMatScaleAddI` | Fused / unfused | Steps |
|---|---|---|---|---|
| Fatehi 134064-1 | 0.379 s | 0.455 s | 0.83 | 43, both |
| Fatehi 134064-2 | 0.615 s | 0.711 s | 0.86 | 81, both |
| Fatehi 134065-1 | 0.353 s | 0.427 s | 0.83 | 38, both |
| Fatehi 134065-2 | 0.604 s | 0.700 s | 0.86 | 81, both |
| Fatehi 134066-1 | 0.355 s | 0.436 s | 0.81 | 40, both |
| Fatehi 134066-2 | 0.599 s | 0.699 s | 0.86 | 73, both |
| GRI ignition | 2.256 s | 2.454 s | 0.92 | 1474 to 1645 |
| GRI burning | 3.087 s | 3.205 s | 0.96 | 1889 to 2192 |
| CRECK 114 burning | 19.45 s | 21.02 s | 0.93 | 2817 to 3014 |

On Fatehi the fused setup saves 14 to 19% on the A30, more than the laptop's
11%: there `scaleAddIKernelBCSR` was 13 to 16% of the GPU time
(`docs/profiling.md`, "Options A and C on the A30"). The Fatehi steps are the
same with and without it. On the synthetic batches the steps change from run
to run (atomics, above), so their ratios are rough.

