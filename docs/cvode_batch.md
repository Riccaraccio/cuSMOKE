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

`cvode_batch(..., &direct)` (`CvodeDirectLu`; `test_cvode_batch --solver lu`,
ctest `cvode_lu_<batch>_<mech>`) replaces SPGMR with the fixed-pattern
sparse LU. The design, from CVODE's `cvode_ls.c` (SUNDIALS 7.9):

- **The solver is of type `SUNLINEARSOLVER_DIRECT`, with a matrix.** CVODE
  calls the Jacobian function (`batch_jacobian`) into a block-diagonal
  `SUNMatrix_cuSparse` (one block per state, the `jacobian_pattern`, values
  state-major), keeps a copy of `J` and reuses it over steps, forms `M = I -
  gamma J` with `SUNMatScaleAddI` (the pattern has the diagonal), and scales
  the solution by `2 / (1 + gamrat)` when `gamma` has changed since the last
  setup (BDF, matrix-based solvers).
- **`SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.{h,cu}`)** factors `M` in setup
  (`batch_lu_factor`, the LU from an assembled `M`; the `n` pivot flags are
  copied back) and solves with `batch_lu_solve`. A flagged pivot is returned
  as `SUNLS_LUFACT_FAIL`, which CVODE treats as recoverable (smaller step).
- **Not matrix-embedded.** CVODE never calls the setup of a
  `SUNLINEARSOLVER_MATRIX_EMBEDDED` solver (`cvLsSetup` returns at once,
  `cvLsInitialize` disables it) and does not scale its solution, so such a
  solver would rebuild `J` and refactor at every Newton iteration.

Two things were needed to make it work, both found on the H2/CO ignition
and burning batches, where the first version hit CVODE's 100,000-step limit
(no pivot was ever flagged, but every Newton iteration failed):

1. **The Jacobian of the clamped RHS.** The RHS clamps `Y_k` to [0, 1], so
   for a radical slightly below 0 it does not depend on `Y_k`. The Jacobian
   kept the unclamped derivative there, so `M_kk = 1 + gamma |J_kk|` where
   the true value is 1, and the Newton iteration stalled. `batch_jacobian`
   now zeroes the column of every `y_m` outside its clamp
   (`docs/jacobian.md`). The FixedMW approximation was not the cause: at
   the initial states the contraction factor of the Newton iteration with
   the FixedMW against the full Jacobian, `rho(I - M_fixed^-1 M_full)`, is at
   most 0.16 (H2/CO burning, `gamma` 1e-6 s).
2. **The `Y_k >= 0` constraint** (`CvodeTolerances::nonnegative`, default on,
   as the CPU reference). Without it, a Newton overshoot of a fast species
   below 0 persists: OCHO at -9.8e-9 on an H2/CO burning state, paid by
   +7.5e-9 of CO and CO2, against 1e-23 in the reference: 1.5e6 tolerance
   units. The LU, with a Jacobian lagged over steps, overshoots more than
   SPGMR's exact `J v`.

The constraint does not suit SPGMR: with it, H2/CO ignition takes 13,367
steps and 227 s instead of 937 steps and 11 s, and burning and cold exceed
their limits. The `cvode_batch_*` tests therefore keep SPGMR's M3.3 setup
(`--unconstrained 1`), and the `cvode_lu_*` tests run constrained.

### Counters (2026-11-04)

GTX 1650 Ti Max-Q, CUDA 12.6, Release, 200 states, dt 1e-5 s, rtol 1e-7,
`Y >= 0`. Max error against the M3.2 reference in tolerance units; ctest
limits: cold 100, ignition 6e5, burning 3e3, mixed 6e4. NVECTOR_CUDA's
reductions use atomics, so repeated runs differ slightly.

| Batch | LU: steps | Newton iters | J evals | LU setups | Max error | Wall | SPGMR constrained: steps | Wall |
|---|---|---|---|---|---|---|---|---|
| H2/CO cold | 4 | 4 | 1 | 3 | 0.014 | 0.025 s | 10 | 0.14 s |
| H2/CO ignition | 1,293 | 1,871 | 71 | 217 | 1,090 | 4.0 s | 13,367 | 227 s |
| H2/CO burning | 326 | 574 | 43 | 102 | 189 | 1.3 s | 11,489 | 249 s |
| H2/CO mixed | 501 | 715 | 14 | 71 | 8,090 | 1.4 s | 2,059 | 18.7 s |
| GRI 3.0 cold | 3 | 3 | 1 | 3 | 0.0017 | 0.074 s | 3 | 0.037 s |
| GRI 3.0 ignition | 1,795 | 2,943 | 48 | 262 | 174 | 10.8 s | 1,546 | 33.9 s |
| GRI 3.0 burning | 1,576 | 2,584 | 42 | 209 | 110 | 9.4 s | 2,444 | 48.9 s |
| GRI 3.0 mixed | 49 | 67 | 1 | 7 | 942 | 0.27 s | 490 | 10.7 s |

Against SPGMR in its M3.3 setup (unconstrained), timed in the same session
as whole ctest processes (`cvode_batch_*` against `cvode_lu_*`, 2026-11-04):
H2/CO ignition 13.5 s against 4.7 s, burning 12.8 s against 1.6 s, mixed 3.2 s
against 1.7 s; GRI ignition 30.9 s against 10.5 s, burning 49.6 s against
9.2 s, mixed 8.7 s against 0.56 s. That is 1.9x (H2/CO mixed) to 16x (GRI
mixed) in favour of the LU. On H2/CO ignition and mixed the LU takes more
steps than unconstrained SPGMR (1,293 against 946, 501 against 319, M3.3
table): the constraint rejects steps.

**Open problem: constraint stalls.** On larger batches some LU runs stall
on the constraint: H2/CO mixed with 1000 states stalled in 5 of 6 runs,
one of them measured at 13,944 steps, 13,485 constraint failures and 13,494
Jacobian evaluations (143.6 s); the run that did not stall took 920 steps
with 15 constraint failures. NVECTOR_CUDA's atomic reductions make runs
differ, so a batch can stall or not from run to run.
