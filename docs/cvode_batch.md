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
  setup (BDF, matrix-based solvers).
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
