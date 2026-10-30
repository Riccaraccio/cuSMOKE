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
