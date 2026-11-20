# Which integrator Phase 4 uses (M3.7, 2026-11-19)

## Decision

**Phase 4 uses option C**: `rosw_batch` (`src/RoswBatch.h`), ROS34PW2 per
state, warp-per-state with the lanes chosen by `warp_state::auto_lanes`,
Jacobian age 20 (the default since 2026-11-19). **Option A** (`cvode_batch`,
CVODE BDF over the batch on the M3.5 LU, `WarpBatch` kernels) stays as the
baseline and the fallback. **Option B** (one CVODE per group of states sorted
by cost) is not built.

This reverses the conclusion of `docs/snapshot.md` (2026-11-13, "option A
wins"), which compared the thread-per-state kernels of both options.

## The measurements

All on the A30 (node-c-2, driver 565.57.01, Release, sm_80), each GPU run
repeated and the fastest taken; the CPU is serial CVODE per state on 16
threads of an EPYC 9684X. Full tables in `bench/README.md`.

| Workload | Job | C ahead of A | Totals or range |
|---|---|---|---|
| Fatehi replays, 6 Strang halves, 8,071 cells, Solid-gas-88, run's tolerances | 652698 | tie | C (age 20) 3.68 s, A 3.78 s, CPU 12.25 s |
| Synthetic batches, H2/CO, GRI 3.0, CRECK 114, 1k to 16k states | 652698 | 30 of 36 points | A / C from 0.40 to 12 |
| CRECK 368 and 621, 1k to 16k states | 652729 | 18 of 20 points | A / C from 0.59 to 20 |

On Fatehi the two options trade wins by half step: C is faster on the easy
first halves (0.23 to 0.29 s against 0.45 to 0.56 s), A on the hard second
halves (0.71 to 0.81 s against 0.86 to 1.04 s). The run-to-run scatter on
node-c-2 is up to 2× for one method; the sums of the medians are 3.98 s (C)
and 4.00 s (A). On the real workload the two are not distinguishable.

### Update, 2026-11-20 (job 662801)

Both options are faster since then: C runs one-warp blocks capped at 128
registers, now its default (`docs/profiling.md`, "Option C launch shape on the
A30"), and A assembles `I - gamma J` inside its LU setup (`docs/cvode_batch.md`,
"Fused setup"). Same node, one job, fastest of 3 runs per half:

| Fatehi half | C (w1lb16, age 20) | A (fused) |
|---|---|---|
| 134064-1 | **0.178 s** | 0.379 s |
| 134064-2 | 0.667 s | **0.615 s** |
| 134065-1 | **0.180 s** | 0.353 s |
| 134065-2 | 0.663 s | **0.604 s** |
| 134066-1 | **0.171 s** | 0.355 s |
| 134066-2 | **0.572 s** | 0.599 s |
| Sum | **2.43 s** | 2.91 s |

C is now 16% faster on the sum. A still wins two of the three hard halves,
by 8 to 9%. The CPU was not rerun in this job.

## Why C

1. **Option A's cost depends on how alike the states are; C's does not.**
   One CVODE over the batch takes the steps of its stiffest state at every
   moment of `dt`, so its cost is set by the step inflation `I` = batch
   steps / mean steps per state. On the Fatehi cells `I` is 2 to 3.4 (the
   cells are quasi-steady over a call and their fine-step phases coincide);
   on the synthetic ignition and burning batches it is 14 to 18. C gives
   every state its own steps, so it has no `I`.
2. **A's losses are unbounded, C's are not.** Where A wins, it wins by at
   most 2.5× (GRI mixed at 1,000 states, A / C 0.40), elsewhere by 1.04 to
   1.7×. On the mixed batches at 4,000 states and above, whose states differ
   most, C wins by 1.6 to 20× (CRECK 368 mixed at 16,000: 380 s against
   18.6 s). The Fatehi snapshot is from a quasi-steady phase; an
   ignition or devolatilization phase is not measured yet (M4.2), and there
   the cells will differ more, which is A's bad case.
3. **C's memory does not grow with the batch.** Its per-state work (`J`, the
   LU factors, the stages) exists once per resident lane group, not per state
   (`docs/layout.md`, "Warp-per-state"). A keeps `J` and its factors for
   every state: 13.8 GB peak on CRECK 368 at 16,000 states, and CRECK 621 at
   16,000 would need about 24 GB, more than the A30 has.
4. **Accuracy is the same.** On Fatehi C's maximum errors against the CPU are
   equal or smaller than A's (27 against 152 tolerance units on 134066,
   half 2). On CRECK 368 and 621 every GPU method is 9e3 to 1.7e4 tolerance
   units from the CPU on ignition and burning, as on 2026-11-05; C's errors
   are about 1.1 times A's there, up to 6 times on the mixed batches. No run
   of either option failed.

## Where A still wins

- **Many states of a small mechanism with chemistry**: H2/CO ignition at
  4,000 and 16,000 states, burning at 16,000 (A / C 0.65 to 0.85), and GRI
  burning at 16,000 (0.96). With 62 reactions a state gives a lane group
  little to share, and the per-state serial parts (the LU's row loop, step
  control) dominate.
- **Mixed batches at 1,000 states** (GRI 0.40, CRECK 114 0.71, CRECK 368
  0.59, CRECK 621 0.78): few states and one stiff group, so A's shared steps
  are few.
- **The hard Fatehi halves**, by 10 to 25% in job 652698. With both options'
  2026-11-20 defaults, A wins two of the three, by 8 to 9% (update above).

## Jacobian age 20

| Workload | Age 1 | Age 20 |
|---|---|---|
| Fatehi, 6 halves | 4.72 s | 3.68 s |
| CRECK 368 and 621 | within 6% of age 20 | |
| H2/CO ignition, 16,000 states | 4.29 s | 10.4 s |
| H2/CO burning, 16,000 states | 1.43 s | 2.83 s |

Age 20 is the default because it wins on the real workload; on the large
mechanisms the LU factor, not `J`, dominates and the age does not matter. On
H2/CO with many igniting states it costs up to 2.4×: the adaptive reuse
(retry and backoff, `docs/rosenbrock.md`, "Jacobian reuse") does not catch
those states fast enough. Pass `jacobian_age = 1` there.

## Why not option B

B groups states by expected cost and runs one CVODE per group (the Zero-RK
recipe), to cut A's step inflation without a per-state integrator. C already
removes the inflation entirely, ties A on the workload where inflation is
small, and needs no cost predictor or group bookkeeping. B would at best
land between A and C; building it would not change the decision.

## The GPU against the CPU

The decision is between GPU options; whether the GPU pays at all is M4.2's
gate and M3.8's curve. What these jobs show against 16 EPYC threads:

- **Fatehi**: 3.3× (3.68 against 12.25 s).
- **Cold batches**: up to 26× on the large mechanisms.
- **Ignition and burning**: the GPU wins only from CRECK 114 at 16,000
  states up (0.89 to 0.97 for CRECK 114; 0.92 to 1.19 for CRECK 368 and
  621, where the CPU baseline is dense LU). On H2/CO and GRI the CPU is
  faster at every size measured except H2/CO burning at 16,000 (0.86).

## What would change it

- **An ignition or devolatilization snapshot (M4.2)** where A beats C would
  bring A back for that phase. The expectation is the opposite (point 2).
- **Kernel optimizations** can move the small-mechanism points either way.
  Two are done since this note (update above): C's register cap (23% on
  Fatehi on the A30) and A's fused setup (14 to 19%). Still open on C: the
  LU factor's dependent index loads and level scheduling of its rows
  (`docs/profiling.md`).
- **CUDA lazy module loading** (15 to 186 ms per process, `bench/README.md`,
  "Nsight Systems on the A30") inflates the small runs of both options in the
  benchmarks; a solver that calls the chemistry every time step pays it
  once.
