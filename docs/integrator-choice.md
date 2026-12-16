# Choice of integrator

## Decision

**Option C is the production integrator**: `rosw_batch` (`src/RoswBatch.h`),
ROS34PW2 per state, warp-per-state with the lanes chosen by
`warp_state::auto_lanes`, one-warp blocks capped at 128 registers, Jacobian
age 20. The C API uses it. **Option A** (`cvode_batch`, CVODE BDF over the
batch on the fixed-pattern sparse LU, `WarpBatch` kernels, fused setup) stays
as the baseline and the fallback. **Option B** (one CVODE per group of states
sorted by cost) is not built.

## The measurements

All on the A30 (node-c-2, driver 565.57.01, Release, sm_80), each GPU run
repeated and the fastest taken; the CPU is serial CVODE per state on 16
threads of an EPYC 9684X. The Fatehi replays are 6 Strang halves of 8,071
cells of a Basilisk run on Solid-gas-88 at the run's tolerances
(`docs/snapshot.md`); the synthetic batches are those of `make_reference`
(cold, ignition, burning, mixed; rtol 1e-7) at 1,000 to 16,000 states.

Fatehi, both options at their current defaults, fastest of 3 runs per half:

| Fatehi half | C | A |
|---|---|---|
| 134064-1 | **0.178 s** | 0.379 s |
| 134064-2 | 0.667 s | **0.615 s** |
| 134065-1 | **0.180 s** | 0.353 s |
| 134065-2 | 0.663 s | **0.604 s** |
| 134066-1 | **0.171 s** | 0.355 s |
| 134066-2 | **0.572 s** | 0.599 s |
| Sum | **2.43 s** | 2.91 s |

C is 16% faster on the sum; A wins two of the three hard halves, by 8 to 9%.
With the previous kernels of both options (4-warp blocks for C, unfused setup
for A) the two tied: C 3.68 s, A 3.78 s, against 12.25 s for the CPU.

Synthetic batches (previous kernels of both options):

| Workload | C ahead of A | A / C |
|---|---|---|
| H2/CO, GRI 3.0, CRECK 114, 1k to 16k states | 30 of 36 points | 0.40 to 12 |
| CRECK 368 and 621, 1k to 16k states | 18 of 20 points | 0.59 to 20 |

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
   18.6 s). The Fatehi snapshot is from a quasi-steady phase; in an ignition
   or devolatilization phase the cells will differ more, which is A's bad
   case.
3. **C's memory does not grow with the batch.** Its per-state work (`J`, the
   LU factors, the stages) exists once per resident lane group, not per state
   (`docs/layout.md`, "Warp-per-state"). A keeps `J` and its factors for
   every state: 13.8 GB peak on CRECK 368 at 16,000 states, and CRECK 621 at
   16,000 would need about 24 GB, more than the A30 has.
4. **Accuracy is the same.** On Fatehi C's maximum errors against the CPU are
   equal or smaller than A's (27 against 152 tolerance units on 134066,
   half 2). On CRECK 368 and 621 every GPU method is 9e3 to 1.7e4 tolerance
   units from the CPU on ignition and burning at rtol 1e-7; C's errors are
   about 1.1 times A's there, up to 6 times on the mixed batches. No run of
   either option failed.

## Where A still wins

- **Many states of a small mechanism with chemistry**: H2/CO ignition at
  4,000 and 16,000 states, burning at 16,000 (A / C 0.65 to 0.85), and GRI
  burning at 16,000 (0.96). With few reactions a state gives a lane group
  little to share, and the per-state serial parts (the LU's row loop, step
  control) dominate.
- **Mixed batches at 1,000 states** (GRI 0.40, CRECK 114 0.71, CRECK 368
  0.59, CRECK 621 0.78): few states and one stiff group, so A's shared steps
  are few.
- **The hard Fatehi halves**, by 8 to 9%.

## Jacobian age 20

| Workload | Age 1 | Age 20 |
|---|---|---|
| Fatehi, 6 halves (4-warp blocks) | 4.72 s | 3.68 s |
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
removes the inflation entirely, ties or beats A on the workload where
inflation is small, and needs no cost predictor or group bookkeeping. B would
at best land between A and C.

## The GPU against the CPU

Whether the GPU pays at all, as a function of the batch size and against a
CPU of the same price, is in `docs/speedup.md`. Against 16 EPYC threads in
these runs: 3.3× on Fatehi (previous kernels), up to 26× on cold batches of
the large mechanisms; on ignition and burning the GPU wins only from CRECK 114
at 16,000 states up, and on H2/CO and GRI the CPU is faster at every size
measured except H2/CO burning at 16,000.

## What would change it

- **An ignition or devolatilization snapshot** where A beats C would bring A
  back for that phase. The expectation is the opposite (point 2).
- **Kernel optimizations** can move the small-mechanism points either way.
  Still open on C: the LU factor's dependent index loads and level scheduling
  of its rows (`docs/profiling.md`).
