# Real cell states from a Basilisk run (M4.1, first look)

The synthetic batches of M3.2 (cold, ignition, burning, mixed) decide nothing
about Phase 4 by themselves: what matters is the batch that the Basilisk
chemistry step actually hands over. This page records the first dump of real
cell states, from the Fatehi case of the sandbox
(`~/basilisk/basilisk-sandbox-rcaraccio`, `run/fatehi-combustion.c`: a
biomass pellet burning in air at 1123 K, `biomass/Solid-gas-88`, 87 gas
species, axisymmetric, level 11, 32 MPI ranks), and its replay through
cuSMOKE on the laptop and on the A30. Measured 2026-11-13.

## How the states were taken

**The dump.** `CHEMISTRY_DUMP` in the sandbox's `src/chemistry.h` (off by
default; not committed in the sandbox) writes, for the first N steps of a
run, the gas cells at the entry of each call of the gas reactor, before the
frozen-cell gate: one `chemdump-<iter>-<half>-<pid>.cells` per rank and
half, in the format of the sandbox's `export.py`, plus a `.meta` file with,
per cell, P, the gate flag, the CPU time of OpenSMOKE++'s solve and its
number of RHS evaluations (counted through a wrapper around the same RHS,
so the run does not change). `misc/chemdump-merge.py` joins the ranks.

**The run.** `fatehi-11std3` (sandbox clone `basilisk-sandbox-binning`,
412cbd8), restarted from its snapshot at t = 15 s (steady flame, Tmax about
2175 K) with `-DCHEMISTRY_DUMP=3`, the same 32 ranks, to t = 15.0003 s
(cluster: `combustion/chemdump/`, job 650647). The case uses the Strang
split: each step calls the gas reactor twice over `dt/2`, the first time at
the start of the step, the second after advection and diffusion. Steps
dumped: iterations 134064 to 134066, dt 5.538e-5, 5.538e-5 and 4.154e-5 s
(`tsolve.dat`).

**The replay.** `make_reference --cells` (`docs/reference.md`) turns each
merged `.cells` into a dataset: `Y < 0` clipped, P = 101325 Pa for every
cell, `rho` and `cp` frozen, `dt` = the half step. Tolerances: those of the
run's stiff solver, OpenSMOKE++'s `ODE_Parameters` defaults, rtol
`100 FLT_EPSILON` = 1.19e-5 and atol 1e-10 (on Y and T). CPU: CVODE with
`Y >= 0` (`make_reference --from`). GPU: option A (`test_cvode_batch`,
direct LU) and option C (`test_rosw_batch --twin 0`). On the A30, the job
script is `bench/results/fatehi_20261113/sge_fatehi_replay.sh` (job 650648).

Data (git-ignored): `bench/results/fatehi_20261113/` (`merged/` the dumps,
`datasets/` the cuSMOKE datasets, `replay_650648.out` the A30 output,
`fatehi-11dump.log` the run's log).

## What the run's own solver does

From the `.meta` files (OpenSMOKE++ multi-value Gear solver, dense, inside the
run; CPU time summed over the 32 ranks):

| Step | Half | Gas cells | Skipped by the gate | Solve CPU | Per cell, median / max | RHS evaluations, median / p90 / p99 / max |
|---|---|---|---|---|---|---|
| 134064 | 1 | 8116 | 46 | 20.9 s | 2.46 / 27.2 ms | 100 / 118 / 134 / 961 |
| 134064 | 2 | 8116 | 54 | 45.3 s | 4.48 / 28.1 ms | 144 / 322 / 535 / 1027 |
| 134065 | 1 | 8071 | 47 | 21.4 s | 2.52 / 19.3 ms | 101 / 121 / 140 / 691 |
| 134065 | 2 | 8071 | 54 | 45.4 s | 4.49 / 31.5 ms | 144 / 322 / 536 / 1109 |
| 134066 | 1 | 8086 | 47 | 21.0 s | 2.46 / 26.6 ms | 100 / 118 / 132 / 894 |
| 134066 | 2 | 8086 | 54 | 40.0 s | 4.11 / 24.3 ms | 135 / 282 / 494 / 847 |

- **The second half costs about twice the first** (2.1×), with the same
  `dt/2` and the same cells: its input is the state after transport, which
  mixes fresh gas into hot cells, while the first half starts from the
  previous step's chemistry. The run's own log agrees over its 2965 steps
  from 15 to 15.2 s: the second gas half alone (`S2`) costs a median 1.34×
  the whole first chemistry event, solid reactor included.
- **The gate removes under 1% of the cells.** The batch is every gas cell,
  median 1630 K, about half of them above 1500 K: not the 99%-cold "mixed"
  batch of M3.2.
- **The tails are moderate.** At the run's tolerance and half step, the
  slowest cell takes 1109 RHS evaluations against a median of 144; there is
  no cell with the thousand-step chains of the synthetic ignition batch.

An earlier export of the snapshot at t = 15.2 s (the states after a step,
`~/binning-report/snapshot-test/cells-std3-15.2.bin`, P and the gate not
recorded) gave the easy half only: replayed over `dt/2`, a median 9 and a
maximum 60 CVODE steps.

## Replay on the laptop

GTX 1650 Ti Max-Q against the i7-1065G7 on 8 threads, Release, step 134065:

| Half | CPU CVODE, 8 threads | CVODE steps, median / max | GPU option C (steps per state, median / max) | GPU option A (batch steps) |
|---|---|---|---|---|
| 1 | 7.81 s | 9 / 63 | 3.04 s (2 / 35) | 2.96 s (38) |
| 2 | 14.2 s | 39 / 105 | 8.05 s (15 / 79) | 4.65 s (81) |

The CPU replay on cuSMOKE's RHS sees the same 2× between the halves as
OpenSMOKE++ in the run. Steps 134064 and 134066 give the same picture (CPU
half 2: median 39 and 34 steps against 8 and 8 for half 1).

## Replay on the A30

A30 against 16 cores of the EPYC 9684X (`make_reference --threads 16`,
OpenMP pinned), job 650648. GPU times: the second of two runs each (the two
agree within 0.2 s), wall time of the whole call including allocation and
transfers.

| Step | Half | CPU CVODE, 16 threads | GPU option C | GPU option A | CPU ÷ A | CPU ÷ C |
|---|---|---|---|---|---|---|
| 134064 | 1 | 1.41 s | 2.30 s | 0.66 s | 2.1 | 0.61 |
| 134064 | 2 | 2.69 s | 4.20 s | 1.01 s | 2.7 | 0.64 |
| 134065 | 1 | 1.43 s | 1.75 s | 0.64 s | 2.2 | 0.82 |
| 134065 | 2 | 2.68 s | 4.20 s | 1.02 s | 2.6 | 0.64 |
| 134066 | 1 | 1.40 s | 1.53 s | 0.65 s | 2.2 | 0.91 |
| 134066 | 2 | 2.48 s | 3.58 s | 0.95 s | 2.6 | 0.69 |

(`make_reference` reports "FAILED" on every dataset: its element-drift check,
1e-10, is meant for the tight reference; at rtol 1.19e-5 the drift is 2e-9 to
3e-8. The times are valid.)

For a whole chemistry step (both halves, step 134065): CPU 4.1 s on 16
threads, about 66 CPU seconds, which matches the run's own solves of that
step (21.4 + 45.4 s of OpenSMOKE++ CPU time); option A 1.66 s, the
throughput of about 40 EPYC cores; option C 5.95 s.

## What it shows

1. **On this workload option A wins, on the A30 and on the laptop.** All
   cells share 38 to 81 batch steps, few enough that one step size for the
   whole batch costs little, and option A's kernels run with full warps.
2. **Option C loses to the CPU on the A30.** Its steps per state spread
   from a median of 15 to a maximum of 79 on the hard half, so warps wait
   for their slowest lane, and one thread's step is slow (the per-thread
   latency of `docs/profiling.md`, "Option C kernel"). From laptop to A30,
   option A gained 4.6× on half 2 (4.65 → 1.02 s), option C 1.9× (8.05 →
   4.20 s). A work queue or warp-per-state would have to gain more than 4×
   to catch option A here.
3. **The synthetic "mixed" batch is not this workload.** It made the
   per-state integrator look necessary (one CVODE for 99% cold states and a
   few igniting ones takes the stiff states' steps); the real batch is
   uniformly hot and moderately stiff.

## Where option A's time goes

Per state over the hard half (step 134065, half 2), option A does 2 Jacobian
evaluations, 18 LU setups (assemble + factor), 96 RHS evaluations and 93
triangular solves for the whole batch: BDF with modified Newton keeps `J`
and the factors across steps, and CVODE re-evaluated `J` twice in 81 steps.
Option C, for comparison, makes 19.6 Jacobians and 21.2 factorizations per
state (Rosenbrock needs `J` at every step). That is the main reason option A
is ahead on this workload.

**Fixed cost per call.** The hard half with dt = 1e-12 s (3 steps, 1
Jacobian, 2 setups) takes 0.134-0.167 s on the A30 (three runs, job
650662). Under Nsight Systems its kernels take about 0.145 s of 0.177 s, so
setup, teardown and copies cost about 0.03 s per call: a persistent handle
(M4.3) would save about 3% per call. On the laptop the same call takes
0.52-0.57 s, mostly its kernels.

**Kernels.** Laptop: Nsight Compute durations, base clocks
(`bench/ncu_budget.py`, `ncu_A_half2.csv`). A30: Nsight Systems, CUDA trace
only (the node refuses GPU performance counters to users,
`ERR_NVGPUCTRPERM`; job 650663, `nsys_650663.out`). Hard half:

| Kernel | Launches | Laptop, ms per launch | Laptop share | A30, ms per launch | A30 share | A30 speedup |
|---|---|---|---|---|---|---|
| `lu_factor` (assemble + factor) | 18 | 94.0 | 31.6% | 20.0 | 35.9% | 4.7× |
| `batch_rhs` | 96 | 22.3 | 40.0% | 2.86 | 27.4% | 7.8× |
| `lu_solve` | 93 | 4.37 | 7.6% | 1.71 | 15.8% | 2.6× |
| `batch_jacobian` | 2 | 100 | 3.7% | 42.2 | 8.4% | 2.4× |
| `scaleAddIKernelBCSR` (SUNDIALS, `I - gamma J`) | 18 | 34.7 | 11.7% | 4.67 | 8.4% | 7.4× |
| CVODE vector operations | about 2300 | | about 5% | | about 4% | |

On the A30 the kernels fill 1.00 s of the 1.06 s call (0.66 of 0.71 s on
the easy half); copies total 27 ms. The FP64-heavy RHS gains most from the
A30, the memory- and latency-bound LU least, so on the A30 the sparse linear
algebra (factor, solve, `I - gamma J`) is 60% of option A's time.

**Fewer LU setups.** CVODE refactors when gamma has changed by more than 30%
(`CVodeSetDeltaGammaMaxLSetup`) or every 20 steps
(`CVodeSetLSetupFrequency`); `test_cvode_batch --dgmax G --msbp K` sets
them (`CvodeTolerances`). Laptop, hard half:

| Setting | Wall | Steps | Newton iterations | Jacobians | LU setups | Error p99 / max (tolerance units) |
|---|---|---|---|---|---|---|
| default (0.3, 20) | 4.68 s | 81 | 93 | 2 | 18 | 10.6 / 34.1 |
| `--dgmax 0.5` | **4.28 s** | 88 | 100 | 2 | 14 | 9.9 / 34.2 |
| `--dgmax 1` | 6.93 s | 127 | 170 | 3 | 22 | 9.9 / 33.3 |
| `--dgmax 2` | 4.63 s | 116 | 135 | 3 | 10 | 18.6 / 64.0 |
| `--msbp 50` | 4.68 s | 81 | 93 | 2 | 18 | 10.6 / 34.1 |
| `--dgmax 1 --msbp 50` | 4.79 s | 126 | 158 | 2 | 8 | 11.4 / 33.3 |
| `--dgmax 2 --msbp 100` | 7.19 s | 170 | 251 | 3 | 11 | 32.7 / 155 |

A30, step 134065, the experiment build `gpu/cuSMOKE-exp` (job 650666, two
runs each, identical to 0.001 s):

| `--dgmax` | Half 1 wall | Steps | LU setups | Error max | Half 2 wall | Steps | LU setups | Error max | Both halves |
|---|---|---|---|---|---|---|---|---|---|
| default (0.3) | 0.636 s | 38 | 14 | 120 | 1.020 s | 81 | 18 | 34 | 1.656 s |
| 0.4 | 0.637 s | 40 | 14 | 121 | 0.957 s | 81 | 16 | 43 | 1.594 s |
| 0.5 | 0.618 s | 42 | 13 | 124 | 0.956 s | 88 | 14 | 34 | **1.574 s** (−5%) |
| 0.6 | 0.581 s | 41 | 11 | 188 | 0.976 s | 95 | 12 | 33 | 1.557 s |
| 0.8 | 0.597 s | 52 | 9 | 125 | 1.051 s | 100 | 14 | 33 | 1.648 s |

0.6 is marginally faster in total but raises the largest error of half 1
from 120 to 188 tolerance units; 0.5 keeps the errors and saves 5%.

Every setup here comes from gamma (`--msbp` changes nothing alone). Keeping
the factors longer costs Newton iterations and steps, which cost RHS
evaluations and solves: the best setting, 0.5, saves 9% of the hard half
on the laptop and 5% of a whole chemistry step on the A30. Fewer
factorizations are not a large lever; making each one, and the `I - gamma J`
step before it, cheaper is (`CVodeSetLinSysFn` with `assemble_lu(gamma, J)`
directly into the factors would remove the SUNDIALS kernel).

## Limits

- One snapshot, late in the burn with a steady flame. The ignition of the
  pellet and the devolatilization peak may be stiffer and less uniform.
- P = 101325 Pa for every cell in the replays above. Since 2026-11-16
  `make_reference --cells` reads each cell's P (`Pref + p`) from the
  `.meta` file (`docs/reference.md`, "Cells of a Basilisk run").
- cuSMOKE's physics: `rho` and `cp` frozen over the call, no radiation,
  `Y_k` not clamped below 0. The sandbox's reactor under `VARPROP`
  recomputes `rho` and `cp` at each evaluation and adds the optically thin
  radiation (M3.1, "still to match"). The CPU replay's cost matches the
  run's, but the end states were not compared with the run's: the dump of
  2026-11-13 has no end states. Since 2026-11-16 `CHEMISTRY_DUMP` writes
  them (`.end`) and `make_reference` compares the replay with them; the
  Fatehi dump has to be taken again for that.
- GPU times include allocation and the host-device copies on every call;
  the persistent buffers of the C API (M4.3) would remove the allocation.
