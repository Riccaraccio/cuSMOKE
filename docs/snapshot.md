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

Since 2026-11-17 option C runs warp-per-state with adaptive Jacobian reuse
(`docs/rosenbrock.md`, "Optimizations (2026-11-17)"). On the A30 (job
652421, fastest of three runs, a noisy node: see there) it takes 0.32 s on
half 1 and 0.98 s on half 2 of step 134065 at jacobian age 20, 1.30 s for
the step: ahead of option A's 1.66 s above.

Side by side in one job (2026-11-18, job 652698, fastest of three runs; table
in `bench/README.md`, "Option A warp-per-state against option C and the CPU"),
with option A on `WarpBatch`: the six halves of steps 134064-66 take 3.78 s
with option A, 3.68 s with option C at age 20, 5.29 s with option A on the
thread kernels and 12.25 s on the CPU (16 threads). Option C wins the easy
first halves, option A the hard second ones. Point 1 below is about the
thread-per-state kernels of both options.

## What it shows

Superseded on 2026-11-18 by the warp-per-state kernels of both options,
which tie on this workload: `docs/integrator-choice.md` (M3.7). The points
below are about the thread-per-state kernels of 2026-11-13.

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

## End states against the run (2026-11-16)

**The dump, again.** The same run as job 650647, with the end states:
cluster `combustion/chemdump2/` (its `src/` is that of `chemdump/`, with
`chemistry.h` of sandbox commit 9794bad, which adds the `.end` files and the
`CHEMDUMP` log line), job 652014, same restart file. Data (git-ignored):
`bench/results/fatehi_20261116/` (`merged/`, `datasets/` with
`replay-*.bin`, `run-*.bin` and `tight-134064-1.bin`, `replay_logs/`,
`fatehi-11dump.log`). The `.cells` of the first five halves are bit for bit
those of 650647, and the `.meta` too, except the CPU time. The last half
(134066-2) has the same 8086 cell positions in another rank order, and 7035
cells differ, by up to 0.25 K: the transport of the last step went another
way, most likely through the load balancing (`LB_AUTO`, from measured
times). `dtc` from the log: 2.7692e-5 s (134064, 134065) and 2.0769e-5 s
(134066), half of `tsolve.dat`'s `dt`.

**The replay.** `make_reference --cells` on each half, on the laptop: P of
each cell from `.meta` (101325 to 101326 Pa), the gated cells apart, the
run's tolerances (rtol 1.19e-5, atol 1e-10), CVODE with `Y >= 0`, cuSMOKE's
physics. Errors in tolerance units, the run as the reference, max over the
components of each solved cell (species clamped to [0, 1]):

| Half | Solved cells | Median | p99 | Max | Run's cells with some `Y_k < -1e-8` (`< -1e-6`) | Most negative `Y_k` in the run | Max over cells without them | `T_run - T_replay`, median of cells above 1500 K |
|---|---|---|---|---|---|---|---|---|
| 134064-1 | 8070 | 15.0 | 105 | 5.9e5 | 103 (16) | -3.5e-3 C6H10O5 | 11,623 | -0.300 K |
| 134064-2 | 8062 | 19.6 | 1691 | 7.0e4 | 2456 (334) | -1.5e-4 RME7 | 556 | -0.294 K |
| 134065-1 | 8024 | 14.9 | 96 | 1.8e5 | 179 (15) | -4.1e-4 C6H10O5 | 173 | -0.301 K |
| 134065-2 | 8017 | 19.6 | 1266 | 6.9e4 | 2461 (280) | -2.2e-4 RME7 | 556 | -0.295 K |
| 134066-1 | 8039 | 11.5 | 76 | 6.8e4 | 121 (14) | -2.5e-4 C6H10O5 | 163 | -0.226 K |
| 134066-2 | 8032 | 14.4 | 1669 | 6.8e4 | 2143 (196) | -8.3e-4 RMBX | 304 | -0.222 K |

The gated cells (46 to 54 per half) agree to 5e-6 units: the run's
explicit step and CVODE agree where nothing happens.

**Referee.** Half 134064-1 integrated again at rtol 1e-9, atol_Y 1e-14,
atol_T 1e-8 K (`make_reference --from`, cuSMOKE's physics), as the
reference for both:

| Against the tight solution | Median | p99 | Max |
|---|---|---|---|
| the replay (run's tolerances) | 1.6 | 58 | 155 |
| the run's end states | 15.3 | 96 | 7.3e4 |

So the replay is an accurate solution of cuSMOKE's physics, and the
difference from the run comes from the run's side: its physics and its
solver.

What it shows:

1. **Radiation.** The species agree: the changes over the half of H2O, CO2,
   CO and O2 are the same in the run and the replay to well under 1% (median
   ratio 1.000), OH to about 1%. The temperature does not: the run ends
   0.22-0.30 K cooler than the replay in the cells above 1500 K, and agrees
   to 2e-4 K below; where the replay's T changes by more than 0.5 K, the
   run's change is 0.88-0.89 of it (median). A loss that grows with T and
   appears only in hot gas is the optically thin radiation of the sandbox's
   reactor, which cuSMOKE does not have. At 1.19e-5 relative, 0.3 K at
   1800 K is about 14 tolerance units: this sets the median error, through T
   and the radicals that follow it (H, OH and O set the largest error of
   most cells). The frozen `rho` and `cp` cannot explain it: the gas changes
   by 0.07 K over a half (median).
   **Confirmed 2026-11-30**: with the radiation in cuSMOKE's RHS
   (`make_reference --cells ... --radiation 1123`, the case's `TG0`;
   `docs/rosenbrock.md`, "Radiation"), half 134064-1 replays with
   `T_run - T_replay` of -0.0000 K (median of the 4367 cells above 1500 K;
   5th-95th percentile -0.014 to +0.002 K) instead of -0.300 K, and the
   replay's error against the run falls from median 15.0 / p99 105 to
   3.2 / 80 tolerance units (max unchanged, 5.9e5: the run's negative
   `Y_k`, point 2). Adding `--properties variable` (the sandbox's `VARPROP`)
   changes this little: median 3.25, p99 93, -0.0002 K; this dump alone does
   not show whether the run had `VARPROP`.
2. **Negative mass fractions in the run.** The run's solver (OpenSMOKE++,
   no `Y >= 0` constraint) leaves negative `Y_k` that its right-hand side,
   which reads them as 0, cannot bring back (the M3.2 finding, now in the
   real run): in the second halves 27-31% of the cells end with some
   `Y_k < -1e-8`, down to -8.3e-4 (RMBX); in the first halves 1-2%, down
   to -3.5e-3 (C6H10O5). The species that took the mass carries it (cell
   4999 of 134065-2: RME7 1.4e-14 -> -2.2e-4 in the run, MCROT 1.2e-5 ->
   7.0e-5 against 5.5e-6 in the replay). These cells give every error
   above about 600 units except one. The write-back of the run clips them to
   0, which adds mass: up to 5.2e-3 in a cell (sum of the negative `Y_k`;
   409 cells above 1e-6 in 134064-2).
3. **The run's solver error.** Without negative values, the largest error
   is 163-556 units, except one cell of 134064-1 at 1.2e4 (cell 1768,
   1174 K, CH2OHCH2CHO formed from 0: 3.48e-6 in the run, 5.13e-6 in the
   replay and in the tight solution to five digits). Radiation is small at
   1174 K, so this is most likely the run's solver.

For the M4.2 gate: the end states of option A and C will be compared with
the run's through `--run-out` (`run-*.bin`), but no GPU result can come
closer to the run than the CPU replay above until the physics match. What
to add to cuSMOKE's RHS: the optically thin radiation first; `rho` and `cp`
per evaluation matter less here. The run's negative `Y_k` are a defect of
the run, not a target to reproduce.

## Limits

- One snapshot, late in the burn with a steady flame. The ignition of the
  pellet and the devolatilization peak may be stiffer and less uniform.
- P = 101325 Pa for every cell in the replays above. Since 2026-11-16
  `make_reference --cells` reads each cell's P (`Pref + p`) from the
  `.meta` file (`docs/reference.md`, "Cells of a Basilisk run").
- cuSMOKE's physics in the replays above: `rho` and `cp` frozen over the
  call, no radiation, `Y_k` not clamped below 0. Since 2026-11-30 cuSMOKE
  has both of the sandbox's terms (`--properties variable`, `--radiation`;
  option C and the C API too), and with the radiation the replay matches
  the run's temperature (point 1 above).
- GPU times include allocation and the host-device copies on every call;
  the persistent buffers of the C API (M4.3) would remove the allocation.
