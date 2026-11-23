# Laminar-flame snapshots as benchmark batches

The Fatehi dump (`docs/snapshot.md`) is one workload: one mechanism (87
species), one grid. The laminar-flame runs of the binning study (sandbox
`run/laminarflame.c`: an axisymmetric coflow flame, fuel jet into air at
1 atm) were run with two fuels on AMR and uniform grids at levels 7 to 9,
and their Basilisk dumps hold every cell's state. Exported as cuSMOKE
datasets, they give real batches from 2000 to 65000 cells on two mechanisms
of different size, for the speed of the CPU, option C and option A.
Exported and measured 2026-11-23.

## Sources

`bench/flames/cases.txt` lists the cases, with the source dump and the step
of each. All dumps at t = 0.4, from the `mp` matrices of the binning study
(8 MPI ranks, no frozen-cell gate, each case restarted from a level-7 warm-up
at t = 0.3, adapted to its grid until 0.35).

| Case | Mechanism (gas species) | Run | Gas cells | T median / max | Cells > 1500 K | Cells < 400 K | dt of the run |
|---|---|---|---|---|---|---|---|
| h2-amr7 | `skeletal/hydrogen-solid` (21) | `mpamr7s0` | 2008 | 503 / 2108 K | 266 | 893 | 3.92e-5 s |
| h2-amr8 | same | `mpamr8s0` | 6634 | 720 / 2013 K | 1120 | 2311 | 1.44e-5 s |
| h2-amr9 | same | `mpamr9s0` | 22435 | 844 / 1980 K | 4218 | 5977 | 8.17e-6 s |
| h2-uni7 | same | `mpuni7s0` | 15040 | 300 / 2109 K | 274 | 13642 | 4.29e-5 s |
| h2-uni8 | same | `mpuni8s0` | 59200 | 300 / 2014 K | 1124 | 53588 | 1.98e-5 s |
| ic4-amr7 | `skeletal/isobuthanol-solid` (55) | `mpamr7b` | 2410 | 564 / 1967 K | 601 | 1007 | 2.47e-5 s |
| ic4-amr8 | same | `mpamr8s0` | 7996 | 826 / 1888 K | 2249 | 2504 | 1.22e-5 s |
| ic4-amr9 | same | `mpamr9s0` | 27226 | 975 / 1896 K | 8825 | 6765 | 7.38e-6 s |
| ic4-uni7 | same | `mpuni7s0` | 16384 | 300 / 1968 K | 574 | 15000 | 2.35e-5 s |
| ic4-uni8 | same | `mpuni8s0` | 65536 | 300 / 1888 K | 2266 | 60060 | 1.22e-5 s |

- **H2**: `laminarflame-amr`, archived on the cluster in
  `/ARCHIVIO/CHIMICA2/06/rcaraccio/basilisk/combustion/laminarflame-amr`.
  `s0` = per cell, no binning.
- **IC4** (isobutanol, `LF_FUEL 2`): `combustion/laminarflame-ic4r` on
  bulk_pool (the rerun without the negative-Y clip of the right-hand side).
  `mpamr7s0` and `mpamr7bf` stopped at t ≈ 0.395 with empty dumps, so
  `ic4-amr7` is the binning run `mpamr7b`. (The archived
  `laminarflame-ic4m` has an `mpamr7s0` dump at 0.4, but from the runs with
  the clip.)
- Neither fuel has a dump on the uniform level-9 grid: those runs stopped at
  t = 0.315 for the cost only.
- Every run: Strang split (the replay integrates over `dt/2`, `dt` the run's
  last step before the dump), P = 1 atm, the stiff solver at OpenSMOKE++'s
  `ODE_Parameters` defaults, rtol 1.19e-5 and atol 1e-10 (`chemistry.h`
  sets no tolerance).

**A dump is the state after a full step: the input of the first, easy half
of the next step.** On Fatehi the second half, after transport, costs twice
as much (`docs/snapshot.md`). These runs have no `CHEMISTRY_DUMP`, so the
second half is not in these batches.

The grids give two kinds of batch. AMR puts its finest cells around the
flame: a median of 500 to 975 K, 13 to 32% of the cells above 1500 K. A
uniform grid is mostly cold co-flow and far field: about 90% of the cells
below 400 K, like the synthetic "mixed" batch of M3.2.

## How the datasets are made

1. `bench/flames/export_cells.py <dump> <case>.cells` (numpy only, runs on
   the cluster with `~/miniforge3/envs/pyoomph/bin/python3`): reads the
   tree dump (version 170901, serial and MPI alike) and writes the gas cells
   in the format of the sandbox's `export.py`, the input of `make_reference
   --cells` (`docs/reference.md`). The reader and the mask
   (`gas_reactor_cell()`: `f < 1 - F_ERR`, 273 < T < 3500 K) are those of
   `~/binning-report/plots/{dumpread,rebin}.py`.
2. `bench/flames/make_datasets.sh <build> <cells-dir> <out-dir> [threads]`
   runs `make_reference --cells` for every case of `cases.txt` over `dt/2`,
   at the run's tolerances, with the mechanism of the run
   (`$OPENSMOKE_INTERFACE/kinetics/<mechanism>/kinetics`; the H2 one has the
   reactions of `tests/kinetics/hydrogen` plus a dummy element `K`). Its CPU
   CVODE integration gives `y1`.
3. `bench/flames/replay.sh <build> <datasets> <out.csv> [threads] [reps]`
   times CPU CVODE (`make_reference --from`), option C (`test_rosw_batch
   --twin 0`, defaults: warp per state, Jacobian age 20) and option A
   (`test_cvode_batch`, defaults: direct LU on the warp kernels) on every
   dataset, with `CUDA_MODULE_LOADING=EAGER`; the CSV keeps the fastest GPU
   run. On the A30: `bench/flames/sge_flames_replay.sh`, submitted from a
   folder holding it, `cases.txt`, `replay.sh` and `datasets/`.

Data (git-ignored): `bench/results/flames_20261123/` on the laptop
(`cells/`, `datasets/`, logs and CSVs; `h2old/` the first H2 export, from
the binning reruns kept on the laptop, superseded); on the cluster
`gpu/flames/`.

## What the reference integration sees

CPU CVODE over `dt/2` (`make_reference`, `Y >= 0`): a median of 3 to 5 steps
per cell, a maximum of 23 to 39 on H2 and 29 to 104 on IC4
(`make_datasets_*.log`). Element drift 8e-14 to 8e-9, and `make_reference`
passes on all ten. The half steps are short, 4 to 21 µs, against 21 to
28 µs on Fatehi: most cells take a few CVODE steps (one Rosenbrock step for
option C), and the cost is in the tail of cells in the flame front.

## A30

Job 665430 (2026-11-23, node-c-2): A30 against 16 cores of the EPYC 9684X
(`make_reference --threads 16`, OpenMP pinned), cluster Release build of
2026-11-20 (31397ff), three runs per GPU side, the fastest kept. GPU times
are the wall time of the whole call, with allocation and transfers
(`replay_665430.{out,csv}`). The IC4 cases were also run in job 665418 an
hour earlier, on the same node: every time within 4% of these.

| Case | States | CPU CVODE, 16 threads | Option C | C steps per state, median / max | Option A | A batch steps | CPU ÷ C | CPU ÷ A | A ÷ C |
|---|---|---|---|---|---|---|---|---|---|
| h2-amr7 | 2008 | 0.008 s | 0.006 s | 1 / 13 | 0.014 s | 17 | 1.3 | 0.6 | 2.3 |
| h2-amr8 | 6634 | 0.023 s | 0.008 s | 1 / 12 | 0.024 s | 13 | 2.9 | 1.0 | 3.0 |
| h2-amr9 | 22435 | 0.077 s | 0.016 s | 1 / 10 | 0.045 s | 11 | 4.8 | 1.7 | 2.8 |
| h2-uni7 | 15040 | 0.043 s | 0.010 s | 1 / 13 | 0.047 s | 16 | 4.3 | 0.9 | 4.7 |
| h2-uni8 | 59200 | 0.164 s | 0.035 s | 1 / 18 | 0.118 s | 17 | 4.7 | 1.4 | 3.4 |
| ic4-amr7 | 2410 | 0.128 s | 0.056 s | 1 / 74 | 0.082 s | 65 | 2.3 | 1.6 | 1.5 |
| ic4-amr8 | 7996 | 0.333 s | 0.032 s | 1 / 16 | 0.076 s | 17 | 10.4 | 4.4 | 2.4 |
| ic4-amr9 | 27226 | 1.112 s | 0.095 s | 1 / 23 | 0.250 s | 19 | 11.7 | 4.4 | 2.6 |
| ic4-uni7 | 16384 | 0.567 s | 0.045 s | 1 / 21 | 0.137 s | 18 | 12.6 | 4.1 | 3.0 |
| ic4-uni8 | 65536 | 2.231 s | 0.171 s | 1 / 16 | 0.502 s | 14 | 13.0 | 4.4 | 2.9 |

## Laptop

GTX 1650 Ti Max-Q, i7-1065G7 on 4 threads (the laptop's limit while it is in
use), the Release build in `~/cuSMOKE/build` (2026-11-20), two runs per GPU
side, the faster kept (`replay_laptop.csv` for IC4, `replay_laptop_h2.csv`
for H2).

| Case | States | CPU CVODE, 4 threads | Option C | Option A |
|---|---|---|---|---|
| h2-amr7 | 2008 | 0.040 s | 0.023 s | 0.101 s |
| h2-amr8 | 6634 | 0.141 s | 0.047 s | 0.161 s |
| h2-amr9 | 22435 | 0.510 s | 0.088 s | 0.347 s |
| h2-uni7 | 15040 | 0.287 s | 0.045 s | 0.309 s |
| h2-uni8 | 59200 | 1.17 s | 0.161 s | 1.09 s |
| ic4-amr7 | 2410 | 1.59 s | 0.160 s | 0.652 s |
| ic4-amr8 | 7996 | 3.68 s | 0.181 s | 0.602 s |
| ic4-amr9 | 27226 | 9.81 s | 0.532 s | 2.13 s |
| ic4-uni7 | 16384 | 6.94 s | 0.268 s | 1.21 s |
| ic4-uni8 | 65536 | 27.8 s | 0.979 s | 4.08 s |

The GPU times repeat within a few percent; the laptop's CPU times do not
(ic4-uni8: 14.4 s while the datasets were built, 18.1 s and 27.8 s in two
replays, as the load of the machine rose), so the CPU column is an upper
bound. The A30 table is the measurement.

## What it shows

1. **Option C wins every case, on both machines**, 1.5 to 4.7 times option
   A on the A30. Over a half step of 4 to 21 µs the median cell takes one
   Rosenbrock step, and option C pays for each cell's own steps; option A
   takes 11 to 65 batch steps for every cell, set by the stiffest cell of
   the batch. On the Fatehi hard half the two tie (`docs/snapshot.md`); here
   the M3.7 choice (`docs/integrator-choice.md`) holds with a margin.
2. **On IC4 (55 species) option C is 10 to 13 times the 16 cores** from 8000
   cells up. The 2410 cells of ic4-amr7 give 2.3×: too few cells to fill
   the A30, and the longest tail of steps (74).
3. **On H2 (21 species) option C is 1.3 to 4.8 times the 16 cores**, and
   about 4.5× from 15000 cells up. The batches are cheap: the CPU takes 8 to
   164 ms, option C 6 to 35 ms, and the fixed cost of a call (allocation,
   transfers, launch) is a large part of that. Option A only ties the CPU
   on H2.
4. **The uniform grids are the cheap-per-cell batches** (about 90% cold
   cells). On IC4 they gain a little more from the GPU than the AMR grids
   (12.6 and 13.0× against 10.4 and 11.7×); not profiled.
5. **Limits.** Only the first Strang half (see "Sources"); ic4-amr7 comes
   from a binning run; no uniform level 9. The second half after transport
   needs a `CHEMISTRY_DUMP` rerun of a case, as for Fatehi.
