# Real cell states from a Basilisk run

The synthetic batches of `make_reference` (cold, ignition, burning, mixed)
decide nothing by themselves: what matters is the batch that the Basilisk
chemistry step actually hands over. This page describes the dump of real cell
states used as the reference workload ("Fatehi" everywhere in `docs/`): the
Fatehi case of the sandbox (`~/basilisk/basilisk-sandbox-rcaraccio`,
`run/fatehi-combustion.c`: a biomass pellet burning in air at 1123 K,
`biomass/Solid-gas-88`, 87 gas species, axisymmetric, level 11, 32 MPI
ranks), and what its replay through cuSMOKE shows about the physics.
Timings of the integrators on it: `docs/integrator-choice.md`,
`docs/speedup.md`.

## How the states were taken

**The dump.** `CHEMISTRY_DUMP` in the sandbox's `src/chemistry.h` writes, for
the first N steps of a run, the gas cells at the entry of each call of the gas
reactor, before the frozen-cell gate: one `chemdump-<iter>-<half>-<pid>.cells`
per rank and half, in the format of the sandbox's `export.py`; a `.meta` file
with, per cell, P, the gate flag, the CPU time of OpenSMOKE++'s solve and its
number of RHS evaluations; and a `.end` file with the states that leave the
reactor. `misc/chemdump-merge.py` joins the ranks. Format and use in
`make_reference --cells`: `docs/reference.md`, "Cells of a Basilisk run".

**The run.** `fatehi-11std3`, restarted from its snapshot at t = 15 s (steady
flame, Tmax about 2175 K) with `-DCHEMISTRY_DUMP=3`, the same 32 ranks, to
t = 15.0003 s (cluster: `combustion/chemdump2/`). The case uses the Strang
split: each step calls the gas reactor twice over `dt/2`, the first time at
the start of the step, the second after advection and diffusion. Steps
dumped: iterations 134064 to 134066, `dtc` = 2.7692e-5 s (134064, 134065)
and 2.0769e-5 s (134066). Each half has 8071 to 8116 gas cells.

**The replay.** `make_reference --cells` turns each merged `.cells` into a
dataset at the run's tolerances: those of OpenSMOKE++'s `ODE_Parameters`
defaults, rtol `100 FLT_EPSILON` = 1.19e-5 and atol 1e-10 (on Y and T). Data
(git-ignored): `bench/results/fatehi_20261116/` (`merged/` the dumps,
`datasets/` with `replay-*.bin` and `run-*.bin`).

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

- **The second half costs about twice the first**, with the same `dt/2` and
  the same cells: its input is the state after transport, which mixes fresh
  gas into hot cells, while the first half starts from the previous step's
  chemistry. The CPU replay on cuSMOKE's RHS sees the same 2× (CVODE steps per
  cell, median 39 against 9).
- **The gate removes under 1% of the cells.** The batch is every gas cell,
  median 1630 K, about half of them above 1500 K: not the 99%-cold "mixed"
  synthetic batch.
- **The tails are moderate.** The slowest cell takes 1109 RHS evaluations
  against a median of 144; there is no cell with the thousand-step chains of
  the synthetic ignition batch. The cells are quasi-steady over a call and
  their fine-step phases coincide, which is why one CVODE over the batch
  (option A) inflates its steps only 2 to 3.4× here, against 14 to 18 on the
  synthetic batches (`docs/integrator-choice.md`).

## End states against the run

Errors in tolerance units, the run as the reference, max over the components
of each solved cell (species clamped to [0, 1]); replay with CVODE and `Y >= 0`
at the run's tolerances, P of each cell from `.meta`, frozen `rho` and `cp`, no
radiation:

| Half | Solved cells | Median | p99 | Max | Run's cells with some `Y_k < -1e-8` (`< -1e-6`) | Most negative `Y_k` in the run | Max over cells without them | `T_run - T_replay`, median of cells above 1500 K |
|---|---|---|---|---|---|---|---|---|
| 134064-1 | 8070 | 15.0 | 105 | 5.9e5 | 103 (16) | -3.5e-3 C6H10O5 | 11,623 | -0.300 K |
| 134064-2 | 8062 | 19.6 | 1691 | 7.0e4 | 2456 (334) | -1.5e-4 RME7 | 556 | -0.294 K |
| 134065-1 | 8024 | 14.9 | 96 | 1.8e5 | 179 (15) | -4.1e-4 C6H10O5 | 173 | -0.301 K |
| 134065-2 | 8017 | 19.6 | 1266 | 6.9e4 | 2461 (280) | -2.2e-4 RME7 | 556 | -0.295 K |
| 134066-1 | 8039 | 11.5 | 76 | 6.8e4 | 121 (14) | -2.5e-4 C6H10O5 | 163 | -0.226 K |
| 134066-2 | 8032 | 14.4 | 1669 | 6.8e4 | 2143 (196) | -8.3e-4 RMBX | 304 | -0.222 K |

The gated cells (46 to 54 per half) agree to 5e-6 units: the run's explicit
step and CVODE agree where nothing happens.

**Referee.** Half 134064-1 integrated again at rtol 1e-9, atol_Y 1e-14,
atol_T 1e-8 K as the reference for both: the replay is 1.6 / 58 / 155 units
from it (median / p99 / max), the run's end states 15.3 / 96 / 7.3e4. The
replay is an accurate solution of cuSMOKE's physics; the difference from the
run comes from the run's side, its physics and its solver.

1. **Radiation.** The species agree (the changes over the half of H2O, CO2, CO
   and O2 match to well under 1%), the temperature does not: the run ends
   0.22-0.30 K cooler than the replay in the cells above 1500 K and agrees to
   2e-4 K below. That is the optically thin radiation of the sandbox's
   reactor. With it in cuSMOKE's RHS (`make_reference --cells ... --radiation
   1123`, the case's `TG0`), half 134064-1 replays with `T_run - T_replay` of
   -0.0000 K (median; 5th-95th percentile -0.014 to +0.002 K) and the error
   against the run falls from median 15.0 / p99 105 to 3.2 / 80. Adding
   `--properties variable` (`VARPROP`) changes this little (median 3.25).
2. **Negative mass fractions in the run.** The run's solver (no `Y >= 0`
   constraint) leaves negative `Y_k` that its right-hand side, which reads
   them as 0, cannot bring back: in the second halves 27-31% of the cells end
   with some `Y_k < -1e-8`, down to -8.3e-4. The species that took the mass
   carries it, and these cells give every error above about 600 units except
   one. The run's write-back clips them to 0, which adds mass: up to 5.2e-3 in
   a cell. They are a defect of the run, not a target to reproduce.
3. **The run's solver error.** Without negative values, the largest error is
   163-556 units, except one cell at 1.2e4 (1174 K, CH2OHCH2CHO formed from 0:
   3.48e-6 in the run, 5.13e-6 in the replay and in the tight solution to five
   digits), most likely the run's solver.

## Option A's tuning on this workload

Option A on a hard half does, for the whole batch, 2 Jacobian evaluations, 18
LU setups, 96 RHS evaluations and 93 triangular solves in 81 steps: BDF with
modified Newton keeps `J` and the factors across steps. Fewer setups are not a
large lever: `test_cvode_batch --dgmax G` (`CVodeSetDeltaGammaMaxLSetup`,
default 0.3) at 0.5 saves 5% of a chemistry step on the A30 with the same
errors; larger values cost Newton iterations and steps, and `--msbp`
(`CVodeSetLSetupFrequency`) changes nothing alone. Making each setup cheaper
did pay: the fused setup (`docs/cvode_batch.md`).

## Limits

- One snapshot, late in the burn with a steady flame. The ignition of the
  pellet and the devolatilization peak may be stiffer and less uniform, which
  is option A's bad case.
- The timings in `docs/` replay these cells with cuSMOKE's default physics
  (frozen `rho` and `cp`, no radiation); radiation and variable properties are
  available in option C and the C API.
