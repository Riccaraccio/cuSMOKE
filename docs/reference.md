# CPU reference for the batch-reactor integrators (M3.2)

Every Phase 3 integrator (option A, M3.3; option C, M3.6) advances a batch of
constant-pressure reactors over one interval `dt`. This is what they are
checked against: the same states, integrated one at a time on the CPU at
tight tolerances, with the same right-hand side.

| File | Role |
|---|---|
| `tests/batch_dataset.h` | Dataset format (read, write) and the comparison in tolerance units. No CUDA, OpenSMOKE++ or SUNDIALS |
| `tests/opensmoke_reference.h` | `reactor_rhs`: the RHS of `ReactorDevice.cuh` on the CPU, with OpenSMOKE++'s rates. `test_reactor_rhs` checks the GPU RHS against this same function |
| `tests/cpu_integrator.h` | `CpuIntegrator`: serial CVODE on `reactor_rhs`, one state at a time |
| `tests/make_reference.cpp` | Builds a test batch, integrates it, checks it, writes the dataset |
| `tests/compare_batch.cpp` | Compares the end states of two datasets |
| `tests/test_cvode_batch.cpp` | M3.3 harness: option A on a dataset, compared in-process |

`make_reference` needs OpenSMOKE++ and SUNDIALS (`-DCUSMOKE_USE_SUNDIALS=ON`);
`compare_batch` needs neither.

## The reference integration

`CpuIntegrator` is serial CVODE: BDF, a dense direct solve, and CVODE's
difference-quotient Jacobian. It integrates `reactor_rhs` (clamping, frozen
`rho` and `cp`, as `ReactorDevice.cuh`) from `t = 0` to `t = dt`, stopping
exactly at `dt` (`CVodeSetStopTime`, no interpolation). `rho` and `cp` come
from the initial state and stay fixed, as in Basilisk's chemistry step.

Default tolerances: `rtol = 1e-12`, `atol_Y = 1e-16`, `atol_T = 1e-10 K`,
with `Y_k >= 0` enforced by `CVodeSetConstraints`.

**Why so tight.** States that end in the middle of an ignition are
ill-conditioned: the thermal runaway amplifies any error in timing. Measured
on H2/CO ignition states, a reference at `rtol = 1e-10` was off by up to
1.3e-5 relative on OH. That is about 130 units of a GPU tolerance of 1e-7,
too much for a reference. At `rtol = 1e-12`, compared with `rtol = 1e-13` and
in units of the GPU default tolerance (`rtol 1e-7`, `atol_Y 1e-12`,
`atol_T 1e-6 K`):

| Batch (200 states) | median | max |
|---|---|---|
| H2/CO ignition | 4.9e-4 | 2.8 (one state; the rest < 0.8) |
| H2/CO burning | 4.1e-4 | 1.9e-2 |
| GRI 3.0 ignition | 2.1e-3 | 8.7e-2 |
| GRI 3.0 burning | 1.4e-3 | 4.0e-2 |

So on the most sensitive H2/CO ignition state the reference itself carries
up to ~3 units of the GPU tolerance. Everywhere else it is well below 1.

**Why `Y_k >= 0` is constrained: negative mass fractions.** (Measured with
the RHS of M3.1, which clipped `Y_k` at 0. Since 2026-11-04 the RHS has no
lower bound, so the mechanism below no longer applies: a negative species
keeps its consumption and decays back. The reference keeps the constraint by
default; its unconstrained behaviour with the new RHS has not been
re-measured at these tight tolerances. `docs/cvode_batch.md`.) Without the
constraint, BDF can overshoot a fast-decaying species below 0 (high-order
BDF is not L-stable). The clamp of the RHS then removes that species'
consumption, so nothing pulls it back. It stays negative, and the matching
amount of its elements shows up in other species. Seen on H2/CO burning states:
- carbon is present only as noise, about 1e-15;
- OCHO decomposes in a fraction of a microsecond at 2500 K;
- over `dt = 1e-5 s`, OCHO reached −1.1e-8 and CO2 +8.9e-9 at `rtol = 1e-10`,
  `atol_Y = 1e-14`, against −4.5e-12 and +2.5e-12 at `rtol = 1e-12`,
  `atol_Y = 1e-16`.

Elements stay conserved; the composition does not. On CRECK 114 without the
constraint, CVODE failed outright with `atol_Y <= 1e-15` (repeated
error-test failures at `h ~ 1e-13 s`). At `rtol = 1e-10`, `atol_Y = 1e-14` it went through,
but one burning state took 38567 steps (median 289) and ended with
`Y_k` down to −4.5e-8. The exact solution never leaves `Y_k >= 0`, so the
constraint only removes integration error. It does not make CRECK 114 cheap:
single states still take tens of thousands of steps (table under "Cost"). The GPU integrators will meet
the same effect without it: watch for negative `Y_k` and step counts on
burning states in M3.3 and M3.6.

`--unconstrained 1` drops the constraint. Use it for a reference whose step
counts compare directly with an unconstrained GPU integrator (M3.6:
"per-state step counts close to the CPU's"), at the GPU's tolerances.

### Variable rho and cp

`--properties variable` integrates with `rho` and `cp` evaluated from the
state at every RHS call, as the sandbox with `VARPROP` (`docs/layout.md`,
"Variable rho and cp"); the default, `frozen`, keeps them at the initial
state's. Only the reference integration changes: the ignition trajectories
that pick the initial states always refresh `rho` and `cp` per chunk, so the
two datasets of one seed have the same `y0`, `P`, `rho` and `cp`, and
`compare_batch` takes them as one problem (it prints a note that the physics
differ). The dataset records the mode (`properties`, "Format").

How far the two models are apart on the test batches (200 states,
`dt = 1e-5 s`, the default seed; laptop, 2026-11-30): end temperature,
variable minus frozen, and the difference in units of the GPU tolerance
(rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K):

| Batch | median dT over dt | T_end variable - frozen: median (min, max) | units: median, max |
|---|---|---|---|
| H2/CO ignition | 1247 K | +70 K (-48, +242) | 3.8e6, 1.1e7 |
| H2/CO burning | 392 K | +4.8 K (-15, +55) | 4.2e5, 4.8e6 |
| GRI ignition | 129 K | +7.9 K (+0.2, +309) | 6.5e5, 4.6e9 |
| GRI burning | 222 K | +7.9 K (-0.7, +174) | 1.3e6, 3.3e8 |

On these batches the frozen model is a different answer, not an
approximation within tolerance: in the igniting states `rho` falls by up to
about a factor 2 over `dt` (it scales as `1/T`), while the frozen reactor
keeps dividing the rates by the initial `rho`.
On the real cell batches `T` moves much less over one chemistry call
(Fatehi halves: median 0.15-0.24 K, largest 9.4 K; laminar flames: largest
8.6-40 K, in 0-2% of the cells beyond 0.1% of T), where a rough estimate,
`dT · dT / (2T)`, puts the frozen model's error at about one tolerance unit on
Fatehi and tens of units in the worst flame cells. Not yet measured with
replays.

ctest: `reference_variable_<batch>_<mech>` (ignition and burning, H2/CO and
GRI) writes `<mech>_<batch>_variable.bin`; `rosw_cpu_variable_<batch>_<mech>`
runs the CPU twin on it, `rosw_batch_variable_*` and `capi_variable_*` the
GPU.

### Radiation

`--radiation T_env` adds the optically thin radiation of the sandbox's gas
reactor (`radiation.h`, `opensmoke_optically_thin`) to `dT/dt`:
`divq_rad = -4 sigma kP (T^4 - T_env^4)`, with OpenSMOKE++'s own
`kPlanckMix` (`TransportPropertiesMap_CHEMKIN`, through `CpuRadiation` in
`tests/opensmoke_reference.h`), `sigma` the sandbox's 5.669e-8, `T_env` the
case's `TG0`. Off by default. As with `--properties`, the initial states do
not change, and the dataset records it (`radiation`, "Format"). It combines
with `--properties variable`, the sandbox's reactor with `VARPROP`.

ctest: `reference_radiation_<batch>_<mech>` (ignition and burning, H2/CO and
GRI, `T_env` 300 K) and `reference_variable_radiation_burning_<mech>`.

## Test batches

`make_reference <kinetics-folder> <batch> <out> [--n N] [--dt S] ...` (all
options in the header of `make_reference.cpp`). Defaults: 200 states,
`dt = 1e-5 s`, fuel CH4 if the mechanism has it, else H2, in air
(O2 + 3.76 N2). P is log-uniform in 1–20 atm.

| Batch | States |
|---|---|
| `cold` | Fresh fuel/air, T 300–800 K, φ 0.5–2. Nothing happens over `dt` |
| `ignition` | States that ignite within `dt`: from fresh mixture at T0 1100–1500 K, φ 0.6–1.6, at `dt/8 … dt` before the time `tau` when T crosses T0 + 400 K |
| `burning` | The same trajectories after `tau`: at `tau`, then `dt/64 · 2^(j/2)` later (j = 0 … 14, up to ~2 `dt`). The steep rise and the approach to equilibrium |
| `mixed` | 99% `cold` + 1% `ignition`, shuffled through the batch |

The trajectories are integrated in chunks with `rho` and `cp` refreshed at
each one, as a CFD code would. The chunks grow geometrically until T crosses
T0 + 400 K, then the crossing time is bisected to `dt/64`. They run at looser
tolerances (`rtol 1e-8`, `atol_Y 1e-12`, also with `Y_k >= 0`), since they
only pick the initial states. One trajectory gives 8 `ignition` and 16
`burning` states. The number of trajectories is capped
(`--max-trajectories`, default 32), and beyond the pool states repeat.
Every trajectory has its own seed, so a dataset depends on `--seed`, not on
the thread count.

`--from <dataset>` re-integrates the initial states of an existing dataset at
other tolerances. A Basilisk snapshot written in the dataset format goes the
same way (initial states with `Y_k < 0` need `--unconstrained 1`, or
clipping first).

### Cells of a Basilisk run

`--cells <cells.bin> --dt S` takes the initial states from the gas cells of
a Basilisk snapshot, in the format that the sandbox's `export.py` writes
(`test/binning-snapshot.c` in the sandbox reads the same file): the species
are matched to the mechanism's by name, `Y_k < 0` is clipped to 0 (the
sandbox's reactor clamps it in its right-hand side), `rho` and `cp` are
frozen from each state and the batch label is `snapshot`. `--dt` is the
interval of one chemistry call of the run: `dt/2` with the Strang split.
The tolerances of the run's stiff solver (OpenSMOKE++ `ODE_Parameters`
defaults) are rtol `100 FLT_EPSILON` = 1.19e-5 and atol 1e-10.

A dump of the sandbox's `CHEMISTRY_DUMP` (`src/chemistry.h`, merged by
`misc/chemdump-merge.py`) gives, for each call of the gas reactor,
`chemdump-<iter>-<half>.cells` (the states that enter the reactor, before
the gate) and two files beside it, which `make_reference` finds by name:

| File | What it holds | What `make_reference` does with it |
|---|---|---|
| `.meta` | per cell: P, the gate flag, the CPU time of the run's solve, its RHS evaluations (4 doubles) | `P` of each state; kind `gated` for the cells that the run's frozen-cell gate skipped, `unknown` for the others |
| `.end` | the states that leave the reactor, same format and cells as `.cells`: the solver's output (raw, `Y_k < 0` kept), or the gate's explicit step | compares the replay with them, and `--run-out FILE` writes them as a dataset |

Without a `.meta` file every state is at `--P` (default 101325 Pa) and of
kind `unknown`; `--P` together with a `.meta` file is an error (`--meta
none` ignores the file). `--meta FILE` and `--end FILE` name the files
explicitly, `none` turns one off. The run's log has a line `CHEMDUMP <iter>
<half> dtc <dtc>` for each dumped call: pass that `dtc` as `--dt`. (Dumps
made before 2026-11-16 have neither the `.end` file nor this line; their
`dtc` is half of the step in the run's `tsolve.dat`.)

With a `.end` file, `make_reference` prints the replay against the run's
end states, the run as the reference, in units of the replay's tolerances
(per kind, so the gated cells, which the run did not solve, are apart).
This is a comparison, not a check: it never fails the program. The run's
dataset (`--run-out`) has the replay's `y0`, `P`, `rho` and `cp`, so
`compare_batch run.bin replay.bin` and the GPU tests (`test_cvode_batch
<kinetics> run.bin`, `test_rosw_batch ... --twin 0`, with the run's
tolerances as `--rtol`, `--atol-Y`, `--atol-T` and a `--max` large enough)
take it as the reference; its tolerances in the header are those of the
replay, and its step counts are 0. Example, step 134065 of the Fatehi case (second half,
87 species):

```bash
make_reference ~/basilisk/OpenSMOKEppInterface/kinetics/biomass/Solid-gas-88/kinetics \
    --cells merged/chemdump-134065-2.cells replay-134065-2.bin --dt <dtc> \
    --rtol 1.1920929e-5 --atol-Y 1e-10 --atol-T 1e-10 --run-out run-134065-2.bin
```

Differences from the run that stay: the physics is cuSMOKE's (`rho` and
`cp` frozen over the call, no radiation), while the sandbox's reactor
recomputes `rho` and `cp` at each evaluation under `VARPROP`, uses the
constant `rhoG` and `cpG` without it, and adds the optically thin radiation.
The comparison with the `.end` states measures these differences together
with the two solvers' errors.

**First use (2026-11-16, `test/chemistry.c` of the sandbox, 256 cells of
`biomass/Red-gas-2507` at 900 K, no `VARPROP`).** In this test, with no
transport, the clipped `.end` of each first half equals the `.cells` of the
second half bit for bit. The comparison found that the test's reactor runs
over `dtc` = 0.5 s, not `DT/2` = 5e-5 s: the test calls `dtnext (DT)`
without assigning the result, and the loop of `run.h` never sets `dt`, which
stays 1. Replayed at 5e-5 s, CH2O ends at 1e-11 against the run's 2.2e-5
(7.7e4 tolerance units); at 0.5 s, at 2.8e-5 (1.6e4 units; constant `rhoG`
= 0.3 and `cpG` = 1100 in the run, radiation). The same `dtnext (DT)` is in
the sandbox's `chemistry-solid.c`, `gas-source-cell.c`,
`opensmoke-binning.c` and `strang-cell.c`.

## Format

One file holds one batch. First a text header, one `key value` per line:
`cusmoke-batch 1`, `mechanism`, `batch`, `integrator`, `ns`, `n`, `dt`,
`rtol`, `atol_Y`, `atol_T` (the tolerances `y1` was computed with),
`properties` (`frozen` or `variable`: the reactor's `rho` and `cp`; absent
in files written before 2026-11-30, which read as `frozen`), `radiation`
(`off`, or `T_env` in K: the optically thin radiation; absent reads as
`off`), and `species`
with the names. Then the line `data`, followed by binary arrays in
host byte order:

```
kind[n]   int32   0 cold, 1 ignition, 2 burning, 3 gated, -1 unknown
steps[n]  int64   integrator steps per state (0 if unknown)
P[n], rho[n], cp[n]                  double, Pa, kg/m^3, J/(kg K)
y0[n*(ns+1)], y1[n*(ns+1)]           double, state-major, T last
```

`y0` and `y1` use the layout of `batch_rhs` (`docs/layout.md`, "Batch
reactor state"), so an integrator takes `y0` as it is.

## Comparison

`compare_batch <reference> <result> [--rtol R] [--atol-Y A] [--atol-T A] [--max E]
[--states M] [--csv FILE]`, and `print_comparison` in `batch_dataset.h` for
in-process use. `--states M` compares the first M states of both files.
`--csv` writes one line per state: state, kind, `e_s`, the component that set
it, the reference's end T, and the result's T error. For each
state:

```
e_s = max_k |y_k - yref_k| / (rtol |yref_k| + atol_k)
```

in units of the result's tolerance (unless given). This is a max norm, so it
is stricter than CVODE's weighted RMS. Species are compared after clamping
to [0, 1], the values the RHS and Basilisk use. Negative noise is
meaningless (see above) and differs between two correct integrators. The
tool prints the median, p99, max and the count over 1 per state kind, and the
worst states with the component that set `e_s`. It refuses to compare two
files whose initial states, `P`, `rho`, `cp` or `dt` differ.

## How accurate an integrator can be

A toy mechanism with exact end states measures this without a reference
integrator: `docs/analytic.md` (2026-11-20). On its thermal runaway, every
method's largest error is 10^2 to 10^5 times its tolerance, in the states
still in their induction period at the end of `dt`.

On ignition and burning states, the global error after `dt` is far above
the local tolerance for any integrator. That makes "within 1 tolerance
unit" the wrong bar there. Measured once with OpenSMOKE++'s own BDF solver
(OdeSMOKE Gear, dense; `Y` clipped to [0, 1] as its batch reactors do), on
the same `reactor_rhs` and against the default reference. Max `e_s` in the
solver's own tolerance units (`atol` the same for Y and T):

| Batch | rtol 1e-8, atol 1e-12 | rtol 1e-10, atol 1e-14 |
|---|---|---|
| H2/CO cold | 0.11 | 1.1 |
| H2/CO ignition | 5.8e4 | 7.8e4 |
| H2/CO burning | 16 | 19 |
| H2/CO mixed | 5.5e3 | 5.1e3 |
| GRI 3.0 cold | 6.2e-3 | 1.7 |
| GRI 3.0 ignition | 7.1e2 | 1.5e3 |
| GRI 3.0 burning | 2.8e2 | 4.8e2 |
| GRI 3.0 mixed | 50 | 88 |

The error in relative terms falls 47–74× for 100× tighter tolerances on the
ignition and burning batches. So OpenSMOKE++ converges to this reference,
and in tolerance units the error stays roughly constant. The M3.3 tests take
10× the worst column-1 value over the two mechanisms as their limit
(`ignition` 6e5, `burning` 3e3, `mixed` 6e4; `CMakeLists.txt`). `cold` is
100 instead. Option A judges the whole batch with one weighted RMS norm
over `n(ns+1)` components, so a single state can reach about
`sqrt(n(ns+1))` tolerance units (66 for 200 H2/CO states) while the norm
passes. Measured on H2/CO cold: 53 at rtol 1e-7, 47 at 1e-8, 30 at 1e-9
(HO2 on the hottest cold states), so it converges. These
limits catch failures (no ignition, NaN, a wrong RHS), not small
inaccuracies. For accuracy, read the distributions, and compare against
these numbers.

## Cost

Laptop: Intel i7-1065G7, 8 OpenMP threads, Release. 200 states,
`dt = 1e-5 s`, default tolerances. Wall time for the whole run (trajectories
+ reference integration):

| Mechanism | cold | ignition | burning | mixed |
|---|---|---|---|---|
| H2/CO (21 species) | 0.03 s | 0.9 s | 0.4 s | 0.1 s |
| GRI 3.0 (53) | 0.09 s | 4.7 s | 2.4 s | 0.7 s |
| CRECK C1–C3 HT (114) | 0.5 s | 299 s | 198 s | 2.7 s |

Median and max steps per state (CVODE, constrained):

| Mechanism | cold | ignition | burning |
|---|---|---|---|
| H2/CO | 3 / 27 | 1326 / 2140 | 455 / 1162 |
| GRI 3.0 | 3 / 7 | 223 / 1664 | 358 / 1622 |
| CRECK 114 | 3 / 28 | 294 / 57336 | 358 / 58829 |

`ctest` builds H2/CO and GRI 3.0 (all four batches, 200 states) into
`build/reference/`, as fixtures of the M3.3 tests. Generate CRECK 114 by
hand. The CRECK 368/621 references have not been tried.
