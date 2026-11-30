# `cusmoke_batchreactor`: ignition-delay maps on the GPU (M3.9, 2026-11-24)

A command-line tool that runs a parametric sweep of constant-pressure batch
reactors on the GPU with option C (`rosw_batch`, the Phase 4 integrator) and
writes ignition delays and final states in OpenSMOKE++'s formats. The input
is an OpenSMOKE++ BatchReactor `input.dic`, so the same file runs both tools.
Source: `apps/batchreactor.cpp`; map bench: `bench/ignition_map.sh` and
`bench/plot_ignition_map.py`; ctest `batchreactor_<mech>`.

![Ignition-delay map, GRI 3.0](figures/m39_ignition_map.png)

*CH4/air, GRI 3.0, constant pressure, 117 reactors (φ 0.5, 1, 2; 1, 10, 40 atm;
T0 1100 to 1700 K), ignition when T reaches T0 + 400 K. Lines: OpenSMOKE++'s
BatchReactor on the CPU; markers: `cusmoke_batchreactor` on the GPU (GTX 1650
Ti, Release, tree 637dddc plus this change). The largest difference is 0.17%.*

## Usage

```bash
build/cusmoke_batchreactor --input input.dic [--engine gpu|twin|both] [--dT-max 5] [--profiles 1]
bench/ignition_map.sh build [--mech gri30 --fuel CH4 --phis "0.5 1 2" --pressures "1 10 40" ...]
bench/plot_ignition_map.py bench/results/ignition_map_<host>_<date>
```

The input supports this subset of OpenSMOKE++'s BatchReactor dictionary:

| Keyword | Use |
|---|---|
| `@KineticsFolder` | a preprocessed mechanism (`kinetics.xml`) |
| `@Type` | `NonIsothermal-ConstantPressure` only |
| `@InitialStatus` | OpenSMOKE++'s gas status (T, P, any composition keyword, `@EquivalenceRatio`) |
| `@EndTime`, `@StartTime`, `@Volume` | as OpenSMOKE++ |
| `@OdeParameters` | `@RelativeTolerance`, `@AbsoluteTolerance` (the other keywords are read and ignored) |
| `@ParametricAnalysis` | `@Type` temperature, pressure or temperature-pressure |
| `@IgnitionDelayTimes` | OpenSMOKE++'s criteria, computed by its own analyzer |
| `@Options` | `@OutputFolder`, `@OutputSpecies` |

It also supports two keywords of its own (OpenSMOKE++ rejects them):

- `@EquivalenceRatios 0.5 1 2;` repeats the sweep for each φ, with the fuel and oxidizer of `@InitialStatus`.
- `@Pressures 1 10 40 atm;` repeats it at each pressure. OpenSMOKE++'s temperature-pressure sweep with `@Combinations` needs two lists of the same length; this keyword doesn't.

The cases are numbered φ first, then pressure, then the parametric points.

Output, in the output folder:

- `ParametricAnalysisIDT.out` and `ParametricAnalysis.out` have OpenSMOKE++'s columns.
- `cuSMOKE.out` lists, per case: φ, P, failure, output intervals, redone intervals, integrator steps and rejections.
- `Case<k>/Output.out` holds T, P, V, rho, MW and mole fractions against time, written only with `--profiles 1`.

## How it integrates

Each case advances through **output intervals of its own length**. Each round of the tool is one call of `rosw_batch` on every case still running. `rho` and `cp` are those of the case's state at the start of its interval and stay frozen over it, as in a CFD chemistry step and `make_reference`'s ignition trajectories.

`rosw_batch` takes one `dt` for the whole batch, so each case's own length `w` enters through its frozen density. The RHS is `MW_k wdot_k / rho` and `Q / (rho cp)`. `wdot` uses the ideal-gas concentrations `P / (R T)`, not the frozen `rho`, and the Jacobian has the same `1 / rho` factor. Passing `rho / w` with `dt = 1` therefore integrates the case over `w` exactly, with no change to the kernel. `--engine twin` runs the same intervals on the CPU twin of option C over the physical `w`, and the two agree to 3e-14 to 9e-14 (below). That confirms the rescaling is exact up to rounding.

The interval lengths adapt to the temperature:

- An interval may raise T by at most `--dT-max` (5 K). One that rose more than twice that is redone shorter.
- Lengths grow by at most 1.5× per interval, from `--dt-first` (1e-6 of the span) up to `--dt-max` (0.01 of the span).

After each interval the state goes to OpenSMOKE++'s `IgnitionDelayTimes_Analyzer`, just as OpenSMOKE++'s BatchReactor passes it after each solver step. The criteria are therefore the same code, sampled at cuSMOKE's output points instead of at OpenSMOKE++'s steps.

Refreshing `rho` and `cp` once per interval is a first-order splitting of the constant-pressure reactor, and `--dT-max` sets its error. It matters where heat is released gradually through the induction period, so that `rho` changes within the intervals. On the GRI map, the T0 + 400 K delays are later than OpenSMOKE++'s by 0.13% (median) at 5 K and by 0.03% at 1 K. On H2/CO, which releases almost no heat before ignition, 5 K and 1 K differ by only 0.05% (below). The default of 5 K takes a quarter of the rounds of 1 K and about half the time (the GRI map: 504 rounds and 17.4 s against 1997 and 31.2 s).

**Variable `rho` and `cp`** (`--properties variable`, 2026-11-30, `--engine twin` only): `rho` and `cp` of the state at every RHS call (`docs/layout.md`, "Variable rho and cp"), the exact constant-pressure reactor, so there is no splitting and `--dT-max` only sets where the analyzer and the profiles see the state. The GPU engine cannot run it: `rho / w` carries `w` only while `rho` is an input. It would need a per-state time scale (or interval length) in `rosw_batch`, although `rosw_batch` itself has the variable mode since 2026-11-30. On the GRI map ("The GRI map" below: 117 reactors, the same input, OpenSMOKE++'s results of that run; laptop, 4 threads), `|cuSMOKE / OpenSMOKE++ - 1|`:

| | T0 + 400 K median | largest | OH slope median | rounds | twin integrator time |
|---|---|---|---|---|---|
| frozen per interval, 5 K (GPU, as published) | 1.26e-3 | 1.65e-3 | 1.28e-3 | 504 | (GPU 17.4 s in all) |
| variable, 5 K | 4.1e-7 | 3.0e-6 | 1.8e-5 | 504 | 32.2 s |
| variable, 20 K | 8.0e-6 | 4.3e-5 | 5.6e-5 | 228 | 49.7 s |

The splitting error was the whole residual: with variable properties the delays agree to 4e-7, well below the analyzer's sampling. At 20 K what is left (8e-6) is the analyzer reading the state at coarser output points. The 20 K run takes more integrator steps (344,251 against 262,890), since every interval restarts the step size. The twin's timings use a finite-difference J and are not a speed comparison. Data in `bench/results/ignition_map_laptop_variable{,_dT20}/` (git-ignored).

**The time of the largest T** (`tau_T(max)`) is written but should not be used, and `--engine both` leaves it out of its comparison. At constant pressure T creeps up toward equilibrium after ignition, so where its maximum falls is rounding noise. Across tools it differed by up to 110% on H2/CO, and that holds for OpenSMOKE++ as much as for cuSMOKE.

## Checks

### GPU against the CPU twin

`--engine both` compares the delays of the two engines. ctest `batchreactor_hydrogen` and `batchreactor_gri30` each run 2 φ × 2 P × 3 T0 (`tests/batchreactor.dic.in`) and require agreement within 1e-6. Measured on the laptop:

| Mechanism | Largest relative difference |
|---|---|
| H2/CO | 5e-14 |
| GRI 3.0 | 5.4e-14 |

### H2/CO against OpenSMOKE++, and where the difference comes from

Eight H2/air reactors at φ = 1 and 1 atm, T0 from 950 to 1400 K, 10 ms. Both tools ran at rtol 1e-7 and atol 1e-12. The table gives the largest |cuSMOKE / OpenSMOKE++ − 1| over the eight:

| `--dT-max` | Rounds | T(slope) | T0 + 400 K | OH(slope) | OH(max) |
|---|---|---|---|---|---|
| 20 K | 217 | 1.3e-2 | 3.9e-3 | 5.2e-3 | 1.9e-2 |
| 5 K (default) | 500 | 2.8e-3 | 2.5e-3 | 2.5e-3 | 1.1e-2 |
| 1 K | 2035 | 2.2e-3 | 2.2e-3 | 2.6e-3 | 7.3e-3 |

From 5 K down to 1 K the difference levels off at about 0.2%. Shorter induction intervals (`--dt-max` 1e-3 and 1e-4) and tighter tolerances on both sides (rtol 1e-10) left it unchanged too. So the 0.2% is not cuSMOKE's splitting.

Partway through the 950 K case's induction period (t = 2e-4 s), every radical (H, OH, HO2, H2O2) was 2.1% lower in cuSMOKE than in OpenSMOKE++, by the same factor. That is a small time lag in the exponential growth of the radical pool. The radicals start from zero, so while they are below `@AbsoluteTolerance` (1e-12) their growth is barely controlled by either solver.

With atol 1e-20 on both sides, the T0 + 400 K delays agree within 1.6e-4 and the slope criteria within 1.2e-3; the slope criteria are limited by sampling. At atol 1e-12 the difference comes from the absolute tolerance, and it is the same kind of error for both tools. For delays better than 0.1%, lower `@AbsoluteTolerance` in both.

### The GRI map

The map of the figure (`bench/ignition_map.sh build`; data in `bench/results/ignition_map_laptop/`, git-ignored): 117 reactors, end time 0.5 s, rtol 1e-7, atol 1e-12. Every case ignited in both tools. |cuSMOKE / OpenSMOKE++ − 1|:

| Criterion | Largest | Median |
|---|---|---|
| T0 + 400 K | 1.65e-3 | 1.26e-3 |
| OH(slope) | 1.66e-3 | 1.28e-3 |
| OH(max) | 5.3e-3 | 1.3e-3 |
| T(slope) | 1.68e-3, except 2 cases (below) | 1.25e-3 |

On the T0 + 400 K delay, cuSMOKE is later in every case, by 0.04% to 0.17%. Unlike on H2/CO, this is cuSMOKE's splitting, not the absolute tolerance:

| Rerun | T0 + 400 K: largest, median | Wall time (cuSMOKE) |
|---|---|---|
| default (`--dT-max` 5 K, atol 1e-12) | 1.65e-3, 1.26e-3 | 17.4 s |
| atol 1e-20 on both tools | 1.65e-3, 1.25e-3 | 47.3 s (OpenSMOKE++ 22.9 s) |
| `--dT-max` 1 K, against the default OpenSMOKE++ run | 3.9e-4, 3.0e-4 | 31.2 s |

The difference falls about in proportion to `--dT-max` (0.13% to 0.03%, median), as a first-order splitting should; tightening atol does nothing here. At 1 K, OH(slope) agrees within 3.9e-4 and OH(max) within 2.6e-3, which is sampling. For a map better than 0.1%, use `--dT-max 1`.

**Two T(slope) values are OpenSMOKE++'s artefact.** At φ = 2, 1 atm, T0 = 1650 and 1700 K, OpenSMOKE++ puts the largest dT/dt at 2e-12 to 3e-12 s. That is a finite difference over its first solver steps, which are barely longer than the 1e-12 s default `@MinimumTimeInterval`. cuSMOKE's first sample comes much later (5e-7 s), so it reports the ignition (3.9e-4 and 2.6e-4 s, next to its own T0 + 400 K delays of 3.8e-4 and 2.5e-4 s). `plot_ignition_map.py` lists every disagreement above 1% in `summary.txt`.

**Time on the laptop** (GTX 1650 Ti, FP64 at 1/32 of FP32, Release):

| Tool | Wall time |
|---|---|
| `cusmoke_batchreactor` | 17.4 s, 504 rounds, 16.9 s of it in `rosw_batch` |
| OpenSMOKE++, one thread (this build has no OpenMP) | 10.8 s |

The tool is not tuned for speed, and it pays three costs a plain chemistry step doesn't:

- Each round restarts every case's integrator (261,000 integrator steps in all).
- Each `rosw_batch` call allocates its device buffers and rebuilds its tables.
- The last rounds run only the slowest cases, so the GPU is mostly idle.

The A30 has not run it yet. Speed is measured in `docs/speedup.md`; the purpose of this tool is a validated GPU batch reactor with OpenSMOKE++'s inputs and outputs.

## Limits

- Constant pressure only (the reactor model of `batch_rhs`), no heat exchange and no radiation.
- The splitting is first order in `--dT-max`: 0.17% at most at 5 K on the GRI map, 0.04% at 1 K.
- The analyzer samples at the output points. The slope and maximum criteria therefore have the resolution of the intervals: on H2/CO, 5 K and 1 K differ by up to 0.16% on the slopes and 0.44% on OH(max).
- The integrator restarts every interval. A version that kept `rosw_batch`'s buffers and step sizes across calls would remove most of the overhead above.
