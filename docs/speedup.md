# Speedup curve and break-even (M3.8, 2026-11-20)

How much faster is the GPU than the CPU, as a function of the number of
states N, for each mechanism size, and how accurate is each? Option C
(`rosw_batch`, the Phase 4 integrator, `docs/integrator-choice.md`) and
option A (`cvode_batch`) on an A30 are compared with serial CVODE per state
on 16 cores of an EPYC 9684X. The CPU baseline costs what OpenSMOKE++'s own
BatchReactor costs per state, within 15% (`bench/README.md`, "Is the CPU
baseline fair?"). Method: `bench/README.md`, "Speedup curve (M3.8)".

Job 664416, node-c-2: A30 (sm_80, driver 565.57.01, SM clock 1440 MHz
throughout), Release, tree 31397ff (option C with one-warp blocks capped at
128 registers, Jacobian age 20, lanes by `auto_lanes`; option A with the
fused setup and `WarpBatch`, 32 lanes). CPU: 16 threads on 16 bound cores.
583 timed runs, none failed; 3.7 h. Data in
`bench/results/speedup_664416/` (git-ignored), charts in its `plots/`.

| Workload | N | Tolerances |
|---|---|---|
| H2/CO, GRI 3.0: ignition, burning, mixed | 100 to 100,000 | rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K |
| CRECK 114 | 100 to 30,000 | same |
| CRECK 368, 621 | 100 to 10,000 (option A on 621: to 3000) | same |
| Fatehi replay halves 134065-1, 134065-2 (Solid-gas-88) | 100 to 8071 | the run's: rtol 1.19e-5, atol 1e-10 |

Times: CPU, the integration loop; GPU, the wall time with setup and
transfers, the fastest of up to three runs (runs under 20 s).

![Speedup](figures/m38_speedup.png)

## Break-even

The N above which the GPU is faster (log-log interpolation between measured
points, `plots/breakeven.csv`), and the speedup at the largest N:

| Mechanism | Batch | Option C: break-even | C at largest N | Option A: break-even | A at largest N |
|---|---|---|---|---|---|
| Solid-gas-88, Fatehi 134065-1 | real cells | **200** | **7.4×** (8071) | 215 | 4.1× |
| Solid-gas-88, Fatehi 134065-2 | real cells | **340** | **3.8×** (8071) | 160 | 4.5× |
| H2/CO | ignition | never | 0.48× (100k) | 8800 | 1.2× |
| H2/CO | burning | never | 0.70× | 4600 | 1.9× (2.3× at 30k) |
| H2/CO | mixed | never | 0.60× | never | 0.04× |
| GRI 3.0 | ignition | never | 0.62× (100k) | never | 0.41× |
| GRI 3.0 | burning | never | 0.68× | never | 0.62× |
| GRI 3.0 | mixed | 31,000 | 2.2× | never | 0.08× |
| CRECK 114 | ignition | 2600 | 1.5× (30k) | never | 0.64× |
| CRECK 114 | burning | 1600 | 1.5× | never | 0.71× |
| CRECK 114 | mixed | 2500 | 3.2× | near 1000 only | 0.16× |
| CRECK 368 | ignition | 2500 | 1.4× (10k) | never | 0.58× |
| CRECK 368 | burning | 1500 | 1.4× | never | 0.71× |
| CRECK 368 | mixed | 3300 | 2.4× | never | 0.38× |
| CRECK 621 | ignition | 1000 | 1.8× (10k) | never (to 3000) | 0.73× (3000) |
| CRECK 621 | burning | 560 | 1.8× | never | 0.86× |
| CRECK 621 | mixed | 2000 | 3.5× | never | 0.57× |

- **On the real workload the GPU pays from a few hundred cells.** Option C
  is faster than the 16 cores from 200 to 340 cells and 3.8 to 7.4× faster
  on a whole Fatehi half (8071 cells). The cells of a quasi-steady flame
  are alike and moderately stiff, which suits both options.
- **On the synthetic ignition and burning batches the gain is modest, and
  only from CRECK 114 up**: 1.4 to 1.8× at the largest N, with break-even at
  1500 to 2600 states on CRECK 114 and 368 and 560 to 1000 on CRECK 621. On H2/CO and GRI option C
  never beats the CPU up to 100,000 states (0.48 to 0.70×). There a state is
  cheap on a CPU core (its Jacobian and LU fit in cache), while on the GPU it
  is latency-bound (`docs/profiling.md`).
- **The speedup saturates** from about 10,000 states (30,000 for H2/CO and
  GRI): the GPU is full, and GPU and CPU times then both grow in proportion
  to N.
- **At small N the GPU time has a floor: its slowest state.** A state runs
  on one warp, so the batch cannot finish before the slowest state does,
  whatever N. On CRECK 621 mixed at 100 states (one igniting), option C
  takes 17.3 s and the CPU 3.6 s: the igniting state takes about 5 times
  longer on one warp than on one core. Option C's time at 100 states is 0.24 to
  0.60 s on H2/CO and GRI, 0.4 to 2.6 s on CRECK 114, 9 to 36 s on CRECK 368
  and 621.
- **The mixed batches show the floor's other side.** Option C's time hardly
  grows with N (the few igniting states, which run side by side, set it),
  while the CPU's grows in proportion, so the speedup keeps growing: 2.2 to
  3.5× at the largest N. Option A takes every state through the igniting
  states' steps and loses up to 25× (0.04×, H2/CO).
- **Where the GPU beats the CPU, option A beats option C only on H2/CO
  ignition and burning** (above 4600 to 8800 states, 1.2 to 2.3×) **and on
  the hard Fatehi half** (4.5 against 3.8×). At small N, where both lose to
  the CPU, A is often ahead of C (CRECK 368 mixed at 100 states: 1.7 s
  against 9.0 s). At the largest N on the other batches it is 0.04 to 0.86× of the
  CPU. This agrees with the M3.7 decision.

## Accuracy

Every run's first M states (1000; 500 for CRECK 368, 200 for CRECK 621)
against a tight reference of the same states (`make_reference` at rtol
1e-12), in units of the working tolerance (`compare_batch`, a max norm over
the components, species clamped to [0, 1]). The CPU's and option C's errors
do not depend on N (each state is integrated on its own); option A's do.

![Accuracy](figures/m38_accuracy.png)

Median and largest error at the largest N, in tolerance units:

| Mechanism | Batch | CPU median, largest | C median, largest | A median, largest |
|---|---|---|---|---|
| Fatehi 134065-1 | | 1.4, 110 | 1.2, 7.5 | 0.02, 107 |
| Fatehi 134065-2 | | 1.1, 20 | 0.8, 7.4 | 0.006, 9.3 |
| H2/CO | ignition | 7.8, 8660 | 1.3, 829 | 0.23, 700 |
| H2/CO | burning | 4.1, 35 | 1.1, 2.5 | 2.3, 13 |
| GRI 3.0 | ignition | 49, 2450 | 1.6, 56 | 1.8, 194 |
| GRI 3.0 | burning | 31, 1420 | 1.6, 29 | 0.004, 57 |
| CRECK 114 | ignition | 52, 3640 | 1.9, 185 | 0.6, 271 |
| CRECK 114 | burning | 39, 4860 | 1.9, 201 | 0.004, 813 |
| CRECK 368 | ignition | 91, 9480 | 3.6, 265 | 1.1, 433 |
| CRECK 368 | burning | 46, 12100 | 3.6, 398 | 0.006, 504 |
| CRECK 621 | ignition | 109, 3670 | 4.2, 167 | 2.4, 387 |
| CRECK 621 | burning | 56, 4710 | 4.6, 342 | 0.003, 8.8 |
| H2/CO … CRECK 621 | mixed | largest 120 to 9300 | largest 8 to 330 | largest 20 to 15,500 |

- **Option C is more accurate than the CPU baseline at the same tolerance,
  on every batch.** Its median error is 0.8 to 4.6 tolerance units against
  1.1 to 109 for serial CVODE, its largest 3 to 50 times smaller (Fatehi: 7.5
  against 20 and 110). The analytic test found the same on exact solutions:
  option C's error is a constant 1.6 to 13 times its tolerance, CVODE's 10 to
  870 times and growing (`docs/analytic.md`). So the speedups above are not
  bought with accuracy; at equal error, C could run at a looser tolerance
  than the CPU.
- **Option A's median is tiny where its batch steps are inflated** (burning:
  0.003 to 0.006 units, the steps of the stiffest state for every state),
  **but its largest error is not smaller than C's**, and on the mixed batches
  of CRECK 368 and 621 it is the worst of the three (1.6e4 and 1.2e4). Its
  error also changes with N (`plots/worst.png`): one CVODE judges the whole
  batch with one weighted RMS norm, so a state's error depends on the others.
- **Largest errors of hundreds to thousands of units are the ignition
  states.** Every method is far above 1 there, as on the analytic runaway
  (`docs/analytic.md`): the local error control bounds the error made in a
  step, not its growth through an ignition.

## Worst states, component by component

`bench/worst_states.sh` reruns the CPU, option C and option A on the states
of each tight reference (the pools' first M states) and keeps their end
states; `bench/plot_worst_states.py` shows, for option C's worst state and
the CPU's worst state of every workload, the error of that state's ten worst
components under all three methods (`plots/worst_states_<batch>.png`, and
every method's own worst state in `plots/worst_states.csv`). The reruns are
on the laptop (GTX 1650 Ti, 4 CPU threads): the CPU's and option C's worst
errors match the A30 run's within 1% on all 17 workloads, since each state
is integrated on its own. Option A's do not, being a batch of M states.

![Worst ignition states](figures/m38_worst_ignition.png)

- **On the CRECK mechanisms and GRI the methods share their worst state.**
  It is a state in the middle of its ignition (T from 1600 to 1730 K up to
  2100 to 2380 K over dt), and the error is spread evenly over the fuel and
  its first intermediates (CH4, CH3, C2H2, C2H4, C2H6, CH2O): the whole
  composition is a little early or late, an ignition-timing error, not one
  bad species. On that state the CPU is 14 to 49 times further off than
  option C (CRECK 368 burning: 1.2e4 against 398 units).
- **H2/CO**: the same picture with the radical pool (O, OH, H, HO2) and O2.
- **Option A on the mixed batches** has its largest errors on the same
  igniting state, 7e3 to 3e4 units on CRECK 114, 368 and 621, above the
  CPU: one step size for 99% cold states and one igniting state does not
  resolve the ignition well.
- **Fatehi** (below): the cells barely change over dt (1388 to 1388 K, 1863
  to 1867 K). The worst component is C6H10O5 (levoglucosan) or C5H5 at
  1e-7 to 4e-5 mass fraction: 7.5 units with option C, 20 and 110 with the
  CPU, which also misses heavier species (C4H6O2, C6H6O3) by 8 to 12 units
  where C stays under 1.

![Worst Fatehi states](figures/m38_worst_fatehi.png)

## 621-species feasibility

Option C ran CRECK 621 at 10,000 states (1.8× on ignition and burning, 3.5×
on mixed); its memory grows with the number of states in flight, not with N.
Option A was limited to 3000 states there by design (its `J` and LU factors
for every state; about 24 GB at 16,000, `docs/integrator-choice.md`). The
largest GPU memory the job used was 6.4 GB. Block-per-state for CRECK 368
and 621 (the plan's other M3.8 item) was not built: the warp kernel fits
(shared memory `8 (4 ns + 1)` bytes per state, `docs/layout.md`) and is
already faster than the CPU above 560 to 3300 states on both.

## What this means for Phase 4

- The Fatehi case's chemistry step (8071 cells per half step) is past
  break-even by a factor of 25 to 40 in cells; option C gives 3.8 to 7.4×
  over 16 cores, at a smaller error than the CPU solver it replaces.
- For a small mechanism (H2/CO, GRI) the GPU only pays on batches with a few
  stiff states among many easy ones (the mixed batches, from 31,000 states on
  GRI); on uniformly igniting or burning cells the CPU is faster.
- The small-N floor (the slowest state on one warp) sets the minimum batch
  worth offloading; for a mechanism of 100 to 600 species it is a few
  thousand states of ignition chemistry.

## Running

```bash
qsub bench/sge_speedup.sh                                 # on the A30, about 4 h
python3 bench/plot_speedup.py bench/results/speedup_<job>
bench/opensmoke_calibration.sh build                      # the baseline check, laptop
rsync <cluster>:.../speedup_<job>/data/'*tight*.bin' bench/results/speedup_<job>/tight/
bench/worst_states.sh build bench/results/speedup_<job>   # then plot_worst_states.py <run>
```
