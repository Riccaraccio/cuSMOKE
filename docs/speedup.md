# Speedup curve and break-even (M3.8, 2026-11-20; equal-cost baseline 2026-11-23)

How much faster is the GPU than the CPU, as a function of the number of
states N, for each mechanism size, and how accurate is each? Option C
(`rosw_batch`, the Phase 4 integrator, `docs/integrator-choice.md`) and
option A (`cvode_batch`) on an A30 are compared with serial CVODE per state
on **the cores of an EPYC 9684X that cost as much as the A30: 30 of its
96**, at launch list prices (EPYC 9684X USD 14,756 for 96 cores, 1KU, AMD;
A30 USD 4,599, MSRP, NVIDIA publishes no price; 4599 / (14756 / 96) = 30).
Each state is integrated on its own, so the CPU time falls almost as 1/p
with the cores p, and a speedup is only defined against a stated number of
cores; equal cost compares the two components at the same price. The cores
the A30 is worth, and the speedup against a socket or the whole node, are
in "Core- and cost-equivalent speedup". The CPU baseline costs what
OpenSMOKE++'s own BatchReactor costs per state, within 15%
(`bench/README.md`, "Is the CPU baseline fair?"). Method: `bench/README.md`,
"Speedup curve (M3.8)".

GPU: job 664416, node-c-2, A30 (sm_80, driver 565.57.01, SM clock 1440 MHz
throughout), Release, tree 31397ff (option C with one-warp blocks capped at
128 registers, Jacobian age 20, lanes by `auto_lanes`; option A with the
fused setup and `WarpBatch`, 32 lanes); 583 timed runs (CPU on 16 cores
included), none failed; data in `bench/results/speedup_664416/`. CPU: job
665408, 11-23, the same node and build, the same states (the pools of job
664416, every N), 30 threads on 30 cores of one socket reserved whole
(`bench/sge_equal_cost.sh`, `bench/core_scaling.sh`); 100 runs, none failed;
data in `bench/results/equalcost_665408/`, charts in its `plots/`
(`plot_speedup.py --cpu-times`). Both git-ignored. Its times are those of
job 664696 on 32 cores times 1.062 to 1.073 at the largest N (32/30 =
1.067).

| Workload | N | Tolerances |
|---|---|---|
| H2/CO, GRI 3.0: ignition, burning, mixed | 100 to 100,000 | rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K |
| CRECK 114 | 100 to 30,000 | same |
| CRECK 368, 621 | 100 to 10,000 (option A on 621: to 3000) | same |
| Fatehi replay halves 134065-1, 134065-2 (Solid-gas-88) | 100 to 8071 | the run's: rtol 1.19e-5, atol 1e-10 |

Times: CPU, the integration loop; GPU, the wall time with setup and
transfers, the fastest of up to three runs (runs under 20 s).

N is on a log axis in every figure; above the dashed line the GPU is faster
than the 30 cores.

![Speedup at equal cost, ignition](figures/m38_speedup_ignition.png)
![Speedup at equal cost, burning](figures/m38_speedup_burning.png)
![Speedup at equal cost, mixed](figures/m38_speedup_mixed.png)
![Speedup at equal cost, Fatehi replays](figures/m38_speedup_fatehi.png)

## Break-even

The N above which the GPU is faster than the 30 cores (log-log
interpolation between measured points, `plots/breakeven.csv`), and the
speedup at the largest N:

| Mechanism | Batch | Option C: break-even | C at largest N | Option A: break-even | A at largest N |
|---|---|---|---|---|---|
| Solid-gas-88, Fatehi 134065-1 | real cells | **470** | **3.9×** (8071) | 550 | 2.2× |
| Solid-gas-88, Fatehi 134065-2 | real cells | **760** | **2.0×** (8071) | 390 | 2.4× |
| H2/CO | ignition | never | 0.26× (100k) | never | 0.64× |
| H2/CO | burning | never | 0.37× | 17,000 | 1.0× (1.2× at 30k) |
| H2/CO | mixed | never | 0.33× | never | 0.02× |
| GRI 3.0 | ignition | never | 0.33× (100k) | never | 0.22× |
| GRI 3.0 | burning | never | 0.36× | never | 0.33× |
| GRI 3.0 | mixed | 77,000 | 1.2× | never | 0.04× |
| CRECK 114 | ignition | never | 0.79× (30k) | never | 0.34× |
| CRECK 114 | burning | never | 0.81× | never | 0.38× |
| CRECK 114 | mixed | 14,000 | 1.8× | never | 0.09× |
| CRECK 368 | ignition | never | 0.74× (10k) | never | 0.31× |
| CRECK 368 | burning | never | 0.75× | never | 0.38× |
| CRECK 368 | mixed | 7000 | 1.3× | never | 0.20× |
| CRECK 621 | ignition | never | 0.97× (10k) | never (to 3000) | 0.39× (3000) |
| CRECK 621 | burning | never | 0.97× | never | 0.47× |
| CRECK 621 | mixed | 4200 | 1.9× | never | 0.33× |

- **On the real workload the A30 beats the CPU of its price from a few
  hundred cells.** Option C breaks even at 470 and 760 cells and is 2.0 to
  3.9× faster on a whole Fatehi half (8071 cells); option A at 390 and 550
  cells, 2.2 to 2.4×. The cells of a quasi-steady flame are alike and
  moderately stiff, which suits both options.
- **On the synthetic ignition and burning batches the A30 is slower than
  the 30 cores everywhere**: 0.26 to 0.37× with option C on H2/CO and GRI,
  0.74 to 0.81× on CRECK 114 and 368, 0.97× on CRECK 621, the closest. On
  H2/CO and GRI a state is cheap on a CPU core (its Jacobian and LU fit in
  cache), while on the GPU it is latency-bound (`docs/profiling.md`); the
  gap narrows with the mechanism's size.
- **The speedup saturates** from about 10,000 states (30,000 for H2/CO and
  GRI): the GPU is full, and GPU and CPU times then both grow in proportion
  to N.
- **At small N the GPU time has a floor: its slowest state.** A state runs
  on one warp, so the batch cannot finish before the slowest state does,
  whatever N. On CRECK 621 mixed at 100 states (one igniting), option C
  takes 17.3 s and the 30 cores 3.1 s: the igniting state takes about 5
  times longer on one warp than on one core. Option C's time at 100 states
  is 0.24 to 0.60 s on H2/CO and GRI, 0.4 to 2.6 s on CRECK 114, 9 to 36 s
  on CRECK 368 and 621 (the flat start of the solid lines below; the CPU's
  dotted lines grow in proportion to N once N is well above 30).

![Wall time at equal cost, ignition](figures/m38_time_ignition.png)

- **The mixed batches are the synthetic case where the A30 pays for
  itself.** Option C's time hardly grows with N (the few igniting states,
  which run side by side, set it), while the CPU's grows in proportion: C
  passes the 30 cores at 4200 to 14,000 states on the CRECK mechanisms and
  77,000 on GRI, and reaches 1.2 to 1.9×. Option A takes every state through
  the igniting states' steps and loses up to about 40× (0.02×, H2/CO).
- **Where either option beats the 30 cores, option A beats option C only
  on H2/CO burning** (1.0 to 1.2× above 17,000 states, where C is at
  0.37×) **and on the hard Fatehi half** (2.4 against 2.0×). At small N,
  where both lose, A is often ahead of C (CRECK 368 mixed at 100 states: 1.7
  s against 9.0 s). This agrees with the M3.7 decision.
- **Against 16 cores** (job 664416's own CPU times, the first version of
  this page) every speedup is about 30/16 times larger: C 3.8 to 7.4× on
  Fatehi, 1.4 to 1.8× on synthetic ignition and burning from CRECK 114 up.
  Those charts are in `bench/results/speedup_664416/plots/`.

## Core- and cost-equivalent speedup

The curves above fix the CPU at the 30 cores of the A30's price. Here the
CPU runs on 1 to 192 cores at each workload's largest N, which gives:

- **Core-equivalent**: the number of EPYC cores whose time equals the A30's
  at the same N, the cores the GPU is worth.
- **Cost-equivalent speedup**: the CPU time on the cores that cost as much
  as the A30 (30), over the GPU time, interpolated between the measured core
  counts. `bench/plot_core_scaling.py --cpu-price --gpu-price` recomputes it
  for other prices; for the curves at other prices, rerun
  `bench/sge_equal_cost.sh` with that core count.
- **The speedup against one socket (96 cores) and the whole node (192).**

Job 664696, node-c-2 (2 × EPYC 9684X, 96 cores each, NPS4, no SMT), the
whole node, 11-20: the CPU times of `make_reference --from pool` on the
pools of job 664416 at each workload's largest N, on p = 192, 128, 96, 64,
48, 32, 24, 16, 8, 4, 2, 1 cores, one thread per core, socket 0 first (p up
to 96 on one socket). Below 24 cores, runs predicted over 300 s were
skipped (CRECK 368 and 621 start at 16 or 24 cores; where 16 was skipped,
job 664416's 16-core time is used, the open circle in the charts). GPU
times are job 664416's at the same N (same node, same build). Where it was
measured both times, the 16-core time agrees within 1% (Fatehi 1.435
against 1.438 s, H2/CO ignition 22.0 against 21.8 s, GRI burning 37.3
against 37.3 s). Script `bench/core_scaling.sh`, job `bench/sge_core_scaling.sh`;
data in `bench/results/scaling_664696/` (git-ignored).

**The CPU scales well.** Efficiency against the fewest cores measured:
0.82 to 0.90 at 96 cores and 0.62 to 0.91 at 192 for H2/CO, GRI, CRECK 114
and Fatehi (against 1 to 8 cores); 0.72 to 0.79 at 96 for CRECK 368 and
621 (against 16 to 24 cores), whose curves bend above 48 cores. The lowest,
0.62, is H2/CO mixed at 192 cores, 0.06 s in all.

![CPU time against cores, Fatehi](figures/m38_scaling_fatehi.png)
![CPU time against cores, ignition](figures/m38_scaling_ignition.png)
![Core-equivalent](figures/m38_core_equivalent.png)

| Workload | N | C: cores | C at equal cost | C against a socket | C against the node | A: cores | A at equal cost |
|---|---|---|---|---|---|---|---|
| Fatehi 134065-1 | 8071 | **137** | **4.0×** | 1.39× | 0.80× | 68 | 2.2× |
| Fatehi 134065-2 | 8071 | **62** | **2.0×** | 0.72× | 0.37× | 77 | 2.4× |
| H2/CO ignition | 100k | 7.7 | 0.26× | 0.09× | 0.04× | 19 | 0.64× |
| H2/CO burning | 100k | 11 | 0.37× | 0.13× | 0.07× | 31 | 1.0× |
| H2/CO mixed | 100k | 9.6 | 0.33× | 0.12× | 0.08× | 0.7 | 0.02× |
| GRI 3.0 ignition | 100k | 10 | 0.34× | 0.12× | 0.06× | 6.6 | 0.22× |
| GRI 3.0 burning | 100k | 11 | 0.36× | 0.13× | 0.06× | 10 | 0.33× |
| GRI 3.0 mixed | 100k | 35 | 1.2× | 0.43× | 0.23× | 1.2 | 0.04× |
| CRECK 114 ignition | 30k | 24 | 0.79× | 0.28× | 0.14× | 10 | 0.34× |
| CRECK 114 burning | 30k | 24 | 0.81× | 0.29× | 0.14× | 11 | 0.38× |
| CRECK 114 mixed | 30k | 54 | 1.8× | 0.63× | 0.35× | 2.5 | 0.09× |
| CRECK 368 ignition | 10k | 22 | 0.74× | 0.29× | 0.15× | 9.2 | 0.31× |
| CRECK 368 burning | 10k | 22 | 0.75× | 0.30× | 0.15× | 11 | 0.38× |
| CRECK 368 mixed | 10k | 39 | 1.3× | 0.52× | 0.30× | 6.2 | 0.20× |
| CRECK 621 ignition | 10k | 29 | 0.98× | 0.42× | 0.22× | not run | |
| CRECK 621 burning | 10k | 29 | 0.97× | 0.41× | 0.21× | not run | |
| CRECK 621 mixed | 10k | 58 | 1.9× | 0.75× | 0.44× | not run | |

(Option A: 9.2 and 11 cores on CRECK 368 and 0.7 on H2/CO mixed are
extrapolated as 1/p below the fewest cores measured; A on CRECK 621 ran to
3000 states only. `plots/equivalent.csv` has every number.)

- **On the Fatehi cells the A30 is worth 62 to 137 EPYC cores with option
  C, and 68 to 77 with option A**: 2.0 to 4.0× the CPU cores of the same
  price. Against a whole socket (96 cores, 3.2 times the A30's price) C is
  ahead on the easy half (1.4×) and behind on the hard one (0.72×); against
  the whole node both lose.
- **On the synthetic ignition and burning batches the A30 is worth 8 to 11
  cores on H2/CO and GRI and 22 to 29 on the CRECK mechanisms**: less than
  its price in cores everywhere (0.26 to 0.98×), close to it only on CRECK
  621 (0.97 to 0.98×).
- **The mixed batches are the synthetic case where C pays for itself**
  (35 to 58 cores, 1.2 to 1.9× at equal cost, except H2/CO), because the
  GPU's time is set by its few igniting states while the CPU's grows with
  every cold one.
- **The equal-cost column agrees with the curves above**, which were
  measured on 30 cores at every N (job 665408), not interpolated: 3.94 and
  2.02× on Fatehi there, 3.96 and 2.02× here.

## Accuracy

Every run's first M states (1000; 500 for CRECK 368, 200 for CRECK 621)
against a tight reference of the same states (`make_reference` at rtol
1e-12), in units of the working tolerance (`compare_batch`). The error of a
state is

    e_s = max_k |y_k - yref_k| / (rtol |yref_k| + atol_k)

over its species (clamped to [0, 1]) and T, with the tolerances the run was
asked for (rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K; Fatehi rtol 1.19e-5,
atol 1e-10). The denominator is the weight of CVODE's local error test,
which keeps the weighted RMS norm of each step's error estimate below 1 (the
Rosenbrock method uses the same test). So e_s = 1 means the end state, after
all its steps, is as close to the truth as one step was asked to be; e_s =
100 means one component is off by 100 times that: for a major species at
Y = 0.1 and rtol 1e-7, about 1e-6 absolute. The CPU's and option
C's errors do not depend on N (each state is integrated on its own); option
A's do.

![Accuracy, ignition](figures/m38_accuracy_ignition.png)
![Accuracy, burning](figures/m38_accuracy_burning.png)
![Accuracy, mixed](figures/m38_accuracy_mixed.png)
![Accuracy, Fatehi replays](figures/m38_accuracy_fatehi.png)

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
  error also changes with N (`plots/worst_<batch>.png`): one CVODE judges the whole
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
components under all three methods (`plots/worst_states_<batch>_<mech>.png`, and
every method's own worst state in `plots/worst_states.csv`). The reruns are
on the laptop (GTX 1650 Ti, 4 CPU threads): the CPU's and option C's worst
errors match the A30 run's within 1% on all 17 workloads, since each state
is integrated on its own. Option A's do not, being a batch of M states.

![Worst ignition states, H2/CO](figures/m38_worst_ignition_h2co.png)
![Worst ignition states, CRECK 368](figures/m38_worst_ignition_creck368.png)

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

![Worst Fatehi states, 134065-1](figures/m38_worst_fatehi_134065-1.png)
![Worst Fatehi states, 134065-2](figures/m38_worst_fatehi_134065-2.png)

## 621-species feasibility

Option C ran CRECK 621 at 10,000 states (1.8× on ignition and burning, 3.5×
on mixed); its memory grows with the number of states in flight, not with N.
Option A was limited to 3000 states there by design (its `J` and LU factors
for every state; about 24 GB at 16,000, `docs/integrator-choice.md`). The
largest GPU memory the job used was 6.4 GB. Block-per-state for CRECK 368
and 621 (the plan's other M3.8 item) was not built, and was closed as not
needed on 2026-11-24: the warp kernel fits
(shared memory `8 (4 ns + 1)` bytes per state, `docs/layout.md`) and is
already faster than the CPU above 560 to 3300 states on both.

## What this means for Phase 4

- The Fatehi case's chemistry step (8071 cells per half step) is past
  break-even at equal cost by a factor of 10 to 17 in cells; option C is
  2.0 to 3.9× faster than the EPYC cores of the A30's price, at a smaller
  error than the CPU solver it replaces. The A30 is worth 62 to 137 EPYC
  cores there; a whole 96-core socket (3.2 times its price) is about as
  fast.
- On synthetic batches of uniformly igniting or burning states the CPU of
  the same price is faster for every mechanism (0.26 to 0.97×); the GPU pays
  only on batches with a few stiff states among many easy ones (the mixed
  batches, from 4200 to 14,000 states on CRECK, 77,000 on GRI).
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
qsub bench/sge_equal_cost.sh bench/results/speedup_<job>   # CPU on 30 cores at every N, 40 min
python3 bench/plot_speedup.py bench/results/speedup_<job> --cpu-times bench/results/equalcost_<job>/scaling.csv \
    --cpu-label "30 cores (the A30's price)" --out bench/results/equalcost_<job>/plots
qsub bench/sge_core_scaling.sh bench/results/speedup_<job> # whole node, about 3 h
python3 bench/plot_core_scaling.py bench/results/scaling_<job> bench/results/speedup_<job>
```
