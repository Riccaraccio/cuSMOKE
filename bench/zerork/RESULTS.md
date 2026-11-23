# Zero-RK comparison: results so far

Development numbers from the laptop (GTX 1650 Ti laptop, WSL2, 8 cores, Release
builds, one core per run, `OPENBLAS_NUM_THREADS=1`), not for publication: the
published CPU numbers come from the cluster (PLAN.md). Raw data in
`bench/results/osm_vs_zrk_*` (git-ignored).

## Pair 1, GRI 3.0: OpenSMOKE++ against Zero-RK CPU, constant volume (2026-11-20)

`bench/zerork/opensmoke_vs_zerork.sh build <zerork_batch> --mech gri30 --n 1000`:
1000 fresh stoichiometric CH4/air states, T0 1000-1600 K, 1 atm, dt 1 ms, 151
ignite. atol 1e-12 (1e-14 at rtol 1e-12). Stock Zero-RK (`~/opt/zerork-cpu`,
fast `exp`) on the original CHEMKIN file. Time per state, fastest of 3:

| rtol | OpenSMOKE++ analytic J | OpenSMOKE++ FD J | Zero-RK dense | Zero-RK sparse |
|---|---|---|---|---|
| 1e-6 | **4.22 ms** | 4.81 ms | 5.41 ms | 7.53 ms |
| 1e-8 | **5.43 ms** | 6.92 ms | 6.67 ms | 8.12 ms |
| 1e-10 | **6.07 ms** | 6.80 ms | 7.18 ms | 9.66 ms |
| 1e-12 | 17.04 ms | 18.64 ms | **11.48 ms** | 16.21 ms |

Error against the code's own tight run (rtol 1e-12), in the run's tolerance
units, median over states (the max, 1e3 to 3e5 for every code, is on the
states that ignite at the end of `dt`):

| rtol | OpenSMOKE++ analytic | OpenSMOKE++ FD | Zero-RK dense | Zero-RK sparse |
|---|---|---|---|---|
| 1e-6 | 5.56 | 5.61 | 8.78 | 6.21 |
| 1e-8 | 16.8 | 16.8 | 17.9 | 12.7 |
| 1e-10 | 21.6 | 21.6 | 36.9 | 19.3 |

- On GRI, OpenSMOKE++ with its analytic Jacobian is the fastest from rtol 1e-6
  to 1e-10: Zero-RK dense takes 1.2-1.3 times as long, Zero-RK sparse 1.5-1.8
  times. The analytic Jacobian saves OpenSMOKE++ 10-28%.
- Zero-RK's sparse path (SPGMR with its thresholded preconditioner) is slower
  than its dense one at 53 species: it is built for large mechanisms. CRECK
  114 and 368 are the real test.
- At equal rtol the accuracies are comparable (medians within 1.6 times), so
  the times can be compared at equal rtol on this mechanism.
- OpenSMOKE++'s time is a process time minus a 2-point run (start-up, about
  0.8 s); Zero-RK's is the solve call alone.
- OpenSMOKE++ is the MKL build (see CRECK 114 below).

## Pair 1, CRECK 114: the order flips (2026-11-20)

`... --mech creck2003_c1c3_ht_114 --n 300 --threshold 1.28e-4 --osm-setups
"analytic fd sparselu bicgstab"`: 300 fresh stoichiometric CH4/air states,
otherwise as GRI. Zero-RK's `preconditioner_threshold` is its example's value
for the 159-species n-heptane mechanism. OpenSMOKE++'s BatchReactor is built
with MKL (`OPENSMOKE_USE_MKL=1`, MKL 2025.3 linked statically: `ldd` does not
show it), so its kinetics already use MKL's vector math. Time per state,
fastest of 3:

| rtol | Zero-RK sparse | OpenSMOKE++ analytic J | OpenSMOKE++ FD J | OpenSMOKE++ EigenSparseLU | OpenSMOKE++ BiCGSTAB + ILUT | Zero-RK dense |
|---|---|---|---|---|---|---|
| 1e-6 | 25.8 ms | **17.3 ms** | 27.1 ms | 34.2 ms | 48.9 ms | 43.2 ms |
| 1e-8 | **32.3 ms** | 37.3 ms | 55.4 ms | 53.4 ms | 82.5 ms | 51.9 ms |
| 1e-10 | **36.0 ms** | 45.9 ms | 58.1 ms | 66.3 ms | 100.7 ms | 64.1 ms |
| 1e-12 | **63.5 ms** | 121.6 ms | 132.3 ms | 138.0 ms | 227.6 ms | 94.5 ms |

Median error against the code's own tight run, tolerance units: Zero-RK
sparse 5.42, 16.1, 23.4 at rtol 1e-6, 1e-8, 1e-10; OpenSMOKE++ analytic 5.54,
22.9, 34.1 (every OpenSMOKE++ setup within 1% of these).

- At 114 species Zero-RK's sparse path (SPGMR, thresholded analytic
  preconditioner) overtakes OpenSMOKE++'s best setup from rtol 1e-8 down:
  1.16 times faster at 1e-8, 1.27 at 1e-10, 1.9 at 1e-12, and at least as
  accurate. OpenSMOKE++ still wins at 1e-6, by 1.49 times.
- Zero-RK's dense path is now 1.5-1.8 times slower than its sparse one: the
  crossover between the two lies between 53 and 114 species.
- OpenSMOKE++'s Eigen sparse solvers are slower than its dense LU at this
  size.
- Pardiso (`--osm-setups "analytic pardiso"`, a second run): 2.4-3.0 times
  slower than OpenSMOKE++'s dense LU at every rtol (1e-6: 137.6 against
  45.9 ms; 1e-10: 166.6 against 70.6 ms). Too small a matrix for it.
- **That second run did not reproduce the first one's times**: every setup
  run twice took 1.3-2.7 times as long (Zero-RK sparse at 1e-6 34.2 against
  25.8 ms, OpenSMOKE++ analytic 45.9 against 17.3 ms), with bit-identical
  errors. Another session's cuSMOKE tests were running on the laptop (load
  about 3, CPU at 1.5 GHz). Setups alternate at every rtol, so ratios within
  one run are fair; absolute times, and how much each code wins by, need the
  cluster (or an idle laptop). The first run's load is unknown (0.96 at the
  start of the GRI run before it).
- Parity on CRECK 114 (parity build, rtol 1e-12, 300 states): end T median
  2.75e-9 K, largest 1.4e-4 K (a state igniting at the end of `dt`),
  non-igniting states within 1.7e-6 K; mass fractions within 3.5e-8. The
  1037 PLOG reactions are treated the same by both codes.

## Pair 1 on the cluster: job 664709 (2026-11-20)

`sge_osm_vs_zrk.sh` on node-c-1 (AMD EPYC 9684X, 16 cores bound; the rest of
the node busy with other users' jobs, load about 110 of 192), Release, MKL
2025.3 for both codes. Constant volume, stoichiometric fuel/air, T0
1000-1600 K, 1 atm, dt 1 ms, atol 1e-12. Zero-RK sparse (its default) against
OpenSMOKE++ with its analytic Jacobian (its fastest setup on the laptop). P = 16:
Zero-RK as `mpirun -np 16` with its own load balancing, OpenSMOKE++ as 16
processes on interleaved states. 67 minutes, no failure. Raw data and
`analyze_cluster.py`'s full tables: `bench/results/osm_vs_zrk_cluster_664709/`.

**OpenSMOKE++'s times are unusable where its work is a few seconds.** They are
the wall time of the processes minus the wall time of the same processes on 2
points (start-up), and on this node the start-up of 16 concurrent processes
(reading `kinetics.xml` from the shared file system, then a folder per state)
varied from 0.3 to 21 s between otherwise identical runs; many differences come
out negative. All of H2 and GRI, and CRECK 114 below 16,000 states, are noise.
Zero-RK times its solve call alone and is not affected. Kept below: the runs
where OpenSMOKE++'s net time is at least 5 times its start-up (one GRI row that
passes by chance, against its neighbours, left out). Time per state, wall
time of the batch / N:

| Mechanism | N | P | rtol | Zero-RK sparse | OpenSMOKE++ analytic | OpenSMOKE++ / Zero-RK |
|---|---|---|---|---|---|---|
| CRECK 114 | 160 | 1 | 1e-10 | 30.84 ms | 51.62 ms | 1.67 |
| CRECK 114 | 16000 | 16 | 1e-10 | 2.03 ms | 3.19 ms | 1.57 |
| CRECK 368 | 160 | 1 | 1e-6 | 105.92 ms | 146.13 ms | 1.38 |
| CRECK 368 | 160 | 1 | 1e-8 | 128.52 ms | 233.57 ms | 1.82 |
| CRECK 368 | 160 | 1 | 1e-10 | 147.25 ms | 265.63 ms | 1.80 |
| CRECK 368 | 1600 | 16 | 1e-10 | 9.73 ms | 19.77 ms | 2.03 |
| CRECK 368 | 16000 | 16 | 1e-6 | 7.03 ms | 9.24 ms | 1.31 |
| CRECK 368 | 16000 | 16 | 1e-8 | 9.26 ms | 15.35 ms | 1.66 |
| CRECK 368 | 16000 | 16 | 1e-10 | 10.57 ms | 19.39 ms | 1.84 |
| CRECK 621 | 160 | 1 | 1e-6 | 234.06 ms | 454.21 ms | 1.94 |
| CRECK 621 | 160 | 1 | 1e-8 | 273.45 ms | 620.87 ms | 2.27 |
| CRECK 621 | 160 | 1 | 1e-10 | 312.30 ms | 762.03 ms | 2.44 |
| CRECK 621 | 1600 | 16 | 1e-8 | 21.96 ms | 52.48 ms | 2.39 |
| CRECK 621 | 1600 | 16 | 1e-10 | 22.67 ms | 59.42 ms | 2.62 |

- On the large mechanisms Zero-RK is faster at every rtol: 1.3-1.8 times on
  CRECK 368, 1.9-2.6 times on CRECK 621, and the gap grows as rtol tightens
  and the mechanism grows. On CRECK 114 at rtol 1e-10, 1.6-1.7 times (the
  looser CRECK 114 runs are noise here; on the laptop OpenSMOKE++ won at 1e-6).
- Both use the 16 cores well: CRECK 368 at rtol 1e-6, 1 core at N = 160
  against 16 cores at N = 16,000, Zero-RK 15.1 times, OpenSMOKE++ 15.8 times.
- Zero-RK's time per state barely depends on N from 1600 to 16,000 (CRECK 368
  at 1e-10: 9.73 and 10.57 ms): on the CPU the batch size only amortises
  start-up and evens the load.
- Accuracy at N = 160, median over states in each run's tolerance units
  against its own code's tight run, is comparable: CRECK 368 Zero-RK 8.0, 20.3,
  28.0 at rtol 1e-6, 1e-8, 1e-10 against OpenSMOKE++ 9.2, 33.2, 67.6; CRECK
  621 18.2, 33.6, 59.2 against 12.1, 28.5, 94.0. Every code's maximum (1e3 to
  1e5) is on the states that ignite at the end of `dt`. Against the other
  code's tight run the errors are dominated by the three constants (Parity,
  below).
- Zero-RK on 1 and 16 ranks gives bit-identical states (its load balancing
  moves whole reactors); OpenSMOKE++'s differ by up to 4.9e-4, because each
  of its 16 processes builds its own T0 range and the T0 differ in the last
  digits, amplified on the states near ignition.

To make the small mechanisms usable: time OpenSMOKE++'s parametric loop from
inside the process (a timer in a patched copy of `BatchReactor.cpp`, as
Zero-RK's solve-only time), and rerun the OpenSMOKE++ half of the job.

## Parity: why the two codes first disagreed

At rtol 1e-12 stock Zero-RK and OpenSMOKE++ differed by a median 1.5e-4 K and
up to 28.7 K (1000 states) at the end of `dt`: not the solvers, three constants
(BUILD.md, "Two more CPU builds"):

| Constant | OpenSMOKE++ (and cuSMOKE) | Zero-RK, CHEMKIN | Effect |
|---|---|---|---|
| calorie in activation energies | 4.18443 J/cal | 4.184 J/cal | every E/R 1.03e-4 larger |
| atomic masses H, C, N, O | 1.008, 12.011, 14.007, 15.999 | 1.00794, 12.0107, 14.0067, 15.9994 | MW 2e-5 to 6e-5 |
| gas constant | 8314.4621 | 8314.462618 | 6.2e-8 |

With OpenSMOKE++'s constants patched into Zero-RK (`make_parity_source.py`)
the two agree to 1.9e-9 K (median) and 2.3e-6 K (largest), mass fractions to
3.1e-10: same kinetics and thermodynamics, on GRI. cuSMOKE uses OpenSMOKE++'s
tables, so the same holds against cuSMOKE: cross-code accuracy needs the
parity build; timings use stock Zero-RK (the constants do not change the work).

The calorie of OpenSMOKE++ (4.18443 J/cal) is not one of the standard ones
(thermochemical 4.184, international 4.1868): it is a property of
OpenSMOKE++, inherited by every code that reads its preprocessed tables.
