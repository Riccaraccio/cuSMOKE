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
