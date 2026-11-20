# Analytic integrator test (2026-11-20)

Every other integrator check in this project compares with another
integrator. The M3.2 reference is serial CVODE at a tight tolerance
(`docs/reference.md`), and the benches compare with CVODE at the same
tolerance. Neither says how far an integrator is from the true solution, or
whether its error shrinks in proportion to its tolerance. This test answers
both, on a toy mechanism whose end states are known exactly.

| File | Role |
|---|---|
| `tests/kinetics/analytic/` | The toy mechanism (CHEMKIN input and the OpenSMOKE++ preprocessor output) |
| `tests/analytic_solution.h` | The exact end states: `chain_exact`, `runaway_exact`. No CUDA, OpenSMOKE++ or SUNDIALS |
| `tests/make_analytic.cpp` | Writes a batch with its exact end states as a dataset (`batch_dataset.h`) |
| `bench/analytic_sweep.sh` | Runs the CPU, option C and option A over a range of tolerances |
| `bench/plot_analytic.py` | The charts of a sweep |

Because the exact end states are written as an ordinary dataset (`y1`),
`test_rosw_batch`, `test_cvode_batch`, `make_reference --from` and
`compare_batch` run on it unchanged.

## What has an exact solution in this model

The reactor model (`src/ReactorDevice.cuh`) freezes `rho` and `cp` over `dt`:
`dY_k/dt = MW_k wdot_k / rho0` and `dT/dt = Q / (rho0 cp0)`. The rates,
however, use the ideal-gas concentrations at the current `T`:
`c_k = rho(T) Y_k / MW_k`, with `rho(T) = P MW_mix / (R T)`
(`src/KineticsDevice.cuh`). For a first-order reaction this gives

    dY/dt = -k(T) phi (T0 / T) Y,   phi = P MW / (R T0 rho0)

whenever every species has the same `MW`. The dataset's `rho0` is the
ideal-gas density of the initial state, so `phi = 1` (within 2.2e-16).

The toy mechanism has 11 species, all with the composition C1H4 (MW 16.043).
They are given NASA polynomials with `a1 = 4` and `a2..a5 = 0`, so cp = 4R at
every T, the same for every species. Since cp is frozen anyway, freezing it
is then exact.

- **Chains** `Ai => Bi => Ci`, `i = 1, 2, 3`. Each step has a constant rate
  constant (`b = 0`, `E = 0`): `k2 = 1e3 /s`, and `k1/k2 = 1e1, 1e4, 1e7`
  sets the stiffness. The species of a chain share `a6`, so the reactions
  release no heat and T stays at T0. The solution is the closed-form Bateman
  one (`chain_exact`, in long double, with `expm1` where differences of
  exponentials would cancel).
- **Runaway** `X => Y`. The rate constant is Arrhenius, `A = 2.4e10 /s` and
  `E/R = 20002 K`. The `a6` of X is 8000 K above that of Y. Then
  `Q = R (a6_X - a6_Y) r`, and T is exactly linear in `Y_X`:
  `T = T0 + beta (X0 - X)`, with `beta = R (a6_X - a6_Y) / (MW cp0) = 2000 K`.
  With `s = ln(X0 / X)`, the time to reach `s` is the integral of a smooth
  function:

      t(s) = integral_0^s T(u) / (phi T0 k(T(u))) du,   T(u) = T0 + beta X0 (1 - e^-u)

  `runaway_exact` solves `t(s) = dt` by composite 16-point Gauss–Legendre
  quadrature, in long double. Each panel spans at most 0.05 in `u` and 2 K in
  T. In the panel where `t` crosses `dt`, it uses Newton's method. Past the
  point where T no longer changes in long double, the rest is closed form.
  The rule's nodes and weights are computed at run time (Newton on P_16). The
  weight sum is exact, and x^30 integrates to within 6e-20.

`make_analytic` reads the mechanism with `tables_from_opensmoke`. It refuses
a mechanism that breaks any of these assumptions: unequal MW, a2..a5 not
zero, a1 not common, different low and high NASA sets, or a reaction that is
not irreversible first order. The batches it writes are:

| Batch | States | Kinds |
|---|---|---|
| `chain1`, `chain2`, `chain3` | random `Ai`, `Bi`, `Ci` summing to 1, T0 300 to 2000 K | unknown |
| `runaway` | T0 800 to 1400 K, `Y_X` 0.3 to 1, the rest Y | cold (under 1% of X burnt), burning (`k(T0) dt > ln 2`), ignition (the rest) |

Every state has P from 0.5 to 10 atm and `dt = 1e-3 s`, so that
`k2 dt = 1` and `k1 dt = 10`, `1e4` or `1e7`. At 1000 states the runaway
batch has 200 cold states, 381 igniting and 419 burning.

## How exact the "exact" solution is

- **Quadrature:** `make_analytic` solves the runaway batch a second time with
  half the panel limits. The end states change by at most 1.1e-13 in `Y_X`
  (relative) and 2e-16 in T.
- **Against CVODE:** serial CVODE (`make_reference --from`, unconstrained,
  atol scaled with rtol) on the 2000-state runaway batch converges to
  `runaway_exact`. Its largest difference, in units of a fixed tolerance of
  rtol 1e-12, falls from 1.9e9 at rtol 1e-9 to 1.8e8, 2.7e7, 4.1e6 and
  5.7e5 at rtol 1e-13. The median stays at 3e-3 to 2e-2 units. On `chain3`,
  CVODE at rtol 1e-12 is within 253 units of `chain_exact`, which is a closed
  form.

## Tolerance sweep, laptop, 2026-11-20

The run used `bench/analytic_sweep.sh build --n 1000` on a GTX 1650 Ti Max-Q
(sm_75), Release build, tree 18634bb plus this test. The data are in
`bench/results/analytic_laptop_20261120/` (git-ignored) and the charts in its
`plots/`. The setup:
- rtol goes from 1e-3 to 1e-10, with `atol_Y = 1e-5 rtol` and
  `atol_T = 10 K * rtol`, the ratios of the working tolerances.
- No method has the `Y >= 0` constraint.
- The CPU is serial CVODE per state on 4 threads.

The error of a state is
`err = max_k |y_k - exact_k| / (|exact_k| + c_k)`, with `c_Y = 1e-5` and
`c_T = 10 K`. This is the error in tolerance units times rtol, the same
norm at every tolerance. The table gives the largest err over the batch,
divided by rtol: a constant column means the error is proportional to the
tolerance.

| Batch | Method | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 |
|---|---|---|---|---|---|---|---|---|---|
| chain1 | CPU | 141 | 260 | 246 | 276 | 583 | 640 | 874 | 848 |
| chain1 | C | 16.6 | 14.4 | 13.5 | 13.1 | 12.9 | 12.9 | 12.8 | 12.8 |
| chain1 | A | 5.2 | 25.5 | 59.1 | 27.9 | 121 | 58.2 | 230 | 320 |
| chain2 | CPU | 10.1 | 30.5 | 29.6 | 54.7 | 97.1 | 70 | 129 | 138 |
| chain2 | C | 1.56 | 1.57 | 1.66 | 1.62 | 1.62 | 1.62 | 1.62 | 1.62 |
| chain2 | A | 3.2 | 9.3 | 2.2 | 1.8 | 1.5 | 13.9 | 18.1 | 66.1 |
| chain3 | CPU | 10.6 | 30.8 | 23.2 | 34.4 | 107 | 57.9 | 128 | 89.4 |
| chain3 | C | 1.57 | 1.60 | 1.67 | 1.62 | 1.63 | 1.63 | 1.63 | 1.63 |
| chain3 | A | 7.8 | 0.23 | 12.7 | 6.6 | 19 | 3.3 | 16.3 | 4.7 |
| runaway | CPU | 1.0e3 | 8.9e3 | 4.8e4 | 7.2e4 | 2.0e5 | 2.3e5 | 3.9e5 | 3.9e5 |
| runaway | C | 6.3e3 | 5.0e3 | 5.2e3 | 2.2e3 | 4.6e3 | 6.0e3 | 6.8e3 | 7.2e3 |
| runaway | A | 459 | 277 | 846 | 999 | 355 | 1.4e3 | 4.0e3 | 780 |

- **Option C is proportional to its tolerance.** Its largest error is
  1.6 rtol on the stiff chains and 13 rtol on the mild one, with no trend
  over seven decades. Its steps grow by about 10^(1/3) per decade (542, 1171,
  2526 and 5446 on chain1 at rtol 1e-7 to 1e-10), as for an order-3 method.
  The error is almost the same in every state: the violins are narrow.
- **Per-state CVODE is accurate to within 10 to 870 rtol on the chains, and
  the ratio grows as the tolerance tightens** (chain1: 141 at 1e-3, 848 at
  1e-10). Its error varies from state to state by up to four decades.
- **Option A's error does not follow its tolerance.** The batch shares one
  step size and one error norm (CVODE's weighted RMS over all states), so a
  state's error depends on the others. On the chains it stays within 0.2 to
  320 rtol, with no trend in its jumps.
- **The runaway amplifies every method's error by 10^2 to 10^5.** The
  largest errors are not in the states that burn out: those end at the
  adiabatic temperature, which no integrator can get wrong. They are in the
  states still in their induction period at the end of `dt` (end T 800 to
  1400 K, `runaway.png`), where the thermal feedback grows any error in `X`.
  The error grows the further into induction a state is. The few states
  caught mid-runaway (end T 1600 to 1900 K) are the worst. At rtol 1e-7 the
  worst state has err 2.0e-2 with the CPU, 4.6e-4 with C and 3.5e-5 with A.
  The local error test bounds the error made in a step, not its growth
  afterwards.
- **Option A is the most accurate on the runaway, at about 100× the cost.**
  It takes the steps of its most sensitive state for every state: 17,128
  batch steps at rtol 1e-7 against at most 1133 per state for C, so 45.9 s
  against 0.45 s. This is option A's step inflation (`docs/integrator-choice.md`)
  on a batch where states ignite at different times.

The wall times in `work.png` are from 1000 states on the laptop. They show
what each tolerance costs a method, not a GPU-against-CPU speed comparison
(that is M3.8).

## Tests

ctest `analytic_data_<batch>` writes 200-state batches into
`build/analytic/` (fixtures). `analytic_rosw_<batch>_<rtol>` (option C,
with the CPU twin step for step) and `analytic_cvode_<batch>_<rtol>`
(option A) run at rtol 1e-5 and 1e-9, with atol scaled. Each has a limit in
tolerance units that holds at both tolerances, so a method whose error stops
shrinking (an order loss, a wrong Jacobian that the error control cannot
see) fails at 1e-9. The limits are about 3× the largest errors measured on
the laptop:

| Batch | C: measured, limit | A: measured, limit |
|---|---|---|
| chain1 | 13.5, 40 | 88 to 125, 400 |
| chain2 | 1.66, 5 | 5.5 to 19.4, 60 |
| chain3 | 1.64, 5 | 4.6 to 11.2, 35 |
| runaway | 11.9 to 13.5, 50 | 0.53, 20 |

At 200 states the runaway batch has no state as sensitive as the worst of
the 1000-state sweep. Option A on the runaway takes 12 s at 1e-5 and 39 s at
1e-9, so it is tested at 1e-5 only. All 19 tests take 26 s on the laptop.

`make_reference`'s element-conservation bound was a fixed 1e-10, which
failed at loose tolerances. It is now `max(1e-10, 10 rtol)`. At rtol 1e-4,
CVODE's Newton iterations stop at about the tolerance, and the elements of
`chain2` drifted by 3.4e-7. At rtol 1e-7 the drift was 9e-8.

## Running

```bash
cmake --build build -j
ctest --test-dir build -R analytic_ --output-on-failure
bench/analytic_sweep.sh build --n 1000            # 8 min on the laptop, 6.4 of them option A on the runaway
python3 bench/plot_analytic.py bench/results/analytic_<host>_<date>
```

To regenerate the mechanism, run
`OpenSMOKEpp_CHEMKIN_PreProcessor.sh --input input.dic` in
`tests/kinetics/analytic/`.
