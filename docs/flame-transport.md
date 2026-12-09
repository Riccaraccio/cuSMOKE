# Transport in the flame's split Jacobians

After M2.4 and the GPU chemistry, transport is most of the premixed flame's run:
54% of split-gpu on CRECK 114 and 71% on CRECK 621 (A30, `docs/premixed-flame.md`).
Most of that transport is computed inside finite-difference Jacobians, and
most of it repeats work already done. `@SplitJacobianTransport` removes the
repeats on the CPU, with the same Jacobian bit for bit. This is the step before
any GPU transport (Phase 5).

## Where the repeats are

A block-tridiagonal Jacobian with b unknowns per point (Ns+2 for YTM) is built
from 3·b groups. Each group perturbs one unknown at every third point and calls
the whole residual, so `Properties()` evaluates transport at **all** Np points:

- 2/3 of the points are not perturbed in that group. The kernel restores every
  perturbed unknown exactly (`x_plus_(j) = x(j)`), so their T and Y are bit for
  bit the base state's, and so is their transport.
- At the Ns columns that perturb a Y_k, T is the base T. The species
  properties that depend on T and P only (the binary diffusion coefficients,
  one `exp` per pair; the species conductivities; the thermal diffusion ratios)
  are the base ones. Only the mixture rules in x change.
- The column of the mass flow rate changes no transport property (Taylor-Aris
  excluded).

On the A30 runs, Jacobian groups are 77% of the `Properties()` calls on CRECK
114 (72 split Jacobians × 3·116 groups of 32734 calls) and about 95% on CRECK
621 (86 × 3·623 of 169216).

## What the flame does

`@SplitJacobianTransport none | points | temperature` (with `@SplitJacobian true`;
default `none`):

| Mode | In the groups of a split Jacobian |
|---|---|
| `none` | transport at every point, as before |
| `points` | a point whose (T, Y) equal the base state's gets the base outputs back (λ, D_k, D_k*, Soret) |
| `temperature` | also, a point at the base T gets the base T-only species properties, and OpenSMOKE++ recomputes only the mixture rules |

The residual's own calls (Newton and DAE steps) are not affected: their states
are new at every point.

Code (branch `transport-reuse`, from `cusmoke-flame`, in the worktrees
`~/OpenSMOKEppSolvers-transport` and `~/OpenSMOKEpp-transport`):

- **Flame:** `ChemistryJacobianBegin` records each point's base T and Y from the
  kernel's x. `Properties()` calls `TransportReuseBegin(i)` before the
  transport section and `TransportReuseEnd(i)` after it. The first evaluation
  of a point at its base state stores its outputs. The first at its base T
  stores the T-only state. `ChemistryJacobianEnd` disarms.
- **OpenSMOKE++:** `TransportPropertiesMap_CHEMKIN::TemperatureState`, with
  `StoreTemperatureState` (copy), `UseTemperatureState` (swap into the map, so
  no copy per point) and `ReleaseTemperatureState` (swap back, mark the map's
  own arrays stale). With the state swapped in, `SetTemperature` and
  `SetPressure` find T and P unchanged and the map runs only `lambdaMix`,
  `gammaMix` and `tetaMix`: OpenSMOKE++'s own code on the same numbers.
- Not supported (a message, then `none`): Stefan-Maxwell, multicomponent
  transport, Taylor-Aris, species bundling.
- **Timers:** `Properties()` prints `transport points full / T reused /
  reused`. The DAE interface now prints its kernel's CPU for Jacobians,
  factorizations and linear solutions after each DAE solve. The NLS one
  already did.

Memory: per point, Ns + 4 vectors of Ns, plus Ns(Ns-1)/2 doubles for the
`temperature` mode (CRECK 114 at 253 points: 13 MB; CRECK 621 at 337 points:
about 520 MB).

Tools: `bench/flame/timing_pass.sh` runs `split-cpu-tp`, `split-cpu-tt`,
`split-gpu-tp`, `split-gpu-tt`. `bench/flame/summarize.py` reads the counters
and sums the solvers' timers (`nls_jac`, `nls_lu`, `dae_jac`, `dae_lu`, ...).

## Checks

Laptop, 2026-12-09 (GTX 1650 Ti, i7-1065G7, serial CPU, Release; data in
`bench/results/flame_transport_20261209/`, git-ignored):

- **Same flame:** `split-cpu-tp` and `split-cpu-tt` write a
  `Solution.final.out` byte for byte equal to `split-cpu`'s on H2/CO, GRI and
  CRECK 114, with the same number of `Properties()` calls.
- **Counters as predicted:** on H2/CO the T-only reuse covers 60606 points,
  against about 59000 expected from the Y columns of the Jacobians.
- **GPU run:** `split-gpu-tt` on CRECK 114 matches split-cpu as the earlier GPU
  runs did: same S_L to 10 digits, 253 points, T within 1e-10 K, species within
  1.2e-5 of their peak (HO2CHO).

## Timings (laptop)

Seconds; transport and solver parts from the run's own timers.

| Mechanism | Run | Wall | Transport | Points full / T reused / reused | Jacobians (NLS + DAE) | LU (NLS + DAE) |
|---|---|---|---|---|---|---|
| GRI | split-cpu | 51.7 | 15.21 | 1585156 / 0 / 0 | 14.2 | 12.9 |
| | split-cpu-tp | 45.7 | 9.33 | 955001 / 0 / 630155 | 8.0 | 12.9 |
| | split-cpu-tt | 44.5 | 7.85 | 646541 / 308460 / 630155 | 6.6 | 13.1 |
| CRECK 114 | split-cpu | 370.6 | 130.40 | 3679372 / 0 / 0 | 153.4 | 85.2 |
| | split-cpu-tp | 248.6 | 55.02 | 1806431 / 0 / 1872941 | 72.5 | 69.1 |
| | split-cpu-tt | 277.7 | 50.51 | 879269 / 927162 / 1872941 | 73.0 | 81.3 |
| | split-gpu-tt | 420.7 | 101.75 | 879281 / 927162 / 1872941 | 82.7 | 155.7 |

**The laptop is noisy.** The LU is the same code in every run, yet it took
from 69 to 156 s on CRECK 114. Read the transport column and the counters,
not the wall times. split-gpu-tt in particular ran under load: its transport
timer is twice split-cpu-tt's for the same counts.

1. **`points` halves the transport.** On CRECK 114 it reuses 51% of all point
   evaluations (2/3 of those inside Jacobians) and transport drops from 130 to
   55 s. The Jacobians drop from 153 to 73 s.
2. **`temperature` adds little.** Per point evaluation (CRECK 114, from the
   timers): about 30 µs from scratch and about 26 µs with the T-only part
   reused. The binary coefficients' `exp`s (MKL's vectorized `vdExp`) are about
   15% of a point's transport. The Ns² mixture rules are the rest. This is the
   share called f in the projection; it is lower than the 0.2–0.8 range
   considered before measuring.
3. **The DAE's LU is now visible:** on CRECK 114, 1830 factorizations, 68–152 s
   on the laptop (the NLS adds 1.4–3.5 s). That is about the size of the
   remaining transport.

## What is left, and next

Inside the Jacobians, after `temperature`:

- the T column (full transport) and the Ns Y columns (the mixture rules,
  O(Ns²) each, so O(Ns³) per point);
- the residual's own calls (23% of the points on CRECK 114, about 5% on 621).

Next steps, in order of expected gain:

1. **CRECK 621 on the A30**, `split-gpu` against `split-gpu-tp`: the real
   target, with clean timers, and the first measurement of its DAE LU.
2. **Mixture rules in O(Ns) per Y column.** Perturbing Y_k rescales every
   x_j through MW_mix and moves x_k. The sums Σ_j x_j/D_kj of the perturbed
   state follow from the base sums with one column of the binary matrix. This
   changes rounding, so it is no longer bit for bit; it needs the
   `CUSMOKE_SPLIT_JACOBIAN_CHECK` test.
3. **GPU transport** for what remains: per point, the base binary matrix
   against Ns perturbed mole-fraction vectors is a batched matrix product.
4. **The block-tridiagonal LU**, if the A30's DAE timers show it is the next
   largest part.
