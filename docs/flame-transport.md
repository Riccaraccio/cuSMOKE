# Transport in the flame's split Jacobians

With the split Jacobian and the GPU chemistry (`docs/premixed-flame.md`),
transport is most of the premixed flame's run: 54% of split-gpu on CRECK 114
and 71% on CRECK 621 (A30). Most of that transport is computed inside
finite-difference Jacobians, and most of it repeats work already done. Two
options remove it: `@SplitJacobianTransport` reuses it on the CPU, with the
same Jacobian bit for bit, and `@cuSMOKETransport` computes it on the GPU.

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
114 and about 95% on CRECK 621.

## Transport reuse on the CPU (`@SplitJacobianTransport`)

`@SplitJacobianTransport none | points | temperature` (with `@SplitJacobian true`;
default `none`):

| Mode | In the groups of a split Jacobian |
|---|---|
| `none` | transport at every point, as before |
| `points` | a point whose (T, Y) equal the base state's gets the base outputs back (λ, D_k, D_k*, Soret) |
| `temperature` | also, a point at the base T gets the base T-only species properties, and OpenSMOKE++ recomputes only the mixture rules |

The residual's own calls (Newton and DAE steps) are not affected: their states
are new at every point.

Code (branch `transport-reuse` in the worktrees `~/OpenSMOKEppSolvers-transport`
and `~/OpenSMOKEpp-transport`):

- **Flame:** `ChemistryJacobianBegin` records each point's base T and Y from the
  kernel's x. `Properties()` calls `TransportReuseBegin(i)` before the
  transport section and `TransportReuseEnd(i)` after it. The first evaluation
  of a point at its base state stores its outputs; the first at its base T
  stores the T-only state. `ChemistryJacobianEnd` disarms. Every point sets the
  map's T and P, reused or not: the radiation section after the transport
  block reads them through `kPlanckMix`, and a reused point that skipped them
  gave spurious Jacobian entries that stalled the CRECK 621 flame.
- **OpenSMOKE++:** `TransportPropertiesMap_CHEMKIN::TemperatureState`, with
  `StoreTemperatureState` (copy), `UseTemperatureState` (swap into the map, so
  no copy per point) and `ReleaseTemperatureState` (swap back, mark the map's
  own arrays stale). With the state swapped in, the map runs only `lambdaMix`,
  `gammaMix` and `tetaMix`: OpenSMOKE++'s own code on the same numbers.
- Not supported (a message, then `none`): Stefan-Maxwell, multicomponent
  transport, Taylor-Aris, species bundling.
- **Timers:** `Properties()` prints `transport points full / T reused /
  reused`; the NLS and DAE interfaces print their kernel's CPU for Jacobians,
  factorizations and linear solutions after each solve.

Memory: per point, Ns + 4 vectors of Ns, plus Ns(Ns-1)/2 doubles for the
`temperature` mode (CRECK 114 at 253 points: 13 MB; CRECK 621 at 337 points:
about 520 MB).

**Checks.** `split-cpu-tp` and `split-cpu-tt` write a `Solution.final.out`
byte for byte equal to `split-cpu`'s on H2/CO, GRI and CRECK 114, with the same
number of `Properties()` calls. On H2/CO the T-only reuse covers 60606 points,
against about 59000 expected from the Y columns of the Jacobians.

**Timings** (laptop, i7-1065G7, serial, Release; seconds). The laptop is noisy:
the LU, the same code in every run, took from 69 to 85 s on CRECK 114, so read
the transport column and the counters rather than the wall times.

| Mechanism | Run | Wall | Transport | Points full / T reused / reused | Jacobians (NLS + DAE) |
|---|---|---|---|---|---|
| GRI | split-cpu | 51.7 | 15.21 | 1585156 / 0 / 0 | 14.2 |
| | split-cpu-tp | 45.7 | 9.33 | 955001 / 0 / 630155 | 8.0 |
| | split-cpu-tt | 44.5 | 7.85 | 646541 / 308460 / 630155 | 6.6 |
| CRECK 114 | split-cpu | 370.6 | 130.40 | 3679372 / 0 / 0 | 153.4 |
| | split-cpu-tp | 248.6 | 55.02 | 1806431 / 0 / 1872941 | 72.5 |
| | split-cpu-tt | 277.7 | 50.51 | 879269 / 927162 / 1872941 | 73.0 |

- **`points` halves the transport**: on CRECK 114 it reuses 51% of all point
  evaluations and transport drops from 130 to 55 s, the Jacobians from 153 to
  73 s.
- **`temperature` adds little**: about 30 µs per point evaluation from scratch
  and about 26 µs with the T-only part reused. The binary coefficients' `exp`s
  are about 15% of a point's transport; the Ns² mixture rules are the rest.

## GPU transport (`@cuSMOKETransport`)

The finite-difference Jacobian is unchanged: same groups, same steps, same
residual calls. Only the code that computes λ, D_k and θ_k changes.

**What the GPU computes.** Per state (T, P, Y), with X from Y as given, the
three outputs of `TransportPropertiesMap_CHEMKIN` that the flame takes:

- λ: `ThermalConductivity`, ½(Σ X_k λ_k + 1/Σ X_k/λ_k), λ_k = exp(cubic in ln T);
- D_k: `MassDiffusionCoefficients`, (MW' − x'_k MW_k) / (MW' Σ_j x'_j/D_kj),
  with x' = (X + 1e-14)/(1 + 1e-14 Ns), MW' = Σ x' MW and
  1/D_kj = P_bar / exp(cubic in ln T);
- θ_l: `ThermalDiffusionRatios` of the light species (MW ≤ 5), Σ_j θ_lj(T) X_l X_j.

The flame keeps deriving the rest from these: soot corrections, D_k*, the
Soret terms and Taylor-Aris.

**Library** (C API version 3): `cusmoke_transport_properties(h, n, y, P,
lambda, gamma, theta, stats)`, plus `cusmoke_transport_num_light` and
`cusmoke_transport_light_species`.

- The fits are read from kinetics.xml (`src/opensmoke/TransportFromOpenSMOKE.h`,
  the `07-12-2023` format) into `TransportTables`. The binary fits are stored as
  a full symmetric matrix, so kernels read them coalesced.
- Kernels (`src/Transport.cu`): a warp-per-state kernel computes X, x', MW', λ
  and θ; the D-sums go one of two ways: states not in a run, one block per
  state with 1/D_kj computed on the fly; runs of consecutive states with
  bitwise equal (T, P), one 1/D matrix per run times the run's x' (a 64×64
  tiled product, `diffusion_gemm`).
- **The two paths give the same bits for a state.** They accumulate the same
  `fma`s in the same j order, and 1/D_kj goes through one function with explicit
  `__fma_rn`/`__ddiv_rn`. A state's outputs therefore never depend on which batch
  it came in, as the CPU map's never depend on the previous call.

**Flame** (branch `gpu-transport` of `~/OpenSMOKEppSolvers-transport`;
`@cuSMOKETransport true`, with `@cuSMOKE true` and best with
`@SplitJacobian true`):

- **Residual calls:** `Properties()` sends every point in one batch.
- **Split Jacobians:** `ChemistryJacobianBegin` builds one table per Jacobian:
  per point the base, the Ns Y columns (which share T, so they form one run)
  and the T column, each formed as the kernel forms it, x + hJ. In each group's
  residual call a point finds its row by comparison: base, or the single
  changed unknown with the table's value bit for bit. A point not found is
  computed on the CPU and counted as a miss.
- Not supported (a message, then CPU): Stefan-Maxwell, multicomponent
  transport, species bundling, the Kuo Soret correlation.
  `@SplitJacobianTransport` is ignored when the GPU transport is on.
- `@cuSMOKECheck N` also checks the transport against the CPU map. Timers: the
  points served by batches and tables, table misses, and the GPU calls' wall
  clock, kernels, copies and host time.

**Checks.**

- ctest `transport_<mech>` (H2/CO, GRI, CRECK 114) against
  `TransportPropertiesMap_CHEMKIN` on flame-like states (Y not normalized,
  negative traces): largest relative errors λ 6.8e-15, D 1.3e-13, θ 2.5e-15;
  30 run members per mechanism, repeated as isolated states, come out bit for
  bit equal.
- Flames (`split-gpu-gt` against `split-gpu`, laptop): S_L identical to 10
  digits on all three mechanisms with the same grid, T within 1e-10 K, species
  within 2.1e-6 of their peak (the trace HO2CHO on CRECK 114).
- Inside the runs: 0 table misses (CRECK 114: 2,813,586 points from the
  tables); `@cuSMOKECheck 50` gives at most 5.8e-15 (λ), 7.6e-15 (D) and
  5.1e-15 (θ, scaled) against the CPU map.

**Timings** (laptop, GTX 1650 Ti with FP64 at 1:32, serial CPU, Release;
seconds):

| Mechanism | Run | Wall | Transport | Jacobians (NLS + DAE) | DAE LU | GPU transport calls | Tables / batches [s] |
|---|---|---|---|---|---|---|---|
| H2/CO | split-gpu | 7.4 | 0.68 | 0.5 | 0.95 | | |
| | split-gpu-gt | 9.7 | 3.32 | 0.5 | 0.99 | 6177 | 0.11 / 3.13 |
| GRI | split-gpu | 40.1 | 10.77 | 10.0 | 9.28 | | |
| | split-gpu-gt | 34.3 | 8.83 | 3.5 | 9.46 | 7491 | 0.71 / 7.68 |
| CRECK 114 | split-gpu | 290.9 | 115.00 | 112.6 | 74.58 | | |
| | split-gpu-gt | 183.3 | 29.97 | 22.2 | 77.14 | 7932 | 4.33 / 23.53 |

- **CRECK 114: transport 115 → 30 s, the Jacobians 113 → 22 s, the run 1.59×
  faster.** The 72 Jacobian tables take 4.3 s, 60 ms each for 29,348 states;
  the rest is the 7,860 residual batches, about 3 ms each for 253 points, each
  computing its Ns² binary coefficients on the fly.
- **Small mechanisms lose**, as the GPU chemistry did on H2/CO: about 50
  points per call, so per-call latency dominates.
- **What is left on CRECK 114:** the DAE LU (77 s) is the largest part, then
  transport (30 s), the Jacobians' remaining finite differences (22 s) and the
  kinetics (20 s). The block-tridiagonal LU on the GPU (`@cuSMOKELU`) is on the
  flame's `gpu-lu` branch.

On the A30, CRECK 621 `split-gpu` (with radiation and soot) took 40024 s:
transport 28603 s, Jacobians 18740 (DAE) + 9069 (NLS) s, DAE LU 9894 s over
2087 factorizations.

## Open

- **Mixture rules in O(Ns) per Y column.** Perturbing Y_k rescales every x_j
  through MW_mix and moves x_k. The sums Σ_j x_j/D_kj of the perturbed state
  follow from the base sums with one column of the binary matrix. This changes
  rounding, so it is no longer bit for bit; it needs the
  `CUSMOKE_SPLIT_JACOBIAN_CHECK` test.
- **Fewer `exp`s in the GPU residual batches** (the symmetric half of the
  binary matrix only).
