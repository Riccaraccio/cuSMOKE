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

### Radiation: the bug the 621 flame found (fixed 2026-12-10)

None of the three laptop cases has radiation; the CRECK 621 soot flame has
(`@Radiation true`). On the A30, `split-gpu-tp` on it (job 674607) stalled at
the first DAE step of Step 3 (Y+T+M): the first step moved the mass flow
column from 45.773 to 0.390, then the time stayed at 1.381e-10 s for 17 h,
while `split-gpu` (674606) went on normally from the same state. The laptop
reproduced it digit for digit.

Cause: the radiation section of `Properties()`, after the transport block,
calls `transportMap_.kPlanckMix`, which reads the map's T and P. A reused point
skipped `SetTemperature`/`SetPressure`, so its gas Planck coefficient came from
the T of the last point evaluated. Inside a split Jacobian that is a residual
change of order one at the unperturbed points, divided by the perturbation:
large spurious Jacobian entries. Residuals outside Jacobians were right (the
reuse is off there), so the run stalled instead of converging to a wrong flame.
Before Step 3 the runs agree: Step 1 (Y) does not solve the energy equation,
the only one with radiation, and Step 2 (T+M) has no split Jacobian (it is used
for the Y, YT and YTM systems only).

Fix (flame commit `7b22e7b`): every point sets the map's T and P, reused or
not. Both calls only flag the species properties for recomputation, so a
reused point stays cheap. Laptop check: the fixed `split-gpu-tp` on 621 goes
through Step 3 and six grid refinements (12 → 96 points) as 674606 does, same
grids and the same printed profiles, last-digit differences in the time
column and T (2207.390 vs 2207.389) of the size that also separates the laptop
from the A30 before Step 3. A full laptop run was not completed (stopped when
the laptop ran low on memory). The GPU transport (`@cuSMOKETransport`) was
never affected: it turns the reuse off, and its transport block always sets T
and P.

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

## GPU transport (`@cuSMOKETransport`)

Written by Claude at the user's request (2026-12-09), kernels included.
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

**Library** (cuSMOKE, C API version 3): `cusmoke_transport_properties(h, n, y,
P, lambda, gamma, theta, stats)`, plus `cusmoke_transport_num_light` and
`cusmoke_transport_light_species`.

- The fits are read from kinetics.xml (`src/opensmoke/TransportFromOpenSMOKE.h`,
  the `07-12-2023` format) into `TransportTables`. The binary fits are stored as
  a full symmetric matrix, so kernels read them coalesced.
- Kernels (`src/Transport.cu`):
  - a warp-per-state kernel computes X, x', MW', λ and θ;
  - the D-sums go one of two ways:
    - states not in a run: one block per state, with 1/D_kj computed on the fly;
    - runs of consecutive states with bitwise equal (T, P): one 1/D matrix per
      run, times the run's x' (a 64×64 tiled product, `diffusion_gemm`).
- **The two paths give the same bits for a state.** They accumulate the same
  `fma`s in the same j order, and 1/D_kj goes through one function with explicit
  `__fma_rn`/`__ddiv_rn`. A state's outputs therefore never depend on which batch
  it came in, as the CPU map's never depend on the previous call.

**Flame** (branch `gpu-transport` of `~/OpenSMOKEppSolvers-transport`;
`@cuSMOKETransport true`, with `@cuSMOKE true` and best with
`@SplitJacobian true`):

- **Residual calls:** `Properties()` sends every point in one batch.
- **Split Jacobians:** `ChemistryJacobianBegin` builds one table per Jacobian.
  - Per point there are Ns+2 states: the base, the Ns Y columns (which share T,
    so they form one run) and the T column, each formed as the kernel forms it,
    x + hJ.
  - In each group's residual call, a point finds its row by comparison: base, or
    the single changed unknown with the table's value bit for bit.
  - A point not found is computed on the CPU and counted as a miss.
- The base residual f is a residual call. Because a state's result does not
  depend on its batch, f and the table's perturbed states come from the same
  function, as on the CPU.
- Not supported (a message, then CPU): Stefan-Maxwell, multicomponent
  transport, species bundling, the Kuo Soret correlation.
- `@SplitJacobianTransport` is ignored when the GPU transport is on.
- `@cuSMOKECheck N` also checks the transport against the CPU map.
- Timers: the points served by batches and tables, table misses, and the GPU
  calls' wall clock, kernels, copies and host time. The GPU calls are counted
  inside `transport [s]`.

### Checks

- **ctest `transport_<mech>`** (H2/CO, GRI, CRECK 114) against
  `TransportPropertiesMap_CHEMKIN` on flame-like states (Y not normalized,
  negative traces):
  - largest relative errors: λ 6.8e-15, D 1.3e-13 (H2/CO), θ 2.5e-15;
  - 30 run members per mechanism, repeated as isolated states, come out bit for
    bit equal.
- **Flames, laptop** (`split-gpu-gt` against `split-gpu`):
  - S_L is identical to 10 digits on all three mechanisms, with the same grid;
  - T within 1e-10 K;
  - species within 2.1e-6 of their peak (HO2CHO on CRECK 114, the same trace
    species as in the GPU-versus-CPU comparison above, where it differed by
    1.2e-5).
- **Inside the runs:**
  - 0 table misses on all three mechanisms (CRECK 114: 2,813,586 points from the
    tables);
  - `@cuSMOKECheck 50` (`split-gpu-gtc`) gives at most 5.8e-15 (λ), 7.6e-15 (D)
    and 5.1e-15 (θ, scaled) against the CPU map.

### Timings (laptop)

Laptop, 2026-12-09: GTX 1650 Ti (FP64 at 1/32 of FP32), i7-1065G7, serial CPU,
Release. Data in `bench/results/flame_gputransport_20261209/` (git-ignored).
Times in seconds.

| Mechanism | Run | Wall | Transport | Jacobians (NLS + DAE) | DAE LU | GPU transport calls | Tables / batches [s] |
|---|---|---|---|---|---|---|---|
| H2/CO | split-gpu | 7.4 | 0.68 | 0.5 | 0.95 | | |
| | split-gpu-gt | 9.7 | 3.32 | 0.5 | 0.99 | 6177 | 0.11 / 3.13 |
| GRI | split-gpu | 40.1 | 10.77 | 10.0 | 9.28 | | |
| | split-gpu-gt | 34.3 | 8.83 | 3.5 | 9.46 | 7491 | 0.71 / 7.68 |
| CRECK 114 | split-gpu | 290.9 | 115.00 | 112.6 | 74.58 | | |
| | split-gpu-gt | 183.3 | 29.97 | 22.2 | 77.14 | 7932 | 4.33 / 23.53 |

1. **CRECK 114: transport 115 → 30 s, the Jacobians 113 → 22 s, the run
   1.59× faster** (one pass, one run at a time; the laptop's noise caveat
   above applies to the wall times, less to the transport timer).
   - The 72 Jacobian tables take 4.3 s, 60 ms each, for 29,348 states each.
   - The rest is the 7,860 residual batches, about 3 ms each for 253 points, on
     a GPU with slow FP64.
2. **The tables are cheap; the residual batches now carry most of the GPU time.**
   - Each residual state computes its Ns² binary coefficients on the fly (both
     halves of the symmetric matrix).
   - The A30's FP64 is about 30 times the laptop's, so that should shrink there.
     To be measured.
3. **Small mechanisms lose,** as the GPU chemistry did on H2/CO: about 50 points
   per call, so per-call latency dominates (0.5 ms against 0.68 s of CPU
   transport for the whole run).
4. **What is left on CRECK 114:** the DAE LU (77 s) is now the largest part,
   then transport (30 s), the Jacobians' remaining finite differences (22 s)
   and the kinetics (20 s).

## What is left, and next

Inside the Jacobians, after `temperature`:

- the T column (full transport) and the Ns Y columns (the mixture rules,
  O(Ns²) each, so O(Ns³) per point);
- the residual's own calls (23% of the points on CRECK 114, about 5% on 621).

Next steps, in order of expected gain:

1. **CRECK 621 on the A30**, `split-gpu` against `split-gpu-tp`: the real
   target, with clean timers, and the first measurement of its DAE LU.
   `split-gpu` (674606, node-c-1): wall 40024 s, transport 28603 s, Jacobians
   18740 (DAE) + 9069 (NLS) s, DAE LU 9894 s over 2087 factorizations, S_L
   40.422103 cm/s at 337 points. `split-gpu-tp` (674607) stalled on the
   radiation bug above and was deleted; it needs a rerun with the fix.
2. **Mixture rules in O(Ns) per Y column.** Perturbing Y_k rescales every
   x_j through MW_mix and moves x_k. The sums Σ_j x_j/D_kj of the perturbed
   state follow from the base sums with one column of the binary matrix. This
   changes rounding, so it is no longer bit for bit; it needs the
   `CUSMOKE_SPLIT_JACOBIAN_CHECK` test.
3. **GPU transport:** done, see above. Next for it: CRECK 621 on the A30
   (`split-gpu-gt`), and fewer `exp`s in the residual batches (the symmetric
   half only).
4. **The block-tridiagonal LU**, which is now the largest part on CRECK 114
   (laptop), if the A30's DAE timers agree.
