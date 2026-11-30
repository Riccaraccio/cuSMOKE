# Batch state layout (M1.1)

Implemented in `src/BatchState.cuh` / `src/BatchState.cu`; checked by
`tests/test_roundtrip.cu`. Measurements: GTX 1650 Ti Max-Q (sm_75), CUDA 12.6,
`-O3`, `guide/examples/ch06_layout.cu` (memory-bound toy kernel, one read of
each state's `Y`).

## Layout

**SoA, `Y[k*ld + s]`** (species-major, states contiguous). SoA is never slower
and the AoS penalty grows with the mechanism, which is the case that matters:

| NS | states | AoS, thread-per-state | SoA, thread-per-state | SoA / AoS |
|---|---|---|---|---|
| 10 | 2²⁰ | 145 GB/s | 144 GB/s | 1.0× |
| 53 (GRI-Mech 3.0) | 2²⁰ | 79 GB/s | 150 GB/s | 1.9× |
| 621 (CRECK soot) | 2¹⁶ | 31 GB/s | 155 GB/s | 5.1× |

At 10 species an AoS row is only 80 bytes, so a warp's rows still share cache
lines; the gap opens once a row spans many lines.

## Leading dimension

`ld = ((n + 31) / 32) * 32`. A multiple of 32 makes a warp's 32 states read
one aligned run per species row, and every row starts 256-byte aligned
(32 doubles), like the `cudaMalloc` base.

## Thread mapping assumed

**Thread-per-state.** With SoA, lane `s` of a warp reads `Y[k*ld + s]`, so
each species access is coalesced. Warp-per-state over SoA is the slow
combination (45 GB/s at NS = 621, 10 GB/s at NS = 10), and a toy kinetics loop
on the real CRECK connectivity favoured thread-per-state at large batches
(guide ch. 9).

## Buffer contents and offsets

One `cudaMalloc` of `ld * (3 + 2*ns)` doubles, as rows of `ld`:

| Array | Offset (doubles) | Rows | |
|---|---|---|---|
| `T` [K] | `0` | 1 | input |
| `P` [Pa] | `ld` | 1 | input |
| `Y` | `2*ld` | `ns` | input |
| `wdot` | `(2+ns)*ld` | `ns` | output |
| `Q` | `(2+2*ns)*ld` | 1 | output |

Inputs and outputs are each contiguous, so `upload` and `download` are one
`cudaMemcpy` each. All offsets and indices are computed in `size_t`: at
NS = 621 a state takes 1245 doubles (about 10 KB), and `int` products overflow
within the batch sizes the A30 can hold.

## Padding states

States `n..ld-1` hold a benign valid state: `T = 1000 K`, `P = 101325 Pa`,
`Y_k = 1/ns`. They are written once in the constructor and never overwritten.
Zeros are not safe: `T = 0` gives `log(0)` and `1/0`, and the resulting
inf/NaN would leak into any reduction over states. Kernels may compute padding
states; `download` discards them.

## Host interface

The caller passes **AoS** (`Y_aos[s*ns + k]`, the natural per-state CPU
layout); the device holds SoA. Packing happens on the host, in `upload` and
`download`, into staging buffers allocated once in the constructor and reused
on every call. The GPU transpose kernel (ch. 6 option 2) is deferred until
profiling shows packing matters.

Phase 2 changes: the flame solver stores one vector per grid point, so
`upload` will need a per-state-pointer variant, and the staging buffers become
pinned (`cudaMallocHost`) for `cudaMemcpyAsync` on a stream (guide ch. 14).

# Mechanism tables (M1.2)

Host input `src/MechanismTables.h`; device side `src/MechanismView.cuh` /
`src/MechanismView.cu`; filled from OpenSMOKE++ by the header-only adapter
`src/opensmoke/MechanismFromOpenSMOKE.h`. Checked by `tests/test_mechanism.cpp`
(hand-written mechanism: round trip and every validation rule, no OpenSMOKE++)
and `tests/test_mechload.cpp` (real mechanisms: round trip of every table, plus
the adapter against OpenSMOKE++'s public interface).

## Ownership

`MechanismTables` (host `std::vector`s) → `Mechanism(tables)` validates, packs
and uploads once → `view()` returns a `MechanismView` of typed `const`
pointers, passed by value to kernels. The tables never change after
construction, so there is no `upload()`.

## Buffer

One `cudaMalloc`. Tables are stored back to back in the order of the struct,
each starting at the next 256-byte-aligned **byte** offset, so `int` and
`double` tables share the buffer and every table is aligned for its type.
Offsets are produced by the same call that copies the table (`append`), and
only `Mechanism` knows them.

Measured sizes (device allocation, including padding):

| Mechanism | species | reactions | bytes |
|---|---|---|---|
| H2/CO (tests/kinetics/hydrogen) | 21 | 62 | 10 440 |
| CRECK 2003 TOT_HT_LT_SOOT_NOX | 621 | 27 829 | 2 881 120 |

## Tables

All indices are 0-based. Units: kmol, m³, s, K (OpenSMOKE++'s).

| Group | Tables | Length |
|---|---|---|
| Arrhenius, every reaction | `lnA`, `beta`, `EoverR` (double) | `nr` |
| Reactants, CSR over reactions | `reac_ptr` (int), `reac_idx` (int), `reac_nu` (double) | `nr+1`, `reac_nnz`, `reac_nnz` |
| Products, CSR over reactions | `prod_ptr`, `prod_idx`, `prod_nu` | `nr+1`, `prod_nnz`, `prod_nnz` |
| Reversibility | `reversible` (int, 0/1) | `nr` |
| Third body (+M) | `tb_rxn`; CSR `tb_ptr`, `tb_idx`, `tb_eff` | `ntb`; `ntb+1`, `tb_nnz`, `tb_nnz` |
| Falloff (+M) | `fo_rxn`, `fo_type`, `fo_lnA`, `fo_beta`, `fo_EoverR`; `fo_par`; CSR `fo_ptr`, `fo_idx`, `fo_eff` | `nfo`; `5*nfo`; `nfo+1`, `fo_nnz`, `fo_nnz` |
| PLOG | `plog_rxn`, `plog_ptr`; `plog_lnP`, `plog_lev_ptr`; `plog_lnA`, `plog_beta`, `plog_EoverR` | `nplog`, `nplog+1`; `plog_nlev`, `plog_nlev+1`; `plog_nset` |

Conventions the kernels must follow:

- **Families.** A reaction is in at most one of third body, falloff, PLOG
  (`Mechanism` rejects overlaps). Each family is a strictly increasing list of
  reaction indices (`*_rxn`) with per-entry data in the same order.
- **Third-body efficiencies** are stored as `eff - 1`:
  `M = c_tot + Σ_j (eff_j - 1) c_{k_j}`. A third-body reaction with an empty
  efficiency list still multiplies by `M = c_tot`.
- **Falloff.** The reaction's own `lnA/beta/EoverR` are the low-pressure `k0`
  (`LOW`); `fo_lnA/fo_beta/fo_EoverR` are `k_inf`. `fo_par` holds 5 doubles per
  falloff reaction: Troe `(α, T***, T*, T**, 0)` with `T** = 0` meaning "no
  third term"; SRI `(a, b, c, d, e)` with `d = 1, e = 0` when not given;
  unused for Lindemann.
- **PLOG.** The reaction's own Arrhenius parameters are not used. Levels of
  PLOG `i` are `plog_ptr[i] .. plog_ptr[i+1]-1`, in increasing `plog_lnP`
  (`ln(P/Pa)`); the Arrhenius sets of level `l` are
  `plog_lev_ptr[l] .. plog_lev_ptr[l+1]-1` and their rate constants are summed.
  Below the first level and above the last, OpenSMOKE++ uses that level's
  value (no extrapolation).

The adapter refuses (throws) what the tables cannot represent yet: explicit
reverse parameters (`REV`), `FORD`/`RORD`, negative `A`, CABR, Chebyshev,
extended PLOG/falloff, and falloff with a single named third body `(+X)`. The
CRECK 2003 soot mechanism and the H2/CO test mechanism use none of these.

# Thermo tables (M1.3)

Host input `src/ThermoTables.h`; device side `src/ThermoView.cuh` /
`src/ThermoView.cu`; filled from `kinetics.xml` by
`src/opensmoke/ThermoFromOpenSMOKE.h` (Boost.PropertyTree only, bit-identical to
`ThermodynamicsMap_CHEMKIN`). Checked by `tests/test_thermo.cpp` (hand-written
tables: round trip and every validation rule) and `tests/test_thermoload.cpp`
(real mechanisms: round trip, and the adapter against OpenSMOKE++'s
`NASA_LowT/NASA_HighT/NASA_TRange/MW`). Same pattern as the mechanism: `Thermo(tables)` validates,
packs (`append`/`at` from `src/DeviceTables.h`, 256-byte-aligned offsets) and
uploads once; kernels receive a `ThermoView` by value.

| Table | Type | Length | Contents |
|---|---|---|---|
| `nasa_low` | double | `7*ns` | NASA-7 `a1..a7` of species `k` at `7k .. 7k+6`, used when `T <= T_mid` |
| `nasa_high` | double | `7*ns` | same layout, used when `T > T_mid` |
| `T_low`, `T_mid`, `T_high` | double | `ns` | K |
| `MW` | double | `ns` | kg/kmol |

- Coefficients are the **raw** NASA-7 values; the kernels apply the `1/2, 1/3, …`
  factors for h and s (OpenSMOKE++ pre-scales them on load; the difference is
  rounding only).
- The high-temperature set applies when `T > T_mid` (strictly), as in
  OpenSMOKE++. Outside `[T_low, T_high]` the polynomials are extrapolated, not
  clamped, as in OpenSMOKE++; `T_low`/`T_high` are informative.
- With thread-per-state all lanes evaluate the same species together, so the
  per-species grouping is read warp-uniformly.
- Validation: lengths, all values finite, `T_low < T_mid < T_high` and
  `MW > 0` per species.

Measured sizes: 3 496 bytes for the H2/CO test mechanism (21 species), 89 960
bytes for CRECK 2003 TOT_HT_LT_SOOT_NOX (621 species).

## Device evaluation (`src/ThermoDevice.cuh`)

Header-only `__device__`/`__host__ __device__ inline` functions (project rule:
no separable compilation), included only by `.cu` files: `ThermoView.cuh` is
also compiled by the host compiler, which does not know `__device__`.

- **Selection:** `nasa_coeffs(view, k, T)` returns the 7 coefficients of species
  `k` valid at `T` (`T > T_mid[k]` → high set). It selects an address, not a code
  path, so lanes of a warp on both sides of `T_mid` do not diverge. It is the
  only place that knows the table layout and the `T_mid` rule.
- **Per-state terms:** the caller computes `invT = 1/T` and `lnT = log(T)` once
  per state, before the species loop, and passes them in. Per species there is
  then no division and no `log`.
- **Horner form, raw coefficients.** cp/R, h/RT and s/R are evaluated in Horner
  form from the raw `a1..a7`; the constant factors of h and s are written as
  multiplications (`a3 * (1.0/3.0)`, not `a3/3`, which compiles to a real FP64
  division per call). We do not precompute `T², T³, T⁴` as OpenSMOKE++ does:
  with powers precomputed that form costs the same 4 FMAs per species as
  Horner, but keeps 3 more doubles live across the species loop (registers,
  hence occupancy, in the kinetics kernel). OpenSMOKE++'s real saving is
  pre-scaling the h and s coefficients on load; that is the first thing to try
  if profiling ever shows thermo evaluation matters (not measured yet).
- **Stateless, no recompute flags.** OpenSMOKE++ caches cp/h/s behind
  `*_must_be_recalculated_` flags because its map is a stateful object
  (`SetTemperature`, then several getters). The device functions keep no state:
  a kernel computes what it needs once per state and reuses it (for example
  `g_k/RT` for all species before the reaction loop in M1.4). Caching across
  launches would cost `ns` doubles of global memory traffic per state per
  quantity, and `T` changes on every RHS call anyway.
- **Two layers.** The raw layer takes coefficients (`cp_over_R(a, T)`, ...) and
  also runs on the host. The convenience layer takes `(view, k, terms)`, where
  `TemperatureTerms {T, invT, lnT}` comes from `temperature_terms(T)` once per
  state; each call repeats `nasa_coeffs`. When one species needs several
  properties, select once and use the raw layer.
- **Agreement with OpenSMOKE++:** Horner and explicit powers round differently
  by a few ulp (about 1e-15 relative); the validation target is 1e-10.
  Measured (`test_thermoload`, error relative to max(|value|, 1)): H2 <= 7e-15;
  CRECK <= 3e-13, largest in h/RT and g/RT, where terms of opposite sign
  cancel. Taking the wrong range at `T_mid` (`>=` instead of `>`) gives ~5e-9
  on H2, so the test catches it.

# Kinetics evaluation (M1.4–M1.5)

Kernel `formation_rates` (`src/Kinetics.cu`, declared in `src/Kinetics.cuh`);
device formulas in `src/KineticsDevice.cuh`. Reads `T`, `P`, `Y` of a
`BatchView` and writes `wdot` and `Q` into it, using a `MechanismView` and a
`ThermoView`. Checked by `tests/test_kineticsload.cpp` against OpenSMOKE++.

**Mapping.** Thread-per-state: thread `s` evaluates every reaction for state
`s`. All lanes of a warp are on the same reaction, so table reads are
warp-uniform and branches on the reaction family or `fo_type` never diverge.
Only `plog_k`'s end-of-table tests and `troe_F`'s `Pr <= 1e-32` guard depend on
the state.

**Per-thread memory.** `c`, `g/RT` and `wdot`, each `ns` doubles, in local
memory: `3 × 8 × MaxNs` bytes per thread. `MaxNs` is a template parameter;
instances 32, 64, 128, 256 and 640 are compiled, and the host picks the
smallest `>= ns` (template arguments are fixed at compile time). Mechanisms
with more than 640 species are refused (`std::invalid_argument`). No
per-reaction array: each reaction is finished and scattered into `wdot` before
the next one.

**Reaction loop.** `*_rxn` lists are strictly increasing, so one counter per
family (`itb`, `ifo`, `ipl`) points at the next entry; reaction `r` is in a
family exactly when `*_rxn[counter] == r`. Per reaction:

1. `k = exp(lnA + β lnT − (E/R)/T)` (for falloff: `k0`).
2. Third body: `k *= M`. Falloff: `k = k∞ Pr/(1+Pr) F`, `Pr = k0 M/k∞`,
   F = 1 / Troe / SRI. PLOG: `k` replaced by the interpolated value.
3. `q = k (Π c^ν' − [reversible] Π c^ν'' / Kc)`,
   `1/Kc = exp(Δ(g/RT) − Δn ln(P_atm/RT))`, Δ = products − reactants.
4. `wdot[reactants] −= ν' q`, `wdot[products] += ν'' q`.

Then `Q = −Σ_k wdot_k (h_k/RT) R T`.

**Units and constants.** As OpenSMOKE++: `R = 8314.4621` J/(kmol K),
`P_atm = 101325` Pa; `c` [kmol/m³] from `ρ Y_k / MW_k`; `q`, `wdot`
[kmol/(m³ s)]; `Q` [W/m³], positive when exothermic.

**Validation output.** Optional `q_out` (device, `[nr × ld]`): `q` of reaction
`r` in state `s` at `r*ld + s`. `nullptr` in production.

**Validation.** `test_kineticsload` compares `q` (per reaction family), `wdot`
and `Q` on 1000 randomized states: T 300–3000 K, P 1e-3–1e3 atm, four kinds
of composition (uniform, log-uniform down to 1e-30, half the species zero, one
dominant species). Errors are relative to the gross rates
(`|forward| + |backward|` for `q`, the summed gross contributions for `wdot`
and `Q`), because the net values cancel near equilibrium.

For third-body and falloff reactions the `q` error is also divided by
`cond(M) = (c_tot + Σ|eff−1| c) / |M|`. `M = c_tot + Σ(eff−1) c` cancels when a
species with efficiency 0 dominates the mixture (GRI-Mech's `2H+M<=>H2+M` has
`H2/0/ H2O/0/ CO2/0/`): in nearly pure H2, M is the trace species only, and
one ulp of `c_tot` gives ~1e-5 relative difference in M between any two codes
that use this form (both the kernel and OpenSMOKE++ do). Without the factor,
GRI failed on that reaction in 38 of 1000 states, all of the dominant-species
kind; with it, 8.5e-14.

Measured max errors (GTX 1650 Ti, CUDA 12.6, Release, target 1e-10):

| Mechanism | ns / nr | Lindemann / Troe / PLOG | `q` | `wdot` | `Q` |
|---|---|---|---|---|---|
| H2/CO (`hydrogen`) | 21 / 62 | 1 / 4 / 2 | 6.4e-14 | 6.4e-14 | 4.0e-14 |
| GRI-Mech 3.0 (`gri30`) | 53 / 325 | 3 / 26 / 0 | 1.4e-13 | 1.4e-13 | 2.5e-14 |
| CRECK 2003 C1–C3 HT | 114 / 1 999 | 2 / 38 / 188 | 1.3e-13 | 9.2e-14 | 2.7e-14 |
| CRECK 2003 TOT HT | 368 / 14 462 | 2 / 49 / 306 | 2.6e-13 | 1.8e-13 | 4.2e-14 |
| CRECK 2003 TOT HT LT SOOT NOX | 621 / 27 829 | 3 / 60 / 354 | 1.9e-13 | 1.8e-13 | 2.5e-14 |

Injected bugs (Lindemann skipped, Δg from `c`, PLOG not interpolated, Troe
`T**` term dropped) each fail on H2/CO with errors of 0.2 or more in the
affected family.

# Batch reactor state (M3.1)

Function `batch_rhs` (`src/Reactor.cu`, declared in `src/Reactor.cuh`);
device formulas in `src/ReactorDevice.cuh`. Computes `f(t, y)` of a batch of
constant-pressure reactors, the right-hand side every Phase 3 integrator
calls. Checked by `tests/test_reactor_rhs.cpp` against a CPU reference on
OpenSMOKE++.

**Layout: state-major.** `y` and `dy` are flat device arrays of `n × (ns+1)`
doubles, one state after another:

```
y[s*(ns+1) + k]   = Y_k of state s   (k < ns)
y[s*(ns+1) + ns]  = T of state s     [K]
dy                  same layout: dY_k/dt [1/s], dT/dt [K/s]
P[s], rho[s], cp[s] per state: Pa, kg/m^3, J/(kg K)
```

Exactly `n` states, no padding and no leading dimension: this is the layout
of a CVODE vector, which has no room for padding states. `y` is only read.

Why state-major, for now: it is the host layout the callers already use
(`Y[s*ns + k]`, see "Host interface" above), and one state is contiguous,
which is what a per-state integrator (option C, M3.6) works on. The cost is
coalescing: at a given `k`, neighbouring threads read addresses `ns+1`
doubles apart, where the species-major `BatchView` rows give consecutive
addresses. `device_batch_reactor_rhs` takes the strides as arguments
(`y_stride`, `dy_stride`), so switching to species-major (`y[k*n + s]`,
stride `n`) changes only the kernel's offsets. Decide with a profile of the
integrator, not of the RHS alone.

**Mapping.** Thread-per-state, as `formation_rates`: thread `s` handles state
`s` and returns if `s >= n`. Block size from `block_size_for`
(`src/LaunchConfig.cuh`); launched on the caller's stream (CVODE's, in
M3.3), without synchronizing.

**Physics** (as Basilisk's `gas_batch_nonisothermal_constantpressure`, with
the differences listed in `ReactorDevice.cuh`):

```
T   <- clamp(T,   200 K, 5000 K)
Y_k <- min(Y_k, 1)                 local copy; y itself is not changed
wdot_k, Q = state_formation_rates(T, P, Y)
dY_k/dt = MW_k wdot_k / rho
dT/dt   = Q / (rho cp)
```

`rho` and `cp` are inputs, frozen over the step, or evaluated from the state
(the variable mode, below). Concentrations inside
`state_formation_rates` come from the bounded `Y` (`c_k = c_tot x_k`), which
need not sum to 1. There is no lower bound on `Y_k` (since 2026-11-04): with
signed concentrations a species an integrator leaves slightly below 0 keeps
its consumption terms and decays back towards 0. Clipping at 0, as Basilisk
does, made such a value permanent and stalled CVODE with the direct LU
(`docs/cvode_batch.md`, "Direct sparse LU"). A non-integer reaction order of
a negative concentration gives NaN; no test mechanism has one on the
rate-determining side. A state whose `Y_k` are all `<= 0` has no mixture
(`1/MW_mix = 0`) and gives NaN; it is not guarded.

## Variable rho and cp

The sandbox's reactor with `VARPROP` does not freeze `rho` and `cp`: it
evaluates them from the state at every RHS call (basilisk-sandbox
`src/reactors.h`, `gas_batch_nonisothermal_constantpressure`). That is the
exact constant-pressure reactor; freezing them is a first-order splitting of
it. The variable mode, on the same clamped `T` and bounded `Y` as the rates
(signed, not normalized, as the sandbox with `GAS_RHS_CLIP` 0):

```
1/MW_mix = sum_k Y_k / MW_k
rho      = c_tot MW_mix = P MW_mix / (R T)        consistent with c_k = rho Y_k / MW_k
cp       = sum_k Y_k cp_k(T) / sum_k Y_k           [J/(kg K)], cp_k = R cp_over_R_k / MW_k
```

`cp` is divided by `sum Y_k` because that is what OpenSMOKE++ returns
(`cpMolar_Mixture_From_MoleFractions(x) / MolecularWeight_From_MoleFractions(x)`
with `x` from unnormalized `Y`). The `rho` and `cp` inputs are then unused.

Status (2026-11-30):

- CPU: `reactor_rhs(..., variable)` (`tests/opensmoke_reference.h`, the
  sandbox's own OpenSMOKE++ calls), the FixedMW twin in `tests/fd_jacobian.h`,
  serial CVODE (`CpuIntegrator`), the Rosenbrock twin (`ReactorProblem::
  set_properties`), `make_reference --properties variable`, datasets
  (`properties` header key, `docs/reference.md`), `cusmoke_batchreactor
  --engine twin --properties variable`.
- Device (written at the user's request, 2026-11-30): a trailing `variable`
  flag on `device_batch_reactor_rhs` (`variable_rho_cp`, one more pass over
  the species) and on `warp_reactor_rhs` (`rho` is the setup's `C`, `cp` from
  `warp_variable_cp`, two more lane sums); `batch_rhs` with `rho = cp =
  nullptr`. Option C (`RoswBatchOptions::variable_properties`, both kernels)
  and the C API (`cusmoke_options::variable_properties`) pass it. Option A
  (`cvode_batch`, `WarpBatch`) does not. The Jacobian keeps its formulas
  at the state's own `rho` and `cp` (`variable_rho_cp`, or the `variable`
  flag of `warp_reactor_jacobian`; `docs/jacobian.md`, "Variable rho and
  cp"). Checked by `test_reactor_rhs` (second pass, variable: 5.9e-14 and
  1.1e-13 on H2/CO and GRI, the same as frozen) and the ctests
  `rosw_batch_variable_*` (warp), `rosw_batch_variable_thread_*` and
  `capi_variable_*`. Both kernels take exactly the CPU twin's steps,
  attempts and Jacobians on the four variable-property batches (H2/CO and GRI
  ignition and burning, `test_rosw_batch`, laptop).

**Per-thread memory.** The clamped copy `Yc` adds `8 × MaxNs` bytes of local
memory to the `3 × 8 × MaxNs` of `state_formation_rates`. Same `MaxNs`
instances and same 640-species limit.

**Validation.** `test_reactor_rhs` on 1000 randomized states per mechanism:
P 1e-3–1e3 atm; T below 200 K, above 5000 K, exactly on a bound, or
300–3000 K; the four compositions of `test_kineticsload` plus integrator-like
states (a third of the species negative, down to −1e-3, one above 1, not
renormalized). About 29% of the states have T clamped and 20% have a Y
above 1. The reference uses OpenSMOKE++'s `wdot` and `Q` at the bounded
state (negative `Y` passed through, as the GPU) and the same `MW_k/rho` and `1/(rho cp)` factors; errors are relative
to the gross rates carried through those factors. `dy` is filled with NaN
before the launch, so a state the kernel skips fails.

Measured max errors (GTX 1650 Ti, CUDA 12.6, Release, target 1e-10):

| Mechanism | `dY/dt` | `dT/dt` |
|---|---|---|
| H2/CO (`hydrogen`) | 5.9e-14 | 2.9e-14 |
| GRI-Mech 3.0 (`gri30`) | 1.1e-13 | 5.7e-14 |
| CRECK 2003 C1–C3 HT | 2.4e-13 | 6.0e-14 |
| CRECK 2003 TOT HT | 2.4e-13 | 4.4e-14 |
| CRECK 2003 TOT HT LT SOOT NOX | 2.4e-13 | 1.7e-13 |

Batches of 1, 33 and 4097 states also pass.

# LU factors of option A (M3.5)

`SUNLinSol_cuSmokeLU` (`src/SunLinSolLu.cu`) keeps the factors of
`M = I - gamma J` of every state in one device array `a` of `n × nnz(L+U)`
doubles, **entry-major** since 2026-11-05:

```
a[p*n + s]   = position p (lu order, LuSymbolic) of state s
```

passed to `batch_lu_factor` and `batch_lu_solve` as strides `(a_state,
a_entry) = (1, n)`. The other arrays of the linear solve keep CVODE's
layouts: `M` and CVODE's saved `J` live in a block-diagonal
`SUNMatrix_cuSparse`, state-major (`M[s*nnz(J) + e]`, by construction), and
`b`, `x` are CVODE vectors in the `batch_rhs` layout.

Why entry-major: thread-per-state, the 32 lanes of a warp then read the same
position of 32 neighbouring states, 256 contiguous bytes, instead of 32
sectors 12 KB apart (GRI) whose reuse depended on how many threads share an
SM's L1. Measured with Nsight Compute on `test_lu` (2026-11-05): GRI at
16,000 states, `lu_factor_kernel` 47.3 → 3.6 µs and
`lu_solve_kernel` 0.92 → 0.26 µs per state (GTX 1650 Ti, base clocks).
`tests/lu_eval.cu` (`test_lu`) uses the same strides for `a`.

The Jacobian takes the same route: `cvode_batch`'s `jac` runs
`batch_jacobian` into a scratch array `J_entry[e*n + s]` (`n × nnz(J)`
doubles, allocated with the direct LU) and `entry_to_state_major` copies it
into CVODE's state-major matrix (`J[s*nnz(J) + e]`) through 32 × 32
shared-memory tiles, coalesced on both sides. Since 2026-11-05; GRI at
16,000 states, 25.0 → 3.8 µs per state for the kernel, 0.24 µs for the copy.

# Per-state work of option C (M3.6)

`rosw_batch` (`src/RoswBatch.cu`) has two kernels: warp-per-state (the
default since 2026-11-17, `RoswBatchOptions::warp_per_state`) and
thread-per-state. Both integrate each state over the whole `dt` and leave `y`
in the `batch_rhs` layout, so the host copies it in and out unchanged.

## Thread-per-state

One thread per state. The kernel's work splits by size:

| Array | Size per state | Where | Layout |
|---|---|---|---|
| `y`, `P`, `rho`, `cp` | `ns+1`, 1, 1, 1 | global | the `batch_rhs` layout (`y[s*(ns+1) + k]`, state-major) |
| `J` | `nnz(J)` | global, `n × nnz(J)` doubles | **entry-major**: `J[e*n + s]` |
| `a` (factors of `I - gamma h J`) | `nnz(L+U)` | global, `n × nnz(L+U)` doubles | **entry-major**: `a[p*n + s]` |
| `u` (four stages) | `4(ns+1)` | global, `4n(ns+1)` doubles (since 2026-11-17; local before) | **entry-major**: `u_k[j]` at `(k(ns+1) + j)*n + s` |
| `f0`, `rhs`, `y_new`, `err`, `z` | `ns+1` each | local arrays of the thread, `MaxNs+1` | the compiler's (interleaved by lane) |
| status, steps, rejected, Jacobians | 4 ints | global, `RoswBatchDeviceStats[n]`, written once at the end | array of structs |

`J`, `a` and `u` are entry-major for the reason given in "LU factors of
option A": the lanes of a warp follow the same schedule, so they touch the
same entry at the same time, and entry-major makes that one contiguous
access. `device_batch_reactor_jacobian`, `assemble_lu`, `factor_lu` and
`solve_lu` receive the state's base pointer (`J + s`, `a + s`) and stride
`n`; the right-hand side of each stage's solve is written into its slot of
`u` and solved in place. The kernel reads and writes `y` once per accepted
step.

The other vectors of length `ns+1` are local arrays: CUDA interleaves local
memory by lane, which gives the same coalescing as entry-major without
managing it. `y_new` doubles as the stage vector `Y_i` (it is written as the
step's solution only after the four stages), and `rhs` as the RHS of stages
2–4. `f0` is read-only inside a step: it survives a rejection, as in the CPU
method.

Per-thread footprint, cuobjdump, sm_75, Release (2026-11-17, `u` global):

| `MaxNs` | Registers | Stack frame |
|---|---|---|
| 32 | 136 | 2,352 B |
| 64 | 136 | 4,656 B |
| 128 | 136 | 9,264 B |
| 256 | 136 | 18,480 B |
| 640 | 136 | 46,128 B |

With `u` local (2026-11-13 kernel, plus the Jacobian reuse of
`docs/rosenbrock.md`) the MaxNs=128 instance had 163 registers and 13,408 B.
Moving `u` out made no measurable difference in time (`docs/rosenbrock.md`,
"What did not pay"). The stack frame includes the local arrays of the RHS and
the Jacobian, and the driver reserves it for every thread that can be
resident at once.

## Warp-per-state

One group of G lanes per state (`RoswBatchOptions::lanes_per_state`: 8, 16
or 32, the whole warp; since 2026-11-17, before that always 32), and a
persistent grid: as many groups as fit on the GPU at once
(`cudaOccupancyMaxActiveBlocksPerMultiprocessor` with the dynamic shared
memory, times the SM count), each drawing the next state from a global
counter. Per-group work therefore exists once per resident group, not per
state, and lives where the lanes share it (the table says "warp" for the
group of 32):

| Array | Size per warp | Where | Layout |
|---|---|---|---|
| `y`, `P`, `rho`, `cp` | (of the current state) | global | the `batch_rhs` layout; the lanes read and write `y` of their state contiguously |
| `pinv` (`1/u_ii`) | `ns+1` | shared | dense, by column |
| `c`, `g/RT`, `h/RT`; or `row` (the row being factored); or `z` (the solve's permuted vector) | `3 ns`, one region | shared | `c` at `[k]`, `g` at `[ns + k]`, `h` at `[2 ns + k]`; `row`, `z` dense by column from `[0]` |
| `q` (rates of progress), chunk sums of `wdot` | `nr + nch + 1` | global | contiguous per warp |
| `J` | `nnz(J)` | global | contiguous per warp (stride 1) |
| `a` | `nnz(L+U)` | global | contiguous per warp (stride 1) |
| `f0`, `f`, `Y`, `err`, `u_1..u_4` | `8(ns+1)` | global | contiguous per warp |
| status and counters | 4 ints per state | global, `RoswBatchDeviceStats[n]` | written by lane 0 when the state is done |

Shared memory per group is `8 (4 ns + 1)` bytes (2.8 KB for Solid-gas-88,
19.9 KB for CRECK 621). Since 2026-11-19 one region holds `c`, `g`, `h`, `row`
and `z` in turn: each is dead outside its call (RHS or Jacobian, factor,
solve), and each call ends with `ln.sync()`; only `pinv` lives from the factor
through the stages, across their RHS calls. Before, every buffer had its own
space, `8 (6 ns + 3)` bytes (4.2 KB and 30 KB). A block has
`ROSW_WARPS_PER_BLOCK` warps of `32/G` groups each, fewer warps if the
device's shared memory per block is short (with G = 8, four groups of CRECK
621 need 80 KB: `rosw_batch` refuses it). Since 2026-11-20 a block is one
warp, and `__launch_bounds__(32, ROSW_MIN_BLOCKS_PER_SM)` with 16 blocks caps
the kernel at 128 registers (`docs/profiling.md`, "Option C launch shape on
the A30"). Before, a block was 4 warps with no cap. Before the aliasing, on the GTX 1650 Ti (sm_75,
Release, Nsight Compute, Solid-gas-88), 186 registers per thread allowed 2
blocks of 4 warps per SM and shared memory (16.8 KB per block) 3, so registers
set the occupancy at 25%; the grid was 32 blocks, 128 warps. The read-only tables
the lanes need (`WarpTables`: reaction order and families, stoichiometry by
species, the `J` scatter map, L and U by columns) are built on the host by
`WarpStateTables` (`src/WarpStateTables.cuh`, shared with option A's warp
kernels below), once per `RoswWorkspace` since 2026-11-27 (once per call
before; `rosw_batch` still builds a workspace per call); their use:
`src/WarpStateDevice.cuh`, `docs/rosenbrock.md`, "Warp-per-state".

## Persistent buffers and the C API (M4.3, 2026-11-27)

`rosw_batch_device` takes `y`, `P`, `rho` and `cp` already on the device, in
the `batch_rhs` layout, and keeps every other buffer of the tables above in a
`RoswWorkspace` (`src/RoswBatch.h`): the pattern of `J` (`ptr`, `idx`), the
stats, `J`, `a`, the stages or the per-group `q` and vectors, the queue
counter and the `WarpStateTables`. Buffers only grow, to 25% beyond the call
that outgrew them; their layouts are those of the two kernels above, so the
kernels are unchanged. The C API (`docs/capi.md`) keeps one workspace per
handle, plus its own device `y` and `dy` (`n(ns+1)` each), `P`, `rho`, `cp`
in one array of `3n` (`P` at `[0, n)`, `rho` at `[n, 2n)`, `cp` at `[2n, 3n)`,
offsets from the current `n`), and pinned host copies of `y` and of that
array. Its caller's layout is the device one: cell `i` at `y[i(ns+1)]`, `Y_k`
then `T`, the sandbox's `y0ode`.

# Option A warp-per-state (`WarpBatch`, 2026-11-17)

`WarpBatch` (`src/WarpBatch.cuh`) runs option A's four batch operations
with the device functions of option C's warp kernel, a group of G = 8, 16 or
32 lanes per state; `cvode_batch`'s default since 2026-11-18 (`CvodeDirectLu::lanes`). Every array is
state-major, CVODE's own layout, because the lanes of a group work on one
state: the entries a group touches together are contiguous, which is what
entry-major gave the thread-per-state kernels.

| Array | Size per state | Layout | Thread-per-state equivalent |
|---|---|---|---|
| `y`, `dy`, `b`, `x` | `ns+1` | `batch_rhs` layout, `[s*(ns+1) + i]` | the same |
| `J` (`WarpBatch::jacobian`) | `nnz(J)` | **state-major** `J[s*nnz(J) + e]`, CVODE's block `SUNMatrix_cuSparse` | `batch_jacobian` entry-major, then `entry_to_state_major` |
| `M = I - gamma J` (CVODE's, only with `fused_setup` off) | `nnz(J)` | state-major, as CVODE forms it | the same |
| `a` (factors) | `nnz(L+U)` | **state-major** `a[s*nnz(L+U) + p]` | entry-major `a[p*n + s]` |
| `pinv` (`1/u_ii`) | `ns+1` | state-major `[s*(ns+1) + i]`, written by the factor for the solves | none: the thread solve divides |

With `CvodeDirectLu::fused_setup` (the default since 2026-11-19) CVODE's
matrix holds `J` from one evaluation to the next, and `WarpBatch::lu_setup`
assembles `I - gamma J` into `a` directly (`docs/cvode_batch.md`, "Fused
setup"); no `M` exists.

Scratch: shared memory per group, `c`, `g/RT` (RHS), plus `h/RT`
(Jacobian), `row` and `pinv` (factor), `z` (solve); `q` and the chunk sums
(`nr + nch + 1` doubles) in global memory, contiguous per resident group,
allocated once by the constructor for the largest grid. The grid holds as many
groups as fit at once, or fewer for a small batch; group w takes states w, w +
groups, ... (the work is the same for every state of a call, so no queue).

Timings against the thread-per-state kernels, and the choice of 32 lanes:
`docs/cvode_batch.md`, "Warp-per-state kernels".

