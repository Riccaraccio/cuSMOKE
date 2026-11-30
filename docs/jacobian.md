# Batch-reactor Jacobian and its sparse LU (M3.4 plumbing)

The integrators of Phase 3 solve `(I - gamma J) x = b` many times per step,
with `J = df/dy` of the batch-reactor RHS (`batch_rhs`, `docs/layout.md`,
"Batch reactor state"), `y = (Y_1 .. Y_ns, T)`, `n = ns + 1`. This page is the
host side, computed once per mechanism: which entries of `J` can be nonzero,
an ordering that keeps the LU factors sparse, the symbolic factorization and
the elimination schedule a fixed-pattern LU follows (M3.5), then the device
Jacobian (M3.4) in that pattern. The device LU (M3.5) is not here.

| File | Role |
|---|---|
| `src/JacobianPattern.h`, `.cpp` | `jacobian_pattern`, `minimum_degree_order`, `symbolic_lu` (`LuSymbolic`). CUDA-free, in `cusmoke` |
| `tests/lu_reference.h` | CPU LU by the schedule (`assemble_newton`, `lu_factor_reference`, `lu_solve_reference`): the reference for M3.5 |
| `tests/test_jacobian_pattern.cpp` | ctest `jacobian_pattern`: hand-written mechanism, random matrices against dense LU. No OpenSMOKE++, no GPU |
| `tests/fd_jacobian.h` | Finite-difference Jacobian of the CPU RHS (`Full`, `FixedMW`), the dependence probe, the noise estimate |
| `tests/test_jacobian_fd.cpp` | ctest `jacobian_fd_<mech>`: pattern against the RHS, fill and FLOPs, LU without pivoting against Eigen |
| `tests/check_lu_fill.py` | The same fill and FLOPs from SciPy's SuperLU (by hand, after `test_jacobian_fd --mtx DIR`) |
| `src/JacobianDevice.cuh`, `src/Jacobian.{cuh,cu}` | `batch_jacobian`: the analytic FixedMW Jacobian of every state on the device, in the pattern, thread-per-state |
| `src/LuScheduleView.{cuh,cu}` | `LuSchedule`: `LuSymbolic` validated and uploaded once, `LuScheduleView` for kernels (M3.5 plumbing) |
| `src/LUFactorDevice.cuh` | `assemble_lu`, `factor_lu`, `solve_lu`: the LU of one state on the device, through strides (M3.5, written as plumbing at the user's request) |
| `src/LUFactor.{cuh,cu}` | `batch_lu_setup` (assemble + factor, pivot flag per state), `batch_lu_factor` (from an assembled `M`, CVODE's path) and `batch_lu_solve`, thread-per-state |
| `tests/test_lu.cpp`, `lu_eval.{h,cu}` | ctest `lu_<mech>`: the device LU against `lu_reference.h` and a dense solve. `lu_check_<mech>`: the check of the check |
| `tests/test_jacobian.cpp`, `jacobian_eval.{h,cu}` | ctest `jacobian_<mech>`: the device Jacobian against finite differences, in both layouts |

## Formulation

`batch_rhs` computes concentrations from the normalized mass fractions,

```
c_k = (P / R T) x_k = rho Y_k / MW_k,    rho = P MW_mix / (R T),    1/MW_mix = sum_j Y_j / MW_j
```

so `c_tot = sum_k c_k = P / (R T)` does not depend on `Y`, but each `c_k`
depends on every `Y_m` through `MW_mix`:

```
dc_k/dY_m = (rho / MW_m) delta_km  -  c_k MW_mix / MW_m        i.e.  dc/dY = D - c v^T
```

with `D = diag(rho / MW_m)` and `v_m = MW_mix / MW_m`. With `J_c` the
Jacobian of `f` with respect to the concentrations (at constant `T` and
`c_tot`), the species block of the exact Jacobian is

```
J_YY = J_c D  -  (J_c c) v^T
```

a sparse matrix plus a dense rank-one term. Everything on this page uses the
sparse part, `J_c D`: the **FixedMW** Jacobian, the Jacobian of `f` with
`MW_mix` held at its current value. Its `T` column and `T` row are exact
(`rho` and `cp` are frozen inputs of `batch_rhs`; at fixed `MW_mix`,
`dc_k/dT = -c_k / T` as in the full RHS).

The choice is yours (M3.4), and changes the values, not the pattern:

- **Drop the rank-one term** (`J ≈ J_c D`). An approximate Jacobian costs
  Newton iterations in CVODE and nothing in accuracy for a Rosenbrock-W
  method (M3.6), which is built for one.
- **Keep it** through Sherman–Morrison: `I - gamma J_c D` is factored as
  here, and the rank-one correction costs one more triangular solve per
  factorization and a dot product per solve.
- **Integrate in concentrations** instead of mass fractions. Then `J_c` is
  the Jacobian and there is no rank-one term, but the integrator state is no
  longer the `batch_rhs` layout.

Third body and falloff: since `c_tot` is fixed, `dM/dc_m = eff_m - 1`, which
is exactly the stored `(eff - 1)`. If the kernel instead treats
`c_tot = sum c` as a variable (`dM/dc_m = eff_m`), the exact Jacobian is the
same (the extra `c_tot` terms cancel through `dc/dY`), but the FixedMW
approximation is not, and `test_jacobian` will report it. `test_jacobian`
expects `eff - 1`.

## Variable rho and cp

With `rho` and `cp` evaluated from the state at every call (the sandbox's
`VARPROP`, `docs/layout.md`, "Variable rho and cp"), FixedMW also holds
`MW_mix` in `rho = P MW_mix / (R T)`, so `1/rho` moves with `T` only, and
`cp = sum_k Y_k cp_k / sum_k Y_k` with `T` and `Y`. On top of the frozen
FixedMW Jacobian above, with `f_T = (Q + Q_rad) / (rho cp)`:

```
d f_k / dT   +=  f_k / T                                    species rows, T column
d f_T / dT   +=  f_T (1/T - cp' / cp),   cp' = sum_k Y_k dcp_k/dT / sum_k Y_k
d f_T / dY_m +=  -f_T (cp_m - cp) / (cp sum_k Y_k)          T row, every species
```

The third line reaches every species, including those in no reaction (the T
row of `jacobian_pattern` has only species that are in some row), so an exact
variable-property J needs a dense T row; within the present pattern those
entries would be dropped. The terms through `MW_mix` (the sandbox's
`f_i MW/MW_j` and `f_T MW/MW_j`) are rank one and dropped with the rest of
FixedMW's.

**Whether a kernel needs them.** Option C is a W-method: an approximate J
costs steps, not accuracy. `test_rosw_cpu --frozen-jacobian 1` gives the CPU
twin the J of the frozen formulas evaluated at the state's own `rho` and `cp`
(what a device kernel gets that only adds `rho` and `cp` to the RHS and
calls its present Jacobian with them), against the finite-difference J of
the variable-property RHS. On the variable-property reference batches (200
states, rtol 1e-7, Jacobian age 1, laptop, 2026-11-30):

| Batch | steps median/max, frozen physics | variable, exact J | variable, frozen-formula J | largest error (units), the three |
|---|---|---|---|---|
| H2/CO ignition | 704 / 1098 | 767 / 1123 | 767 / 1123 | 670, 721, 721 |
| H2/CO burning | 146 / 401 | 147 / 427 | 148 / 431 | 2.3, 2.0, 2.1 |
| GRI ignition | 93 / 895 | 102 / 954 | 101 / 952 | 55, 112, 92 |
| GRI burning | 156 / 846 | 182 / 888 | 181 / 887 | 27, 46, 40 |

The frozen-formula J costs nothing (steps within 1%). The extra steps of the
variable physics (up to 17%, GRI burning) come from the problem, not the J:
serial CVODE also takes 3-13% more steps on the variable-property reference
than on the frozen one from the same states (median, `compare_batch`), whose
trajectories end hotter (`docs/reference.md`, "Variable rho and cp"). So for
option C the device Jacobian can stay as it is; option A (CVODE's Newton) is
not measured.

## Pattern

`jacobian_pattern(MechanismTables, ThirdBody)`, CSR, rows `f_k`, columns
`y_m`, the diagonal always present:

- species row `k`, species column `m`: some reaction with a nonzero net
  coefficient of `k` whose rate depends on `m`, meaning a reactant, a
  product if the reaction is reversible, or (with `ThirdBody::Exact`) a
  species with efficiency `!= 1` in its third-body or falloff list. A species
  on both sides with the same coefficient (`H+O2+AR<=>HO2+AR`) is not
  changed by that reaction, so it gets no row entries from it.
- species row `k`, `T` column: `k` has a net coefficient in some reaction.
- `T` row: the union of the species rows (`Q = -sum h_k wdot_k`).

`test_jacobian_fd` checks the pattern against the RHS itself.
`dependence_probe` moves each `y_m` by a large step (`Y_m += max(0.5 Y_m,
1e-3)`, `T += 10 K`) and compares every `f_k` with the base value. Outside
the pattern, no change may exceed `1e-12` of `f_k`'s gross scale (the gross
rates, as in `test_reactor_rhs`). On every mechanism the largest change
outside the pattern is at most `9.4e-17` of its scale: that is roundoff of
species with zero net coefficient, never a real dependence. Inside the
pattern the probe sees 59–79% of the entries at these states (`--states 4`).
The rest are possible but absent there, for example the co-reactant
dependence of a reaction whose reactant has `Y = 0`.

A finite-difference Jacobian alone is not enough for this check. With a small
step it rounds weak dependences to exactly 0, and for species with zero net
coefficient it turns roundoff into nonzero entries outside the pattern (up to
`1e-12` of the row on CRECK 368).

## Ordering and symbolic factorization

`minimum_degree_order` is exact minimum degree on `A + A^T` (elimination
game on a dense adjacency matrix, ties broken by the lowest index).
`symbolic_lu(A, perm)` factors `B = P A P^T`
without pivoting. Row `i` of `L + U` is row `i` of `B` plus, for every
`k < i` in it (in increasing order, since each merge can add more), the `U`
part of row `k`. That is exact for unsymmetric `B`, and has 6% (GRI) to 18%
(CRECK 368) fewer nonzeros than the symmetric `B + B^T` structure.

### Measured (2026-10-30, `test_jacobian_fd`)

`nnz` of `J` with third body exact, of `L + U` (unit diagonal of `L` not
stored), and FLOPs per factorization and per solve (`LuSymbolic`):

| Mechanism | n | nnz(J) | density | nnz(J), third body dropped | nnz(L+U) natural | nnz(L+U) min degree | factor FLOPs natural | factor FLOPs min degree | solve FLOPs |
|---|---|---|---|---|---|---|---|---|---|
| H2/CO | 22 | 277 | 57.2% | 246 | 353 | 281 | 3,411 | 2,107 | 540 |
| GRI 3.0 | 54 | 1,371 | 47.0% | 1,237 | 2,853 | 1,543 | 99,572 | 25,321 | 3,032 |
| CRECK 114 | 115 | 5,135 | 38.8% | 5,057 | 12,203 | 5,504 | 870,956 | 181,130 | 10,893 |
| CRECK 368 | 369 | 32,453 | 23.8% | 32,347 | 130,662 | 37,286 | 31,043,228 | 2,524,505 | 74,203 |
| CRECK 621 | 622 | 58,350 | 15.1% | 58,246 | 371,892 | 70,887 | 148,273,265 | 6,498,914 | 141,152 |

With minimum degree, `nnz(L+U)` is 1.01–1.21× `nnz(J)`, and the
factorization costs 1.6× (H2/CO) to 23× (CRECK 621) less than in the
natural order. Dropping the third body saves 11% of `nnz(J)` on
H2/CO and under 10% elsewhere (0.2% on CRECK 621). The largest third-body-only
entry is 6e-4 (H2/CO, CRECK) to 8e-3 (GRI) of the largest species entry of
its row, at the test states.

Against SuperLU (`tests/check_lu_fill.py`, SciPy 1.11.4, diagonal pivots only,
random values on the pattern), `nnz(L+U)` / factor FLOPs:

| Mechanism | ours | SuperLU on our order | MMD_AT_PLUS_A | COLAMD | ours, structure of B + B^T |
|---|---|---|---|---|---|
| H2/CO | 281 / 2,107 | 281 / 2,107 | 280 / 2,080 | 287 / 2,248 | 308 / 2,701 |
| GRI 3.0 | 1,543 / 25,321 | 1,543 / 25,321 | 1,543 / 25,320 | 1,949 / 43,612 | 1,640 / 28,643 |
| CRECK 114 | 5,504 / 181,130 | 5,504 / 181,130 | 5,475 / 178,626 | 8,681 / 451,338 | 5,873 / 208,249 |
| CRECK 368 | 37,286 / 2,524,505 | 37,286 / 2,524,505 | 36,826 / 2,427,396 | 53,665 / 5,334,051 | 45,203 / 3,732,011 |
| CRECK 621 | 70,887 / 6,498,914 | 70,887 / 6,498,914 | 70,859 / 6,490,816 | 126,011 / 22,284,974 | 83,488 / 8,690,271 |

SuperLU on our order reproduces our counts exactly. Our minimum degree is
within 1.3% of SuperLU's MMD in `nnz` (4% in FLOPs, CRECK 368), and COLAMD,
SuperLU's default, is much worse here.

## Elimination schedule

`LuSymbolic` (comment in `JacobianPattern.h`): values `a[]` in `lu` order,
row by row (IKJ, Doolittle), each `(i, k)` with `k < i` divided by the pivot
`a[diag[k]]`, then `a[upd_dst[u]] -= a[p] * a[diag[k] + 1 + (u - upd_ptr[p])]`
over the `U` part of row `k`. `from_a` scatters the entries of `J` (pattern
order) to their positions in `lu`; `assemble_newton` builds `I - gamma J`
with it. Solves run in permuted indices: `b'_i = b[perm[i]]`, then
`x[perm[i]] = x'_i`. `lu_reference.h` is this loop on the CPU, and what
M3.5's device LU is checked against.

`upd_dst` has `(factor FLOPs - divisions) / 2` entries: 3.2 million ints for
CRECK 621, 13 MB, shared by all states (read-only data, guide ch. 7).

### Pivots

No pivoting means the pivots must stay safe. `test_jacobian_fd` factors
`I - gamma J_fd` for `gamma` = 1e-8, 1e-6 and 1e-4 s at 4 random physical
states per mechanism and compares the solve with Eigen's partial-pivoting LU.
Worst relative residual `|Mx - b| / (|M| |x|)`: `6.6e-18` (CRECK 621). The
smallest pivot relative to the largest entry of its row is small, 2.5e-11
(CRECK 368) to 2.0e-9 (GRI), because stiff rows have off-diagonal entries far
above 1. The residuals show it does no harm at these states. M3.5 should
repeat the check on the test batches (`--dataset`) and at the `gamma` the
integrators actually use.

## Checking the device Jacobian (`test_jacobian`)

`test_jacobian <kinetics-folder> [--states N] [--dataset FILE] [--tol X]`
compares the device Jacobian, entry by entry in the `ThirdBody::Exact`
pattern, with the FixedMW finite-difference Jacobian at `N` random physical
states, or at the initial states of a reference dataset (`build/reference/`).
Entry `(k, m)` passes when

```
|J - J_fd| <= tol |J_fd| + 100 noise_km + 1e-18 max|J_fd|
```

with `tol` 1e-6, and `noise_km = eps (scale_k + max |f_k(stencil) - f_k(y0)|)
/ h_m` what the differences cannot resolve: the roundoff of `f_k`, from its
gross scale and from its change over the stencil (for species absent at
`y0`), divided by the step. The last term covers species with zero net
coefficient that have no gross scale in the tables (AR in GRI), whose
`f_k` OpenSMOKE++ still moves by roundoff.

Check of the check: the FD Jacobian at `T (1 + 1e-10)` passes as the
"device" Jacobian at every state of the 8 H2/CO and GRI datasets and at
random states of H2/CO, GRI, CRECK 114 and 368, worst 0.10 of the bound. At
`T (1 + 1e-8)` it fails on the ignition and burning batches of both
mechanisms and at the random states of H2/CO, GRI and CRECK 114. It passes
on the cold and mixed batches and on CRECK 368, where the Jacobian depends
less on `T`. The finite differences
use central differences, or the second-order forward formula where `Y_m - h
< 0`, with `h = eps^(1/3) max(|y_m|, 1e-6)` (1 K for `T`). The rates are
polynomials of degree at most 2 in each `c_m`, where both formulas are
exact, so the step floor 1e-6 lowers the roundoff without adding truncation.
Write the forward formula as differences, `(4 (f1 - f0) - (f2 - f0)) / 2h`:
`-3 f0 + 4 f1 - f2` is not zero when `f` does not change, because `3 f0`
rounds, and gave entries of 1e5 where the true value is 0.

`jacobian_eval.cu` runs `batch_jacobian` twice, state-major `J[s*nnz + e]`
(what the test compares) and entry-major `J[e*n + s]`, and requires the two
to agree bit for bit.

Measured (2026-10-30, GTX 1650 Ti Max-Q, Release), worst `|J - J_fd|` in
units of the bound:

| States | tol 1e-6 | tol 1e-8 |
|---|---|---|
| 16 random, H2/CO | 0.043 | 0.49 |
| 16 random, GRI 3.0 | 0.058 | 0.10 |
| 16 random, CRECK 114 | 0.12 | 0.13 |
| 16 random, CRECK 368 | 0.10 | 0.22 |
| 16 random, CRECK 621 | 0.13 | 2.0 (2 entries over) |
| 200 per batch, H2/CO and GRI datasets (8) | 0.0013–0.059 | |

No NaN, no entry missed. At `tol` 1e-8 the bound is close to what the
differences resolve, and CRECK 621 reaches it on two diagonal entries.

## Device Jacobian (`batch_jacobian`)

`batch_jacobian` (`src/Jacobian.cuh`) computes `J` for every state of a
`batch_rhs` vector, one thread per state, into any pattern from
`jacobian_pattern`. Entry `e` of state `s` goes to
`J[s*state_stride + e*entry_stride]`, so the layout is the caller's: `(nnz,
1)` state-major, `(1, n)` entry-major. The layout the LU reads is decided in
M3.5. Formulas, per reaction, in `src/JacobianDevice.cuh`:

- **Formulation:** FixedMW, the rank-one term through `MW_mix` dropped
  ("Formulation" above). `dM/dc_m = eff_m - 1`.
- **Species columns:** `dq/dc_m` from mass action (forward, and reverse
  through `1/Kc`), plus `dk/dM (eff_m - 1) (fwd - rev)` for third body and
  falloff. Each is scattered as `nu_kr dq/dc_m` into rows with a nonzero net
  coefficient (a species on both sides with the same coefficient is skipped,
  as in the pattern), found by binary search in the row. Entries absent from
  the pattern are skipped, so `jacobian_pattern(Dropped)` gives the Jacobian
  without the third-body columns (not covered by a test).
- **T column at fixed Y:** `dk/dT (fwd - rev) - k rev dln(1/Kc)/dT - (k (n' fwd
  - n'' rev) + dk/dM M (fwd - rev)) / T`. The last term is every
  concentration scaling as `1/T` (Euler's theorem on the mass-action
  products: `sum_m c_m dfwd/dc_m = n' fwd`), and `dln(1/Kc)/dT = (dn -
  dh/RT) / T`.
- **Rate constants:** Arrhenius `dln k/dT = (beta + (E/R)/T) / T`. Falloff:
  `dln k/dln Pr = 1/(1 + Pr) + dln F/dln Pr`, and `dk/dM = k0 F / (1 + Pr)
  dln k/dln Pr` (no division by `M`). Troe and SRI derivatives follow the
  branches of `troe_F` and `sri_F`. PLOG: the `ln P` interpolation of the
  levels' `dln k/dT`.
- **Last pass:** the species rows go from concentrations to `y` (`C / MW_m`
  per column, `MW_k / rho` per row). The T row is `-sum_k H_k J(k, m) /
  (MW_k / rho) / (rho cp)`, built with one forward walk of the T row per
  species row, plus `-sum_k R cp_k wdot_k / (rho cp)` on the diagonal.
- **Bounds:** `J` is the derivative of the RHS as evaluated: the rates at
  the bounded state, and a zero column for every `y_m` outside its bound
  (`Y_m > 1`, `T` outside [200, 5000] K), where the RHS uses the bound and
  does not depend on `y_m`. `Y_m` has no lower bound (signed
  concentrations), so a negative species keeps its column. History: the RHS
  first clipped `Y` at 0 and the Jacobian kept the unclipped derivative
  there, which stalled CVODE's Newton iteration on H2/CO ignition and
  burning (`M_kk = 1 + gamma |J_kk|` instead of 1); zeroing those columns
  fixed the stall but made negative values permanent, which is why the
  lower bound was removed (`docs/cvode_batch.md`, "Direct sparse LU").
  `test_jacobian`'s states are inside the bounds, so it does not see the
  difference.

Exercised by the test mechanisms: third body, Lindemann and Troe falloff,
and PLOG with one Arrhenius set per level. SRI and PLOG levels with
several sets are written but not tested. A reaction order below 1 makes
`d(c^nu)/dc` infinite at `c = 0`. The adapter rejects FORD/RORD, and the
CRECK mechanisms have fractional coefficients only in the products of
irreversible reactions.

Cost per state: four `[ns]` arrays in local memory (`c`, `g/RT`, `h/RT`,
`wdot`, 20 KB at 640 species), and global read-modify-writes into `J` with
a binary search per scattered entry. A precomputed (reaction, column) to
position map would remove the searches. Not profiled yet.

## Checking the device LU (`test_lu`, M3.5)

`LuSchedule` (`src/LuScheduleView.cuh`) uploads a `LuSymbolic` into one
device allocation (13.7 MB for CRECK 621, mostly `upd_dst`), after checking
it: `perm` and `iperm` inverse, `diag` on the diagonal, columns increasing,
and every lower entry `(i, k)` with exactly `ptr[k+1] - diag[k] - 1` updates,
which is what `diag[k] + 1 + (u - upd_ptr[p])` relies on. `B = P A P^T`
maps the diagonal of `A` to the diagonal of `B`, so assembling `I - gamma J`
needs only `from_a` and `diag`.

`test_lu <kinetics-folder> [--states N] [--dataset FILE] [--tol X]
[--check-the-check]` computes `J` with `batch_jacobian`, then the device LU
(`batch_lu_setup`, `batch_lu_solve`) for `gamma` = 1e-8, 1e-6,
1e-4 s and a random `b` per state. The device layouts of `J` and of the LU
values are two pairs of strides at the top of `eval_lu`; the downloads
reorder to the host layout. The test fails on a NaN, a state whose pivots `batch_lu_setup` flags, or a
relative residual
`|M x - b| / (|M| |x|)` (infinity norms, dense `M`) above `tol` = 1e-12. It
reports, without failing on them, the factors and `x` against
`lu_reference.h` and the smallest pivot relative to its row.

Check of the check (2026-10-30, `--check-the-check`, CPU variants in place
of the device): the schedule with fused multiply-adds, which is what nvcc
emits for `a -= l*u`, gives residuals of at most 1e-18 on all five
mechanisms (8 random states). It also gives factors that differ from the
unfused CPU LU by up to 1.9e-9 of their row (CRECK 621, `gamma` 1e-4),
which is why the factors are not a pass criterion. Skipping the last
update of each row gives residuals of 8e-11 (CRECK 621) to 3e-6 (H2/CO), and
fails. ctest runs this as `lu_check_<mech>`.

Pivots on the test batches (the check asked for in "Pivots"): on the 8 H2/CO
and GRI datasets, 200 states each, the smallest pivot relative to its row is
2.2e-11 (GRI cold, `gamma` 1e-4) and the largest FMA-variant residual is
1.9e-17 (GRI burning, `gamma` 1e-8). No pivoting is safe on these states.
The `gamma` CVODE uses is not measured yet.

### Device LU (`src/LUFactorDevice.cuh`, `src/LUFactor.cuh`)

`assemble_lu`, `factor_lu` and `solve_lu` are the three steps for one state,
the arithmetic of `lu_reference.h`, with every array addressed through a
stride: the kernel that calls them chooses the thread mapping and the layout.
`factor_lu` returns false on a zero or non-finite pivot (no pivoting: the
integrator rejects the step). `solve_lu` takes a work vector of `n` doubles
for the permuted solution, and `x` may alias `b`.

`batch_lu_setup` and `batch_lu_solve` (`src/LUFactor.cuh`) run them one
thread per state: setup assembles and factors and writes a pivot flag per
state, solve keeps the permuted vector in a per-thread array (`MaxN` up to
641) and reads `b` and writes `x` in the `batch_rhs` layout. A per-state
integrator calls the device functions inside its own kernel instead.

Checked (2026-11-04, GTX 1650 Ti Max-Q, Release): all five mechanisms (8
random states) and the eight H2/CO and GRI datasets (200 states) pass
`test_lu`, state-major, and the device functions also in entry-major. The
residuals are those of the CPU FMA variant of `--check-the-check`, digit for
digit (at most 1.9e-17), as expected from nvcc contracting `a -= l*u` into an
FMA. No pivot is flagged on these states. Since 2026-11-05 `test_lu` and
`SunLinSolLu.cu` keep the factors entry-major (`docs/layout.md`, "LU factors
of option A"); J and M stay state-major.
