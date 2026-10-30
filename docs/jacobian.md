# Batch-reactor Jacobian and its sparse LU (M3.4 plumbing)

The integrators of Phase 3 solve `(I - gamma J) x = b` many times per step,
with `J = df/dy` of the batch-reactor RHS (`batch_rhs`, `docs/layout.md`,
"Batch reactor state"), `y = (Y_1 .. Y_ns, T)`, `n = ns + 1`. This page is the
host side, computed once per mechanism: which entries of `J` can be nonzero,
an ordering that keeps the LU factors sparse, the symbolic factorization and
the elimination schedule a fixed-pattern LU follows (M3.5). The device
Jacobian (M3.4) and the device LU (M3.5) are not here.

| File | Role |
|---|---|
| `src/JacobianPattern.h`, `.cpp` | `jacobian_pattern`, `minimum_degree_order`, `symbolic_lu` (`LuSymbolic`). CUDA-free, in `cusmoke` |
| `tests/lu_reference.h` | CPU LU by the schedule (`assemble_newton`, `lu_factor_reference`, `lu_solve_reference`): the reference for M3.5 |
| `tests/test_jacobian_pattern.cpp` | ctest `jacobian_pattern`: hand-written mechanism, random matrices against dense LU. No OpenSMOKE++, no GPU |
| `tests/fd_jacobian.h` | Finite-difference Jacobian of the CPU RHS (`Full`, `FixedMW`), the dependence probe, the noise estimate |
| `tests/test_jacobian_fd.cpp` | ctest `jacobian_fd_<mech>`: pattern against the RHS, fill and FLOPs, LU without pivoting against Eigen |
| `tests/check_lu_fill.py` | The same fill and FLOPs from SciPy's SuperLU (by hand, after `test_jacobian_fd --mtx DIR`) |
| `tests/test_jacobian.cpp`, `jacobian_eval.{h,cu}` | ctest `jacobian_<mech>`, `DISABLED`: the device Jacobian against finite differences. `jacobian_eval.cu` is the skeleton to finish |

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

`jacobian_eval.cu` uploads the states and the pattern and downloads
`J[s*nnz + e]`; the launch of your kernel is its TODO. The host layout is
state-major. On the device, entry-major `J[e*n + s]` coalesces for
thread-per-state the way the species-major `BatchView` rows do
(`docs/layout.md`), and state-major keeps one state contiguous for
warp-per-state. Decide with the M3.5 LU, which reads the same array.
When the kernel is in, remove `DISABLED` from the `jacobian_<mech>` tests in
`CMakeLists.txt`.
