# Rosenbrock-W integrator (M3.6, option C)

Option C integrates every state over `dt` with its own step size and error
norm, using a Rosenbrock-W method on the fixed-pattern sparse LU (M3.5). Why a
W-method, and the literature: `docs/literature-phase3.md`; the guide, ch. 16
§2.7.

The method is written by hand (the user's milestone), first on the CPU, then
as the GPU kernel. This page describes the CPU method and the harness around
it.

| File | What | Whose |
|---|---|---|
| `tests/rosw_problem.h` | `RoswProblem`: the four calls a step may make, with counters | plumbing |
| `tests/rosw_method.h` | `rosw_step`, `rosw_integrate`: the method | **the user's**; workspace, reuse, starting step and `jacobian_age` added at the user's request (2026-11-09) |
| `tests/test_rosw_order.cpp` | ctest `rosw_order`: order of the step on the Kaps problem | plumbing |
| `tests/rosw_reactor.h` | `ReactorProblem`: the batch reactor as a `RoswProblem`, three Jacobians | plumbing |
| `tests/test_rosw_cpu.cpp` | ctest `rosw_cpu_<batch>_<mech>`: the reference batches, step counts against CVODE | plumbing |

While `rosw_step` or `rosw_integrate` returns `NotImplemented`, the tests that
call it exit with 77 and ctest lists them as skipped.

## What a step may call

`RoswProblem` (`tests/rosw_problem.h`) is one state of `y' = f(t, y)`, `n`
components:

| Call | Does | GPU counterpart |
|---|---|---|
| `rhs(t, y, f)` | `f = f(t, y)` | `device_batch_reactor_rhs` |
| `jacobian(t, y, J)` | `J ≈ df/dy`, one value per entry of `pattern()` | `device_batch_reactor_jacobian` |
| `factor(J, g)` | `M = I - g J` by the schedule of `lu()`, no pivoting; `false` on a zero or non-finite pivot | `assemble_lu` + `factor_lu` |
| `solve(b, x)` | `x = M⁻¹ b` with the last factors (`b`, `x` may alias) | `solve_lu` |

Each call is counted in `counters` (`rhs`, `jacobian`, `factor`, `solve`, and
`min_pivot`, the smallest pivot relative to its row over the factorizations).
A step written against these four calls ports to the device call for call.
The reactor is autonomous, so `t` is passed but not used.

`rosw_method.h` fixes only the two signatures the tests call:

- `rosw_step(p, t, y, h, y_new, err)`: one step of size `h`, accepted or not.
  `y_new` is the step's solution, `err` the difference from the embedded
  solution (before any norm). It evaluates and factors `J` itself.
- `rosw_integrate(p, t0, t1, y, options)`: adaptive, in place, ends exactly at
  `t1`. `RoswOptions`: `rtol`, per-component `atol[n]`, optional `h0`,
  `h_min`, `h_max`, `max_steps`. Returns `RoswStats`: status, accepted and
  rejected steps, the last `h`.

Change a signature together with its caller in the two tests.

## The CPU method (`tests/rosw_method.h`)

ROS34PW2 in the transformed form (Hairer and Wanner IV.7), `u_i = Σ_j Γ_ij k_j`:

    (I - hγJ) u_i = hγ f(y + Σ_{k<i} a_ik u_k) + γ Σ_{k<i} c_ik u_k
    y_new = y + Σ m_k u_k,   err = Σ (m_k - m̂_k) u_k

`a = AΓ⁻¹`, `c = diag(1/γ) - Γ⁻¹`, `m = bᵀΓ⁻¹`, `m̂ = b̂ᵀΓ⁻¹`, in
`namespace ros34pw2`. Only the matrix holds `J`, so there are no `J·v` products
and any `J` keeps the order (the W property). Stiffly accurate: `m` is row 4 of
`a` with a 1 for `u_4`.

| Piece | Does |
|---|---|
| `RoswWork` | the buffers of one state (`f0`, `f`, `Y`, `rhs`, `u[4n]`, `J[nnz]`), allocated once per integration: the GPU kernel's per-state scratch |
| `rosw_stages` | the four stages from a given `f0 = f(y)` and factored `I - γhJ`: 3 `rhs`, 4 `solve` |
| `rosw_step` | `rhs` + `jacobian` + `factor` + `rosw_stages`, for the order test |
| `rosw_norm` | weighted RMS, weights `atol_j + rtol max(|y_j|, |y_new_j|)` |
| `rosw_initial_step` | `h0 = 0.01 ‖y‖ / ‖f(y)‖` (Hairer, Nørsett and Wanner I, II.4, first part), at most `t1 - t0` |
| `rosw_integrate` | step-size control: `h · clamp(0.9 E^(-1/3), 0.2, 5)`, no growth after a rejection, `h · 0.25` after a failed `factor` or a non-finite value; the step that reaches `t1` (within 1% of `h`) ends exactly on it |

Per attempt: 1 `factor`, 3 `rhs`, 4 `solve`. Per accepted step: 1 `rhs`
(`f0` at the new `y`) and a `jacobian` every `RoswOptions::jacobian_age`
accepted steps (default 1). A rejection keeps `f0` and `J`, since `y` has not
moved; a `J` from an earlier `y` is re-evaluated, in case it caused the
rejection. `RoswStats::h_last` is the step proposed after the last accepted
one, a first step for the next call on the state.

Measured 2026-11-09 (laptop CPU, Release, 8 threads, `test_rosw_cpu`, default
tolerances, `fixedmw`; per state, median/max):

| Batch | Steps before the starting step (`1e-6 dt`) | Steps | CVODE steps | Steps, `--jacobian-age 3` | `J`, age 1 → 3 → 10 |
|---|---|---|---|---|---|
| cold H2/CO, GRI | 10/10 | 1/1 | 3 | 1/1 | 1 → 1 → 1 |
| ignition H2/CO | 708/1102 | 704/1098 | 517/808 | 737/1119 | 704 → 260 → 110 |
| ignition GRI | 99/901 | 93/895 | 57/565 | 93/960 | 93 → 32 → 26 |
| burning H2/CO | 151/405 | 146/401 | 195/578 | 175/450 | 146 → 76 → 54 |
| burning GRI | 161/851 | 156/846 | 100/598 | 162/910 | 156 → 55 → 48 |

The largest errors are about the same at every age. Reusing `J` trades
Jacobians for steps, rejections and factorizations (burning H2/CO, age 3:
factorizations 149 → 230, RHS 593 → 846). Whether it pays depends on the cost
of a device Jacobian against a factorization and 3 RHS, which the GPU kernel
will measure (M3.7); the default stays a fresh `J` every step.

## Order test (`rosw_order`)

The Kaps problem has the exact solution `y1 = exp(-2t)`, `y2 = exp(-t)` for
every `eps`:

    y1' = -(2 + 1/eps) y1 + y2^2 / eps,   y2' = y1 - y2 - y2^2,   y(0) = (1, 1)

| Part | What | Pass |
|---|---|---|
| 1 | Fixed step, `eps = 1`, `N = 8 .. 256` steps over `[0, 1]`: global error and observed order, for four Jacobians: exact, perturbed (`J + S`, `S` a fixed matrix of the size of `J`'s entries), frozen (`J` at `y(0)` for every step), zero | the two finest orders `>= 2.7` for each `J` |
| 2 | One step from `y(0)`, exact `J`, `h = 0.4 .. 0.006`: true local error and the estimate `err` | slopes `>= 3.7` and `>= 2.7` (order 3, embedded order 2) |
| 3 | Part 1 at `eps = 1e-6` (stiff), exact `J` | none: shows the order reduction, if any |
| 4 | `rosw_integrate` over `[0, 1]`, `eps = 1` and `1e-6`, `rtol 1e-6`, `atol 1e-10` | success, end error `<= 100` tolerance units |

A W-method keeps its order with all four Jacobians of part 1. A classical
Rosenbrock method keeps it only with the exact one; `--exact-only` checks just
that one, for comparison.

## Reactor test (`rosw_cpu_<batch>_<mech>`)

`test_rosw_cpu <kinetics-folder> <reference> [options]` runs `rosw_integrate`
on every state of an M3.2 reference dataset (`docs/reference.md`), OpenMP over
states. It reports:

- the error of the end states against the reference, in tolerance units
  (`print_comparison`, `tests/batch_dataset.h`);
- per state kind, the median and max of accepted steps, rejected steps,
  Jacobians, factorizations and RHS calls;
- with `--cvode 1` (default), serial CVODE (`tests/cpu_integrator.h`, BDF, no
  `Y >= 0` constraint) on the same state and tolerances, and the ratio of
  Rosenbrock-W steps to CVODE steps per state. This is the M3.6 deliverable's
  "per-state step counts close to the CPU's";
- the smallest pivot over every factorization, a check of the LU without
  pivoting on these states;
- failed states with their status.

Default tolerances are option A's (`rtol 1e-7`, `atol_Y 1e-12`,
`atol_T 1e-6 K`), so options A and C compare like for like. `--rtol`,
`--atol-Y` and `--atol-T` change them; Basilisk runs OpenSMOKE at
`rtol ≈ 1.2e-5`, `atol 1e-10`. Other options: `--states N`, `--threads T`,
`--jacobian-age K` (`RoswOptions::jacobian_age`),
`--out FILE` (end states as a dataset, for `compare_batch`; with `--states N`
it holds only those N states, which `compare_batch` will not match against the
full reference), `--verbose 1`.

`--jacobian` picks the `J` the stepper gets (`tests/rosw_reactor.h`). Each is a
central finite difference, `2n` RHS evaluations not counted in `rhs`:

| `--jacobian` | Formulation | Pattern | Use |
|---|---|---|---|
| `fixedmw` (default) | mixture MW held fixed | `jacobian_pattern(Exact)`, minimum degree | what the GPU kernel gets from `batch_jacobian` |
| `dropped` | mixture MW held fixed | `jacobian_pattern(Dropped)`, minimum degree | third-body efficiencies dropped: sparser, less exact |
| `full` | `reactor_rhs` as is | dense, natural order | the exact Jacobian of the RHS |

With a W-method, `fixedmw` and `dropped` should give about the same accuracy
as `full`, at a possibly different step count. The difference measures what
the approximate Jacobian costs.

Timings are printed but are not a speed comparison: the finite-difference
Jacobian dominates.

The ctest limits (`rosw_max_<batch>` in `CMakeLists.txt`) start from option
A's `cvode_max_<batch>`. They are to be tightened once measured: with
per-state step control no state can hide behind a batch norm.

## Running

```bash
cmake --build build -j
./build/test_rosw_order
ctest --test-dir build -R rosw_ --output-on-failure        # needs the reference fixtures
./build/test_rosw_cpu tests/kinetics/gri30/kinetics-compiled build/reference/gri30_ignition.bin \
    --jacobian full --verbose 1
```

`test_rosw_cpu` and its ctests need `-DCUSMOKE_USE_SUNDIALS=ON` (the
reference datasets and the CVODE comparison). `test_rosw_order` needs neither
OpenSMOKE++ nor SUNDIALS.
