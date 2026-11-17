# Rosenbrock-W integrator (M3.6, option C)

Option C integrates every state over `dt` with its own step size and error
norm, using a Rosenbrock-W method on the fixed-pattern sparse LU (M3.5). Why a
W-method, and the literature: `docs/literature-phase3.md`; the guide, ch. 16
§2.7.

The method is written by hand (the user's milestone), first on the CPU, then
as the GPU kernel. This page describes the CPU method, the harness around it
and the test waiting for the GPU kernel.

| File | What | Whose |
|---|---|---|
| `tests/rosw_problem.h` | `RoswProblem`: the four calls a step may make, with counters | plumbing |
| `tests/rosw_method.h` | `rosw_step`, `rosw_integrate`: the method | **the user's**; workspace, reuse, starting step and `jacobian_age` added at the user's request (2026-11-09) |
| `tests/test_rosw_order.cpp` | ctest `rosw_order`: order of the step on the Kaps problem | plumbing |
| `tests/rosw_reactor.h` | `ReactorProblem`: the batch reactor as a `RoswProblem`, three Jacobians | plumbing |
| `tests/rosw_twin.h` | `RoswTwin`: the CPU method over a whole dataset, OpenMP over states | plumbing |
| `tests/test_rosw_cpu.cpp` | ctest `rosw_cpu_<batch>_<mech>`: the reference batches, step counts against CVODE | plumbing |
| `src/RoswBatch.h` | `rosw_batch`: the signature of the GPU integrator, per-state status and counters | plumbing |
| `src/RoswBatch.cu` | the kernel and its launch, thread-per-state | **the user's** (2026-11-13); host allocation and copies finished at the user's request |
| `tests/test_rosw_batch.cpp` | ctest `rosw_batch_<batch>_<mech>`: the GPU integrator against the reference and the CPU method, state by state | plumbing |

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

The ctest limits (`rosw_max_<batch>` in `CMakeLists.txt`) are 10 times the
largest error measured on the ctest batches (200 states, 2026-11-10, default
tolerances, `fixedmw`), and the tolerance itself on the cold ones:

| Batch | Largest error, H2/CO | GRI 3.0 | Option A, H2/CO | GRI 3.0 | `rosw_max` | `cvode_max` |
|---|---|---|---|---|---|---|
| cold | 8.6e-3 | 2.2e-4 | 1.4e-2 | 1.7e-3 | 1 | 100 |
| ignition | 6.7e2 | 55 | 1.5e2 | 1.7e2 | 7e3 | 6e5 |
| burning | 2.3 | 27 | 12 | 64 | 3e2 | 3e3 |
| mixed | 63 | 1.8 | 6.0e2 | 9.4e2 | 7e2 | 6e4 |

In tolerance units against the M3.2 reference; option A is `test_cvode_batch`
on the same datasets the same day (GTX 1650 Ti, Release). On the mixed
batches, where one CVODE gives every state the steps of the stiffest, the
per-state method is 10 and 500 times closer to the reference. Near ignition
both are far above 1: there the global error of any integrator is
(`docs/reference.md`, "How accurate an integrator can be").

## GPU test (`rosw_batch_<batch>_<mech>`)

`rosw_batch` (`src/RoswBatch.h`) is the GPU counterpart of `rosw_integrate`
for a whole batch: host arrays in the `batch_rhs` layout in and out, as
`cvode_batch`, and per state a status and three counters (accepted steps,
rejected attempts, Jacobian evaluations). The header fixes only what the test
calls; how the kernel stores its per-state work, maps threads to states and
handles states that finish early is the user's design (the layout:
`docs/layout.md`, "Per-state work of option C"). A `rosw_batch` that reports
`rosw_not_implemented` makes the test exit with 77 (ctest: skipped).

`test_rosw_batch <kinetics-folder> <reference> [options]` integrates a
reference dataset with `rosw_batch` and checks three things:

1. no state failed (the failed ones are listed with their status);
2. the end states against the reference, in tolerance units, within `--max`
   (`rosw_max_<batch>` in ctest, as for the CPU method);
3. the work against the CPU twin: `RoswTwin` (`tests/rosw_twin.h`) integrates
   the same states with `rosw_integrate` at the same tolerances and
   `--jacobian-age`, on the `fixedmw` Jacobian. The batch's accepted steps
   and its attempts (accepted + rejected) must each be within `--work-tol`
   (default 2%) of the twin's. Per state kind it prints the median and
   maximum of steps, rejections and Jacobians for both, the number of states
   that took exactly the twin's steps, and the state that differs most.

The third check is the one that catches a wrong kernel. A W-method converges
with any Jacobian, so a kernel with a wrong or stale `J` still reaches the
reference accuracy: it only takes more steps.

`--check-the-check` validates the test without the GPU, as `lu_check_<mech>`
does for the LU: two CPU stand-ins take the device's place, and the first
must pass, the second fail (ctest `rosw_batch_check_<batch>_hydrogen`, on the
ignition and burning batches, 50 states).

| Stand-in | What it is | Measured against the twin (200 states, 2026-11-10) |
|---|---|---|
| perturbed `J` | the twin with every entry of `J` multiplied by `1 + 1e-6 u`, `u` random in [-1, 1] (`--noise`): a correct kernel, whose analytic `J` differs from the twin's difference quotient | H2/CO ignition and GRI mixed: every state takes the twin's steps. H2/CO burning: 199 of 200, 30,832 steps against 30,833 |
| stale `J` | the twin with a `J` re-evaluated only after a rejection: a kernel that forgets to refresh it | steps +1181% (H2/CO ignition), +345% (H2/CO burning), +8% and attempts +24% (GRI mixed); largest error 6.7e2, 3.1 and 3.3, inside every limit |

With `--noise 1e-3` the perturbed stand-in stays within 0.05% of the twin's
steps on these three batches; with `--noise 1e-1` it takes 1.9 to 4.7 times
the steps and fails. The 2% of `--work-tol` sits between the two groups.
Expect the device to differ from the twin by a step on a few states: its
`exp`, `log` and `pow` are not the CPU's to the last bit, and an error norm
that lands on the other side of 1 changes one decision.

Other options: `--rtol`, `--atol-Y`, `--atol-T`, `--states N`, `--threads T`
(the twin's), `--twin 0` (skip the third check), `--out FILE`, `--verbose 1`
(one line per state, device and twin side by side).

### First results (2026-11-13)

The thread-per-state kernel (`src/RoswBatch.cu`) passes on the eight H2/CO
and GRI batches, 200 states each, at rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K,
jacobian age 1. On every batch every state takes exactly the twin's accepted
steps, rejections and Jacobians (totals +0.00%); the device's `exp`, `log`
and `pow` did not move a single decision. Wall time includes the transfers
(GTX 1650 Ti Max-Q, Release, one run):

| Batch | Mech | Largest error (tol. units) | Limit | Accepted steps | Wall |
|---|---|---|---|---|---|
| cold | H2/CO | 8.6e-3 | 1 | 200 | 0.016 s |
| ignition | H2/CO | 6.7e2 | 7e3 | 146,854 | 3.2 s |
| burning | H2/CO | 2.3 | 3e2 | 30,833 | 1.2 s |
| mixed | H2/CO | 63 | 7e2 | 2,112 | 2.6 s |
| cold | GRI | 2.2e-4 | 1 | 200 | 0.030 s |
| ignition | GRI | 55 | 7e3 | 42,300 | 14.7 s |
| burning | GRI | 27 | 3e2 | 60,133 | 14.1 s |
| mixed | GRI | 1.8 | 7e2 | 361 | 1.7 s |

These are not performance results: 200 states fill 7 warps, and nothing is
compared with the CPU yet (M3.7). They show where the next item of M3.6
stands: the H2/CO mixed batch takes 2.6 s for 2,112 steps in all, the burning
batch 1.2 s for 30,833, because a warp runs until its slowest state is done
(states that finish early: active-set compaction or a work queue).

### On the A30, and CRECK 114 (2026-11-17)

The same tests on the cluster (job 652327, node-c-2, NVIDIA A30, driver
565.57.01, `sm_80`, Release, commit bd04db4): the 27 `rosw` ctests of H2/CO
and GRI pass, and CRECK 114, run by hand with the same limits (its reference
datasets take seconds on 16 threads), passes too. On every batch of the three
mechanisms every state takes exactly the CPU twin's accepted steps,
rejections and Jacobians (totals +0.00%), so `sm_80` moved no decision
either. The two check-the-check tests behave as on the laptop (perturbed `J`
passes, stale `J` fails). 200 states per batch, rtol 1e-7, atol_Y 1e-12,
atol_T 1e-6 K, jacobian age 1; wall time includes the transfers, one run:

| Batch | Mech | Largest error (tol. units) | Limit | Steps per state (med / max) | Accepted steps | Wall |
|---|---|---|---|---|---|---|
| cold | H2/CO | 8.6e-3 | 1 | 1 / 1 | 200 | 0.016 s |
| ignition | H2/CO | 6.7e2 | 7e3 | 704 / 1098 | 146,854 | 2.29 s |
| burning | H2/CO | 2.3 | 3e2 | 146 / 401 | 30,833 | 0.84 s |
| mixed | H2/CO | 63 | 7e2 | 1 / 989 | 2,112 | 1.86 s |
| cold | GRI | 2.2e-4 | 1 | 1 / 1 | 200 | 0.027 s |
| ignition | GRI | 55 | 7e3 | 93 / 895 | 42,300 | 11.6 s |
| burning | GRI | 27 | 3e2 | 156 / 846 | 60,133 | 10.8 s |
| mixed | GRI | 1.8 | 7e2 | 1 / 102 | 361 | 1.34 s |
| cold | CRECK 114 | 1.2e-2 | 1 | 1 / 1 | 200 | 0.081 s |
| ignition | CRECK 114 | 1.9e2 | 7e3 | 61 / 852 | 33,020 | 55.1 s |
| burning | CRECK 114 | 73 | 3e2 | 76 / 826 | 48,453 | 53.9 s |
| mixed | CRECK 114 | 1.8 | 7e2 | 1 / 42 | 270 | 2.7 s |

- **CRECK 114 is accurate.** The CPU twin has the same errors, so they belong
  to the method at these tolerances, not to the device: 161 of the 200
  ignition states and 165 of the burning ones end above one tolerance unit
  (median 2.1 and 2.2), all well inside the limits set on H2/CO and GRI.
  Steps per state are 1.01 times serial CVODE's (median). Smallest pivot /
  row max over every factorization 1.4e-12 (burning): no pivoting needed.
- **CRECK 114 is slow thread-per-state.** The batch takes as long as its
  longest chain: 55.1 s for a slowest state of 852 steps is about 65 ms per
  step on one thread. In the ODE bench of 2026-11-13 on the same node
  (`bench/results/ode_node-c-2_20261113-1208.csv` on the cluster) the same
  slowest state sets 62 s at 1000 states and 105 s at 16,000, where option A
  takes 53 s and the 16 EPYC threads 33 s. Parallelism inside a state
  (warp- or block-per-state, M3.8) is what would shorten that chain.

## Running

```bash
cmake --build build -j
./build/test_rosw_order
ctest --test-dir build -R rosw_ --output-on-failure        # needs the reference fixtures
./build/test_rosw_cpu tests/kinetics/gri30/kinetics-compiled build/reference/gri30_ignition.bin \
    --jacobian full --verbose 1
./build/test_rosw_batch tests/kinetics/hydrogen/kinetics-compiled build/reference/hydrogen_ignition.bin \
    --max 7e3 --verbose 1
```

`test_rosw_cpu` and its ctests need `-DCUSMOKE_USE_SUNDIALS=ON` (the
reference datasets and the CVODE comparison). `test_rosw_batch` needs
SUNDIALS only for the datasets its ctests read. `test_rosw_order` needs
neither OpenSMOKE++ nor SUNDIALS.
