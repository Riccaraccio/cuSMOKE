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
handles states that finish early was the user's design (the layout:
`docs/layout.md`, "Per-state work of option C"; the warp-per-state kernel
and the Jacobian reuse were written at the user's request, 2026-11-17). A `rosw_batch` that reports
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
(one line per state, device and twin side by side), `--jacobian-age K`,
`--warp 0|1` (thread- or warp-per-state, default warp), `--share-jacobian
0|1` (thread-per-state; default off with the twin, on without).

Besides `rosw_batch_<batch>_<mech>` (warp-per-state, every batch, at the
default Jacobian age: 1 until 2026-11-18, 20 since 2026-11-19), ctest runs
`rosw_batch_thread_ignition_<mech>` (thread-per-state, age 1) and, on the
burning batches, `rosw_batch_age1_burning_<mech>` (warp-per-state, age 1) and
`rosw_batch_thread_reuse_burning_<mech>` (thread-per-state, age 20, the
Jacobian reuse of "Optimizations (2026-11-17)"). The check of the check runs
at age 1: its stale-`J` stand-in is only told apart from a correct kernel when
`J` is fresh at every step.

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

## Optimizations (2026-11-17)

Written at the user's request, with option A chosen for the integration:
Jacobian reuse that adapts per state, and warp-per-state. Measured on the
laptop (GTX 1650 Ti Max-Q, Release, one run each, wall time with transfers)
on two Solid-gas-88 workloads (ns 87, nnz(J) 3422, nnz(L+U) 3674) at the
Fatehi run's tolerances (rtol 1.19e-5, atol 1e-10): the Fatehi half
134065-2 (8071 cells, `bench/results/fatehi_20261113/`) and a synthetic
burning batch of 1024 states (512 distinct, each twice), and on the H2/CO and
GRI ctest batches.

### Jacobian reuse

`jacobian_age` (one `J` for up to K accepted steps) was a fixed cap: at 20 it
took Fatehi from 8.11 to 5.60 s (Jacobians 158,547 to 12,675, same steps),
but the burning batch from 10.6 to 16.7 s (rejections 98 to 29,534, accepted
steps +32%: a stale `J` there fails at its first reuse, and inflates the error
estimate of the steps it passes). Two rules, in `rosw_integrate` and in both
kernels, make the reuse adapt per state:

- **retry**: a rejection on a reused `J` (a failed reuse) retries the same
  `h` with a fresh `J`, instead of cutting `h` as if the step were too long;
- **backoff**: after a failed reuse, a fresh `J` for the next `wait` accepted
  steps, 8 doubling up to 512 on every further failure, halved on every
  accepted step on a reused `J` (`ros34pw2::BACKOFF_*`).

With `jacobian_age` 1 neither triggers, so the default behaviour and the
age-1 ctests are unchanged. Thread-per-state adds a third rule
(`RoswBatchOptions::share_jacobian`, default on, age > 1 only): when any lane
of a warp evaluates its `J`, every lane refreshes its own, since the warp
waits for that lane anyway. The twin cannot do this, so `test_rosw_batch`
turns it off when it compares with the twin.

Thread-per-state, age 20 (age 1 in the first column):

| Rules | Fatehi | Burning (Jacobians, attempts) |
|---|---|---|
| age 1 | 8.11 s | 10.6 s (82,034, 82,132) |
| fixed age 20 | 5.33 s | 16.9 s (32,264, 137,818) |
| retry | 5.30 s | 15.7 s |
| retry + backoff from 2 to 64 | 5.36 s | 12.1 s |
| retry + backoff + shared refresh | 5.06 s | 11.0 s |
| retry + backoff from 8 to 512 + shared refresh (kept) | 5.08 s | 10.8 s (78,136, 84,864) |

A refresh after an accepted reuse whose error norm exceeds a threshold was
tried and dropped: at 0.8 it changed nothing once the shared refresh was on,
and at 0.5 it gave Fatehi back most of its Jacobians (7.9 s), because the
controller aims at an error norm of about 0.73 on every step.

Device and twin agree at age 20 to 0.00% of steps and attempts on all six H2/CO
and GRI batches with chemistry, thread- and warp-per-state (ctests
`rosw_batch_reuse_burning_<mech>`, now `rosw_batch_<batch>_<mech>` at the
default age, and `rosw_batch_thread_reuse_burning_<mech>`).

### Warp-per-state

`RoswBatchOptions::warp_per_state` (default since 2026-11-17; `--warp 0` in
the test for thread-per-state): one warp integrates one state, and a
persistent grid of as many warps as fit on the GPU draws states from an atomic
counter, so a warp that finishes a state takes the next one, and the
per-state scratch exists once per resident warp. The method and its decisions
are the thread kernel's; the RHS, `J` and the LU are shared by the lanes
(`src/WarpStateDevice.cuh`, renamed from `RoswWarpDevice.cuh` on 2026-11-17
when option A's warp kernels started using it); every reduction is an xor
butterfly, whose result is the same on every lane, so the warp takes every
branch together. Since 2026-11-17 a state can also take a group of 8 or 16
lanes instead of the whole warp (`RoswBatchOptions::lanes_per_state`,
`--lanes` in the test; "Lanes per state" below). Layout: `docs/layout.md`,
"Per-state work of option C".

What the lanes share, and the tables built once per call on the host
(`WarpStateTables`, `src/WarpStateTables.cuh`) that let them:

| Part | Lanes take | Tables |
|---|---|---|
| rates of progress (RHS and `J`) | reactions, in an order sorted by code path (family, falloff type, PLOG levels, reversibility, numbers of species), so that 32 neighbours take the same branches | `fam` (family index of each reaction), `order` |
| `wdot` | chunks of 16 reactions of a species, then species (sum of their chunks): no atomics, deterministic | `sp_*` (stoichiometry by species), `ch_*` |
| scatter into `J` | reactions; `atomicAdd` into the entries a precomputed map gives, instead of `scatter_column`'s binary search | `jr_*`, `je_*` |
| `J` to `y`, T row | entries of the species rows | `e_row`, `e_tpos` |
| LU factor | the updates of one elimination, in a dense copy of the row in shared memory; one division per row (`1/u_ii`) instead of one per elimination | |
| LU solve | by columns: once `z_i` is known, the rows below (above) it | L and U by columns, `lc_*`, `uc_*` |

Every step of the list was measured (Solid-gas-88, age 1); each line adds to
the previous one:

| Version | Fatehi | Burning |
|---|---|---|
| thread-per-state | 8.25 s | 10.6 s |
| warp: lanes over reactions and species, atomics into shared `wdot` and global `J`, binary search in the pattern | 18.4 s | 9.05 s |
| `wdot` gathered (no atomics), `J` scatter map, pivots in shared memory | 12.0 s | 6.47 s |
| dense row in shared memory for the factor | 12.5 s | 6.25 s |
| `1/u_ii` once per row, column-oriented solves | 11.5 s | 5.84 s |
| reactions sorted by code path | 8.79 s | 4.41 s |
| chunked `wdot` gather, flat `J`-to-`y` pass | **7.76 s** | **3.88 s** |

Two lessons, both from the per-line profile (`docs/profiling.md`, "Option C,
warp-per-state"). FP64 at 1:32 makes redundant arithmetic expensive: a
division or a shuffle reduction that all 32 lanes repeat costs the FP64 pipe
as much as 32 different ones, so the solves by rows (5 shuffle-adds per row)
and the division per elimination had to go. And neighbouring lanes taking
different reactions ran the rate code with 8 to 12 lanes of 32 active, until
the reactions were sorted (23 to 29).

On the H2/CO and GRI batches (200 states each: 7 warps thread-per-state, 200
warps-per-state), same build:

| Batch | Mech | Thread, age 1 | Warp, age 1 | Warp, age 20 |
|---|---|---|---|---|
| cold | H2/CO | 0.017 s | 0.010 s | 0.012 s |
| ignition | H2/CO | 3.19 s | 0.707 s | 0.613 s |
| burning | H2/CO | 1.10 s | 0.163 s | 0.166 s |
| mixed | H2/CO | 2.60 s | 0.252 s | 0.222 s |
| cold | GRI | 0.031 s | 0.016 s | 0.016 s |
| ignition | GRI | 14.7 s | 1.05 s | 1.01 s |
| burning | GRI | 14.1 s | 1.19 s | 1.11 s |
| mixed | GRI | 1.57 s | 0.108 s | 0.109 s |

And on Solid-gas-88 with the reuse of the previous section:

| Workload | Thread, age 1 | Warp, age 1 | Thread, age 20 | Warp, age 20 |
|---|---|---|---|---|
| Fatehi 134065-2 (8071 cells) | 8.25 s | 7.76 s | 5.08 s | 5.14 s |
| burning (1024 states) | 10.6 s | 3.88 s | 10.8 s | 4.00 s |

Every state takes the twin's steps, rejections and Jacobians (+0.00%) on all
eight H2/CO and GRI batches, at age 1 and 20; the end states agree with the
thread kernel's to rounding (the sums run in other orders). The A30 and CRECK
114: next section. Not measured yet: CRECK 368 and 621 (shared memory per warp
is `8 (6 ns + 3)` bytes, 30 KB for CRECK 621, one warp per block).

### On the A30 (2026-11-17)

Jobs 652414 and 652421 (node-c-2, A30, `sm_80`, Release, commit 79b2f17).
Correctness (652414): the 33 `rosw` ctests of H2/CO and GRI pass, and on
CRECK 114 (the 200-state batches of job 652327) the warp kernel takes the
twin's steps, rejections and Jacobians (+0.00%) on all four batches, at age
1 and 20.

Timings (652421): every run three times, `--twin 0`. Both jobs showed a noise
that only adds time, up to about 4 s per run, with no other process on the GPU
(logged before each run) and no other job on the node: a cold batch of 200
one-step states took 0.04 to 3.5 s. The table gives the fastest of the three
runs, an upper bound; the cold batches are left out. The fastest runs of the
thread kernel reproduce the earlier jobs (Fatehi 134065-2 4.28 s against 4.20
s in 650648, CRECK 114 ignition 55.0 s against 55.1 s in 652327).

| Workload | Thread, age 1 | Warp, age 1 | Thread, age 20 | Warp, age 20 |
|---|---|---|---|---|
| H2/CO ignition (200) | 2.46 s | 0.61 s | 1.95 s | 0.56 s |
| H2/CO burning (200) | 1.29 s | 0.36 s | 1.68 s | 0.34 s |
| H2/CO mixed (200) | 2.36 s | 0.22 s | 1.61 s | 0.18 s |
| GRI ignition (200) | 12.2 s | 1.06 s | 9.89 s | 0.81 s |
| GRI burning (200) | 10.8 s | 0.71 s | 8.83 s | 0.65 s |
| GRI mixed (200) | 1.75 s | 0.11 s | 1.22 s | 0.10 s |
| CRECK 114 ignition (200) | 55.0 s | 3.43 s | 45.9 s | 3.50 s |
| CRECK 114 burning (200) | 54.5 s | 3.05 s | 44.1 s | 2.68 s |
| CRECK 114 mixed (200) | 2.79 s | 0.16 s | 2.59 s | 0.19 s |
| Fatehi 134065-1 (8071) | 1.75 s | 0.51 s | 0.90 s | 0.32 s |
| Fatehi 134065-2 (8071) | 4.28 s | 1.29 s | 2.12 s | 0.98 s |
| synthetic burning (1024) | 8.42 s | 0.94 s | 8.18 s | 0.95 s |

On the A30 warp-per-state gains 3.3 to 18 times over thread-per-state at age
1 (the laptop: 1.1 to 15), most on the larger mechanisms: the A30's FP64 does not
bind, and what one state's chain costs does. On the Fatehi step 134065, warp
at age 20 takes 0.32 + 0.98 = 1.30 s for both halves, against 1.66 s for
option A and 4.1 s for the CPU on 16 threads (`docs/snapshot.md`, job
650648): option C is now ahead of option A on the real workload, with the
caveat of the noise above (option A's times are from another job, second of
two runs).

The side-by-side runs came on 2026-11-18, in `bench/README.md`: job 652698
for Fatehi and the synthetic batches up to CRECK 114, and job 652729 for
CRECK 368 and 621. Option C at age 20 and option A on `WarpBatch` tie on
Fatehi (3.68 against 3.78 s for six halves). C is ahead on 30 of 36
synthetic points and 18 of 20 large-mechanism points. Age 20 against age 1:
- **Fatehi:** age 20 is 22% faster (3.68 against 4.72 s).
- **CRECK 368 and 621:** no difference (within 6%), because the LU factor,
  not `J`, dominates there.
- **H2/CO ignition at 16,000 states:** age 20 is much worse (10.4 against
  4.3 s).

`RoswBatchOptions::jacobian_age` defaults to 20 since 2026-11-19 (the M3.7
decision, `docs/integrator-choice.md`). The A30 trace (job
652750, `docs/profiling.md`) shows that `rosw_batch`'s wall time includes
15 to 186 ms of CUDA lazy module loading per process.

### Lanes per state (2026-11-17)

On the A30, H2/CO at 16,000 states ran slower with a warp per state than with
a thread per state (5.83 against 4.40 s, `bench/README.md`): 62 reactions
leave about 2 per lane, while the per-state parts that do not split (the
LU's row loop, the solve's column loop, the step control) cost the same. So
a state can take a group of 8 or 16 lanes of a warp instead of all 32
(`RoswBatchOptions::lanes_per_state`, `--lanes`; the device functions take a
`warp_state::Lanes<G>`, `src/WarpStateDevice.cuh`): with 8, four states share
a warp. Every variant takes the twin's steps exactly (+0.00% on all eight H2/CO and
GRI ctest batches with 8 and 16 lanes).

Laptop (GTX 1650 Ti Max-Q, sm_75, Release, one run each, wall time with
transfers; `test_rosw_batch --twin 0`); synthetic batches of
`bench/results/ode_data_*` at the default tolerances (rtol 1e-7), Fatehi
134065-2 (`bench/results/fatehi_20261116/datasets/replay-134065-2.bin`, 8071
cells, Solid-gas-88) at the run's (rtol 1.19e-5, atol 1e-10):

| Workload | Thread | 8 lanes | 16 lanes | 32 lanes |
|---|---|---|---|---|
| H2/CO ignition, 4000 | **6.82 s** | 7.10 s | 8.47 s | 11.1 s |
| H2/CO burning, 4000 | 2.40 s | 1.81 s | **1.77 s** | 2.44 s |
| H2/CO ignition, 16,000 | **27.0 s** | 27.1 s | 32.9 s | 44.2 s |
| H2/CO burning, 16,000 | 9.34 s | **6.62 s** | 6.82 s | 9.49 s |
| GRI ignition, 4000 | 29.1 s | 16.0 s | 17.7 s | **10.9 s** |
| GRI burning, 4000 | 29.0 s | 24.4 s | 28.1 s | **17.8 s** |
| GRI ignition, 16,000 | 107 s | 60.9 s | 72.2 s | **42.1 s** |
| GRI burning, 16,000 | 106 s | 93.1 s | 112 s | **70.8 s** |
| Fatehi 134065-2, age 1 | 8.30 s | 34.2 s | 15.3 s | **7.83 s** |
| Fatehi 134065-2, age 20 | **5.12 s** | 21.6 s | 10.5 s | 5.23 s |

- **The fastest group follows the reactions per lane.** H2/CO (62
  reactions) is fastest with 8 lanes (up to 1.6× over 32), GRI (325) and
  Solid-gas-88 (1328) with 32 (8 lanes is 4.4× slower on Fatehi). 16 lanes is
  never clearly the fastest; on GRI it is slower than 8 (the 8- and 16-lane
  kernels use 202 registers, the 32-lane one 187).
- **The default** (`lanes_per_state = 0`) is therefore `warp_state::auto_lanes`:
  8 lanes below 128 reactions, else 32. It is the fastest variant on 6 of the
  10 rows above and at most 4.1% behind the fastest on the other four (H2/CO
  ignition at 4000 states, against the thread kernel). The cut at 128 rests
  on one measured mechanism below it (H2/CO) and two above; the A30 may move
  it.
- Registers (cuobjdump, sm_75): `rosw_warp_kernel<32>` 187, `<16>` and `<8>`
  202, no stack. Since 2026-11-20 the default launch shape is one-warp blocks
  capped at 128 registers, 120 B of stack, for every G (`docs/profiling.md`,
  "Option C launch shape on the A30").

### What did not pay

- **Occupancy (thread-per-state).** The kernel's MaxNs=128 instance uses 163
  registers (3 blocks of 128 per SM). `__launch_bounds__(128, 4)` (128
  registers) made Fatehi 3.7% slower, `(128, 5)` (96 registers, 112 B of
  spills) 4.8%: each thread's 13 KB local stack competes for the same L1.
- **The stages `u` in global memory, entry-major (thread-per-state).** Kept,
  but for the footprint (163 to 132 registers, stack 13.4 to 9.3 KB per
  thread at MaxNs=128), not for time: 0.4% on Fatehi, 0.2% on burning.

## Radiation (2026-11-30)

Written at the user's request: the optically thin radiation of the sandbox's
gas reactor (`radiation.h`, `opensmoke_optically_thin`, which reactors.h
adds to the energy equation in every case built with OpenSMOKE++) in option
C. `RoswBatchOptions::radiation` (a `Radiation`, `src/Radiation.h`) reaches
every RHS call of both kernels; the device term is the user's
(`device_batch_reactor_rhs`, `warp_reactor_rhs`, `kPlanckMix`). Off by
default. The C API takes it as `cusmoke_options::radiation_T_env`
(`docs/capi.md`).

**The device term against OpenSMOKE++.** `test_reactor_rhs` compares
`batch_rhs` with a `Radiation` against `reactor_rhs` with a `CpuRadiation`
(`tests/opensmoke_reference.h`: OpenSMOKE++'s own
`TransportPropertiesMap_CHEMKIN::kPlanckMix`, the sandbox's sigma 5.669e-8),
`T_env` 300 K, on its 1000 random states: dT/dt within 1.3e-13 (H2/CO; 6e-14
to 2.2e-13 on the other four mechanisms, frozen and variable rho and cp),
the species rows bit for bit those without radiation, and dT/dt changed on
62-93% of the states.

**No radiation term in J.** The kernels' Jacobian leaves radiation out, and
so does the twin's (`ReactorProblem::set_radiation`). What that costs, on the
CPU twin: `test_rosw_cpu --radiation-jacobian 1` puts the term in J (the
difference quotient of the RHS with radiation) on the radiation reference
batches (200 states, `T_env` 300 K, rtol 1e-7, Jacobian age 1, laptop,
2026-11-30). Every state takes the same accepted and rejected steps either
way: H2/CO ignition 146,854 + 291, burning 30,852 + 399, GRI ignition 42,302
+ 257, burning 60,134 + 206 (accepted + rejected, over the batch), with the
same largest errors (670, 2.3, 55, 27 tolerance units). Radiation is slow
next to the chemistry: over the batches' `dt` of 1e-5 s it cools the end
states by 0.016-0.052 K (median; at most 0.155 K) at end temperatures of
1764-2772 K (median), so its eigenvalue is far from what limits the step.

**The GPU against the twin.** ctest `rosw_batch_radiation_<batch>_<mech>`
(warp) and `rosw_batch_radiation_thread_<batch>_<mech>`, ignition and
burning, H2/CO and GRI, plus `rosw_batch_variable_radiation_burning_<mech>`
(with variable rho and cp): both kernels take exactly the twin's accepted
steps, attempts and Jacobians on every batch (laptop, Release). Largest
errors against the reference: 671, 2.2, 46 and 14 tolerance units (H2/CO
ignition, burning, GRI ignition, burning), 2.8 and 33 with variable rho and
cp. The tests are sensitive to the term: the radiation reference and the one
without, from the same initial states, are 155, 563, 702 and 904 tolerance
units apart (median; max 1.4e3 to 2.0e4).

**Cost when off.** With radiation now a runtime branch, the thread kernel
uses 135 registers (was 132) and the warp kernel 144 bytes of stack (was
136), no spills (sm_75, `cuobjdump --dump-resource-usage`).

**On a real run.** Half 134064-1 of the Fatehi dump (`docs/snapshot.md`,
"End states against the run") replayed with `make_reference --cells
--radiation 1123` (the case's `TG0`) at the run's tolerances: the run's
temperature against the replay's, median over the 4367 cells above 1500 K,
goes from -0.300 K without radiation to -0.0000 K (5th-95th percentile
-0.014 to +0.002 K), and the median error of the replay against the run from
15.0 to 3.2 tolerance units (p99 105 to 80).

## Running

```bash
cmake --build build -j
./build/test_rosw_order
ctest --test-dir build -R rosw_ --output-on-failure        # needs the reference fixtures
./build/test_rosw_cpu tests/kinetics/gri30/kinetics-compiled build/reference/gri30_ignition.bin \
    --jacobian full --verbose 1
./build/test_rosw_batch tests/kinetics/hydrogen/kinetics-compiled build/reference/hydrogen_ignition.bin \
    --max 7e3 --verbose 1
./build/test_rosw_batch tests/kinetics/gri30/kinetics-compiled build/reference/gri30_burning.bin \
    --max 3e2 --jacobian-age 20 --warp 0 --share-jacobian 0      # thread-per-state, J reuse
```

`test_rosw_cpu` and its ctests need `-DCUSMOKE_USE_SUNDIALS=ON` (the
reference datasets and the CVODE comparison). `test_rosw_batch` needs
SUNDIALS only for the datasets its ctests read. `test_rosw_order` needs
neither OpenSMOKE++ nor SUNDIALS.
