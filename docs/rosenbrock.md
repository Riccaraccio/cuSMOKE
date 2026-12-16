# Rosenbrock-W integrator (option C)

Option C integrates every state over `dt` with its own step size and error
norm, using the Rosenbrock-W method ROS34PW2 on the fixed-pattern sparse LU
(`docs/jacobian.md`). Why a W-method: `docs/literature.md`. Why option C is
the production integrator: `docs/integrator-choice.md`.

The method exists twice: on the CPU (`tests/rosw_method.h`, the reference and
the twin of the kernels) and on the GPU (`src/RoswBatch.cu`). The GPU kernels
take the same decisions as the CPU method, step for step, which is what the
tests check.

| File | What |
|---|---|
| `tests/rosw_problem.h` | `RoswProblem`: the four calls a step may make, with counters |
| `tests/rosw_method.h` | `rosw_step`, `rosw_integrate`: the method on the CPU |
| `tests/test_rosw_order.cpp` | ctest `rosw_order`: order of the step on the Kaps problem |
| `tests/rosw_reactor.h` | `ReactorProblem`: the batch reactor as a `RoswProblem`, three Jacobians |
| `tests/rosw_twin.h` | `RoswTwin`: the CPU method over a whole dataset, OpenMP over states |
| `tests/test_rosw_cpu.cpp` | ctest `rosw_cpu_<batch>_<mech>`: the reference batches, step counts against CVODE |
| `src/RoswBatch.h` | `rosw_batch`, `rosw_batch_device`, `RoswWorkspace`: the GPU integrator, per-state status and counters |
| `src/RoswBatch.cu` | the warp-per-state and thread-per-state kernels and their launch |
| `src/WarpStateDevice.cuh`, `src/WarpStateTables.cuh` | the warp-per-state RHS, `J` and LU, shared with option A |
| `tests/test_rosw_batch.cpp` | ctest `rosw_batch_<batch>_<mech>`: the GPU integrator against the reference and the CPU twin, state by state |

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

- `rosw_step(p, t, y, h, y_new, err)`: one step of size `h`, accepted or not.
  `y_new` is the step's solution, `err` the difference from the embedded
  solution (before any norm). It evaluates and factors `J` itself.
- `rosw_integrate(p, t0, t1, y, options)`: adaptive, in place, ends exactly at
  `t1`. `RoswOptions`: `rtol`, per-component `atol[n]`, optional `h0`,
  `h_min`, `h_max`, `max_steps`, `jacobian_age`. Returns `RoswStats`: status,
  accepted and rejected steps, the last `h`.

## The method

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
(`f0` at the new `y`) and a `jacobian` when the reuse rules below ask for
one. A rejection keeps `f0` and `J`, since `y` has not moved. `RoswStats::h_last`
is the step proposed after the last accepted one, a first step for the next
call on the state.

### Jacobian reuse

`jacobian_age` K allows one `J` for up to K accepted steps (default 20 in
`rosw_batch`, 1 in `RoswOptions`). A fixed cap fails where `J` changes fast: at
age 20 it took the Fatehi half 134065-2 from 8.11 to 5.60 s, but a synthetic
burning batch from 10.6 to 16.7 s (a stale `J` fails at its first reuse). Two
rules, in `rosw_integrate` and in both kernels, make the reuse adapt per state:

- **retry**: a rejection on a reused `J` retries the same `h` with a fresh `J`,
  instead of cutting `h` as if the step were too long;
- **backoff**: after a failed reuse, a fresh `J` for the next `wait` accepted
  steps, 8 doubling up to 512 on every further failure, halved on every
  accepted step on a reused `J` (`ros34pw2::BACKOFF_*`).

With `jacobian_age` 1 neither triggers. The thread kernel adds a third rule
(`RoswBatchOptions::share_jacobian`, default on, age > 1 only): when any lane
of a warp evaluates its `J`, every lane refreshes its own, since the warp
waits for that lane anyway. The twin cannot do this, so `test_rosw_batch`
turns it off when it compares with the twin.

Laptop, Solid-gas-88 (ns 87) at the Fatehi run's tolerances (rtol 1.19e-5,
atol 1e-10), thread-per-state:

| Rules | Fatehi 134065-2 (8071 cells) | Burning (1024 states; Jacobians, attempts) |
|---|---|---|
| age 1 | 8.11 s | 10.6 s (82,034, 82,132) |
| fixed age 20 | 5.33 s | 16.9 s (32,264, 137,818) |
| age 20, retry + backoff + shared refresh | 5.08 s | 10.8 s (78,136, 84,864) |

A refresh after an accepted reuse whose error norm exceeds a threshold was
tried and dropped: the controller aims at an error norm of about 0.73 on every
step, so a threshold low enough to matter gives back most of the Jacobians.
Where age 20 still loses (H2/CO with many igniting states):
`docs/integrator-choice.md`.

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
on every state of a reference dataset (`docs/reference.md`), OpenMP over
states. It reports the error of the end states against the reference in
tolerance units; per state kind, the median and max of accepted and rejected
steps, Jacobians, factorizations and RHS calls; with `--cvode 1` (default),
serial CVODE on the same state and tolerances and the ratio of steps per
state; the smallest pivot over every factorization (a check of the LU without
pivoting); and failed states.

Default tolerances are option A's (`rtol 1e-7`, `atol_Y 1e-12`,
`atol_T 1e-6 K`). Options: `--rtol`, `--atol-Y`, `--atol-T`, `--states N`,
`--threads T`, `--jacobian-age K`, `--out FILE`, `--verbose 1`,
`--radiation-jacobian 1`.

`--jacobian` picks the `J` the stepper gets (`tests/rosw_reactor.h`). Each is a
central finite difference, `2n` RHS evaluations not counted in `rhs`:

| `--jacobian` | Formulation | Pattern | Use |
|---|---|---|---|
| `fixedmw` (default) | mixture MW held fixed | `jacobian_pattern(Exact)`, minimum degree | what the GPU kernel gets from its analytic `J` |
| `dropped` | mixture MW held fixed | `jacobian_pattern(Dropped)`, minimum degree | third-body efficiencies dropped: sparser, less exact |
| `full` | `reactor_rhs` as is | dense, natural order | the exact Jacobian of the RHS |

Per state (laptop CPU, default tolerances, `fixedmw`, median/max), the
Rosenbrock-W method takes about as many steps as serial CVODE:

| Batch | Steps | CVODE steps |
|---|---|---|
| ignition H2/CO | 704/1098 | 517/808 |
| ignition GRI | 93/895 | 57/565 |
| burning H2/CO | 146/401 | 195/578 |
| burning GRI | 156/846 | 100/598 |
| ignition CRECK 114 | 61/852 | 1.01 times CVODE's (median) |

The ctest limits (`rosw_max_<batch>` in `CMakeLists.txt`) are 10 times the
largest error measured on the ctest batches (200 states, default tolerances,
`fixedmw`), and the tolerance itself on the cold ones, in tolerance units
against the reference:

| Batch | Largest error, H2/CO | GRI 3.0 | Option A, H2/CO | GRI 3.0 | `rosw_max` | `cvode_max` |
|---|---|---|---|---|---|---|
| cold | 8.6e-3 | 2.2e-4 | 1.4e-2 | 1.7e-3 | 1 | 100 |
| ignition | 6.7e2 | 55 | 1.5e2 | 1.7e2 | 7e3 | 6e5 |
| burning | 2.3 | 27 | 12 | 64 | 3e2 | 3e3 |
| mixed | 63 | 1.8 | 6.0e2 | 9.4e2 | 7e2 | 6e4 |

On the mixed batches, where one CVODE gives every state the steps of the
stiffest, the per-state method is 10 and 500 times closer to the reference.
Near ignition both are far above 1: there the global error of any integrator
is (`docs/reference.md`, "How accurate an integrator can be").

## GPU test (`rosw_batch_<batch>_<mech>`)

`rosw_batch` (`src/RoswBatch.h`) is the GPU counterpart of `rosw_integrate`
for a whole batch: host arrays in the `batch_rhs` layout in and out, as
`cvode_batch`, and per state a status and three counters (accepted steps,
rejected attempts, Jacobian evaluations). Per-state `dt` is supported.
`rosw_batch_device` takes device arrays and a `RoswWorkspace` that keeps its
buffers across calls (the C API). Layout of the per-state work:
`docs/layout.md`, "Per-state work of option C".

`test_rosw_batch <kinetics-folder> <reference> [options]` integrates a
reference dataset with `rosw_batch` and checks three things:

1. no state failed (the failed ones are listed with their status);
2. the end states against the reference, in tolerance units, within `--max`
   (`rosw_max_<batch>` in ctest);
3. the work against the CPU twin: `RoswTwin` (`tests/rosw_twin.h`) integrates
   the same states with `rosw_integrate` at the same tolerances and
   `--jacobian-age`, on the `fixedmw` Jacobian. The batch's accepted steps
   and its attempts must each be within `--work-tol` (default 2%) of the
   twin's. Per state kind it prints the median and maximum of steps,
   rejections and Jacobians for both, the number of states that took exactly
   the twin's steps, and the state that differs most.

The third check is the one that catches a wrong kernel. A W-method converges
with any Jacobian, so a kernel with a wrong or stale `J` still reaches the
reference accuracy: it only takes more steps. In practice every state takes
exactly the twin's steps, rejections and Jacobians on H2/CO, GRI and CRECK
114, on sm_75 and sm_80, with both kernels, at age 1 and 20.

`--check-the-check` validates the test without the GPU: two CPU stand-ins take
the device's place, and the first must pass, the second fail (ctest
`rosw_batch_check_<batch>_hydrogen`, ignition and burning, 50 states, age 1:
the stale-`J` stand-in is only told apart from a correct kernel when `J` is
fresh at every step).

| Stand-in | What it is | Against the twin (200 states) |
|---|---|---|
| perturbed `J` | every entry of `J` multiplied by `1 + 1e-6 u`, `u` random in [-1, 1] (`--noise`): a correct kernel, whose analytic `J` differs from the twin's difference quotient | H2/CO ignition and GRI mixed: every state takes the twin's steps. H2/CO burning: 199 of 200 |
| stale `J` | `J` re-evaluated only after a rejection: a kernel that forgets to refresh it | steps +1181% (H2/CO ignition), +345% (H2/CO burning), +8% and attempts +24% (GRI mixed); errors inside every limit |

With `--noise 1e-3` the perturbed stand-in stays within 0.05% of the twin's
steps; with `--noise 1e-1` it takes 1.9 to 4.7 times the steps. The 2% of
`--work-tol` sits between the two groups.

Other options: `--rtol`, `--atol-Y`, `--atol-T`, `--states N`, `--threads T`
(the twin's), `--twin 0` (skip the third check), `--out FILE`, `--verbose 1`
(one line per state, device and twin side by side), `--jacobian-age K`,
`--warp 0|1` (thread- or warp-per-state, default warp), `--lanes 0|8|16|32`,
`--share-jacobian 0|1` (thread-per-state; default off with the twin, on
without).

Besides `rosw_batch_<batch>_<mech>` (warp-per-state, every batch, default
age), ctest runs `rosw_batch_thread_ignition_<mech>` (thread-per-state, age
1), `rosw_batch_age1_burning_<mech>`, `rosw_batch_thread_reuse_burning_<mech>`
(thread-per-state, age 20), `rosw_batch_lanes16_*` and the radiation and
variable-property variants.

## Warp-per-state

`RoswBatchOptions::warp_per_state` (default; `--warp 0` in the test for
thread-per-state): a group of lanes integrates one state, and a persistent
grid of as many groups as fit on the GPU draws states from an atomic counter,
so a group that finishes a state takes the next one, and the per-state scratch
exists once per resident group. The method and its decisions are the thread
kernel's; the RHS, `J` and the LU are shared by the lanes
(`src/WarpStateDevice.cuh`, also used by option A's `WarpBatch`). Every
reduction is an xor butterfly, whose result is the same on every lane, so the
group takes every branch together.

What the lanes share, and the tables built once per call on the host
(`WarpStateTables`) that let them:

| Part | Lanes take | Tables |
|---|---|---|
| rates of progress (RHS and `J`) | reactions, in an order sorted by code path (family, falloff type, PLOG levels, reversibility, numbers of species), so that neighbouring lanes take the same branches | `fam`, `order` |
| `wdot` | chunks of 16 reactions of a species, then species (sum of their chunks): no atomics, deterministic | `sp_*`, `ch_*` |
| scatter into `J` | reactions; `atomicAdd` into the entries a precomputed map gives | `jr_*`, `je_*` |
| `J` to `y`, T row | entries of the species rows | `e_row`, `e_tpos` |
| LU factor | the updates of one elimination, in a dense copy of the row in shared memory; one division per row (`1/u_ii`) | |
| LU solve | by columns: once `z_i` is known, the rows below (above) it | L and U by columns, `lc_*`, `uc_*` |

The atomics in the `J` scatter make the warp kernel not bit-reproducible; the
thread kernel is. How each of these choices was found, profile by profile:
`docs/profiling.md`, "Option C, warp-per-state". Laptop, Solid-gas-88, age 1:
Fatehi 134065-2 8.25 s thread-per-state, 7.76 s warp-per-state; burning 1024
states 10.6 s and 3.88 s. On the A30, where FP64 does not bind, warp-per-state
is 3.3 to 18 times faster than thread-per-state at age 1, most on the larger
mechanisms (CRECK 114 ignition, 200 states: 55.0 s against 3.43 s).

### Lanes per state

With few reactions a warp per state leaves lanes idle while the per-state
parts that do not split (the LU's row loop, the solve's column loop, the step
control) cost the same. So a state can take a group of 8 or 16 lanes instead
of 32 (`RoswBatchOptions::lanes_per_state`, `--lanes`; the device functions
take a `warp_state::Lanes<G>`). Laptop, `test_rosw_batch --twin 0`, wall time
with transfers; synthetic batches at rtol 1e-7, Fatehi 134065-2 at the run's
tolerances:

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

The fastest group follows the reactions per lane: H2/CO (62 reactions) is
fastest with 8 lanes, GRI (325) and Solid-gas-88 (1328) with 32. The default
(`lanes_per_state = 0`) is `warp_state::auto_lanes`: 8 lanes below 128
reactions, else 32. It is the fastest variant on 6 of the 10 rows and at most
4.1% behind on the other four. The cut at 128 rests on one measured mechanism
below it (H2/CO) and two above. Launch shape (one-warp blocks, 128 registers):
`docs/profiling.md`, "Option C launch shape".

### What did not pay

- **Occupancy of the thread kernel.** `__launch_bounds__(128, 4)` (128
  registers) made Fatehi 3.7% slower, `(128, 5)` (96 registers, spills) 4.8%:
  each thread's 13 KB local stack competes for the same L1.
- **The stages `u` in global memory, entry-major (thread kernel).** Kept for
  the footprint (163 to 132 registers, stack 13.4 to 9.3 KB per thread at
  MaxNs=128), not for time: 0.4% on Fatehi.

## Radiation

The optically thin radiation of Basilisk's gas reactor (`radiation.h`,
`opensmoke_optically_thin`). `RoswBatchOptions::radiation` (a `Radiation`,
`src/Radiation.h`) reaches every RHS call of both kernels
(`device_batch_reactor_rhs`, `warp_reactor_rhs`, `kPlanckMix`). Off by default.
The C API takes it as `cusmoke_options::radiation_T_env` (`docs/capi.md`).

- **The device term against OpenSMOKE++.** `test_reactor_rhs` compares
  `batch_rhs` with a `Radiation` against `reactor_rhs` with a `CpuRadiation`
  (`tests/opensmoke_reference.h`: OpenSMOKE++'s own
  `TransportPropertiesMap_CHEMKIN::kPlanckMix`, sigma 5.669e-8), `T_env` 300 K,
  on 1000 random states: dT/dt within 1.3e-13 (H2/CO; 6e-14 to 2.2e-13 on the
  other four mechanisms, frozen and variable rho and cp), the species rows bit
  for bit those without radiation.
- **No radiation term in J**, in the kernels and in the twin. With the term in
  J (`test_rosw_cpu --radiation-jacobian 1`) every state of the radiation
  reference batches takes the same accepted and rejected steps, with the same
  largest errors: over `dt` = 1e-5 s radiation cools the end states by
  0.016-0.052 K (median), so its eigenvalue is far from what limits the step.
- **The GPU against the twin.** ctest `rosw_batch_radiation_<batch>_<mech>`,
  `rosw_batch_radiation_thread_<batch>_<mech>` and
  `rosw_batch_variable_radiation_burning_<mech>`: both kernels take exactly the
  twin's steps, attempts and Jacobians. The tests are sensitive to the term:
  the references with and without radiation, from the same initial states, are
  155 to 904 tolerance units apart (median).
- **On a real run.** A Fatehi half replayed with `make_reference --cells
  --radiation 1123` (the case's `TG0`) at the run's tolerances: the run's
  temperature against the replay's, median over the cells above 1500 K, goes
  from -0.300 K without radiation to -0.0000 K, and the median error of the
  replay against the run from 15.0 to 3.2 tolerance units.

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
