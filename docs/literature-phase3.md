# Phase 3 literature review: GPU stiff-chemistry integration for cuSMOKE

Written 2026-10-26 from web sources (papers, documentation, repository code).
Each claim is labelled by where it comes from:

- **[R]**: the cited source reports it. Hardware, baseline and mechanism are given where the source gives them.
- **[C]**: I read it in a source file of a public repository on 2026-10-26. It may change.
- **[I]**: my own inference or estimate. Not reported anywhere.

Reference numbers like [12] point to Section 9.

---

## 1. Summary and recommendation

**What the literature says, in five points**

1. **Production codes batch cells into one solver instance and accept the shared step.**
   - PelePhysics/PeleLMeX/PeleC run one CVODE per AMReX box on the GPU [1][2][C]. Its 2025 paper says the stiffest cell sets the step for the whole batch. It names grouping cells with similar dynamics as future work [1][R].
   - Zero-RK's GPU path is also one CVODE over a batch [C]. Each batch holds 128–1024 reactors, sorted by the step count of their previous solve, which reduces the cost of the shared step.
   - Your 31x–1445x state-step overhead for Option A is consistent with this. Nobody I found reports a fix inside a single shared-step instance.
2. **Per-state adaptive integration inside a GPU kernel is well documented, but only up to about 150 species.**
   - Thread-per-state Rosenbrock with code-generated sparse LU (KPP to CUDA, 155 species) is used in production in atmospheric chemistry [14][15][R]. So is ROS3 in CMAQ [17][R].
   - Other per-state codes: Radau IIA thread-per-state up to GRI 3.0 [5][R]; block-per-cell (CAMP, about 156 species) [16][R]; team-per-sample TrBDF2 (TChem/TINES) [10][11][R/C]; SEULEX with active-set compaction (GPSODE) [19][R].
   - I found **no verified per-state GPU implicit integrator for more than about 300 species**. PelePhysics' own in-kernel implicit reactor (`ReactorBDF`) aborts on the GPU at 55 or more species [C]. The 368- and 621-species cases are research territory.
3. **A fixed-pattern sparse LU (symbolic work done once, numeric work repeated) is the standard tool in codes of this kind.** KPP uses a non-pivoting sparse LU with diagonal-Markowitz ordering, generated as code [13][C]. PelePhysics had a generated Gauss-Jordan solver ("custom_direct"). It was the fastest GPU option in its own methane benchmark: 13 s, against 20 s for batched QR and 19 s for GMRES [2][R]. Today that generator is a stub that aborts [C]. Zero-RK's sparse GPU path uses cuSolverRf refactorization, which reuses the pivot sequence [C][24].
4. **Linear algebra measurements on the GPU agree with yours.**
   - Pele found batched dense (MAGMA) faster than the batched sparse alternative by 1.5–10x for 21–88 species [1][R].
   - cuSolverSp and cuSolverRf are deprecated in favour of cuDSS [24][R].
   - At about 100+ species, a sparse factorization that exploits fill-reducing orderings wins [I, from your measured 16–25x FLOP reduction]. Batched SuperLU_DIST reports large gains over batched banded/dense solvers on combustion batches [23][R].
5. **Integrator choice.**
   - On GPU, implicit one-step methods beat exponential ones [5][R]. An analytic Jacobian is essential: a finite-difference Jacobian costs 7–241x on the GPU [5][R].
   - L-stable Rosenbrock methods (ROS4/RODAS family) need few steps in non-reacting regions and are non-iterative, so warp divergence is low [6][R].
   - A Rosenbrock method needs the exact Jacobian to keep its order. Your third-body-dropped Jacobian therefore calls for a **Rosenbrock-W** method (e.g., ROS34PW2/3 [29]) [I].

**Recommendation**

- **C is supported as the Basilisk target for H2/CO, GRI and CRECK-114.** There is direct precedent at these sizes (KPP-CUDA, CMAQ-CUDA, CAMP, Curtis). C needs these ingredients:
  - per-state step and per-state WRMS norm;
  - fixed-pattern sparse LU generated at load time;
  - Rosenbrock-W, so a dropped or lagged Jacobian is legal;
  - cells sorted or compacted by expected cost.
- **For 368/621 species, C is a research bet, not an established path.** Plan it as block-per-state with the LU factors in global memory, run as a fixed pool of in-flight states. Keep a fallback ready.
- **Thread mapping** (details in Section 5.3) [I]:
  - thread-per-state, structure-of-arrays layout, for at most about 30 species;
  - warp-per-state for about 50–120 species;
  - block-per-state for 368/621.
- **Keep A**, for three reasons:
  - it is the validation harness;
  - Pele and Zero-RK show it is a credible production design;
  - for 621 species it is the fallback.
- **Upgrade A in this order:**
  1. a per-species `atol` ("typical values"; 25% faster in PeleC [1][R]);
  2. a per-state max norm (overriding the vector's WRMS operation) to fix the up-to-7.6x over-tolerance of cold states [I];
  3. sorting into groups by cost (= Option B, the Zero-RK recipe [C]);
  4. a batched linear solver: MAGMA dense through SUNDIALS for at most about 120 species [1][R]; **your own fixed-pattern LU as a custom `SUNLinearSolver`** for larger mechanisms [I].
- **Write the fixed-pattern LU first.** It serves both A (as the linear solver) and C (inside the integrator). It is a self-contained CUDA learning project, and it can be validated against dense LU.
- **Open risks for 621 species:**
  - memory per state (0.6–0.85 MB of factors) limits how many states can be in flight;
  - straight-line generated code is too large at this size, so use an op-list ("elimination schedule") kernel;
  - Jacobian evaluation cost with PLOG and falloff;
  - FP64 throughput (the laptop at 1:32 FP64 is for correctness only).

**Suggested order** (Section 8):
1. CPU reference + test-state sets
2. Symbolic LU generator + CPU check
3. GPU LU kernel, used as A's linear solver
4. Thread-per-state Rosenbrock-W for H2/CO/GRI
5. Cost sorting / work queue
6. Warp- and block-per-state for 114/368
7. 621 feasibility study
8. Basilisk gather/scatter

---

## 2. Approaches by code or paper

| Code / paper | Integrator | Thread mapping | Linear solver | Jacobian | Largest mechanism on GPU (reported) | Reported performance (context) |
|---|---|---|---|---|---|---|
| **PelePhysics / PeleC / PeleLMeX** [1][2][3] | CVODE (BDF), one instance per box/batch. Per-cell explicit `ReactorRK64` (adaptive). Per-cell fixed-step `ReactorBDF` [C] | Batch = AMReX box (`ncells = box.numPts()`) or flattened arrays. One CVODE, all cells in lockstep [C][1] | GPU `solve_type`: `GMRES`, `precGMRES` (cuSPARSE simplified analytic-Jacobian preconditioner), `sparse_direct` (cuSolverSp batched QR), `magma_direct`, `custom_direct`, `fixed_point` [C] | Analytic (CEPTR code generation) or finite difference. QSS symbolic Jacobian [26] | HEP88 (88 sp) in [1]. DRM21, DOD53 also | MAGMA beat cuSPARSE batched direct by 1.5–10x. On Frontier at 78M cells, `advanceChemistry` 15 s → 0.8 s with modified Newton + direct vs Newton–Krylov [1][R]. Older docs, methane DRM on GPU: generated Gauss-Jordan 13 s, batchQR 20 s, GMRES 19 s, precond. GMRES 36 s [2][R] |
| **Zero-RK** (LLNL) [8][9][C] | CVODE (default), also Radau, SEULEX, SODEX on the GPU batch | Batch of 128–1024 reactors, **sorted by previous step count**. One CVODE over an interleaved `N_Vector`. Leftovers go to CPU [C] | Dense: MAGMA or cuBLAS batched. Sparse: cuSolverRf refactorization (fallback to full factor). Radau uses complex dense solves [C] | Analytic sparse (required for the sparse path) or batched finite difference [C] | Not reported for GPU in a paper I could find. CPU paper: adaptive preconditioners for >100 species [9] | CPU: forum benchmark Zero-RK vs Cantera 10–40x, isooctane 874 sp 2.6 s vs 28.4 s, not matched setups [Cantera issue, 34][R] |
| **TChem / TINES** (Sandia) [10][11] | TrBDF2, **per-sample adaptive step**. CVODE also offered | Kokkos team per sample (team = group of threads), vector lanes inside [11][R] | Dense, team-level. Pseudo-inverse if rank-deficient [11][R] | Hand-derived analytic (default for constant-pressure reactor), SACADO AD, or finite difference [10][C] | GPU size not stated. 874-sp isooctane runs reported on CPU [10][C] | Volta GPU tested. No GPU timings in the README [10] |
| **accelerInt + pyJac** (Curtis, Niemeyer, Sung) [5][6][7] | Radau IIA (5th order), exp4, exprb43. Also RKC, CVODES on CPU | **Thread per IVP**, 64-thread blocks [5][R] | Dense LU (custom BLAS/LAPACK-like) [5][R] | pyJac analytic (dense, mass-fraction based in [5]. Sparse formulation in [7]) | GRI 3.0 (53 sp) | One C2075 ≈ CVODE on 12–38 Xeon cores at Δt=1e-6 s. At Δt=1e-4 s: about 15 cores (H2), about 3 cores (GRI) [5][R] |
| **Niemeyer & Sung 2014** [4] | RKC (stabilized explicit), RK-Cash-Karp | Thread per ODE | none | none | Ethylene 111 sp | RKC GPU vs 6-core VODE: up to 57x (methane, 65k ODEs), 4.5x (ethylene). At a larger Δt RKC is 2.5x *slower* than 6-core VODE [R] |
| **Stone & Davis 2013** [20] | VODE ported to CUDA | Thread vs block per IVP | Dense | — | Small (19-sp ethylene per [6]) | About 10x vs 1 CPU core. Per-thread better for ≥1e4 IVPs, per-block for about 1e3 (per [5]'s review) [R] |
| **Stone, Alferman, Niemeyer 2018** [6] | ROS4 (Hairer–Wanner L-stable), RKF45 | OpenCL SIMT thread per ODE. **Atomic-counter work queue** | Dense | First-order finite difference | GRI 3.0 | ROS4 2.5x faster than RKF45. GPU only 1.4–1.6x over multithreaded CPU, slower than SIMD CPU, because of divergence [R] |
| **Shi, Green, Wong, Oluwole 2011/2012** [21][22] | DVODE/DASAC, rates and Jacobian on GPU. Hybrid: GPU explicit for non-stiff cells, CPU implicit for stiff | Per-system (2011). Per-cell hybrid (2012) | Dense (Jacobian factorization on GPU) | — | "large models" | >10x vs CPU-only. GPU time scales sub-quadratically with species [R] |
| **Spafford et al. 2010** [18] | Explicit DNS (S3D), rates only | — | — | — | — | About 10x for production rates on C1060 [R, via 5] |
| **Sewerin & Rigopoulos 2015** [25] | Radau5-type implicit RK | Block per system | Dense | — | ≤ about 200 sp target | GPU slower than 16-thread CPU at best [R, via 5] |
| **KPP → CUDA, EMAC/MESSy** (Alvanos & Christoudias 2017) [14]; FP32 follow-up [15] | All KPP Rosenbrock (ROS2/3/4, RODAS3/4) | **Thread per grid cell**. Temporaries in local (stack) memory, `__launch_bounds__` [R] | KPP-generated **non-pivoting sparse LU** [13] | KPP analytic sparse | 155 sp / 310 rxn, about 50 KB stack per cell [R] | Kernel 20.4x (P100) vs **one** CPU core. Whole application 1.75x node-to-node [R]. FP32: −30% chemistry time vs FP64 GPU [15][R] |
| **CMAQ-CUDA** (Quevedo et al. 2025) [17] | ROS3 | Thread per cell | RBDECOMP/RBSOLVE (structure not stated) | — | SAPRC07TC 752 rxn | CHEM step 35–51% of CMAQv5.4 CPU time. **FP32 failed to converge** [R] |
| **CAMP** (Guzman Ruiz et al. 2024) [16] | BDF (CVODE-like) with GPU BCG linear solver | "Block-cells(1)": one block per cell, thread per species | Biconjugate gradient | — | About 156 sp (CB05+SOA) | Per-cell blocks 35x vs 1 core. Multi-cell-as-one-system only 17x. Per-cell needs 1.7x fewer iterations [R] |
| **Carreon, Singh, Sharma, Zhang, Raman 2025** [18b] | Explicit 1st order, per-cell adaptive step | Thread per cell. **Bulk then sparse active-list** | none | none | 30 sp (GRI 53 for verification only) | About 500x in chemistry from the bulk→sparse switch (single grid). Chemistry up to 6x. Overall 2–4.6x, on H100 [R] |
| **GPSODE** (Dang et al., Chen group, 2026) [19] | SD-SEULEX (extrapolation, implicit) | Active-set "state detection" + index compaction on GPU | not stated | analytic | C7H16 (size not given) | 2x vs plain SEULEX. 172x vs 1 core. 18.4x chemistry and 10.1x overall vs 32-core node (OpenFOAM) [R] |
| **Cai et al. 2026 (Fuel)** [27] | GPU stiff ODE solver, "fully analytical kinetics", CPU/GPU heterogeneous | not verified | not verified | analytic | 10–109 sp (search snippet only) | 75–180x vs 1 core. OpenFOAM 6.3–8.5x (snippet only, **unverified**) |
| **Ghioldi & Piscaglia 2024** [28] | Adaptive multi-block **explicit** | — | — | — | — | Up to 10x reactive CFD. Gain grows with mechanism size [R] |
| **KinetiX** (Danciu & Frouzakis 2025) [12] | (rates/thermo/transport generator, no integrator) | Thread per state | — | — | Ethanol 129 sp | GRI already spills about 404 B/thread at 255 registers. 129 sp spills about 2.3 KB and becomes memory-bound [R] |

**Notes**

- **Pele, in more detail [1][C].**
  - The current GPU CVODE path integrates *all cells of a box as one system* (`react(Box,…)`: `ncells = box.numPts()`). There is no per-cell CVODE mode on the GPU. The CPU path loops cells one at a time with `CVodeReInit`.
  - Per-cell alternatives exist: `ReactorRK64` (explicit, per-cell adaptive) and `ReactorBDF`. `ReactorBDF` is fixed-step BDF2/trapezoidal with GMRES and an analytic Jacobian. It aborts on the GPU for `NUM_SPECIES >= 55` [C].
  - The `custom_direct` GPU kernel launch is commented out in `ReactorCvodeCustomLinSolver.cpp`. CEPTR's `gjs.py` now writes `sgjsolve` stubs that call `amrex::Abort` [C]. The generated-Gauss-Jordan idea was the fastest in the old benchmark [2] but is no longer maintained upstream.
  - In [1], cells are batched into patches of 8³–64³, with load balancing on an "ODE grid" using the previous step's integrator work: −10–15% PeleLMeX time on Frontier [R].
  - Explicit (ARKODE) needed 196.3 steps vs 4.9 for implicit in the PeleLMeX regime [R].
- **Zero-RK [C].**
  - `zerork_reactor_manager.cpp` sorts reactors by `rc` (step count of the last solve) before cutting batches. With MPI it moves reactors between ranks weighted by `rc` or wall time, with an adaptive GPU/CPU weight (`initial_gpu_multiplier` = 8).
  - It shares GPUs between MPI ranks through MPS. **This is Option B as shipped code.**
  - The README cites no GPU paper. The CPU basis is McNenly et al. 2015 [9].
- **SUNDIALS batched linear solvers.** MAGMA dense with block-diagonal support. Ginkgo batched (`SUNLINEARSOLVER_GINKGOBATCH`, new in 7.5.0, "experimental") [30][R]. cuSolverSp batch QR (deprecated library [24]).
- **Atmospheric chemistry is the closest precedent for C.** KPP-generated Rosenbrock with fixed sparse LU, one cell per thread, runs in EMAC production [14]. Divergence from differing step counts was named as one of three main bottlenecks, together with memory (about 50 KB per cell) and register pressure [R].
- **OpenFOAM coupling.**
  - GPSODE [19] and Cai et al. [27] (Chen group) report OpenFOAM coupling.
  - DLBFoam [32] is CPU load balancing + reference mapping (10x). v1.1 adds a pyJac Jacobian (up to 250x vs standard OpenFOAM, per the repository) [R].
  - Moure, Surapaneni & Mira 2025 [33] couple a GPU stiff-chemistry library ("ChemInt") into Alya with workload distribution across CPU and GPU. Abstract not retrieved, numbers unverified.

---

## 3. The shared-step problem

**What is reported**

- **Pele/SUNDIALS [1].**
  - The step sequence of the batch is set by its stiffest cell, and total effort is set by the hardest cells.
  - Mitigations used:
    - per-species typical-value `atol`: about 25% faster PeleC flame on MI100, about 30% fewer GMRES iterations;
    - work-weighted ODE-grid load balancing: −10–15%.
  - Grouping cells with similar dynamics is listed as future work [R].
- **Zero-RK [C].**
  - Sort by previous step count, then batch: a cheap stiffness proxy, persistent across CFD steps.
  - Temperature is solved in a batch only if some member has `temp_delta > 0`.
  - Batches smaller than `n_reactors_min` = 128 go to the CPU.
- **CAMP [16].**
  - Solving many cells as one system: the iteration count is that of the slowest cell, and the global convergence reduction cost >50% of time (done on the CPU).
  - Per-cell blocks: 1.7x fewer iterations and 35x vs 17x speedup [R].
  - This is the clearest measured A-vs-C comparison I found (atmospheric, about 156 species, V100).
- **Divergence in per-state kernels (the cost of C) [5].**
  - Divergence measure: D = 1 − Σd_i/(32·max d_i), where d_i is the step count of lane i.
  - Radau IIA, GRI, Δt=1e-4 s: >75% of warps at D = 0.6–0.8, so about 2/3 of lanes idle [R].
  - At small Δt, D ≈ 0. Curtis et al. propose reordering IVPs by stiffness as future work.
- **Mitigations in per-state codes:**
  - *Atomic work queue*: a thread or warp fetches the next ODE when done. Coarse, because the unit is a whole warp [6][R].
  - *Bulk then sparse active list*: integrate all cells K steps per launch. Once the active count drops below about 1e4, integrate only the active list, using an index map with no data copy. About 500x for the chemistry routine in one case [18b][R].
  - *State detection + compaction* (GPSODE): 2x vs plain SEULEX [19][R].
  - *Hybrid CPU/GPU*: stiff cells on the CPU implicit solver, the rest explicit on the GPU [22][R].
  - *Cell agglomeration / reference mapping*: integrate one representative for similar cells [32][R]. Cuoci & Frassoldati use agglomeration for 1D flames (conference abstract only, not retrieved).

**How this maps to your measurements [I]**

- Your 31x→1445x overhead at 1% igniting states grows roughly with batch size. That is consistent with "cost = n × max-steps" versus "Σ steps".
- Sorting (B) bounds the waste per group but multiplies the about 1.7 ms per-step launch overhead by the number of groups. On the A30 under native Linux the overhead may be smaller than on WSL2. Measure it.
- For C, the analogue of A's waste is warp divergence, bounded by 32 lanes rather than by 1e5 cells. Sorting by last-step count before a launch, plus a work queue, should keep D low. Zero-RK's sort key works for both B and C.
- Cold states over tolerance in A come from the *averaged* WRMS norm.
  - SUNDIALS lets you replace an `N_Vector`'s operations. A `wrmsnorm` that returns the max over states of the per-state WRMS gives each state its own tolerance.
  - Steps are still shared, so cost stays high.
  - I did not find this done in Pele or Zero-RK. Pele relies on `typVals`.

---

## 4. Linear algebra

### 4.1 What codes use

| Approach | Used by | Evidence at 100–1000 species |
|---|---|---|
| Dense batched LU (MAGMA, cuBLAS getrfBatched) | Pele `magma_direct` [1], Zero-RK dense [C], accelerInt [5], TChem [11] | Best GPU option in Pele up to 88 sp [1]. At 621 sp: 3.1 MB/state and 2.7 ms/state (your numbers). O(n³) dominates |
| Batched sparse QR (cuSolverSp) | Pele `sparse_direct` [2], SUNDIALS batchQR | Deprecated [24]. Slower than MAGMA in [1]. Your measurement shows A^T A fill from the T row |
| Refactorization with a fixed pivot sequence (cuSolverRf batch) | Zero-RK sparse path [C] | Deprecated [24]. The concept (pattern, ordering and pivots fixed, numeric refactor only) is exactly KPP's |
| **Generated fixed-pattern LU, no pivoting** | KPP `KppDecomp` (in place, non-pivoting, sparse LU, fill-in precomputed, diagonal-Markowitz reordering) [13][C]. Pele's Gauss-Jordan (`sgjsolve`, now a stub) [2][C] | Production in KPP-CUDA (155 sp) [14] and CMAQ. No published combustion result >300 sp that I could find |
| cuDSS uniform batch | — | `CUDSS_CONFIG_UBATCH_SIZE/INDEX` since v0.6.0 [31][R]. No chemistry benchmark found. Small-matrix efficiency untested |
| Batched SuperLU_DIST (elimination tree levels, batched dense + scatter) | — (target: combustion and fusion batches) | "Orders of magnitude" faster than batched banded on A100 for medium sizes, <1/10 memory [23][R]. Review says about 10x vs MAGMA batched banded/dense on some combustion cases [R] |
| Ginkgo batched Krylov (BiCGSTAB, GMRES, Richardson) + batched Jacobi, block-Jacobi, ILU, ISAI | Pele (via SUNDIALS) [1][30][36] | Pele says it is useful mainly for mechanisms larger than those tested [1][R]. BiCGSTAB because the matrices are non-symmetric [36][R] |
| Adaptive sparse preconditioner + GMRES | Zero-RK CPU [9], Cantera ≥3.0 [35] | Pays off above about 100 species on CPU [34][R]. Zero-RK's preconditioner drops third-body and pressure-dependence terms [34][R] |
| Matrix-free GMRES, no preconditioner | Pele `GMRES` | Preferred only for DRM21. At least 10x slower than direct in the PeleLMeX regime [1][R]. Your 20k vs 413 iterations agree |

### 4.2 Specific issues

- **Dense T row/column.** Every code that factors keeps T in the system. KPP has no T, which is why its pure-sparse LU is easy.
  - The row is dense and the column is dense. With a fill-reducing ordering, T should be ordered **last**, so its row and column add O(n) entries and no fill elsewhere [I]. This is consistent with your MMD result of 18–27% fill.
  - QR cannot do this: A^T A is dense, as you measured.
- **Rank-one mass-fraction term (constant p).**
  - pyJac-v2 avoids it by choosing state variables Φ = {T, V, n_1…n_{Ns−1}} (constant p) or {T, P, n_k} (constant V). Its Jacobian sparsities are reported as 28.6–92.0% [7][R, abstract via search].
  - Cantera's `IdealGasMoleReactor` *drops* mole-fraction derivatives that "would make the Jacobian fully dense". It uses that matrix only as a preconditioner [35][R].
  - Zero-RK's preconditioner approximations reportedly work at constant volume only (Niemeyer's comment in [34]) [R].
  - For a direct solve you can keep the exact matrix as sparse + rank-one and use **Sherman–Morrison**: one extra triangular solve per factorization [I]. Or integrate in concentration/mole variables, as your kernel already does.
- **Third-body density.** Cantera exposes `skip-third-bodies` and `skip-falloff` derivative settings (default false) [35][R]. Zero-RK drops them in the preconditioner [34][R]. Your 25%→15% fill reduction at 621 species is the same trade.
  - With **Newton-based** methods (BDF, Radau) an approximate Jacobian only slows convergence.
  - With **classical Rosenbrock** it lowers the order and invalidates the error estimate. Use a **W-method** (order conditions hold for any matrix) [29][I, standard theory, Hairer–Wanner [37]].
- **Pivoting.**
  - KPP's LU is explicitly non-pivoting and returns a singularity flag [13][R]. Pele's Gauss-Jordan and cuSolverRf also reuse a fixed pivot order [C][24].
  - The iteration matrix I − hγJ is not diagonally dominant in general at large h. The practical guard is: detect a tiny or non-finite pivot, reject the step, and shrink h [I]. KPP's Rosenbrock integrators handle a singular matrix by retrying with a smaller step, though I did not verify the exact rule in the current docs.
  - Static ordering with T last and the diagonal preferred is the standard choice.
- **Approximate or lagged Jacobians.** CVODE reuses J across steps (Pele cannot use DVODE's per-cell reuse trick [2]). Rosenbrock evaluates J every step. W-methods allow J reuse across steps. That matters when J evaluation (27,829 reactions, PLOG) costs more than the LU [I].
- **Code generation vs schedule tables at 621 species [I].** At 18–27% fill on a 622×622 matrix there are about 70–105k factor entries and roughly a few million multiply-adds per LU (your 16–25x below dense, which is about 1.6e8 flops).
  - Straight-line generated code (KPP style) is fine at 21–114 species but will produce huge kernels and long compile times at 621.
  - Generate a compact **elimination schedule** (arrays of (target, pivot-row, multiplier) indices grouped by dependency level). A generic kernel then walks it. Levels give block-level parallelism.

---

## 5. Integrator choice

### 5.1 Evidence

- **Implicit RK vs exponential (GPU)** [5].
  - Radau IIA beat exp4 and exprb43 in all GPU cases. The exponential methods suffer from divergence in Arnoldi iterations.
  - CVODE stayed best on the CPU for large batches.
  - The authors recommend Rosenbrock and W-methods for future GPU work [R].
- **Rosenbrock vs explicit RK** [6]. L-stable ROS4 takes a small, almost constant number of steps outside the flame. RKF45 is stability-limited everywhere. ROS4 is 2.5x faster overall (GRI, 1 µs splitting step). A ROS4 step costs about 10 RHS evaluations-equivalent including the Jacobian and LU [R].
- **Stabilized explicit (RKC)** [4]. Good for moderately stiff chemistry and small Δt. Loses to implicit as stiffness or Δt grows (2.5x slower than 6-core VODE at a larger step) [R]. Pele's explicit ARKODE needed 40x more steps than implicit [1][R].
- **Atmospheric benchmarks** [38]. Rosenbrock solvers (RODAS, ROS4, and the new RODAS3/ROS3) "very well suited" when combined with efficient sparse matrix techniques. Sparse RODAS was most competitive at about 1% error in Part I [R]. This is why KPP and CMAQ default to Rosenbrock.
- **TrBDF2** (TChem) [11]. One-step, L-stable, second order, Newton per stage, per-sample adaptive step. A reasonable alternative if Newton with an approximate Jacobian is preferred over a W-method [R/I].
- **Extrapolation (SEULEX)** [19]. Works on GPU with active-set compaction. Higher memory per state (tableau) [I].

### 5.2 Which method where [I, from the above]

| Regime | Suggested | Why |
|---|---|---|
| Cold/frozen cells | Any L-stable one-step method takes 1–3 steps. Or skip by a source-norm/temperature test | Cheap. Skipping also removes them from divergence |
| Burning (stiff, near-equilibrium) | Rosenbrock-W, order 3 (ROS34PW2/PW3 [29]) or RODAS3/4 with exact J | Non-iterative, 1 LU per step. L-stable |
| Igniting (transient, many steps) | Same method. Sort these cells together (cost key) | Divergence is the cost to control |
| Mildly stiff, small CFD Δt | RKC, if profiling shows Jacobian/LU dominate | [4] |
| Tight tolerances (validation) | CPU CVODE/Radau reference | Order 3–4 Rosenbrock is efficient at 1e-3–1e-6 rtol, not much tighter |

Radau IIA needs one real and one complex n×n factorization per Jacobian update, more than Rosenbrock's one real LU. At 368/621 species, memory per state favours Rosenbrock or W-methods [I].

### 5.3 Thread mapping by mechanism size [I, anchored on reported limits]

The anchors:

- KinetiX: register spills already at GRI, memory-bound at 129 species for the RHS alone [12].
- KPP-CUDA: about 50 KB of stack per cell at 155 species [14].
- Your own kernel: limited by local memory.

| Mechanism | n+1 | Factor storage (exact) | Mapping | Notes |
|---|---|---|---|---|
| H2/CO 21/62 | 22 | ≤ 4 KB | Thread per state, SoA/interleaved layout (coalesced across the warp) | Matches the Curtis and KPP-CUDA designs. Sort by cost to reduce D |
| GRI 53/325 | 54 | 88% full ≈ 23 KB | Warp per state (lanes split reactions and LU row updates) or thread per state with interleaved global layout | Divergence per warp disappears with warp-per-state. Compare both, it is a good learning experiment |
| CRECK 114/1999 | 115 | Probably tens of KB (measure) | Warp or block per state, factors in shared memory if they fit | A30 offers up to about 164 KB shared memory per SM (GA100-class, check `cudaDevAttrMaxSharedMemoryPerBlockOptin`) |
| CRECK 368/14462 | 369 | Hundreds of KB | Block per state, factors in global memory (L2-resident if few states in flight) | Schedule-table LU with level parallelism |
| CRECK 621/27829 | 622 | 568–844 KB (your MMD numbers) + J + about 6 stage vectors | Block per state, **fixed pool of in-flight states** (persistent kernel + work queue) | 24 GB / about 1 MB gives about 2×10⁴ states resident at most, so 1e5–1e6 cells must stream through |

---

## 6. CFD/AMR coupling

- **Pele (AMReX) [1][C].**
  - Chemistry runs per box on device-resident data, with no gather to the host. Boxes are 8³–64³ cells.
  - A separate "ODE grid" redistributes chemistry work by the previous step's cost.
  - On Frontier, `advanceChemistry` took 15 s → 0.8 s per step with direct solvers (78M cells) [R].
  - The 2024 Pele paper reports scaling to >50 billion cells on 4096 nodes [3][R]. The exascale experience paper says most time goes to chemistry [R, via search]. I found no post-GPU chemistry fraction.
- **Zero-RK `cfd_plugin` [C].** The host API takes arrays of reactors from the CFD code. GPU ranks get more reactors (adaptive multiplier), MPS shares a GPU between ranks, and leftovers run on the CPU. This is the closest analogue to a Basilisk (CPU CFD + GPU chemistry) plugin.
- **Amdahl in practice.**
  - EMAC: kernel 20.4x but application 1.75x node-to-node [14][R].
  - GPSODE: chemistry 18.4x, overall 10.1x vs 32 cores [19][R].
  - Carreon et al.: chemistry up to 6x, overall 2–4.6x [18b][R].
  - Ghioldi & Piscaglia: up to 10x overall [28][R].
  - Expect transport and the gather/scatter to become the bottleneck after chemistry is accelerated [I]. Your "host repack is the e2e bottleneck" already shows this.
- **Basilisk.**
  - Basilisk's GPU grid supports only Cartesian and multigrid grids, no quadtrees or octrees. GPU loops cannot call external CPU libraries. Memory must be static. Single precision is the default [39][R].
  - So for adaptive octree runs the chemistry coupling must be **CPU gather → device → CPU scatter**: a `foreach()` packs the leaf cells into a pinned contiguous buffer, then copy, integrate, copy back and unpack [I].
  - Basilisk with OpenSMOKE++ chemistry by operator splitting is published (Cipriano, Caraccio, Frassoldati, Faravelli, Cuoci 2025, droplet combustion) [40]. I found no published GPU chemistry coupling for Basilisk.
- **Coupling recommendations [I].**
  - Pipeline in chunks so that packing chunk k+1 overlaps the integration of chunk k (streams + pinned memory).
  - Keep a per-cell cost field (last step count) as a Basilisk scalar so it moves with adaptation and MPI balancing. It is the sort key for both B and C (Zero-RK, Pele).
  - Skip cells with negligible source terms on the CPU before packing.
  - With several MPI ranks per GPU, use MPS (as Zero-RK does).

---

## 7. Open questions and risks

1. **600+ species per state in one kernel.** No verified precedent.
   - Risks: factor and Jacobian memory (≈1 MB/state) limits how many states can be in flight; RHS and Jacobian evaluation over 27,829 reactions with PLOG/falloff per step; block-level synchronization cost in the LU schedule; FP64 throughput.
   - Mitigations to test: a W-method with Jacobian reuse; dropped third-body terms in the iteration matrix only; level-scheduled LU; and, if needed, a hybrid where the 621 case uses A with your LU as the linear solver.
2. **Non-pivoting LU robustness** for combustion iteration matrices at large hγ. KPP's evidence is atmospheric. Combustion matrices have larger dynamic range. Build in pivot-magnitude monitoring and step rejection, and test on igniting states with the largest steps.
3. **Choice of state variables.** Concentration vs (T, V, n_k) vs mass fractions, and the constant-p rank-one term (Sherman–Morrison vs reformulation). This determines both sparsity and the conservation error of the splitting.
4. **Error norm and tolerances.** Per-state WRMS with per-species `atol`. How tolerances in C compare with OpenSMOKE's per-cell CPU solve, so the comparison is fair.
5. **Divergence control.** Whether sorting by last-step count is enough inside Basilisk, where the flame moves and refinement changes cells. Active-set compaction (Carreon, GPSODE) is the alternative.
6. **Precision.** CMAQ FP32 failed to converge [17]. MECCA FP32 worked [15]. Assume FP64 for combustion. The laptop (1:32) validates correctness only.
7. **Library churn.** cuSolverSp/Rf deprecated [24]. SUNDIALS Ginkgo batch is experimental [30]. Owning the LU kernel shields cuSMOKE from both.
8. **Unverified items.** The Cai et al. 2026 [27] and Moure et al. 2025 [33] numbers were not checked against the paper text. No Zero-RK GPU paper was found.

---

## 8. Suggested milestone order

Each step produces something the next one needs. The user writes the kernels; the plumbing and harness can be shared.

1. **M3.a Reference and test sets.**
   - CPU per-state reference integrator (OpenSMOKE, or CVODE per state, tight tolerances).
   - State sets dumped from a real Basilisk/OpenSMOKE run: cold, burning and igniting mixed in realistic proportions.
   - Metrics: per-state error, steps, wall time.
   - A stays as the GPU baseline (add per-species `atol` and the per-state max norm).
2. **M3.b Symbolic factorization at mechanism load.** Ordering (MMD/AMD on A+Aᵀ, T last; compare with diagonal Markowitz as in KPP), fill pattern, elimination schedule (straight-line code for ≤ about 120 species, tables above that). Validate on the CPU against dense LU, on real I − hγJ matrices.
3. **M3.c GPU fixed-pattern LU kernel**: thread per state, then warp per state. Wrap it as a batched custom `SUNLinearSolver` for A and compare with MAGMA dense (rebuild SUNDIALS with MAGMA) and, if possible, cuDSS uniform batch. This is the first payoff: a better A for 114–621 species.
4. **M3.d Per-state Rosenbrock-W kernel**, thread per state, H2/CO then GRI. Per-state step control and WRMS. Validate against M3.a. Measure divergence D as in Curtis et al. [5].
5. **M3.e Divergence control.** Sort by previous step count; persistent kernel + atomic work queue; optionally bulk→sparse active list. Compare with B (grouped CVODE) at equal accuracy.
6. **M3.f Warp/block per state for CRECK 114 and 368.** RHS reactions across lanes (reuse the Phase 1–2 kernels' reaction loop), LU levels across lanes, shared-memory factors where they fit.
7. **M3.g 621 feasibility.** Block per state with a pool of in-flight states, Jacobian reuse (W-method), third-body-dropped iteration matrix. Decision point: C, or A with your LU at 621.
8. **M4 Basilisk coupling.** Gather/scatter with pinned chunked pipelining, a cost field for sorting, MPI ranks + MPS, end-to-end timing against OpenSMOKE CPU.

---

## 9. References

All checked on 2026-10-26 against the page given. "Unverified" marks what I could not check.

1. C. J. Balos, M. Day, L. Esclapez, A. M. Felden, D. J. Gardner, M. Hassanaly, D. R. Reynolds, J. S. Rood, J. M. Sexton, N. T. Wimer, C. S. Woodward, "SUNDIALS time integrators for exascale applications with many independent systems of ordinary differential equations," *Int. J. High Perform. Comput. Appl.* 39(1):123–146, 2025. doi:10.1177/10943420241280060. arXiv:2405.01713 (https://arxiv.org/abs/2405.01713). Verified via Crossref and arXiv HTML.
2. PelePhysics documentation, "CVODE implementation in PelePhysics" (includes GPU timings). https://pelephysics.readthedocs.io/en/latest/CvodeInPP.html. Source: https://github.com/AMReX-Combustion/PelePhysics (`Source/Reactions/ReactorCvode.cpp`, `ReactorBDF.cpp`, `ReactorRK64.cpp`, `ReactorCvodeCustomLinSolver.cpp`, `Support/ceptr/ceptr/gjs.py`, development branch, read 2026-10-26).
3. M. T. Henry de Frahan et al., "The Pele Simulation Suite for Reacting Flows at Exascale," *Proc. SIAM PP24*, pp. 13–25, 2024. doi:10.1137/1.9781611977967.2 (DOI from a search-result BibTeX, not opened). Record: https://impact.ornl.gov/en/publications/the-pele-simulation-suite-for-reacting-flows-at-exascale/
4. K. E. Niemeyer, C.-J. Sung, "Accelerating moderately stiff chemical kinetics in reactive-flow simulations using GPUs," *J. Comput. Phys.* 256:854–871, 2014. doi:10.1016/j.jcp.2013.09.025. arXiv:1309.2710.
5. N. J. Curtis, K. E. Niemeyer, C.-J. Sung, "An investigation of GPU-based stiff chemical kinetics integration methods," *Combust. Flame* 179:312–324, 2017. doi:10.1016/j.combustflame.2017.02.005. arXiv:1607.03884.
6. C. P. Stone, A. T. Alferman, K. E. Niemeyer, "Accelerating finite-rate chemical kinetics with coprocessors: comparing vectorization methods on GPUs, MICs, and CPUs," *Comput. Phys. Commun.* 226:18–29, 2018. doi:10.1016/j.cpc.2018.01.015. arXiv:1608.05794 (full text read).
7. N. J. Curtis, K. E. Niemeyer, C.-J. Sung, "Using SIMD and SIMT vectorization to evaluate sparse chemical kinetic Jacobian matrices and thermochemical source terms," *Combust. Flame* 198:186–204, 2018. doi:10.1016/j.combustflame.2018.09.008. arXiv:1809.01029. Also pyJac v1: K. E. Niemeyer, N. J. Curtis, C.-J. Sung, *Comput. Phys. Commun.* 215:188–203, 2017, doi:10.1016/j.cpc.2017.02.004 (arXiv:1605.03262). accelerInt: https://github.com/SLACKHA/accelerInt. Thesis: N. Curtis, "Accelerating Reactive-Flow Simulations via Vectorized Chemical Kinetic Evaluation," PhD, UConn, 2019, https://digitalcommons.lib.uconn.edu/dissertations/2044
8. Zero-RK repository, https://github.com/LLNL/zero-rk (`applications/cfd_plugin/zerork_reactor_manager.cpp`, `reactor_nvector_serial_cuda.cu`, `cmake/gpu.cmake`, read 2026-10-26). No GPU paper found.
9. M. J. McNenly, R. A. Whitesides, D. L. Flowers, "Faster solvers for large kinetic mechanisms using adaptive preconditioners," *Proc. Combust. Inst.* 35(1):581–587, 2015. doi:10.1016/j.proci.2014.05.113 (verified via Crossref. Abstract not read).
10. TChem: https://github.com/sandialabs/TChem (README). K. Kim, O. Diaz-Ibarra, C. Safta, H. Najm, "TChem v3.0," Sandia report SAND2021-14064, 2021 (cited in README, not opened). Software paper dataset: K. Kim, O. H. Díaz-Ibarra, H. N. Najm, J. Zádor, C. Safta, "TChem: A performance portable parallel software toolkit for complex kinetic mechanisms," Mendeley Data, doi:10.17632/25prt5g35w.1, 2023. Journal article (believed to be *Comput. Phys. Commun.*) **unverified**.
11. TINES: https://github.com/sandialabs/tines (README. Citation gives a placeholder SAND number).
12. B. A. Danciu, C. E. Frouzakis, "KinetiX: A performance portable code generator for chemical kinetics and transport properties," arXiv:2411.02640v2, 2025. https://arxiv.org/abs/2411.02640
13. V. Damian, A. Sandu, M. Damian, F. Potra, G. R. Carmichael, "The kinetic preprocessor KPP — a software environment for solving chemical kinetics," *Comput. Chem. Eng.* 26(11):1567–1579, 2002. doi:10.1016/S0098-1354(02)00128-X. KPP docs: https://kpp.readthedocs.io/en/stable/ (pages `output/code_f90.html` and `input/kpp_commands.html`).
14. M. Alvanos, T. Christoudias, "GPU-accelerated atmospheric chemical kinetics in the ECHAM/MESSy (EMAC) Earth system model (version 2.52)," *Geosci. Model Dev.* 10:3679–3693, 2017. doi:10.5194/gmd-10-3679-2017 (full text read).
15. Sophocleous, Kirfel, Taraborrelli, Christoudias, "GPU-accelerated atmospheric chemical kinetics using single precision in the ECHAM/MESSy (EMAC) model v2.55 with MEDINA v2.0," EGUsphere preprint egusphere-2026-2389, 2026 (under review). https://egusphere.copernicus.org/preprints/2026/egusphere-2026-2389/ (first names not checked).
16. C. Guzman Ruiz et al., "Optimized thread-block arrangement in a GPU implementation of a linear solver for atmospheric chemistry mechanisms," *Comput. Phys. Commun.* 302:109240, 2024. arXiv:2405.17363 (full HTML read. Complete author list not transcribed).
17. D. Quevedo, K. Do, G. Delic, J. Rodríguez-Borbón, B. M. Wong, C. E. Ivey, "GPU Implementation of a Gas-Phase Chemistry Solver in the CMAQ Chemical Transport Model," *ACS ES&T Air* 2(2):226–235, 2025. doi:10.1021/acsestair.4c00181. https://pmc.ncbi.nlm.nih.gov/articles/PMC11833868
18. K. Spafford, J. Meredith, J. Vetter, J. Chen, R. Grout, R. Sankaran, "Accelerating S3D: A GPGPU case study," Euro-Par 2009 Workshops, LNCS 6043, pp. 122–131, 2010. doi:10.1007/978-3-642-14122-5_16 (via ORNL record and [5]'s bibliography).
    18b. A. Carreon, J. Singh, S. Sharma, S. Zhang, V. Raman, "A GPU-based Compressible Combustion Solver for Applications Exhibiting Disparate Space and Time Scales," arXiv:2510.23993, 2025 (page lists *Computers and Fluids*. Journal version not verified).
19. G. Dang, Y. Cai, T. Zhang, M. Zhang, R. Mao, H. Wang, Z. X. Chen, "GPSODE: A graphics processing unit-native extrapolation-based implicit stiff ordinary differential equation solver for reacting flow simulations," Mendeley Data, doi:10.17632/4wkk5bbd5j.1, 2026. Journal article **not found**. Numbers are from the dataset description.
20. C. P. Stone, R. L. Davis, "Techniques for solving stiff chemical kinetics on graphical processing units," *J. Propul. Power* 29(4):764–773, 2013. doi:10.2514/1.B34874 (Crossref. Content via [5] and [6]).
21. Y. Shi, W. H. Green, H.-W. Wong, O. O. Oluwole, "Redesigning combustion modeling algorithms for the GPU: chemical kinetic rate evaluation and ODE integration," *Combust. Flame* 158(5):836–847, 2011. doi:10.1016/j.combustflame.2011.01.024.
22. Y. Shi, W. H. Green, H.-W. Wong, O. O. Oluwole, "Accelerating multi-dimensional combustion simulations using GPU and hybrid explicit/implicit ODE integration," *Combust. Flame* 159(7):2388–2397, 2012. doi:10.1016/j.combustflame.2012.02.016 (DOI from [5]'s bibliography).
23. W. Boukaram, Y. Hong, Y. Liu, T. Shi, X. S. Li, "Batched sparse direct solver design and evaluation in SuperLU_DIST," *Int. J. High Perform. Comput. Appl.* 38(6):585–598, 2024. doi:10.1177/10943420241268200 (Crossref). Review: X. S. Li, Y. Liu, "Parallel Sparse and Data-Sparse Factorization-based Linear Solvers," arXiv:2602.14289, 2026.
24. NVIDIA cuSOLVER API reference (CUDA 13.x): "cuSolverSp is deprecated…", "cuSolverRf is deprecated…", recommends cuDSS. https://docs.nvidia.com/cuda/archive/13.0.3/cusolver/index.html
25. F. Sewerin, S. Rigopoulos, "A methodology for the integration of stiff chemical kinetics on GPUs," *Combust. Flame* 162(4):1375–1394, 2015. doi:10.1016/j.combustflame.2014.11.003 (via [5]'s bibliography. Publisher page returned 403).
26. M. Hassanaly, N. T. Wimer, A. Felden, L. Esclapez, J. Ream, M. T. Henry de Frahan, J. Rood, M. Day, "Symbolic construction of the chemical Jacobian of quasi-steady state (QSS) chemistries for Exascale computing platforms," arXiv:2405.05974, 2024.
27. Y. Cai, Y. Ban, G. Dang, T. Gong, H. Wang, F. Zhang, Z. X. Chen, "A GPU-accelerated stiff ODE solver for combustion CFD with fully analytical chemical kinetics and heterogeneous CPU/GPU integration," *Fuel* 408:137627, 2026. doi:10.1016/j.fuel.2025.137627 (metadata via Crossref. **Abstract and numbers unverified**: they come from a search snippet).
28. F. Ghioldi, F. Piscaglia, "A hybrid CPU-GPU paradigm to accelerate reactive CFD simulations," 2024. Polimi record https://re.public.polimi.it/handle/11311/1265362 (venue and DOI **unverified**. Content from the repository abstract via search).
29. J. Rang, L. Angermann, "New Rosenbrock W-methods of order 3 for partial differential algebraic equations of index 1," *BIT Numer. Math.* 45(4):761–787, 2005. doi:10.1007/s10543-005-0035-y (via PETSc TSROSWRA34PW2 docs).
30. SUNDIALS changelog (v7.5.0: `SUNLINEARSOLVER_GINKGOBATCH`, experimental). Latest 7.9.0. https://sundials.readthedocs.io/en/latest/Changelog_link.html
31. NVIDIA cuDSS release notes (v0.4.0 non-uniform batch, v0.6.0 uniform batch via `CUDSS_CONFIG_UBATCH_SIZE/INDEX`). https://docs.nvidia.com/cuda/archive/13.0.0/cudss/release_notes.html
32. B. Tekgül, P. Peltonen, H. Kahila, O. Kaario, V. Vuorinen, "DLBFoam: An open-source dynamic load balancing model for fast reacting flow simulations in OpenFOAM," *Comput. Phys. Commun.* 267:108073, 2021. doi:10.1016/j.cpc.2021.108073. Code: https://github.com/Aalto-CFD/DLBFoam
33. Á. Moure, A. Surapaneni, D. Mira, "Optimized workload distribution for GPU-accelerated combustion simulations in heterogeneous CPU–GPU architectures," *Comput. Fluids* 302:106846, 2025. doi:10.1016/j.compfluid.2025.106846 (Crossref metadata only. **Content unverified**). Related CPU work: G. Ramírez-Miranda et al., "Dynamic load balance of chemical source term evaluation in high-fidelity combustion simulations," arXiv:2210.07364.
34. Cantera enhancements issue #47 (discussion of Zero-RK/adaptive preconditioning, benchmarks by contributors). https://github.com/Cantera/enhancements/issues/47. Forum-level source.
35. Cantera documentation: `IdealGasMoleReactor` approximate Jacobian (header docs, 3.1/3.2), https://cantera.org/3.2/cxx/d6/db3/IdealGasMoleReactor_8h_source.html. Derivative settings `skip-third-bodies`/`skip-falloff`, https://cantera.org/3.0/doxygen/html/d9/d08/group__derivGroup.html. Related paper: A. S. Walker, R. L. Speth, K. E. Niemeyer, "Generalized preconditioning for accelerating simulations with large kinetic models," *Proc. Combust. Inst.* 39, 2023, doi:10.1016/j.proci.2022.07.256 (bibliographic record only, https://par.nsf.gov/biblio/10381155).
36. I. Aggarwal, A. Kashi, P. Nayak, C. J. Balos, C. S. Woodward, H. Anzt, "Batched Sparse Iterative Solvers for Computational Chemistry Simulations on GPUs," ScalA 2021, pp. 35–43. doi:10.1109/ScalA54577.2021.00010. Also P. Nguyen, P. Nayak, H. Anzt, "Porting Batched Iterative Solvers onto Intel GPUs with SYCL," SC-W 2023, arXiv:2308.08417. Also H. Anzt, J. Dongarra, G. Flegar, E. S. Quintana-Ortí, "Batched Gauss-Jordan elimination for block-Jacobi preconditioner generation on GPUs," PMAM 2017, doi:10.1145/3026937.3026940.
37. E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996. doi:10.1007/978-3-642-05221-7.
38. A. Sandu, J. G. Verwer, J. G. Blom, E. J. Spee, G. R. Carmichael, F. A. Potra, "Benchmarking stiff ODE solvers for atmospheric chemistry problems II: Rosenbrock solvers," *Atmos. Environ.* 31(20):3459–3472, 1997. doi:10.1016/S1352-2310(97)83212-8 (Crossref. Findings from abstract-level sources).
39. Basilisk GPU grid documentation, `src/grid/gpu/grid.h`. https://basilisk.fr/src/grid/gpu/grid.h
40. E. Cipriano, A. Caraccio, A. Frassoldati, T. Faravelli, A. Cuoci, "Coupling volume-of-fluid and chemical kinetics for direct numerical simulations of droplet combustion," 2025. Polimi record https://re.public.polimi.it/handle/11311/1301038 (journal reported as *Int. J. Heat Mass Transfer*. **Journal/DOI unverified**, record returned 403).

Also consulted, not cited above: J. C. Linford, J. Michalakes, M. Vachharajani, A. Sandu, "Multi-core acceleration of chemical kinetics for simulation and prediction," SC09, 2009 (three-stage Rosenbrock on GPU, 2.7x FP64 vs 8 Xeon cores, UCAR record https://impacts.ucar.edu/en/publications/multi-core-acceleration-of-chemical-kinetics-for-simulation-and-p/. Venue not opened). NCAR MICM has a CUDA Rosenbrock solver (https://micm.readthedocs.io). Its GPU cell mapping is **unverified**.
