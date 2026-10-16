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
