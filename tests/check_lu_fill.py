#!/usr/bin/env python3
"""Fill-in and factorization FLOPs of the M3.4 symbolic LU against SciPy's SuperLU.

    test_jacobian_fd <kinetics-folder> --mtx DIR      # writes DIR/<mech>.mtx, DIR/<mech>.order
    python3 tests/check_lu_fill.py DIR/<mech>.mtx [...]

<mech>.mtx is I - 1e-6 J of one state in the pattern of jacobian_pattern(Exact);
<mech>.order holds nnz(L+U) and factor FLOPs of symbolic_lu with
minimum_degree_order, then that order (perm[new] = old), one per line.

Only the pattern of the file is used: its values include exact zeros (finite
differences that do not resolve an entry), which SciPy's sparse arithmetic
drops, so every entry gets a random value instead, diagonally dominant so
that diagonal pivots are safe. For each matrix, SuperLU with diagonal pivots only (diag_pivot_thresh = 0,
SymmetricMode), counting nnz(L + U) with the unit diagonal of L once:
  ours           B = P A P^T in our order, natural order in SuperLU: must
                 reproduce symbolic_lu's count and FLOPs exactly
  ours (B+B^T)   the same on the structure of B + B^T: what a symmetric
                 symbolic factorization would cost
  MMD_AT_PLUS_A  SuperLU's own minimum degree on A + A^T
  COLAMD         SuperLU's default ordering
Factor FLOPs = sum_k l_k (1 + 2 u_k), l_k / u_k the strictly lower / upper
entries of column / row k: the count LuSymbolic::factor_flops uses.
"""
import sys

import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def factor(m, permc):
    lu = sla.splu(sp.csc_matrix(m), permc_spec=permc, diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
    n = m.shape[0]
    L, U = lu.L.tocsc(), lu.U.tocsr()
    l = np.diff(L.indptr) - 1          # strictly lower per column (unit diagonal stored)
    u = np.diff(U.indptr) - 1          # strictly upper per row
    return L.nnz + U.nnz - n, int(np.sum(l * (1 + 2 * u)))


def main(paths):
    ok = True
    for path in paths:
        a = sp.csr_matrix(scipy.io.mmread(path))
        n = a.shape[0]
        rng = np.random.default_rng(1)
        a.data = rng.uniform(-1., 1., a.nnz)
        rowsum = np.asarray(abs(a).sum(axis=1)).ravel()
        a = a + sp.diags(1. + rowsum)
        with open(path[:-4] + ".order") as f:
            vals = [int(v) for v in f.read().split()]
        ours, perm = vals[:2], np.array(vals[2:])
        b = a[perm][:, perm]
        # Structure of B + B^T: the transpose enters with small values (not
        # tiny ones, whose products underflow to exact zeros that SciPy drops).
        bs = b + 1e-3 * (abs(b.T) > 0)
        rows = [("ours", factor(b, "NATURAL")), ("ours (B+B^T)", factor(bs, "NATURAL")),
                ("MMD_AT_PLUS_A", factor(a, "MMD_AT_PLUS_A")), ("COLAMD", factor(a, "COLAMD"))]
        print(f"{path}: n {n}, nnz(A) {a.nnz}, symbolic_lu nnz(L+U) {ours[0]}, factor flops {ours[1]}")
        for name, (nnz, flops) in rows:
            print(f"  {name:14s} nnz(L+U) {nnz:8d}  factor flops {flops:12d}")
        if rows[0][1][0] != ours[0] or rows[0][1][1] != ours[1]:
            print("  MISMATCH: SuperLU on our order and structure differs from symbolic_lu")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
