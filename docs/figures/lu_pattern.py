#!/usr/bin/env python3
"""Spy plots of the batch-reactor Jacobian and its LU fill (figure of cusmoke-design.tex).

    build/test_jacobian_fd tests/kinetics/gri30/kinetics-compiled --states 1 --mtx DIR
    python3 docs/figures/lu_pattern.py DIR/gri30.mtx docs/figures/lu_pattern_gri30.pdf

Reads the pattern of jacobian_pattern(Exact) and the minimum-degree order that
test_jacobian_fd writes, repeats symbolic_lu's row-by-row fill (no pivoting) on
B = P A P^T, checks nnz(L+U) against the count in the .order file, and draws
A, B and L+U with the fill entries marked.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io


def symbolic_fill(rows):
    """rows[i]: set of columns of row i of B. Returns the rows of L+U."""
    n = len(rows)
    lu = []
    for i in range(n):
        r = set(rows[i])
        k = 0
        while True:  # merge the U part of every row k < i present in row i, in increasing k
            lower = sorted(c for c in r if k <= c < i)
            if not lower:
                break
            k = lower[0]
            r |= {c for c in lu[k] if c > k}
            k += 1
        lu.append(r)
    return lu


def main(mtx, order_file, out):
    A = scipy.io.mmread(mtx).tocsr()
    n = A.shape[0]
    with open(order_file) as f:
        vals = [int(x) for x in f.read().split()]
    nnz_lu_ref, perm = vals[0], vals[2:]
    assert len(perm) == n
    iperm = np.empty(n, dtype=int)
    iperm[perm] = np.arange(n)
    rowsA = [set(A.indices[A.indptr[i]:A.indptr[i + 1]]) | {i} for i in range(n)]
    rowsB = [{int(iperm[c]) for c in rowsA[perm[i]]} for i in range(n)]
    lu = symbolic_fill(rowsB)
    nnz_lu = sum(len(r) for r in lu)
    assert nnz_lu == nnz_lu_ref, (nnz_lu, nnz_lu_ref)
    nat = symbolic_fill(rowsA)

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7))
    def spy(a, rows, title, base=None):
        ii = [i for i, r in enumerate(rows) for c in r]
        jj = [c for r in rows for c in r]
        if base is None:
            a.scatter(jj, ii, s=3.2, marker="s", c="#1f4e79", linewidths=0)
        else:
            orig = [(i, c) for i, r in enumerate(rows) for c in r if c in base[i]]
            fill = [(i, c) for i, r in enumerate(rows) for c in r if c not in base[i]]
            a.scatter([c for _, c in orig], [i for i, _ in orig], s=3.2, marker="s",
                      c="#1f4e79", linewidths=0, label="entries of $B$")
            a.scatter([c for _, c in fill], [i for i, _ in fill], s=3.2, marker="s",
                      c="#d1495b", linewidths=0, label="fill-in")
            a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=7, markerscale=3, frameon=False)
        a.set_xlim(-1, n)
        a.set_ylim(n, -1)
        a.set_aspect("equal")
        a.set_title(title, fontsize=9)
        a.tick_params(labelsize=7)
    nnzA = sum(len(r) for r in rowsA)
    spy(ax[0], rowsA, f"$J$, natural order (nnz {nnzA})")
    spy(ax[1], rowsB, f"$B = PJP^T$, minimum degree")
    spy(ax[2], lu, f"$L+U$ of $B$ (nnz {nnz_lu}; natural order: {sum(len(r) for r in nat)})", base=rowsB)
    fig.tight_layout()
    fig.savefig(out)
    print(f"n {n}, nnz(J) {nnzA}, nnz(L+U) {nnz_lu} (min degree), "
          f"{sum(len(r) for r in nat)} (natural)")


if __name__ == "__main__":
    mtx, out = sys.argv[1], sys.argv[2]
    main(mtx, mtx[:-4] + ".order", out)
