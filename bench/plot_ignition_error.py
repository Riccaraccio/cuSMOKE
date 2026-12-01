#!/usr/bin/env python3
"""Ignition-delay error of cuSMOKE against OpenSMOKE++'s BatchReactor, per case.

    bench/plot_ignition_error.py --out FIG.png VARIABLE_DIR:FROZEN_DIR:LABEL [...]
        [--tight TIGHT_DIR:LABEL] [--criterion "T(delta)"] [--rtol 1e-7]

Each run DIR holds compare.csv (bench/plot_ignition_map.py). One row per
mechanism (LABEL), one column per pressure; x is 1000/T0 (T0 on the top axis),
y is |cuSMOKE / OpenSMOKE++ - 1| on a log axis. Variable rho and cp in colour,
one series per phi; the frozen-per-interval run of the same map (FROZEN_DIR,
"-" for none) as grey hollow markers. --tight adds, to the row of that LABEL,
OpenSMOKE++'s own error at the map's tolerances: |OSM / OSM_tight - 1|, with
OSM_tight from TIGHT_DIR (the same cases at tighter tolerances). Cases where a
tool finds no ignition are left out; an error below the axis floor is drawn on
it. docs/batchreactor.md.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_bench as pb  # noqa: E402  (palette, axis style)

FLOOR = 1e-9


def read(d):
    path = os.path.join(d, "compare.csv")
    if not os.path.exists(path):
        sys.exit(f"no {path}: run bench/plot_ignition_map.py {d} first")
    return pd.read_csv(path)


def rel(t, c, num="cusmoke", den="opensmoke"):
    """|num / den - 1| where both found an ignition, else NaN."""
    a, b = t[f"{c}_{num}"], t[f"{c}_{den}"]
    ok = (a > 0) & (b > 0)
    return (a / b - 1.).abs().where(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="VARIABLE_DIR:FROZEN_DIR:LABEL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tight", default="", help="TIGHT_DIR:LABEL")
    ap.add_argument("--criterion", default="T(delta)")
    ap.add_argument("--rtol", type=float, default=1e-7, help="drawn as a dotted line")
    a = ap.parse_args()
    c = a.criterion

    rows = []
    for r in a.runs:
        var, frozen, label = r.split(":", 2)
        rows.append((label, read(var), None if frozen == "-" else read(frozen)))
    tight = None
    if a.tight:
        d, label = a.tight.rsplit(":", 1)
        tight = (label, read(d))
    phis = sorted(set().union(*(set(v.phi) for _, v, _ in rows)))
    ps = sorted(set().union(*(set(v.P_atm) for _, v, _ in rows)))

    fig, axes = plt.subplots(len(rows), len(ps), figsize=(3.2 * len(ps) + 0.6, 2.8 * len(rows) + 1.0),
                             facecolor=pb.SURFACE, sharex=True, sharey=True, squeeze=False)
    for i, (label, var, frozen) in enumerate(rows):
        for j, p in enumerate(ps):
            ax = axes[i][j]
            pb.style(ax, "1000 / T0 [1/K]" if i == len(rows) - 1 else "",
                     f"{label}\n|cuSMOKE / OpenSMOKE++ − 1|" if j == 0 else "")
            ax.set_yscale("log")
            ax.set_ylim(FLOOR * 0.6, 3e-2)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=12))
            ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax.grid(True, which="minor", axis="y", color=pb.GRID, linewidth=0.3)
            ax.axhline(a.rtol, color=pb.TEXT2, linewidth=0.8, linestyle=":")
            if i == 0 and j == len(ps) - 1:
                ax.text(0.99, a.rtol * 1.3, "rtol", transform=ax.get_yaxis_transform(), ha="right",
                        va="bottom", fontsize=7, color=pb.TEXT2)
            if i == 0:
                ax.set_title(f"{p:g} atm", color=pb.TEXT, fontsize=10)
            if frozen is not None:
                s = frozen[frozen.P_atm == p]
                ax.plot(1000. / s.T0, rel(s, c).clip(lower=FLOOR), linestyle="none", marker="o",
                        markersize=4.5, markerfacecolor="none", markeredgecolor=pb.TEXT2,
                        markeredgewidth=0.8, alpha=0.7)
            for k, phi in enumerate(phis):
                s = var[(var.phi == phi) & (var.P_atm == p)].sort_values("T0")
                ax.plot(1000. / s.T0, rel(s, c).clip(lower=FLOOR), color=pb.SERIES[k], linewidth=1.0,
                        marker=pb.MARKERS[k], markersize=4.5, markeredgewidth=0.0)
            if tight is not None and tight[0] == label:
                t = tight[1][tight[1].P_atm == p]
                if len(t):
                    m = t.merge(var, on=["phi", "P_atm", "T0"], suffixes=("_tight", ""))
                    own = rel(m, c, num="opensmoke", den="opensmoke_tight")
                    ax.plot(1000. / m.T0, own.clip(lower=FLOOR), linestyle="none", marker="x",
                            markersize=6, color=pb.TEXT, markeredgewidth=1.2)
            if i == 0:
                inv = lambda x: 1000. / np.maximum(x, 1e-6)  # noqa: E731
                top = ax.secondary_xaxis("top", functions=(inv, inv))
                top.set_ticks([700, 800, 1000, 1300])
                top.tick_params(colors=pb.TEXT2, labelsize=7, width=0.6)
                top.spines["top"].set_visible(False)

    handles = [plt.Line2D([], [], color=pb.SERIES[k], marker=pb.MARKERS[k], linewidth=1.0, markersize=4.5,
                          markeredgewidth=0.0) for k in range(len(phis))]
    labels = [f"variable ρ, cp, φ = {phi:g}" for phi in phis]
    if any(f is not None for _, _, f in rows):
        handles.append(plt.Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                                  markeredgecolor=pb.TEXT2, markersize=4.5))
        labels.append("frozen per 5 K interval, all φ")
    if tight is not None:
        handles.append(plt.Line2D([], [], linestyle="none", marker="x", color=pb.TEXT, markersize=6))
        labels.append("OpenSMOKE++ itself: map tolerances against tight")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8,
               labelcolor=pb.TEXT2, bbox_to_anchor=(0.5, 0.0))
    what = {"T(delta)": "T0 + 400 K", "T(slope)": "largest dT/dt"}.get(c, c)
    fig.suptitle(f"Ignition delay ({what}): cuSMOKE (GPU) against OpenSMOKE++ BatchReactor (CPU)",
                 color=pb.TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.out, dpi=150, facecolor=pb.SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
