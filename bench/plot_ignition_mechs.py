#!/usr/bin/env python3
"""Ignition-delay maps of several mechanisms on the same axes (bench/ignition_map.sh
runs on the same grid, each already through bench/plot_ignition_map.py).

    bench/plot_ignition_mechs.py --out FIG.png DIR:LABEL [DIR:LABEL ...] [--criterion "T(delta)"]

One panel per (phi, P): rows phi, columns P. One color per mechanism;
OpenSMOKE++'s BatchReactor as lines, cuSMOKE (GPU) as markers. Delays a tool
did not find (no ignition before the end time) break its curve.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_bench as pb  # noqa: E402  (palette, axis style)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="DIR:LABEL, DIR holding compare.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--criterion", default="T(delta)")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    runs = []
    for r in a.runs:
        d, label = r.rsplit(":", 1)
        path = os.path.join(d, "compare.csv")
        if not os.path.exists(path):
            sys.exit(f"no {path}: run bench/plot_ignition_map.py {d} first")
        runs.append((label, pd.read_csv(path)))
    c = a.criterion
    phis = sorted(set().union(*(set(t.phi) for _, t in runs)))
    ps = sorted(set().union(*(set(t.P_atm) for _, t in runs)))

    fig, axes = plt.subplots(len(phis), len(ps), figsize=(3.0 * len(ps) + 0.6, 2.6 * len(phis) + 0.8),
                             facecolor=pb.SURFACE, sharex=True, sharey=True, squeeze=False)
    for i, phi in enumerate(phis):
        for j, p in enumerate(ps):
            ax = axes[i][j]
            pb.style(ax, "1000 / T0 [1/K]" if i == len(phis) - 1 else "",
                     f"φ = {phi:g}\nignition delay [s]" if j == 0 else "")
            ax.set_yscale("log")
            ax.grid(True, which="minor", axis="y", color=pb.GRID, linewidth=0.3)
            if i == 0:
                ax.set_title(f"{p:g} atm", color=pb.TEXT, fontsize=10)
            for k, (_, t) in enumerate(runs):
                s = t[(t.phi == phi) & (t.P_atm == p)].sort_values("T0")
                col = pb.SERIES[k]
                # A delay of 0 is no ignition before the end time: NaN breaks the line there.
                tau = s[f"{c}_opensmoke"]
                ax.plot(1000. / s.T0, tau.where(tau > 0), color=col, linewidth=1.6)
                tau = s[f"{c}_cusmoke"]
                ax.plot(1000. / s.T0, tau.where(tau > 0), linestyle="none",
                        marker=pb.MARKERS[k], markersize=5, markerfacecolor="none",
                        markeredgecolor=col, markeredgewidth=1.1)
            # T0 on a secondary axis along the top row, for reading the NTC.
            if i == 0:
                inv = lambda x: 1000. / np.maximum(x, 1e-6)  # noqa: E731
                top = ax.secondary_xaxis("top", functions=(inv, inv))
                top.set_ticks([700, 800, 1000, 1300])
                top.tick_params(colors=pb.TEXT2, labelsize=7, width=0.6)
                top.spines["top"].set_visible(False)
    handles = [plt.Line2D([], [], color=pb.SERIES[k], marker=pb.MARKERS[k], markerfacecolor="none",
                          linewidth=1.6, markersize=5) for k in range(len(runs))]
    handles += [plt.Line2D([], [], color=pb.TEXT2, linewidth=1.6),
                plt.Line2D([], [], color=pb.TEXT2, marker="o", markerfacecolor="none", linestyle="none")]
    labels = [label for label, _ in runs] + ["OpenSMOKE++ BatchReactor (CPU)", "cuSMOKE, option C (GPU)"]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8,
               labelcolor=pb.TEXT2, bbox_to_anchor=(0.5, 0.0))
    what = {"T(delta)": "T0 + 400 K", "T(slope)": "largest dT/dt"}.get(c, c)
    fig.suptitle(a.title or f"Ignition delay ({what}), constant pressure", color=pb.TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out, dpi=150, facecolor=pb.SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
