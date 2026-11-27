#!/usr/bin/env python3
"""M3.9: the ignition-delay map of bench/ignition_map.sh, cuSMOKE (GPU) against
OpenSMOKE++'s BatchReactor.

    bench/plot_ignition_map.py <out-dir> [--criterion "T(delta)"]

Writes into <out-dir>:
  compare.csv      every case: phi, P, T0 and each criterion's delay from both
                   tools, with the relative difference
  summary.txt      per criterion: largest and median |relative difference|
  ignition_map.png log tau against 1000/T0, one panel per pressure, one color
                   per phi; OpenSMOKE++ as lines, cuSMOKE as markers
The time of the largest T is left out: at constant pressure T creeps up to
equilibrium after ignition, so where its maximum falls is rounding noise.
"""
import argparse
import glob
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


def read_columns(path):
    """An OpenSMOKE++ OutputFileColumns file as a DataFrame, 'name(i)' -> 'name'."""
    with open(path) as f:
        names = [h.rsplit("(", 1)[0] for h in f.readline().split()]
    return pd.DataFrame(np.loadtxt(path, skiprows=1, ndmin=2), columns=names)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--criterion", default="T(delta)",
                    help="the delay drawn: T(delta) (T0 + 400 K), T(slope), OH(slope), OH(max)")
    a = ap.parse_args()

    cu = read_columns(os.path.join(a.out, "cusmoke", "ParametricAnalysisIDT.out"))
    meta = read_columns(os.path.join(a.out, "cusmoke", "cuSMOKE.out"))
    cu["phi"], cu["P_atm"] = meta["phi[-]"], meta["P0[Pa]"] / 101325.
    crit = [c for c in cu.columns if c.startswith("tau_") and c != "tau_T(max)[s]"]

    rows = []
    for d in sorted(glob.glob(os.path.join(a.out, "opensmoke", "phi*_P*"))):
        phi, p = os.path.basename(d)[3:].split("_P")
        osm = read_columns(os.path.join(d, "Output", "ParametricAnalysisIDT.out"))
        mine = cu[np.isclose(cu.phi, float(phi)) & np.isclose(cu.P_atm, float(p))].reset_index()
        if len(mine) != len(osm) or not np.allclose(mine["T0[K]"], osm["T0[K]"]):
            sys.exit(f"{d}: the T0 points differ from cuSMOKE's")
        for i in range(len(osm)):
            r = {"phi": float(phi), "P_atm": float(p), "T0": osm["T0[K]"][i]}
            for c in crit:
                name = c[4:-3]
                r[f"{name}_opensmoke"], r[f"{name}_cusmoke"] = osm[c][i], mine[c][i]
                r[f"{name}_rel"] = (mine[c][i] / osm[c][i] - 1.) if osm[c][i] > 0 else np.nan
            rows.append(r)
    if not rows:
        sys.exit("no OpenSMOKE++ results in " + os.path.join(a.out, "opensmoke"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "compare.csv"), index=False)

    names = [c[4:-3] for c in crit]
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(f"{len(t)} reactors; |cuSMOKE / OpenSMOKE++ - 1| per criterion "
                "(cases where OpenSMOKE++ finds no ignition left out)\n")
        for n in names:
            r = t[f"{n}_rel"].abs().dropna()
            none = int((t[f"{n}_opensmoke"] <= 0).sum()) + int((t[f"{n}_cusmoke"] <= 0).sum())
            f.write(f"  {n:12s} largest {r.max():.2e}  median {r.median():.2e}  "
                    f"(no ignition: {none} delays of {2 * len(t)})\n")
        # Disagreements above 1%, with the T0 + 400 K delays for context. A
        # slope criterion at ~1e-12 s is OpenSMOKE++'s finite difference over
        # its first solver steps (@MinimumTimeInterval 1e-12 s by default),
        # not the ignition; cuSMOKE's first sample is later (--dt-first).
        for n in names:
            bad = t[t[f"{n}_rel"].abs() > 0.01]
            for _, r in bad.iterrows():
                f.write(f"  > 1%: {n} at phi {r.phi:g}, {r.P_atm:g} atm, T0 {r.T0:g} K: OpenSMOKE++ "
                        f"{r[f'{n}_opensmoke']:.4g} s, cuSMOKE {r[f'{n}_cusmoke']:.4g} s "
                        f"(T0 + 400 K: {r['T(delta)_opensmoke']:.4g} and {r['T(delta)_cusmoke']:.4g} s)\n")
    print(open(os.path.join(a.out, "summary.txt")).read(), end="")

    # The map.
    if a.criterion not in names:
        sys.exit(f"--criterion: one of {names}")
    ps, phis = sorted(t.P_atm.unique()), sorted(t.phi.unique())
    fig, axes = plt.subplots(1, len(ps), figsize=(3.3 * len(ps) + 0.6, 3.6), facecolor=pb.SURFACE,
                             sharey=True, squeeze=False)
    for ax, p in zip(axes[0], ps):
        pb.style(ax, "1000 / T0 [1/K]", "ignition delay [s]" if p == ps[0] else "")
        ax.set_yscale("log")
        for k, phi in enumerate(phis):
            s = t[(t.P_atm == p) & (t.phi == phi)].sort_values("T0")
            # A delay of 0 is no ignition before the end time: NaN breaks the line there.
            col = pb.SERIES[k]
            tau = s[f"{a.criterion}_opensmoke"]
            ax.plot(1000. / s.T0, tau.where(tau > 0), color=col, linewidth=1.6)
            tau = s[f"{a.criterion}_cusmoke"]
            ax.plot(1000. / s.T0, tau.where(tau > 0), linestyle="none",
                    marker=pb.MARKERS[k], markersize=6, markerfacecolor="none", markeredgecolor=col,
                    markeredgewidth=1.2)
        ax.set_title(f"{p:g} atm", color=pb.TEXT, fontsize=10)
        ax.grid(True, which="minor", axis="y", color=pb.GRID, linewidth=0.3)
    handles = [plt.Line2D([], [], color=pb.SERIES[k], marker=pb.MARKERS[k], markerfacecolor="none",
                          linewidth=1.6, markersize=6) for k in range(len(phis))]
    handles += [plt.Line2D([], [], color=pb.TEXT2, linewidth=1.6),
                plt.Line2D([], [], color=pb.TEXT2, marker="o", markerfacecolor="none",
                           linestyle="none")]
    labels = [f"φ = {phi:g}" for phi in phis] + ["OpenSMOKE++ BatchReactor (CPU)",
                                                   "cuSMOKE, option C (GPU)"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               labelcolor=pb.TEXT2, bbox_to_anchor=(0.5, 0.0))
    what = {"T(delta)": "T0 + 400 K", "T(slope)": "largest dT/dt"}.get(a.criterion, a.criterion)
    fig.suptitle(f"Ignition delay ({what}), constant pressure", color=pb.TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = os.path.join(a.out, "ignition_map.png")
    fig.savefig(path, dpi=150, facecolor=pb.SURFACE)
    print("wrote", path)


if __name__ == "__main__":
    main()
