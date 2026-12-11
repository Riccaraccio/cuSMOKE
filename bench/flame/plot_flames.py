#!/usr/bin/env python3
"""Quick plots of A30 premixed-flame runs (docs/premixed-flame.md), one PNG each.

    python3 bench/flame/plot_flames.py <results-dir> [<results-dir> ...] [--out DIR]

A results dir holds <case>/<run>/ folders written by run_flame.sh
(bench/results/flame_a30_<job>/). Runs of the same case from several dirs are
merged. Charts:
  time_<case>.png       wall time per run, split into chemistry (rates of the
                        residual + split-Jacobian blocks), transport, and the rest
  cost_per_point.png    CPU cost per point of the rates and of transport in the
                        `cpu` runs, against the number of species (log-log)
  agreement_<case>.png  per species: largest |Y - Y_cpu| against the species'
                        peak mass fraction, each run against the `cpu` run
  soot_<case>.png       PAH and soot mass fractions along the flame, every run
                        (cases with Solution.soot.out only)
"""
import argparse
import os
import re
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(here))
import plot_bench as pb  # noqa: E402  (style, palette)
import summarize  # noqa: E402  (timers of a run)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

RUNS = ["cpu", "split-cpu", "gpu-warp", "split-gpu", "gpu-thread", "split-gpujac"]
RUN_COLOR = {r: pb.SERIES[i] for i, r in enumerate(RUNS)}
RUN_MARKER = {r: pb.MARKERS[i] for i, r in enumerate(RUNS)}
SPECIES = {"hydrogen": 21, "gri30": 53, "creck2003_c1c3_ht_114": 114,
           "creck2003_tot_ht_368": 368, "creck2003_tot_ht_lt_soot_nox_621": 621}
CASE_TITLE = {
    "creck2003_tot_ht_368": "CRECK 368, CH4/air φ 1",
    "creck2003_tot_ht_lt_soot_nox_621": "CRECK 621, n-heptane/air φ 1, soot",
    "c2h4_rich_621": "CRECK 621, C2H4/air φ 2.34, soot",
}


def title(case):
    return CASE_TITLE.get(case, pb.SHORT.get(case, case))


def collect(dirs):
    """{case: {run: path}}, later dirs override earlier ones."""
    found = {}
    for d in dirs:
        for case in sorted(os.listdir(d)):
            cdir = os.path.join(d, case)
            if not os.path.isdir(cdir):
                continue
            for run in sorted(os.listdir(cdir)):
                rdir = os.path.join(cdir, run)
                if os.path.exists(os.path.join(rdir, "run.log")):
                    found.setdefault(case, {})[run] = rdir
    return found


def ordered(runs):
    return [r for r in RUNS if r in runs] + sorted(r for r in runs if r not in RUNS)


def read_table(path):
    with open(path) as f:
        header = [re.sub(r"\(\d+\)$", "", h) for h in f.readline().split()]
    return header, np.loadtxt(path, skiprows=1, ndmin=2)


def heading(fig, main, sub):
    H = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / H, main, ha="left", va="top", fontsize=11.5, color=pb.TEXT,
             fontweight="bold")
    fig.text(0.01, 1 - 0.42 / H, sub, ha="left", va="top", fontsize=8, color=pb.TEXT2)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=160, facecolor=pb.SURFACE)
    plt.close(fig)
    print(path)


def plot_time(case, runs, out):
    rows = []
    for r in ordered(runs):
        t = summarize.parse_run(runs[r])
        if "wall" not in t:
            continue
        chem = t.get("kinetics", 0) + t.get("split_chemistry", 0)
        transport = t.get("transport", 0)
        rows.append((r, chem, transport, t["wall"] - chem - transport, t["wall"]))
    if not rows:
        return
    parts = [("chemistry", pb.SERIES[0]), ("transport", pb.SERIES[1]),
             ("rest (thermo, fluxes, LU, solver)", pb.SERIES[2])]
    fig, ax = plt.subplots(figsize=(7.5, 0.8 + 0.5 * len(rows) + 0.9), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.14, right=0.97, top=1 - 0.95 / fig.get_figheight(),
                        bottom=0.55 / fig.get_figheight() + 0.12)
    pb.style(ax, "wall time [h]", "")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    y = np.arange(len(rows))[::-1]
    for yi, (r, chem, tr, rest, wall) in zip(y, rows):
        left = 0.0
        for v, (_, c) in zip((chem, tr, rest), parts):
            ax.barh(yi, v / 3600, left=left, height=0.62, color=c, edgecolor=pb.SURFACE,
                    linewidth=1.5)
            left += v / 3600
        base = rows[0][4]
        ax.text(wall / 3600, yi, f"  {wall / 3600:.1f} h, {base / wall:.2f}×",
                va="center", ha="left", fontsize=8, color=pb.TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=pb.TEXT)
    ax.set_xlim(0, max(r[4] for r in rows) / 3600 * 1.22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts]
    fig.legend(handles, [n for n, _ in parts], loc="lower center", ncol=3, frameon=False,
               fontsize=8, labelcolor=pb.TEXT)
    heading(fig, f"Where the time goes: {title(case)}",
            "A30 + EPYC 9684X, serial CPU, Release; speedup over `cpu` at the bar end.\n"
            "The node ran other users' jobs: transport, the same work in every run, varies.")
    save(fig, out, f"time_{case}.png")


def plot_cost(cases, out):
    pts = []
    for case, runs in cases.items():
        if case in SPECIES and "cpu" in runs:
            t = summarize.parse_run(runs["cpu"])
            if t.get("points"):
                pts.append((SPECIES[case], 1e6 * t["kinetics"] / t["points"],
                            1e6 * t["transport"] / t["points"], case))
    if len(pts) < 2:
        return
    pts.sort()
    ns = np.array([p[0] for p in pts])
    fig, ax = plt.subplots(figsize=(6.5, 4.6), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.13, right=0.84, top=0.85, bottom=0.15)
    pb.style(ax, "species", "CPU time per grid point [µs]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for k, (label, idx) in enumerate((("rates", 1), ("transport", 2))):
        v = np.array([p[idx] for p in pts])
        ax.plot(ns, v, color=pb.SERIES[k], marker=pb.MARKERS[k], markersize=6, linewidth=2,
                markeredgecolor=pb.SURFACE, markeredgewidth=0.8)
        ax.annotate(label, (ns[-1], v[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=pb.TEXT)
    # Ns^2 through the CRECK 114 transport point
    i114 = [p[3] for p in pts].index("creck2003_c1c3_ht_114") if any(
        p[3] == "creck2003_c1c3_ht_114" for p in pts) else 0
    x = np.array([ns[0], ns[-1]], dtype=float)
    ax.plot(x, pts[i114][2] * (x / ns[i114]) ** 2, color=pb.TEXT2, linewidth=0.9,
            linestyle=(0, (4, 3)))
    xm = 35.0
    ax.annotate("∝ Ns²", (xm, pts[i114][2] * (xm / ns[i114]) ** 2), xytext=(6, -10),
                textcoords="offset points", va="top", fontsize=8, color=pb.TEXT2)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ns))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter(
        [f"{n}\n{pb.SHORT.get(c, c)}" for n, _, _, c in pts]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    heading(fig, "Transport outgrows the rates as the mechanism grows",
            "`cpu` runs on the A30 node (EPYC 9684X, loaded), per residual point")
    save(fig, out, "cost_per_point.png")


def plot_agreement(case, runs, out):
    if "cpu" not in runs:
        return
    rn, rd = read_table(os.path.join(runs["cpu"], "Output", "Solution.final.out"))
    xr = rd[:, rn.index("x[cm]")]
    sp = [i for i, c in enumerate(rn) if c.endswith("_w")]
    peak = np.max(np.abs(rd[:, sp]), axis=0)
    others = [r for r in ordered(runs) if r != "cpu"]
    fig, ax = plt.subplots(figsize=(7, 4.8), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.85, bottom=0.2)
    pb.style(ax, "peak mass fraction of the species (cpu run)",
             "largest |Y − Y_cpu| along the flame")
    ax.set_xscale("log")
    ax.set_yscale("log")
    floor = 1e-20
    for r in others:
        n, d = read_table(os.path.join(runs[r], "Output", "Solution.final.out"))
        x = d[:, n.index("x[cm]")]
        diff = np.array([np.max(np.abs(np.interp(xr, x, d[:, n.index(rn[i])]) - rd[:, i]))
                         for i in sp])
        keep = peak > 1e-30
        ax.scatter(peak[keep], np.maximum(diff[keep], floor), s=12, color=RUN_COLOR[r],
                   marker=RUN_MARKER[r], label=r, edgecolors=pb.SURFACE, linewidths=0.4,
                   alpha=0.85)
    lo, hi = 1e-30, 1.0
    for rel, lab, at in ((1.0, "difference = peak", 1e-6), (1e-8, "1e-8 of peak", 1.0)):
        ax.plot([lo, hi], [rel * lo, rel * hi], color=pb.TEXT2, linewidth=0.8,
                linestyle=(0, (4, 3)))
        ax.annotate(lab, (at, rel * at), xytext=(-4, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=7, color=pb.TEXT2)
    ax.set_xlim(1e-25, 2)
    ax.set_ylim(floor / 2, 1e-4)
    ax.xaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(-25, 1, 5)))
    ax.xaxis.set_minor_locator(mticker.FixedLocator(10.0 ** np.arange(-25, 1)))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(-20, -3, 2)))
    fig.legend(loc="lower center", ncol=len(others), frameon=False, fontsize=8,
               labelcolor=pb.TEXT, markerscale=1.6)
    heading(fig, f"Same flame on every path: {title(case)}",
            f"{len(sp)} species, each run against the `cpu` run; "
            f"differences below {floor:g} drawn at {floor:g}")
    save(fig, out, f"agreement_{case}.png")


def plot_soot(case, runs, out):
    soot = {r: os.path.join(p, "Output", "Solution.soot.out") for r, p in runs.items()}
    soot = {r: p for r, p in soot.items() if os.path.exists(p)}
    if not soot:
        return
    qty = [("w(pah12)[-]", "PAH, 1–2 rings"), ("w(pah34)[-]", "PAH, 3–4 rings"),
           ("w(pah>4)[-]", "PAH, more than 4 rings"), ("w(tot)[-]", "soot")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), facecolor=pb.SURFACE, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.14, hspace=0.28,
                        wspace=0.25)
    for ax, (col, label) in zip(axes.flat, qty):
        pb.style(ax, "", "mass fraction")
        ax.set_yscale("log")
        ax.set_title(label, fontsize=9, color=pb.TEXT, loc="left")
        for r in ordered(soot):
            h, d = read_table(soot[r])
            if col in h:
                ax.plot(d[:, h.index("x[cm]")], np.abs(d[:, h.index(col)]), color=RUN_COLOR[r],
                        linewidth=1.4, label=r)
    for ax in axes[1]:
        ax.set_xlabel("x [cm]", color=pb.TEXT2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               labelcolor=pb.TEXT)
    heading(fig, f"PAH and soot along the flame: {title(case)}",
            "Solution.soot.out of every run; the runs overlap where the quantity is "
            "well above the solver's noise")
    save(fig, out, f"soot_{case}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.dirs[0])), "flame_plots")
    os.makedirs(out, exist_ok=True)
    cases = collect(a.dirs)
    for case, runs in cases.items():
        if case in ("hydrogen", "gri30", "creck2003_c1c3_ht_114"):
            continue  # timed in job 671157, used here for the cost per point only
        plot_time(case, runs, out)
        plot_agreement(case, runs, out)
        plot_soot(case, runs, out)
    plot_cost(cases, out)


if __name__ == "__main__":
    sys.exit(main())
