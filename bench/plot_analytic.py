#!/usr/bin/env python3
"""Plots of the analytic integrator test (bench/analytic_sweep.sh,
docs/analytic.md), one PNG per chart, in the style of plot_bench.py.

    python3 bench/plot_analytic.py <sweep-dir> [--out DIR] [--rtol R] [--transparent]

<sweep-dir> holds summary.csv and states/. Default output: <sweep-dir>/plots.
The error of a state is err = max_k |y_k - exact_k| / (|exact_k| + c_k) with
c_Y = 1e-5 and c_T = 10 K, the same norm at every tolerance (the error in
tolerance units times rtol). Charts, one panel per batch:
  convergence.png  largest (solid) and median (dashed) err against rtol,
                   with err = rtol (grey): tolerance proportionality
  violins.png      distribution of err over the states at three tolerances
  work.png         wall time against the largest err (work-precision)
  runaway.png      err of every runaway state against its exact end T at
                   --rtol (default 1e-7): which states carry the error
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
import plot_bench as pb  # noqa: E402  (palette and axis style)

BATCHES = ["chain1", "chain2", "chain3", "runaway"]
TITLES = {"chain1": "chain, k1/k2 = 1e1", "chain2": "chain, k1/k2 = 1e4",
          "chain3": "chain, k1/k2 = 1e7", "runaway": "thermal runaway"}
METHODS = ["cpu", "C", "A"]
LABELS = {"cpu": "CPU (CVODE per state)", "C": "GPU option C (ROS34PW2)",
          "A": "GPU option A (CVODE batch)"}
COLORS = {"cpu": pb.SERIES[0], "C": pb.SERIES[1], "A": pb.SERIES[2]}
MARKS = {"cpu": "o", "C": "s", "A": "^"}
FLOOR = 1e-17   # err below this (exact to rounding) is drawn at the floor


def panels(n=4):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), facecolor=pb.SURFACE)
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.09, right=0.97, hspace=0.42, wspace=0.25)
    return fig, axes.ravel()


def legend(fig, axes):
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=4,
               frameon=False, fontsize=7.5, labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))


def rtol_axis(ax, rtols):
    ax.set_xscale("log")
    ax.set_xticks(rtols)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0e}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.invert_xaxis()   # tighter to the right


def convergence(s, out, sub):
    fig, axes = panels()
    rtols = sorted(s.rtol.unique())
    for ax, b in zip(axes, BATCHES):
        pb.style(ax, "rtol (atol scaled with it)", "error (relative, floor 1e-5 / 10 K)")
        ax.set_title(TITLES[b], fontsize=9, color=pb.TEXT, loc="left")
        g = s[s.batch == b]
        ax.plot(rtols, rtols, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)),
                label="error = rtol")
        for m in METHODS:
            h = g[g.method == m].sort_values("rtol")
            if h.empty:
                continue
            ax.plot(h.rtol, h.err_max.clip(lower=FLOOR), color=COLORS[m], marker=MARKS[m],
                    markersize=4, linewidth=1.1, markeredgecolor=pb.SURFACE,
                    label=LABELS[m] + ", largest")
            ax.plot(h.rtol, h.err_med.clip(lower=FLOOR), color=COLORS[m], linewidth=0.9,
                    linestyle=(0, (2, 2)), label=LABELS[m] + ", median")
        ax.set_yscale("log")
        rtol_axis(ax, rtols)
    pb.title(fig, "Error against the exact solution, by tolerance", sub)
    legend(fig, axes)
    fig.savefig(os.path.join(out, "convergence.png"), dpi=150)
    plt.close(fig)


def violins(d, s, out, sub):
    fig, axes = panels()
    have = sorted(s.rtol.unique())
    pick = [r for r in (1e-4, 1e-7, 1e-10) if any(np.isclose(have, r))]
    for ax, b in zip(axes, BATCHES):
        pb.style(ax, "rtol", "log10 error")
        ax.set_title(TITLES[b], fontsize=9, color=pb.TEXT, loc="left")
        ticks, labels = [], []
        for i, r in enumerate(pick):
            for j, m in enumerate(METHODS):
                key = (b, m, r)
                if key not in d:
                    continue
                x = i * 4 + j
                v = np.log10(np.clip(d[key].err.values, FLOOR, None))
                parts = ax.violinplot([v], positions=[x], widths=0.85, showextrema=False)
                for p in parts["bodies"]:
                    p.set_facecolor(COLORS[m])
                    p.set_edgecolor(COLORS[m])
                    p.set_alpha(0.55)
                ax.plot([x - 0.3, x + 0.3], [v.max()] * 2, color=COLORS[m], linewidth=1.2)
                ax.plot([x], [np.median(v)], marker="o", markersize=3, color=pb.TEXT)
                if i == 0 and b == BATCHES[0]:
                    ax.plot([], [], color=COLORS[m], linewidth=6, alpha=0.55, label=LABELS[m])
            ax.plot([i * 4 - 0.5, i * 4 + 2.5], [np.log10(r)] * 2, color=pb.TEXT2,
                    linewidth=0.8, linestyle=(0, (4, 3)))
            ticks.append(i * 4 + 1)
            labels.append(f"{r:.0e}")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.grid(False, axis="x")
    axes[0].plot([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)), label="error = rtol")
    axes[0].plot([], [], color=pb.TEXT2, linewidth=1.2, label="largest (bar), median (dot)")
    pb.title(fig, "Error of every state against the exact solution",
             sub + f"; errors under {FLOOR:.0e} drawn at {FLOOR:.0e}")
    legend(fig, axes)
    fig.savefig(os.path.join(out, "violins.png"), dpi=150)
    plt.close(fig)


def work(s, out, sub):
    fig, axes = panels()
    for ax, b in zip(axes, BATCHES):
        pb.style(ax, "largest error", "wall time [s]")
        ax.set_title(TITLES[b], fontsize=9, color=pb.TEXT, loc="left")
        g = s[s.batch == b]
        for m in METHODS:
            h = g[g.method == m].sort_values("rtol")
            if h.empty:
                continue
            ax.plot(h.err_max.clip(lower=FLOOR), h.seconds, color=COLORS[m], marker=MARKS[m],
                    markersize=4, linewidth=1.1, markeredgecolor=pb.SURFACE, label=LABELS[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
    pb.title(fig, "Work against precision (one point per rtol)",
             sub + "; CPU time is the integration loop on the threads given, GPU with transfers")
    legend(fig, axes)
    fig.savefig(os.path.join(out, "work.png"), dpi=150)
    plt.close(fig)


def runaway(d, out, sub, r):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=pb.SURFACE)
    fig.subplots_adjust(top=0.84, bottom=0.22, left=0.11, right=0.97)
    pb.style(ax, "exact end temperature [K]", "error (relative, floor 1e-5 / 10 K)")
    for m in METHODS:
        key = ("runaway", m, r)
        if key not in d:
            continue
        g = d[key]
        ax.scatter(g.T_ref, g.err.clip(lower=FLOOR), s=6, color=COLORS[m], alpha=0.6,
                   marker=MARKS[m], linewidths=0, label=LABELS[m])
    ax.axhline(r, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)), label="error = rtol")
    ax.set_yscale("log")
    pb.title(fig, f"Thermal runaway at rtol {r:.0e}: error of each state", sub)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0), markerscale=2)
    fig.savefig(os.path.join(out, "runaway.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep")
    p.add_argument("--out")
    p.add_argument("--rtol", type=float, default=1e-7)
    p.add_argument("--transparent", action="store_true")
    a = p.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    out = a.out or os.path.join(a.sweep, "plots")
    os.makedirs(out, exist_ok=True)
    s = pd.read_csv(os.path.join(a.sweep, "summary.csv"))
    d = {}
    for _, row in s.iterrows():
        f = os.path.join(a.sweep, "states", f"{row.batch}_{row.method}_{row.rtol:g}.csv")
        if not os.path.exists(f):   # the rtol as the sweep wrote it, e.g. 1e-3
            f = os.path.join(a.sweep, "states",
                             f"{row.batch}_{row.method}_{np.format_float_scientific(row.rtol, trim='-', exp_digits=1)}.csv")
        if os.path.exists(f):
            d[(row.batch, row.method, row.rtol)] = pd.read_csv(f)
    gpu = "?"
    with open(os.path.join(a.sweep, "log.txt")) as f:
        for line in f:
            if line.startswith("# GPU"):
                gpu = pb.short_gpu(line[5:].split(",")[0].strip())
    sub = f"{gpu}; toy mechanism tests/kinetics/analytic, dt 1e-3 s"
    convergence(s, out, sub)
    violins(d, s, out, sub)
    work(s, out, sub)
    runaway(d, out, sub, a.rtol)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
