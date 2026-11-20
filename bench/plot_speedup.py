#!/usr/bin/env python3
"""Plots of the M3.8 speedup curve (bench/speedup_bench.sh), one PNG per chart,
in the style of plot_bench.py, and the break-even table.

    python3 bench/plot_speedup.py <run-dir> [--out DIR] [--transparent]

<run-dir> holds times.csv, accuracy.csv, states/ and log.txt. Default output:
<run-dir>/plots. GPU times are the fastest of a run's repetitions. Panels:
ignition, burning, mixed (one line per mechanism) and, if the run has them,
the Fatehi replays (one line per half).
  speedup.png     CPU time / GPU time against N: option C solid, A dashed
  time.png        wall times against N: CPU dotted, C solid, A dashed
  accuracy.png    error of every state against the tight reference, in units
                  of the working tolerance, per mechanism: CPU, C, A (A at its
                  largest N; the CPU's and C's errors do not depend on N)
  worst.png       largest error over the compared states against N
  breakeven.csv   per mechanism, batch and method: the N where the speedup
                  crosses 1 (log-log interpolation), or the range it stays in
"""
import argparse
import math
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
import plot_bench as pb  # noqa: E402  (palette, names, axis helpers)

BATCHES = ["ignition", "burning", "mixed"]
MECHS = list(pb.NAMES) + ["Solid-gas-88"]
SHORT = dict(pb.SHORT, **{"Solid-gas-88": "Solid-gas-88"})
STYLE = {"C": "-", "A": (0, (5, 3)), "cpu": (0, (1, 2))}
METHOD = {"cpu": "CPU, CVODE per state", "C": "GPU option C", "A": "GPU option A"}
FLOOR = 1e-12   # tolerance units; smaller errors are drawn at the floor


def color(key, keys):
    i = MECHS.index(key) if key in MECHS else len(MECHS) + sorted(keys).index(key)
    return pb.SERIES[i % len(pb.SERIES)], pb.MARKERS[i % len(pb.MARKERS)]


def panels(t):
    """(title, frame filter key, line key) per panel: the three batches, then Fatehi."""
    ps = [(b, b) for b in BATCHES if (t.batch == b).any()]
    if (t.mechanism == "Solid-gas-88").any():
        ps.append(("Fatehi replays (Solid-gas-88)", "fatehi"))
    return ps


def select(df, key):
    if key == "fatehi":
        g = df[df.mechanism == "Solid-gas-88"].copy()
        g["line"] = g.batch
    else:
        g = df[(df.batch == key) & (df.mechanism != "Solid-gas-88")].copy()
        g["line"] = g.mechanism
    return g


def figure(n):
    rows = math.ceil(n / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(10, 3.8 * rows + 0.8), facecolor=pb.SURFACE,
                             squeeze=False)
    fig.subplots_adjust(top=1 - 1.05 / (3.8 * rows + 0.8), bottom=0.9 / (3.8 * rows + 0.8),
                        left=0.08, right=0.88, hspace=0.38, wspace=0.32)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def n_axis(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def legend(fig, extra):
    h = [plt.Line2D([], [], color=pb.TEXT2, linestyle=STYLE[m], linewidth=1.1) for m in extra]
    fig.legend(h, [METHOD[m] for m in extra], loc="lower center", ncol=len(extra),
               frameon=False, fontsize=7.5, labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))


def best_times(t):
    t = t.groupby(["mechanism", "batch", "n", "method"], as_index=False).seconds.min()
    cpu = t[t.method == "cpu"][["mechanism", "batch", "n", "seconds"]].rename(
        columns={"seconds": "cpu"})
    g = t[t.method != "cpu"].merge(cpu, on=["mechanism", "batch", "n"])
    g["speedup"] = g.cpu / g.seconds
    return t, g


def breakeven(g):
    rows = []
    for (mech, batch, m), h in g.groupby(["mechanism", "batch", "method"]):
        h = h.sort_values("n")
        n, s = h.n.values.astype(float), h.speedup.values
        if (s >= 1).all():
            be = f"<= {int(n[0])} (always faster)"
        elif (s < 1).all():
            be = f"> {int(n[-1])} (never faster)"
        else:
            i = int(np.argmax(s >= 1))   # first N where the GPU is faster
            if i == 0:
                be = f"<= {int(n[0])}, slower again above"
            else:
                x0, x1, y0, y1 = map(math.log, (n[i - 1], n[i], s[i - 1], s[i]))
                be = f"{math.exp(x0 + (x1 - x0) * (0 - y0) / (y1 - y0)):.0f}"
                if not (s[i:] >= 1).all():
                    be += " (not monotone)"
        rows.append((mech, batch, m, be, f"{s[-1]:.3g}", int(n[-1])))
    return pd.DataFrame(rows, columns=["mechanism", "batch", "method", "breakeven_n",
                                       "speedup_at_max_n", "max_n"])


def lines_chart(df, ycol, ps, methods, out, name, ylabel, title, sub, unity=False, ratio=False):
    fig, axes = figure(len(ps))
    ns = sorted(df.n.unique())
    for ax, (ttl, key) in zip(axes, ps):
        pb.style(ax, "states in the batch (N)", ylabel)
        ax.set_title(ttl, fontsize=9, color=pb.TEXT, loc="left")
        g = select(df, key)
        keys = list(g.line.unique())
        ends = []
        for line in keys:
            c, mk = color(line, keys)
            for m in methods:
                h = g[(g.line == line) & (g.method == m)].sort_values("n")
                if h.empty:
                    continue
                ax.plot(h.n, h[ycol].clip(lower=FLOOR), color=c, linestyle=STYLE[m],
                        linewidth=1.1, marker=mk if m != "cpu" else None, markersize=3.8,
                        markeredgecolor=pb.SURFACE, markeredgewidth=0.6)
                if m == methods[0]:
                    ends.append((h.n.iloc[-1], max(h[ycol].iloc[-1], FLOOR),
                                 SHORT.get(line, line), c))
        if unity:
            ax.axhline(1.0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_yscale("log")
        n_axis(ax, [n for n in ns if n in set(g.n)])
        if ratio:
            pb.ratio_axis(ax)
        pb.direct_labels(ax, ends, True)
    pb.title(fig, title, sub)
    legend(fig, methods)
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


def accuracy_chart(acc, run, ps, out, sub):
    fig, axes = figure(len(ps))
    for ax, (ttl, key) in zip(axes, ps):
        pb.style(ax, "", "log10 error [tolerance units]")
        ax.set_title(ttl, fontsize=9, color=pb.TEXT, loc="left")
        g = select(acc, key)
        keys = [k for k in MECHS if k in set(g.line)] + sorted(set(g.line) - set(MECHS))
        ticks, labels = [], []
        for i, line in enumerate(keys):
            for j, m in enumerate(["cpu", "C", "A"]):
                h = g[(g.line == line) & (g.method == m)]
                if h.empty:
                    continue
                r = h.sort_values("n").iloc[-1]
                f = os.path.join(run, "states", f"{r.mechanism}_{r.batch}_{r.n}_{m}.csv")
                if not os.path.exists(f):
                    continue
                v = np.log10(np.clip(pd.read_csv(f).err.values, FLOOR, None))
                x = i * 4 + j
                c = [pb.SERIES[0], pb.SERIES[1], pb.SERIES[2]][j]
                parts = ax.violinplot([v], positions=[x], widths=0.85, showextrema=False)
                for p in parts["bodies"]:
                    p.set_facecolor(c)
                    p.set_edgecolor(c)
                    p.set_alpha(0.55)
                ax.plot([x - 0.3, x + 0.3], [v.max()] * 2, color=c, linewidth=1.2)
                ax.plot([x], [np.median(v)], marker="o", markersize=2.8, color=pb.TEXT)
            ticks.append(i * 4 + 1)
            labels.append(SHORT.get(line, line).replace("replay-", ""))
        ax.axhline(0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.grid(False, axis="x")
    h = [plt.Line2D([], [], color=c, linewidth=6, alpha=0.55) for c in pb.SERIES[:3]]
    h.append(plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))))
    fig.legend(h, [METHOD["cpu"], METHOD["C"], METHOD["A"] + " (at its largest N)",
                   "1 tolerance unit"], loc="lower center", ncol=4, frameon=False,
               fontsize=7.5, labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))
    pb.title(fig, "Error of every state against the tight reference",
             sub + "; largest (bar) and median (dot) over the states compared")
    fig.savefig(os.path.join(out, "accuracy.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out")
    p.add_argument("--transparent", action="store_true")
    a = p.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    out = a.out or os.path.join(a.run, "plots")
    os.makedirs(out, exist_ok=True)
    t = pd.read_csv(os.path.join(a.run, "times.csv"))
    acc = pd.read_csv(os.path.join(a.run, "accuracy.csv"))
    gpu = cpu = "?"
    with open(os.path.join(a.run, "log.txt")) as f:
        for line in f:
            if line.startswith("# GPU") and gpu == "?":
                gpu = pb.short_gpu(line[5:].strip())
            elif line.startswith("# CPU") and cpu == "?":
                cpu = line.split(":", 1)[1].strip().replace(" 96-Core Processor", "")
            elif line.startswith("# OMP threads"):
                threads = line.split()[3].rstrip(",")
    sub = f"{gpu} against {cpu} on {threads} threads; synthetic batches at rtol 1e-7, Fatehi at the run's tolerances"
    best, g = best_times(t)
    ps = panels(best)
    lines_chart(g, "speedup", ps, ["C", "A"], out, "speedup.png", "CPU time / GPU time",
                "Speedup of the GPU over the CPU", sub, unity=True, ratio=True)
    lines_chart(best, "seconds", ps, ["cpu", "C", "A"], out, "time.png", "wall time [s]",
                "Wall time against the number of states", sub)
    lines_chart(acc.rename(columns={"err_max": "worst"}), "worst", ps, ["cpu", "C", "A"], out,
                "worst.png", "largest error [tolerance units]",
                "Largest error against the tight reference", sub, unity=True)
    accuracy_chart(acc, a.run, ps, out, sub)
    be = breakeven(g)
    be.to_csv(os.path.join(out, "breakeven.csv"), index=False)
    print(be.to_string(index=False))
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
