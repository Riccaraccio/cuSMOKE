#!/usr/bin/env python3
"""Plots of the M3.8 speedup curve (bench/speedup_bench.sh), one PNG per chart,
in the style of plot_bench.py, and the break-even table.

    python3 bench/plot_speedup.py <run-dir> [--out DIR] [--transparent]
        [--cpu-times scaling.csv --cpu-label TEXT]

<run-dir> holds times.csv, accuracy.csv, states/ and log.txt. Default output:
<run-dir>/plots. GPU times are the fastest of a run's repetitions. One PNG per
chart and per batch (<b>: ignition, burning, mixed and, if the run has them,
fatehi for the replays); N on a log axis with decade ticks.
  speedup_<b>.png   CPU time / GPU time against N, one line per mechanism (or
                    Fatehi half): option C left, option A right, same y axis
  time_<b>.png      wall times against N, one panel per mechanism: CPU, C, A
  worst_<b>.png     largest error over the compared states against N, one
                    panel per mechanism: CPU, C, A
  accuracy_<b>.png  error of every state against the tight reference, in units
                    of the working tolerance, per mechanism: CPU, C, A (A at its
                    largest N; the CPU's and C's errors do not depend on N)
  breakeven.csv     per mechanism, batch and method: the N where the speedup
                    crosses 1 (log-log interpolation), or the range it stays in
--cpu-times replaces the run's CPU times with those of a bench/core_scaling.sh
run (mechanism,batch,n,threads,seconds: one thread count, every N of the run;
e.g. bench/sge_equal_cost.sh, the cores of the A30's price), --cpu-label names
that baseline in the subtitles (default: "<threads> cores").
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


METHOD_COLOR = {"cpu": pb.SERIES[0], "C": pb.SERIES[1], "A": pb.SERIES[2]}
METHOD_MARK = {"cpu": None, "C": "o", "A": "s"}


def color(key, keys):
    i = MECHS.index(key) if key in MECHS else len(MECHS) + sorted(keys).index(key)
    return pb.SERIES[i % len(pb.SERIES)], pb.MARKERS[i % len(pb.MARKERS)]


def panels(t):
    """(title, file suffix, frame filter key) per figure: the three batches, then Fatehi."""
    ps = [(b, b, b) for b in BATCHES if (t.batch == b).any()]
    if (t.mechanism == "Solid-gas-88").any():
        ps.append(("Fatehi replays (Solid-gas-88)", "fatehi", "fatehi"))
    return ps


def select(df, key):
    if key == "fatehi":
        g = df[df.mechanism == "Solid-gas-88"].copy()
        g["line"] = g.batch
    else:
        g = df[(df.batch == key) & (df.mechanism != "Solid-gas-88")].copy()
        g["line"] = g.mechanism
    return g


def ordered(lines):
    return [k for k in MECHS if k in set(lines)] + sorted(set(lines) - set(MECHS))


def label_of(line):
    return SHORT.get(line, line).replace("replay-", "Fatehi ")


def grid(n, ncols, w=11.0, h=3.2, legend_rows=1, right=None):
    """n panels in rows of ncols; title and legend at fixed inches."""
    ncols = min(ncols, n)
    rows = math.ceil(n / ncols)
    H = h * rows + 1.05 + 0.3 * legend_rows
    fig, axes = plt.subplots(rows, ncols, figsize=(w, H), facecolor=pb.SURFACE, squeeze=False)
    fig.subplots_adjust(top=1 - 1.0 / H, bottom=(0.75 + 0.3 * legend_rows) / H, left=0.07,
                        right=right or (0.97 if ncols > 1 else 0.88), hspace=0.45 * 3.2 / h, wspace=0.28)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n], H


def heading(fig, H, main, sub):
    fig.text(0.01, 1 - 0.12 / H, main, ha="left", va="top", fontsize=11.5, color=pb.TEXT,
             fontweight="semibold")
    fig.text(0.01, 1 - 0.45 / H, sub, ha="left", va="top", fontsize=8, color=pb.TEXT2)


def n_axis(ax, nmax):
    """Log N axis: decades labelled (100, 1k, 10k), minor ticks and grid at 2..9."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10))
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="minor", axis="x", color=pb.GRID, linewidth=0.35)
    ax.set_xlim(70, nmax * 1.5)


def method_legend(fig, methods, extra=()):
    h = [plt.Line2D([], [], color=METHOD_COLOR[m], linestyle=STYLE[m], linewidth=1.3,
                    marker=METHOD_MARK[m], markersize=4) for m in methods]
    lab = [METHOD[m] for m in methods]
    for hh, ll in extra:
        h.append(hh)
        lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=len(h), frameon=False, fontsize=8,
               labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))


def unity_handle(text):
    return (plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))), text)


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


def speedup_chart(g, ps, out, sub):
    """Per batch: option C and option A side by side, one line per mechanism."""
    for ttl, suffix, key in ps:
        h = select(g, key)
        methods = [m for m in ["C", "A"] if (h.method == m).any()]
        fig, axes, H = grid(len(methods), 2, h=3.9, legend_rows=0, right=0.89)
        keys = ordered(h.line.unique())
        lo, hi = h.speedup.min(), h.speedup.max()
        for ax, m in zip(axes, methods):
            pb.style(ax, "states in the batch, N (log scale)", "CPU time / GPU time")
            ax.set_title(METHOD[m], fontsize=9, color=pb.TEXT, loc="left")
            ends = []
            for line in keys:
                c, mk = color(line, keys)
                r = h[(h.line == line) & (h.method == m)].sort_values("n")
                if r.empty:
                    continue
                ax.plot(r.n, r.speedup, color=c, linewidth=1.3, marker=mk, markersize=4.5,
                        markeredgecolor=pb.SURFACE, markeredgewidth=0.6)
                ends.append((r.n.iloc[-1], r.speedup.iloc[-1], label_of(line), c))
            ax.axhline(1.0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.set_yscale("log")
            ax.set_ylim(min(lo, 1) / 1.4, max(hi, 1) * 1.4)
            n_axis(ax, h.n.max())
            pb.ratio_axis(ax)
            pb.direct_labels(ax, ends, True)
        heading(fig, H, f"Speedup of the GPU over the CPU: {ttl}",
                sub[key] + "; above the dashed line the GPU is faster")
        fig.savefig(os.path.join(out, f"speedup_{suffix}.png"), dpi=150)
        plt.close(fig)


def per_mech_chart(df, ycol, ps, out, name, ylabel, title, sub, unity=None):
    """Per batch: one panel per mechanism, the CPU, C and A as three lines."""
    for ttl, suffix, key in ps:
        h = select(df, key)
        keys = ordered(h.line.unique())
        fig, axes, H = grid(len(keys), 3 if len(keys) > 2 else 2, h=3.0)
        for ax, line in zip(axes, keys):
            pb.style(ax, "N (log scale)", ylabel)
            ax.set_title(label_of(line), fontsize=9, color=pb.TEXT, loc="left")
            for m in ["cpu", "C", "A"]:
                r = h[(h.line == line) & (h.method == m)].sort_values("n")
                if r.empty:
                    continue
                ax.plot(r.n, r[ycol].clip(lower=FLOOR), color=METHOD_COLOR[m],
                        linestyle=STYLE[m], linewidth=1.3, marker=METHOD_MARK[m], markersize=3.8,
                        markeredgecolor=pb.SURFACE, markeredgewidth=0.6)
            if unity:
                ax.axhline(1.0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.set_yscale("log")
            n_axis(ax, h.n.max())
        heading(fig, H, f"{title}: {ttl}", sub[key])
        method_legend(fig, ["cpu", "C", "A"], [unity_handle(unity)] if unity else [])
        fig.savefig(os.path.join(out, f"{name}_{suffix}.png"), dpi=150)
        plt.close(fig)


def accuracy_chart(acc, run, ps, out, sub):
    for ttl, suffix, key in ps:
        g = select(acc, key)
        keys = ordered(g.line.unique())
        fig, axes, H = grid(1, 1, w=0.6 * 3 * len(keys) + 2.0, h=3.6)
        ax = axes[0]
        fig.subplots_adjust(left=1.0 / fig.get_figwidth(), right=0.98)
        pb.style(ax, "", "log10 error [tolerance units]")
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
                c = METHOD_COLOR[m]
                parts = ax.violinplot([v], positions=[x], widths=0.85, showextrema=False)
                for p in parts["bodies"]:
                    p.set_facecolor(c)
                    p.set_edgecolor(c)
                    p.set_alpha(0.55)
                ax.plot([x - 0.3, x + 0.3], [v.max()] * 2, color=c, linewidth=1.2)
                ax.plot([x], [np.median(v)], marker="o", markersize=3, color=pb.TEXT)
            ticks.append(i * 4 + 1)
            labels.append(label_of(line))
        ax.axhline(0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(False, axis="x")
        h = [plt.Line2D([], [], color=METHOD_COLOR[m], linewidth=6, alpha=0.55)
             for m in ["cpu", "C", "A"]]
        h.append(plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))))
        fig.legend(h, [METHOD["cpu"], METHOD["C"], METHOD["A"] + " (at its largest N)",
                       "1 tolerance unit"], loc="lower center", ncol=4, frameon=False,
                   fontsize=7.5, labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))
        heading(fig, H, f"Error of every state against the tight reference: {ttl}",
                sub[key] + "; largest (bar) and median (dot)")
        fig.savefig(os.path.join(out, f"accuracy_{suffix}.png"), dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out")
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--cpu-times")
    p.add_argument("--cpu-label")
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
    machine = f"{gpu} against {cpu} on {threads} threads"
    if a.cpu_times:
        c = pd.read_csv(a.cpu_times)
        c = c.groupby(["mechanism", "batch", "n", "threads"], as_index=False).seconds.min()
        if c.threads.nunique() != 1:
            sys.exit(f"{a.cpu_times}: more than one thread count ({sorted(c.threads.unique())})")
        cores = int(c.threads.iloc[0])
        cpu_keys = set(map(tuple, t[t.method == "cpu"][["mechanism", "batch", "n"]].values))
        missing = cpu_keys - set(map(tuple, c[["mechanism", "batch", "n"]].values))
        if missing:
            print(f"warning: no CPU time in {a.cpu_times} for {sorted(missing)}: left out")
        c = c.assign(method="cpu", rep=1, steps_med=np.nan, steps_max=np.nan).drop(columns="threads")
        t = pd.concat([t[t.method != "cpu"], c[t.columns]], ignore_index=True)
        machine = f"{gpu} against {cpu} on {a.cpu_label or f'{cores} cores'}"
    sub = {key: machine + ("; the run's tolerances (rtol 1.19e-5, atol 1e-10)" if key == "fatehi"
                           else "; rtol 1e-7, atol_Y 1e-12, atol_T 1e-6 K")
           for key in ["ignition", "burning", "mixed", "fatehi"]}
    best, g = best_times(t)
    ps = panels(best)
    speedup_chart(g, ps, out, sub)
    per_mech_chart(best, "seconds", ps, out, "time", "wall time [s]",
                   "Wall time against the number of states", sub)
    per_mech_chart(acc.rename(columns={"err_max": "worst"}), "worst", ps, out, "worst",
                   "largest error [tol. units]", "Largest error against the tight reference",
                   sub, unity="1 tolerance unit")
    accuracy_chart(acc, a.run, ps, out, sub)
    be = breakeven(g)
    be.to_csv(os.path.join(out, "breakeven.csv"), index=False)
    print(be.to_string(index=False))
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
