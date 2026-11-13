#!/usr/bin/env python3
"""Plots of batch-reactor integration benchmarks (bench/run_ode_bench.sh), one
PNG per chart, in the style of plot_bench.py.

    python3 bench/plot_ode_bench.py [ode_*.csv ...] [--gpu-rerun FILE ...] [--out DIR]
                                    [--transparent]

Default CSV: the newest bench/results/ode_*.csv. Several CSVs are merged
(e.g. one run for the small mechanisms and one for the large ones). GPU and
CPU names come from the .log next to the first CSV. --gpu-rerun takes the
GPU-only CSVs of a rerun (mechanism,batch,n,seconds,steps,...) and replaces
the gpu_lu rows with them, so a GPU change can be plotted against the CPU
times already measured. Default output: bench/results/plots_<csv name>/.
Charts, one panel per batch (cold, ignition, burning, mixed), one line per
mechanism:
  speedup.png     best CPU time / GPU time (above 1: GPU faster)
  time.png        GPU wall time (solid) and best CPU time (dashed)
  step_time.png   GPU time per batch step: flat while the GPU is not full
  steps.png       batch steps of option A: one CVODE for the whole batch
                  takes the steps of its stiffest state
Option C (gpu_rosw rows, rosw_batch), when the CSV has it, adds a dotted line
to speedup.png and time.png, and to steps.png the accepted steps of its
slowest state (each state takes its own steps on its own thread).
One run per point: step counts vary between GPU runs (docs/cvode_batch.md).
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

sys.dont_write_bytecode = True   # no bench/__pycache__ from the import below
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_bench as pb  # noqa: E402  (palette, names, axis helpers)

BATCHES = ["cold", "ignition", "burning", "mixed"]
ORDER = list(pb.NAMES)   # mechanisms by size: fixed colors across charts


def machine(csv):
    """(GPU, CPU, threads) from the header of the run's .log, if present."""
    log = os.path.splitext(csv)[0] + ".log"
    gpu = cpu = threads = "?"
    if os.path.exists(log):
        with open(log) as f:
            head = [next(f, "") for _ in range(12)]
        for line in head:
            if line.startswith("# OMP threads"):
                threads = line.split()[3].rstrip(",")
            elif line.startswith("Model name:"):
                cpu = line.split(":", 1)[1].strip()
            elif re.match(r"^(NVIDIA|Tesla|Quadro)", line):
                gpu = pb.short_gpu(line.strip())
    return gpu, cpu, threads


def load(csvs, reruns):
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    cpu = (df[df.integrator.isin(["cpu_cvode", "cpu_cvode_nonneg"])
              & (df.threads.astype(str) != "1")]
           .groupby(["mechanism", "batch", "n"]).seconds.min().rename("cpu_s"))
    gpu = df[df.integrator == "gpu_lu"][["mechanism", "batch", "n", "seconds", "steps"]]
    if reruns:
        rr = pd.concat([pd.read_csv(r) for r in reruns], ignore_index=True)
        gpu = pd.concat([gpu, rr[["mechanism", "batch", "n", "seconds", "steps"]]])
        gpu = gpu.drop_duplicates(["mechanism", "batch", "n"], keep="last")
    m = gpu.rename(columns={"seconds": "gpu_s"}).merge(cpu.reset_index(),
                                                       on=["mechanism", "batch", "n"])
    rosw = (df[df.integrator == "gpu_rosw"][["mechanism", "batch", "n", "seconds", "steps"]]
            .rename(columns={"seconds": "rosw_s", "steps": "rosw_steps"}))
    m = m.merge(rosw, on=["mechanism", "batch", "n"], how="left")
    m["speedup"] = m.cpu_s / m.gpu_s
    m["speedup_c"] = m.cpu_s / m.rosw_s
    m["step_ms"] = 1e3 * m.gpu_s / m.steps
    m["label"] = pd.Categorical(m.mechanism, ordered=True,
                                categories=[k for k in ORDER if k in set(m.mechanism)]
                                + sorted(set(m.mechanism) - set(ORDER)))
    return m.sort_values(["label", "n"])


def grid(m):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), facecolor=pb.SURFACE)
    fig.subplots_adjust(top=0.85, bottom=0.14, left=0.09, right=0.88, hspace=0.38,
                        wspace=0.32)
    return fig, dict(zip(BATCHES, axes.flat))


def name(label):
    short, full = pb.SHORT.get(label, label), pb.NAMES.get(label, label)
    return short if short == full else f"{short} ({full})"


def color(label, labels):
    i = labels.index(label)
    return pb.SERIES[i % len(pb.SERIES)], pb.MARKERS[i % len(pb.MARKERS)]


def panel(ax, m, batch, cols, ylabel, labels, log_y=True):
    """cols: [(column, linestyle, label suffix)]; direct labels on the first."""
    d = m[m.batch == batch]
    pb.style(ax, "states in the batch (n)", ylabel)
    ax.set_title(batch, fontsize=9, color=pb.TEXT, loc="left")
    if d.empty:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=pb.TEXT2)
        ax.set_xticks([])
        ax.set_yticks([])
        return False
    pb.batch_axis(ax, sorted(d.n.unique()))
    ends = []
    for label, g in d.groupby("label", sort=True, observed=True):
        c, mk = color(label, labels)
        for j, (col, ls, suffix) in enumerate(cols):
            ax.plot(g.n, g[col], color=c, linestyle=ls, linewidth=1.0, marker=mk,
                    markersize=4.5 if j == 0 else 3.5, markeredgecolor=pb.SURFACE,
                    markeredgewidth=0.8,
                    label=name(label) + suffix if batch == BATCHES[0] else None)
        last = g.iloc[-1]
        ends.append((last.n, last[cols[0][0]], pb.SHORT.get(label, label), c))
    if log_y:
        ax.set_yscale("log")
    pb.direct_labels(ax, ends, log_y, min_gap_frac=0.07)
    return True


def num_axis(ax):
    """Plain numbers on a log y axis (0.5, 20, 300); minor ticks labelled too
    when the axis spans under two decades, so a short axis never has one label."""
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fmt)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_minor_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else "")
        if hi / lo < 100 else mticker.NullFormatter())


def legend(fig, axes):
    handles, names = [], []
    for ax in axes.values():
        h, n = ax.get_legend_handles_labels()
        for hh, nn in zip(h, n):
            if nn not in names:
                handles.append(hh)
                names.append(nn)
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               labelcolor=pb.TEXT, handlelength=2.6, bbox_to_anchor=(0.5, 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--gpu-rerun", nargs="+", default=[])
    ap.add_argument("--out")
    ap.add_argument("--transparent", action="store_true")
    a = ap.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    here = os.path.dirname(os.path.abspath(__file__))
    csvs = a.csv or [max(glob.glob(os.path.join(here, "results", "ode_*.csv")),
                         key=os.path.getmtime, default=None)]
    if not csvs[0]:
        sys.exit("no CSV given and none in bench/results/")
    out = a.out or os.path.join(os.path.dirname(csvs[0]),
                                "plots_" + os.path.splitext(os.path.basename(csvs[0]))[0])
    os.makedirs(out, exist_ok=True)

    m = load(csvs, a.gpu_rerun)
    if m.empty:
        sys.exit("no (mechanism, batch, n) with both a GPU and a CPU time")
    labels = list(m.label.cat.categories)
    gpu, cpu, threads = machine(csvs[0])
    has_c = bool(m.rosw_s.notna().any())
    dot = (0, (1, 2))
    gpu_what = ("option A, direct LU (solid), option C, Rosenbrock-W per state (dotted)"
                if has_c else "option A, direct LU")
    where = (f"GPU {gpu}: {gpu_what}; wall time with setup and copies\n"
             f"CPU {cpu}, {threads} threads: serial CVODE per state, OpenMP over states, "
             "best of with and without Y >= 0")
    sources = ", ".join(os.path.basename(c) for c in csvs + a.gpu_rerun)

    c_speed = [("speedup_c", dot, ", C")] if has_c else []
    c_time = [("rosw_s", dot, ", GPU C")] if has_c else []
    c_steps = [("rosw_steps", dot, ", C slowest state")] if has_c else []
    charts = [
        ("speedup", "Speedup over CPU CVODE" if has_c else "Speedup of option A over CPU CVODE",
         [("speedup", "-", ", A" if has_c else "")] + c_speed, "best CPU time ÷ GPU time", True),
        ("time", "Integration time over dt = 1e-5 s",
         [("gpu_s", "-", ", GPU A" if has_c else ", GPU"), ("cpu_s", (0, (4, 3)), ", CPU")]
         + c_time, "wall time [s]", True),
        ("step_time", "GPU time per batch step (option A)",
         [("step_ms", "-", "")], "ms per batch step", True),
        ("steps", "Batch steps of option A" + (", slowest state of option C" if has_c else ""),
         [("steps", "-", ", A" if has_c else "")] + c_steps, "steps", True),
    ]
    for chart, head, cols, ylabel, log_y in charts:
        fig, axes = grid(m)
        for batch, ax in axes.items():
            if not panel(ax, m, batch, cols, ylabel, labels, log_y):
                continue
            if chart == "speedup":
                ax.axhline(1.0, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
                ax.autoscale_view()
                pb.ratio_axis(ax)   # "2×" labels, minor ones only under one decade
            elif log_y:
                num_axis(ax)
        sub = where + "\n" + {
            "speedup": "above 1: GPU faster",
            "time": "solid: GPU · dashed: best CPU" + (" · dotted: GPU option C" if has_c else ""),
            "step_time": "flat while the GPU is not full; one run per point",
            "steps": "one CVODE for the batch takes the steps of its stiffest state",
        }[chart]
        pb.title(fig, head, sub)
        legend(fig, axes)
        fig.savefig(os.path.join(out, chart + ".png"), dpi=150)
        plt.close(fig)
    print(f"plots of {sources}\n  -> {out}/{{{','.join(c[0] for c in charts)}}}.png")


if __name__ == "__main__":
    main()
