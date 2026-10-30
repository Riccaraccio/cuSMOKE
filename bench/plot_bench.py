#!/usr/bin/env python3
"""Plots of a bench_kinetics CSV (bench/run_bench.sh output), one PNG per chart.

    python3 bench/plot_bench.py [results.csv] [--out DIR] [--vs other.csv] [--transparent]

Default CSV: the newest bench/results/bench_*.csv. Default output:
bench/results/plots_<csv name>/. Charts, one line per mechanism:
  kernel_time.png    GPU kernel time vs batch size (log-log)
  throughput.png     GPU reactions per second (states/s x nr) vs batch size
  transfer_share.png share of the end-to-end time spent outside the kernel
  speedup.png        GPU states/s over CPU (all threads) states/s: kernel
                     only and end to end, side by side
  equivalent_cores.png  GPU kernel states/s over serial CPU states/s: how many
                     CPU cores the GPU replaces, if the CPU scaled perfectly
  gpu_vs.png         (--vs) kernel states/s of this GPU over the other CSV's GPU,
                     on the batch sizes both have
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# Colors: categorical slots 1-5 of the reference palette, light mode, validated
# for adjacent-pair CVD separation. Three are below 3:1 on the surface, so every
# line also gets a direct label and its own marker.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
          "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

NAMES = {  # folder name -> display name
    "hydrogen": "H2/CO",
    "gri30": "GRI 3.0",
    "creck2003_c1c3_ht_114": "C1-C3 HT",
    "creck2003_tot_ht_368": "TOT HT",
    "creck2003_tot_ht_lt_soot_nox_621": "TOT HT LT SOOT NOX",
}


SHORT = {  # folder name -> line-end label (the legend carries the full name)
    "hydrogen": "H2/CO",
    "gri30": "GRI 3.0",
    "creck2003_c1c3_ht_114": "CRECK 114",
    "creck2003_tot_ht_368": "CRECK 368",
    "creck2003_tot_ht_lt_soot_nox_621": "CRECK 621",
}


def short_gpu(name):
    """'NVIDIA GeForce GTX 1650 Ti with Max-Q Design, sm_75, ...' -> 'GTX 1650 Ti'."""
    name = name.split(",")[0]
    for junk in ("NVIDIA ", "GeForce ", " with Max-Q Design"):
        name = name.replace(junk, "")
    return name


def display(row):
    return f"{NAMES.get(row.label, row.label)} ({row.ns} sp / {row.nr} rxn)"


def style(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(which="both", colors=TEXT2, labelsize=8, width=0.6)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def batch_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def ratio_axis(ax):
    """Log y axis of ratios labelled '2×'. Under one decade, label the minor
    ticks too (matplotlib's default prints them as '1.6×10^0')."""
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:g}×")
    ax.yaxis.set_major_formatter(fmt)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_minor_formatter(fmt if hi / lo < 10 else mticker.NullFormatter())


def direct_labels(ax, ends, log_y, min_gap_frac=0.055):
    """Labels at the right end of each line, pushed apart vertically so they
    never overlap. ends: [(x, y, text, color)]."""
    lo, hi = ax.get_ylim()
    tr = (lambda v: __import__("math").log10(v)) if log_y else (lambda v: v)
    inv = (lambda v: 10 ** v) if log_y else (lambda v: v)
    span = tr(hi) - tr(lo)
    pos = sorted(((tr(y), x, t, c) for x, y, t, c in ends), key=lambda e: e[0])
    placed = []
    for p, x, t, c in pos:
        if placed and p - placed[-1][0] < min_gap_frac * span:
            p = placed[-1][0] + min_gap_frac * span
        placed.append((p, x, t, c))
    for p, x, t, c in placed:
        ax.annotate(t, xy=(x, inv(p)), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7.5, color=TEXT,
                    annotation_clip=False)
        ax.plot([x], [inv(p)], alpha=0)  # keeps the label inside autoscale


def lines(ax, df, ycol, log_y=True, label_ends=True):
    ends = []
    for i, (label, g) in enumerate(df.groupby("label", sort=False, observed=True)):
        g = g.sort_values("n")
        row = g.iloc[0]
        ax.plot(g.n, g[ycol], color=SERIES[i % len(SERIES)], linewidth=1.0,
                marker=MARKERS[i % len(MARKERS)], markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=display(row))
        last = g.iloc[-1]
        ends.append((last.n, last[ycol], SHORT.get(label, label), SERIES[i % len(SERIES)]))
    if log_y:
        ax.set_yscale("log")
    if label_ends:
        direct_labels(ax, ends, log_y)


def title(fig, main, sub):
    fig.text(0.01, 0.985, main, ha="left", va="top", fontsize=11.5, color=TEXT,
             fontweight="semibold")
    fig.text(0.01, 0.935, sub, ha="left", va="top", fontsize=8, color=TEXT2)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               labelcolor=TEXT, handlelength=2.2, bbox_to_anchor=(0.5, 0.0))


def new_fig(ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 if ncols == 1 else 10, 4.6),
                             facecolor=SURFACE, sharey=(ncols > 1))
    fig.subplots_adjust(top=0.84, bottom=0.26, left=0.10, right=0.84 if ncols == 1 else 0.90,
                        wspace=0.30)
    return fig, axes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--vs", help="second bench CSV (another GPU) for gpu_vs.png")
    ap.add_argument("--label", help="name of this run in gpu_vs.png (default: its GPU)")
    ap.add_argument("--vs-label", help="name of the --vs run in gpu_vs.png (default: its GPU),\n"
                    "e.g. --label 'after M1.7' --vs-label 'before M1.7' for two runs on one GPU")
    ap.add_argument("--transparent", action="store_true",
                    help="transparent figure and plot background (for slides)")
    a = ap.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    here = os.path.dirname(os.path.abspath(__file__))
    csv = a.csv or max(glob.glob(os.path.join(here, "results", "bench_*.csv")),
                       key=os.path.getmtime, default=None)
    if not csv:
        sys.exit("no CSV given and none in bench/results/")
    out = a.out or os.path.join(os.path.dirname(csv),
                                "plots_" + os.path.splitext(os.path.basename(csv))[0])
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(csv)
    df = df.sort_values(["nr", "n"])          # mechanisms in order of size: fixed colors
    df["label"] = pd.Categorical(df.label, categories=list(dict.fromkeys(df.label)), ordered=True)
    df["reactions_s"] = df.gpu_kernel_states_s * df.nr
    df["transfer_pct"] = 100.0 * (1.0 - df.gpu_kernel_ms / df.gpu_e2e_ms)
    ns = sorted(df.n.unique())
    gpu, cpu, threads = df.gpu.iloc[0].split(",")[0], df.cpu.iloc[0], df.threads.iloc[0]
    host = df.host.iloc[0]

    # 1. Kernel time.
    fig, ax = new_fig()
    style(ax, "states per launch (N)", "kernel time [ms]")
    batch_axis(ax, ns)
    lines(ax, df, "gpu_kernel_ms")
    title(fig, "GPU kernel time vs batch size",
          f"{gpu} ({host}) · formation_rates alone, median\n"
          "a flat segment = more states in the same time: the GPU is not full yet")
    legend(fig, ax)
    fig.savefig(os.path.join(out, "kernel_time.png"), dpi=150)
    plt.close(fig)

    # 2. Throughput in reactions per second.
    fig, ax = new_fig()
    style(ax, "states per launch (N)", "reactions per second (states/s x reactions)")
    batch_axis(ax, ns)
    lines(ax, df, "reactions_s")
    title(fig, "GPU throughput vs batch size",
          f"{gpu} ({host}) · kernel only\n"
          "states/s x reactions per mechanism, so mechanisms of any size share one scale")
    legend(fig, ax)
    fig.savefig(os.path.join(out, "throughput.png"), dpi=150)
    plt.close(fig)

    # 3. Share of end-to-end time outside the kernel.
    fig, ax = new_fig()
    style(ax, "states per launch (N)", "share of end-to-end time [%]")
    batch_axis(ax, ns)
    lines(ax, df, "transfer_pct", log_y=False)
    ax.set_ylim(0, 100)
    title(fig, "Time outside the kernel: copies and AoS/SoA repacking",
          f"{gpu} ({host}) · 1 - kernel / (upload + kernel + download)")
    legend(fig, ax)
    fig.savefig(os.path.join(out, "transfer_share.png"), dpi=150)
    plt.close(fig)

    # 4. Speedup over the CPU, kernel only and end to end (shared y axis).
    fig, (a1, a2) = new_fig(2)
    for ax, col, name in ((a1, "speedup_kernel", "kernel only"),
                          (a2, "speedup_e2e", "end to end (with copies)")):
        style(ax, "states per launch (N)", "GPU states/s ÷ CPU states/s" if ax is a1 else "")
        batch_axis(ax, ns)
        lines(ax, df, col)
        ax.axhline(1.0, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.annotate("break-even", xy=(ns[0], 1.0), xytext=(2, 3), textcoords="offset points",
                    fontsize=7, color=TEXT2, va="bottom")
        ax.set_title(name, fontsize=9, color=TEXT, loc="left")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.tick_params(labelleft=True)
    title(fig, "Speedup over OpenSMOKE++ on the CPU",
          f"GPU {gpu} vs CPU {cpu}, {threads} OpenMP threads ({host}, OpenSMOKE++ "
          f"{'with' if '+MKL' in str(df.build.iloc[0]) else 'without'} MKL) · above 1: GPU faster")
    legend(fig, a1)
    fig.savefig(os.path.join(out, "speedup.png"), dpi=150)
    plt.close(fig)

    # 5. GPU-equivalent CPU cores. The serial column does not depend on how
    # many cores the job had, so this compares across machines and job sizes.
    df["eq_cores"] = df.gpu_kernel_states_s / df.cpu1_states_s
    fig, ax = new_fig()
    style(ax, "states per launch (N)", "GPU states/s ÷ serial CPU states/s")
    batch_axis(ax, ns)
    lines(ax, df, "eq_cores")
    ax.axhline(threads, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.annotate(f"{threads} cores (this job's CPU-T)", xy=(ns[0], threads), xytext=(2, 3),
                textcoords="offset points", fontsize=7, color=TEXT2, va="bottom")
    title(fig, "How many CPU cores the GPU kernel replaces",
          f"{gpu} vs one core of {cpu} ({host}, OpenSMOKE++ "
          f"{'with' if '+MKL' in str(df.build.iloc[0]) else 'without'} MKL)\n"
          "assumes the CPU scales perfectly with cores, so it favors the CPU")
    legend(fig, ax)
    fig.savefig(os.path.join(out, "equivalent_cores.png"), dpi=150)
    plt.close(fig)
    made = ["kernel_time", "throughput", "transfer_share", "speedup", "equivalent_cores"]

    # 6. This GPU over another one, kernel only, same mechanisms and batch sizes.
    if a.vs:
        other = pd.read_csv(a.vs)
        m = df.merge(other[["label", "n", "gpu_kernel_states_s", "gpu"]], on=["label", "n"],
                     suffixes=("", "_vs"))
        m["gpu_ratio"] = m.gpu_kernel_states_s / m.gpu_kernel_states_s_vs
        label = a.label or short_gpu(gpu)
        vs_label = a.vs_label or short_gpu(other.gpu.iloc[0])
        fig, ax = new_fig()
        style(ax, "states per launch (N)", "kernel states/s ratio")
        batch_axis(ax, sorted(m.n.unique()))
        lines(ax, m, "gpu_ratio")
        ax.axhline(1.0, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ratio_axis(ax)
        title(fig, f"{label} over {vs_label}: kernel states/s",
              "kernel only, same mechanisms and batch sizes\n"
              f"{os.path.basename(csv)} vs {os.path.basename(a.vs)}")
        legend(fig, ax)
        fig.savefig(os.path.join(out, "gpu_vs.png"), dpi=150)
        plt.close(fig)
        made.append("gpu_vs")

    print(f"plots of {csv}\n  -> {out}/{{{','.join(made)}}}.png")


if __name__ == "__main__":
    main()
