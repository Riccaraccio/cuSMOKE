#!/usr/bin/env python3
"""Core-equivalent and cost-equivalent speedup of the GPU (docs/speedup.md,
"Core- and cost-equivalent speedup"), from a CPU scaling run
(bench/core_scaling.sh) and the speedup run whose pools it integrated
(bench/speedup_bench.sh: the GPU times at the same N).

    python3 bench/plot_core_scaling.py <scaling-dir> <speedup-run-dir> [--out DIR]
        [--cpu-price USD] [--cpu-cores C] [--gpu-price USD] [--transparent]

Definitions, per workload (mechanism and batch) at N = its largest:
  T(p)            CPU time on p cores (log-log interpolation between measured p)
  core-equivalent the p with T(p) = T_gpu: the cores the GPU is worth
  cost-equivalent p_$ = gpu_price / (cpu_price / cpu_cores), the cores of the
                  CPU that cost as much as the GPU; speedup T(p_$) / T_gpu
  socket, node    T(cpu_cores) / T_gpu and T(2 cpu_cores) / T_gpu
Default prices: launch list prices, EPYC 9684X $14,756 (1KU, AMD) for 96
cores, A30 $4,599 (MSRP); pass your own.

Writes to <out> (default <scaling-dir>/plots):
  scaling_<b>.png     CPU time against p, one panel per mechanism, with the
                      GPU times (C, A) as horizontal lines: where they cross
                      is the core-equivalent
  equivalent.png      core-equivalent of options C and A per workload
  equivalent.csv      the numbers of both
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
import plot_bench as pb  # noqa: E402
import plot_speedup as ps  # noqa: E402  (method colors, grid, heading, labels)

BATCHES = ["ignition", "burning", "mixed", "fatehi"]


def group(row):
    return "fatehi" if row.mechanism == "Solid-gas-88" else row.batch


def interp_t(p, t, q):
    """T at q cores, log-log between measured points (extrapolated as 1/p)."""
    lp, lt = np.log(p), np.log(t)
    if q <= p[0]:
        return t[0] * p[0] / q
    if q >= p[-1]:
        return t[-1] * p[-1] / q if q > p[-1] else t[-1]
    return float(np.exp(np.interp(math.log(q), lp, lt)))


def equivalent(p, t, tg):
    """The p where T(p) = tg, first crossing from few cores; (value, text)."""
    if tg >= t[0]:
        q = p[0] * t[0] / tg          # beyond the fewest cores measured: 1/p
        return q, f"{q:.2g} (extrap.)"
    for i in range(1, len(p)):
        if t[i] <= tg:
            x0, x1, y0, y1 = map(math.log, (p[i - 1], p[i], t[i - 1], t[i]))
            q = math.exp(x0 + (x1 - x0) * (math.log(tg) - y0) / (y1 - y0))
            return q, f"{q:.3g}"
    return math.inf, f"> {p[-1]:g}"


def p_axis(ax, pmax):
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 64, 96, 192]
    ax.set_xticks([x for x in ticks if x <= pmax * 1.01])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.8, pmax * 1.25)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("scaling")
    a.add_argument("run")
    a.add_argument("--out")
    a.add_argument("--cpu-price", type=float, default=14756.)
    a.add_argument("--cpu-cores", type=int, default=96)
    a.add_argument("--gpu-price", type=float, default=4599.)
    a.add_argument("--transparent", action="store_true")
    a = a.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    out = a.out or os.path.join(a.scaling, "plots")
    os.makedirs(out, exist_ok=True)
    pcost = a.gpu_price / (a.cpu_price / a.cpu_cores)

    sc = pd.read_csv(os.path.join(a.scaling, "scaling.csv"))
    sc = sc.groupby(["mechanism", "batch", "n", "threads"], as_index=False).seconds.min()
    tm = pd.read_csv(os.path.join(a.run, "times.csv"))
    gpu = tm[tm.method != "cpu"].groupby(["mechanism", "batch", "n", "method"]).seconds.min()
    cpu16 = tm[tm.method == "cpu"].groupby(["mechanism", "batch", "n"]).seconds.min()
    cpu_name = "?"
    for line in open(os.path.join(a.scaling, "log.txt")):
        if line.startswith("Model name"):
            cpu_name = line.split(":", 1)[1].strip().replace(" 96-Core Processor", "")
            break

    rows, curves = [], {}
    for (mech, batch, n), g in sc.groupby(["mechanism", "batch", "n"]):
        g = g.sort_values("threads")
        p, t = g.threads.values.astype(float), g.seconds.values
        extra16 = False
        if 16 not in p and (mech, batch, n) in cpu16.index:   # the speedup run's 16 cores
            t16 = cpu16[(mech, batch, n)]
            p, t = np.append(p, 16.), np.append(t, t16)
            o = np.argsort(p)
            p, t = p[o], t[o]
            extra16 = True
        curves[(mech, batch)] = (n, p, t, extra16)
        r = {"mechanism": mech, "batch": batch, "n": n,
             "threads_measured": " ".join(f"{x:g}" for x in p),
             "cpu_cost_equiv_s": interp_t(p, t, pcost),
             "cpu_socket_s": interp_t(p, t, a.cpu_cores) if a.cpu_cores <= p[-1] else np.nan,
             "cpu_node_s": interp_t(p, t, 2 * a.cpu_cores) if 2 * a.cpu_cores <= p[-1] else np.nan}
        for m in ["C", "A"]:
            if (mech, batch, n, m) not in gpu.index:
                continue
            tg = gpu[(mech, batch, n, m)]
            q, txt = equivalent(p, t, tg)
            r[f"gpu_{m}_s"] = tg
            r[f"core_equiv_{m}"] = q
            r[f"core_equiv_{m}_text"] = txt
            r[f"speedup_cost_{m}"] = r["cpu_cost_equiv_s"] / tg
            r[f"speedup_socket_{m}"] = r["cpu_socket_s"] / tg
            r[f"speedup_node_{m}"] = r["cpu_node_s"] / tg
        rows.append(r)
    eq = pd.DataFrame(rows)
    eq["group"] = [group(r) for r in eq.itertuples()]
    order = {k: i for i, k in enumerate(ps.MECHS)}
    eq["o1"] = eq.group.map({b: i for i, b in enumerate(BATCHES)})
    eq["o2"] = eq.mechanism.map(order).fillna(99)
    eq = eq.sort_values(["o1", "o2", "batch"]).drop(columns=["o1", "o2"])
    eq.to_csv(os.path.join(out, "equivalent.csv"), index=False, float_format="%.4g")

    sub = (f"{cpu_name}, one thread per core, against the A30 at the same N; "
           f"cost-equivalent {pcost:.0f} cores (USD {a.gpu_price:,.0f} / (USD {a.cpu_price:,.0f} / {a.cpu_cores}))")
    pmax = sc.threads.max()

    # CPU time against cores, per batch, one panel per mechanism.
    for b in BATCHES:
        keys = [k for k in curves if (group(pd.Series({"mechanism": k[0], "batch": k[1]})) == b)]
        keys.sort(key=lambda k: (order.get(k[0], 99), k[1]))
        if not keys:
            continue
        fig, axes, H = ps.grid(len(keys), 3 if len(keys) > 2 else 2, h=3.0, legend_rows=1)
        for ax, k in zip(axes, keys):
            n, p, t, extra16 = curves[k]
            pb.style(ax, "CPU cores (log scale)", "wall time [s]")
            name = ps.label_of(k[1]) if b == "fatehi" else ps.label_of(k[0])
            ax.set_title(f"{name}, N = {n:,}", fontsize=9, color=pb.TEXT, loc="left")
            ax.plot(p, t, color=ps.METHOD_COLOR["cpu"], linestyle=ps.STYLE["cpu"], linewidth=1.4,
                    marker="o", markersize=3.5)
            if extra16:
                i = int(np.where(p == 16)[0][0])
                ax.plot([16], [t[i]], marker="o", markersize=6, markerfacecolor="none",
                        color=ps.METHOD_COLOR["cpu"], linestyle="none")
            ideal = t[0] * p[0] / p
            ax.plot(p, ideal, color=pb.TEXT2, linewidth=0.7, linestyle=(0, (1, 3)))
            for m in ["C", "A"]:
                if (k[0], k[1], n, m) in gpu.index:
                    ax.axhline(gpu[(k[0], k[1], n, m)], color=ps.METHOD_COLOR[m],
                               linestyle=ps.STYLE[m], linewidth=1.3)
            ax.axvline(pcost, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.axvline(a.cpu_cores, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (8, 3)))
            ax.set_yscale("log")
            p_axis(ax, pmax)
        ttl = "Fatehi replays (Solid-gas-88)" if b == "fatehi" else b
        ps.heading(fig, H, f"CPU time against cores, GPU time as a line: {ttl}", sub)
        extra = [(plt.Line2D([], [], color=pb.TEXT2, linewidth=0.7, linestyle=(0, (1, 3))),
                  "linear from the fewest cores"),
                 (plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))),
                  f"cost-equivalent ({pcost:.0f} cores)"),
                 (plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (8, 3))),
                  f"one socket ({a.cpu_cores})")]
        ps.method_legend(fig, ["cpu", "C", "A"], extra)
        fig.savefig(os.path.join(out, f"scaling_{b}.png"), dpi=150)
        plt.close(fig)

    # Core-equivalent per workload.
    lab = [(ps.label_of(r.batch) if r.group == "fatehi" else f"{ps.label_of(r.mechanism)}, {r.batch}")
           for r in eq.itertuples()]
    H = 0.28 * len(eq) + 1.9
    fig, ax = plt.subplots(figsize=(9, H), facecolor=pb.SURFACE)
    fig.subplots_adjust(top=1 - 1.0 / H, bottom=1.05 / H, left=0.22, right=0.97)
    pb.style(ax, "cores of the CPU the GPU is worth (log scale)", "")
    y = np.arange(len(eq))[::-1]
    for j, m in enumerate(["C", "A"]):
        col = f"core_equiv_{m}"
        if col not in eq:
            continue
        v = eq[col].replace(np.inf, np.nan).values
        ax.barh(y + (0.2 if m == "C" else -0.2), v, height=0.38, color=ps.METHOD_COLOR[m],
                label=ps.METHOD[m])
        for yy, vv, tt in zip(y, eq[col].values, eq[f"{col}_text"].values):
            if np.isinf(vv):
                ax.annotate(tt, xy=(pmax, yy + (0.2 if m == "C" else -0.2)), fontsize=6.5,
                            va="center", color=pb.TEXT2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 96, 192])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.5, 2 * pmax)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=7.5)
    ax.grid(False, axis="y")
    ax.axvline(pcost, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axvline(a.cpu_cores, color=pb.TEXT2, linewidth=0.8, linestyle=(0, (8, 3)))
    ps.heading(fig, H, "Core-equivalent of the A30: CPU cores matching its time", sub)
    h, l = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))),
          plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (8, 3)))]
    l += [f"cost-equivalent ({pcost:.0f} cores)", f"one socket ({a.cpu_cores})"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(out, "equivalent.png"), dpi=150)
    plt.close(fig)

    cols = ["mechanism", "batch", "n", "core_equiv_C_text", "speedup_cost_C", "speedup_socket_C",
            "speedup_node_C", "core_equiv_A_text", "speedup_cost_A"]
    print(eq[[c for c in cols if c in eq]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
