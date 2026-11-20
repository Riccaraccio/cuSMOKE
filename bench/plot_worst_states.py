#!/usr/bin/env python3
"""Worst states of a speedup run, component by component (docs/speedup.md).

    python3 bench/plot_worst_states.py <run-dir> [--out DIR] [--top K] [--transparent]

Reads <run>/tight/<mech>_<batch>_tight<M>.bin (the tight reference of the
pool's first M states) and <run>/worst/<mech>_<batch>_{cpu,C,A}.bin
(bench/worst_states.sh). The error of a component is, as compare_batch's,
|y_k - ref_k| / (rtol |ref_k| + atol_k) at the result's tolerances, species
clamped to [0, 1]; a state's error is the largest over its components.

One PNG per batch (ignition, burning, mixed; fatehi for the replays), one row
per mechanism: left, the state with option C's largest error; right, the
state with the CPU's largest error. Each panel shows that state's K worst
components (largest over the three methods) for the CPU, C and A side by
side. Also worst_states.csv: every method's own worst state per workload.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_bench as pb  # noqa: E402

METHODS = ["cpu", "C", "A"]
LABELS = {"cpu": "CPU, CVODE per state", "C": "GPU option C", "A": "GPU option A"}
COLORS = {"cpu": pb.SERIES[0], "C": pb.SERIES[1], "A": pb.SERIES[2]}
SHORT = dict(pb.SHORT, **{"Solid-gas-88": "Solid-gas-88"})
ORDER = list(pb.NAMES) + ["Solid-gas-88"]
KINDS = {-1: "unknown", 0: "cold", 1: "ignition", 2: "burning", 3: "gated"}
FLOOR = 1e-6


def read_dataset(path):
    head = {}
    with open(path, "rb") as f:
        for line in iter(f.readline, b""):
            line = line.decode().rstrip("\n")
            if line == "data":
                break
            k, _, v = line.partition(" ")
            head[k] = v
        ns, n = int(head["ns"]), int(head["n"])
        kind = np.frombuffer(f.read(4 * n), dtype=np.int32)
        f.read(8 * n + 3 * 8 * n)                       # steps, P, rho, cp
        y0 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
        y1 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
    return {"mech": head["mechanism"], "batch": head["batch"], "ns": ns, "n": n,
            "species": head["species"].split(), "kind": kind, "y0": y0, "y1": y1,
            "rtol": float(head["rtol"]), "atol_Y": float(head["atol_Y"]),
            "atol_T": float(head["atol_T"])}


def component_errors(ref, res):
    """[n, ns+1] errors in the result's tolerance units, as compare_batch."""
    ns = ref["ns"]
    a, b = res["y1"].copy(), ref["y1"].copy()
    a[:, :ns] = np.clip(a[:, :ns], 0., 1.)
    b[:, :ns] = np.clip(b[:, :ns], 0., 1.)
    atol = np.full(ns + 1, res["atol_Y"])
    atol[ns] = res["atol_T"]
    e = np.abs(a - b) / (res["rtol"] * np.abs(b) + atol)
    return np.where(np.isnan(e), np.inf, e)


def panel(ax, ref, errs, s, top, title):
    names = ref["species"] + ["T"]
    worst = np.max([errs[m][s] for m in METHODS if m in errs], axis=0)
    idx = np.argsort(worst)[::-1][:top][::-1]           # largest at the top
    h = 0.26
    for j, m in enumerate(METHODS):
        if m not in errs:
            continue
        ax.barh(np.arange(len(idx)) + (1 - j) * h, np.clip(errs[m][s][idx], FLOOR, None),
                height=h, color=COLORS[m], label=LABELS[m])
    ax.set_yticks(np.arange(len(idx)))
    ax.set_yticklabels([names[k] for k in idx], fontsize=7)
    ax.set_xscale("log")
    ax.axvline(1., color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
    pb.style(ax, "error [tolerance units]", "")
    ax.grid(False, axis="y")
    ns = ref["ns"]
    kind = KINDS.get(int(ref["kind"][s]), "?")
    kind = "" if kind == "unknown" else f" ({kind})"
    ax.set_title(f"{title}: state {s}{kind}, T {ref['y0'][s, ns]:.0f} → {ref['y1'][s, ns]:.0f} K",
                 fontsize=7.5, color=pb.TEXT, loc="left")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--transparent", action="store_true")
    a = p.parse_args()
    plt.rcParams["savefig.transparent"] = a.transparent
    out = a.out or os.path.join(a.run, "plots")
    os.makedirs(out, exist_ok=True)

    work = {}   # (group, mech) -> (ref, errs, label)
    rows = ["workload,method,state,kind,T0,T_end,err,component,result,reference"]
    for f in sorted(glob.glob(os.path.join(a.run, "tight", "*_tight*.bin"))):
        name = re.sub(r"_tight\d+$", "", os.path.basename(f)[:-4])
        ref = read_dataset(f)
        errs = {}
        for m in METHODS:
            g = os.path.join(a.run, "worst", f"{name}_{m}.bin")
            if os.path.exists(g):
                errs[m] = component_errors(ref, read_dataset(g))
        if not errs:
            continue
        ns = ref["ns"]
        names = ref["species"] + ["T"]
        for m, e in errs.items():
            s = int(np.argmax(e.max(axis=1)))
            k = int(np.argmax(e[s]))
            res = read_dataset(os.path.join(a.run, "worst", f"{name}_{m}.bin"))
            rows.append(f"{name},{m},{s},{KINDS.get(int(ref['kind'][s]), '?')},"
                        f"{ref['y0'][s, ns]:.2f},{ref['y1'][s, ns]:.2f},{e[s, k]:.4g},{names[k]},"
                        f"{res['y1'][s, k]:.10g},{ref['y1'][s, k]:.10g}")
        mech = ref["mech"]
        group = "fatehi" if mech == "Solid-gas-88" else ref["batch"]
        label = SHORT.get(mech, mech) if group != "fatehi" else "Fatehi " + name.split("replay-")[-1]
        work[(group, name)] = (ref, errs, label, mech)

    with open(os.path.join(out, "worst_states.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")

    gpu = "?"
    log = os.path.join(a.run, "worst", "log.txt")   # the GPU of the reruns
    if os.path.exists(log):
        for line in open(log):
            if line.startswith("# GPU"):
                gpu = pb.short_gpu(line[5:].strip())
                break
    for group in ["ignition", "burning", "mixed", "fatehi"]:
        items = sorted([(k, v) for k, v in work.items() if k[0] == group],
                       key=lambda kv: (ORDER.index(kv[1][3]) if kv[1][3] in ORDER else 99, kv[0][1]))
        if not items:
            continue
        nrow = len(items)
        fig, axes = plt.subplots(nrow, 2, figsize=(10, 2.5 * nrow + 1.3), facecolor=pb.SURFACE,
                                 squeeze=False)
        H = 2.5 * nrow + 1.3
        fig.subplots_adjust(top=1 - 1.15 / H, bottom=0.75 / H, left=0.12, right=0.98,
                            hspace=0.55, wspace=0.28)
        for r, (_, (ref, errs, label, _)) in enumerate(items):
            for c, who in enumerate(["C", "cpu"]):
                ax = axes[r, c]
                if who not in errs:
                    ax.set_visible(False)
                    continue
                s = int(np.argmax(errs[who].max(axis=1)))
                panel(ax, ref, errs, s, a.top,
                      f"{label}, {'C' if who == 'C' else 'CPU'}'s worst")
        h, l = axes[0, 0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=pb.TEXT2, linewidth=0.8, linestyle=(0, (4, 3))))
        l.append("1 tolerance unit")
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
                   labelcolor=pb.TEXT, bbox_to_anchor=(0.5, 0.0))
        tol = "the run's tolerances" if group == "fatehi" else "rtol 1e-7"
        # Title and subtitle at fixed inches from the top (pb.title uses
        # figure fractions, which crowd the first row of a tall figure).
        fig.text(0.01, 1 - 0.12 / H, f"Worst states, component by component: {group}", ha="left",
                 va="top", fontsize=11.5, color=pb.TEXT, fontweight="semibold")
        fig.text(0.01, 1 - 0.45 / H,
                 f"reruns on {gpu}; errors against the tight reference at {tol}; "
                 f"each state's {a.top} worst components; option A in a batch of the M states",
                 ha="left", va="top", fontsize=8, color=pb.TEXT2)
        fig.savefig(os.path.join(out, f"worst_states_{group}.png"), dpi=150)
        plt.close(fig)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
