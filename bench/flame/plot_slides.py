#!/usr/bin/env python3
"""Slide figures (16:9) of the premixed-flame work on the A30: docs/premixed-flame.md
and docs/flame-transport.md (branch gpu-transport).

    python3 bench/flame/plot_slides.py <slides-dir>

<slides-dir> holds data/flame_a30_<job>/ (its pull.sh fetches them from the
cluster) and receives figures/. Each figure names its runs by job below; a run
still going (no wall time in run.info) is left out, so rerun after pull.sh as
jobs finish. Figures:
  progression_<case>.png  wall time per configuration, split into chemistry,
                          transport, LU (DAE + NLS) and the rest
  soot_<case>.png         T, fv, N, d43 along the flame (cpu solid, others dashed)
                          and each run's difference from the cpu run underneath
  agreement_<case>.png    per species: max |Y - Y_cpu| against the species' peak
  chemistry_share.png     CPU cost per point of rates and transport against Ns;
                          chemistry's share of split-cpu and the GPU's ceiling
  speedup.png             speedup over v0.23.0 per mechanism and configuration
  memory.png              peak resident memory per configuration, against v0.23.0's
                          (data/memory.txt, from SGE accounting by pull.sh)
"""
import argparse
import filecmp
import os
import re
import sys
import textwrap

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(here))
import plot_bench as pb  # noqa: E402  (palette, colors)
import summarize  # noqa: E402  (timers of a run)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

HEPTANE, C2H4 = "creck2003_tot_ht_lt_soot_nox_621", "c2h4_rich_621"
SMALL = ["hydrogen", "gri30", "creck2003_c1c3_ht_114"]

# Configuration -> slide label, color, marker
LABEL = {
    "cpu": "OpenSMOKE++ v0.23.0",
    "split-cpu": "split Jacobian (CPU)",
    "gpu-warp": "GPU rates",
    "split-gpu": "split J + GPU rates",
    "split-gpu-tp": "+ transport reuse",
    "split-gpu-gt": "+ GPU transport",
}
ORDER = list(LABEL)
COLOR = {"cpu": "#52514e", "split-cpu": pb.SERIES[1], "gpu-warp": pb.SERIES[4],
         "split-gpu": pb.SERIES[0], "split-gpu-tp": pb.SERIES[3], "split-gpu-gt": pb.SERIES[2]}
MARKER = {r: pb.MARKERS[i] for i, r in enumerate(ORDER)}

# Which job holds each (case, configuration) for the slides
RUNS = {
    HEPTANE: {"cpu": 671714, "split-cpu": 671715, "gpu-warp": 671716, "split-gpu": 674606,
              "split-gpu-tp": 675057, "split-gpu-gt": 674897},
    C2H4: {"cpu": 674464, "split-cpu": 674465, "split-gpu": 674466, "gpu-warp": 674466,
           "split-gpu-gt": 675248},
    "creck2003_tot_ht_368": {"cpu": 671711, "split-cpu": 671712, "split-gpu": 671713,
                             "gpu-warp": 671713},
}
for m in SMALL:
    RUNS[m] = {r: 675247 for r in ("cpu", "split-cpu", "split-gpu", "split-gpu-tp",
                                   "split-gpu-gt")}
SMALL_FALLBACK = 671157  # the 12-02 timing pass, for cost per point until 675247 ends

CASE_TITLE = {
    HEPTANE: "n-heptane/air, φ 1 (CRECK 621 species)",
    C2H4: "C2H4/air, φ 2.34, sooting (CRECK 621 species)",
}
SPECIES = {"hydrogen": 21, "gri30": 53, "creck2003_c1c3_ht_114": 114,
           "creck2003_tot_ht_368": 368, HEPTANE: 621}

W, H = 13.33, 7.5  # inches, 16:9
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})


def style(ax, xlabel="", ylabel=""):
    pb.style(ax, xlabel, ylabel)
    ax.tick_params(which="both", labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)


def caption(fig, text):
    fig.text(0.01, 0.012, textwrap.fill(text, 175), ha="left", va="bottom", fontsize=10,
             color=pb.TEXT2, linespacing=1.3)


def run_dir(data, case, config):
    job = RUNS.get(case, {}).get(config)
    if job is None:
        return None
    path = os.path.join(data, f"flame_a30_{job}", case, config)
    return path if os.path.exists(os.path.join(path, "run.info")) else None


def timers(data, case, config):
    """Timers of a finished run (exit 0), or None."""
    path = run_dir(data, case, config)
    if path is None:
        return None
    t = summarize.parse_run(path)
    if t.get("status") != 0 or "wall" not in t:
        return None
    t["host"] = next((ln.split()[1] for ln in open(os.path.join(path, "run.info"))
                      if ln.startswith("host:")), "?")
    t["job"] = RUNS[case][config]
    return t


def read_table(path):
    with open(path) as f:
        header = [re.sub(r"\(\d+\)$", "", h) for h in f.readline().split()]
    return header, np.loadtxt(path, skiprows=1, ndmin=2)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=150, facecolor=pb.SURFACE)
    plt.close(fig)
    print(path)


# --- progression: where the time goes, configuration by configuration ---------------

PARTS = [("chemistry", pb.SERIES[0], None), ("transport", pb.SERIES[1], None),
         ("LU (DAE + NLS)", pb.SERIES[6], None), ("rest (fluxes, thermo, solver)", pb.SERIES[2], None),
         ("LU + rest, not timed apart", "#b9b8b3", "//")]


def split_time(t):
    chem = t.get("kinetics", 0) + t.get("split_chemistry", 0)
    tr = t.get("transport", 0)
    rest = t["wall"] - chem - tr
    if "dae_lu" in t:
        lu = t["dae_lu"] + t.get("nls_lu", 0)
        return [chem, tr, lu, rest - lu, 0]
    return [chem, tr, 0, 0, rest]


def plot_progression(data, out, case, configs):
    rows = [(c, timers(data, case, c)) for c in configs]
    rows = [(c, t) for c, t in rows if t]
    if len(rows) < 2 or rows[0][0] != "cpu":
        return
    fig, ax = plt.subplots(figsize=(W, H), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.25, right=0.93, top=0.95, bottom=0.25)
    style(ax, "wall time [h]")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    y = np.arange(len(rows))[::-1]
    base = rows[0][1]["wall"]
    used = set()
    for yi, (c, t) in zip(y, rows):
        left = 0.0
        for k, v in enumerate(split_time(t)):
            if v <= 0:
                continue
            name, color, hatch = PARTS[k]
            ax.barh(yi, v / 3600, left=left, height=0.64, color=color, hatch=hatch,
                    edgecolor=pb.SURFACE if hatch is None else "#8a8984", linewidth=1.2)
            left += v / 3600
            used.add(k)
        ax.text(t["wall"] / 3600, yi, f"  {t['wall'] / 3600:.1f} h   {base / t['wall']:.2f}×",
                va="center", ha="left", fontsize=13, color=pb.TEXT, fontweight="bold")
        ax.text(-0.01, yi - 0.2, f"job {t['job']}, {t['host']}", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=9.5, color=pb.TEXT2)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[c] for c, _ in rows], fontsize=14, color=pb.TEXT,
                       va="bottom")
    ax.set_xlim(0, base / 3600 * 1.22)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=PARTS[k][1], hatch=PARTS[k][2],
                             edgecolor="#8a8984" if PARTS[k][2] else PARTS[k][1])
               for k in sorted(used)]
    fig.legend(handles, [PARTS[k][0] for k in sorted(used)], loc="lower center",
               bbox_to_anchor=(0.55, 0.075), ncol=len(handles), frameon=False, fontsize=12,
               labelcolor=pb.TEXT)
    hosts = sorted({t["host"] for _, t in rows})
    caption(fig, f"{CASE_TITLE.get(case, case)}. A30 + EPYC 9684X, serial CPU, Release; speedup "
            f"over v0.23.0 at the bar end. {'Nodes' if len(hosts) > 1 else 'Node'} {', '.join(hosts)} "
            "shared with other users' jobs"
            + (": runs on different nodes compare to ~10%." if len(hosts) > 1 else "."))
    save(fig, out, f"progression_{case}.png")


# --- soot flame: profiles and differences -----------------------------------------

SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SPECIES_NAME = {"NC7H16": "n-C₇H₁₆"}

# Key species per flame for plot_species: fuel, products, radicals, intermediates, precursors
KEY_SPECIES = {
    C2H4: ["C2H4", "CO", "OH", "C2H2", "C6H6", "C16H10"],
    HEPTANE: ["NC7H16", "CO", "OH", "CH2O", "C2H2", "NO"],
}


def profile_figure(data, out, case, configs, table, qty, name, cap, xlim, mask_col=None,
                   diff_top=None):
    """Top: each quantity along the flame, v0.23.0 thick gray, the others dashed. Bottom:
    difference from v0.23.0 on its grid (|ΔT| in K, the others over their peak).
    qty: [(column, title, log y, scale)]; scale divides the plotted profile (title says it)."""
    ref = run_dir(data, case, "cpu")
    if ref is None or timers(data, case, "cpu") is None:
        return
    rh, rd = read_table(os.path.join(ref, "Output", table))
    xr = rd[:, rh.index("x[cm]")]
    others = [c for c in configs if c != "cpu" and timers(data, case, c)]
    same = []  # (config, earlier config) with byte-identical output: the later line hides it
    for i, c in enumerate(others):
        for e in others[:i]:
            if filecmp.cmp(os.path.join(run_dir(data, case, c), "Output", table),
                           os.path.join(run_dir(data, case, e), "Output", table), shallow=False):
                same.append((c, e))
                break
    if same:
        cap += " " + "; ".join(f"{LABEL[c]}: output identical byte for byte to {LABEL[e]}, "
                               "whose line it covers" for c, e in same) + "."
    if mask_col is not None:
        m_ref = rd[:, rh.index(mask_col)]
        masked = m_ref > 1e-3 * m_ref.max()
    n = len(qty)
    fig, axes = plt.subplots(2, n, figsize=(W, H), facecolor=pb.SURFACE, sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07 if n <= 4 else 0.06, right=0.98, top=0.93, bottom=0.2,
                        hspace=0.2, wspace=0.3 if n <= 4 else 0.38)
    floor = 1e-16
    diffs = []
    for j, (col, label, logy, scale) in enumerate(qty):
        top, bot = axes[0, j], axes[1, j]
        style(top)
        style(bot, "x [cm]")
        top.set_title(label, loc="left", color=pb.TEXT)
        q_ref = rd[:, rh.index(col)]
        mask = masked if (mask_col is not None and col.startswith("d43")) \
            else np.ones_like(q_ref, dtype=bool)
        top.plot(xr[mask], q_ref[mask] / scale, color=COLOR["cpu"], linewidth=5, alpha=0.35,
                 label=LABEL["cpu"])
        if logy:
            top.set_yscale("log")
            top.set_ylim(q_ref.max() * 1e-6, q_ref.max() * 3)
        for c in others:
            h, d = read_table(os.path.join(run_dir(data, case, c), "Output", table))
            q = np.interp(xr, d[:, h.index("x[cm]")], d[:, h.index(col)])
            top.plot(xr[mask], q[mask] / scale, color=COLOR[c], linewidth=1.6,
                     linestyle=(0, (5, 3)), label=LABEL[c])
            if col == "T[K]":
                diff = np.abs(q - q_ref)
            else:
                diff = np.abs(q - q_ref) / np.max(np.abs(q_ref[mask]))
            in_view = mask & (xr >= xlim[0]) & (xr <= xlim[1])
            diffs.append(diff[in_view].max())
            bot.plot(xr[mask], np.maximum(diff[mask], floor), color=COLOR[c], linewidth=1.6,
                     label=LABEL[c])
        bot.set_yscale("log")
        bot.set_title("|ΔT| [K]" if col == "T[K]" else "|Δ| / peak", loc="left", fontsize=12,
                      color=pb.TEXT2)
        top.set_xlim(*xlim)
    # one difference scale for the row: decades every 3, up to the largest difference
    hi = diff_top if diff_top is not None else max(-6, int(np.ceil(np.log10(max(diffs + [1e-6])))))
    for bot in axes[1]:
        bot.set_ylim(floor / 3, 10.0 ** hi * 3)
        bot.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(hi, -16, -3)))
        bot.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"1e{int(round(np.log10(v)))}" if v > 0 else ""))
        bot.yaxis.set_minor_formatter(mticker.NullFormatter())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=len(labels), frameon=False, fontsize=12, labelcolor=pb.TEXT)
    caption(fig, cap)
    save(fig, out, name)


def plot_soot(data, out, case, configs, xlim=(1.0, 3.0), note=None):
    qty = [("T[K]", "temperature [K]", False, 1.0),
           ("fv(tot)[-]", "soot volume fraction", True, 1.0),
           ("N(tot)[cm-3]", "particles [cm⁻³]", True, 1.0),
           ("d43(tot)(nm)", "d43 [nm]", False, 1.0)]
    cap = (f"{CASE_TITLE.get(case, case)}; Polimi soot model. Bottom: difference from "
           "v0.23.0 on its grid (T in K, the others over their peak), below 1e-16 drawn at "
           "1e-16. " + (note if note else "The differences are at the print precision of the "
                        "output files. ") + "d43 only where fv > 1e-3 of its peak.")
    profile_figure(data, out, case, configs, "Solution.soot.out", qty, f"soot_{case}.png", cap,
                   xlim, mask_col="fv(tot)[-]", diff_top=None if note else -6)


def plot_species(data, out, case, configs, xlim=(1.0, 3.0)):
    ref = run_dir(data, case, "cpu")
    if ref is None:
        return
    rh, rd = read_table(os.path.join(ref, "Output", "Solution.final.out"))
    qty = []
    for sp in KEY_SPECIES[case]:
        peak = rd[:, rh.index(sp + "_w")].max()
        e = int(np.floor(np.log10(peak)))
        name = SPECIES_NAME.get(sp, sp.translate(SUB))
        qty.append((sp + "_w", f"{name}  [10{str(e).replace('-', '⁻').translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}]",
                    False, 10.0 ** e))
    names = {"C6H6": "C₆H₆ benzene", "C16H10": "C₁₆H₁₀ pyrene"}
    named = ", ".join(v for k, v in names.items() if k in KEY_SPECIES[case])
    cap = (f"{CASE_TITLE.get(case, case)}: mass fractions of key species (top, in the unit in "
           f"brackets{'; ' + named if named else ''}). Bottom: difference from v0.23.0 on its grid over the species' peak, below "
           "1e-16 drawn at 1e-16. Every species: agreement figure.")
    profile_figure(data, out, case, configs, "Solution.final.out", qty, f"species_{case}.png",
                   cap, xlim)


# --- agreement: every species ------------------------------------------------------

def plot_agreement(data, out, case, configs):
    ref = run_dir(data, case, "cpu")
    if ref is None or timers(data, case, "cpu") is None:
        return
    rn, rd = read_table(os.path.join(ref, "Output", "Solution.final.out"))
    xr = rd[:, rn.index("x[cm]")]
    sp = [i for i, c in enumerate(rn) if c.endswith("_w")]
    peak = np.max(np.abs(rd[:, sp]), axis=0)
    others = [c for c in configs if c != "cpu" and timers(data, case, c)]
    fig, axes = plt.subplots(1, len(others), figsize=(W, H), facecolor=pb.SURFACE,
                             sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2, wspace=0.08)
    floor = 1e-20
    keep = peak > 1e-25
    for ax, c in zip(axes, others):
        style(ax, "species peak Y")
        n, d = read_table(os.path.join(run_dir(data, case, c), "Output", "Solution.final.out"))
        x = d[:, n.index("x[cm]")]
        diff = np.array([np.max(np.abs(np.interp(xr, x, d[:, n.index(rn[i])]) - rd[:, i]))
                         for i in sp])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.scatter(peak[keep], np.maximum(diff[keep], floor), s=14, color=COLOR[c],
                   marker=MARKER[c], edgecolors=pb.SURFACE, linewidths=0.4, alpha=0.85)
        for rel in (1e-6, 1e-10):
            ax.plot([1e-25, 1], [rel * 1e-25, rel], color=pb.TEXT2, linewidth=0.8,
                    linestyle=(0, (4, 3)))
            ax.annotate(f"{rel:g} of peak", (1e-2, rel * 1e-2), xytext=(-2, 3),
                        textcoords="offset points", ha="right", va="bottom", fontsize=9,
                        color=pb.TEXT2, rotation=0)
        ax.set_title(LABEL[c], loc="left", color=COLOR[c], fontweight="bold")
        ax.set_xlim(1e-25, 2)
        ax.set_ylim(floor / 3, 1e-4)
        ax.xaxis.set_major_locator(mticker.FixedLocator([1e-20, 1e-10, 1.0]))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(-20, -3, 4)))
    axes[0].set_ylabel("max |Y − Y_v0.23| along the flame")
    caption(fig, f"{CASE_TITLE.get(case, case)}: {int(keep.sum())} species with peak above "
            f"1e-25, each run against v0.23.0; differences below {floor:g} drawn at {floor:g}.")
    save(fig, out, f"agreement_{case}.png")


# --- chemistry's share and the GPU's ceiling -----------------------------------------

def plot_chemistry_share(data, out):
    cost, share = [], []
    for case, ns in SPECIES.items():
        t = timers(data, case, "cpu")
        if t is None and case in SMALL:
            path = os.path.join(data, f"flame_a30_{SMALL_FALLBACK}", case, "cpu")
            t = summarize.parse_run(path) if os.path.exists(path) else None
        if t and t.get("points"):
            cost.append((ns, 1e6 * t["kinetics"] / t["points"], 1e6 * t["transport"] / t["points"],
                         case))
        s = timers(data, case, "split-cpu")
        if s is None and case in SMALL:
            path = os.path.join(data, f"flame_a30_{SMALL_FALLBACK}", case, "split-cpu")
            s = summarize.parse_run(path) if os.path.exists(path) else None
        if s and "wall" in s:
            chem = s.get("kinetics", 0) + s.get("split_chemistry", 0)
            share.append((ns, chem / s["wall"], case))
    if len(cost) < 2:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.2, wspace=0.28)
    ticks = [n for n, *_ in cost]
    names = {n: pb.SHORT.get(c, c) for n, *_, c in cost}

    style(a1, "species in the mechanism", "CPU time per grid point [µs]")
    a1.set_xscale("log")
    a1.set_yscale("log")
    ns = np.array([p[0] for p in cost], dtype=float)
    for k, (label, idx) in enumerate((("rates", 1), ("transport", 2))):
        v = np.array([p[idx] for p in cost])
        a1.plot(ns, v, color=pb.SERIES[k], marker=pb.MARKERS[k], markersize=9, linewidth=2.5,
                markeredgecolor=pb.SURFACE)
        a1.annotate(label, (ns[-1], v[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=13, color=pb.SERIES[k], fontweight="bold")
    i114 = list(ns).index(114) if 114 in ns else 0
    x = np.array([ns[0], ns[-1]])
    a1.plot(x, cost[i114][2] * (x / ns[i114]) ** 2, color=pb.TEXT2, linewidth=1,
            linestyle=(0, (4, 3)))
    a1.annotate("∝ Ns²", (200, cost[i114][2] * (200 / ns[i114]) ** 2), xytext=(8, -14),
                textcoords="offset points", va="top", fontsize=11, color=pb.TEXT2)
    a1.set_title("Transport outgrows the rates", loc="left", color=pb.TEXT)

    style(a2, "species in the mechanism", "chemistry's share of split-cpu wall time")
    a2.set_xscale("log")
    if share:
        sn = np.array([p[0] for p in share], dtype=float)
        sv = np.array([p[1] for p in share])
        a2.plot(sn, 100 * sv, color=pb.SERIES[0], marker="o", markersize=9, linewidth=2.5,
                markeredgecolor=pb.SURFACE)
        for n, v in zip(sn, sv):
            a2.annotate(f"{100 * v:.1f}%\nceiling {1 / (1 - v):.2f}×", (n, 100 * v),
                        xytext=(0, 12), textcoords="offset points", ha="center", va="bottom",
                        fontsize=11, color=pb.TEXT)
        a2.set_ylim(0, max(100 * sv) * 1.45)
    a2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    a2.set_title("…so the GPU's ceiling on chemistry falls", loc="left", color=pb.TEXT)
    for ax in (a1, a2):
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(n) for n in ticks]))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(ticks[0] / 1.4, ticks[-1] * 1.6)
    jobs_small = "675247" if timers(data, "gri30", "cpu") else f"{SMALL_FALLBACK}"
    caption(fig, "21 H2/CO, 53 GRI 3.0, 114 CRECK C1-C3, 368 CRECK TOT HT, 621 CRECK TOT HT LT "
            "soot NOx (n-heptane). A30 node, EPYC 9684X, serial CPU. Left: v0.23.0 runs, per "
            "residual point. "
            "Right: ceiling = wall / (wall − chemistry) for anything that makes chemistry free. "
            f"Jobs {jobs_small} (H2/CO, GRI, CRECK 114), 671711-12 (368), 671714-15 (621); "
            "loaded nodes.")
    save(fig, out, "chemistry_share.png")


# --- speedup over v0.23.0 per mechanism ----------------------------------------------

def plot_speedup(data, out):
    cases = SMALL + [HEPTANE, C2H4]
    configs = ["split-cpu", "split-gpu", "split-gpu-tp", "split-gpu-gt"]
    vals = {}
    for case in cases:
        base = timers(data, case, "cpu")
        if base is None:
            continue
        for c in configs:
            t = timers(data, case, c)
            if t:
                vals[(case, c)] = (base["wall"] / t["wall"], t["host"] != base["host"])
    present = [c for c in cases if any((c, k) in vals for k in configs)]
    if not present:
        return
    fig, ax = plt.subplots(figsize=(W, H), facecolor=pb.SURFACE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.27)
    style(ax, "", "speedup over v0.23.0 (wall)")
    ax.grid(False, axis="x")
    width = 0.8 / len(configs)
    crossed = False
    for k, c in enumerate(configs):
        for i, case in enumerate(present):
            if (case, c) not in vals:
                continue
            v, other_node = vals[(case, c)]
            crossed |= other_node
            xi = i - 0.4 + width * (k + 0.5)
            ax.bar(xi, v, width * 0.92, color=COLOR[c], hatch="//" if other_node else None,
                   edgecolor=pb.SURFACE, linewidth=0)
            ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=pb.TEXT)
    ax.axhline(1, color=pb.TEXT2, linewidth=1)
    ax.set_xticks(range(len(present)))
    ax.set_xlim(-0.55, len(present) - 0.45)
    tick = {**{m: f"{pb.SHORT[m]}\n{SPECIES[m]} species" for m in SMALL},
            HEPTANE: "n-heptane φ 1\n621 species", C2H4: "C2H4 φ 2.34, soot\n621 species"}
    ax.set_xticklabels([tick[c] for c in present], fontsize=13, color=pb.TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in configs]
    labels = [LABEL[c] for c in configs]
    if crossed:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#b9b8b3", hatch="//",
                                     edgecolor=pb.SURFACE))
        labels.append("other node than v0.23.0 (~10%)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.085),
               ncol=len(handles), frameon=False, fontsize=12, labelcolor=pb.TEXT)
    caption(fig, "A30 + EPYC 9684X, serial CPU, Release. H2/CO, GRI, CRECK 114: one job, one "
            "node (675247). n-heptane: v0.23.0 and split-cpu on node-c-2 (load ~180, jobs "
            "671714-15), the rest on node-c-1 (load ~80; same-node split J + GPU rates, job "
            "671716: 1.39×). C2H4: node-c-2 (674464-66), GPU transport on node-c-1 (675248).")
    save(fig, out, "speedup.png")


# --- memory: peak resident memory per configuration --------------------------------

MEMORY_CASES = [("creck2003_tot_ht_368", "CH4/air (CRECK 368)"),
                (HEPTANE, "n-heptane/air (CRECK 621)"),
                (C2H4, "C2H4/air sooting (CRECK 621)")]
MEMORY_CONFIGS = ["cpu", "split-cpu", "split-gpu", "split-gpu-tp", "split-gpu-gt"]


def peak_memory(data):
    """job -> peak resident memory [GB] (data/memory.txt, written by pull.sh from qacct)."""
    path = os.path.join(data, "memory.txt")
    if not os.path.exists(path):
        return {}
    return {int(ln.split()[0]): float(ln.split()[2]) / 1e3 for ln in open(path) if ln.strip()}


def shared_job(case, config):
    """True if the job of (case, config) also ran another configuration of this case."""
    job = RUNS[case][config]
    return sum(1 for j in RUNS[case].values() if j == job) > 1


def plot_memory(data, out):
    mem = peak_memory(data)
    panels = []
    for case, title in MEMORY_CASES:
        rows = [(c, timers(data, case, c)) for c in MEMORY_CONFIGS if c in RUNS.get(case, {})]
        rows = [(c, t) for c, t in rows if t and t["job"] in mem]
        if rows and rows[0][0] == "cpu":
            panels.append((case, title, rows))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(W, H), facecolor=pb.SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.9, bottom=0.24, wspace=0.3)
    y = np.arange(len(MEMORY_CONFIGS))[::-1]
    ypos = dict(zip(MEMORY_CONFIGS, y))
    base_color = "#c9c8c3"
    per_point, walls = {}, []
    for ax, (case, title, rows) in zip(axes, panels):
        style(ax, "peak memory [GB]")
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        base = mem[rows[0][1]["job"]]
        grid = rows[0][1]["grid"]
        top = max(mem[t["job"]] for _, t in rows)
        for c, t in rows:
            m, yi = mem[t["job"]], ypos[c]
            per_point[(case, c)] = m * 1e3 / t["grid"]
            if case in (HEPTANE, C2H4):
                walls.append(t["wall"] / 3600)
            if c == "cpu":
                ax.barh(yi, m, height=0.64, color=COLOR["cpu"], edgecolor=pb.SURFACE, linewidth=1.2)
                label = f"  {m:.1f} GB"
            else:
                ax.barh(yi, base, height=0.64, color=base_color, edgecolor=pb.SURFACE, linewidth=1.2)
                ax.barh(yi, m - base, left=base, height=0.64, color=COLOR[c], edgecolor=pb.SURFACE,
                        linewidth=1.2)
                label = f"  {m:.1f} GB  {100 * (m / base - 1):+.0f}%" + (" †" if shared_job(case, c) else "")
            ax.text(m, yi, label, va="center", ha="left", fontsize=12.5, color=pb.TEXT,
                    fontweight="bold" if c == "cpu" else "normal")
        ax.axvline(base, color=pb.TEXT2, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        ax.set_xlim(0, top * 1.75)
        ax.set_title(f"{title}\n{grid} grid points", loc="left", color=pb.TEXT, fontsize=13)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[c] for c in MEMORY_CONFIGS], fontsize=14, color=pb.TEXT)
    fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=base_color)],
               ["v0.23.0's peak; the coloured part of each bar is what the configuration adds"],
               loc="lower center", bbox_to_anchor=(0.59, 0.105), frameon=False, fontsize=12,
               labelcolor=pb.TEXT)
    pp = [f"{LABEL[c]} {per_point[(HEPTANE, c)]:.1f}/{per_point[(C2H4, c)]:.1f}"
          for c in MEMORY_CONFIGS if (HEPTANE, c) in per_point and (C2H4, c) in per_point]
    caption(fig, "Peak resident memory of each A30 run (SGE ru_maxrss of its job). Per final grid "
            "point the 621 flames peak at the same value although their runs last "
            f"{min(walls):.0f} to {max(walls):.0f} h, so the "
            "memory follows the grid and does not grow during a run (MB per point, n-heptane/C2H4: "
            + "; ".join(pp) + "). † the job also ran GPU rates without the split Jacobian, its peak "
            "is the larger of the two (on n-heptane the split-gpu run alone, job 674606, peaks within 0.1%).")
    save(fig, out, "memory.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slides_dir")
    a = ap.parse_args()
    data = os.path.join(a.slides_dir, "data")
    out = os.path.join(a.slides_dir, "figures")
    os.makedirs(out, exist_ok=True)
    plot_progression(data, out, HEPTANE,
                     ["cpu", "split-cpu", "split-gpu", "split-gpu-tp", "split-gpu-gt"])
    plot_progression(data, out, C2H4, ["cpu", "split-cpu", "gpu-warp", "split-gpu",
                                       "split-gpu-gt"])
    c2h4_runs = ["cpu", "split-cpu", "gpu-warp", "split-gpu", "split-gpu-gt"]
    heptane_runs = ["cpu", "split-cpu", "split-gpu", "split-gpu-tp", "split-gpu-gt"]
    plot_soot(data, out, C2H4, c2h4_runs)
    plot_species(data, out, C2H4, c2h4_runs)
    plot_soot(data, out, HEPTANE, heptane_runs,
              note="This flame forms no soot: fv peaks at 2.7e-20 and the particles at ~5 cm⁻³, "
                   "so its soot profiles are numerical noise and differ between runs by up to "
                   "their own size; T agrees to 1e-9 K. ")
    plot_species(data, out, HEPTANE, heptane_runs)
    for case in (HEPTANE, C2H4):
        plot_agreement(data, out, case, ORDER)
    plot_chemistry_share(data, out)
    plot_speedup(data, out)
    plot_memory(data, out)


if __name__ == "__main__":
    sys.exit(main())
