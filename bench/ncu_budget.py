#!/usr/bin/env python3
"""Aggregate an ncu --csv --page raw log of gpu__time_duration.sum per kernel.

usage: ncu_budget.py <csv> <n_states> <rhs_launches_total> [<steps>]

Per kernel: launches in the window, mean duration, share of the window.
Whole-run estimate: every kernel's launches scaled by (total batch_rhs
launches) / (batch_rhs launches in the window).
"""
import csv, re, sys
from collections import defaultdict

path, n = sys.argv[1], int(sys.argv[2])
rhs_total = int(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else None

lines = [l for l in open(path) if not l.startswith("==")]
rows = list(csv.reader(lines))
h = rows[0]
ki, ti, bi, gi = (h.index(c) for c in ("Kernel Name", "gpu__time_duration.sum", "Block Size", "Grid Size"))
unit = rows[1][ti]
scale = {"nsecond": 1e-6, "ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0, "second": 1e3, "s": 1e3}[unit]  # -> ms

def short(name):
    name = re.sub(r"\(.*$", "", name)          # drop parameter list
    return name.strip()

agg = defaultdict(lambda: [0, 0.0, set()])
for r in rows[2:]:
    if len(r) <= ti or not r[ti]:
        continue
    k = short(r[ki])
    d = float(r[ti].replace(",", "")) * scale
    a = agg[k]
    a[0] += 1; a[1] += d; a[2].add(f"{r[gi]}x{r[bi]}")

tot = sum(a[1] for a in agg.values())
rhs = [k for k in agg if "batch_rhs_kernel" in k]
rhs_win = sum(agg[k][0] for k in rhs)
f = rhs_total / rhs_win if rhs_win else float("nan")

print(f"{path}: n = {n}, window {sum(a[0] for a in agg.values())} launches, "
      f"{rhs_win} batch_rhs, GPU time {tot:.1f} ms (base clocks)")
print(f"{'kernel':60s} {'launches':>8s} {'mean ms':>9s} {'us/state':>9s} {'share':>6s} {'run est s':>9s}  grid x block")
for k, (c, d, cfg) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{k[:60]:60s} {c:8d} {d/c:9.3f} {1e3*d/c/n:9.4f} {100*d/tot:5.1f}% {d*f/1e3:9.2f}  {' '.join(sorted(cfg))}")
print(f"whole-run GPU estimate: {tot*f/1e3:.1f} s" + (f", {tot*f/steps:.1f} ms per step ({steps} steps)" if steps else ""))
