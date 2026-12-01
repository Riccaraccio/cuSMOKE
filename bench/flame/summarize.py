#!/usr/bin/env python3
"""Table of premixed-flame runs (run_flame.sh directories), for docs/premixed-flame.md.

    bench/flame/summarize.py <results-dir> [--csv FILE]

<results-dir> holds <mechanism>/<tag>/ runs. Per run: wall time, S_L, grid
points, Properties() calls and point evaluations, and the Properties() timers
(thermo, transport, kinetics; with cuSMOKE the GPU's host, transfer and kernel
times; with @SplitJacobian the split Jacobians' chemistry), all in seconds.
"""
import csv
import os
import re
import sys

KEYS = [
    ("calls", r"^\s*calls:\s*(\S+)"),
    ("points", r"^\s*points:\s*(\S+)"),
    ("properties", r"^\s*total \[s\]:\s*(\S+)"),
    ("thermo", r"^\s*thermo \[s\]:\s*(\S+)"),
    ("transport", r"^\s*transport \[s\]:\s*(\S+)"),
    ("kinetics", r"^\s*kinetics \[s\]:\s*(\S+)"),
    ("gpu_host", r"^\s*cuSMOKE host \[s\]:\s*(\S+)"),
    ("gpu_transfer", r"^\s*cuSMOKE transfer \[s\]:\s*(\S+)"),
    ("gpu_kernel", r"^\s*cuSMOKE kernel \[s\]:\s*(\S+)"),
    ("split_jacobians", r"^\s*split Jacobians:\s*(\S+)"),
    ("split_states", r"^\s*split Jacobian states:\s*(\S+)"),
    ("split_chemistry", r"^\s*split Jacobian chemistry \[s\]:\s*(\S+)"),
    ("cpu_total", r"Time to complete the overall simulation:\s*(\S+)"),
]


def parse_run(path):
    row = {}
    info = os.path.join(path, "run.info")
    if os.path.exists(info):
        for line in open(info):
            if line.startswith("wall_s:"):
                row["wall"] = float(line.split()[1])
            if line.startswith("status:"):
                row["status"] = int(line.split()[1])
    log = os.path.join(path, "run.log")
    if os.path.exists(log):
        for line in open(log, errors="replace"):
            for key, pattern in KEYS:
                m = re.search(pattern, line)
                if m:
                    row[key] = float(m.group(1))
    sol = os.path.join(path, "Output", "Solution.final.out")
    if os.path.exists(sol):
        with open(sol) as f:
            header = [re.sub(r"\(\d+\)$", "", h) for h in f.readline().split()]
            first = f.readline().split()
            row["SL"] = float(first[header.index("v[cm/s]")])
            row["grid"] = 1 + sum(1 for _ in f)
    return row


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    rows = []
    for mech in sorted(os.listdir(root)):
        mdir = os.path.join(root, mech)
        if not os.path.isdir(mdir):
            continue
        for tag in sorted(os.listdir(mdir)):
            rdir = os.path.join(mdir, tag)
            if os.path.isdir(rdir):
                r = parse_run(rdir)
                r["mechanism"], r["run"] = mech, tag
                rows.append(r)

    cols = ["mechanism", "run", "wall", "SL", "grid", "calls", "points", "properties", "thermo",
            "transport", "kinetics", "gpu_host", "gpu_transfer", "gpu_kernel", "split_jacobians",
            "split_states", "split_chemistry"]
    fmt = {"wall": "{:.1f}", "SL": "{:.6f}", "grid": "{:.0f}", "calls": "{:.0f}",
           "points": "{:.0f}", "split_jacobians": "{:.0f}", "split_states": "{:.0f}"}
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(fmt.get(c, "{:.2f}").format(r[c]) if isinstance(r.get(c), float)
                         else str(r.get(c, "")) for c in cols))
    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
