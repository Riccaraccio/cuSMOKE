#!/usr/bin/env python3
"""Table of premixed-flame runs (run_flame.sh directories), for docs/premixed-flame.md.

    bench/flame/summarize.py <results-dir> [--csv FILE]

<results-dir> holds <mechanism>/<tag>/ runs. Per run: wall time, S_L, grid
points, Properties() calls and point evaluations, and the Properties() timers
(thermo, transport, kinetics; with cuSMOKE the GPU's host, transfer and kernel
times; with @SplitJacobian the split Jacobians' chemistry), all in seconds.
Also the transport reuse counters (@SplitJacobianTransport: points computed from
scratch, with the T-only properties reused, reused whole) and the solvers' own
CPU times summed over the run: Jacobian construction, LU factorizations and
linear solves of the block-tridiagonal NLS and DAE kernels (the DAE ones only
from the OpenSMOKE++ branch transport-reuse on). With @cuSMOKETransport (branch
gpu-transport): the points served by the GPU residual batches and Jacobian
tables, the table misses, the GPU calls' times and the checks' largest errors.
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
    ("tr_full", r"^\s*transport points full:\s*(\S+)"),
    ("tr_temp", r"^\s*transport points T reused:\s*(\S+)"),
    ("tr_reused", r"^\s*transport points reused:\s*(\S+)"),
    # @cuSMOKETransport: points served by the residual batches and the Jacobian
    # tables, table misses, and the GPU calls' wall clock and GPU times
    ("tr_gpu", r"^\s*transport points GPU \(residual batches\):\s*(\S+)"),
    ("tr_gpu_jac", r"^\s*transport points GPU \(Jacobian tables\):\s*(\S+)"),
    ("tr_gpu_miss", r"^\s*transport points GPU table misses \(CPU\):\s*(\S+)"),
    ("tr_gpu_calls", r"^\s*transport GPU calls:\s*(\S+)"),
    ("tr_gpu_s", r"^\s*transport GPU \[s\]:\s*(\S+)"),
    ("tr_gpu_jac_s", r"^\s*transport GPU Jacobian tables \[s\]:\s*(\S+)"),
    ("tr_gpu_kernel", r"^\s*transport GPU kernels \[s\]:\s*(\S+)"),
    ("tr_gpu_transfer", r"^\s*transport GPU transfers \[s\]:\s*(\S+)"),
    ("tr_gpu_host", r"^\s*transport GPU host \[s\]:\s*(\S+)"),
    ("tr_gpu_err_lambda", r"^\s*transport GPU max rel\. error lambda:\s*(\S+)"),
    ("tr_gpu_err_gamma", r"^\s*transport GPU max rel\. error diffusion:\s*(\S+)"),
    ("tr_gpu_err_theta", r"^\s*transport GPU max error thermal diffusion ratios \(scaled\):\s*(\S+)"),
]

# Printed once per NLS or DAE solve: summed over the run
SUMS = [
    ("nls_jac", r"^Cumulative CPU for constructing the Jacobian \(full\):\s*(\S+)"),
    ("nls_lu", r"^Cumulative CPU for factorizing the Jacobian:\s*(\S+)"),
    ("nls_solve", r"^Cumulative CPU for solving the linear system:\s*(\S+)"),
    ("dae_cpu", r"^ \* CPU time \(s\):\s*(\S+)"),
    ("dae_jac", r"^ \* CPU Jacobians \(s\):\s*(\S+)"),
    ("dae_lu", r"^ \* CPU factorizations \(s\):\s*(\S+)"),
    ("dae_solve", r"^ \* CPU linear solutions \(s\):\s*(\S+)"),
    ("dae_factorizations", r"^ \* number of factorizations:\s*(\S+)"),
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
            for key, pattern in SUMS:
                m = re.search(pattern, line)
                if m:
                    row[key] = row.get(key, 0.) + float(m.group(1))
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
            "split_states", "split_chemistry", "tr_full", "tr_temp", "tr_reused", "nls_jac",
            "nls_lu", "nls_solve", "dae_cpu", "dae_jac", "dae_lu", "dae_solve", "dae_factorizations",
            "tr_gpu", "tr_gpu_jac", "tr_gpu_miss", "tr_gpu_calls", "tr_gpu_s", "tr_gpu_jac_s",
            "tr_gpu_kernel", "tr_gpu_transfer", "tr_gpu_host", "tr_gpu_err_lambda",
            "tr_gpu_err_gamma", "tr_gpu_err_theta"]
    fmt = {"wall": "{:.1f}", "SL": "{:.6f}", "grid": "{:.0f}", "calls": "{:.0f}",
           "points": "{:.0f}", "split_jacobians": "{:.0f}", "split_states": "{:.0f}",
           "tr_full": "{:.0f}", "tr_temp": "{:.0f}", "tr_reused": "{:.0f}", "dae_factorizations": "{:.0f}",
           "tr_gpu": "{:.0f}", "tr_gpu_jac": "{:.0f}", "tr_gpu_miss": "{:.0f}",
           "tr_gpu_calls": "{:.0f}", "tr_gpu_err_lambda": "{:.1e}", "tr_gpu_err_gamma": "{:.1e}",
           "tr_gpu_err_theta": "{:.1e}"}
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
