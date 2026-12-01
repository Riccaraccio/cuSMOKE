#!/usr/bin/env python3
"""Compare premixed flames from OpenSMOKE++'s PremixedLaminarFlame1D.

    bench/flame/compare_flames.py <reference-run> <run> [<run> ...]

A run is a directory written by run_flame.sh (Output/Solution.final.out,
run.info, run.log). For each run, prints against the reference:
  - the flame speed S_L (the inlet velocity of a FlameSpeed solution) and its
    relative difference,
  - grid points of both, and whether Solution.final.out is identical byte for byte,
  - the largest |T - T_ref| and, per species, the largest |Y - Y_ref| scaled by
    the peak Y_ref of that species (at least 1e-12), with the run's profiles interpolated onto the
    reference grid (the grids differ once adaptation diverges),
  - wall time (run.info) and OpenSMOKE++'s overall CPU time (run.log).
"""
import filecmp
import os
import re
import sys

import numpy as np


def read_solution(run):
    path = os.path.join(run, "Output", "Solution.final.out")
    with open(path) as f:
        header = f.readline().split()
    names = [re.sub(r"\(\d+\)$", "", h) for h in header]
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    return names, data, path


def column(names, data, name):
    return data[:, names.index(name)]


def run_times(run):
    wall = cpu = None
    info = os.path.join(run, "run.info")
    if os.path.exists(info):
        for line in open(info):
            if line.startswith("wall_s:"):
                wall = float(line.split()[1])
    log = os.path.join(run, "run.log")
    if os.path.exists(log):
        for line in open(log, errors="replace"):
            m = re.search(r"Time to complete the overall simulation:\s*([0-9.eE+-]+)", line)
            if m:
                cpu = float(m.group(1))
    return wall, cpu


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ref = sys.argv[1]
    rn, rd, rpath = read_solution(ref)
    x_ref = column(rn, rd, "x[cm]")
    T_ref = column(rn, rd, "T[K]")
    SL_ref = column(rn, rd, "v[cm/s]")[0]
    species = [n[:-2] for n in rn if n.endswith("_w")]
    wall, cpu = run_times(ref)
    print(f"reference {ref}")
    print(f"  S_L {SL_ref:.10g} cm/s, {len(x_ref)} points, wall {wall} s, cpu {cpu} s")

    status = 0
    for run in sys.argv[2:]:
        n, d, path = read_solution(run)
        x = column(n, d, "x[cm]")
        SL = column(n, d, "v[cm/s]")[0]
        identical = filecmp.cmp(rpath, path, shallow=False)
        dT = np.max(np.abs(np.interp(x_ref, x, column(n, d, "T[K]")) - T_ref))
        worst, worst_sp = 0.0, None
        for sp in species:
            Yr = column(rn, rd, sp + "_w")
            Y = np.interp(x_ref, x, column(n, d, sp + "_w"))
            # an inert absent from the mixture has a peak made of rounding
            peak = max(np.max(np.abs(Yr)), 1e-12)
            if peak > 0:
                e = np.max(np.abs(Y - Yr)) / peak
                if e > worst:
                    worst, worst_sp = e, sp
        wall, cpu = run_times(run)
        print(f"{run}")
        print(f"  S_L {SL:.10g} cm/s (rel. diff {(SL - SL_ref) / SL_ref:+.2e}), {len(x)} points, "
              f"Solution.final.out {'identical' if identical else 'differs'}")
        print(f"  max |T - T_ref| {dT:.3e} K, max |Y - Y_ref| / peak {worst:.3e} ({worst_sp})")
        print(f"  wall {wall} s, cpu {cpu} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
