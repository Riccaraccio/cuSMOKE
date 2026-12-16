#!/usr/bin/env python3
"""Summary of a zerork_gpu_bench.sh run (pair 3 of README.md): per mechanism,
batch and N, every method's time, steps and error, and its time relative to
option C at the base rtol. Standard library only (runs on the cluster too).

    analyze_gpu.py <out-dir> [--mech M] [--batch B]

Times: the fastest of the rows of a method (C and A: separate processes;
Zero-RK: solves in one process, of which "first" is the first, with the
plugin's first-call setup). Errors: accuracy.csv, in units of the base
tolerances, against the tight run of each code's own model; model.csv is the
difference between the two tight runs.
"""
import csv
import sys
from collections import defaultdict


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        sys.exit(__doc__)
    out = args[0]
    want = {}
    for i in range(1, len(args) - 1, 2):
        want[args[i].lstrip("-")] = args[i + 1]

    times = defaultdict(list)       # (mech, batch, n, method) -> [(rep, s)]
    steps = {}
    with open(f"{out}/times.csv") as f:
        for r in csv.DictReader(f):
            key = (r["mechanism"], r["batch"], int(r["n"]), r["method"])
            if r["seconds"]:
                times[key].append((int(r["rep"]), float(r["seconds"])))
            if r["steps_med"]:
                steps[key] = (r["steps_med"], r["steps_max"])
    acc = {}
    try:
        with open(f"{out}/accuracy.csv") as f:
            for r in csv.DictReader(f):
                acc[(r["mechanism"], r["batch"], int(r["n"]), r["method"])] = r
    except FileNotFoundError:
        pass

    groups = defaultdict(list)
    for key in times:
        mech, batch, n, m = key
        if want.get("mech", mech) != mech or want.get("batch", batch) != batch:
            continue
        groups[(mech, batch)].append((n, m))
    order = {"C": 0, "A": 1, "Z": 2, "Zw": 3, "Zd": 4}

    def mkey(m):
        base, _, f = m.partition("_x")
        return (order.get(base, 9), base, -float(f) if f else -1.0)

    for (mech, batch) in sorted(groups):
        print(f"\n{mech}, {batch}")
        print(f"  {'N':>7} {'method':<12} {'best s':>9} {'first s':>9} {'vs C':>7} "
              f"{'steps med/max':>15} {'err med':>9} {'err p99':>9} {'err max':>9} {'over 1':>7}")
        for n in sorted({n for n, _ in groups[(mech, batch)]}):
            ms = sorted({m for nn, m in groups[(mech, batch)] if nn == n}, key=mkey)
            tc = min((s for _, s in times.get((mech, batch, n, "C"), [])), default=None)
            for m in ms:
                rows = sorted(times[(mech, batch, n, m)])
                best = min(s for _, s in rows)
                first = rows[0][1] if m.startswith("Z") else None
                a = acc.get((mech, batch, n, m), {})
                st = steps.get((mech, batch, n, m), ("", ""))
                print(f"  {n:>7} {m:<12} {best:>9.3f} {first if first is not None else float('nan'):>9.3f} "
                      f"{best / tc if tc else float('nan'):>7.2f} {st[0] + '/' + st[1]:>15} "
                      f"{a.get('err_med', ''):>9} {a.get('err_p99', ''):>9} {a.get('err_max', ''):>9} "
                      f"{a.get('over1', ''):>7}")
    try:
        with open(f"{out}/model.csv") as f:
            rows = list(csv.DictReader(f))
        if rows:
            print("\nModel difference, cuSMOKE tight vs Zero-RK tight (base tolerance units):")
            for r in rows:
                print(f"  {r['mechanism']:<34} {r['batch']:<16} {r['states']:>6} states: median {r['err_med']},"
                      f" p99 {r['err_p99']}, max {r['err_max']}")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
