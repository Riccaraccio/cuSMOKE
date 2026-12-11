#!/usr/bin/env python3
"""Summarise a cluster run of sge_osm_vs_zrk.sh (OpenSMOKE++ against Zero-RK,
constant volume): timings per mechanism, batch size N and core count P, and the
accuracy of every N = 160 run against the tight run of its own code.

    analyze_cluster.py <results dir> <states dir> [--md out.md]

<results dir> is the job's $root/zerork/results/osm_vs_zrk_<job> copied back
(timings.csv; <mech>/n<N>/p<P>/zrk_<setup>_<rtol>/out.bin;
<mech>/n<N>/p<P>/osm_analytic_<rtol>/c<k>/ParametricAnalysis.out). <states dir>
holds the <mech>_n<N>.bin the job read. numpy only.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np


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
        f.read(4 * n + 8 * n + 3 * 8 * n)
        y0 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
        y1 = np.frombuffer(f.read(8 * n * (ns + 1)), dtype=np.float64).reshape(n, ns + 1)
    return head, y0, y1


def osm_states(run_dir, p, n, species):
    """End states of a P-process OpenSMOKE++ run, in state order (process c had
    states c, c + P, ...)."""
    ns = len(species)
    y = np.full((n, ns + 1), np.nan)
    T0 = np.full(n, np.nan)
    for c in range(p):
        path = os.path.join(run_dir, f"c{c}", "ParametricAnalysis.out")
        with open(path) as f:
            cols = [h.rsplit("(", 1)[0] for h in f.readline().split()]
        o = np.loadtxt(path, skiprows=1, ndmin=2)
        idx = {h: i for i, h in enumerate(cols)}
        rows = np.arange(c, n, p)
        if len(rows) != o.shape[0]:
            sys.exit(f"{path}: {o.shape[0]} rows, expected {len(rows)}")
        for k, s in enumerate(species):
            y[rows, k] = o[:, idx[s + "_w"]]
        y[rows, ns] = o[:, idx["T[K]"]]
        T0[rows] = o[:, idx["T0[K]"]]
    return T0, y


def tol_units(y, ref, rtol, atol):
    return (np.abs(y - ref) / (rtol * np.abs(ref) + atol)).max(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("states")
    ap.add_argument("--md", help="also write the tables as Markdown")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.results, "timings.csv"))))
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    # --- timings ---------------------------------------------------------------
    t = defaultdict(dict)  # (mech, n, p, rtol) -> {code_setup: ms per state}
    for r in rows:
        t[(r["mech"], int(r["n"]), int(r["p"]), r["rtol"])][f"{r['code']}_{r['setup']}"] = \
            float(r["ms_per_state"])
    say("## Time per state (ms; wall time of the whole batch / N, P cores)\n")
    say("| Mechanism | N | P | rtol | Zero-RK sparse | Zero-RK dense | OpenSMOKE++ analytic | OpenSMOKE++ / Zero-RK sparse |")
    say("|---|---|---|---|---|---|---|---|")
    for key in sorted(t, key=lambda k: (k[0], k[1], k[2], float(k[3]))):
        v = t[key]
        zs, zd, oa = v.get("zerork_sparse"), v.get("zerork_dense"), v.get("opensmoke_analytic")
        f = lambda x: f"{x:.3f}" if x is not None else "-"
        ratio = f"{oa / zs:.2f}" if zs and oa else "-"
        say(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {f(zs)} | {f(zd)} | {f(oa)} | {ratio} |")

    # --- accuracy at N = 160 ------------------------------------------------------
    say("\n## Accuracy at N = 160 (tolerance units of the run, against the tight run of the same code)\n")
    say("| Mechanism | P | code | rtol | median | max | vs other code's tight: median |")
    say("|---|---|---|---|---|---|---|")
    mechs = sorted({r["mech"] for r in rows})
    for m in mechs:
        sp = os.path.join(a.states, f"{m}_n160.bin")
        if not os.path.exists(sp):
            continue
        head, y0, _ = read_dataset(sp)
        species = head["species"].split()
        n = int(head["n"])
        base = os.path.join(a.results, m, "n160")
        runs = {}
        for r in rows:
            if r["mech"] != m or r["n"] != "160":
                continue
            p, rt = int(r["p"]), r["rtol"]
            if r["code"] == "zerork":
                d = os.path.join(base, f"p{p}", f"zrk_{r['setup']}_{rt}", "out.bin")
                runs[(p, "zerork_" + r["setup"], rt)] = (read_dataset(d)[2], float(r["atol"]))
            else:
                d = os.path.join(base, f"p{p}", f"osm_analytic_{rt}")
                T0, y = osm_states(d, p, n, species)
                if not np.allclose(T0, y0[:, -1], rtol=0, atol=1e-6):
                    say(f"WARNING {m} P={p} rtol={rt}: OpenSMOKE++ T0 differ from the states "
                        f"(max {np.nanmax(np.abs(T0 - y0[:, -1])):.3g} K)")
                runs[(p, "opensmoke_analytic", rt)] = (y, float(r["atol"]))
        pmax = max(k[0] for k in runs) if runs else 0
        tight = [k[2] for k in runs if k[0] == pmax]
        tight = min(tight, key=float) if tight else None
        ref_z = runs.get((pmax, "zerork_sparse", tight), (None,))[0]
        ref_o = runs.get((pmax, "opensmoke_analytic", tight), (None,))[0]
        if ref_z is None or ref_o is None:
            say(f"| {m} | - | no tight runs | | | | |")
            continue
        for (p, code, rt), (y, at) in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][0], float(kv[0][2]))):
            if rt == tight and p == pmax and code in ("zerork_sparse", "opensmoke_analytic"):
                continue
            own, other = (ref_z, ref_o) if code.startswith("zerork") else (ref_o, ref_z)
            e = tol_units(y, own, float(rt), at)
            e2 = tol_units(y, other, float(rt), at)
            say(f"| {m} | {p} | {code} | {rt} | {np.median(e):.3g} | {e.max():.3g} | {np.median(e2):.3g} |")
        # P = 1 and P = pmax must give the same states (every state is integrated alone)
        for code in ("zerork_sparse", "opensmoke_analytic"):
            for rt in sorted({k[2] for k in runs}, key=float):
                if pmax > 1 and (1, code, rt) in runs and (pmax, code, rt) in runs:
                    d = np.nanmax(np.abs(runs[(1, code, rt)][0] - runs[(pmax, code, rt)][0]))
                    say(f"check {m} {code} rtol {rt}: P = 1 against P = {pmax}, largest difference {d:.3g}")
    if a.md:
        with open(a.md, "w") as f:
            f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
