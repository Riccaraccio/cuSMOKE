#!/usr/bin/env python3
"""Writes the first N states of a cuSMOKE dataset (tests/batch_dataset.h) as a
dataset of its own, y0 and y1 included, without integrating anything.

    dataset_head.py <in.bin> <out.bin> N

The speedup pools are shuffled, so their first N states are a random sample
(bench/speedup_bench.sh); this gives every tool the same N states, also those
without a --states option (test_cvode_batch). Standard library only: the
cluster's system python3 has no numpy.
"""
import sys


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    src, dst, n_out = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(src, "rb") as f:
        raw = f.read()
    end = raw.find(b"\ndata\n")
    if not raw.startswith(b"cusmoke-batch 1\n") or end < 0:
        sys.exit(f"{src}: not a cusmoke-batch 1 file")
    header = raw[: end + 1].decode().splitlines()
    data = memoryview(raw)[end + len(b"\ndata\n"):]
    kv = {line.split(" ", 1)[0]: line.split(" ", 1)[1] if " " in line else "" for line in header[1:]}
    n, ns = int(kv["n"]), int(kv["ns"])
    nv = ns + 1
    sizes = [("kind", 4, 1), ("steps", 8, 1), ("P", 8, 1), ("rho", 8, 1), ("cp", 8, 1),
             ("y0", 8, nv), ("y1", 8, nv)]
    if len(data) != sum(b * w * n for _, b, w in sizes):
        sys.exit(f"{src}: {len(data)} data bytes, expected {sum(b * w * n for _, b, w in sizes)}")
    if not 0 < n_out <= n:
        sys.exit(f"N = {n_out}, the dataset has {n} states")
    out = []
    for line in header:
        out.append(f"n {n_out}" if line.split(" ", 1)[0] == "n" else line)
    parts = [("\n".join(out) + "\ndata\n").encode()]
    pos = 0
    for _, b, w in sizes:
        parts.append(bytes(data[pos: pos + b * w * n_out]))
        pos += b * w * n
    with open(dst, "wb") as f:
        f.write(b"".join(parts))


if __name__ == "__main__":
    main()
