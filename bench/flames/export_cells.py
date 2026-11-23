#!/usr/bin/env python3
"""Write the gas cells of a Basilisk dump in the cells format of make_reference.

    python3 -I export_cells.py <dump> <out.cells> [--tmin T]

Self-contained copy of the reader and mask of ~/binning-report/plots
(dumpread.py, rebin.mask_and_state) and of the format of the sandbox's
export.py, so that it runs on the cluster as well (numpy only).

Dump: a 2D tree dump of Basilisk, dump_version 170901 (serial and MPI dumps
have the same layout). Mask: gas_reactor_cell() of the sandbox's chemistry.h,
f < 1 - F_ERR, 273 < T < 3500, sum of the gas tracers > 0. The states are the
tracers divided by (1 - f), as after scale_gas_tracers(). The species are the
fields `<name>_G` that are mass fractions.

Out (little endian): int64 ncells, int32 nsp, nsp names of 32 bytes, then for
each cell the doubles x, y, w, T, Y[nsp]; w = (1 - f) Delta^2 cm, the gas
volume of the cell (per radian on an axisymmetric grid). P is not in a dump:
make_reference --cells takes --P (default 101325 Pa).

--tmin T keeps only the cells above T (K): the frozen-cell gate of the run is
not this; it is a way to build a hot-only batch.
"""
import struct
import sys

import numpy as np

F_ERR = 1e-10


def read_dump(path):
    with open(path, 'rb') as fp:
        # struct DumpHeader: double t; long len; int i, depth, npe, version; coord n
        raw = fp.read(8 + 8 + 4 * 4 + 3 * 8)
        t, nf, it, depth, npe, version, nx, ny, nz = struct.unpack('<dqiiiiddd', raw)
        if version != 170901:
            raise SystemExit(f'{path}: dump version {version}, expected 170901')
        names = []
        for _ in range(nf):
            (ln,) = struct.unpack('<I', fp.read(4))
            names.append(fp.read(ln).decode())
        X0, Y0, Z0, L0 = struct.unpack('<4d', fp.read(32))
        rec = np.dtype([('flags', '<u4'), ('v', '<f8', (nf,))])
        data = np.fromfile(fp, dtype=rec)
    leaf = (data['flags'] & 2).astype(bool)  # `leaf` is 1 << 1 in grid/tree.h
    # The records come in the order of foreach_cell(), depth first, children
    # (0,0), (0,1), (1,0), (1,1): walk it with a stack to get the positions.
    n = len(data)
    lev = np.empty(n, np.int16)
    ii = np.empty(n, np.int32)
    jj = np.empty(n, np.int32)
    stack = [(0, 0, 0)]
    k = 0
    while stack:
        l, i, j = stack.pop()
        lev[k], ii[k], jj[k] = l, i, j
        if not leaf[k]:
            for (a, b) in ((1, 1), (1, 0), (0, 1), (0, 0)):  # (0,0) pops first
                stack.append((l + 1, 2 * i + a, 2 * j + b))
        k += 1
    if k != n:
        raise SystemExit(f'{path}: {n} records, {k} cells in the tree')
    d = L0 / 2.0 ** lev
    m = leaf
    return dict(t=t, iter=it, npe=npe, names=names,
                x=X0 + (ii[m] + 0.5) * d[m], y=Y0 + (jj[m] + 0.5) * d[m],
                delta=d[m], level=lev[m],
                f={nm: data['v'][m, q] for q, nm in enumerate(names)})


def gas_species(names):
    # the mass fractions only: XG_* are mole fractions, cpG_* heat capacities
    return [n for n in names if n.endswith('_G')
            and not n.startswith(('D_', 'XG_', 'cpG_'))
            and n not in ('rhoGv_G', 'muGv_G', 'lambdaGv_G', 'cpGv_G', 'MWmixG_G')]


def main(argv):
    args = [a for a in argv[1:]]
    tmin = None
    if '--tmin' in args:
        k = args.index('--tmin')
        tmin = float(args[k + 1])
        del args[k:k + 2]
    if len(args) != 2:
        raise SystemExit(__doc__)
    D = read_dump(args[0])
    F = D['f']
    f = F['f'] if 'f' in F else np.zeros_like(D['x'])
    cm = F['cm'] if 'cm' in F else np.ones_like(D['x'])
    sp = gas_species(D['names'])
    g = f < 1.0 - F_ERR
    with np.errstate(divide='ignore', invalid='ignore'):
        T = np.where(g, F['TG'] / (1.0 - f), 0.0)
        Y = [np.where(g, F[s] / (1.0 - f), 0.0) for s in sp]
    ysum = sum(F[s] for s in sp)
    m = g & (T > 273.0) & (T < 3500.0) & (ysum > 0.0)
    if tmin is not None:
        m &= T > tmin
    w = (1.0 - f) * D['delta'] ** 2 * cm
    with open(args[1], 'wb') as fp:
        fp.write(struct.pack('<qi', int(m.sum()), len(sp)))
        for s in sp:
            fp.write(s[:-2].encode().ljust(32, b'\0'))
        cols = [D['x'][m], D['y'][m], w[m], T[m]] + [y[m] for y in Y]
        np.stack(cols, 1).astype('<f8').tofile(fp)
    Tm = T[m]
    lv = np.bincount(D['level'][m])
    print(f'{args[0]}: t = {D["t"]:.6g}, iter {D["iter"]}, {len(D["x"])} leaves, '
          f'{int(m.sum())} gas cells, {len(sp)} species; '
          f'levels {dict((int(l), int(c)) for l, c in enumerate(lv) if c)}; '
          f'T median {np.median(Tm):.0f} K, max {Tm.max():.0f} K, '
          f'{int((Tm > 1500).sum())} cells above 1500 K, {int((Tm < 400).sum())} below 400 K')


if __name__ == '__main__':
    main(sys.argv)
