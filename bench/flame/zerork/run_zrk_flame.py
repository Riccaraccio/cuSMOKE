#!/usr/bin/env python3
"""Zero-RK premixed flame speed from scratch, timed per solver call.

Runs Zero-RK's own workflow, flamesolver.compute_pseudounsteady_flame_speeds
(pseudo-unsteady then steady solve on a 128-point grid, then regrids and
re-solves until the grid has min_pts_per_lF points per flame thickness), for
one condition. Zero-RK's driver overwrites `log` at every solver call and
drops stderr; here each call keeps its own log (log_<k>), and timings.csv
gets one line per call (points, ranks, wall time, flame speed).

  run_zrk_flame.py --zerork PREFIX --mech DIR --fuel NC7H16 --np 16 --out RUNDIR

DIR holds kinetics.CKI, thermo.TMD and transport.TRA (cuSMOKE's tests/kinetics/<mech>).
"""
import argparse, csv, os, shutil, subprocess as sp, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--zerork', required=True, help='Zero-RK install prefix')
ap.add_argument('--mech', required=True)
ap.add_argument('--fuel', default='NC7H16')
ap.add_argument('--phi', type=float, default=1.0)
ap.add_argument('--T', type=float, default=298.0)
ap.add_argument('--p', type=float, default=101325.0)
ap.add_argument('--np', type=int, default=1, help='MPI ranks (1 = serial binary)')
ap.add_argument('--min-pts-per-lF', type=float, default=12.0)
ap.add_argument('--mpiexec', default='mpirun')
ap.add_argument('--steady-mpi', help='MPI steady solver to use instead of PREFIX/bin/premixed_steady_flame_solver_mpi.x '
                '(Zero-RK\'s aborts on any KINSOL error: premixed_mpi_no_abort.patch)')
ap.add_argument('--T-ign', type=float, default=2000.0,
                help='hot side of the initial tanh profile (no equilibrium solver in this build)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

here = os.path.dirname(os.path.realpath(__file__))
prefix = os.path.realpath(a.zerork)
steady_mpi = os.path.realpath(a.steady_mpi) if a.steady_mpi else None
mech = os.path.realpath(a.mech)
os.makedirs(a.out, exist_ok=True)
os.chdir(a.out)

sys.path.insert(0, os.path.join(prefix, 'lib/python/site-packages'))
import flamesolver as fs

# Without CEQ, Zero-RK starts from the inlet mixture everywhere and a tanh
# temperature profile up to T_ign: put its step where the driver wants the
# flame (30% of its domain, 20 estimated flame thicknesses), one thickness wide.
lF = fs.estimate_lF(a.p, a.T, a.phi, 0.0)
text = open(os.path.join(here, 'input.yml.in')).read()
for k, v in {'@MECH@': f'{mech}/kinetics.CKI', '@THERM@': f'{mech}/thermo.TMD',
             '@TRANS@': f'{mech}/transport.TRA', '@FUEL@': a.fuel,
             '@TIGN@': f'{a.T_ign:g}', '@EXTENT@': f'{0.3 * 20 * lF:.6g}',
             '@THICK@': f'{0.5 * lF:.6g}'}.items():
    text = text.replace(k, v)
open('input.yml', 'w').write(text)

calls = []
t_start = time.time()

def run_solver(exe_s, exe_p, mpiexec, nprocs, nnodes, input_file, output_file='log'):
    """Zero-RK's run_solver, keeping each call's log and stderr and timing it."""
    k = len(calls) + 1
    grid = sum(1 for l in open('grid_file') if l.strip()) - 1 if os.path.exists('grid_file') else -1
    if nprocs == 1:
        cmd = [exe_s, input_file]
    else:
        cmd = [mpiexec, '-n', str(nprocs), *os.environ.get('ZERORK_CI_MPI_ARGS', '').split(), exe_p, input_file]
    pseudo = any(l.startswith('pseudo_unsteady: y') for l in open(input_file))
    shutil.copy(input_file, f'input_{k}.yml')
    t0 = time.time()
    with open(output_file, 'w') as f, open(f'stderr_{k}', 'w') as e:
        rc = sp.call(cmd, stdout=f, stderr=e)
    dt = time.time() - t0
    shutil.copy(output_file, f'log_{k}')
    sl = lf = ''
    for line in open(output_file):
        if 'Final' in line:
            tok = line.split()
            sl, lf = tok[2], tok[3]
            break
    calls.append(dict(call=k, exe=os.path.basename(cmd[0] if nprocs == 1 else exe_p), ranks=nprocs,
                      points=grid, pseudo_unsteady=int(pseudo), rc=rc, wall_s=f'{dt:.2f}',
                      elapsed_s=f'{time.time() - t_start:.2f}', SL_m_s=sl, lF_m=lf))
    with open('timings.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(calls[0]))
        w.writeheader(); w.writerows(calls)
    print(f'call {k}: {nprocs} ranks, {grid} points, pseudo {int(pseudo)}, rc {rc}, '
          f'{dt:.1f} s, SL {sl} m/s', flush=True)

fs.run_solver = run_solver
bin_ = os.path.join(prefix, 'bin')
fs.compute_pseudounsteady_flame_speeds(
    'input.yml', [a.phi], [a.T], [a.p], [0.0], a.np, 1, a.min_pts_per_lF,
    flameSolv=steady_mpi or f'{bin_}/premixed_steady_flame_solver_mpi.x',
    flameSolvSerial=f'{bin_}/premixed_steady_flame_solver.x',
    lewisGen=f'{bin_}/lewisGenerator.x', mpiexec=a.mpiexec)
print(f'total wall {time.time() - t_start:.1f} s, {len(calls)} solver calls', flush=True)
