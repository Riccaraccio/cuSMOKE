#!/usr/bin/env python3
"""Patch a copy of Zero-RK's source with OpenSMOKE++'s physical constants, for
the parity check only (BUILD.md, "Parity build"); never for timings.

Zero-RK and OpenSMOKE++ (so cuSMOKE too, which reads OpenSMOKE++'s tables)
differ in three constants:
  - the calorie that converts activation energies: OpenSMOKE++ 4.18443 J/cal
    (J_from_cal = R_J_mol / R_cal_mol, math/Conversions.h:112), Zero-RK 4184
    J/kcal (src/zerork/constants.h): every E/R differs by 1.03e-4;
  - the atomic masses (kernel/thermo/AtomicElementMap.hpp against
    src/zerork/atomicMassDB.h): H, C, N, O differ by 2e-5 to 6e-5;
  - the gas constant: 8314.4621 (CODATA 2010) against 8314.462618 (2018).
This script sets Zero-RK's to OpenSMOKE++'s values for H, He, C, N, O, Ar
(every element of tests/kinetics). Build the copy with -DZERORK_EXP_LIBC=ON.

    make_parity_source.py <zero-rk-source-copy>
"""
import re
import sys

OSM_MASS = {  # OpenSMOKE++ kernel/thermo/AtomicElementMap.hpp
    "1.00794": "1.008000016212463",       # H
    "4.002602": "4.002999782562256",      # He
    "12.0107": "12.010999679565430",      # C
    "15.9994": "15.998999595642090",      # O
    "39.948": "39.948001861572270",       # Ar
}


def patch_constants(path):
    s = open(path).read()
    rep = [
        ("const double NIST_RU = 8.314462618e3;",
         "const double NIST_RU = 8.3144621e3; // PARITY BUILD: OpenSMOKE++ R_J_kmol"),
        ("CAL_PER_MOL_TACT = 4184.0/NIST_RU;",
         "CAL_PER_MOL_TACT = 4184.43/NIST_RU; // PARITY BUILD: OpenSMOKE++ J_from_cal"),
        ("KCAL_PER_MOL_TACT = 4184.0/NIST_RU*1000.0;",
         "KCAL_PER_MOL_TACT = 4184.43/NIST_RU*1000.0; // PARITY BUILD"),
    ]
    for a, b in rep:
        if a not in s:
            sys.exit(f"{path}: '{a}' not found (already patched, or Zero-RK changed)")
        s = s.replace(a, b)
    open(path, "w").write(s)


def patch_masses(path):
    s = open(path).read()
    i = s.find("const double atomicMassDB[]")
    if i < 0:
        sys.exit(f"{path}: no atomicMassDB table")
    body = s[i:]
    for a, b in OSM_MASS.items():
        j = body.find(a + ",")
        if j < 0:
            sys.exit(f"{path}: {a} not found in the active table")
        body = body[:j] + b + "," + body[j + len(a) + 1:]
    m = re.search(r"14\.0067\d*,", body)  # N: 14.0067 or Cantera's 14.00674
    if not m:
        sys.exit(f"{path}: nitrogen mass not found")
    body = body[:m.start()] + "14.0069999694824," + body[m.end():]
    open(path, "w").write(s[:i] + "// PARITY BUILD: H He C N O Ar from OpenSMOKE++\n" + body)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = sys.argv[1].rstrip("/") + "/src/zerork"
    patch_constants(d + "/constants.h")
    patch_masses(d + "/atomicMassDB.h")
    print(f"patched {d}/constants.h and {d}/atomicMassDB.h")
