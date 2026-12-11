#!/usr/bin/env python3
"""Rewrite a CHEMKIN mechanism so that Zero-RK reads OpenSMOKE++'s activation
temperatures.

OpenSMOKE++ converts activation energies given in cal/mol (or kcal/mol) with
J_from_cal = R_J_mol / R_cal_mol = 4.18443 J/cal and divides by
R = 8314.4621 J/(kmol K) (math/Conversions.h:112, math/PhysicalConstants.h:20);
CHEMKIN and Zero-RK use the thermochemical calorie, 4.184 J/cal, and
R = 8314.462618 (src/zerork/constants.h). Every E/R of OpenSMOKE++ is
therefore 1.0001028 times Zero-RK's (GRI 3.0, O+H2<=>H+OH: 3150.4782 K in
kinetics.xml against 3150.1543 K). cuSMOKE reads OpenSMOKE++'s tables, so it
has OpenSMOKE++'s values.

This script multiplies every activation energy by that ratio: the last number
of a reaction line, the third of LOW/HIGH/REV, the fourth of PLOG. TROE and
SRI parameters are temperatures, not energies, and stay as they are.
Mechanisms in other energy units (KELVINS, JOULES/MOLE, ...) are refused.

    match_opensmoke_calorie.py <in.CKI> <out.CKI>
"""
import re
import sys

FACTOR = (4.18443e3 / 8314.4621) / (4184.0 / 8314.462618)
NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")


def fmt(x):
    return f"{x:.16e}"


def scale_token(tok):
    return fmt(float(tok.replace("d", "e").replace("D", "E")) * FACTOR)


def main(src, dst):
    out, n_reac, n_aux, in_reac = [], 0, 0, False
    for raw in open(src, encoding="latin-1"):
        line = raw.rstrip("\n")
        body, bang, comment = line.partition("!")
        up = body.strip().upper()
        if up.startswith("REACTIONS") or up.startswith("REAC"):
            units = up.split()[1:]
            bad = [u for u in units if u in ("KELVINS", "JOULES/MOLE", "KJOULES/MOLE", "EVOLTS",
                                              "KJOU/MOLE", "JOUL/MOLE", "KELV", "EVOL")]
            if bad:
                sys.exit(f"energy units {bad[0]}: not cal/mol, nothing to match")
            in_reac = True
            out.append(line)
            continue
        if in_reac and up.startswith("END"):
            in_reac = False
        if not in_reac or not body.strip():
            out.append(line)
            continue
        key = up.split("/")[0].strip()
        if key in ("LOW", "HIGH", "REV", "PLOG"):
            m = re.match(r"^(\s*\w+\s*/)([^/]*)(/.*)$", body)
            vals = m.group(2).split()
            i = 3 if key == "PLOG" else 2
            vals[i] = scale_token(vals[i])
            body = m.group(1) + " " + "  ".join(vals) + " " + m.group(3)
            n_aux += 1
        elif "=" in body:
            toks = body.split()
            if len(toks) >= 4 and all(NUM.match(t) for t in toks[-3:]):
                head = body[: body.rstrip().rfind(toks[-1])]
                body = head + scale_token(toks[-1])
                n_reac += 1
        out.append(body + (bang + comment if bang else ""))
    with open(dst, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"{src}: scaled {n_reac} reaction lines and {n_aux} LOW/HIGH/REV/PLOG lines "
          f"by {FACTOR:.16f}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
