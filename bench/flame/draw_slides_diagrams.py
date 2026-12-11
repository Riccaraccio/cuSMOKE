#!/usr/bin/env python3
"""Explanatory diagrams (16:9) for the premixed-flame slides, one message each.

    python3 bench/flame/draw_slides_diagrams.py <slides-dir>

Writes <slides-dir>/figures/diagram_<n>_<name>.png. Colors as plot_slides.py:
chemistry blue, transport orange, thermo gray; GPU work carries a dark "GPU"
badge. The numbers in the notes are measured ones (docs/premixed-flame.md,
docs/flame-transport.md on branch gpu-transport).
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
import plot_bench as pb  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

W, H = 13.33, 7.5
CHEM, TRANS, THERMO = pb.SERIES[0], pb.SERIES[1], "#9c9b96"
GPU_BADGE = "#26251f"
LINE = "#52514e"


def tint(c, a):
    r, g, b = to_rgb(c)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def canvas():
    fig = plt.figure(figsize=(W, H), facecolor=pb.SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec=LINE, lw=1.6, fs=17, color=pb.TEXT,
        weight="normal", r=0.12, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=color, fontweight=weight, linespacing=1.35)


def text(ax, x, y, s, fs=16, color=pb.TEXT, ha="left", va="center", weight="normal", **kw):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight=weight,
            linespacing=1.35, **kw)


def arrow(ax, a, b, color=LINE, lw=2.0, rad=0.0, style="-|>", ms=18):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def gpu(ax, x, y, fs=13):
    """Badge with its lower-left corner at (x, y)."""
    box(ax, x, y, 0.95, 0.46, "GPU", fc=GPU_BADGE, ec=GPU_BADGE, fs=fs, color="white",
        weight="bold", r=0.1)


def note(ax, s, y=0.45):
    text(ax, 0.5, y, s, fs=12.5, color=pb.TEXT2, va="bottom")


def point_columns(ax, x0, y0, n, parts, cw=0.78, gap=0.3, rh=0.55, dots=True):
    """n grid-point columns from (x0, y0) up; parts: [(color, alpha)] bottom to top.
    Returns the x span (x0, x_end)."""
    x = x0
    for i in range(n):
        if dots and i == n - 2:
            text(ax, x + cw / 2, y0 + rh * len(parts) / 2, "…", fs=20, ha="center",
                 color=pb.TEXT2)
            x += cw + gap
            continue
        for k, (c, a) in enumerate(parts):
            if c is None:
                continue
            box(ax, x, y0 + k * rh, cw, rh - 0.06, fc=tint(c, a), ec=c, lw=1.2, r=0.06)
        x += cw + gap
    return x0, x - gap


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=150, facecolor=pb.SURFACE)
    plt.close(fig)
    print(path)


# 1. The solver ------------------------------------------------------------------------

def takeaway(ax, s, y=1.3):
    text(ax, 8.0, y, s, fs=18.5, ha="center", weight="bold")


def diagram_solver(out):
    fig, ax = canvas()
    y, h = 6.5, 1.35
    box(ax, 0.8, y, 4.0, h, "Residual F(x)\nat all Np grid points", fs=17)
    box(ax, 6.0, y, 4.0, h, "Jacobian J\nby finite differences", fs=17, ec=pb.TEXT, lw=2.6,
        weight="bold")
    box(ax, 11.2, y, 4.0, h, "LU and solve\nblock-tridiagonal J", fs=17)
    arrow(ax, (4.8, y + h / 2), (6.0, y + h / 2))
    arrow(ax, (10.0, y + h / 2), (11.2, y + h / 2))
    arrow(ax, (13.2, y + h + 0.05), (2.8, y + h + 0.05), rad=0.15)
    text(ax, 8.0, 8.72, "every Newton or time step", fs=14, color=pb.TEXT2, ha="center",
         bbox=dict(fc=pb.SURFACE, ec="none", pad=4))

    # one residual call, zoomed, times the calls of a Jacobian
    text(ax, 0.8, 5.5, "One residual call", fs=16, weight="bold")
    text(ax, 0.8, 5.0, "point by point, on the CPU", fs=14, color=pb.TEXT2)
    parts = [(CHEM, 0.35), (TRANS, 0.35), (THERMO, 0.25)]
    x0, x1 = point_columns(ax, 3.0, 2.55, 9, parts, cw=0.72, gap=0.24, rh=0.62)
    for k, (lab, c) in enumerate((("rates", CHEM), ("transport", TRANS), ("thermo", THERMO))):
        text(ax, 2.6, 2.55 + 0.62 * k + 0.28, lab, fs=14, ha="right", color=c, weight="bold")
    text(ax, (x0 + x1) / 2, 4.6, "grid points 1 … Np", fs=13.5, ha="center", color=pb.TEXT2)
    box(ax, x0 - 0.15, 2.4, x1 - x0 + 0.3, 2.0, fc="none", ec=LINE, lw=1.2, ls=(0, (4, 3)))
    text(ax, x1 + 0.45, 3.55, "×  3·(Ns + 2)", fs=24, weight="bold")
    text(ax, x1 + 0.5, 2.85, "per Jacobian:\n1869 on CRECK 621", fs=14, color=pb.TEXT2,
         va="top")
    arrow(ax, (8.0, y - 0.05), (8.0, 4.85), color=pb.TEXT2, lw=1.4, ms=14)
    takeaway(ax, "Each Jacobian recomputes every point's properties 3·(Ns + 2) times.")
    note(ax, "CRECK 621 (n-heptane flame): 86 Jacobians × 1869 calls are ~95% of all residual "
             "calls of the run.")
    save(fig, out, "diagram_1_solver.png")


# 2. GPU rates -------------------------------------------------------------------------

def diagram_rates(out):
    fig, ax = canvas()
    text(ax, 0.6, 8.3, "Before", fs=18, weight="bold")
    text(ax, 0.6, 7.75, "rates point by point, CPU", fs=14, color=pb.TEXT2)
    parts = [(CHEM, 0.35), (TRANS, 0.35), (THERMO, 0.25)]
    point_columns(ax, 4.4, 5.9, 8, parts, cw=0.72, gap=0.28, rh=0.62)
    for k, (lab, c) in enumerate((("rates", CHEM), ("transport", TRANS), ("thermo", THERMO))):
        text(ax, 4.2, 5.9 + 0.62 * k + 0.28, lab, fs=13, ha="right", color=c, weight="bold")

    text(ax, 0.6, 4.7, "Now", fs=18, weight="bold")
    text(ax, 0.6, 4.15, "rates of all points\nin one batch", fs=14, color=pb.TEXT2, va="top")
    parts = [(None, 0), (TRANS, 0.35), (THERMO, 0.25)]
    x0, x1 = point_columns(ax, 4.4, 3.2, 8, parts, cw=0.72, gap=0.28, rh=0.62)
    for i in range(8):  # where the rates were
        if i != 6:
            box(ax, 4.4 + i * 1.0, 3.2, 0.72, 0.56, fc="none", ec=CHEM, lw=1.1,
                ls=(0, (3, 2)), r=0.06)
    arrow(ax, ((x0 + x1) / 2, 3.15), ((x0 + x1) / 2, 2.55), color=CHEM, lw=2)
    box(ax, x0, 1.55, x1 - x0, 0.95, "rates of all Np points:\none cuSMOKE call",
        fc=tint(CHEM, 0.35), ec=CHEM, lw=2, fs=16)
    gpu(ax, x1 - 1.05, 1.78)

    box(ax, 12.7, 3.3, 3.0, 2.6, "rates of a\nwhole run\n12–18× faster", fs=18,
        fc=tint(CHEM, 0.12), ec=CHEM, weight="bold")
    note(ax, "A30 + EPYC 9684X, CRECK 368 and 621: rates 4509 → 251 s and 14540 → 1209 s "
             "per run. Same flame (S_L to 10 digits).")
    save(fig, out, "diagram_2_gpu_rates.png")


# 3. Split Jacobian --------------------------------------------------------------------

def block_matrix(ax, x, y, n, s, fill):
    """n x n block grid at lower-left (x, y), block size s; fill(i, j) -> (fc, ec) or None."""
    for i in range(n):
        for j in range(n):
            f = fill(i, j)
            if f is None:
                continue
            ax.add_patch(Rectangle((x + j * s, y + (n - 1 - i) * s), s, s, fc=f[0], ec=f[1],
                                   lw=1.2))
    ax.add_patch(Rectangle((x, y), n * s, n * s, fc="none", ec=LINE, lw=1.6))


def diagram_split(out):
    fig, ax = canvas()
    n, s, y = 6, 0.6, 4.1
    tri = lambda i, j: abs(i - j) <= 1  # noqa: E731
    block_matrix(ax, 0.9, y, n, s, lambda i, j: (tint(THERMO, 0.55), LINE) if tri(i, j)
                 else None)
    text(ax, 0.9 + n * s / 2, y + n * s + 0.4, "J", fs=22, ha="center", weight="bold")
    # one block, named
    bx, by = 0.9 + 2 * s, y + 3 * s
    ax.add_patch(Rectangle((bx, by), s, s, fc="none", ec=pb.TEXT, lw=2.6))
    text(ax, 0.9 + n * s / 2, y - 0.3, "rows, columns: grid points\n▣ one point: (Ns+2)×(Ns+2)",
         fs=13, ha="center", va="top", color=pb.TEXT2)

    text(ax, 5.4, y + n * s / 2, "=", fs=34, ha="center")
    block_matrix(ax, 6.0, y, n, s, lambda i, j: (tint(THERMO, 0.3), THERMO) if tri(i, j)
                 else None)
    text(ax, 6.0 + n * s / 2, y + n * s + 0.4, "everything else", fs=18, ha="center",
         weight="bold")
    text(ax, 10.2, y + n * s / 2, "+", fs=34, ha="center")
    block_matrix(ax, 10.8, y, n, s, lambda i, j: (tint(CHEM, 0.45), CHEM) if i == j else None)
    text(ax, 10.8 + n * s / 2, y + n * s + 0.4, "chemistry", fs=18, ha="center",
         weight="bold", color=CHEM)
    gpu(ax, 10.8 + n * s + 0.25, y + n * s - 0.5)

    text(ax, 6.0 + n * s / 2, y - 0.3, "finite differences as before,\nrates frozen", fs=15,
         ha="center", va="top")
    text(ax, 10.8 + n * s / 2, y - 0.3, "diagonal blocks only:\n(Ns + 2)·Np states, one batch",
         fs=15, ha="center", va="top")
    takeaway(ax, "Chemistry is local to its point: 3× fewer rate evaluations, in one batch.",
             y=1.55)
    note(ax, "Per Jacobian, rates at 3·(Ns+2)·Np states point by point → (Ns+2)·Np in one batch. "
             "Same flame. The split alone, on the CPU: 1.33× on CRECK 621.")
    save(fig, out, "diagram_3_split_jacobian.png")


# 4. Transport reuse -------------------------------------------------------------------

def diagram_reuse(out):
    fig, ax = canvas()
    npts, x0, dx, r = 9, 3.0, 1.05, 0.36
    text(ax, 0.6, 8.3, "Finite differences perturb every third point at once:", fs=17,
         weight="bold")
    text(ax, 0.6, 7.8, "3 groups per unknown, 3·(Ns + 2) per Jacobian", fs=14,
         color=pb.TEXT2)
    for g in range(3):
        yc = 6.3 - 1.35 * g
        text(ax, 0.6, yc, f"group {g + 1}", fs=16, weight="bold")
        for p in range(npts):
            xc = x0 + p * dx
            pert = p % 3 == g
            ax.add_patch(Circle((xc, yc), r, fc=tint(TRANS, 0.75) if pert else tint(THERMO, 0.2),
                                ec=TRANS if pert else THERMO, lw=1.8))
            if g == 0:
                text(ax, xc, 6.95, f"{p + 1}", fs=12.5, ha="center", color=pb.TEXT2)
        text(ax, x0 + npts * dx - 0.2, yc, "…", fs=20, color=pb.TEXT2)
    text(ax, x0 + npts * dx + 0.1, 6.95, "grid points", fs=12.5, color=pb.TEXT2)

    lx = 14.3
    ax.add_patch(Circle((lx - 0.55, 6.3), r, fc=tint(TRANS, 0.75), ec=TRANS, lw=1.8))
    text(ax, lx - 0.05, 6.3, "perturbed:\ncompute", fs=15)
    ax.add_patch(Circle((lx - 0.55, 4.95), r, fc=tint(THERMO, 0.2), ec=THERMO, lw=1.8))
    text(ax, lx - 0.05, 4.95, "unchanged:\nreuse", fs=15)

    takeaway(ax, "In every group, 2 of 3 points are the base state, bit for bit:\n"
                 "their transport is the one already computed.", y=2.0)
    note(ax, "CPU only, same Jacobian bit for bit. A30 transport: CRECK 114 140 → 69 s, "
             "CRECK 621 7.9 → 2.9 h. Superseded by GPU transport (next).")
    save(fig, out, "diagram_4_transport_reuse.png")


# 5. GPU transport ---------------------------------------------------------------------

def diagram_gpu_transport(out):
    fig, ax = canvas()
    # residual calls
    text(ax, 0.6, 8.3, "Residual call", fs=18, weight="bold")
    text(ax, 0.6, 7.75, "transport in one batch, as the rates", fs=13.5, color=pb.TEXT2)
    x0, x1 = point_columns(ax, 1.5, 6.6, 6, [(THERMO, 0.25)], cw=0.6, gap=0.2, rh=0.6)
    text(ax, 1.35, 6.87, "thermo", fs=12.5, ha="right", color=THERMO, weight="bold")
    box(ax, x0, 5.4, x1 - x0, 0.95, "transport of all\nNp points", fc=tint(TRANS, 0.35),
        ec=TRANS, lw=2, fs=14)
    box(ax, x0, 4.25, x1 - x0, 0.95, "rates of all\nNp points", fc=tint(CHEM, 0.35), ec=CHEM,
        lw=2, fs=14)
    gpu(ax, x1 - 0.95, 3.6)
    text(ax, 3.2, 2.85, "CRECK 621:\ntransport 7.9 h → 80 s\nrun 11.1 → 3.2 h", fs=16,
         ha="center", weight="bold")

    # Jacobian table
    tx = 7.0
    text(ax, tx, 8.3, "Jacobian", fs=18, weight="bold")
    text(ax, tx, 7.75, "every state its groups will need, computed up front", fs=13.5,
         color=pb.TEXT2)
    rows = ["base", "Y₁", "Y₂", "⋮", "Y_Ns", "T"]
    cw, rh, gx = 0.62, 0.45, 0.12
    top = 7.35
    for p in range(6):
        for k, lab in enumerate(rows):
            x, y = tx + 1.2 + p * (cw + gx), top - (k + 1) * rh
            if lab == "⋮":
                text(ax, x + cw / 2, y + rh / 2, "⋮", fs=14, ha="center", color=pb.TEXT2)
                continue
            if p == 4:
                text(ax, x + cw / 2, y + rh / 2, "…", fs=14, ha="center", color=pb.TEXT2)
                continue
            ax.add_patch(Rectangle((x, y), cw, rh - 0.06, fc=tint(TRANS, 0.5 if k else 0.25),
                                   ec=TRANS, lw=1))
    for k, lab in enumerate(rows):
        if lab != "⋮":
            text(ax, tx + 1.05, top - (k + 0.5) * rh, lab, fs=12.5, ha="right", color=pb.TEXT2)
    cx = tx + 1.2 + 3 * (cw + gx)
    table_right = tx + 1.2 + 6 * (cw + gx)
    gpu(ax, table_right + 0.1, top - 1.0)
    text(ax, table_right + 0.1, top - 1.35, "one call:\n(Ns + 2)·Np\nstates", fs=13,
         va="top", color=pb.TEXT2)
    arrow(ax, (cx, 4.5), (cx, 3.95))
    box(ax, tx + 0.3, 2.85, 7.6, 1.0, "the 3·(Ns + 2) groups look their points up:\n"
        "bit for bit, 0 misses", fs=15, fc=tint(TRANS, 0.12), ec=TRANS)

    ax.plot([6.4, 6.4], [2.3, 8.6], color=pb.GRID, lw=1.5)
    takeaway(ax, "Transport moves to the GPU with the Jacobian untouched: same steps, same flame.",
             y=1.45)
    note(ax, "A30, n-heptane φ 1, jobs 674606 → 674897 (same node). S_L to 2.5e-13, species "
             "within 4e-6 of peak.")
    save(fig, out, "diagram_5_gpu_transport.png")


# 0. From the equations to J ----------------------------------------------------------

CONV = LINE  # convection: no property, neutral


def tag(ax, x, y, w, label, c, h=0.46, fs=13.5):
    """A term or property label, lower-left corner at (x, y)."""
    neutral = c == CONV
    box(ax, x, y, w, h, label, fc="white" if neutral else tint(c, 0.35), ec=c, lw=1.4, fs=fs,
        r=0.08)


def diagram_equations(out):
    fig, ax = canvas()
    text(ax, 0.6, 8.3, "Species k at grid point i", fs=18, weight="bold")
    text(ax, 0.6, 7.75, "temperature: the same three terms;  ṁ: an algebraic equation, "
                        "no properties", fs=14, color=pb.TEXT2)

    y, h = 5.55, 1.45
    text(ax, 0.6, y + h / 2, r"$f_{k,i}\;=$", fs=26)
    text(ax, 2.3, y + h / 2 + 0.05, "(", fs=52, color=pb.TEXT2)
    terms = [
        (2.85, 3.9, r"$-\,\dot m_i\,\dfrac{Y_{k,i}-Y_{k,i-1}}{\Delta x}$", CONV,
         "convection", "no property"),
        (7.05, 4.1, r"$-\,\dfrac{j_{k,i+1/2}-j_{k,i-1/2}}{\Delta x}$", TRANS,
         "diffusion", "transport: λ, Γ at the faces"),
        (11.45, 2.6, r"$+\;\Omega_k(T_i,\,\mathbf{Y}_i)$", CHEM, "chemistry", "rates"),
    ]
    for x, w, tex, c, name, what in terms:
        box(ax, x, y, w, h, tex, fc="white" if c == CONV else tint(c, 0.2), ec=c, lw=1.8,
            fs=24)
        text(ax, x + w / 2, y - 0.35, name, fs=16, ha="center", weight="bold",
             color=pb.TEXT if c == CONV else c)
        text(ax, x + w / 2, y - 0.8, what, fs=13.5, ha="center", color=pb.TEXT2)
    text(ax, 14.15, y + h / 2 + 0.05, ")", fs=52, color=pb.TEXT2)
    text(ax, 14.55, y + h / 2, r"$/\,\rho_i$", fs=26, color=THERMO)
    text(ax, 15.0, y - 0.35, "thermo", fs=16, ha="center", weight="bold", color=THERMO)

    # reach of each term on the stencil
    xs = {"i−1": 6.0, "i": 8.5, "i+1": 11.0}
    ys = 2.45
    ax.plot([4.6, 12.4], [ys, ys], color=pb.GRID, lw=2, zorder=0)
    for lab, x in xs.items():
        ax.add_patch(Circle((x, ys), 0.26, fc=tint(THERMO, 0.2), ec=LINE, lw=1.6))
        text(ax, x, ys - 0.55, lab, fs=15, ha="center")
    for x, lab in ((7.25, "i−½"), (9.75, "i+½")):
        ax.plot([x, x], [ys - 0.3, ys + 0.3], color=TRANS, lw=2, ls=(0, (3, 2)))
        text(ax, x, ys - 0.55, lab, fs=12.5, ha="center", color=TRANS)
    reach = [(3.95, xs["i−1"], xs["i"], CONV, "convection"),
             (3.55, xs["i−1"], xs["i+1"], TRANS, "diffusion"),
             (3.15, xs["i"], xs["i"], CHEM, "chemistry")]
    for yr, a, b, c, lab in reach:
        if a == b:
            ax.add_patch(Circle((a, yr), 0.11, fc=c, ec=c))
        else:
            ax.plot([a, b], [yr, yr], color=c, lw=5, solid_capstyle="round")
        text(ax, 4.4, yr, lab, fs=13.5, ha="right", color=pb.TEXT if c == CONV else c)
    text(ax, 12.0, 3.55, "row i reads\nthese points", fs=13.5, color=pb.TEXT2)

    takeaway(ax, "Row i reads three points: transport through its two faces, "
                 "chemistry through point i alone.", y=1.1)
    note(ax, "Face flux j_k,i−½ = −½(ρΓ_k,i−1 + ρΓ_k,i)(X_k,i − X_k,i−1)/Δx, mixture "
             "averaged; convection upwind.", y=0.3)
    save(fig, out, "diagram_0a_equations.png")


BLOCK_TERMS = [("convection", CONV), ("transport", TRANS), ("thermo", THERMO),
               ("chemistry", CHEM)]


def diagram_block_row(out):
    fig, ax = canvas()
    n, s, x0, y0 = 6, 0.72, 0.8, 3.0
    row = 2
    block_matrix(ax, x0, y0, n, s, lambda i, j: (tint(THERMO, 0.3), THERMO)
                 if abs(i - j) <= 1 else None)
    ry = y0 + (n - 1 - row) * s
    for j, lab in zip((row - 1, row, row + 1), ("A", "B", "C")):
        ax.add_patch(Rectangle((x0 + j * s, ry), s, s, fc=tint(LINE, 0.25), ec=pb.TEXT,
                               lw=2.2))
        text(ax, x0 + j * s + s / 2, ry + s / 2, lab, fs=15, ha="center", weight="bold")
    text(ax, x0 + n * s / 2, y0 + n * s + 0.45, "J  =  ∂f / ∂y", fs=22, ha="center",
         weight="bold")
    text(ax, x0 - 0.15, ry + s / 2, "row i", fs=13.5, ha="right", color=pb.TEXT2)
    text(ax, x0 + n * s / 2, y0 - 0.3, "block-tridiagonal;\none block: (Ns+2)×(Ns+2)",
         fs=13.5, ha="center", va="top", color=pb.TEXT2)
    arrow(ax, (x0 + n * s + 0.2, ry + s / 2), (5.75, ry + s / 2), color=pb.TEXT2, lw=1.4,
          ms=14)

    zx, zw, gap, zy, zh = 6.0, 2.85, 0.35, 2.75, 3.6
    blocks = [("Aᵢ", "∂fᵢ / ∂yᵢ₋₁", {"convection", "transport", "thermo"}),
              ("Bᵢ", "∂fᵢ / ∂yᵢ", {"convection", "transport", "thermo", "chemistry"}),
              ("Cᵢ", "∂fᵢ / ∂yᵢ₊₁", {"transport", "thermo"})]
    for b, (name, deriv, has) in enumerate(blocks):
        x = zx + b * (zw + gap)
        box(ax, x, zy, zw, zh, fc="white", ec=pb.TEXT, lw=2.2, r=0.08)
        text(ax, x + zw / 2, zy + zh + 0.85, name, fs=21, ha="center", weight="bold")
        text(ax, x + zw / 2, zy + zh + 0.3, deriv, fs=15, ha="center", color=pb.TEXT2)
        k = 0
        for lab, c in BLOCK_TERMS:
            if lab in has:
                tag(ax, x + 0.25, zy + zh - 0.75 - k * 0.72, zw - 0.5, lab, c)
                k += 1

    takeaway(ax, "Chemistry lives only in the diagonal blocks; transport in all three.",
             y=1.35)
    note(ax, "Unknowns of one point: Y₁ … Y_Ns, T, ṁ. Thermo in Aᵢ, Cᵢ: ρ and X of the "
             "neighbour in the face fluxes.")
    save(fig, out, "diagram_0b_block_row.png")


def diagram_fd_groups(out):
    fig, ax = canvas()
    n, s, x0, y0 = 9, 0.56, 1.3, 1.85
    group = (0, 3, 6)  # points 1, 4, 7

    def fill(i, j):
        if abs(i - j) > 1:
            return None
        if j in group:
            return (tint(LINE, 0.55), LINE)
        return (tint(THERMO, 0.15), tint(THERMO, 0.6))

    block_matrix(ax, x0, y0, n, s, fill)
    top = y0 + n * s
    for j in range(n):
        xc = x0 + j * s + s / 2
        pert = j in group
        ax.add_patch(Circle((xc, top + 0.45), 0.2, fc=tint(LINE, 0.55) if pert else "white",
                            ec=LINE if pert else THERMO, lw=1.5))
        text(ax, xc, top + 0.95, f"{j + 1}", fs=12.5, ha="center", color=pb.TEXT2)
    text(ax, x0 + n * s / 2, top + 1.4, "perturbed points (columns)", fs=13.5, ha="center",
         color=pb.TEXT2)
    text(ax, x0 - 0.2, y0 + n * s / 2, "rows", fs=13.5, ha="right", color=pb.TEXT2,
         rotation=90)

    tx = 8.0
    steps = [
        ("1", "Perturb one unknown — Yₖ, T or ṁ — at\npoints 1, 4, 7, … together"),
        ("2", "One residual call: f(y + h) − f(y)"),
        ("3", "Each row changed because of one\nperturbed point only: its column of\n"
              "Aᵢ₊₁, Bᵢ, Cᵢ₋₁, divided by h"),
    ]
    yy = 7.3
    for num, s_ in steps:
        ax.add_patch(Circle((tx + 0.3, yy), 0.3, fc=pb.TEXT, ec=pb.TEXT))
        text(ax, tx + 0.3, yy, num, fs=15, ha="center", color="white", weight="bold")
        text(ax, tx + 0.85, yy, s_, fs=16, va="center")
        yy -= 1.3 + 0.32 * s_.count("\n")
    box(ax, tx, yy - 0.75, 7.3, 1.05, "3 groups × (Ns + 2) unknowns\n= 3·(Ns + 2) residual calls",
        fs=17, weight="bold", fc=tint(LINE, 0.12), ec=LINE)

    takeaway(ax, "Perturbing every third point at once fills J in 3·(Ns + 2) residual calls.",
             y=1.2)
    note(ax, "Points 3 apart never share a row (stencil i−1, i, i+1). CRECK 621: 3·623 = 1869 "
             "calls per Jacobian, each with all properties at all points.", y=0.3)
    save(fig, out, "diagram_0c_fd_groups.png")


def diagram_where_it_went(out):
    fig, ax = canvas()
    bx, unit, bh = 2.4, 1.7, 0.85
    nx = bx + 3 * unit + 0.5
    jx = 13.5
    text(ax, bx, 8.35, "v0.23.0", fs=17, weight="bold")
    text(ax, nx, 8.35, "now", fs=17, weight="bold")
    text(ax, jx, 8.35, "enters J in", fs=17, weight="bold")
    text(ax, bx, 7.85, "states per Jacobian", fs=13.5, color=pb.TEXT2)

    rows = [("rates", CHEM, "(Ns + 2)·Np, one call", "frozen in the FD calls", {1}),
            ("transport", TRANS, "(Ns + 2)·Np, one call", "a table the FD calls look up",
             {0, 1, 2}),
            ("thermo", THERMO, "3·(Ns + 2)·Np, CPU, unchanged (cheap)", None, {0, 1, 2})]
    for r, (name, c, now, sub, lit) in enumerate(rows):
        y = 6.45 - 1.7 * r
        text(ax, bx - 0.25, y + bh / 2, name, fs=17, ha="right", weight="bold", color=c)
        box(ax, bx, y, 3 * unit, bh, fc=tint(c, 0.3), ec=c, lw=1.2, r=0.06)
        for k in (1, 2):
            ax.plot([bx + k * unit] * 2, [y + 0.08, y + bh - 0.08], color=c, lw=1,
                    ls=(0, (2, 2)), alpha=0.6)
        text(ax, bx + 1.5 * unit, y + bh / 2, "3·(Ns + 2)·Np, point by point, CPU", fs=13.5,
             ha="center", bbox=dict(fc=tint(c, 0.3), ec="none", pad=1))
        on_gpu = sub is not None
        w = unit if on_gpu else 3 * unit
        box(ax, nx, y, w, bh, fc=tint(c, 0.55 if on_gpu else 0.3), ec=c,
            lw=1.8 if on_gpu else 1.2, r=0.06)
        if on_gpu:
            text(ax, nx + w / 2, y + bh / 2, now.replace(", ", "\n"), fs=13, ha="center")
            gpu(ax, nx + w + 0.15, y + 0.2)
            text(ax, nx, y - 0.3, sub, fs=12.5, color=pb.TEXT2)
        else:
            text(ax, nx + w / 2, y + bh / 2, now, fs=13.5, ha="center")
        q = 0.58
        for k, lab in enumerate(("A", "B", "C")):
            on = k in lit
            box(ax, jx + k * (q + 0.1), y + (bh - q) / 2, q, q, lab,
                fc=tint(c, 0.55) if on else "white", ec=c if on else pb.GRID, lw=1.4, fs=13,
                color=pb.TEXT if on else pb.GRID, r=0.04)

    takeaway(ax, "Rates and transport: once per state the Jacobian needs, on the GPU.\n"
                 "What is left is the LU of J.", y=2.05)
    note(ax, "A30, CRECK 621 (n-heptane), jobs 674606 → 674897 (same node): Jacobians "
             "27810 → 430 s; block-tridiagonal LU 9859 s, 87% of the 11391 s run.")
    save(fig, out, "diagram_6_where_it_went.png")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = os.path.join(sys.argv[1], "figures")
    os.makedirs(out, exist_ok=True)
    diagram_equations(out)
    diagram_block_row(out)
    diagram_fd_groups(out)
    diagram_where_it_went(out)
    diagram_solver(out)
    diagram_rates(out)
    diagram_split(out)
    diagram_reuse(out)
    diagram_gpu_transport(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
