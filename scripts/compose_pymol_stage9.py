#!/usr/bin/env python3
"""Compose the two 2x2 publication-grade Stage 9 PyMOL figures matching our
Nature rounded-card aesthetic (compose_pymol_backbone_2026.py):

1. fig_pymol_stage9_competition.png (Figure 7):
   a: HSP90a — 1.7 nM Luminespib (2GJ) vs 20 uM ADP (6LTI / 1BYQ)
   b: DHFR — Reversible 30/30 toggle: 5 pM MTX vs 180-deg flipped 40 nM FOL (1U72 / 2W3M)
   c: ABL1 — Two drugs in two pockets 28 A apart: Nilotinib + Asciminib (5MO4)
   d: PPARg — Cooperative 2x T2384 dual-ligand stacking in one pocket (3K8S)

2. fig_pymol_stage9_switches_ab.png (Figure 8):
   a: EGFR (36JV, Dec 2026) — aC-in (9PMZ) -> aC-out switch + A1DJT (14x clean boost)
   b: KRas G12V + Nanobody 84 (8BE3) — 100% blind antibody-antigen rescue (DockQ 0.541)
   c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue (DockQ 0.815)
   d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial uncompetitive wedge (0.78 A)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT = os.path.join(REPO, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.0,
})

C_TEAL = "#1F8A80"
C_TERRA = "#D96B38"
C_PURPLE = "#8B3EA8"
C_SLATE = "#5B6B7C"
C_ICE = "#557A9E"
C_BORDER = "#D0D9E2"
C_SUB = "#52606D"


def add_callout(ax, xy_frac, text_frac, label, color, ha="center"):
    """Draw thin leader line + small halo dot + crisp white pill callout."""
    x0, y0 = xy_frac
    xt, yt = text_frac
    ax.plot(
        [x0, xt], [y0, yt],
        transform=ax.transAxes,
        color=color, lw=1.25, alpha=0.92, zorder=6,
    )
    ax.scatter(
        [x0], [y0],
        transform=ax.transAxes,
        s=28, facecolor=color, edgecolor="white", linewidth=1.1, zorder=7,
    )
    ax.text(
        xt, yt, label,
        transform=ax.transAxes,
        ha=ha, va="center",
        fontsize=9.0, fontweight="semibold", color=color,
        bbox=dict(
            boxstyle="round,pad=0.32,rounding_size=0.22",
            facecolor="white", edgecolor="#D8E1EA", linewidth=0.95, alpha=0.96,
        ),
        zorder=8,
    )


def style_card(ax, img_path, letter, title, subtitle, callouts, legend_items, curved_arrow=None, arrow_label=None):
    img = np.asarray(Image.open(img_path).convert("RGB"))
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    rect = patches.FancyBboxPatch(
        (0.005, 0.005), 0.99, 0.99,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        transform=ax.transAxes,
        facecolor="none", edgecolor=C_BORDER, linewidth=1.3, zorder=10,
        clip_on=False,
    )
    ax.add_patch(rect)

    ax.text(
        0.0, 1.092, letter,
        transform=ax.transAxes, fontsize=14.0, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.044, 1.092, title,
        transform=ax.transAxes, fontsize=11.3, fontweight="bold",
        color="#111827", ha="left", va="bottom",
    )
    ax.text(
        0.044, 1.030, subtitle,
        transform=ax.transAxes, fontsize=8.9,
        color=C_SUB, ha="left", va="bottom",
    )

    if curved_arrow is not None:
        p0, p1, rad, col = curved_arrow
        arr = patches.FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            transform=ax.transAxes,
            color=col, lw=2.0, alpha=0.92, zorder=7,
        )
        ax.add_patch(arr)
        if arrow_label is not None:
            lx, ly, ltxt = arrow_label
            ax.text(
                lx, ly, ltxt,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.18", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=8,
            )

    for xy, txt_xy, label, col, ha in callouts:
        add_callout(ax, xy, txt_xy, label, col, ha=ha)

    if legend_items:
        n = len(legend_items)
        xs = np.linspace(0.02, 0.76, n) if n > 1 else [0.02]
        for x0, (col, txt) in zip(xs, legend_items):
            sw = patches.FancyBboxPatch(
                (x0, -0.095), 0.034, 0.038,
                boxstyle="round,pad=0.0,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=col, edgecolor="none", clip_on=False,
            )
            ax.add_patch(sw)
            ax.text(
                x0 + 0.044, -0.076, txt,
                transform=ax.transAxes, fontsize=8.3, color="#334155",
                ha="left", va="center", clip_on=False,
            )


def make_grid_axes(fig):
    """2x2 grid with generous vertical breathing room for titles + legend bars."""
    w, h = 0.465, 0.375
    x_left, x_right = 0.022, 0.513
    y_top, y_bot = 0.555, 0.055
    return (
        fig.add_axes([x_left, y_top, w, h]),
        fig.add_axes([x_right, y_top, w, h]),
        fig.add_axes([x_left, y_bot, w, h]),
        fig.add_axes([x_right, y_bot, w, h]),
    )


def compose_fig7():
    fig = plt.figure(figsize=(14.6, 12.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = make_grid_axes(fig)

    # Panel a: HSP90a (6LTI / 1BYQ)
    style_card(
        ax_a,
        os.path.join(RAW, "panel_s9_hsp90.png"),
        letter="a",
        title="HSP90α: Luminespib (1.7 nM) vs ADP (20 µM) (6LTI / 1BYQ)",
        subtitle="ADP-only steering rescues 10,000× tighter drug 30/30 (0.43 Å, pLDDT 71 → 94, 0% LL clash)",
        callouts=[
            ((0.35, 0.56), (0.21, 0.87), "Unsteered Luminespib\n(ejected, 0/30)", C_SLATE, "center"),
            ((0.51, 0.49), (0.22, 0.14), "Unsteered ADP\n(memorized, 20/30)", C_TEAL, "center"),
            ((0.61, 0.58), (0.81, 0.86), "Steered Luminespib\n(0.43 Å, 30/30)", C_TERRA, "center"),
            ((0.57, 0.44), (0.81, 0.14), "Crystal pose (6LTI)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered 2GJ"),
            (C_PURPLE, "Crystal 6LTI"),
            (C_TEAL, "Unsteered ADP"),
            (C_SLATE, "Ejected 2GJ"),
        ],
    )

    # Panel b: DHFR (1U72 / 2W3M)
    style_card(
        ax_b,
        os.path.join(RAW, "panel_s9_dhfr.png"),
        letter="b",
        title="DHFR: Reversible MTX (5 pM) vs FOL (40 nM) Toggle (1U72 / 2W3M)",
        subtitle="Single cleft toggled 30/30 (0% clash) between MTX (0.32 Å) and 180°-flipped FOL (0.23 Å)",
        callouts=[
            ((0.24, 0.49), (0.21, 0.86), "Native NADPH\n(untouched cofactor)", C_SLATE, "center"),
            ((0.58, 0.62), (0.79, 0.87), "180° pteridine ring flip\n(MTX vs FOL)", C_TEAL, "center"),
            ((0.62, 0.45), (0.81, 0.44), "Steered MTX (0.32 Å)\n& FOL (0.23 Å)", C_TERRA, "center"),
            ((0.72, 0.36), (0.77, 0.14), "Crystals 1U72 / 2W3M", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered MTX"),
            (C_TEAL, "Steered FOL"),
            (C_PURPLE, "Crystal poses"),
            (C_SLATE, "Native NADPH"),
        ],
    )

    # Panel c: ABL1 (5MO4)
    style_card(
        ax_c,
        os.path.join(RAW, "panel_s9_abl1.png"),
        letter="c",
        title="ABL1: Two Drugs in Two Pockets (5MO4, Nilotinib + Asciminib)",
        subtitle="Simultaneous ATP + myristoyl docking 28 Å apart (0% clash, ipTM 0.96, beats swap +0.17)",
        callouts=[
            ((0.37, 0.61), (0.19, 0.87), "ATP pocket: Nilotinib\n(1.23 Å, native)", C_TEAL, "center"),
            ((0.38, 0.65), (0.78, 0.87), "Crystal 5MO4\n(both pockets)", C_PURPLE, "center"),
            ((0.41, 0.43), (0.78, 0.50), "~28 Å pocket\nseparation", C_SLATE, "center"),
            ((0.44, 0.24), (0.22, 0.14), "Myristoyl pocket:\nAsciminib (1.37 Å)", C_TERRA, "center"),
        ],
        legend_items=[
            (C_TEAL, "Nilotinib (ATP)"),
            (C_TERRA, "Asciminib (Myr)"),
            (C_PURPLE, "Crystal 5MO4"),
            (C_ICE, "ABL1 kinase"),
        ],
    )

    # Panel d: PPARg (3K8S)
    style_card(
        ax_d,
        os.path.join(RAW, "panel_s9_pparg.png"),
        letter="d",
        title="PPARγ + 2× T2384 (3K8S) — Cooperative Dual-Ligand Stacking",
        subtitle="2:1 stoichiometry cracks Stage 8's 0/30 negative (siteB 0.67 Å min, 0% LL clash)",
        callouts=[
            ((0.39, 0.56), (0.21, 0.87), "Copy 2: siteB omega\n(1.10 Å, 0% LL clash)", C_TERRA, "center"),
            ((0.63, 0.55), (0.80, 0.87), "Copy 1: siteA arm\n(1.26 Å, stacked)", C_TEAL, "center"),
            ((0.55, 0.34), (0.24, 0.14), "Crystal 3K8S Chain B\n(both Z27 copies)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Copy 2 (siteB)"),
            (C_TEAL, "Copy 1 (siteA)"),
            (C_PURPLE, "Crystal 3K8S"),
            (C_ICE, "PPARγ LBD"),
        ],
    )

    out_path = os.path.join(OUT, "fig_pymol_stage9_competition.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


def compose_fig8():
    fig = plt.figure(figsize=(14.6, 12.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = make_grid_axes(fig)

    # Panel a: EGFR 36JV (Dec 2026)
    style_card(
        ax_a,
        os.path.join(RAW, "panel_s9_egfr.png"),
        letter="a",
        title="EGFR + A1DJT (36JV, Dec 2026 — αC-in → αC-out State Switch)",
        subtitle="Surgical αC-helix softening swings helix 4.9 Å (0.88 Å, 30/30 switched) · 14× clean boost",
        callouts=[
            ((0.54, 0.56), (0.79, 0.87), "Swung αC-out helix\n(0.88 Å, 30/30 switched)", C_TEAL, "center"),
            ((0.55, 0.40), (0.81, 0.16), "Closed αC-in helix\n(9PMZ baseline)", C_SLATE, "center"),
            ((0.40, 0.44), (0.21, 0.87), "Steered A1DJT\n(0.98 Å, 0 clashes)", C_TERRA, "center"),
            ((0.30, 0.25), (0.21, 0.14), "Crystal pose (36JV)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered A1DJT"),
            (C_PURPLE, "Crystal 36JV"),
            (C_TEAL, "Swung αC-out"),
            (C_SLATE, "Closed αC-in"),
        ],
        curved_arrow=((0.61, 0.38), (0.65, 0.54), 0.28, C_TEAL),
        arrow_label=(0.76, 0.46, "4.9 Å\nswing"),
    )

    # Panel b: KRas G12V + Nanobody 84 (8BE3)
    style_card(
        ax_b,
        os.path.join(RAW, "panel_s9_8be3.png"),
        letter="b",
        title="KRas G12V + Nanobody 84 (8BE3) — 100% Blind Ab–Ag Rescue",
        subtitle="Zero epitope labels · jumps ~59 Å from decoy lock (DockQ 0.009) to Medium CAPRI (0.541)",
        callouts=[
            ((0.33, 0.50), (0.18, 0.86), "Unsteered Nb84\n(decoy, DockQ 0.009)", C_SLATE, "center"),
            ((0.50, 0.57), (0.50, 0.87), "KRas G12V + GDP\n(intact, 1.0 Å)", C_ICE, "center"),
            ((0.64, 0.57), (0.82, 0.86), "Blind steered Nb84\n(Medium DockQ 0.541)", C_TEAL, "center"),
            ((0.64, 0.44), (0.78, 0.14), "Crystal 8BE3 Nb84\n(Switch-I epitope)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TEAL, "Blind steered Nb84"),
            (C_PURPLE, "Crystal Nb84"),
            (C_SLATE, "Unsteered decoy"),
            (C_ICE, "KRas G12V + GDP"),
        ],
        curved_arrow=((0.34, 0.36), (0.62, 0.36), 0.26, C_TEAL),
        arrow_label=(0.48, 0.24, "~59 Å blind rescue"),
    )

    # Panel c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026)
    style_card(
        ax_c,
        os.path.join(RAW, "panel_s9_36jm.png"),
        letter="c",
        title="KRAS Q61H + CypA + A1AOL (36JM, Nov 2026 — Molecular Glue)",
        subtitle="Gentle interface steering unlocks High CAPRI ternary complex (DockQ 0.815, 1.24 Å, 0% clash)",
        callouts=[
            ((0.30, 0.56), (0.20, 0.87), "Cyclophilin A (CypA)", C_TEAL, "center"),
            ((0.72, 0.54), (0.80, 0.87), "KRAS Q61H + GNP", C_ICE, "center"),
            ((0.46, 0.50), (0.23, 0.14), "Steered glue A1AOL\n(1.24 Å, DockQ 0.815)", C_TERRA, "center"),
            ((0.48, 0.48), (0.79, 0.14), "Crystal pose (36JM)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered A1AOL"),
            (C_PURPLE, "Crystal 36JM"),
            (C_ICE, "KRAS Q61H"),
            (C_TEAL, "CypA partner"),
        ],
    )

    # Panel d: Arf1-Sec7-GDP + Brefeldin A (1S9D)
    style_card(
        ax_d,
        os.path.join(RAW, "panel_s9_1s9d.png"),
        letter="d",
        title="Arf1–Sec7–GDP + Brefeldin A (1S9D) — Interfacial Wedge",
        subtitle="Cuts interfacial clashes 63% → 37% and sharpens Brefeldin A wedge (0.78 Å, DockQ 0.754)",
        callouts=[
            ((0.31, 0.56), (0.20, 0.87), "Sec7 domain", C_TEAL, "center"),
            ((0.67, 0.58), (0.81, 0.87), "Arf1 + native GDP", C_ICE, "center"),
            ((0.54, 0.44), (0.23, 0.14), "Steered Brefeldin A\n(0.78 Å, 0 clashes)", C_TERRA, "center"),
            ((0.54, 0.42), (0.79, 0.14), "Crystal pose (1S9D)", C_PURPLE, "center"),
        ],
        legend_items=[
            (C_TERRA, "Steered AFB"),
            (C_PURPLE, "Crystal 1S9D"),
            (C_ICE, "Arf1 + GDP"),
            (C_TEAL, "Sec7 domain"),
        ],
    )

    out_path = os.path.join(OUT, "fig_pymol_stage9_switches_ab.png")
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("WROTE", out_path)


def main():
    compose_fig7()
    compose_fig8()


if __name__ == "__main__":
    main()
