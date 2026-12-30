# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render ray-traced PyMOL 3D panels for Stage 9 (Figures 7 & 8):
Figure 7 (Direct Affinity Competition & Dual-Ligand Stacking):
  a: HSP90a (6LTI / 1BYQ) — 1.7 nM Luminespib (2GJ) vs 20 uM ADP
  b: DHFR (1U72 / 2W3M) — Reversible 5 pM MTX vs 40 nM FOL (180-deg flip)
  c: ABL1 (5MO4) — Two drugs in two pockets (Nilotinib ATP + Asciminib myristoyl)
  d: PPARg (3K8S) — Cooperative 2x T2384 stacking in one Y-shaped pocket

Figure 8 (2026 State Switch, Antibody-Antigen Rescue, Molecular Glue & Wedge):
  a: EGFR (36JV, Dec 2026) — aC-in (9PMZ) -> aC-out switch + A1DJT
  b: KRas G12V + Nanobody 84 (8BE3) — 100% blind Ab-Ag rescue (DockQ 0.541)
  c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue (DockQ 0.815)
  d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial uncompetitive wedge (0.78 A)
"""

import os
import sys

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(REPO, ".."))
S9 = os.path.join(ROOT, "altpose_bench", "ligand_steering", "stage9_drugmech")
RUNS = os.path.join(S9, "runs")
GT = os.path.join(S9, "gt")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

COLORS = {
    "ice_cartoon": [0.69, 0.78, 0.87],      # translucent ice-blue scaffold
    "slate_closed": [0.46, 0.54, 0.64],     # slate unsteered / closed baseline
    "teal_open": [0.15, 0.55, 0.52],        # rich teal opened helix / Nb84 / partner
    "soft_teal": [0.32, 0.68, 0.65],        # soft teal partner protein (CypA, Sec7)
    "mint_cav": [0.48, 0.84, 0.78],         # translucent mint-teal pocket cavity
    "terra_steer": [0.85, 0.42, 0.22],      # terracotta-orange steered ligand
    "purple_cryst": [0.545, 0.243, 0.659],  # royal purple (#8B3EA8) crystal pose
    "cofactor_gray": [0.62, 0.69, 0.77],    # muted blue-gray for native cofactors (NADPH, GDP, GNP)
}


def setup_scene():
    cmd.reinitialize()
    for name, rgb in COLORS.items():
        cmd.set_color(name, rgb)
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.08)
    cmd.set("ray_trace_color", "0x556070")
    cmd.set("ambient", 0.48)
    cmd.set("direct", 0.52)
    cmd.set("spec_reflect", 0.12)
    cmd.set("spec_power", 40)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("cartoon_oval_length", 1.25)
    cmd.set("cartoon_oval_width", 0.26)
    cmd.set("stick_radius", 0.20)
    cmd.set("stick_h_scale", 0.6)
    cmd.set("valence", 1)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)


def load_checked(path, name):
    if not os.path.exists(path):
        print(f"ERROR: missing file {path}", flush=True)
        cmd.quit()
        sys.exit(1)
    cmd.load(path, name)
    n = cmd.count_atoms(name)
    if n == 0:
        print(f"ERROR: 0 atoms loaded for {name} from {path}", flush=True)
        cmd.quit()
        sys.exit(1)
    if cmd.count_atoms(f"{name} and name CA") == n:
        cmd.set("cartoon_trace_atoms", 1, name)
    cmd.remove(f"{name} and hydro")
    cmd.remove(f"{name} and resn HOH")
    return n


def color_sticks_cpk(sel, carbon_color):
    cmd.color(carbon_color, f"({sel}) and elem C")
    cmd.color("0x3050F8", f"({sel}) and elem N")
    cmd.color("0xE03030", f"({sel}) and elem O")
    cmd.color("0xE6B800", f"({sel}) and elem S")
    cmd.color("0x22A845", f"({sel}) and elem Cl")
    cmd.color("0x45C4B0", f"({sel}) and elem F")
    cmd.color("0xFF8000", f"({sel}) and elem P")


def com_dist(sel1, sel2):
    c1 = cmd.centerofmass(sel1)
    c2 = cmd.centerofmass(sel2)
    return sum((a - b) ** 2 for a, b in zip(c1, c2)) ** 0.5


def save_panel(stem, width=1500, height=1150):
    out_png = os.path.join(OUT_RAW, f"{stem}.png")
    out_pse = os.path.join(OUT_PSE, f"{stem}.pse")
    cmd.png(out_png, width=width, height=height, dpi=300, ray=1)
    cmd.save(out_pse)
    print(f"OK {stem} -> {out_png}", flush=True)


# =============================================================================
# FIGURE 7: Direct Affinity Competition & Dual-Ligand Stacking
# =============================================================================

def render_hsp90():
    """Fig 7a: HSP90a — 1.7 nM Luminespib (2GJ) vs 20 uM ADP (6LTI / 1BYQ)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "hsp90_6lti_1byq_adp_2gj/w3_2GJ_wins_steerADP_b80/hsp90_6lti_1byq_adp_2gj_seed52_sample2.cif")
    base_cif = os.path.join(RUNS, "hsp90_6lti_1byq_adp_2gj/arm0_unsteered/hsp90_6lti_1byq_adp_2gj_seed55_sample4.cif")
    cryst_2gj = os.path.join(GT, "6LTI.cif")

    load_checked(steer_cif, "steer")
    load_checked(base_cif, "base")
    load_checked(cryst_2gj, "cryst")

    r_b = cmd.align("base and chain A and name CA", "steer and chain A and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[HSP90] align: base={r_b[0]:.2f} A, cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent cartoon
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.56, "steer and chain A")

    # Mint-teal ATP/drug pocket cavity around steered 2GJ
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn 2GJ around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Unsteered ADP hijacking the pocket (soft translucent teal-slate sticks)
    cmd.select("base_adp", "base and resn ADP")
    cmd.show("sticks", "base_adp")
    cmd.set("stick_radius", 0.17, "base_adp")
    cmd.set("stick_transparency", 0.35, "base_adp")
    color_sticks_cpk("base_adp", "teal_open")

    # Unsteered 2GJ ejected outside the pocket (bold slate sticks)
    cmd.select("base_2gj", "base and resn 2GJ")
    cmd.show("sticks", "base_2gj")
    cmd.set("stick_radius", 0.25, "base_2gj")
    color_sticks_cpk("base_2gj", "slate_closed")

    # Steered 2GJ snapped right into the pocket (terracotta bold sticks)
    cmd.select("steer_2gj", "steer and resn 2GJ")
    cmd.show("sticks", "steer_2gj")
    cmd.set("stick_radius", 0.28, "steer_2gj")
    color_sticks_cpk("steer_2gj", "terra_steer")

    # Crystal 6LTI 2GJ (royal purple)
    cmd.select("cryst_2gj", "cryst and resn 2GJ")
    cmd.show("sticks", "cryst_2gj")
    cmd.set("stick_radius", 0.19, "cryst_2gj")
    cmd.color("purple_cryst", "cryst_2gj")

    print(f"[HSP90] COM(steer_2gj-cryst_2gj)={com_dist('steer_2gj','cryst_2gj'):.2f} A, COM(steer_2gj-base_2gj)={com_dist('steer_2gj','base_2gj'):.2f} A", flush=True)

    cmd.orient("steer_2gj or base_2gj or base_adp")
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom("steer_2gj or base_2gj or base_adp", buffer=5.2)
    cmd.clip("slab", 65)
    save_panel("panel_s9_hsp90")


def render_dhfr():
    """Fig 7b: DHFR — Reversible 30/30 toggle between MTX (1U72) and 180-deg flipped FOL (2W3M)."""
    setup_scene()
    mtx_cif = os.path.join(RUNS, "dhfr_1u72_2w3m_fol_mtx/w3_MTX_wins_steerFOL_b80/dhfr_1u72_2w3m_fol_mtx_seed53_sample2.cif")
    fol_cif = os.path.join(RUNS, "dhfr_1u72_2w3m_fol_mtx/w3_FOL_wins_steerMTX_b80/dhfr_1u72_2w3m_fol_mtx_seed52_sample2.cif")
    cryst_mtx = os.path.join(GT, "1U72.cif")
    cryst_fol = os.path.join(GT, "2W3M.cif")

    load_checked(mtx_cif, "run_mtx")
    load_checked(fol_cif, "run_fol")
    load_checked(cryst_mtx, "c_mtx")
    load_checked(cryst_fol, "c_fol")

    r_f = cmd.align("run_fol and chain A and name CA", "run_mtx and chain A and name CA")
    r_cm = cmd.align("c_mtx and chain A and polymer and name CA", "run_mtx and chain A and name CA")
    r_cf = cmd.align("c_fol and chain A and polymer and name CA", "run_mtx and chain A and name CA")
    print(f"[DHFR] align: run_fol={r_f[0]:.2f} A, 1U72={r_cm[0]:.2f} A, 2W3M={r_cf[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent DHFR cartoon
    cmd.show("cartoon", "run_mtx and chain A")
    cmd.color("ice_cartoon", "run_mtx and chain A")
    cmd.set("cartoon_transparency", 0.62, "run_mtx and chain A")

    # Mint-teal cleft cavity around MTX/FOL
    cmd.create("pock_cav", "run_mtx and chain A and (byres (run_mtx and resn MTX around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.76, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Native NADPH cofactor untouched in background (muted blue-gray sticks)
    cmd.select("cof_ndp", "run_mtx and resn NDP")
    cmd.show("sticks", "cof_ndp")
    cmd.set("stick_radius", 0.16, "cof_ndp")
    cmd.set("stick_transparency", 0.25, "cof_ndp")
    color_sticks_cpk("cof_ndp", "cofactor_gray")

    # Steered MTX (terracotta-orange)
    cmd.select("lig_mtx", "run_mtx and resn MTX")
    cmd.show("sticks", "lig_mtx")
    cmd.set("stick_radius", 0.26, "lig_mtx")
    color_sticks_cpk("lig_mtx", "terra_steer")

    # Steered FOL (rich teal — 180-deg flipped pteridine ring!)
    cmd.select("lig_fol", "run_fol and resn FOL")
    cmd.show("sticks", "lig_fol")
    cmd.set("stick_radius", 0.26, "lig_fol")
    color_sticks_cpk("lig_fol", "teal_open")

    # Crystal MTX (1U72) and Crystal FOL (2W3M chain A) in royal purple
    cmd.select("cryst_mtx", "c_mtx and resn MTX")
    cmd.show("sticks", "cryst_mtx")
    cmd.set("stick_radius", 0.17, "cryst_mtx")
    cmd.color("purple_cryst", "cryst_mtx")

    cmd.select("cryst_fol", "c_fol and chain A and resn FOL")
    cmd.show("sticks", "cryst_fol")
    cmd.set("stick_radius", 0.17, "cryst_fol")
    cmd.color("purple_cryst", "cryst_fol")

    print(f"[DHFR] COM(mtx-c_mtx)={com_dist('lig_mtx','cryst_mtx'):.2f} A, COM(fol-c_fol)={com_dist('lig_fol','cryst_fol'):.2f} A", flush=True)

    cmd.orient("lig_mtx or lig_fol or cof_ndp")
    cmd.turn("y", -20)
    cmd.turn("x", 18)
    cmd.zoom("lig_mtx or lig_fol or cof_ndp", buffer=3.8)
    cmd.clip("slab", 55)
    save_panel("panel_s9_dhfr")


def render_abl1():
    """Fig 7c: ABL1 (5MO4) — Two drugs in two pockets ~28 A apart (Nilotinib ATP + Asciminib myristoyl)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "abl1_5mo4_nil_asc/arm1_true_steerAY7_b145/abl1_5mo4_nil_asc_seed52_sample1.cif")
    cryst_cif = os.path.join(GT, "5MO4.cif")

    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[ABL1 5MO4] align cryst={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Full kinase scale: translucent ice-blue cartoon (hide disordered terminal tails if any)
    cmd.show("cartoon", "steer and chain A and resi 44-492")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.50, "steer and chain A")

    # Subtle mint-teal pocket surfaces around BOTH pockets
    cmd.create("pock_atp", "steer and chain A and (byres (steer and resn NIL around 4.5))")
    cmd.hide("everything", "pock_atp")
    cmd.show("surface", "pock_atp")
    cmd.color("mint_cav", "pock_atp")
    cmd.set("transparency", 0.68, "pock_atp")

    cmd.create("pock_myr", "steer and chain A and (byres (steer and resn AY7 around 4.5))")
    cmd.hide("everything", "pock_myr")
    cmd.show("surface", "pock_myr")
    cmd.color("mint_cav", "pock_myr")
    cmd.set("transparency", 0.68, "pock_myr")

    # ATP-site Nilotinib (NIL): teal bold sticks + subtle spheres
    cmd.select("steer_nil", "steer and resn NIL")
    cmd.show("sticks", "steer_nil")
    cmd.set("stick_radius", 0.34, "steer_nil")
    cmd.show("spheres", "steer_nil")
    cmd.set("sphere_scale", 0.26, "steer_nil")
    color_sticks_cpk("steer_nil", "teal_open")

    # Myristoyl-site Asciminib (AY7): terracotta bold sticks + subtle spheres
    cmd.select("steer_ay7", "steer and resn AY7")
    cmd.show("sticks", "steer_ay7")
    cmd.set("stick_radius", 0.34, "steer_ay7")
    cmd.show("spheres", "steer_ay7")
    cmd.set("sphere_scale", 0.26, "steer_ay7")
    color_sticks_cpk("steer_ay7", "terra_steer")

    # Crystal NIL & AY7 (royal purple bold sticks)
    cmd.select("cryst_nil", "cryst and resn NIL")
    cmd.show("sticks", "cryst_nil")
    cmd.set("stick_radius", 0.24, "cryst_nil")
    cmd.color("purple_cryst", "cryst_nil")

    cmd.select("cryst_ay7", "cryst and resn AY7")
    cmd.show("sticks", "cryst_ay7")
    cmd.set("stick_radius", 0.24, "cryst_ay7")
    cmd.color("purple_cryst", "cryst_ay7")

    # Dashed line connecting the two pockets (~28 A)
    c1 = cmd.centerofmass("steer_nil")
    c2 = cmd.centerofmass("steer_ay7")
    cmd.pseudoatom("pa_nil", pos=c1)
    cmd.pseudoatom("pa_ay7", pos=c2)
    cmd.distance("d_pockets", "pa_nil", "pa_ay7")
    cmd.hide("labels", "d_pockets")
    cmd.color("slate_closed", "d_pockets")
    cmd.set("dash_radius", 0.14, "d_pockets")
    cmd.set("dash_gap", 0.45, "d_pockets")

    print(
        f"[ABL1 5MO4] COM(NIL-cryst)={com_dist('steer_nil','cryst_nil'):.2f} A, "
        f"COM(AY7-cryst)={com_dist('steer_ay7','cryst_ay7'):.2f} A, "
        f"pocket_sep={com_dist('steer_nil','steer_ay7'):.2f} A",
        flush=True,
    )

    cmd.orient("steer and chain A and resi 44-492")
    cmd.turn("y", 20)
    cmd.turn("x", -10)
    cmd.zoom("steer and chain A and resi 44-492", buffer=2.5)
    save_panel("panel_s9_abl1")


def render_pparg():
    """Fig 7d: PPARg (3K8S) + 2x T2384 (Z27) — Cooperative dual-ligand stacking in ONE pocket."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "pparg_3k8s_2x_t2384/w3_C_exclA_R8_b80/pparg_3k8s_2x_t2384_seed51_sample0.cif")
    cryst_cif = os.path.join(GT, "3K8S.cif")

    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Crystal 3K8S Chain B has both Z27 copies (resi 1 and 2)
    r_c = cmd.align("cryst and chain B and polymer and name CA", "steer and chain A and name CA")
    print(f"[PPARg 3K8S] align cryst chain B={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Ice-blue translucent PPARg LBD cartoon
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.58, "steer and chain A")

    # Mint-teal Y-shaped pocket cavity around BOTH Z27 copies
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn Z27 around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.74, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Copy 1 (chain B) in teal, Copy 2 (chain C) in terracotta
    # Determine which chain is closer to crystal Z27 resi 1 (siteA) vs resi 2 (siteB_omega)
    d_b1 = com_dist("steer and chain B", "cryst and chain B and resn Z27 and resi 1")
    d_b2 = com_dist("steer and chain B", "cryst and chain B and resn Z27 and resi 2")
    if d_b1 < d_b2:
        ch_a, ch_b = "B", "C"
    else:
        ch_a, ch_b = "C", "B"
    print(f"[PPARg 3K8S] siteA=chain {ch_a}, siteB_omega=chain {ch_b}", flush=True)

    cmd.select("lig_siteA", f"steer and chain {ch_a}")
    cmd.show("sticks", "lig_siteA")
    cmd.set("stick_radius", 0.26, "lig_siteA")
    color_sticks_cpk("lig_siteA", "teal_open")

    cmd.select("lig_siteB", f"steer and chain {ch_b}")
    cmd.show("sticks", "lig_siteB")
    cmd.set("stick_radius", 0.28, "lig_siteB")
    color_sticks_cpk("lig_siteB", "terra_steer")

    # Both Crystal 3K8S Chain B Z27 copies in royal purple
    cmd.select("cryst_z27", "cryst and chain B and resn Z27")
    cmd.show("sticks", "cryst_z27")
    cmd.set("stick_radius", 0.18, "cryst_z27")
    cmd.color("purple_cryst", "cryst_z27")

    print(
        f"[PPARg 3K8S] COM(siteA-c1)={com_dist('lig_siteA','cryst and chain B and resn Z27 and resi 1'):.2f} A, "
        f"COM(siteB-c2)={com_dist('lig_siteB','cryst and chain B and resn Z27 and resi 2'):.2f} A",
        flush=True,
    )

    cmd.orient("lig_siteA or lig_siteB")
    cmd.turn("y", -25)
    cmd.turn("x", 15)
    cmd.zoom("lig_siteA or lig_siteB", buffer=5.0)
    cmd.clip("slab", 60)
    save_panel("panel_s9_pparg")


# =============================================================================
# FIGURE 8: 2026 State Switch, Antibody-Antigen Rescue, Molecular Glue & Wedge
# =============================================================================

def render_egfr():
    """Fig 8a: EGFR (36JV, Dec 2026) — aC-in (9PMZ) -> aC-out switch + A1DJT."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "egfr_36jv_a1djt_acout/w4_surg_aC_ppT30_plNat_b50/egfr_36jv_a1djt_acout_seed51_sample3.cif")
    cryst_out = os.path.join(GT, "36JV.cif")
    cryst_in = os.path.join(GT, "9PMZ.cif")

    load_checked(steer_cif, "steer")
    load_checked(cryst_out, "c_out")
    load_checked(cryst_in, "c_in")

    # Align kinase core excluding aC-helix (753-768 in auth numbering -> 56-75 in 1-based pred)
    r_co = cmd.align("c_out and chain A and polymer and not resi 753-768 and name CA", "steer and chain A and not resi 56-75 and name CA")
    r_ci = cmd.align("c_in and chain A and polymer and not resi 753-768 and name CA", "steer and chain A and not resi 56-75 and name CA")
    print(f"[EGFR 36JV] core align: 36JV={r_co[0]:.2f} A, 9PMZ={r_ci[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Translucent ice-blue EGFR kinase scaffold (hide disordered N/C tails)
    cmd.show("cartoon", "steer and chain A and resi 12-310")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.62, "steer and chain A")

    # Swung aC-out helix (steer resi 57-73) in rich opaque teal
    cmd.select("ac_out", "steer and chain A and resi 57-73")
    cmd.color("teal_open", "ac_out")
    cmd.set("cartoon_transparency", 0.04, "ac_out")

    # Closed aC-in helix (9PMZ chain A resi 753-769) in slate
    cmd.select("ac_in", "c_in and chain A and resi 753-769")
    cmd.show("cartoon", "ac_in")
    cmd.color("slate_closed", "ac_in")
    cmd.set("cartoon_transparency", 0.12, "ac_in")

    # Mint-teal back-pocket cavity around A1DJT
    cmd.create("pock_cav", "steer and chain A and (byres (steer and resn A1DJT around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")

    # Steered A1DJT (terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn A1DJT")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.27, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 36JV A1DJT (chain A, royal purple)
    cmd.select("lig_cryst", "c_out and chain A and resn A1DJT")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.19, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(
        f"[EGFR 36JV] COM(A1DJT-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A, "
        f"aC-helix COM shift={com_dist('ac_out','ac_in'):.2f} A",
        flush=True,
    )

    cmd.orient("ac_out or ac_in or lig_steer")
    cmd.turn("y", -30)
    cmd.turn("x", 15)
    cmd.zoom("ac_out or ac_in or lig_steer", buffer=5.5)
    cmd.clip("slab", 62)
    save_panel("panel_s9_egfr")


def render_kras_nb84():
    """Fig 8b: KRas G12V + Nanobody 84 (8BE3) — 100% blind Ab-Ag rescue (DockQ 0.541)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "ab_8be3_kras_nb84/w3_blind_ppT25_b80/ab_8be3_kras_nb84_seed54_sample0.cif")
    base_cif = os.path.join(RUNS, "ab_8be3_kras_nb84/arm0_unsteered/ab_8be3_kras_nb84_seed55_sample3.cif")
    cryst_cif = os.path.join(GT, "8BE3.cif")

    load_checked(steer_cif, "steer")
    load_checked(base_cif, "base")
    load_checked(cryst_cif, "cryst")

    # Align unsteered and crystal strictly on KRas antigen (chain B in pred, chain A in 8BE3)
    # In 8BE3: chain A (KRas) pairs with chain A00A (Nb84); chain R (KRas) pairs with AA0A (Nb84)
    r_b = cmd.align("base and chain B and name CA", "steer and chain B and name CA")
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain B and name CA")
    print(f"[8BE3] KRas align: base={r_b[0]:.2f} A, cryst(A)={r_c[0]:.2f} A", flush=True)

    # Check which Nb84 chain in 8BE3 is closest to chain A (KRas)
    d_a00a = com_dist("cryst and chain A00A", "steer and chain A")
    d_aa0a = com_dist("cryst and chain AA0A", "steer and chain A")
    nb_ch = "A00A" if d_a00a < d_aa0a else "AA0A"
    print(f"[8BE3] cryst Nb84 chain={nb_ch} (d_A00A={d_a00a:.2f} A, d_AA0A={d_aa0a:.2f} A)", flush=True)

    cmd.hide("everything")

    # KRas antigen (steer chain B, structured core resi 1-166) in ice-blue
    cmd.show("cartoon", "steer and chain B and resi 1-166")
    cmd.color("ice_cartoon", "steer and chain B")
    cmd.set("cartoon_transparency", 0.32, "steer and chain B")

    # Native GDP in KRas (bold sticks)
    cmd.select("kras_gdp", "steer and resn GDP")
    cmd.show("sticks", "kras_gdp")
    cmd.set("stick_radius", 0.24, "kras_gdp")
    color_sticks_cpk("kras_gdp", "terra_steer")

    # Unsteered Nb84 stuck ~60 A away on wrong decoy face (slate cartoon, structured core 1-112)
    cmd.show("cartoon", "base and chain A and resi 1-112")
    cmd.color("slate_closed", "base and chain A")
    cmd.set("cartoon_transparency", 0.20, "base and chain A")

    # 100% Blind steered Nb84 at Switch-I epitope (rich teal cartoon, structured core 1-112)
    cmd.show("cartoon", "steer and chain A and resi 1-112")
    cmd.color("teal_open", "steer and chain A")
    cmd.set("cartoon_transparency", 0.08, "steer and chain A")

    # Crystal 8BE3 Nb84 (translucent royal-purple cartoon)
    cmd.show("cartoon", f"cryst and chain {nb_ch} and resi 1-112")
    cmd.color("purple_cryst", f"cryst and chain {nb_ch}")
    cmd.set("cartoon_transparency", 0.40, f"cryst and chain {nb_ch}")

    print(
        f"[8BE3] COM(steer_Nb-cryst_Nb)={com_dist('steer and chain A and resi 1-112', f'cryst and chain {nb_ch} and resi 1-112'):.2f} A, "
        f"COM(steer_Nb-base_Nb)={com_dist('steer and chain A and resi 1-112', 'base and chain A and resi 1-112'):.2f} A",
        flush=True,
    )

    core_sel = "(steer and chain B and resi 1-166) or (steer and chain A and resi 1-112) or (base and chain A and resi 1-112)"
    cmd.orient(core_sel)
    cmd.turn("y", 12)
    cmd.turn("x", -10)
    cmd.zoom(core_sel, buffer=2.4)
    save_panel("panel_s9_8be3")


def render_kras_36jm():
    """Fig 8c: KRAS Q61H + CypA + A1AOL (36JM, Nov 2026) — Neomorphic molecular glue (DockQ 0.815)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "kras_cypa_36jm_a1aol/w3_gentle_ppT135_plT13_b80/kras_cypa_36jm_a1aol_seed51_sample4.cif")
    cryst_cif = os.path.join(GT, "36JM.cif")

    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align crystal KRAS (chain A) onto steer KRAS (chain A), then pick the matching crystal A1AOL copy
    r_c = cmd.align("cryst and chain A and polymer and name CA", "steer and chain A and name CA")
    print(f"[36JM] KRAS align={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # KRAS Q61H (ice-blue cartoon)
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.45, "steer and chain A")

    # CypA (soft teal cartoon)
    cmd.show("cartoon", "steer and chain B")
    cmd.color("soft_teal", "steer and chain B")
    cmd.set("cartoon_transparency", 0.40, "steer and chain B")

    # Native GNP cofactor in KRAS (muted blue-gray sticks)
    cmd.select("kras_gnp", "steer and resn GNP")
    cmd.show("sticks", "kras_gnp")
    cmd.set("stick_radius", 0.18, "kras_gnp")
    color_sticks_cpk("kras_gnp", "cofactor_gray")

    # Mint-teal interfacial glue pocket surface
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn A1AOL around 4.2))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")

    # Steered molecular glue A1AOL (terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn A1AOL")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.28, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 36JM A1AOL (pick the exact crystal copy matching steered A1AOL, royal purple)
    d_c = com_dist("cryst and chain C and resn A1AOL", "lig_steer")
    d_d = com_dist("cryst and chain D and resn A1AOL", "lig_steer")
    glue_ch = "C" if d_c < d_d else "D"
    print(f"[36JM] cryst A1AOL chain={glue_ch} (d_C={d_c:.2f} A, d_D={d_d:.2f} A)", flush=True)
    cmd.select("lig_cryst", f"cryst and chain {glue_ch} and resn A1AOL")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.20, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(f"[36JM] COM(A1AOL-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A", flush=True)

    cmd.orient("steer and (chain A or chain B)")
    cmd.turn("y", -18)
    cmd.turn("x", 15)
    cmd.zoom("steer and (chain A or chain B)", buffer=2.2)
    save_panel("panel_s9_36jm")


def render_arf1_1s9d():
    """Fig 8d: Arf1-Sec7-GDP + Brefeldin A (1S9D) — Interfacial uncompetitive wedge (0.78 A)."""
    setup_scene()
    steer_cif = os.path.join(RUNS, "arf1_sec7_1s9d_bfa/w3_gentle_ppT15_plT14_b80/arf1_sec7_1s9d_bfa_seed52_sample0.cif")
    cryst_cif = os.path.join(GT, "1S9D.cif")

    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align crystal Arf1 (chain A) + Sec7 (chain E) onto steer (A=Arf1, B=Sec7)
    r_c = cmd.align("cryst and (chain A or chain E) and polymer and name CA", "steer and (chain A or chain B) and name CA")
    print(f"[1S9D] complex align={r_c[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Arf1 (ice-blue cartoon)
    cmd.show("cartoon", "steer and chain A")
    cmd.color("ice_cartoon", "steer and chain A")
    cmd.set("cartoon_transparency", 0.48, "steer and chain A")

    # Sec7 (soft teal cartoon)
    cmd.show("cartoon", "steer and chain B")
    cmd.color("soft_teal", "steer and chain B")
    cmd.set("cartoon_transparency", 0.42, "steer and chain B")

    # Native GDP in Arf1 (muted blue-gray sticks)
    cmd.select("arf_gdp", "steer and resn GDP")
    cmd.show("sticks", "arf_gdp")
    cmd.set("stick_radius", 0.20, "arf_gdp")
    color_sticks_cpk("arf_gdp", "cofactor_gray")

    # Mint-teal interfacial wedge pocket
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn AFB around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")

    # Steered Brefeldin A (AFB, terracotta bold sticks)
    cmd.select("lig_steer", "steer and resn AFB")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.30, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 1S9D AFB (royal purple)
    cmd.select("lig_cryst", "cryst and resn AFB")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.21, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    print(f"[1S9D] COM(AFB-cryst)={com_dist('lig_steer','lig_cryst'):.2f} A", flush=True)

    cmd.orient("steer and (chain A or chain B)")
    cmd.turn("y", 18)
    cmd.turn("x", -12)
    cmd.zoom("steer and (chain A or chain B)", buffer=2.2)
    save_panel("panel_s9_1s9d")


def main():
    funcs = {
        "hsp90": render_hsp90,
        "dhfr": render_dhfr,
        "abl1": render_abl1,
        "pparg": render_pparg,
        "egfr": render_egfr,
        "8be3": render_kras_nb84,
        "36jm": render_kras_36jm,
        "1s9d": render_arf1_1s9d,
    }
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(funcs.keys())
    for t in targets:
        funcs[t]()
    cmd.quit()


if __name__ == "__main__":
    main()
