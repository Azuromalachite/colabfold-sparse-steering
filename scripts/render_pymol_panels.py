# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render publication-style ray-traced PyMOL 3D cartoon + stick panels
matching the clean Nature/Science reference aesthetic (translucent slate-blue
scaffold cartoon, teal key/opened residues, terracotta-orange steered ligands,
steel-blue baseline/crystal ligands, pure white background, soft ambient shading).
"""

import glob
import os
import sys

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import pymol  # pytype: disable=import-error

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # pytype: disable=import-error

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(REPO, ".."))
SHOW = os.path.join(REPO, "steering", "showcase_structures")
GT_LIG = os.path.join(ROOT, "altpose_bench", "ligand_steering", "ground_truth")
GT_ALT = os.path.join(ROOT, "altpose_bench", "ground_truth")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

# Exact palette matching the uploaded Nature/Science reference (panels c & d)
COLORS = {
    "ice_cartoon": [0.69, 0.78, 0.87],      # soft translucent slate-blue scaffold
    "slate_closed": [0.52, 0.59, 0.68],     # closed/baseline cartoon & conserved sticks
    "teal_open": [0.18, 0.55, 0.52],        # opened helix / key pocket residues / R2
    "terra_steer": [0.85, 0.42, 0.22],      # terracotta-orange steered ligand
    "steel_base": [0.30, 0.48, 0.68],       # steel-blue baseline / crystal reference
    "gold_cryst": [0.86, 0.68, 0.22],       # warm gold crystal overlay accent
    "dash_dark": [0.20, 0.24, 0.30],        # dark charcoal measurement dashes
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


def render_1pzo():
    """Panel A: TEM-1 beta-lactamase + CBT (1PZO) — closed-core cryptic H11-H12 opening."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage2_localize/tem1_cbt_1pzo/unsteered/tem1_cbt_1pzo_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "1pzo_cryptic_opened_diff150.cif")
    cryst_cif = os.path.join(GT_LIG, "1PZO.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align on conserved core (excluding H11-H12 res 215-263)
    cmd.align("base and polymer and name CA and resi 25-210", "steer and polymer and name CA and resi 25-210")
    cmd.align("cryst and chain A and polymer and name CA and resi 25-210", "steer and polymer and name CA and resi 25-210")

    cmd.hide("everything")
    # Background scaffold cartoon (steered core translucent ice-blue)
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.58, "steer and polymer")

    # Highlight H11-H12 opened helices (steered = rich teal opaque) vs closed apo (base = slate gray)
    cmd.color("teal_open", "steer and polymer and resi 215-263")
    cmd.set("cartoon_transparency", 0.08, "steer and polymer and resi 215-263")

    cmd.show("cartoon", "base and polymer and resi 215-263")
    cmd.color("slate_closed", "base and polymer and resi 215-263")
    cmd.set("cartoon_transparency", 0.35, "base and polymer and resi 215-263")

    # Key cryptic pocket lining sidechains on steered structure (teal sticks)
    cmd.select("pock_res", "steer and polymer and (byres (steer and resn CBT around 4.2)) and not name C+O+N")
    cmd.show("sticks", "pock_res")
    cmd.set("stick_radius", 0.14, "pock_res")
    color_sticks_cpk("pock_res", "teal_open")

    # Steered CBT (terracotta-orange bold sticks)
    cmd.select("lig_steer", "steer and resn CBT")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.24, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal 1PZO CBT reference (thin steel-blue sticks overlaid right on steered CBT!)
    cmd.select("lig_cryst", "cryst and chain A and resn CBT and (byres (cryst and chain A and resn CBT within 5 of lig_steer))")
    if cmd.count_atoms("lig_cryst") == 0:
        cmd.select("lig_cryst", "cryst and resn CBT")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.15, "lig_cryst")
    color_sticks_cpk("lig_cryst", "steel_base")

    # Unsteered baseline CBT (slate-gray sticks stuck outside!)
    cmd.select("lig_base", "base and resn CBT")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.19, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Zoom cleanly onto H11-H12 cryptic core + both ligands
    cmd.orient("lig_steer or (steer and resi 215-263)")
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom("lig_steer or lig_base or (steer and resi 215-263)", buffer=3.5)

    cmd.png(os.path.join(OUT_RAW, "panel_1pzo.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_1pzo.pse"))
    print("OK panel_1pzo", flush=True)


def render_2bxe():
    """Panel B: HSA + Diflunisal (2BXE) — Mode 1-Auto walking all 3 crystal pockets."""
    setup_scene()
    r1 = os.path.join(SHOW, "2bxe_r1_sudlow2.cif")
    r2 = os.path.join(SHOW, "2bxe_r2_sudlow1.cif")
    r3 = os.path.join(SHOW, "2bxe_r3_fa6.cif")

    load_checked(r1, "r1")
    load_checked(r2, "r2")
    load_checked(r3, "r3")

    cmd.align("r2 and polymer and name CA", "r1 and polymer and name CA")
    cmd.align("r3 and polymer and name CA", "r1 and polymer and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "r1 and polymer")
    cmd.color("ice_cartoon", "r1 and polymer")
    cmd.set("cartoon_transparency", 0.50, "r1 and polymer")

    # Highlight pocket sidechains around all 3 sites softly
    for obj, col in [("r1", "steel_base"), ("r2", "teal_open"), ("r3", "terra_steer")]:
        sel_lig = f"{obj} and resn 1FL"
        sel_pock = f"r1 and polymer and (byres ({sel_lig} around 4.0)) and not name C+O+N"
        cmd.show("sticks", sel_pock)
        cmd.set("stick_radius", 0.11, sel_pock)
        color_sticks_cpk(sel_pock, col)
        cmd.show("sticks", sel_lig)
        cmd.set("stick_radius", 0.34, sel_lig)
        color_sticks_cpk(sel_lig, col)
        # Also show subtle spheres on ligand heavy atoms so all 3 pockets POP at full-protein scale!
        cmd.show("spheres", sel_lig)
        cmd.set("sphere_scale", 0.42, sel_lig)

    cmd.orient("r1 and polymer")
    cmd.turn("z", -15)
    cmd.turn("y", 10)
    cmd.zoom("r1 and polymer", buffer=2.0)

    cmd.png(os.path.join(OUT_RAW, "panel_2bxe.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_2bxe.pse"))
    print("OK panel_2bxe", flush=True)


def render_2oty():
    """Panel C: T4 Lysozyme L99A + 1,2-DCB (2OTY) — Blind Mode 2 @ step 145 dipole flip."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage3_blind/t4l_dcb_2oty/baseline/t4l_dcb_2oty_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "2oty_blind_altC.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    cmd.align("base and polymer and name CA", "steer and polymer and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.56, "steer and polymer")

    # Cavity-lining residues (teal sticks, matching reference panels c & d!)
    cmd.select("cav", "steer and polymer and (byres (steer and resn YAN around 4.8)) and not name C+O+N")
    cmd.show("sticks", "cav")
    cmd.set("stick_radius", 0.15, "cav")
    color_sticks_cpk("cav", "teal_open")

    # Baseline altLoc A (steel-blue carbons, green Cl)
    cmd.select("lig_a", "base and resn YAN")
    cmd.show("sticks", "lig_a")
    cmd.set("stick_radius", 0.21, "lig_a")
    color_sticks_cpk("lig_a", "steel_base")

    # Blind Mode 2 @ step 145 flipped altLoc C (terracotta-orange carbons, bright green Cl!)
    cmd.select("lig_c", "steer and resn YAN")
    cmd.show("sticks", "lig_c")
    cmd.set("stick_radius", 0.25, "lig_c")
    color_sticks_cpk("lig_c", "terra_steer")
    # Highlight chlorine atoms with crisp small spheres so the 180-deg Cl dipole flip pops!
    cmd.show("spheres", "(lig_a or lig_c) and elem Cl")
    cmd.set("sphere_scale", 0.34, "(lig_a or lig_c) and elem Cl")

    cmd.orient("lig_c or cav")
    cmd.turn("x", 18)
    cmd.turn("y", -22)
    cmd.zoom("lig_c or lig_a", buffer=5.2)

    cmd.png(os.path.join(OUT_RAW, "panel_2oty.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_2oty.pse"))
    print("OK panel_2oty", flush=True)


def render_1vrt():
    """Panel D: HIV-1 RT + Nevirapine (1VRT) — Mode 3 coupled cryptic NNRTI pocket (0.54 A)."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage3_blind/hiv1_rt_nvp/baseline/hiv1_rt_nvp_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "1vrt_m3_nnrti.cif")
    cryst_cif = os.path.join(GT_LIG, "1VRT.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    # Align on p66 palm/NNRTI region around NVP
    cmd.align("base and chain A and name CA and resi 90-240", "steer and chain A and name CA and resi 90-240")
    cmd.align("cryst and chain A and name CA and resi 90-240", "steer and chain A and name CA and resi 90-240")

    cmd.hide("everything")
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.56, "steer and polymer")

    # Key NNRTI pocket lining residues (Tyr181, Tyr188, Trp229, Lys101, Val106, etc.)
    cmd.select("nnrti_res", "steer and polymer and (byres (steer and resn NVP around 4.3)) and not name C+O+N")
    cmd.show("sticks", "nnrti_res")
    cmd.set("stick_radius", 0.15, "nnrti_res")
    color_sticks_cpk("nnrti_res", "teal_open")

    # Steered Mode 3 NVP (terracotta-orange)
    cmd.select("lig_s", "steer and resn NVP")
    cmd.show("sticks", "lig_s")
    cmd.set("stick_radius", 0.24, "lig_s")
    color_sticks_cpk("lig_s", "terra_steer")

    # Crystal 1VRT NVP (steel-blue overlay — 0.54 A match!)
    cmd.select("lig_c", "cryst and resn NVP")
    cmd.show("sticks", "lig_c")
    cmd.set("stick_radius", 0.16, "lig_c")
    color_sticks_cpk("lig_c", "steel_base")

    # Baseline unsteered NVP (slate-gray)
    cmd.select("lig_b", "base and resn NVP")
    cmd.show("sticks", "lig_b")
    cmd.set("stick_radius", 0.18, "lig_b")
    color_sticks_cpk("lig_b", "slate_closed")

    cmd.orient("lig_s or nnrti_res")
    cmd.turn("y", 28)
    cmd.turn("x", -12)
    cmd.zoom("lig_s or lig_b or nnrti_res", buffer=3.5)

    cmd.png(os.path.join(OUT_RAW, "panel_1vrt.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_1vrt.pse"))
    print("OK panel_1vrt", flush=True)


def render_serca():
    """Bonus Panel: SERCA Ca2+-ATPase — E1 (open) vs Sparse-Steered E2 (closed, 3.32 A)."""
    setup_scene()
    e1_cif = os.path.join(GT_ALT, "1SU4.cif")
    e2_pred = os.path.join(SHOW, "serca_e2_c358_sparse.cif")
    e2_cryst = os.path.join(GT_ALT, "3B9B.cif")

    load_checked(e1_cif, "e1")
    load_checked(e2_pred, "e2_steer")
    load_checked(e2_cryst, "e2_cryst")

    # Align strictly on transmembrane (TM) helices (res 750-990) so the massive cytosolic A/N-domain swing pops!
    cmd.align("e1 and chain A and name CA and resi 750-980", "e2_steer and polymer and name CA and resi 750-980")
    cmd.align("e2_cryst and chain A and name CA and resi 750-980", "e2_steer and polymer and name CA and resi 750-980")

    cmd.hide("everything")
    # Transmembrane base (shared soft slate-gray) + E1 open cytosolic domains (translucent steel-blue)
    cmd.show("cartoon", "e1 and chain A and polymer")
    cmd.color("ice_cartoon", "e1 and chain A and polymer")
    cmd.set("cartoon_transparency", 0.58, "e1 and chain A and polymer")

    # Sparse-steered E2 prediction (rich teal transmembrane/P-domain + terracotta-orange swung A/N domains!)
    cmd.show("cartoon", "e2_steer and polymer")
    cmd.color("teal_open", "e2_steer and polymer")
    cmd.color("terra_steer", "e2_steer and polymer and (resi 1-240 or resi 360-600)")
    cmd.set("cartoon_transparency", 0.05, "e2_steer and polymer")

    # Crystal E2 subtle thin ribbon accent on A/N domains to show 3.32 A match
    cmd.show("ribbon", "e2_cryst and chain A and polymer and (resi 1-240 or resi 360-600)")
    cmd.color("steel_base", "e2_cryst and chain A and polymer")
    cmd.set("ribbon_width", 2.2)

    cmd.orient("e2_steer and polymer")
    cmd.turn("y", 20)
    cmd.zoom("e1 or e2_steer", buffer=2.5)

    cmd.png(os.path.join(OUT_RAW, "panel_serca.png"), width=1400, height=1100, dpi=300, ray=1)
    cmd.save(os.path.join(OUT_PSE, "panel_serca.pse"))
    print("OK panel_serca", flush=True)


if __name__ == "__main__":
    render_1pzo()
    render_2bxe()
    render_2oty()
    render_1vrt()
    render_serca()
    cmd.quit()
