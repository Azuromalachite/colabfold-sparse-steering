# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render ray-traced PyMOL 3D panels for the two 2026 post-cutoff large
backbone-rearrangement breakthroughs (Stage 8):
  - Panel a: 9PRE (Mar 2026, E. coli DsbA + A1CJH, 6.4 A cryptic flap)
  - Panel b: 9MJU (Jan 2026, Human WRN helicase + A1BL1, 17.1 A N/C-lobe hinge)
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
SHOW = os.path.join(REPO, "steering", "showcase_structures")
OUT_RAW = os.path.join(REPO, "figures", "pymol_raw")
OUT_PSE = os.path.join(REPO, "figures", "pymol_sessions")
os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_PSE, exist_ok=True)

COLORS = {
    "ice_cartoon": [0.69, 0.78, 0.87],      # translucent ice-blue scaffold
    "slate_closed": [0.46, 0.54, 0.64],     # slate closed apo flap / domain / unsteered ligand
    "teal_open": [0.15, 0.55, 0.52],        # teal opened flap / swung domain / pocket
    "mint_cav": [0.48, 0.84, 0.78],         # translucent mint-teal cryptic pocket cavity
    "terra_steer": [0.85, 0.42, 0.22],      # terracotta-orange steered ligand
    "purple_cryst": [0.545, 0.243, 0.659],  # royal purple (#8B3EA8) crystal pose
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


def render_9pre():
    """Panel a: 9PRE (Mar 2026, E. coli DsbA + A1CJH, 6.4 A cryptic flap)."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/runs/dsba_9pre_2026/unsteered/dsba_9pre_2026_seed50_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "9pre_2026_blind_top1.cif")
    cryst_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/gt/9PRE.cif")
    apo_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/gt/1FVK.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")
    load_checked(apo_cif, "apo")

    # Align on conserved core (resi 6-159) so flap motion (160-178) is shown directly
    r_base = cmd.align("base and polymer and resi 6-159 and name CA", "steer and polymer and resi 6-159 and name CA")
    r_cryst = cmd.align("cryst and chain A and polymer and resi 6-159 and name CA", "steer and polymer and resi 6-159 and name CA")
    r_apo = cmd.align("apo and chain A and polymer and resi 6-159 and name CA", "steer and polymer and resi 6-159 and name CA")
    print(f"[9PRE] core align RMSD: base={r_base[0]:.2f} A, cryst={r_cryst[0]:.2f} A, apo={r_apo[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Translucent ice-blue conserved scaffold (steered model)
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.64, "steer and polymer")

    # Opened holo cryptic flap (resi 160-178 in steered model) in rich opaque teal
    cmd.select("flap_open", "steer and polymer and resi 160-178")
    cmd.color("teal_open", "flap_open")
    cmd.set("cartoon_transparency", 0.04, "flap_open")

    # Closed apo flap (1FVK chain A, resi 160-178) in distinct slate
    cmd.select("flap_apo", "apo and chain A and polymer and resi 160-178")
    cmd.show("cartoon", "flap_apo")
    cmd.color("slate_closed", "flap_apo")
    cmd.set("cartoon_transparency", 0.10, "flap_apo")

    # Key gating flap & pocket sidechain sticks (largest heavy-atom shifts: Glu24, Phe36, Gln164, Asp167, Thr168, Ser169, Met171)
    gate_resi = "24+36+164+167+168+169+171"
    cmd.select("gate_apo", f"apo and chain A and polymer and resi {gate_resi} and not name C+O+N")
    cmd.show("sticks", "gate_apo")
    cmd.set("stick_radius", 0.16, "gate_apo")
    color_sticks_cpk("gate_apo", "slate_closed")

    cmd.select("gate_open", f"steer and polymer and resi {gate_resi} and not name C+O+N")
    cmd.show("sticks", "gate_open")
    cmd.set("stick_radius", 0.16, "gate_open")
    color_sticks_cpk("gate_open", "teal_open")

    # Translucent mint-teal cryptic pocket cavity around steered A1CJH
    cmd.create("pock_cav", "steer and polymer and (byres (steer and resn A1CJH around 4.5))")
    cmd.hide("everything", "pock_cav")
    cmd.show("surface", "pock_cav")
    cmd.color("mint_cav", "pock_cav")
    cmd.set("transparency", 0.72, "pock_cav")
    cmd.set("surface_quality", 1, "pock_cav")

    # Steered 100% blind Top-1 ligand (terracotta-orange bold sticks)
    cmd.select("lig_steer", "steer and resn A1CJH")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.27, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal cryptic-site ligand ONLY (exact single copy matching steered pocket, royal purple)
    cmd.select(
        "lig_cryst",
        "cryst and resn A1CJH and (byres (cryst and resn A1CJH within 2.5 of lig_steer))",
    )
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.19, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Unsteered baseline ligand stuck 11.7 A away in canonical groove (slate sticks)
    cmd.select("lig_base", "base and resn A1CJH")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.24, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Dashed shift indicator on Ser169 CA (3.0 A flap opening)
    cmd.distance("flap_shift", "apo and chain A and polymer and resi 169 and name CA", "steer and polymer and resi 169 and name CA")
    cmd.hide("labels", "flap_shift")
    cmd.color("teal_open", "flap_shift")
    cmd.set("dash_radius", 0.10, "flap_shift")
    cmd.set("dash_gap", 0.26, "flap_shift")

    c_steer = cmd.centerofmass("lig_steer")
    c_cryst = cmd.centerofmass("lig_cryst")
    c_base = cmd.centerofmass("lig_base")
    d_sc = sum((a - b) ** 2 for a, b in zip(c_steer, c_cryst)) ** 0.5
    d_sb = sum((a - b) ** 2 for a, b in zip(c_steer, c_base)) ** 0.5
    print(
        f"[9PRE] atoms(steer={cmd.count_atoms('lig_steer')}, cryst={cmd.count_atoms('lig_cryst')}, base={cmd.count_atoms('lig_base')}) "
        f"COM(steer-cryst)={d_sc:.2f} A, COM(steer-base)={d_sb:.2f} A",
        flush=True,
    )

    # Zoom directly into the cryptic flap & pocket (resi 24-38, 150-178) centered cleanly in frame!
    cmd.orient("flap_open or flap_apo or lig_steer or lig_base")
    cmd.turn("y", -28)
    cmd.turn("x", 18)
    cmd.zoom("flap_open or flap_apo or gate_apo or lig_steer or lig_base", buffer=4.8)
    cmd.clip("slab", 60)

    out_png = os.path.join(OUT_RAW, "panel_9pre_2026.png")
    out_pse = os.path.join(OUT_PSE, "panel_9pre_2026.pse")
    cmd.png(out_png, width=1500, height=1150, dpi=300, ray=1)
    cmd.save(out_pse)
    print(f"OK panel_9pre_2026 -> {out_png}", flush=True)


def render_9mju():
    """Panel b: 9MJU (Jan 2026, Human WRN helicase + A1BL1, 17.1 A N/C-lobe hinge)."""
    setup_scene()
    base_cif = os.path.join(
        ROOT, "altpose_bench/ligand_steering/stage7_paper/exp_c_postcutoff/runs/wrn_9mju_2026/unsteered/wrn_9mju_2026_seed54_sample0.cif"
    )
    steer_cif = os.path.join(SHOW, "9mju_2026_hinge_097A.cif")
    cryst_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage7_paper/gt/9MJU.cif")
    apo_cif = os.path.join(ROOT, "altpose_bench/ligand_steering/stage7_paper/gt/6YHR.cif")

    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")
    load_checked(apo_cif, "apo")

    # Trim 6YHR to helicase core (N+C lobes matching 9MJU 516-942; drop extra RQC domain >942)
    cmd.remove("apo and not (chain A and resi 528-942)")

    # Align unsteered baseline & closed apo (6YHR) strictly on anchored N-lobe
    r_base = cmd.align("base and polymer and resi 29-233 and name CA", "steer and polymer and resi 29-233 and name CA")
    r_apo = cmd.align("apo and chain A and resi 528-732 and name CA", "steer and polymer and resi 29-233 and name CA")
    # Align crystal 9MJU globally on steer polymer (matching the 0.97 A global BiSyRMSD frame)
    r_cryst = cmd.align("cryst and chain A and resi 516-942 and name CA", "steer and polymer and resi 17-443 and name CA")
    print(f"[9MJU] align RMSD: base(N-lobe)={r_base[0]:.2f} A, apo(N-lobe)={r_apo[0]:.2f} A, cryst(global)={r_cryst[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Anchored N-lobe (steer 17-233, hiding disordered N-term tail 1-16) in translucent ice-blue
    cmd.select("nlobe", "steer and polymer and resi 17-233")
    cmd.show("cartoon", "nlobe")
    cmd.color("ice_cartoon", "nlobe")
    cmd.set("cartoon_transparency", 0.52, "nlobe")

    # Swung holo C-lobe (steer 234-443) in rich teal
    cmd.select("clobe_open", "steer and polymer and resi 234-443")
    cmd.show("cartoon", "clobe_open")
    cmd.color("teal_open", "clobe_open")
    cmd.set("cartoon_transparency", 0.18, "clobe_open")

    # Closed apo C-lobe (6YHR 733-942) in translucent slate so hinge swing pops
    cmd.select("clobe_apo", "apo and chain A and resi 733-942")
    cmd.show("cartoon", "clobe_apo")
    cmd.color("slate_closed", "clobe_apo")
    cmd.set("cartoon_transparency", 0.45, "clobe_apo")

    # Unsteered A1BL1 trapped in closed conformation (bold slate sticks + spheres!)
    cmd.select("lig_base", "base and resn A1BL1")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", 0.34, "lig_base")
    cmd.show("spheres", "lig_base")
    cmd.set("sphere_scale", 0.25, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    # Steered A1BL1 (terracotta-orange bold sticks + small spheres so it pops in the inter-lobe cleft)
    cmd.select("lig_steer", "steer and resn A1BL1")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", 0.34, "lig_steer")
    cmd.show("spheres", "lig_steer")
    cmd.set("sphere_scale", 0.24, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal A1BL1 (royal purple #8B3EA8)
    cmd.select("lig_cryst", "cryst and resn A1BL1")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", 0.24, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Subtle teal pocket sidechains around A1BL1
    cmd.select(
        "pock_res",
        "steer and polymer and (byres (lig_steer around 3.6)) and not name C+O+N",
    )
    cmd.show("sticks", "pock_res")
    cmd.set("stick_radius", 0.11, "pock_res")
    color_sticks_cpk("pock_res", "teal_open")

    c_steer = cmd.centerofmass("lig_steer")
    c_cryst = cmd.centerofmass("lig_cryst")
    c_base = cmd.centerofmass("lig_base")
    c_clobe_open = cmd.centerofmass("clobe_open and name CA")
    c_clobe_apo = cmd.centerofmass("clobe_apo and name CA")
    d_sc = sum((a - b) ** 2 for a, b in zip(c_steer, c_cryst)) ** 0.5
    d_sb = sum((a - b) ** 2 for a, b in zip(c_steer, c_base)) ** 0.5
    d_hinge = sum((a - b) ** 2 for a, b in zip(c_clobe_open, c_clobe_apo)) ** 0.5
    print(
        f"[9MJU] atoms(steer={cmd.count_atoms('lig_steer')}, cryst={cmd.count_atoms('lig_cryst')}, base={cmd.count_atoms('lig_base')}) "
        f"COM(steer-cryst)={d_sc:.2f} A, COM(steer-base)={d_sb:.2f} A, C-lobe COM swing={d_hinge:.2f} A",
        flush=True,
    )

    cmd.orient("nlobe or clobe_open or clobe_apo")
    cmd.turn("x", 16)
    cmd.turn("y", -14)
    cmd.zoom("nlobe or clobe_open or clobe_apo or lig_base", buffer=2.4)

    out_png = os.path.join(OUT_RAW, "panel_9mju_2026.png")
    out_pse = os.path.join(OUT_PSE, "panel_9mju_2026.pse")
    cmd.png(out_png, width=1500, height=1150, dpi=300, ray=1)
    cmd.save(out_pse)
    print(f"OK panel_9mju_2026 -> {out_png}", flush=True)


def main():
    funcs = {"9pre": render_9pre, "9mju": render_9mju}
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["9pre", "9mju"]
    for t in targets:
        funcs[t]()
    cmd.quit()


if __name__ == "__main__":
    main()
