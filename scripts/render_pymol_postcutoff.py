# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Render ray-traced PyMOL 3D cartoon + stick panels for the three 2024-2025
post-cutoff multi-pocket wins (8TK3, 9HFH, 9RED) with royal-purple crystal
overlays matching fig_pymol_pockets.png.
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
    "ice_cartoon": [0.69, 0.78, 0.87],      # soft translucent slate-blue scaffold
    "slate_closed": [0.46, 0.54, 0.64],     # slate unsteered baseline ligand
    "teal_open": [0.18, 0.55, 0.52],        # teal target-pocket lining sidechains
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


def render_postcutoff_system(
    tag,
    base_cif,
    steer_cif,
    cryst_cif,
    lig_resn,
    turn_angles=(0, 0, 0),
    zoom_sel="steer and polymer",
    zoom_buf=2.5,
    lig_stick_steer=0.25,
    lig_stick_cryst=0.17,
    lig_stick_base=0.22,
    show_base_pock=False,
    pock_radius=4.2,
    show_lig_spheres=False,
):
    setup_scene()
    load_checked(base_cif, "base")
    load_checked(steer_cif, "steer")
    load_checked(cryst_cif, "cryst")

    r_base = cmd.align("base and polymer and name CA", "steer and polymer and name CA")
    r_cryst = cmd.align("cryst and chain A and polymer and name CA", "steer and polymer and name CA")
    print(f"[{tag}] align RMSD: base={r_base[0]:.2f} A, cryst={r_cryst[0]:.2f} A", flush=True)

    cmd.hide("everything")

    # Translucent ice-blue protein scaffold cartoon
    cmd.show("cartoon", "steer and polymer")
    cmd.color("ice_cartoon", "steer and polymer")
    cmd.set("cartoon_transparency", 0.58, "steer and polymer")

    # Steered ligand (terracotta-orange bold sticks)
    cmd.select("lig_steer", f"steer and resn {lig_resn}")
    cmd.show("sticks", "lig_steer")
    cmd.set("stick_radius", lig_stick_steer, "lig_steer")
    color_sticks_cpk("lig_steer", "terra_steer")

    # Crystal target-site ligand (only the copy matching steered pocket, pure royal purple #8B3EA8)
    cmd.select(
        "lig_cryst",
        f"cryst and resn {lig_resn} and (byres (cryst and resn {lig_resn} within 6.0 of lig_steer))",
    )
    n_cryst = cmd.count_atoms("lig_cryst")
    if n_cryst == 0:
        print(f"WARNING [{tag}]: no crystal ligand within 6 A of steered ligand; using all {lig_resn}", flush=True)
        cmd.select("lig_cryst", f"cryst and resn {lig_resn}")
        n_cryst = cmd.count_atoms("lig_cryst")
    cmd.show("sticks", "lig_cryst")
    cmd.set("stick_radius", lig_stick_cryst, "lig_cryst")
    cmd.color("purple_cryst", "lig_cryst")

    # Unsteered baseline ligand (slate-gray sticks stuck at the dominant site)
    cmd.select("lig_base", f"base and resn {lig_resn}")
    cmd.show("sticks", "lig_base")
    cmd.set("stick_radius", lig_stick_base, "lig_base")
    color_sticks_cpk("lig_base", "slate_closed")

    if show_lig_spheres:
        for sel, sc in [("lig_steer", 0.23), ("lig_base", 0.23)]:
            cmd.show("spheres", sel)
            cmd.set("sphere_scale", sc, sel)

    # Teal pocket-lining sidechains around the discovered target pocket
    cmd.select(
        "pock_res",
        f"steer and polymer and (byres (lig_steer around {pock_radius})) and not name C+O+N",
    )
    cmd.show("sticks", "pock_res")
    cmd.set("stick_radius", 0.13, "pock_res")
    color_sticks_cpk("pock_res", "teal_open")

    # Subtle teal highlight on backbone segments lining the target pocket
    cmd.select("pock_bb", f"steer and polymer and (byres (lig_steer around {pock_radius}))")
    cmd.color("teal_open", "pock_bb")
    cmd.set("cartoon_transparency", 0.42, "pock_bb")

    if show_base_pock:
        cmd.select(
            "base_pock",
            f"steer and polymer and (byres (lig_base around 3.8)) and not name C+O+N",
        )
        cmd.show("sticks", "base_pock")
        cmd.set("stick_radius", 0.11, "base_pock")
        cmd.color("slate_closed", "base_pock")

    # Measure center-of-mass distance between steered and unsteered ligands
    c_steer = cmd.centerofmass("lig_steer")
    c_cryst = cmd.centerofmass("lig_cryst")
    c_base = cmd.centerofmass("lig_base")
    d_sc = sum((a - b) ** 2 for a, b in zip(c_steer, c_cryst)) ** 0.5
    d_sb = sum((a - b) ** 2 for a, b in zip(c_steer, c_base)) ** 0.5
    print(
        f"[{tag}] atoms(steer={cmd.count_atoms('lig_steer')}, cryst={n_cryst}, base={cmd.count_atoms('lig_base')}) "
        f"COM(steer-cryst)={d_sc:.2f} A, COM(steer-base)={d_sb:.2f} A",
        flush=True,
    )

    cmd.orient(zoom_sel)
    tx, ty, tz = turn_angles
    if tx:
        cmd.turn("x", tx)
    if ty:
        cmd.turn("y", ty)
    if tz:
        cmd.turn("z", tz)
    cmd.zoom(zoom_sel, buffer=zoom_buf)

    out_png = os.path.join(OUT_RAW, f"panel_{tag}.png")
    out_pse = os.path.join(OUT_PSE, f"panel_{tag}.pse")
    cmd.png(out_png, width=1400, height=1100, dpi=300, ray=1)
    cmd.save(out_pse)
    print(f"OK panel_{tag} -> {out_png}", flush=True)


def main():
    # Panel a: 8TK3 (Aug 2024, VHR + I2X)
    render_postcutoff_system(
        tag="8tk3",
        base_cif=os.path.join(
            ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/runs/vhr_8tk3_2024/unsteered/vhr_8tk3_2024_seed50_sample0.cif"
        ),
        steer_cif=os.path.join(SHOW, "8tk3_post2024_allo1.cif"),
        cryst_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage6_postcutoff/gt/8TK3.cif"),
        lig_resn="I2X",
        turn_angles=(-10, 20, 0),
        zoom_sel="steer and polymer",
        zoom_buf=2.2,
        lig_stick_steer=0.26,
        lig_stick_cryst=0.18,
        lig_stick_base=0.23,
        show_base_pock=True,
        pock_radius=4.2,
    )

    # Panel b: 9HFH (Nov 2025, TRF1 + A1ITZ)
    # Exclude disordered tail from zoom so the globular TRFH bundle + both sites fill the frame cleanly
    render_postcutoff_system(
        tag="9hfh",
        base_cif=os.path.join(
            ROOT, "altpose_bench/ligand_steering/stage7_paper/exp_c_postcutoff/runs/trf1_9hfh_2025/unsteered/trf1_9hfh_2025_seed53_sample0.cif"
        ),
        steer_cif=os.path.join(SHOW, "9hfh_post2025_siteB.cif"),
        cryst_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage7_paper/gt/9HFH.cif"),
        lig_resn="A1ITZ",
        turn_angles=(12, -18, 8),
        zoom_sel="(steer and polymer and ss H+S) or lig_steer or lig_base",
        zoom_buf=2.8,
        lig_stick_steer=0.28,
        lig_stick_cryst=0.20,
        lig_stick_base=0.25,
        show_base_pock=False,
        pock_radius=4.5,
    )

    # Panel c: 9RED (Dec 2025, PKA + A1JEV)
    render_postcutoff_system(
        tag="9red",
        base_cif=os.path.join(
            ROOT, "altpose_bench/ligand_steering/stage7_paper/exp_c_postcutoff/runs/pka_9red_2025/unsteered/pka_9red_2025_seed51_sample1.cif"
        ),
        steer_cif=os.path.join(SHOW, "9red_post2025_siteA.cif"),
        cryst_cif=os.path.join(ROOT, "altpose_bench/ligand_steering/stage7_paper/gt/9RED.cif"),
        lig_resn="A1JEV",
        turn_angles=(15, -25, 0),
        zoom_sel="(steer and polymer and ss H+S) or lig_steer or lig_base",
        zoom_buf=2.2,
        lig_stick_steer=0.28,
        lig_stick_cryst=0.21,
        lig_stick_base=0.26,
        show_base_pock=False,
        pock_radius=4.3,
        show_lig_spheres=True,
    )

    cmd.quit()


if __name__ == "__main__":
    main()
