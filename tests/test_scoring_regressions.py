#!/usr/bin/env python3
"""Isolated regression tests for altpose_bench/score_phase2.py,
steering/scripts/score_ligand_steering.py, and steering/scripts/iterative_pocket_discover.py.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import gemmi
import numpy as np
import pytest

# If biotite is absent in lightweight CI/local test envs, provide a minimal
# gemmi.cif-backed adapter for biotite.structure.io.pdbx.CIFFile so score_phase2
# tests execute real mmCIF parsing without requiring a 40MB optional wheel.
try:
    import biotite.structure.io.pdbx  # noqa: F401
except ImportError:
    class _ColAdapter:
        def __init__(self, vals):
            self._vals = np.array(vals, dtype=object)

        def as_array(self):
            return self._vals

    class _BlockAdapter:
        def __init__(self, block):
            self._block = block

        def __getitem__(self, category):
            prefix = f"_{category}."
            table = self._block.find_mmcif_category(prefix)
            cols = {}
            for ti, tag in enumerate(table.tags):
                short = tag[len(prefix):] if tag.startswith(prefix) else tag
                cols[short] = _ColAdapter([row[ti] for row in table])
            return cols

    class _CIFFileAdapter:
        def __init__(self, block):
            self.block = _BlockAdapter(block)

        @classmethod
        def read(cls, path):
            doc = gemmi.cif.read_file(str(path))
            return cls(doc.sole_block())

    _m_bio = types.ModuleType("biotite")
    _m_st = types.ModuleType("biotite.structure")
    _m_io = types.ModuleType("biotite.structure.io")
    _m_pdbx = types.ModuleType("biotite.structure.io.pdbx")
    _m_pdbx.CIFFile = _CIFFileAdapter
    _m_io.pdbx = _m_pdbx
    _m_st.io = _m_io
    _m_bio.structure = _m_st
    sys.modules["biotite"] = _m_bio
    sys.modules["biotite.structure"] = _m_st
    sys.modules["biotite.structure.io"] = _m_io
    sys.modules["biotite.structure.io.pdbx"] = _m_pdbx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "altpose_bench"))
sys.path.insert(0, str(REPO / "steering" / "scripts"))

import score_phase2 as sp2
import score_ligand_steering as sls
import iterative_pocket_discover as ipd


def _write_minimal_cif(path: Path, atom_rows):
    """Write a minimal valid mmCIF file with _entity + _atom_site loops so gemmi
    classifies polymer and non-polymer (ligand) entities identically to AF3/RCSB CIFs."""
    ent_types = {}
    for row in atom_rows:
        grp, _, _, _, _, ent = row[:6]
        ent_types.setdefault(int(ent), "polymer" if grp == "ATOM" else "non-polymer")
    lines = [
        "data_test",
        "#",
        "loop_",
        "_entity.id",
        "_entity.type",
    ]
    for eid in sorted(ent_types):
        lines.append(f"{eid} {ent_types[eid]}")
    lines.extend([
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ])
    for idx, row in enumerate(atom_rows, 1):
        (grp, elem, atom, comp, asym, ent, seq, x, y, z, b_iso) = row
        auth_seq = seq if str(seq).isdigit() else "1"
        lines.append(
            f"{grp} {idx} {elem} {atom} . {comp} {asym} {ent} {seq} "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b_iso:.2f} {auth_seq} {asym} 1"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_helix_ca(n=12, offset=(0.0, 0.0, 0.0)):
    t = np.arange(n, dtype=np.float64)
    ox, oy, oz = offset
    return np.stack([
        ox + 2.3 * np.cos(t * 1.7),
        oy + 2.3 * np.sin(t * 1.7),
        oz + 1.5 * t,
    ], axis=1)


def test_score_phase2_dual_site_no_dimer_double_count(tmp_path):
    """A dimer with 2 protomers and 2 ligands must assign each ligand copy to its
    single nearest protomer (2 eval units), never double-counting across both protomers."""
    prot_ca = _make_helix_ca(12, (0.0, 0.0, 0.0))
    prot_idx = np.arange(12, dtype=np.int32)
    lig_site_a = np.array([[5.0, 0.0, 5.0], [6.4, 0.0, 5.0], [5.7, 1.2, 5.0]])
    lig_site_b = np.array([[15.0, 0.0, 5.0], [16.4, 0.0, 5.0], [15.7, 1.2, 5.0]])
    lig_names = np.array(["C1", "C2", "O1"])

    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    gt_rel = "gt/dimer_gt.npz"
    np.savez(
        tmp_path / gt_rel,
        prot_ca=prot_ca,
        prot_idx=prot_idx,
        lig_site_a=lig_site_a,
        lig_site_b=lig_site_b,
        lig_atom_names=lig_names,
    )

    # Second protomer shifted by 12 A in X so a ligand at X=10 is < 25 A from BOTH protomers' sites!
    prot_b = _make_helix_ca(12, (12.0, 0.0, 0.0))
    lig1 = lig_site_a + np.array([1.0, 0.0, 0.0])  # belongs to chain A (dA ~ 1 A), also < 25 A from chain B
    lig2 = lig_site_b + np.array([12.0, 0.0, 0.0])  # belongs to chain B (dB = 0 A)

    rows = []
    for i, xyz in enumerate(prot_ca, 1):
        rows.append(("ATOM", "C", "CA", "ALA", "A", 1, str(i), xyz[0], xyz[1], xyz[2], 90.0))
    for i, xyz in enumerate(prot_b, 1):
        rows.append(("ATOM", "C", "CA", "ALA", "B", 1, str(i), xyz[0], xyz[1], xyz[2], 90.0))
    for nm, xyz in zip(lig_names, lig1):
        rows.append(("HETATM", nm[0], nm, "IBP", "C", 2, ".", xyz[0], xyz[1], xyz[2], 90.0))
    for nm, xyz in zip(lig_names, lig2):
        rows.append(("HETATM", nm[0], nm, "IBP", "D", 2, ".", xyz[0], xyz[1], xyz[2], 90.0))

    runs_dir = tmp_path / "runs"
    pdir = runs_dir / "8a2" / "dense-s50" / "pred" / "dimer_t"
    pdir.mkdir(parents=True)
    _write_minimal_cif(pdir / "dimer_t_seed50_sample0.cif", rows)

    meta = {
        "name": "dimer_t",
        "eval_mode": "dual_site_ligand",
        "gt_npz": gt_rel,  # relative path -> must resolve against base_dir, not CWD!
        "ligand_ccd": "IBP",
    }

    # Test passing explicit (runs_dir, base_dir) from an unrelated CWD
    old_cwd = os.getcwd()
    try:
        os.chdir(str(REPO))
        _, _, _, res = sp2.score_target_arm(("8a2", "dense", meta, runs_dir, tmp_path))
    finally:
        os.chdir(old_cwd)

    assert res is not None, "Expected non-None result with explicit runs_dir/base_dir"
    assert res["dual"] is not None, "Expected dual_site_ligand scoring using relative gt_npz resolved via base_dir"
    assert res["dual"]["n_eval_units"] == 2, (
        f"Each of 2 ligands must be counted once (got {res['dual']['n_eval_units']})"
    )


def test_score_phase2_non_numeric_seq_id(tmp_path):
    """Non-numeric label_seq_id ('.' or '?') on ATOM CA rows should be skipped instead of raising ValueError."""
    cif_path = tmp_path / "dot_seq.cif"
    rows = [
        ("ATOM", "C", "CA", "ALA", "A", 1, "1", 0.0, 0.0, 0.0, 90.0),
        ("ATOM", "C", "CA", "ALA", "A", 1, ".", 3.8, 0.0, 0.0, 90.0),
        ("ATOM", "C", "CA", "ALA", "A", 1, "2", 7.6, 0.0, 0.0, 90.0),
    ]
    _write_minimal_cif(cif_path, rows)
    chains, all_ca, _ = sp2.parse_pred_ca_and_ligs(cif_path)
    assert len(chains) == 1 and len(all_ca) == 2


def test_score_ligand_strict_ccd_no_ion_fallback(tmp_path):
    """Missing target CCD must return lig_coords=None instead of grabbing an unrelated ion like ZN."""
    cif_path = tmp_path / "zn_only.cif"
    rows = [
        ("ATOM", "C", "CA", "ALA", "A", 1, "1", 0.0, 0.0, 0.0, 90.0),
        ("HETATM", "ZN", "ZN", "ZN", "B", 2, ".", 5.0, 5.0, 5.0, 80.0),
    ]
    _write_minimal_cif(cif_path, rows)
    pred = sls.parse_predicted_structure(cif_path, "IBP", ["ZN"])
    assert pred["lig_coords"] is None, "Must not silently substitute ZN ion for missing target ligand IBP"


def test_score_ligand_multicopy_no_bfactor_mixing(tmp_path):
    """Two copies of the same CCD must not overwrite coords while concatenating B-factors across copies."""
    cif_path = tmp_path / "two_copies.cif"
    rows = [
        ("ATOM", "C", "CA", "ALA", "A", 1, "1", 0.0, 0.0, 0.0, 95.0),
        ("HETATM", "C", "C1", "IBP", "B", 2, ".", 1.0, 0.0, 0.0, 90.0),
        ("HETATM", "O", "O1", "IBP", "B", 2, ".", 2.2, 0.0, 0.0, 90.0),
        ("HETATM", "C", "C1", "IBP", "C", 2, ".", 20.0, 0.0, 0.0, 40.0),
        ("HETATM", "O", "O1", "IBP", "C", 2, ".", 21.2, 0.0, 0.0, 40.0),
    ]
    _write_minimal_cif(cif_path, rows)
    pred = sls.parse_predicted_structure(cif_path, "IBP", ["C1", "O1"])
    assert pred["lig_coords"] is not None
    # Selected copy's coordinates and B-factors must come from the SAME copy!
    if pred["lig_coords"][0, 0] < 10.0:
        assert abs(pred["lig_plddt"] - 90.0) < 1e-6, f"Mixed B-factors across copies: {pred['lig_plddt']}"
    else:
        assert abs(pred["lig_plddt"] - 40.0) < 1e-6, f"Mixed B-factors across copies: {pred['lig_plddt']}"


def test_score_ligand_mismatched_atom_names_fail_closed(tmp_path):
    """Same atom count with mismatched atom names must return None instead of silent sorted() scrambling."""
    cif_path = tmp_path / "bad_names.cif"
    rows = [
        ("ATOM", "C", "CA", "ALA", "A", 1, "1", 0.0, 0.0, 0.0, 95.0),
        ("HETATM", "C", "X1", "IBP", "B", 2, ".", 1.0, 0.0, 0.0, 90.0),
        ("HETATM", "O", "X2", "IBP", "B", 2, ".", 2.2, 0.0, 0.0, 90.0),
    ]
    _write_minimal_cif(cif_path, rows)
    pred = sls.parse_predicted_structure(cif_path, "IBP", ["C1", "O1"])
    assert pred["lig_coords"] is None, "Must fail closed when ligand atom names do not match reference"


def test_score_ligand_disulfide_not_counted_as_clash():
    """Covalent CYS SG-SG disulfide bond at 1.98 A must not be counted as an intramolecular clash."""
    coords = np.array([
        [0.0, 0.0, 0.0],   # CYS 10 SG
        [1.98, 0.0, 0.0],  # CYS 42 SG (disulfide)
        [10.0, 0.0, 0.0],  # ALA 20 CB
        [11.7, 0.0, 0.0],  # VAL 50 CB (true steric clash at 1.7 A)
    ], dtype=np.float64)
    res_idx = np.array([10, 42, 20, 50], dtype=np.int32)
    chains = np.array([1, 1, 1, 1], dtype=np.int32)
    res_names = np.array(["CYS", "CYS", "ALA", "VAL"])
    atom_names = np.array(["SG", "SG", "CB", "CB"])
    _, _, _, pp20 = sls.compute_clashes(
        coords, res_idx, chains, None,
        prot_res_names=res_names, prot_atom_names=atom_names,
    )
    assert pp20 == 1, f"Expected 1 true clash (excluding CYS SG-SG disulfide), got {pp20}"


def test_score_ligand_empty_top3_and_multichain_pocket(tmp_path):
    """cluster_and_summarize must not crash when all samples lack ligand coords, and
    multi-chain pocket alignment must include chain > 1 CAs within 10 A."""
    # 1. Empty _lig_glob in cluster_and_summarize
    rec = {
        "file": "s0.cif", "holo_ca_rmsd": 1.0, "apo_ca_rmsd": None,
        "prot_plddt": 90.0, "lig_plddt": 0.0,
        "prot_lig_clash_2A": 0, "prot_lig_clash_22A": 0,
        "min_prot_lig_dist": 99.0, "prot_prot_clash_2A": 0,
        "iptm": 0.5, "ptm": 0.8, "ranking_score": 0.7,
        "poses": {"p0": {
            "global_bisy_rmsd": 99.9, "pocket_bisy_rmsd": 99.9, "com_dist": 99.9,
            "lddt_pli": 0.0, "pocket_ca_rmsd": 99.9, "clean_pose_success": False, "pocket_hit": False,
        }},
        "_lig_glob": None,
    }
    summ = sls.cluster_and_summarize([rec], ["p0"], [np.array([0], dtype=np.int32)])
    assert summ["n_clusters_3A"] == 0
    assert summ["top3_medoid_min_rmsd"]["p0"] is None

    # 2. Multi-chain pocket: chain 1 is far from ligand, chain 2 forms the 10 A pocket and moves rigidly with ligand
    c1 = _make_helix_ca(8, (40.0, 0.0, 0.0))
    c2 = _make_helix_ca(8, (0.0, 0.0, 0.0))
    ref_lig = np.array([[2.0, 0.0, 2.0], [3.4, 0.0, 2.0], [2.7, 1.2, 2.0]])
    # Predicted: chain 1 stays put, chain 2 + ligand rigidly shifted by +5 A in X
    pred_c2 = c2 + np.array([5.0, 0.0, 0.0])
    pred_lig = ref_lig + np.array([5.0, 0.0, 0.0])

    rows = []
    for i, xyz in enumerate(c1, 1):
        rows.append(("ATOM", "C", "CA", "ALA", "A", 1, str(i), xyz[0], xyz[1], xyz[2], 90.0))
    for i, xyz in enumerate(pred_c2, 1):
        rows.append(("ATOM", "C", "CA", "ALA", "B", 2, str(i), xyz[0], xyz[1], xyz[2], 90.0))
    for nm, xyz in zip(["C1", "C2", "O1"], pred_lig):
        rows.append(("HETATM", nm[0], nm, "LIG", "C", 3, ".", xyz[0], xyz[1], xyz[2], 90.0))
    cif_path = tmp_path / "mc.cif"
    _write_minimal_cif(cif_path, rows)

    ref_ca = np.vstack([c1, c2])
    ref_ca_idx = np.concatenate([np.arange(1, 9), np.arange(1, 9)]).astype(np.int32)
    ref_ca_chain = np.concatenate([np.ones(8), np.full(8, 2)]).astype(np.int32)
    gt_npz = {
        "lig_atom_names": np.array(["C1", "C2", "O1"]),
        "ref_ca": ref_ca, "ref_ca_idx": ref_ca_idx, "ref_ca_chain": ref_ca_chain,
        "apo_ca": np.zeros((0, 3)), "apo_ca_idx": np.zeros((0,), dtype=np.int32),
        "apo_ca_chain": np.zeros((0,), dtype=np.int32),
        "pose_ids": np.array(["p0"]),
        "pose_p0_coords": ref_lig,
        "pose_p0_pocket10_ca": np.array([], dtype=np.int32),
    }
    res = sls.score_sample(
        cif_path, gt_npz, "LIG", [np.array([0, 1, 2], dtype=np.int32)],
        ref_ca, [(int(c), int(r), "CA") for c, r in zip(ref_ca_chain, ref_ca_idx)],
    )
    # Because chain 2 + ligand moved rigidly together, local 10A pocket alignment MUST yield ~0.0 A pocket BiSyRMSD!
    assert res["poses"]["p0"]["pocket_bisy_rmsd"] < 0.05, (
        f"Chain 2 pocket CAs were ignored: pocket_bisy_rmsd={res['poses']['p0']['pocket_bisy_rmsd']}"
    )


def test_iterative_discover_over26_chains_and_gpu_only_no_gt(tmp_path):
    """extract_contact_residues must handle >26 chains without non-letter ASCII chars,
    and --gpu-only must run without requiring crystal gt_npz / gt_cif files."""
    # 1. 27 protein chains -> chain 27 contacts ligand
    rows = []
    for ci in range(1, 28):
        ch_name = f"P{ci}"
        x = 0.0 if ci == 27 else 100.0 + ci * 10.0
        rows.append(("ATOM", "C", "CA", "ALA", ch_name, 1, "5", x, 0.0, 0.0, 90.0))
        rows.append(("ATOM", "C", "CA", "ALA", ch_name, 1, "6", x + 15.0, 0.0, 0.0, 90.0))
    rows.append(("HETATM", "C", "C1", "LIG", "L1", 2, ".", 2.0, 0.0, 0.0, 90.0))
    cif_27 = tmp_path / "c27.cif"
    _write_minimal_cif(cif_27, rows)
    contacts = ipd.extract_contact_residues(cif_27, "LIG", radius=6.0)
    assert contacts == [("27", 5)], f"Expected numeric chain '27' for >26 chains, got {contacts}"

    # 2. --gpu-only must NOT fail when gt_npz and ground_truth/*.cif are absent!
    inp_json = tmp_path / "job.json"
    inp_json.write_text(json.dumps({
        "sequences": [
            {"protein": {"id": "A", "sequence": "AAAAA"}},
            {"ligand": {"id": "B", "ccdCodes": ["LIG"]}},
        ]
    }), encoding="utf-8")
    manifest = [{
        "name": "blind_t",
        "ccd": "LIG",
        "ref_pdb": "MISSING_PDB",
        "input_json": str(inp_json),
        "gt_npz": str(tmp_path / "does_not_exist.npz"),
        "poses": [{"chain": "A"}],
    }]
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    # Mock binary writes a valid CIF containing protein (2 polymer residues) + LIG at --out=...
    mock_bin = tmp_path / "mock_cf.py"
    mock_bin.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "out = next(a.split('=', 1)[1] for a in sys.argv if a.startswith('--out='))\n"
        "Path(out).write_text('''data_test\n#\nloop_\n_entity.id\n_entity.type\n1 polymer\n2 non-polymer\n#\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA . ALA A 1 1 0.0 0.0 0.0 1.0 90.0 1 A 1\n"
        "ATOM 2 C CA . ALA A 1 2 15.0 0.0 0.0 1.0 90.0 2 A 1\n"
        "HETATM 3 C C1 . LIG B 2 . 2.0 0.0 0.0 1.0 90.0 1 B 1\n''')\n",
        encoding="utf-8",
    )
    # Create thin wrapper executable/script via sys.executable on Windows or Unix
    if os.name == "nt":
        wrapper = tmp_path / "mock_cf.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{mock_bin}" %*\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "mock_cf.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock_bin}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    out_dir = tmp_path / "out_gpu_only"
    r = subprocess.run(
        [
            sys.executable, str(REPO / "steering" / "scripts" / "iterative_pocket_discover.py"),
            "--bin", str(wrapper),
            "--weights", str(tmp_path / "dummy.bin"),
            "--manifest", str(manifest_p),
            "--target", "blind_t",
            "--out-dir", str(out_dir),
            "--rounds", "2",
            "--gpu-only",
        ],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"--gpu-only failed without GT files:\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}"
    trace = json.loads((out_dir / "discovery_trace.json").read_text(encoding="utf-8"))
    assert len(trace["rounds"]) == 2
    assert trace["rounds"][1]["mask_applied"] == "1"

def test_internal_and_cross_set_strict_distance():
    for r in (2.0, 2.2):
        for d in (np.nextafter(r, 0.), r, np.nextafter(r, np.inf)):
            xyz = np.array([[0., 0., 0.], [d, 0., 0.]])
            internal = sls.compute_clashes(xyz, [10, 42], [1, 1], None)
            cross = sls.compute_clashes(xyz[:1], [10], [1], xyz[1:])
            assert internal[3] == int(d < 2.)
            assert cross[:2] == (int(d < 2.), int(d < 2.2))
