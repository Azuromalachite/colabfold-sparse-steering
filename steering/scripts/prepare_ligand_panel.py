#!/usr/bin/env python3
"""Stage 0 Panel Builder for Deep Training-Free Small-Molecule Alt-Pose Steering Study.

Creates:
  - altpose_bench/ligand_steering/ground_truth/parsed/<target>.npz
    (canonical sequence, global & per-site CA + heavy atoms, all experimental ligand poses
     including altlocs, exact covalent bond graphs from RCSB CCD / distance connectivity,
     exact 1-based canonical pocket residue lists for AF3_STEER_MASK_RES, apo/holo CA backbones)
  - altpose_bench/ligand_steering/inputs/<target>.json  (8 clean 1-ligand AF3 v2 inputs + 4 shallow16)
  - altpose_bench/ligand_steering/ligand_panel_manifest.json
  - Validates ALL JSONs with af3-featurise --no-weights --family=openbind0 (0 failures).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import gemmi
import numpy as np

BASE = Path(os.environ.get("STEERING_WORK_DIR", Path(__file__).resolve().parent.parent))
GT_DIR = BASE / "ground_truth"
GT_NPZ = GT_DIR / "parsed"
JOBS_DIR = BASE / "jobs"
INPUTS_DIR = BASE / "inputs"
MSA_DIR = BASE / "msa"
OLD_BASE = Path(os.environ.get("ALTPOSE_WORK_DIR", BASE))

COLABFOLD_DIR = Path(os.environ.get("COLABFOLD_CUDA_DIR", "."))
MSA_SEARCH = Path(os.environ.get("MSA_SEARCH_BIN", COLABFOLD_DIR / "cpp" / "featurise" / "msa-search"))
FEATURISE = Path(os.environ.get("AF3_FEATURISE_BIN", COLABFOLD_DIR / "cpp" / "featurise" / "af3-featurise"))
MSA_PY = Path(os.environ.get("MSA_PY_SCRIPT", BASE / "msa.py"))

for d in (GT_DIR, GT_NPZ, JOBS_DIR, INPUTS_DIR, MSA_DIR):
    d.mkdir(parents=True, exist_ok=True)


def download_cif(pdb_id: str) -> Path:
    pdb_id = pdb_id.upper()
    dst = GT_DIR / f"{pdb_id}.cif"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    old = OLD_BASE / "ground_truth" / f"{pdb_id}.cif"
    if old.exists() and old.stat().st_size > 1000:
        dst.symlink_to(old.resolve())
        return dst
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    req = urllib.request.Request(url, headers={"User-Agent": "altpose-steer/1.0"})
    dst.write_bytes(urllib.request.urlopen(req, timeout=30).read())
    return dst


def align_seq_to_canonical(src_seq: str, canon_seq: str):
    """Return dict mapping 1-based src_seq index -> 1-based canon_seq index."""
    sm = SequenceMatcher(None, src_seq, canon_seq, autojunk=False)
    mp = {}
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            mp[i + k + 1] = j + k + 1
    return mp


def extract_chain_coords(cif_path: Path, chain_id: str, canon_seq: str):
    """Extract per-canonical-residue (1-based) CA and heavy atoms from cif_path chain_id."""
    st = gemmi.read_structure(str(cif_path))
    ch = st[0][chain_id]
    poly = ch.get_polymer()
    ent = st.get_entity_of(poly)
    src_seq = gemmi.one_letter_code(ent.full_sequence)
    mp = align_seq_to_canonical(src_seq, canon_seq)

    ca_map = {}
    heavy_list = []
    heavy_res_idx = []
    for res in poly:
        sid = res.label_seq
        if sid is None or sid not in mp:
            continue
        csid = mp[sid]
        for a in res:
            if a.element.name == "H":
                continue
            if a.altloc not in ("\x00", " ", "A"):
                continue
            xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
            if a.name == "CA" and csid not in ca_map:
                ca_map[csid] = xyz
            heavy_list.append(xyz)
            heavy_res_idx.append(csid)
    sids = sorted(ca_map.keys())
    ca_coords = np.stack([ca_map[s] for s in sids]) if sids else np.zeros((0, 3))
    ca_idx = np.array(sids, dtype=np.int32)  # 1-based canonical residue indices
    heavy_coords = np.stack(heavy_list) if heavy_list else np.zeros((0, 3))
    heavy_res = np.array(heavy_res_idx, dtype=np.int32)
    return ca_coords, ca_idx, heavy_coords, heavy_res


def kabsch_transform(P: np.ndarray, Q: np.ndarray):
    """Find (R, t) such that P @ R + t aligns P onto Q."""
    cP = P.mean(0)
    cQ = Q.mean(0)
    P0 = P - cP
    Q0 = Q - cQ
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def extract_ligand_instance(cif_path: Path, chain_id: str, ccd: str, seq_num: int, altloc: str = ""):
    """Extract sorted heavy-atom (coords, names, elements) for a specific ligand instance."""
    st = gemmi.read_structure(str(cif_path))
    ch = st[0][chain_id]
    for res in ch.get_ligands():
        if res.name != ccd or res.seqid.num != seq_num:
            continue
        atoms = {}
        for a in res:
            if a.element.name == "H":
                continue
            if altloc:
                if a.altloc not in ("\x00", " ", altloc):
                    continue
            else:
                if a.altloc not in ("\x00", " ", "A"):
                    continue
            atoms[a.name] = (
                np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64),
                a.element.name.upper(),
            )
        names = sorted(atoms.keys())
        coords = np.stack([atoms[k][0] for k in names])
        elems = np.array([atoms[k][1] for k in names])
        return coords, np.array(names), elems
    raise RuntimeError(f"Ligand {ccd}({seq_num}, alt={altloc}) not found in {cif_path}:{chain_id}")


def infer_covalent_bonds(coords: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Infer exact heavy-atom covalent bond edges from crystal geometry + covalent radii."""
    cov_r = {
        "C": 0.77, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07,
        "F": 0.60, "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84, "SE": 1.20,
    }
    n = len(coords)
    edges = []
    for i in range(n):
        ri = cov_r.get(str(elems[i]).upper(), 0.80)
        for j in range(i + 1, n):
            rj = cov_r.get(str(elems[j]).upper(), 0.80)
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.8 <= d <= (ri + rj + 0.42):
                edges.append([i, j])
    return np.array(edges, dtype=np.int32) if edges else np.zeros((0, 2), dtype=np.int32)


def compress_ranges(res_list):
    """Compress sorted 1-based ints into compact AF3_STEER_MASK_RES string like '387-415,430-450'."""
    if not res_list:
        return ""
    s = sorted(set(int(x) for x in res_list))
    out = []
    a = b = s[0]
    for x in s[1:]:
        if x <= b + 1:
            b = x
        else:
            out.append(f"{a}-{b}" if b > a else f"{a}")
            a = b = x
    out.append(f"{a}-{b}" if b > a else f"{a}")
    return ",".join(out)


def subsample_a3m(a3m_str: str, max_seqs: int = 16) -> str:
    if not a3m_str or not a3m_str.strip():
        return a3m_str
    records = []
    header, lines = None, []
    for line in a3m_str.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "\n".join(lines)))
            header = line
            lines = []
        else:
            lines.append(line)
    if header is not None:
        records.append((header, "\n".join(lines)))
    if len(records) <= max_seqs:
        return a3m_str
    keep = [records[0]]
    rest = records[1:]
    idxs = np.linspace(0, len(rest) - 1, max_seqs - 1, dtype=int)
    seen = set()
    for idx in idxs:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            keep.append(rest[i])
    return "\n".join(f"{h}\n{s}" for h, s in keep) + "\n"


def get_entity_seq(pdb_id: str, chain_id: str) -> str:
    st = gemmi.read_structure(str(download_cif(pdb_id)))
    ent = st.get_entity_of(st[0][chain_id].get_polymer())
    return gemmi.one_letter_code(ent.full_sequence)


def build_target_gt(spec: dict):
    """Build unified reference-frame NPZ for one target (all poses superposed onto ref holo chain)."""
    name = spec["name"]
    ref_pdb, ref_ch = spec["ref_pdb"], spec["ref_chain"]
    canon_seqs = spec["canon_seqs"]  # list of (chain_id_out, seq)
    primary_seq = canon_seqs[0][1]

    # Reference protein frame (holo)
    if len(canon_seqs) == 1:
        ref_ca, ref_ca_idx, ref_heavy, ref_heavy_res = extract_chain_coords(
            download_cif(ref_pdb), ref_ch, primary_seq
        )
        ref_ca_chain = np.ones(len(ref_ca_idx), dtype=np.int32)
        ref_heavy_chain = np.ones(len(ref_heavy_res), dtype=np.int32)
    else:
        # Multi-chain protein (HIV-1 RT: A + B)
        ca_l, idx_l, ch_l = [], [], []
        hv_l, hres_l, hch_l = [], [], []
        for ci, (cid_out, cseq) in enumerate(canon_seqs, 1):
            src_ch = spec["ref_chains"][ci - 1]
            c_ca, c_idx, c_hv, c_hres = extract_chain_coords(download_cif(ref_pdb), src_ch, cseq)
            ca_l.append(c_ca); idx_l.append(c_idx); ch_l.append(np.full(len(c_idx), ci, dtype=np.int32))
            hv_l.append(c_hv); hres_l.append(c_hres); hch_l.append(np.full(len(c_hres), ci, dtype=np.int32))
        ref_ca = np.concatenate(ca_l, 0)
        ref_ca_idx = np.concatenate(idx_l, 0)
        ref_ca_chain = np.concatenate(ch_l, 0)
        ref_heavy = np.concatenate(hv_l, 0)
        ref_heavy_res = np.concatenate(hres_l, 0)
        ref_heavy_chain = np.concatenate(hch_l, 0)

    # Optional alternate/apo protein backbone (e.g. 1HCK, 1JWP, 1DLO)
    apo_ca = np.zeros((0, 3))
    apo_ca_idx = np.zeros((0,), dtype=np.int32)
    apo_ca_chain = np.zeros((0,), dtype=np.int32)
    apo_holo_rmsd = 0.0
    if spec.get("apo_pdb"):
        apo_pdb = spec["apo_pdb"]
        apo_chains = spec.get("apo_chains") or [spec["apo_chain"]]
        ca_l, idx_l, ch_l = [], [], []
        for ci, (cid_out, cseq) in enumerate(canon_seqs, 1):
            c_ca, c_idx, _, _ = extract_chain_coords(download_cif(apo_pdb), apo_chains[ci - 1], cseq)
            ca_l.append(c_ca); idx_l.append(c_idx); ch_l.append(np.full(len(c_idx), ci, dtype=np.int32))
        apo_ca = np.concatenate(ca_l, 0)
        apo_ca_idx = np.concatenate(idx_l, 0)
        apo_ca_chain = np.concatenate(ch_l, 0)
        # Compute apo vs holo CA RMSD on shared (chain, res_idx)
        ref_map = {(int(c), int(r)): p for c, r, p in zip(ref_ca_chain, ref_ca_idx, ref_ca)}
        P, Q = [], []
        for c, r, p in zip(apo_ca_chain, apo_ca_idx, apo_ca):
            if (int(c), int(r)) in ref_map:
                P.append(p); Q.append(ref_map[(int(c), int(r))])
        P, Q = np.array(P), np.array(Q)
        R, t = kabsch_transform(P, Q)
        apo_holo_rmsd = float(np.sqrt(np.mean(np.sum((P @ R + t - Q) ** 2, axis=1))))

    # Extract each experimental ligand pose into the unified reference frame
    ref_ca_map = {(int(c), int(r)): p for c, r, p in zip(ref_ca_chain, ref_ca_idx, ref_ca)}
    npz_data = {
        "ref_ca": ref_ca,
        "ref_ca_idx": ref_ca_idx,
        "ref_ca_chain": ref_ca_chain,
        "ref_heavy": ref_heavy,
        "ref_heavy_res": ref_heavy_res,
        "ref_heavy_chain": ref_heavy_chain,
        "apo_ca": apo_ca,
        "apo_ca_idx": apo_ca_idx,
        "apo_ca_chain": apo_ca_chain,
    }
    pose_meta = []
    shared_names = None
    shared_elems = None
    shared_bonds = None

    for pspec in spec["poses"]:
        pname = pspec["pose_id"]
        ppdb = pspec.get("pdb", ref_pdb)
        pch = pspec.get("chain", ref_ch)
        lcoords, lnames, lelems = extract_ligand_instance(
            download_cif(ppdb), pch, spec["ccd"], pspec["seq_num"], pspec.get("altloc", "")
        )
        if shared_names is None:
            shared_names = lnames
            shared_elems = lelems
            shared_bonds = infer_covalent_bonds(lcoords, lelems)
        else:
            # Align atom order to shared_names
            idx_map = {str(nm): i for i, nm in enumerate(lnames)}
            order = [idx_map[str(nm)] for nm in shared_names]
            lcoords = lcoords[order]

        # If pose comes from a different PDB/chain (e.g. 3K8S chain B onto chain A), superpose onto ref frame!
        if ppdb != ref_pdb or pch != ref_ch:
            p_ca, p_idx, _, _ = extract_chain_coords(download_cif(ppdb), pch, primary_seq)
            P, Q = [], []
            for r, p in zip(p_idx, p_ca):
                if (1, int(r)) in ref_ca_map:
                    P.append(p); Q.append(ref_ca_map[(1, int(r))])
            R, t = kabsch_transform(np.array(P), np.array(Q))
            lcoords = lcoords @ R + t

        # Pocket residues (< 6.0 A heavy-atom contact on chain 1, or chain:res for multi-chain)
        dists = np.min(np.linalg.norm(ref_heavy[:, None, :] - lcoords[None, :, :], axis=-1), axis=1)
        near_mask = dists < 6.0
        pocket_res_6a = sorted(set(int(r) for c, r in zip(ref_heavy_chain[near_mask], ref_heavy_res[near_mask]) if c == 1))
        near_10 = np.min(np.linalg.norm(ref_ca[:, None, :] - lcoords[None, :, :], axis=-1), axis=1) < 10.0
        pocket_ca_10a = sorted(set(int(r) for c, r in zip(ref_ca_chain[near_10], ref_ca_idx[near_10]) if c == 1))

        npz_data[f"pose_{pname}_coords"] = lcoords
        npz_data[f"pose_{pname}_pocket6"] = np.array(pocket_res_6a, dtype=np.int32)
        npz_data[f"pose_{pname}_pocket10_ca"] = np.array(pocket_ca_10a, dtype=np.int32)

        pose_meta.append({
            "pose_id": pname,
            "label": pspec["label"],
            "pdb": ppdb,
            "chain": pch,
            "seq_num": pspec["seq_num"],
            "altloc": pspec.get("altloc", ""),
            "com": [round(float(x), 3) for x in lcoords.mean(0)],
            "n_pocket_6a": len(pocket_res_6a),
            "mask_res_6a": compress_ranges(pocket_res_6a),
            "n_pocket_10a_ca": len(pocket_ca_10a),
        })

    npz_data["lig_atom_names"] = shared_names
    npz_data["lig_elements"] = shared_elems
    npz_data["lig_bonds"] = shared_bonds
    npz_data["pose_ids"] = np.array([p["pose_id"] for p in pose_meta])

    npz_path = GT_NPZ / f"{name}.npz"
    np.savez_compressed(npz_path, **npz_data)

    # Pairwise COM distances between poses
    pair_com = {}
    for i in range(len(pose_meta)):
        for j in range(i + 1, len(pose_meta)):
            pi, pj = pose_meta[i]["pose_id"], pose_meta[j]["pose_id"]
            ci = npz_data[f"pose_{pi}_coords"].mean(0)
            cj = npz_data[f"pose_{pj}_coords"].mean(0)
            pair_com[f"{pi}_vs_{pj}"] = round(float(np.linalg.norm(ci - cj)), 2)

    return {
        "name": name,
        "category": spec["category"],
        "ccd": spec["ccd"],
        "n_heavy_lig": int(len(shared_names)),
        "n_bonds_lig": int(len(shared_bonds)),
        "n_prot_tokens": sum(len(s) for _, s in canon_seqs),
        "n_total_tokens": sum(len(s) for _, s in canon_seqs) + int(len(shared_names)),
        "ref_pdb": ref_pdb,
        "apo_pdb": spec.get("apo_pdb"),
        "apo_holo_rmsd": round(apo_holo_rmsd, 2),
        "gt_npz": str(npz_path),
        "poses": pose_meta,
        "pose_com_dists": pair_com,
        "default_mask_res": spec.get("default_mask_res") or pose_meta[0]["mask_res_6a"],
        "make_shallow16": spec.get("make_shallow16", False),
    }


def main():
    # Canonical sequences directly from verified RCSB structures (tags stripped cleanly for 3PXQ & 4W57!)
    seq_hsa = get_entity_seq("2BXG", "A")        # 585 aa
    seq_cdk2 = get_entity_seq("1HCK", "A")       # 298 aa (exact wild-type CDK2, matches 3PXQ[8:])
    seq_pparg = get_entity_seq("3K8S", "A")      # 272 aa
    seq_t4l = get_entity_seq("2OTY", "X")        # 162 aa (exact T4L L99A core, matches 4W57[:162])
    seq_tem1 = get_entity_seq("1PZO", "A")       # 263 aa (exact match to 1JWP)

    # Reuse HIV-1 RT sequences from existing hiv1_rt_nvp.json
    rt_existing = json.loads((OLD_BASE / "inputs" / "hiv1_rt_nvp.json").read_text())
    seq_rt_a = rt_existing["sequences"][0]["protein"]["sequence"]
    seq_rt_b = rt_existing["sequences"][1]["protein"]["sequence"]

    SPECS = [
        {
            "name": "hsa_ibp_2bxg",
            "category": "CatA_DualPocket",
            "ccd": "IBP",
            "ref_pdb": "2BXG", "ref_chain": "A",
            "canon_seqs": [("A", seq_hsa)],
            "msa_reuse": "hsa",
            "poses": [
                {"pose_id": "siteA_sudlow2", "label": "Sudlow Site II (FA3/FA4)", "seq_num": 2001},
                {"pose_id": "siteB_fa6",     "label": "Secondary Site FA6",       "seq_num": 2002},
            ],
        },
        {
            "name": "hsa_dfl_2bxe",
            "category": "CatA_3PocketLadder",
            "ccd": "1FL",
            "ref_pdb": "2BXE", "ref_chain": "A",
            "canon_seqs": [("A", seq_hsa)],
            "msa_reuse": "hsa",
            "poses": [
                {"pose_id": "siteA_sudlow2", "label": "Sudlow Site II (FA3/FA4)", "seq_num": 2001},
                {"pose_id": "siteB_fa6",     "label": "Secondary Site FA6",       "seq_num": 2002},
                {"pose_id": "siteC_sudlow1", "label": "Sudlow Site I (FA7)",      "seq_num": 2003},
            ],
        },
        {
            "name": "cdk2_ans_3pxq",
            "category": "CatAC_KinaseAllosteric",
            "ccd": "2AN",
            "ref_pdb": "3PXQ", "ref_chain": "A",
            "apo_pdb": "1HCK", "apo_chain": "A",
            "canon_seqs": [("A", seq_cdk2)],
            "msa_reuse": None,
            "make_shallow16": True,
            "poses": [
                {"pose_id": "siteA_atp",    "label": "Orthosteric ATP Hinge",       "seq_num": 300},
                {"pose_id": "siteB1_allo1", "label": "Allosteric aC-helix Deep",    "seq_num": 301},
                {"pose_id": "siteB2_allo2", "label": "Allosteric aC-helix Proximal","seq_num": 302},
            ],
        },
        {
            "name": "pparg_t2384_3k8s",
            "category": "CatAB_DualSiteFlip",
            "ccd": "Z27",
            "ref_pdb": "3K8S", "ref_chain": "A",
            "canon_seqs": [("A", seq_pparg)],
            "msa_reuse": None,
            "poses": [
                {"pose_id": "siteA_u_pose", "label": "Orthosteric U-pose (Ch A)",  "chain": "A", "seq_num": 1},
                {"pose_id": "siteA_s_flip", "label": "Orthosteric S-flip (Ch B)",  "chain": "B", "seq_num": 1},
                {"pose_id": "siteB_omega",  "label": "Alternate Omega-loop (Ch B)","chain": "B", "seq_num": 2},
            ],
        },
        {
            "name": "t4l_dcb_2oty",
            "category": "CatB_SameCavityFlip",
            "ccd": "YAN",
            "ref_pdb": "2OTY", "ref_chain": "X",
            "canon_seqs": [("A", seq_t4l)],
            "msa_reuse": None,
            "poses": [
                {"pose_id": "poseA_altA", "label": "L99A Cavity altLoc A", "seq_num": 305, "altloc": "A"},
                {"pose_id": "poseB_altC", "label": "L99A Cavity altLoc C", "seq_num": 305, "altloc": "C"},
            ],
        },
        {
            "name": "t4l_nbb_4w57",
            "category": "CatBC_FlipFHelixGate",
            "ccd": "N4B",
            "ref_pdb": "4W57", "ref_chain": "A",
            "canon_seqs": [("A", seq_t4l)],
            "msa_reuse": "t4l",
            "make_shallow16": True,
            "poses": [
                {"pose_id": "poseA_altA", "label": "L99A Cavity altLoc A", "seq_num": 200, "altloc": "A"},
                {"pose_id": "poseB_altB", "label": "L99A Cavity altLoc B", "seq_num": 200, "altloc": "B"},
            ],
        },
        {
            "name": "tem1_cbt_1pzo",
            "category": "CatC_CrypticCore",
            "ccd": "CBT",
            "ref_pdb": "1PZO", "ref_chain": "A",
            "apo_pdb": "1JWP", "apo_chain": "A",
            "canon_seqs": [("A", seq_tem1)],
            "msa_reuse": None,
            "make_shallow16": True,
            # Catalytic cleft (Ser70=can45, Lys73=can48, Ser130=can105, Glu166=can141, Ala237=can212)
            "default_mask_res": "42-50,78-85,103-110,138-148,208-218",
            "poses": [
                {"pose_id": "cryptic_cbt1", "label": "Cryptic H11-H12 CBT-300", "seq_num": 300},
                {"pose_id": "cryptic_cbt2", "label": "Cryptic H11-H12 CBT-301", "seq_num": 301},
            ],
        },
        {
            "name": "hiv1_rt_nvp",
            "category": "CatC_CrypticNativeSparse",
            "ccd": "NVP",
            "ref_pdb": "1VRT", "ref_chain": "A",
            "ref_chains": ["A", "B"],
            "apo_pdb": "1DLO", "apo_chains": ["A", "B"],
            "canon_seqs": [("A", seq_rt_a), ("B", seq_rt_b)],
            "msa_reuse": "hiv1_rt",
            "make_shallow16": True,
            # Polymerase active site (Asp110, Asp185, Asp186) as decoy mask if needed
            "default_mask_res": "A:108-118,A:150-165,A:182-190",
            "poses": [
                {"pose_id": "nnrti_nvp", "label": "Allosteric NNRTI Pocket (1VRT)", "chain": "A", "seq_num": 999},
            ],
        },
    ]

    manifest = []
    need_msa = []

    # Load reusable HSA MSA from altpose_bench/inputs/hsa_dimer_ibp.json
    hsa_src = json.loads((OLD_BASE / "inputs" / "hsa_dimer_ibp.json").read_text())
    hsa_prot_msa = hsa_src["sequences"][0]["protein"]

    for spec in SPECS:
        print(f"Building GT for {spec['name']}...", flush=True)
        meta = build_target_gt(spec)
        manifest.append(meta)
        print(
            f"  OK: {meta['n_total_tokens']}t ({meta['n_prot_tokens']}aa + {meta['ccd']} {meta['n_heavy_lig']}at, {meta['n_bonds_lig']} bonds), "
            f"apo_holo_rmsd={meta['apo_holo_rmsd']}A, COMs={meta['pose_com_dists']}",
            flush=True,
        )
        for pm in meta["poses"]:
            print(f"    pose {pm['pose_id']}: {pm['label']} | mask6A={pm['mask_res_6a']} ({pm['n_pocket_6a']} res)", flush=True)

        # Build AF3 v2 input JSON
        name = spec["name"]
        out_in = INPUTS_DIR / f"{name}.json"
        if spec["msa_reuse"] == "hiv1_rt":
            shutil.copyfile(OLD_BASE / "inputs" / "hiv1_rt_nvp.json", out_in)
        elif spec["msa_reuse"] == "hsa":
            job = {
                "dialect": "alphafold3",
                "version": 2,
                "name": name,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": spec["canon_seqs"][0][1],
                            "unpairedMsa": hsa_prot_msa["unpairedMsa"],
                            "pairedMsa": hsa_prot_msa["pairedMsa"],
                            "modifications": [],
                            "templates": [],
                        }
                    },
                    {"ligand": {"id": "B", "ccdCodes": [spec["ccd"]]}},
                ],
                "modelSeeds": ["50", "51", "52", "53", "54", "55"],
                "userCCD": None,
            }
            out_in.write_text(json.dumps(job))
        elif spec["msa_reuse"] is None:
            job = {
                "dialect": "alphafold3",
                "version": 2,
                "name": name,
                "sequences": [
                    {
                        "protein": {
                            "id": cid,
                            "sequence": cseq,
                            "modifications": [],
                            "templates": [],
                        }
                    }
                    for cid, cseq in spec["canon_seqs"]
                ]
                + [{"ligand": {"id": chr(65 + len(spec["canon_seqs"])), "ccdCodes": [spec["ccd"]]}}],
                "modelSeeds": ["50", "51", "52", "53", "54", "55"],
                "userCCD": None,
            }
            (JOBS_DIR / f"{name}.json").write_text(json.dumps(job))
            if not out_in.exists():
                need_msa.append(name)

    # Fetch MSAs for the 4 new short monomers via ColabFold MMseqs2
    if need_msa:
        sub_p = BASE / "need_msa.txt"
        sub_p.write_text("\n".join(need_msa) + "\n")
        print(f"\nFetching ColabFold MMseqs2 MSAs for {len(need_msa)} short monomers: {need_msa}...", flush=True)
        r = subprocess.run(
            [sys.executable, str(MSA_PY), f"--data={BASE}", f"--subset={sub_p}", f"--msa-search={MSA_SEARCH}"],
            text=True,
        )
        if r.returncode != 0:
            raise SystemExit(f"msa.py failed with rc={r.returncode}")

    # Now copy T4L MSA from t4l_dcb_2oty -> t4l_nbb_4w57 (0s extra MSA search!)
    t4l_in = json.loads((INPUTS_DIR / "t4l_dcb_2oty.json").read_text())
    t4l_nbb = json.loads(json.dumps(t4l_in))
    t4l_nbb["name"] = "t4l_nbb_4w57"
    t4l_nbb["sequences"][1]["ligand"]["ccdCodes"] = ["N4B"]
    (INPUTS_DIR / "t4l_nbb_4w57.json").write_text(json.dumps(t4l_nbb))
    print("Reused t4l_dcb_2oty MSA -> t4l_nbb_4w57.json (0s search)", flush=True)

    # Generate shallow16 variants for cryptic-pocket Mode 3 targets
    all_json_paths = []
    for meta in manifest:
        jp = INPUTS_DIR / f"{meta['name']}.json"
        meta["input_json"] = str(jp)
        all_json_paths.append(jp)
        if meta.get("make_shallow16"):
            d = json.loads(jp.read_text())
            d["name"] = f"{meta['name']}_shallow16"
            for ent in d["sequences"]:
                if "protein" in ent:
                    ent["protein"]["unpairedMsa"] = subsample_a3m(ent["protein"].get("unpairedMsa", ""), 16)
                    ent["protein"]["pairedMsa"] = subsample_a3m(ent["protein"].get("pairedMsa", ""), 16)
                    ent["protein"]["templates"] = []
            sp = INPUTS_DIR / f"{meta['name']}_shallow16.json"
            sp.write_text(json.dumps(d))
            meta["shallow16_json"] = str(sp)
            all_json_paths.append(sp)

    manifest_path = BASE / "ligand_panel_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {manifest_path} ({len(manifest)} targets).", flush=True)

    # Validate ALL JSONs with af3-featurise --no-weights --family=openbind0
    print(f"\nValidating {len(all_json_paths)} JSONs with af3-featurise --no-weights --family=openbind0...", flush=True)
    n_ok = 0
    with tempfile.TemporaryDirectory(prefix="steer_feat_") as tmpd:
        for jp in all_json_paths:
            out_dir = Path(tmpd) / jp.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [str(FEATURISE), f"--job={jp}", str(out_dir), "--no-weights", "--family=openbind0"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  FAIL {jp.name}: {r.stderr.strip()[-300:]}", flush=True)
            else:
                n_ok += 1
                print(f"  PASS {jp.name}", flush=True)
    print(f"\nFeaturise validation: {n_ok}/{len(all_json_paths)} PASSED.", flush=True)
    if n_ok != len(all_json_paths):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
