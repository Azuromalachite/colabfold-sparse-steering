#!/usr/bin/env python3
"""Crystallographic Small-Molecule Alt-Pose & Steering Scorer (score_ligand_steering.py).

Implements Runs N' Poses & AlphaFlow-precision evaluation:
  - Exact molecular graph automorphism enumeration over heavy atoms (DFS isomorphism on
    element-labeled covalent bond graph — handles symmetric phenyl/carboxylate flips while
    strictly distinguishing asymmetric Cl/alkyl flips in 2OTY YAN, 4W57 N4B, 3K8S Z27!).
  - BOTH global protein CA-aligned AND local 10A-pocket CA-aligned symmetry-corrected BiSyRMSD
    to EVERY experimental state (Site A, Site B, Site C, Pose A, Pose B).
  - Exact lDDT-PLI (all protein heavy atoms within 6.0 A of crystal ligand heavy atoms,
    thresholds [0.5, 1.0, 2.0, 4.0] A, evaluated under optimal automorphism).
  - Protein backbone CA-RMSD (to holo AND apo crystals when available, e.g. 1PZO/1JWP, 1VRT/1DLO, 3PXQ/1HCK).
  - Protein mean pLDDT & Ligand mean ipLDDT from B-factor column.
  - Heavy-atom steric clash gate: intermolecular protein<->ligand pairs < 2.0 A (and < 2.2 A),
    plus intramolecular protein pairs (|d_res| >= 2) < 2.0 A.
  - Clean Pose Success (BiSyRMSD < 2.0 A AND lDDT-PLI > 0.80 AND prot_lig_clash_2A == 0),
    Pocket Discovery (COM_dist < 5.0 A), Top-1 (argmax ranking_score) calibration,
    and 3.0 A-clustered Top-3 Cluster Medoids recovery!
"""

import argparse
import json
import sys
from pathlib import Path

import gemmi
import numpy as np


def kabsch_transform(P: np.ndarray, Q: np.ndarray):
    """Return (R, t) aligning P onto Q: P_aligned = P @ R + t."""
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


def enumerate_automorphisms(elements, bonds, max_autos: int = 256):
    """Exact DFS enumeration of element- and adjacency-preserving permutations of [0..n-1]."""
    n = len(elements)
    adj = [set() for _ in range(n)]
    for u, v in bonds:
        u, v = int(u), int(v)
        adj[u].add(v)
        adj[v].add(u)
    # Vertex signature: (element, degree, sorted neighbor elements)
    sigs = []
    for i in range(n):
        nb_e = tuple(sorted(str(elements[j]) for j in adj[i]))
        sigs.append((str(elements[i]), len(adj[i]), nb_e))

    # Order vertices by rarest signature then highest degree for fast pruning
    sig_counts = {}
    for s in sigs:
        sig_counts[s] = sig_counts.get(s, 0) + 1
    order = sorted(range(n), key=lambda i: (sig_counts[sigs[i]], -len(adj[i]), i))
    candidates = {i: [j for j in range(n) if sigs[j] == sigs[i]] for i in range(n)}

    mapping = [-1] * n
    used = [False] * n
    autos = []

    def dfs(pos: int):
        if len(autos) >= max_autos:
            return
        if pos == n:
            autos.append(list(mapping))
            return
        u = order[pos]
        for v in candidates[u]:
            if used[v]:
                continue
            ok = True
            for nb in adj[u]:
                mv = mapping[nb]
                if mv != -1 and mv not in adj[v]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used[v] = True
            dfs(pos + 1)
            mapping[u] = -1
            used[v] = False

    dfs(0)
    if not autos:
        autos.append(list(range(n)))
    return [np.array(a, dtype=np.int32) for a in autos]


def bisy_rmsd(pred_lig: np.ndarray, ref_lig: np.ndarray, autos):
    """Minimum heavy-atom RMSD over all molecular graph automorphisms. Returns (rmsd, best_perm)."""
    best = 1e9
    best_a = autos[0]
    for a in autos:
        diff = pred_lig[a] - ref_lig
        r = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        if r < best:
            best = r
            best_a = a
    return best, best_a


def compute_lddt_pli(pred_prot_map, pred_lig_mapped: np.ndarray, ref_prot_heavy, ref_prot_keys, ref_lig: np.ndarray,
                     inclusion_radius: float = 6.0):
    """Compute lDDT-PLI across all reference protein heavy atoms within 6.0 A of ref_lig."""
    d_ref = np.linalg.norm(ref_prot_heavy[:, None, :] - ref_lig[None, :, :], axis=-1)  # (N_prot, N_lig)
    pairs_p, pairs_l = np.where(d_ref < inclusion_radius)
    if len(pairs_p) == 0:
        return 0.0
    thresholds = (0.5, 1.0, 2.0, 4.0)
    preserved = 0.0
    total = 0
    for pi, li in zip(pairs_p, pairs_l):
        key = ref_prot_keys[pi]
        d0 = d_ref[pi, li]
        total += 1
        if key not in pred_prot_map:
            continue
        dp = float(np.linalg.norm(pred_prot_map[key] - pred_lig_mapped[li]))
        err = abs(dp - d0)
        hits = sum(1 for th in thresholds if err < th)
        preserved += hits / len(thresholds)
    return float(preserved / total) if total > 0 else 0.0


def parse_predicted_structure(struct_path: Path, ccd: str, lig_atom_names):
    """Parse predicted CIF/PDB from cf-af3-sp.
    Returns dict with:
      ca: dict[(chain_idx_1based, res_idx_1based)] -> xyz
      prot_heavy_coords: (Np, 3), prot_heavy_res: (Np,), prot_heavy_chain: (Np,)
      prot_heavy_map: dict[(chain_idx, res_idx, atom_name)] -> xyz (approximate fallback by CA/residue if needed)
      prot_plddt: float, lig_plddt: float
      lig_coords: (Nl, 3) aligned to lig_atom_names order (or None if missing)
    """
    st = gemmi.read_structure(str(struct_path))
    model = st[0]
    ca = {}
    prot_heavy_coords = []
    prot_heavy_res = []
    prot_heavy_chain = []
    prot_heavy_res_name = []
    prot_heavy_atom_name = []
    prot_heavy_map = {}
    prot_bf = []
    lig_copies = []  # list of (atoms_dict, bf_list) per matching ligand residue

    prot_chain_idx = 0
    for ch in model:
        poly = ch.get_polymer()
        if len(poly) > 0:
            prot_chain_idx += 1
            for ri, res in enumerate(poly, 1):
                rnum = res.seqid.num if res.seqid.num > 0 else ri
                for a in res:
                    if a.element.name == "H":
                        continue
                    xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    prot_bf.append(float(a.b_iso))
                    if a.name == "CA":
                        ca[(prot_chain_idx, rnum)] = xyz
                    prot_heavy_coords.append(xyz)
                    prot_heavy_res.append(rnum)
                    prot_heavy_chain.append(prot_chain_idx)
                    prot_heavy_res_name.append(res.name)
                    prot_heavy_atom_name.append(a.name)
                    prot_heavy_map[(prot_chain_idx, rnum, a.name)] = xyz
        seen_res = set()
        for res in list(ch.get_ligands()) + list(ch):
            if res.name != ccd:
                continue
            rkey = (res.seqid.num, res.seqid.icode, res.subchain)
            if rkey in seen_res:
                continue
            seen_res.add(rkey)
            atoms_d = {}
            bfs = []
            for a in res:
                if a.element.name == "H":
                    continue
                atoms_d[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                bfs.append(float(a.b_iso))
            if atoms_d:
                lig_copies.append((atoms_d, bfs))

    lig_coords = None
    lig_bf = []
    expected_names = [str(nm) for nm in lig_atom_names]
    for atoms_d, bfs in lig_copies:
        if all(nm in atoms_d for nm in expected_names):
            lig_coords = np.stack([atoms_d[nm] for nm in expected_names])
            lig_bf = bfs
            break
    if lig_coords is None and lig_copies:
        print(
            f"WARNING: ligand {ccd} in {struct_path.name} has mismatched atom names "
            f"(got {len(lig_copies[0][0])} atoms, expected {len(expected_names)}); skipping ligand.",
            file=sys.stderr,
        )

    return {
        "ca": ca,
        "prot_heavy_coords": np.stack(prot_heavy_coords) if prot_heavy_coords else np.zeros((0, 3)),
        "prot_heavy_res": np.array(prot_heavy_res, dtype=np.int32),
        "prot_heavy_chain": np.array(prot_heavy_chain, dtype=np.int32),
        "prot_heavy_res_name": np.array(prot_heavy_res_name, dtype=object),
        "prot_heavy_atom_name": np.array(prot_heavy_atom_name, dtype=object),
        "prot_heavy_map": prot_heavy_map,
        "prot_plddt": float(np.mean(prot_bf)) if prot_bf else 0.0,
        "lig_plddt": float(np.mean(lig_bf)) if lig_bf else 0.0,
        "lig_coords": lig_coords,
    }


def extract_ref_heavy_keys(gt_cif_path: Path, ref_chains, canon_seqs):
    """Build exact (chain_idx, canon_res_idx, atom_name) keys for lDDT-PLI."""
    from difflib import SequenceMatcher
    st = gemmi.read_structure(str(gt_cif_path))
    coords, keys = [], []
    for ci, (rch, cseq) in enumerate(zip(ref_chains, canon_seqs), 1):
        ch = st[0][rch]
        poly = ch.get_polymer()
        ent = st.get_entity_of(poly)
        src_seq = gemmi.one_letter_code(ent.full_sequence)
        sm = SequenceMatcher(None, src_seq, cseq, autojunk=False)
        mp = {}
        for i, j, n in sm.get_matching_blocks():
            for k in range(n):
                mp[i + k + 1] = j + k + 1
        for res in poly:
            sid = res.label_seq
            if sid is None or sid not in mp:
                continue
            csid = mp[sid]
            for a in res:
                if a.element.name == "H" or a.altloc not in ("\x00", " ", "A"):
                    continue
                coords.append(np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
                keys.append((ci, csid, a.name))
    if not coords:
        return np.zeros((0, 3), dtype=np.float64), []
    return np.stack(coords), keys


def compute_clashes(prot_coords, prot_res, prot_chain, lig_coords, prot_res_names=None, prot_atom_names=None):
    """Count intermolecular protein<->ligand heavy-atom clashes (<2.0A, <2.2A) and intramolecular protein clashes (<2.0A)."""
    pl_20 = 0
    pl_22 = 0
    min_pl = 99.0
    if len(prot_coords) > 0 and lig_coords is not None and len(lig_coords) > 0:
        d_pl = np.linalg.norm(prot_coords[:, None, :] - lig_coords[None, :, :], axis=-1)
        min_pl = float(d_pl.min())
        pl_20 = int((d_pl < 2.0).sum())
        pl_22 = int((d_pl < 2.2).sum())

    # Intramolecular protein clashes (|d_res| >= 2 on same chain, or inter-chain < 2.0 A),
    # excluding covalent CYS SG-SG disulfide bridges when residue/atom names are supplied.
    pp_20 = 0
    if len(prot_coords) > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(prot_coords)
        pairs = tree.query_pairs(r=2.0)
        for i, j in pairs:
            # query_pairs includes equality. Apply the documented strict cutoff.
            if np.linalg.norm(prot_coords[i] - prot_coords[j]) >= 2.0:
                continue
            if prot_chain[i] != prot_chain[j] or abs(int(prot_res[i]) - int(prot_res[j])) >= 2:
                if (
                    prot_res_names is not None
                    and prot_atom_names is not None
                    and str(prot_res_names[i]) == "CYS"
                    and str(prot_res_names[j]) == "CYS"
                    and str(prot_atom_names[i]) == "SG"
                    and str(prot_atom_names[j]) == "SG"
                ):
                    continue
                pp_20 += 1
    return pl_20, pl_22, min_pl, pp_20


def read_summary_conf(struct_path: Path):
    """Read matching *_summary_confidences.json if present."""
    stem = struct_path.with_suffix("")
    for cand in [
        Path(str(stem) + "_summary_confidences.json"),
        struct_path.parent / (struct_path.stem + "_summary_confidences.json"),
    ]:
        if cand.exists():
            try:
                d = json.loads(cand.read_text())
                return {
                    "iptm": float(d.get("iptm", float("nan"))),
                    "ptm": float(d.get("ptm", float("nan"))),
                    "ranking_score": float(d.get("ranking_score", float("nan"))),
                    "has_clash": float(d.get("has_clash", 0.0)),
                }
            except Exception:
                pass
    return {"iptm": float("nan"), "ptm": float("nan"), "ranking_score": float("nan"), "has_clash": 0.0}


def score_sample(struct_path: Path, gt_npz: dict, ccd: str, autos, ref_heavy_coords, ref_heavy_keys):
    pred = parse_predicted_structure(struct_path, ccd, gt_npz["lig_atom_names"])
    conf = read_summary_conf(struct_path)

    # Global CA alignment to holo ref
    ref_ca = gt_npz["ref_ca"]
    ref_ca_idx = gt_npz["ref_ca_idx"]
    ref_ca_chain = gt_npz["ref_ca_chain"]
    P_glob, Q_glob = [], []
    for c, r, q in zip(ref_ca_chain, ref_ca_idx, ref_ca):
        key = (int(c), int(r))
        if key in pred["ca"]:
            P_glob.append(pred["ca"][key])
            Q_glob.append(q)
    if len(P_glob) >= 3:
        P_glob, Q_glob = np.array(P_glob), np.array(Q_glob)
        R_glob, t_glob = kabsch_transform(P_glob, Q_glob)
        holo_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_glob @ R_glob + t_glob - Q_glob) ** 2, axis=1))))
    else:
        R_glob, t_glob = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        holo_ca_rmsd = 99.9

    # Optional apo CA RMSD
    apo_ca_rmsd = float("nan")
    if len(gt_npz["apo_ca"]) > 0:
        P_apo, Q_apo = [], []
        for c, r, q in zip(gt_npz["apo_ca_chain"], gt_npz["apo_ca_idx"], gt_npz["apo_ca"]):
            key = (int(c), int(r))
            if key in pred["ca"]:
                P_apo.append(pred["ca"][key])
                Q_apo.append(q)
        if len(P_apo) >= 20:
            P_apo, Q_apo = np.array(P_apo), np.array(Q_apo)
            Ra, ta = kabsch_transform(P_apo, Q_apo)
            apo_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_apo @ Ra + ta - Q_apo) ** 2, axis=1))))

    # Clashes
    pl_20, pl_22, min_pl, pp_20 = compute_clashes(
        pred["prot_heavy_coords"],
        pred["prot_heavy_res"],
        pred["prot_heavy_chain"],
        pred["lig_coords"],
        prot_res_names=pred["prot_heavy_res_name"],
        prot_atom_names=pred["prot_heavy_atom_name"],
    )

    lig_glob = (pred["lig_coords"] @ R_glob + t_glob) if (pred["lig_coords"] is not None and len(P_glob) >= 3) else None

    # Score against every experimental pose
    pose_ids = [str(x) for x in gt_npz["pose_ids"]]
    per_pose = {}
    for pid in pose_ids:
        ref_lig = gt_npz[f"pose_{pid}_coords"]
        if lig_glob is None:
            per_pose[pid] = {
                "global_bisy_rmsd": 99.9, "pocket_bisy_rmsd": 99.9, "com_dist": 99.9,
                "lddt_pli": 0.0, "pocket_ca_rmsd": 99.9, "clean_pose_success": False, "pocket_hit": False,
            }
            continue
        g_rmsd, best_a = bisy_rmsd(lig_glob, ref_lig, autos)
        com_d = float(np.linalg.norm(lig_glob.mean(0) - ref_lig.mean(0)))

        # Local 10 A pocket CA alignment (include chain 1 pocket10_ca plus any chain > 1 CAs within 10 A of ref_lig)
        p10_set = set(int(x) for x in gt_npz[f"pose_{pid}_pocket10_ca"])
        P_loc, Q_loc = [], []
        for c, r, q in zip(ref_ca_chain, ref_ca_idx, ref_ca):
            ci, ri = int(c), int(r)
            in_pocket = (ci == 1 and ri in p10_set) or (
                ci > 1 and float(np.min(np.linalg.norm(q[None, :] - ref_lig, axis=-1))) < 10.0
            )
            if in_pocket and (ci, ri) in pred["ca"]:
                P_loc.append(pred["ca"][(ci, ri)])
                Q_loc.append(q)
        if len(P_loc) >= 4:
            P_loc, Q_loc = np.array(P_loc), np.array(Q_loc)
            R_loc, t_loc = kabsch_transform(P_loc, Q_loc)
            p_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_loc @ R_loc + t_loc - Q_loc) ** 2, axis=1))))
            lig_loc = pred["lig_coords"] @ R_loc + t_loc
            p_rmsd, best_a_loc = bisy_rmsd(lig_loc, ref_lig, autos)
        else:
            p_ca_rmsd = holo_ca_rmsd
            p_rmsd, best_a_loc = g_rmsd, best_a

        # lDDT-PLI (distance-based, invariant to rigid superposition; maximize over ligand automorphisms)
        lddt = max(
            compute_lddt_pli(
                pred["prot_heavy_map"], pred["lig_coords"][a], ref_heavy_coords, ref_heavy_keys, ref_lig
            )
            for a in autos
        )
        clean_ok = (min(g_rmsd, p_rmsd) < 2.0) and (lddt > 0.80) and (pl_20 == 0)
        per_pose[pid] = {
            "global_bisy_rmsd": round(g_rmsd, 3),
            "pocket_bisy_rmsd": round(p_rmsd, 3),
            "com_dist": round(com_d, 3),
            "lddt_pli": round(lddt, 4),
            "pocket_ca_rmsd": round(p_ca_rmsd, 3),
            "clean_pose_success": bool(clean_ok),
            "pocket_hit": bool(com_d < 5.0),
        }

    return {
        "file": struct_path.name,
        "holo_ca_rmsd": round(holo_ca_rmsd, 3),
        "apo_ca_rmsd": round(apo_ca_rmsd, 3) if not np.isnan(apo_ca_rmsd) else None,
        "prot_plddt": round(pred["prot_plddt"], 2),
        "lig_plddt": round(pred["lig_plddt"], 2),
        "prot_lig_clash_2A": pl_20,
        "prot_lig_clash_22A": pl_22,
        "min_prot_lig_dist": round(min_pl, 3),
        "prot_prot_clash_2A": pp_20,
        "iptm": None if np.isnan(conf["iptm"]) else round(conf["iptm"], 4),
        "ptm": None if np.isnan(conf["ptm"]) else round(conf["ptm"], 4),
        "ranking_score": None if np.isnan(conf["ranking_score"]) else round(conf["ranking_score"], 4),
        "poses": per_pose,
        "_lig_glob": lig_glob,
    }


def cluster_and_summarize(records, pose_ids, autos, cluster_thresh: float = 3.0):
    """Aggregate ensemble metrics, Top-1 calibration, and greedy 3.0A Top-3 Cluster Medoids."""
    n = len(records)
    summary = {
        "n_samples": n,
        "mean_prot_plddt": round(float(np.mean([r["prot_plddt"] for r in records])), 2) if n else 0.0,
        "mean_lig_plddt": round(float(np.mean([r["lig_plddt"] for r in records])), 2) if n else 0.0,
        "mean_holo_ca_rmsd": round(float(np.mean([r["holo_ca_rmsd"] for r in records])), 3) if n else 0.0,
        "clash_rate_2A": round(100.0 * sum(1 for r in records if r["prot_lig_clash_2A"] > 0) / max(n, 1), 1),
        "per_pose": {},
    }
    apos = [r["apo_ca_rmsd"] for r in records if r["apo_ca_rmsd"] is not None]
    if apos:
        summary["mean_apo_ca_rmsd"] = round(float(np.mean(apos)), 3)
        summary["min_holo_ca_rmsd"] = round(float(np.min([r["holo_ca_rmsd"] for r in records])), 3)

    for pid in pose_ids:
        g_rmsds = [r["poses"][pid]["global_bisy_rmsd"] for r in records]
        p_rmsds = [r["poses"][pid]["pocket_bisy_rmsd"] for r in records]
        coms = [r["poses"][pid]["com_dist"] for r in records]
        lddts = [r["poses"][pid]["lddt_pli"] for r in records]
        clean_n = sum(1 for r in records if r["poses"][pid]["clean_pose_success"])
        hit_5a = sum(1 for r in records if r["poses"][pid]["pocket_hit"])
        hit_2a = sum(1 for r in records if min(r["poses"][pid]["global_bisy_rmsd"], r["poses"][pid]["pocket_bisy_rmsd"]) < 2.0)
        summary["per_pose"][pid] = {
            "clean_pose_success_n": clean_n,
            "clean_pose_success_pct": round(100.0 * clean_n / max(n, 1), 1),
            "hit_2A_n": hit_2a,
            "hit_5A_n": hit_5a,
            "hit_5A_pct": round(100.0 * hit_5a / max(n, 1), 1),
            "min_bisy_rmsd": round(float(np.min(p_rmsds)), 3) if n else 99.9,
            "p10_bisy_rmsd": round(float(np.percentile(p_rmsds, 10)), 3) if n else 99.9,
            "med_bisy_rmsd": round(float(np.median(p_rmsds)), 3) if n else 99.9,
            "min_global_rmsd": round(float(np.min(g_rmsds)), 3) if n else 99.9,
            "max_lddt_pli": round(float(np.max(lddts)), 4) if n else 0.0,
            "min_com_dist": round(float(np.min(coms)), 3) if n else 99.9,
        }

    # HitBoth across first 2 poses (and HitAll across all poses)
    if len(pose_ids) >= 2:
        p0, p1 = pose_ids[0], pose_ids[1]
        summary["hit_both_2A"] = (summary["per_pose"][p0]["hit_2A_n"] > 0) and (summary["per_pose"][p1]["hit_2A_n"] > 0)
        summary["hit_both_5A"] = (summary["per_pose"][p0]["hit_5A_n"] > 0) and (summary["per_pose"][p1]["hit_5A_n"] > 0)
        summary["clean_hit_both"] = (summary["per_pose"][p0]["clean_pose_success_n"] > 0) and (summary["per_pose"][p1]["clean_pose_success_n"] > 0)

    # Zero-shot confidence ranking (Top-1 and Top-3 Cluster Medoids)
    ranked = sorted(records, key=lambda r: (r["ranking_score"] if r["ranking_score"] is not None else -1e9), reverse=True)
    if ranked:
        top1 = ranked[0]
        summary["top1_file"] = top1["file"]
        summary["top1_ranking_score"] = top1["ranking_score"]
        summary["top1_iptm"] = top1["iptm"]
        summary["top1_pose_rmsds"] = {pid: top1["poses"][pid]["pocket_bisy_rmsd"] for pid in pose_ids}

        # Greedy leader clustering by symmetry-aware ligand RMSD in global protein frame
        medoids = []
        for r in ranked:
            lg = r["_lig_glob"]
            if lg is None:
                continue
            placed = False
            for m in medoids:
                d, _ = bisy_rmsd(lg, m["_lig_glob"], autos)
                if d < cluster_thresh:
                    placed = True
                    break
            if not placed:
                medoids.append(r)
        top3 = medoids[:3]
        summary["n_clusters_3A"] = len(medoids)
        summary["top3_medoid_min_rmsd"] = {
            pid: (round(min(m["poses"][pid]["pocket_bisy_rmsd"] for m in top3), 3) if top3 else None)
            for pid in pose_ids
        }
        summary["top3_medoid_clean_hit"] = {
            pid: any(m["poses"][pid]["clean_pose_success"] for m in top3) for pid in pose_ids
        }
    return summary


def run_self_test():
    """Standalone unit test: automorphism invariance, asymmetric flip sensitivity, lDDT-PLI=1.0, clash gate, and CIF IO."""
    # Test 1: Synthetic symmetric para-substituted phenyl + carboxylate (C2v/C2xC2 => 4 automorphisms)
    # Atoms: 0-5 phenyl ring (C0-C1-C2-C3-C4-C5), 6=C(COO) attached to C0, 7=O, 8=O, 9=C(Me) attached to C3
    elems_sym = ["C", "C", "C", "C", "C", "C", "C", "O", "O", "C"]
    bonds_sym = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (6, 7), (6, 8), (3, 9)]
    autos_sym = enumerate_automorphisms(elems_sym, bonds_sym)
    assert len(autos_sym) == 4, f"Expected 4 automorphisms (phenyl x COO), got {len(autos_sym)}"
    coords_sym = np.array([
        [1.4, 0.0, 0.0], [0.7, 1.2, 0.0], [-0.7, 1.2, 0.0], [-1.4, 0.0, 0.0],
        [-0.7, -1.2, 0.0], [0.7, -1.2, 0.0], [2.9, 0.0, 0.0], [3.5, 1.1, 0.0],
        [3.5, -1.1, 0.0], [-2.9, 0.0, 0.0],
    ], dtype=np.float64)
    perm_nonid = next(a for a in autos_sym if not np.array_equal(a, np.arange(len(coords_sym))))
    r_self, _ = bisy_rmsd(coords_sym[perm_nonid], coords_sym, autos_sym)
    assert r_self < 1e-6, f"Automorphism invariance failed: {r_self}"
    r_shift, _ = bisy_rmsd(coords_sym + np.array([22.1, 0.0, 0.0]), coords_sym, autos_sym)
    assert r_shift > 20.0, f"Pocket shift should be >20 A, got {r_shift}"

    # Test 2: 1,2-dichlorobenzene (2OTY YAN) — exact C2 symmetry (2 automorphisms), 180-deg Cl dipole flip MUST give >1.0 A!
    elems_dcb = ["C", "C", "C", "C", "C", "C", "CL", "CL"]
    bonds_dcb = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (1, 7)]
    autos_dcb = enumerate_automorphisms(elems_dcb, bonds_dcb)
    assert len(autos_dcb) == 2, f"1,2-dichlorobenzene must have 2 automorphisms, got {len(autos_dcb)}"
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ring = np.stack([1.4 * np.cos(ang), 1.4 * np.sin(ang), np.zeros(6)], axis=1)
    cl_a = np.array([[3.1 * np.cos(ang[0]), 3.1 * np.sin(ang[0]), 0.0],
                     [3.1 * np.cos(ang[1]), 3.1 * np.sin(ang[1]), 0.0]])
    ya = np.vstack([ring, cl_a])
    # Rotate molecule 180 deg in-plane (Cl moves to opposite side of ring)
    yc = ya.copy()
    yc[:, 0] = -yc[:, 0]
    yc[:, 1] = -yc[:, 1]
    r_yac, _ = bisy_rmsd(ya, yc, autos_dcb)
    assert r_yac > 1.0, f"2OTY-like dipole flip must distinguish 180-deg rotation, got {r_yac}"

    # Test 3: n-butylbenzene (4W57 N4B) — phenyl C2 symmetry (2 autos), alkyl tail flip is asymmetric (>1.0 A)
    elems_nbb = ["C"] * 10
    bonds_nbb = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (6, 7), (7, 8), (8, 9)]
    autos_nbb = enumerate_automorphisms(elems_nbb, bonds_nbb)
    assert len(autos_nbb) == 2, f"n-butylbenzene must have 2 automorphisms, got {len(autos_nbb)}"
    na = np.vstack([ring, [[2.8, 0.0, 0.0], [3.9, 0.9, 0.0], [5.2, 0.4, 0.0], [6.3, 1.3, 0.0]]])
    nb = na.copy()
    nb[7:, 1] = -nb[7:, 1]
    r_nab, _ = bisy_rmsd(na, nb, autos_nbb)
    assert r_nab > 0.8, f"4W57-like tail flip must be distinguished, got {r_nab}"

    # Test 4: Self lDDT-PLI == 1.0 on synthetic protein-ligand pocket
    ref_hv = np.array([[0.0, 0.0, 3.5], [1.5, 1.0, 3.5], [-1.5, -1.0, 3.5], [3.0, 0.0, 3.5]], dtype=np.float64)
    ref_keys = [("A", 1, "CA"), ("A", 2, "CB"), ("A", 3, "CG"), ("A", 4, "CD")]
    pmap = {k: v for k, v in zip(ref_keys, ref_hv)}
    lddt_self = compute_lddt_pli(pmap, coords_sym, ref_hv, ref_keys, coords_sym)
    assert abs(lddt_self - 1.0) < 1e-6, f"Self lDDT-PLI should be 1.0, got {lddt_self}"

    # Test 5: Synthetic steric clash detection
    pl20, pl22, min_d, _ = compute_clashes(
        np.array([[0.0, 0.0, 0.0]]), np.array([1]), np.array([1]), np.array([[1.5, 0.0, 0.0]])
    )
    assert pl20 == 1 and pl22 == 1 and abs(min_d - 1.5) < 1e-6

    # Test 6: End-to-end showcase CIF & manifest parsing if present in repo
    repo_root = Path(__file__).resolve().parent.parent
    manifest_p = repo_root / "manifests" / "ligand_panel_manifest.json"
    showcase_cif = repo_root / "showcase_structures" / "2oty_blind_altC.cif"
    extra = ""
    if manifest_p.exists():
        m = json.loads(manifest_p.read_text())
        assert len(m) == 8, f"Expected 8 targets in manifest, got {len(m)}"
        extra += f" | manifest=8_targets"
    if showcase_cif.exists():
        st = gemmi.read_structure(str(showcase_cif))
        assert len(st) >= 1 and len(st[0]) >= 2
        extra += f" | showcase_cif=OK"

    print(
        f"SELF_TEST_PASS: sym(autos={len(autos_sym)}, self={r_self:.4f}A, shift={r_shift:.2f}A) | "
        f"DCB(autos={len(autos_dcb)}, flip={r_yac:.2f}A) | "
        f"NBB(autos={len(autos_nbb)}, tail={r_nab:.2f}A) | "
        f"lDDT_self={lddt_self:.4f} | clash_gate=OK{extra}"
    )


def main():
    default_manifest = str(Path(__file__).resolve().parent.parent / "manifests" / "ligand_panel_manifest.json")
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", default=default_manifest)
    ap.add_argument("--data-dir", default=None, help="Base directory for relative paths in manifest (default: manifest parent.parent)")
    ap.add_argument("--target", help="Target name in manifest")
    ap.add_argument("--pred-dir", help="Directory containing *_sample*.cif or *.pdb predictions")
    ap.add_argument("--glob", default="*_sample*.cif", help="Glob pattern inside --pred-dir")
    ap.add_argument("--out-json", help="Output JSON summary path")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    manifest_path = Path(args.manifest).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else manifest_path.parent.parent
    manifest = json.loads(manifest_path.read_text())
    meta = next(m for m in manifest if m["name"] == args.target)
    gt_npz_path = Path(meta["gt_npz"])
    if not gt_npz_path.is_absolute():
        gt_npz_path = data_dir / gt_npz_path
    gt_npz = np.load(gt_npz_path, allow_pickle=True)
    autos = enumerate_automorphisms(gt_npz["lig_elements"], gt_npz["lig_bonds"])
    pose_ids = [str(x) for x in gt_npz["pose_ids"]]

    in_json_path = Path(meta["input_json"])
    if not in_json_path.is_absolute():
        in_json_path = data_dir / in_json_path
    in_json = json.loads(in_json_path.read_text())
    canon_seqs = [e["protein"]["sequence"] for e in in_json["sequences"] if "protein" in e]
    ref_chains = ["A", "B"] if len(canon_seqs) == 2 else [meta["poses"][0]["chain"]]
    gt_cif = data_dir / "ground_truth" / f"{meta['ref_pdb']}.cif"
    ref_hv, ref_keys = extract_ref_heavy_keys(gt_cif, ref_chains, canon_seqs)

    pred_dir = Path(args.pred_dir)
    files = sorted(pred_dir.glob(args.glob))
    if not files:
        files = sorted(pred_dir.glob("*.cif"))
    records = [score_sample(f, gt_npz, meta["ccd"], autos, ref_hv, ref_keys) for f in files]
    summary = cluster_and_summarize(records, pose_ids, autos)
    for r in records:
        r.pop("_lig_glob", None)
    out = {"target": args.target, "pred_dir": str(pred_dir), "summary": summary, "samples": records}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
