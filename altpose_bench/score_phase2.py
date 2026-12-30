#!/usr/bin/env python3
"""Phase 2 Scoring Script (EPYC CPU) — Literature-Grounded Metrics.

Computes:
1. Trunk Distogram Bimodality & Divergence (seed 50):
   - Shannon Entropy H_all & H_D, Minor-Basin Mass M_minor, Log-Odds Polarization,
   - TV, JS divergence, and ConforNets Distogram CDF MSE vs Arm 0 (dense).
2. 3D Dual-State Recall, Precision-Recall-Diversity & Free-Energy Asymmetry (30 samples/arm):
   - EigenFold TM_ens = 0.5*(max TM_A + max TM_B) & Dual-Min TM = min(max TM_A, max TM_B),
   - AlphaFlow Precision, Recall, Diversity (C-alpha lDDT) & RMSF Pearson r vs |x_A - x_B|,
   - BioEmu2 State Log-Population Asymmetry |ln((n_A+0.5)/(n_B+0.5))|,
   - ConforNets success@30(2A), success@30(3A), hit_both(2A), hit_both(3A),
   - Pairwise Global & Mobile-Chain Ca-RMSD, clusters@2A/4A,
   - Pocket-superposed dual-site ligand heavy-atom RMSD (for hsa_dimer_ibp) and
     receptor-aligned ligand pose spread (for hiv1_rt_nvp, 9bt4, 7yf2).
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.stats import pearsonr

BASE = Path(__file__).resolve().parent
RUNS_DIR = BASE / "phase2_runs"
DISTO_DIR = BASE / "phase2_distograms"
OUT_DIR = BASE / "results"


def kabsch_rmsd_tm(P, Q, L_norm=None):
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = U @ D @ Vt
    diff = P0 @ R - Q0
    d2 = np.sum(diff * diff, axis=1)
    rmsd = float(np.sqrt(np.mean(d2)))
    L = L_norm if L_norm is not None else len(P)
    d0 = max(1.24 * max(L - 15, 1) ** (1.0 / 3.0) - 1.8, 0.5)
    tm = float(np.sum(1.0 / (1.0 + d2 / (d0 * d0))) / L)
    return rmsd, tm, (P0 @ R + cQ), R, cP, cQ


def lddt_ca(P, Q, cutoff=15.0):
    """Fast C-alpha lDDT (AlphaFlow / OpenFold standard: thresholds 0.5, 1, 2, 4 A within 15 A)."""
    dQ = cdist(Q, Q)
    dP = cdist(P, P)
    mask = (dQ < cutoff) & (dQ > 1e-6)
    if not np.any(mask):
        return 0.0
    diff = np.abs(dP[mask] - dQ[mask])
    score = 0.25 * (
        np.mean(diff < 0.5) + np.mean(diff < 1.0) + np.mean(diff < 2.0) + np.mean(diff < 4.0)
    )
    return float(score)


def parse_pred_ca_and_ligs(cif_path):
    try:
        import biotite.structure.io.pdbx as pdbx
        cif = pdbx.CIFFile.read(str(cif_path))
        site = cif.block["atom_site"]
        group = site["group_PDB"].as_array()
        atom_id = site["label_atom_id"].as_array()
        comp_id = site["label_comp_id"].as_array()
        asym_id = site["label_asym_id"].as_array()
        seq_id = site["label_seq_id"].as_array()
        elem = site["type_symbol"].as_array() if "type_symbol" in site else None
        x = site["Cartn_x"].as_array().astype(np.float64)
        y = site["Cartn_y"].as_array().astype(np.float64)
        z = site["Cartn_z"].as_array().astype(np.float64)
    except ImportError:
        import gemmi
        blk = gemmi.cif.read_file(str(cif_path)).sole_block()
        tbl = blk.find_mmcif_category("_atom_site.")
        cols = {t.split(".", 1)[1]: i for i, t in enumerate(tbl.tags)}
        group = [r[cols["group_PDB"]] for r in tbl]
        atom_id = [r[cols["label_atom_id"]] for r in tbl]
        comp_id = [r[cols["label_comp_id"]] for r in tbl]
        asym_id = [r[cols["label_asym_id"]] for r in tbl]
        seq_id = [r[cols["label_seq_id"]] for r in tbl]
        elem = [r[cols["type_symbol"]] for r in tbl] if "type_symbol" in cols else None
        x = np.array([float(r[cols["Cartn_x"]]) for r in tbl], dtype=np.float64)
        y = np.array([float(r[cols["Cartn_y"]]) for r in tbl], dtype=np.float64)
        z = np.array([float(r[cols["Cartn_z"]]) for r in tbl], dtype=np.float64)

    by_chain = defaultdict(dict)
    chain_order = []
    ligs = defaultdict(dict)
    for i in range(len(group)):
        g = str(group[i])
        a = str(atom_id[i])
        ch = str(asym_id[i])
        if g == "ATOM" and a in ("CA", "C4'"):
            try:
                sid = int(seq_id[i])
            except (ValueError, TypeError):
                continue
            if ch not in by_chain:
                chain_order.append(ch)
            by_chain[ch][sid] = np.array([x[i], y[i], z[i]], dtype=np.float64)
        elif g == "HETATM":
            if elem is not None and str(elem[i]).upper() == "H":
                continue
            comp = str(comp_id[i])
            if comp in ("HOH", "WAT"):
                continue
            ligs[(ch, comp)][a] = np.array([x[i], y[i], z[i]], dtype=np.float64)

    chains = []
    all_coords = []
    for ch in chain_order:
        sids = sorted(by_chain[ch].keys())
        arr = np.stack([by_chain[ch][s] for s in sids])
        chains.append((ch, arr))
        all_coords.append(arr)
    return chains, (np.concatenate(all_coords, axis=0) if all_coords else np.zeros((0, 3))), ligs


def score_target_arm(args):
    if len(args) == 5:
        precision, arm, target_meta, runs_dir, base_dir = args
        runs_dir = Path(runs_dir)
        base_dir = Path(base_dir)
    else:
        precision, arm, target_meta = args
        runs_dir = RUNS_DIR
        base_dir = BASE
    tname = target_meta["name"]
    eval_mode = target_meta["eval_mode"]

    samples = []
    for seed in range(50, 56):
        pdir = runs_dir / precision / f"{arm}-s{seed}" / "pred" / tname
        if not pdir.is_dir():
            continue
        found = sorted(pdir.glob(f"{tname}_seed{seed}_sample*.cif"))
        if not found:
            found = sorted(pdir.glob(f"{tname}_sample*.cif"))
        for k, fp in enumerate(found):
            samples.append((seed, k, fp))

    if not samples:
        return (precision, arm, tname, None)

    parsed = []
    for seed, k, fp in samples:
        try:
            chains, all_ca, ligs = parse_pred_ca_and_ligs(fp)
            if len(all_ca) >= 10:
                parsed.append((seed, k, chains, all_ca, ligs))
        except Exception:
            continue
    if not parsed:
        return (precision, arm, tname, None)

    n_samp = len(parsed)
    min_len = min(len(p[3]) for p in parsed)
    coords_all = np.stack([p[3][:min_len] for p in parsed])
    mat_global = np.zeros((n_samp, n_samp), dtype=np.float64)
    within_g, cross_g = [], []
    for i in range(n_samp):
        for j in range(i + 1, n_samp):
            r, _, _, _, _, _ = kabsch_rmsd_tm(coords_all[i], coords_all[j])
            mat_global[i, j] = mat_global[j, i] = r
            if parsed[i][0] == parsed[j][0]:
                within_g.append(r)
            cross_g.append(r)

    # RMSF after aligning all samples to sample 0
    aligned_stack = [coords_all[0]]
    for i in range(1, n_samp):
        _, _, al, _, _, _ = kabsch_rmsd_tm(coords_all[i], coords_all[0])
        aligned_stack.append(al)
    aligned_stack = np.stack(aligned_stack)
    mean_pos = aligned_stack.mean(axis=0)
    rmsf_per_res = np.sqrt(np.mean(np.sum((aligned_stack - mean_pos) ** 2, axis=-1), axis=0))

    # AlphaFlow Diversity = E_{i != j}[1 - lDDT_Ca(y_i, y_j)] (subsample up to 45 pairs if huge L for speed)
    div_vals = []
    pair_list = [(i, j) for i in range(n_samp) for j in range(i + 1, n_samp)]
    if len(pair_list) > 60 and min_len > 600:
        step = max(1, len(pair_list) // 60)
        pair_list_sub = pair_list[::step]
    else:
        pair_list_sub = pair_list
    for i, j in pair_list_sub:
        div_vals.append(1.0 - lddt_ca(coords_all[i], coords_all[j]))

    spread = {
        "n_samples": n_samp,
        "global_within_mean": float(np.mean(within_g)) if within_g else None,
        "global_cross_mean": float(np.mean(cross_g)) if cross_g else 0.0,
        "global_cross_p90": float(np.percentile(cross_g, 90)) if cross_g else 0.0,
        "global_cross_max": float(np.max(cross_g)) if cross_g else 0.0,
        "rmsf_mean": float(np.mean(rmsf_per_res)),
        "rmsf_p90": float(np.percentile(rmsf_per_res, 90)),
        "aflow_diversity_lddt": float(np.mean(div_vals)) if div_vals else 0.0,
    }
    if len(cross_g) > 0:
        Z = linkage(squareform(mat_global, checks=False), method="complete")
        spread["clusters_2A"] = int(len(set(fcluster(Z, t=2.0, criterion="distance"))))
        spread["clusters_4A"] = int(len(set(fcluster(Z, t=4.0, criterion="distance"))))

    # Mobile-chain RMSD if multi-chain
    if len(parsed[0][2]) > 1:
        ref_ci = max(range(len(parsed[0][2])), key=lambda idx: len(parsed[0][2][idx][1]))
        mob_cis = [idx for idx in range(len(parsed[0][2])) if idx != ref_ci]
        mat_mob = np.zeros((n_samp, n_samp), dtype=np.float64)
        cross_m = []
        for i in range(n_samp):
            for j in range(i + 1, n_samp):
                Pi = parsed[i][2][ref_ci][1]
                Pj = parsed[j][2][ref_ci][1]
                L0 = min(len(Pi), len(Pj))
                _, _, _, R, cP, cQ = kabsch_rmsd_tm(Pi[:L0], Pj[:L0])
                mi = np.concatenate([parsed[i][2][c][1] for c in mob_cis], axis=0)
                mj = np.concatenate([parsed[j][2][c][1] for c in mob_cis], axis=0)
                Lm = min(len(mi), len(mj))
                diff = ((mi[:Lm] - cP) @ R + cQ) - mj[:Lm]
                mr = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
                mat_mob[i, j] = mat_mob[j, i] = mr
                cross_m.append(mr)
        if cross_m:
            spread["mobile_cross_mean"] = float(np.mean(cross_m))
            spread["mobile_cross_max"] = float(np.max(cross_m))
            Zm = linkage(squareform(mat_mob, checks=False), method="complete")
            spread["mobile_clusters_4A"] = int(len(set(fcluster(Zm, t=4.0, criterion="distance"))))

    # Receptor-aligned ligand pose spread (for any target with ligands)
    shared_lig_keys = set(parsed[0][4].keys())
    for p in parsed[1:]:
        shared_lig_keys &= set(p[4].keys())
    if shared_lig_keys:
        lig_cross = []
        for lkey in sorted(shared_lig_keys):
            atom_names = sorted(set.intersection(*[set(p[4][lkey].keys()) for p in parsed]))
            if len(atom_names) < 3:
                continue
            lcoords = np.stack([np.stack([p[4][lkey][a] for a in atom_names]) for p in parsed])
            for i in range(n_samp):
                for j in range(i + 1, n_samp):
                    _, _, _, R, cP, cQ = kabsch_rmsd_tm(coords_all[i], coords_all[j])
                    li_al = (lcoords[i] - cP) @ R + cQ
                    lr = float(np.sqrt(np.mean(np.sum((li_al - lcoords[j]) ** 2, axis=1))))
                    lig_cross.append(lr)
        if lig_cross:
            spread["ligand_cross_mean"] = float(np.mean(lig_cross))
            spread["ligand_cross_max"] = float(np.max(lig_cross))

    # 2-State Ground Truth Scoring
    dual = None
    gt_npz_raw = target_meta.get("gt_npz")
    gt_npz_path = None
    if gt_npz_raw:
        p_cand = Path(gt_npz_raw)
        gt_npz_path = p_cand if p_cand.is_absolute() else (base_dir / p_cand)
        if not gt_npz_path.exists() and p_cand.exists():
            gt_npz_path = p_cand
    if eval_mode == "dual_site_ligand" and gt_npz_path and gt_npz_path.exists():
        gt = np.load(gt_npz_path)
        prot_ca = gt["prot_ca"]
        prot_idx = gt["prot_idx"]
        lig_site_a = gt["lig_site_a"]
        lig_site_b = gt["lig_site_b"]
        lig_atoms = [str(a) for a in gt["lig_atom_names"]]
        ccd = target_meta.get("ligand_ccd", "IBP")

        rA_list, rB_list = [], []
        for _, _, chains, _, ligs in parsed:
            ibp_ligs = [v for k, v in ligs.items() if k[1] == ccd]
            prot_xforms = []
            for _, ch_ca in chains:
                if len(ch_ca) <= prot_idx.max():
                    continue
                _, _, _, R, cP, cQ = kabsch_rmsd_tm(ch_ca[prot_idx], prot_ca)
                prot_xforms.append((R, cP, cQ))
            # Assign each predicted ligand copy to its single nearest protomer (avoids dimer double-counting)
            for lv in ibp_ligs:
                if not all(a in lv for a in lig_atoms):
                    continue
                lc = np.stack([lv[a] for a in lig_atoms])
                best_pair = None
                best_d = 25.0
                for R, cP, cQ in prot_xforms:
                    lc_al = (lc - cP) @ R + cQ
                    dA = float(np.linalg.norm(lc_al.mean(0) - lig_site_a.mean(0)))
                    dB = float(np.linalg.norm(lc_al.mean(0) - lig_site_b.mean(0)))
                    d_min = min(dA, dB)
                    if d_min < best_d:
                        best_d = d_min
                        rA = float(np.sqrt(np.mean(np.sum((lc_al - lig_site_a) ** 2, axis=1))))
                        rB = float(np.sqrt(np.mean(np.sum((lc_al - lig_site_b) ** 2, axis=1))))
                        best_pair = (rA, rB)
                if best_pair is not None:
                    rA_list.append(best_pair[0])
                    rB_list.append(best_pair[1])
        if rA_list:
            rA_arr = np.array(rA_list)
            rB_arr = np.array(rB_list)
            min_rA, min_rB = float(rA_arr.min()), float(rB_arr.min())
            n_A = int(np.sum(rA_arr < rB_arr))
            n_B = int(np.sum(rB_arr <= rA_arr))
            dual = {
                "n_eval_units": len(rA_arr),
                "min_rmsd_A": min_rA,
                "min_rmsd_B": min_rB,
                "dual_max_min_rmsd": max(min_rA, min_rB),
                "n_closer_A": n_A,
                "n_closer_B": n_B,
                "bioemu_log_asym": float(abs(math.log((n_A + 0.5) / (n_B + 0.5)))),
                "hit_both_2A": bool(min_rA < 2.0 and min_rB < 2.0),
                "hit_both_3A": bool(min_rA < 3.0 and min_rB < 3.0),
                "hit_both": bool(min_rA < 3.5 and min_rB < 3.5),
            }

    elif gt_npz_path and gt_npz_path.exists():
        gt = np.load(gt_npz_path)
        P_A = gt["coords_a"]
        P_B = gt["coords_b"]
        idx = gt["aligned_idx"]
        inter_rmsd = float(target_meta.get("inter_state_rmsd", 6.0))
        tau = max(3.0, 0.35 * inter_rmsd)

        # Experimental per-residue displacement |x_A - x_B| after aligning A to B
        _, _, P_A_on_B, _, _, _ = kabsch_rmsd_tm(P_A, P_B)
        exp_disp = np.linalg.norm(P_A_on_B - P_B, axis=-1)

        rmsd_A_list, rmsd_B_list = [], []
        tm_A_list, tm_B_list = [], []
        lddt_A_list, lddt_B_list = [], []

        if eval_mode == "complex":
            L_norm = int(target_meta["n_tokens"])
            for _, _, chains, all_ca, _ in parsed:
                if len(all_ca) <= idx.max():
                    continue
                pred_sub = all_ca[idx]
                rA, tA, _, _, _, _ = kabsch_rmsd_tm(pred_sub, P_A, L_norm=L_norm)
                rB, tB, _, _, _, _ = kabsch_rmsd_tm(pred_sub, P_B, L_norm=L_norm)
                lA = lddt_ca(pred_sub, P_A)
                lB = lddt_ca(pred_sub, P_B)
                # Homodimer chain-permutation invariance
                if len(chains) == 2 and len(chains[0][1]) == len(chains[1][1]):
                    swapped = np.concatenate([chains[1][1], chains[0][1]], axis=0)[idx]
                    rA2, tA2, _, _, _, _ = kabsch_rmsd_tm(swapped, P_A, L_norm=L_norm)
                    rB2, tB2, _, _, _, _ = kabsch_rmsd_tm(swapped, P_B, L_norm=L_norm)
                    lA2 = lddt_ca(swapped, P_A)
                    lB2 = lddt_ca(swapped, P_B)
                    if rA2 < rA:
                        rA, tA, lA = rA2, tA2, lA2
                    if rB2 < rB:
                        rB, tB, lB = rB2, tB2, lB2
                rmsd_A_list.append(rA)
                rmsd_B_list.append(rB)
                tm_A_list.append(tA)
                tm_B_list.append(tB)
                lddt_A_list.append(lA)
                lddt_B_list.append(lB)
        else:
            eval_chains = set(target_meta.get("eval_chains", []))
            for _, _, chains, _, _ in parsed:
                for ch_id, ch_ca in chains:
                    if eval_chains and ch_id not in eval_chains:
                        continue
                    if len(ch_ca) <= idx.max():
                        continue
                    pred_sub = ch_ca[idx]
                    rA, tA, _, _, _, _ = kabsch_rmsd_tm(pred_sub, P_A, L_norm=len(ch_ca))
                    rB, tB, _, _, _, _ = kabsch_rmsd_tm(pred_sub, P_B, L_norm=len(ch_ca))
                    lddt_A_list.append(lddt_ca(pred_sub, P_A))
                    lddt_B_list.append(lddt_ca(pred_sub, P_B))
                    rmsd_A_list.append(rA)
                    rmsd_B_list.append(rB)
                    tm_A_list.append(tA)
                    tm_B_list.append(tB)

        if rmsd_A_list:
            rA_arr = np.array(rmsd_A_list)
            rB_arr = np.array(rmsd_B_list)
            tA_arr = np.array(tm_A_list)
            tB_arr = np.array(tm_B_list)
            lA_arr = np.array(lddt_A_list)
            lB_arr = np.array(lddt_B_list)

            min_rA, min_rB = float(rA_arr.min()), float(rB_arr.min())
            max_tA, max_tB = float(tA_arr.max()), float(tB_arr.max())
            n_closer_A = int(np.sum(rA_arr < rB_arr))
            n_closer_B = int(np.sum(rB_arr <= rA_arr))
            frac_A = float(n_closer_A / len(rA_arr))

            # AlphaFlow Precision & Recall (C-alpha lDDT)
            aflow_prec = float(np.mean(np.maximum(lA_arr, lB_arr)))
            aflow_rec = float(0.5 * (np.max(lA_arr) + np.max(lB_arr)))

            # RMSF Pearson r vs |x_A - x_B| (for complex mode where idx maps into rmsf_per_res)
            rmsf_r = None
            if eval_mode == "complex" and idx.max() < len(rmsf_per_res):
                pred_rmsf = rmsf_per_res[idx]
                if np.std(pred_rmsf) > 1e-6 and np.std(exp_disp) > 1e-6:
                    rmsf_r = float(pearsonr(pred_rmsf, exp_disp)[0])

            dual = {
                "n_eval_units": len(rA_arr),
                "min_rmsd_A": min_rA,
                "min_rmsd_B": min_rB,
                "dual_max_min_rmsd": max(min_rA, min_rB),
                "max_tm_A": max_tA,
                "max_tm_B": max_tB,
                "tm_ens": float(0.5 * (max_tA + max_tB)),
                "dual_min_tm": min(max_tA, max_tB),
                "aflow_precision": aflow_prec,
                "aflow_recall": aflow_rec,
                "rmsf_pearson_r": rmsf_r,
                "n_closer_A": n_closer_A,
                "n_closer_B": n_closer_B,
                "frac_closer_A": frac_A,
                "bioemu_log_asym": float(abs(math.log((n_closer_A + 0.5) / (n_closer_B + 0.5)))),
                "tau_A": float(tau),
                "hit_both_2A": bool(min_rA < 2.0 and min_rB < 2.0),
                "hit_both_3A": bool(min_rA < 3.0 and min_rB < 3.0),
                "hit_both": bool(min_rA < tau and min_rB < tau),
            }

    return (precision, arm, tname, {"spread": spread, "dual": dual})


def run_self_test():
    """Standalone unit test for Kabsch RMSD/TM-score, C-alpha lDDT, and targets_manifest.json."""
    rng = np.random.default_rng(42)
    P = rng.normal(0.0, 10.0, size=(120, 3))
    # Random rigid rotation + translation
    A = rng.normal(size=(3, 3))
    Q_mat, _ = np.linalg.qr(A)
    if np.linalg.det(Q_mat) < 0:
        Q_mat[:, 0] *= -1
    P_rot = P @ Q_mat + np.array([12.5, -7.3, 4.1])

    rmsd0, tm0, _, _, _, _ = kabsch_rmsd_tm(P_rot, P)
    assert rmsd0 < 1e-6 and abs(tm0 - 1.0) < 1e-6, f"Rigid invariance failed: rmsd={rmsd0}, tm={tm0}"

    lddt0 = lddt_ca(P_rot, P)
    assert abs(lddt0 - 1.0) < 1e-6, f"lDDT rigid invariance failed: {lddt0}"

    P_pert = P + rng.normal(0.0, 3.0, size=P.shape)
    rmsd1, tm1, _, _, _, _ = kabsch_rmsd_tm(P_pert, P)
    lddt1 = lddt_ca(P_pert, P)
    assert rmsd1 > 2.0 and tm1 < 0.8 and lddt1 < 0.8, f"Perturbation check failed: {rmsd1}, {tm1}, {lddt1}"

    manifest_p = Path(__file__).resolve().parent / "targets_manifest.json"
    extra = ""
    if manifest_p.exists():
        m = json.loads(manifest_p.read_text())
        assert len(m) == 21, f"Expected 21 targets in targets_manifest.json, got {len(m)}"
        extra = f" | manifest=21_targets"

    print(
        f"ALTPOSE_SELF_TEST_PASS: rigid(rmsd={rmsd0:.6f}, tm={tm0:.4f}, lddt={lddt0:.4f}) | "
        f"perturbed(rmsd={rmsd1:.2f}A, tm={tm1:.3f}, lddt={lddt1:.3f}){extra}"
    )


def main():
    global BASE, RUNS_DIR, DISTO_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Score multi-state AltPose benchmark predictions.")
    ap.add_argument("--self-test", action="store_true", help="Run standalone unit tests and exit")
    ap.add_argument("--data-dir", default=str(BASE), help="Benchmark root directory")
    ap.add_argument("--manifest", default=None, help="Path to targets_manifest.json")
    ap.add_argument("--runs-dir", default=None, help="Directory with predicted structures")
    ap.add_argument("--disto-dir", default=None, help="Directory with trunk distogram summaries")
    ap.add_argument("--out-dir", default=None, help="Output directory for JSON/MD summaries")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    BASE = Path(args.data_dir).resolve()
    RUNS_DIR = Path(args.runs_dir).resolve() if args.runs_dir else (BASE / "phase2_runs")
    DISTO_DIR = Path(args.disto_dir).resolve() if args.disto_dir else (BASE / "phase2_distograms")
    OUT_DIR = Path(args.out_dir).resolve() if args.out_dir else (BASE / "results")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p = Path(args.manifest).resolve() if args.manifest else (BASE / "targets_manifest.json")
    manifest = json.loads(manifest_p.read_text())
    arms = ["og_16a0", "dense", "c354_sparse", "c354_perqt", "c354_unfreeze", "c354_aggr"]
    precisions = sorted([p.name for p in RUNS_DIR.iterdir() if p.is_dir()]) if RUNS_DIR.is_dir() else ["8a2"]

    disto_all = defaultdict(dict)
    if DISTO_DIR.is_dir():
        for pdir in sorted(DISTO_DIR.iterdir()):
            if not pdir.is_dir():
                continue
            for fp in sorted(pdir.glob("*_disto_summary.json")):
                obj = json.loads(fp.read_text())
                disto_all[pdir.name][obj["target"]] = obj

    jobs = [(prec, arm, m, str(RUNS_DIR), str(BASE)) for prec in precisions for arm in arms for m in manifest]
    struct_all = defaultdict(lambda: defaultdict(dict))
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(score_target_arm, j) for j in jobs]
        for fut in as_completed(futs):
            prec, arm, tname, res = fut.result()
            if res is not None:
                struct_all[prec][tname][arm] = res

    out = {"distograms": disto_all, "structures": struct_all}
    (OUT_DIR / "phase2_results.json").write_text(json.dumps(out, indent=2))

    md = ["# Phase 2 Multi-State & Alt-Pose Benchmark Report (`altpose_bench`)\n"]
    all_precs = sorted(set(disto_all.keys()) | set(struct_all.keys()))
    for prec in all_precs:
        md.append(f"## Precision / Run Group: `{prec}`\n")
        if prec in disto_all:
            md.append("### 1. Trunk Distogram Bimodality & Divergence (`seed 50`, zero diffusion noise)\n")
            md.append("| Target | Len | Arm | $H_{\\text{all}}$ | $H_{\\mathcal{D}}$ | $M_{\\text{minor}}$ | $|\\ln(P_A/P_B)|$ | TV vs OG | TV vs Dense | JS vs Dense | CDF MSE($\\mathcal{D}_{AB}$) |")
            md.append("|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in manifest:
                t = m["name"]
                if t not in disto_all[prec]:
                    continue
                d_arms = disto_all[prec][t].get("arms", {})
                for arm in arms:
                    if arm not in d_arms:
                        continue
                    v = d_arms[arm]
                    md.append(
                        f"| `{t}` | {m['n_tokens']} | `{arm}` | "
                        f"{v.get('mean_entropy_all', float('nan')):.4f} | "
                        f"{v.get('H_dab', float('nan')):.4f} | "
                        f"{v.get('M_minor', float('nan')):.4f} | "
                        f"{v.get('log_odds_pol', float('nan')):.3f} | "
                        f"{v.get('tv_vs_og_all', 0.0):.5f} | "
                        f"{v.get('tv_vs_dense_all', 0.0):.5f} | "
                        f"{v.get('js_vs_dense_all', 0.0):.5f} | "
                        f"{v.get('cdf_mse_vs_dense_dab', 0.0):.6f} |"
                    )
            md.append("")

        if prec in struct_all:
            md.append("### 2. 3D Dual-State Recall, AlphaFlow P/R/D & BioEmu2 Asymmetry (`s50..s55`)\n")
            md.append("| Target | Len | Arm | N | minRMSD A/B (A) | TM_ens / DualMin | AFlow P / R / Div | RMSF r | A:B (LogAsym) | HitBoth | Global RMSD (mean/max, cl@2/4A) |")
            md.append("|:---|---:|:---|---:|:---|:---|:---|---:|:---:|:---:|:---|")
            for m in manifest:
                t = m["name"]
                if t not in struct_all[prec]:
                    continue
                for arm in arms:
                    if arm not in struct_all[prec][t]:
                        continue
                    s = struct_all[prec][t][arm]["spread"]
                    du = struct_all[prec][t][arm]["dual"]
                    if du and "tm_ens" in du:
                        r_str = f"{du['min_rmsd_A']:.2f}/{du['min_rmsd_B']:.2f}"
                        tm_str = f"{du['tm_ens']:.3f} / {du['dual_min_tm']:.3f}"
                        prd_str = f"{du['aflow_precision']:.3f}/{du['aflow_recall']:.3f}/{s['aflow_diversity_lddt']:.3f}"
                        rr_str = f"{du['rmsf_pearson_r']:.2f}" if du.get("rmsf_pearson_r") is not None else "-"
                        ab_str = f"{du['n_closer_A']}:{du['n_closer_B']} ({du['bioemu_log_asym']:.2f})"
                        hb_str = "YES" if du["hit_both"] else "no"
                    elif du:
                        r_str = f"{du['min_rmsd_A']:.2f}/{du['min_rmsd_B']:.2f}"
                        tm_str = "lig-dual"
                        prd_str = f"-/-/{s['aflow_diversity_lddt']:.3f}"
                        rr_str = "-"
                        ab_str = f"{du['n_closer_A']}:{du['n_closer_B']} ({du['bioemu_log_asym']:.2f})"
                        hb_str = "YES" if du["hit_both"] else "no"
                    else:
                        r_str = tm_str = rr_str = ab_str = hb_str = "-"
                        prd_str = f"-/-/{s['aflow_diversity_lddt']:.3f}"
                    g_str = f"{s['global_cross_mean']:.2f}/{s['global_cross_max']:.2f} ({s.get('clusters_2A',0)}/{s.get('clusters_4A',0)})"
                    md.append(
                        f"| `{t}` | {m['n_tokens']} | `{arm}` | {s['n_samples']} | "
                        f"{r_str} | {tm_str} | {prd_str} | {rr_str} | {ab_str} | {hb_str} | {g_str} |"
                    )
            md.append("")

    (OUT_DIR / "PHASE2_REPORT.md").write_text("\n".join(md))
    print(f"Wrote {OUT_DIR / 'PHASE2_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
