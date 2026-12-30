#!/usr/bin/env python3
"""Mode 1-Auto: Zero-Prior Sequential Pocket Discovery Driver (Rounds 1 -> 2 -> 3).

Protocol (zero human pocket labels!):
  - Round 1: Unmasked fold (seeds e.g. 50,51,52,53,54,55, samples=5).
    Take the Top-1 ranked prediction (argmax ranking_score -> <target>.cif),
    extract all protein residues with any heavy atom within <radius> A (default 6.0 A)
    of the predicted ligand -> append to accumulated AF3_STEER_MASK_RES.
  - Round 2: Fold with AF3_STEER_WHERE=<where>, AF3_STEER_MASK_RES=<accumulated>,
    AF3_STEER_REPEL=<repel>, AF3_STEER_DIFF_MAXSTEP=<maxstep>.
    Extract Top-1 ligand's <6.0 A protein contact residues -> append to mask.
  - Round 3 (for 3-pocket ladder e.g. 2BXE Diflunisal): Fold with Round 1 + Round 2 masked!
  - Score EVERY round with score_ligand_steering.py and save full discovery trace JSON!
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_ligand_steering as scorer


def extract_contact_residues(cif_path: Path, ccd: str, radius: float = 6.0):
    """Extract 1-based (chain_letter, res_num) of protein residues within `radius` A of ligand heavy atoms."""
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    lig_pts = []
    for ch in model:
        for res in ch:
            if res.name == ccd:
                for a in res:
                    if a.element.name != "H":
                        lig_pts.append([a.pos.x, a.pos.y, a.pos.z])
    if not lig_pts:
        return []
    lig_arr = np.array(lig_pts, dtype=np.float64)
    contacts = set()
    prot_idx = 0
    for ch in model:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        prot_idx += 1
        ch_let = chr(64 + prot_idx) if prot_idx <= 26 else str(prot_idx)
        for ri, res in enumerate(poly, 1):
            rnum = res.seqid.num if res.seqid.num > 0 else ri
            pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"], dtype=np.float64)
            if len(pts) == 0:
                continue
            dmin = float(np.min(np.linalg.norm(pts[:, None, :] - lig_arr[None, :, :], axis=-1)))
            if dmin < radius:
                contacts.add((ch_let, rnum))
    return sorted(contacts)


def format_mask_spec(contacts_set, multi_chain: bool):
    """Format sorted (chain_letter, res_num) into compact AF3_STEER_MASK_RES spec."""
    by_ch = {}
    for ch, r in sorted(contacts_set):
        by_ch.setdefault(ch, []).append(r)
    parts = []
    for ch, rlist in sorted(by_ch.items()):
        s = sorted(set(rlist))
        a = b = s[0]
        for x in s[1:]:
            if x <= b + 1:
                b = x
            else:
                rng = f"{a}-{b}" if b > a else f"{a}"
                parts.append(f"{ch}:{rng}" if multi_chain else rng)
                a = b = x
        rng = f"{a}-{b}" if b > a else f"{a}"
        parts.append(f"{ch}:{rng}" if multi_chain else rng)
    return ",".join(parts)


def main():
    default_manifest = str(Path(__file__).resolve().parent.parent / "manifests" / "ligand_panel_manifest.json")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", default=default_manifest)
    ap.add_argument("--data-dir", default=None, help="Base directory for relative paths in manifest (default: manifest parent.parent)")
    ap.add_argument("--target", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seeds", default="50,51,52")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--where", type=int, default=2)
    ap.add_argument("--repel", type=float, default=16.0)
    ap.add_argument("--maxstep", type=int, default=80)
    ap.add_argument("--radius", type=float, default=6.0)
    ap.add_argument("--use-shallow16", action="store_true")
    ap.add_argument("--gpu-only", action="store_true", help="Skip full sample scoring on GPU (only extract <6A contacts from Top-1)")
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL extra env var")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else manifest_path.parent.parent
    manifest = json.loads(manifest_path.read_text())
    meta = next(m for m in manifest if m["name"] == args.target)
    input_json = meta["shallow16_json"] if (args.use_shallow16 and meta.get("shallow16_json")) else meta["input_json"]
    input_json_p = Path(input_json) if Path(input_json).is_absolute() else (data_dir / input_json)
    input_json = str(input_json_p)
    in_data = json.loads(input_json_p.read_text())
    n_prot_chains = sum(1 for e in in_data["sequences"] if "protein" in e)
    multi_chain = n_prot_chains > 1

    gt_npz = autos = pose_ids = ref_hv = ref_keys = None
    if not args.gpu_only:
        gt_npz_p = Path(meta["gt_npz"]) if Path(meta["gt_npz"]).is_absolute() else (data_dir / meta["gt_npz"])
        gt_npz = np.load(gt_npz_p, allow_pickle=True)
        autos = scorer.enumerate_automorphisms(gt_npz["lig_elements"], gt_npz["lig_bonds"])
        pose_ids = [str(x) for x in gt_npz["pose_ids"]]
        canon_seqs = [e["protein"]["sequence"] for e in in_data["sequences"] if "protein" in e]
        ref_chains = ["A", "B"] if multi_chain else [meta["poses"][0]["chain"]]
        gt_cif = data_dir / "ground_truth" / f"{meta['ref_pdb']}.cif"
        ref_hv, ref_keys = scorer.extract_ref_heavy_keys(gt_cif, ref_chains, canon_seqs)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    accum_contacts = set()
    trace = {"target": args.target, "rounds": []}

    for rnd in range(1, args.rounds + 1):
        rdir = out_root / f"round{rnd}"
        rdir.mkdir(parents=True, exist_ok=True)
        out_cif = rdir / f"{args.target}.cif"

        env = os.environ.copy()
        for k in list(env.keys()):
            if k.startswith("AF3_STEER_"):
                del env[k]
        for kv in args.extra_env:
            k, v = kv.split("=", 1)
            env[k] = v

        mask_spec = ""
        if rnd > 1 and accum_contacts:
            mask_spec = format_mask_spec(accum_contacts, multi_chain)
            env["AF3_STEER_WHERE"] = str(args.where)
            env["AF3_STEER_MASK_RES"] = mask_spec
            env["AF3_STEER_REPEL"] = str(args.repel)
            env["AF3_STEER_DIFF_MAXSTEP"] = str(args.maxstep)

        cmd = [
            args.bin,
            "--model=openbind0",
            f"--bundle={args.weights}",
            f"--job={input_json}",
            "--recycles=10",
            f"--samples={args.samples}",
            "--steps=200",
            "--approx=2",
            f"--seeds={args.seeds}",
            f"--out={out_cif}",
        ]
        t0 = time.monotonic()
        print(f"[Round {rnd}/{args.rounds}] {args.target} mask_res={mask_spec or 'NONE'}", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.monotonic() - t0
        (rdir / "run.log").write_text(r.stdout + "\n--- STDERR ---\n" + r.stderr)
        if r.returncode != 0:
            raise SystemExit(f"Round {rnd} failed (rc={r.returncode}): {r.stderr[-400:]}")

        # Extract blind <6A contacts from Top-1 ranked prediction (out_cif)
        new_contacts = extract_contact_residues(out_cif, meta["ccd"], radius=args.radius)
        if rnd < args.rounds and not new_contacts:
            raise SystemExit(
                f"Round {rnd} extracted 0 <{args.radius}A contacts for ligand {meta['ccd']} in {out_cif}; "
                "refusing to run next round without an updated pocket mask."
            )
        accum_contacts.update(new_contacts)

        summary = {}
        if not args.gpu_only:
            sample_files = sorted(rdir.glob(f"{args.target}_seed*_sample*.cif"))
            if not sample_files:
                sample_files = sorted(rdir.glob(f"{args.target}_sample*.cif"))
            records = [scorer.score_sample(f, gt_npz, meta["ccd"], autos, ref_hv, ref_keys) for f in sample_files]
            summary = scorer.cluster_and_summarize(records, pose_ids, autos)
            for rec in records:
                rec.pop("_lig_glob", None)
            (rdir / "scores.json").write_text(json.dumps({"round": {"round": rnd, "mask_applied": mask_spec, "elapsed_s": round(dt, 2), "summary": summary}, "samples": records}, indent=2))

        round_info = {
            "round": rnd,
            "elapsed_s": round(dt, 2),
            "mask_applied": mask_spec,
            "n_contacts_extracted": len(new_contacts),
            "summary": summary,
        }
        trace["rounds"].append(round_info)
        print(f"  Round {rnd} done in {dt:.1f}s | extracted {len(new_contacts)} contacts" + (f" | Top1 RMSDs={summary.get('top1_pose_rmsds')}" if summary else ""), flush=True)

    (out_root / "discovery_trace.json").write_text(json.dumps(trace, indent=2))
    print(f"Saved {out_root / 'discovery_trace.json'}", flush=True)


if __name__ == "__main__":
    main()
