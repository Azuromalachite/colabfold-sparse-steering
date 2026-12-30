# Training-Free Cross-Entity Small-Molecule Steering (`steering/`)

This directory contains the minimal CUDA steering patch against `sokrypton/colabfold-cuda` (`386d0dc1`), reproducible evaluation and pocket-discovery scripts, target manifests, verified Stage 0–4 summary JSONs, and 11 `Mol*`/`PyMOL`-ready showcase `.cif` structures.

## Directory Contents

- `patch/colabfold_cuda_steering.patch` — Clean unified diff (`af3/src/steer_hooks.h`, `af3/src/steer_hooks.cu`, and 5 minimal host hooks). All steering flags default to `OFF` (SHA-256 bit-exact baseline parity).
- `scripts/score_ligand_steering.py` — Exact molecular-graph automorphism `BiSyRMSD`, `lDDT-PLI`, steric clash gate, and `Top-1` / `Top-3` cluster medoid scorer (`python3 steering/scripts/score_ligand_steering.py --self-test`).
- `scripts/iterative_pocket_discover.py` — Zero-prior automated sequential pocket discovery driver (`Mode 1-Auto`, Rounds 1 → 2 → 3).
- `scripts/prepare_ligand_panel.py` — Reproducible panel builder downloading RCSB PDB crystal references and preparing AF3 v2 JSONs.
- `manifests/ligand_panel_manifest.json` — Complete 8-system, 19-pose crystallographic target manifest.
- `results/` — Verified Stage 0–4 summary JSONs (`stage1_serca/`, `stage2_localize/`, `stage2_auto_w3/`, `stage2_both150/`, `stage3_blind/`, `stage4_holdout_s56_61/`).
- `showcase_structures/` — 11 top-accuracy `.cif` structures ready to open directly in Mol* or PyMOL.

## Applying the Patch

```bash
git clone https://github.com/sokrypton/colabfold-cuda.git
cd colabfold-cuda
git checkout 386d0dc1
git apply /path/to/colabfold-sparse-steering/steering/patch/colabfold_cuda_steering.patch
./build.sh
```

See [`docs/04_SMALL_MOLECULE_STEERING.md`](../docs/04_SMALL_MOLECULE_STEERING.md) for all environment flags and reproducible recipes.
