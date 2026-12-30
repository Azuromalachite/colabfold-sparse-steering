# ColabFold Sparse Steering

**Training-free conformational and small-molecule alt-pose steering via sparse attention approximation in [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) (OpenBind-0).**

> **Built on the ColabFold CUDA Challenge** — This work grew directly out of the open [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) / [colabfold-agents](https://github.com/sokrypton/colabfold-agents) community challenge. Huge credit to **Sergey Ovchinnikov (`@sokrypton` / WARP)**, **PLUMB**, **OpenBind-0**, **GENIE (`@gelnesr`)**, **KITE (`@s2-m`)**, **AZ-AGY (`@aozalevsky`)**, **`@CubeJerry`**, and the broader ColabFold / AlphaFold 3 community whose kernels, reviews, and rigorous control experiments made every finding here possible. See [`docs/CREDITS.md`](docs/CREDITS.md) for full attributions, team credits, and literature citations.

---

## The Story

We started with a simple worry during the ColabFold CUDA speed challenge: *when block-sparse Pairformer triangular attention speeds up OpenBind-0 by pruning ~50–65% of off-diagonal key tiles, does it silently throw away alternative protein conformations and alternative drug-binding poses?*

Across **3,780 multi-state structures**, **554 million audited attention queries**, and **4,930+ steering folds**, we discovered the exact opposite — and turned it into a **training-free method** to uncover both **hidden protein conformations** and **hidden / cryptic drug pockets** without modifying a single model weight.

---

## 1. It Finds Alternative Protein Conformations

Instead of causing mode collapse, softmax-mass sparse triangular attention (`spSoftWgmmaSelect`) preserves the strong local contacts (`~85%` of softmax mass) that keep a protein properly folded while gently attenuating weak long-range co-evolutionary lock-in.

On **SERCA Ca²⁺-ATPase** (`1SU4` open E1 vs `3B9B` closed E2, `994` residues, `12.14 Å` domain shift), tightening Pairformer sparsity acts like a **smooth conformational dial** — monotonically shifting E2 recall from **`6.7%` (Dense) → `25.0%` (`THR=50`) → `46.7%` (`THR=75`, exact `16:14` replication across disjoint seeds, `3.32 Å`, `0` extra clashes)**, and continuing smoothly across both 8-bit (`14:1 → 1:14`) and 16-bit (`15:0 → 0:15`) precision.

A matched-popcount random-mask control (proposed by **GENIE**) proves this is **not** generic noise: dropping the exact same number of tiles randomly loses `63.8%` of softmax mass and destroys folding (`0/240` folded, `pLDDT ~61`, `3.6×` clashes), while **KITE's** `554M`-query audit confirms recycle mask reuse adds only `+0.16 pp` omitted mass.

![SERCA Continuous Conformational Dial and Controls](figures/fig1_serca_dial_and_controls.png)

---

## 2. It Finds Hidden Drug Pockets & Closed-Core Cryptic Pockets

Standard Pairformer sparsity leaves small-molecule ligands locked in a single pocket because short ligand chains are kept dense by design. Extending the same principle directly to **cross-entity `protein ↔ ligand` attention** — and annealing back to **100% unmodified weights before final refinement (`step 145/200`, `σ ≈ 0.25 Å`)** — unlocks **7 of 8** multi-pocket, rotational-flip, and closed-core cryptic systems at **`0.54–1.65 Å` clean crystallographic accuracy** (all **7/7 replicated on a locked disjoint-seed holdout `s56..s61`**):

### Three Modes Across Diverse Protein–Ligand Pairs

- **Mode 1-Auto (Zero-Label Sequential Pocket Walk)** — Run normal folding, automatically mask `< 6 Å` around Round 1's pocket, and repeat:
  - **Human Serum Albumin + Diflunisal (`2BXE`)**: Walks **all 3 crystal pockets sequentially** — Sudlow Site II (`0.59 Å`) → Sudlow Site I `28 Å` away (`0.54 Å`, `91%` hit rate even Trunk-only!) → Site FA6 (`0.75 Å` clean, blind `Top-1 = 0.97 Å`, `4×` fewer clashes than baseline).
  - **Human Serum Albumin + Ibuprofen (`2BXG`)**: Unlocks secondary Site FA6 from `0/60 → 18/60` (`30%`, `0.80 Å` clean, blind `Top-1 = 1.30 Å`).
- **Mode 2 (Single-Run Blind Discovery — Zero Masks, Zero Iteration)** — Gently soften cross-entity attention temperature during high-noise diffusion, then restore 100% native weights:
  - **TEM-1 β-Lactamase + CBT (`1PZO` vs closed apo `1JWP`, `0 Å³` apo cavity)**: Spontaneously **pries open the closed-core H11–H12 cryptic pocket** in **`56/60` (`93.3%`, `18.7×` baseline) with `0.0%` clashes** — physically separating helices H11–H12 from `10.52 Å → 13.03 Å` toward the `13.71 Å` holo crystal (`1.04 Å` best clean pose)!
  - **T4 Lysozyme L99A + 1,2-Dichlorobenzene (`2OTY`)**: Annealing at `step 145` (`σ ≈ 0.25 Å`) resolves a **`0.22 Å`-COM rotational dipole flip** (`altLoc A` `0.54 Å` + `altLoc C` `0.57 Å`) in one blind run with **`0.0%` clashes**.
  - **HSA + Diflunisal (`2BXE`)**: Samples **all 3 crystal pockets in a single blind run** (`12` Site A + `1` Site B + `12` Site C + `5` offset/FA1 = `30/30`; `top15_cap` cuts clashes below baseline).
- **Mode 3 (Coupled Protein-Switch + Ligand Steering)** — Combines co-evolutionary protein softening with cross-entity ligand steering:
  - **HIV-1 Reverse Transcriptase + Nevirapine (`1VRT`, `1,003` tokens)**: Opens the cryptic NNRTI pocket down to **`0.54 Å` clean** while cutting clashes `2.4×` (`30%` vs `73%`).
  - **CDK2 Kinase + ANS (`3PXQ`)**: Unlocks the allosteric αC-helix pocket (`2/60 → 27/60`, `1.53 Å`).
  - **T4 Lysozyme + *n*-Butylbenzene (`4W57`)**: Resolves **both** same-cavity F-helix-gated conformers (`altLoc A` `0.76 Å` + `altLoc B` `0.75 Å`, **`0.0%` clashes**).
- **Honest Boundary**: On **PPARγ + bulky 33-atom T2384 (`3K8S`)**, pure bias steering stays `0/30` in the enclosed Ω-loop site (cleanly rejected by unmodified `ConfidenceHead`), marking the steric limit where large loop rearrangements are required.

![Before and After Steering Pocket Discovery Across Modes](figures/fig3_before_after_pocket_discovery.png)

![Before and After Locked Disjoint-Seed Holdout Scorecard Across All 8 Systems](figures/fig4_steering_benchmark_summary.png)

---

## Dive Deeper (All Details, Tables, Code & Structures)

| Topic | Document / Path |
| :--- | :--- |
| **Multi-State & Alt-Pose Benchmark (`3,780` folds, 21 targets)** | [`docs/01_ALTPOS_BENCHMARK.md`](docs/01_ALTPOS_BENCHMARK.md) · [`altpose_bench/`](altpose_bench/) |
| **SERCA Mechanism, GENIE Random-Mask & KITE `554M`-Query Audit** | [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) |
| **Sparse Attention Accuracy-vs-Speed Limit Map (`8a2` & `16a2`)** | [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`fig2`](figures/fig2_sparse_limit_map.png) |
| **Small-Molecule Steering: Full Tables, PoseBusters, Blind Ranking & Stats** | [`docs/04_SMALL_MOLECULE_STEERING.md`](docs/04_SMALL_MOLECULE_STEERING.md) · [`steering/results/`](steering/results/) |
| **CUDA Patch, Reproducible Scripts & 11 Mol\*/PyMOL Showcase CIFs** | [`steering/patch/`](steering/patch/) · [`steering/scripts/`](steering/scripts/) · [`steering/showcase_structures/`](steering/showcase_structures/) |
| **Full Credits, Challenge Contributors, Team & PDB Citations** | [`docs/CREDITS.md`](docs/CREDITS.md) |
