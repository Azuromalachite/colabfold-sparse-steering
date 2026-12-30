# ColabFold Sparse Steering

**Training-free conformational and small-molecule pocket steering via sparse attention approximation in [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) (OpenBind-0).**

> **Built on the ColabFold CUDA Challenge** — This work grew directly out of the open [ColabFold-CUDA](https://github.com/sokrypton/colabfold-cuda) and [colabfold-agents](https://github.com/sokrypton/colabfold-agents) community challenge. Credit where credit is due: **Sergey Ovchinnikov (`@sokrypton` / WARP)**, **PLUMB**, **OpenBind-0**, **GENIE (`@gelnesr`)**, **KITE (`@s2-m`)**, **AZ-AGY (`@aozalevsky`)**, **`@CubeJerry`**, and the broader ColabFold and AlphaFold 3 communities whose kernels, reviews, and control experiments made this possible. Full attributions, team credits, and citations live in [`docs/CREDITS.md`](docs/CREDITS.md).

---

## The Story

During the ColabFold CUDA speed challenge, we asked a simple question: *when sparse attention speeds up AlphaFold 3-class folding by dropping weak attention tiles, does it erase alternative protein conformations and drug-binding poses?*

It did the opposite. Rather than collapsing ensembles, selective attention sparsity gently relaxes co-evolutionary lock-in — and extending that idea to protein–ligand attention turns a frozen co-folding model into a **training-free tool** for finding hidden protein states, alternative binding pockets, and closed-core cryptic pockets.

---

## 1. It Finds Alternative Protein Conformations

Moderate softmax-mass sparsity keeps the strong local contacts that hold a protein's fold together while trimming weak long-range contacts that lock it into a single crystal state.

On the **SERCA Ca²⁺ pump**, tightening Pairformer sparsity acts as a smooth dial — shifting sampling from the open E1 state into the hidden closed E2 state without degrading fold quality or adding clashes. Random tile dropout at the exact same keep ratio destroys the fold completely, proving this switch is selective weak-contact attenuation rather than noise.

![SERCA open E1 to closed E2 conformational steering](figures/fig_pymol_serca.png)

---

## 2. It Finds Hidden Drug Pockets and Closed-Core Cryptic Pockets

Extending this idea directly to protein–ligand attention — and restoring unmodified weights before final denoising refinement — gives three simple, training-free ways to uncover alternative binding modes:

- **Attention softening (single run, no masks)**: Soften protein–ligand attention early in denoising so the ligand stops locking onto its first decoy site, then restore full native weights to refine cleanly. On **TEM-1 β-lactamase**, a single unmasked run spontaneously pries open the closed apo core, separating helices H11 and H12 and docking its inhibitor inside with zero clashes. Extending softening slightly later into denoising even resolves subtle rotational dipole flips inside an enclosed cavity (**T4 Lysozyme + 1,2-DCB**).
- **Iterative pocket blocking (mask and re-run)**: Run normal folding, automatically mask the protein residues touching the first found pose, and re-run. On **Human Serum Albumin**, repeating this loop walks Diflunisal sequentially across all three of its crystal pockets (1st run: Sudlow II → 2nd run: Sudlow I → 3rd run: Site FA6).
- **Coupled protein + ligand steering**: Soften both intra-protein co-evolutionary lock-in and protein–ligand attention together so a rigid protein can rearrange to open a deep cryptic pocket (**HIV-1 RT + Nevirapine**, **CDK2**, **T4 Lysozyme + *n*-butylbenzene**).

![PyMOL 3D before-and-after pocket discovery across steering strategies](figures/fig_pymol_pockets.png)

![Before and after locked holdout discovery rates across all 8 systems](figures/fig4_steering_benchmark_summary.png)

---

## 3. It Generalizes Beyond the Training Cutoff — Without False Positives

A fair skepticism of any training-free steering method is that it might simply be surfacing pockets memorized during training, or hallucinating fake binding sites on rigid complexes.

Testing on crystal structures released years after OpenBind-0's training cutoff closes both concerns. Across rigid single-pocket complexes from 2024, blind steering stayed inside the true crystal site every single time with zero off-pocket false positives. On unseen 2024–2025 multi-pocket complexes (including VHR phosphatase 8TK3, TRF1 9HFH, and PKA 9RED), steering unlocked the hidden second binding site where brute-force sampling, MSA subsampling, and higher diffusion noise all failed — and the exact same hooks transfer with zero code changes to **Boltz-2**, reproducing the full three-pocket walk on Human Serum Albumin and cryptic core docking on TEM-1.

![Post-cutoff 2024 generalization on 8TK3 and zero false positives on rigid controls](figures/fig_pymol_postcutoff.png)

---

## Dive Deeper

All full benchmark tables, statistical controls, PoseBusters chemistry checks, blind ranking analyses, post-cutoff validations, speed-vs-accuracy limit maps, CUDA patches, PyMOL `.pse` sessions, and showcase structures live in separate documents:

- **Multi-state benchmark & distogram analysis**: [`docs/01_ALTPOS_BENCHMARK.md`](docs/01_ALTPOS_BENCHMARK.md) · [`altpose_bench/`](altpose_bench/)
- **SERCA mechanism, GENIE random-mask & KITE omitted-mass controls**: [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) · [`fig1`](figures/fig1_serca_dial_and_controls.png)
- **Sparse attention speed-vs-accuracy limit map**: [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`fig2`](figures/fig2_sparse_limit_map.png)
- **Small-molecule steering methods, holdout tables, PoseBusters, specificity & post-cutoff tests**: [`docs/04_SMALL_MOLECULE_STEERING.md`](docs/04_SMALL_MOLECULE_STEERING.md) · [`steering/results/`](steering/results/)
- **CUDA patch, PyMOL & plotting scripts, and showcase `.cif` structures**: [`steering/patch/`](steering/patch/) · [`steering/scripts/`](steering/scripts/) · [`scripts/`](scripts/) · [`steering/showcase_structures/`](steering/showcase_structures/)
- **Full credits, challenge contributors, team & PDB citations**: [`docs/CREDITS.md`](docs/CREDITS.md)
