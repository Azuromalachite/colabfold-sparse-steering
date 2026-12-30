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

![Figure 1: SERCA open E1 to closed E2 conformational steering](figures/fig_pymol_serca.png)

*Figure 1. Sparse attention shifts the SERCA Ca²⁺ pump smoothly from the open E1 state into the hidden closed E2 state across both 8-bit and 16-bit Pairformer precision.*

---

## 2. It Finds Hidden Drug Pockets and Closed-Core Cryptic Pockets

Extending this idea directly to protein–ligand attention — and restoring unmodified weights before final denoising refinement — gives three simple, training-free ways to uncover alternative binding modes:

- **Attention softening (single run, no masks)**: Soften protein–ligand attention early in denoising so the ligand stops locking onto its first decoy site, then restore full native weights to refine cleanly. On **TEM-1 β-lactamase**, a single unmasked run spontaneously pries open the closed apo core, separating helices H11 and H12 and docking its inhibitor inside with zero clashes. Extending softening slightly later into denoising even resolves subtle rotational dipole flips inside an enclosed cavity (**T4 Lysozyme + 1,2-DCB**).
- **Iterative pocket blocking (mask and re-run)**: Run normal folding, automatically mask the protein residues touching the first found pose, and re-run. On **Human Serum Albumin**, repeating this loop walks Diflunisal sequentially across all three of its crystal pockets (1st run: Sudlow II → 2nd run: Sudlow I → 3rd run: Site FA6).
- **Coupled protein + ligand steering**: Soften both intra-protein co-evolutionary lock-in and protein–ligand attention together so a rigid protein can rearrange to open a deep cryptic pocket (**HIV-1 RT + Nevirapine**, **CDK2**, **T4 Lysozyme + *n*-butylbenzene**).

![Figure 2: PyMOL 3D before-and-after pocket discovery across steering strategies](figures/fig_pymol_pockets.png)

*Figure 2. Before-and-after 3D pocket discovery across the three training-free steering strategies: (**a**) TEM-1 + CBT (1PZO, cryptic H11–H12 opening), (**b**) HSA + Diflunisal (2BXE, 3-pocket walk), (**c**) T4 Lysozyme + 1,2-DCB (2OTY, same-cavity Cl dipole flip), (**d**) HIV-1 RT + Nevirapine (1VRT, coupled cryptic NNRTI cavity), (**e**) CDK2 + Allosteric ANS (3PXQ, coupled steering unlocking allosteric Pocket B2), and (**f**) T4 Lysozyme L99A + n-butylbenzene (4W57, coupled F-helix and Val111 cavity opening).*

![Figure 3: Before and after locked holdout discovery rates across all 8 systems](figures/fig4_steering_benchmark_summary.png)

*Figure 3. Locked holdout pocket and cryptic-site discovery rates before and after steering across all 8 core benchmark systems.*

---

## 3. It Generalizes Beyond the Training Cutoff — Without False Positives

A fair skepticism of any training-free steering method is that it might simply surface pockets memorized during training, or hallucinate fake binding sites on rigid complexes.

Testing on crystal structures released years after OpenBind-0's training cutoff closes both concerns. Across rigid single-pocket complexes from 2024, blind steering stayed inside the true crystal site every single time with zero off-pocket false positives. On three unseen 2024–2025 multi-pocket complexes — VHR phosphatase (8TK3, Aug 2024), Human TRF1 (9HFH, Nov 2025), and PKA (9RED, Dec 2025) — steering unlocked the hidden second binding site cleanly on top of the crystal pose.

![Figure 4: Post-cutoff 2024-2025 generalization on 8TK3, 9HFH, and 9RED with zero false positives on rigid controls](figures/fig_pymol_postcutoff.png)

*Figure 4. Post-cutoff 2024–2025 generalization on three unseen multi-pocket complexes (VHR 8TK3, TRF1 9HFH, PKA 9RED) alongside 100% specificity and zero false positives on rigid 2024 single-site controls.*

### Cracking 2026 Large Backbone-Rearrangement Boundaries

When a hidden binding site is sealed behind a large cryptic flap or a domain hinge, softening ligand attention alone is not enough — the protein's own long-range contacts hold the pocket shut. Extending the same softening directly to long-range protein–protein attention (leaving local secondary structure native and restoring unmodified weights before final refinement) cracks both 2026 post-cutoff boundaries with zero ligand clashes:

- **E. coli DsbA + A1CJH (9PRE, Mar 2026 — 6.4 Å cryptic flap)**: Completely blind long-range backbone softening (zero flap labels, full MSA) opens the cryptic flap toward the holo state and places the model's own **Top-1 ranked prediction** right on top of the crystal pose at **1.12 Å** with **0 clashes** (unsteered: 0/30, 11.65 Å away).
- **Human WRN helicase + A1BL1 (9MJU, Jan 2026 — 17.1 Å domain hinge)**: Sparse attention alone cannot swing a 17 Å domain hinge, but softening only the inter-lobe boundary — keeping both domains rigidly intact and ligand attention untouched — swings the C-lobe ~12–13 Å into the open holo cleft and docks A1BL1 at **0.97 Å** with **0 clashes** across all 30 folds.

![Figure 5: PyMOL 3D 2026 backbone steering breakthroughs on DsbA 9PRE cryptic flap and WRN helicase 9MJU domain hinge](figures/fig_pymol_backbone_2026.png)

*Figure 5. Long-range backbone and ligand steering cracks two 2026 large-rearrangement boundaries (DsbA 9PRE cryptic flap and WRN helicase 9MJU inter-lobe hinge) with zero ligand clashes.*

---

## 4. It Transfers Zero-Shot Across 6 Open-Source Co-Folding Models

This behavior is not an OpenBind-0 quirk. Running the exact same compiled attention-steering hooks with zero code changes across all six independent 100% open-source AlphaFold 3-class co-folding models — **OpenBind-0**, **Boltz-2** (MIT), **RoseTTAFold3 / RF3** (BSD-3), **Chai-1** (Apache-2.0), **Protenix-2** (Apache-2.0), and **IntelliFold-v2** (Apache-2.0) — transfers cleanly out of the box.

All 6/6 models climb the full three-pocket Human Serum Albumin Diflunisal ladder (Sudlow II → Sudlow I → Site FA6), all 6/6 escape the 0/30 Ibuprofen Site FA6 lock-in (down to 0.68 Å on Boltz-2, 1.06 Å on Chai-1, 1.18 Å on OpenBind-0, and 1.23 Å on RF3), and blind steering boosts TEM-1 cryptic-core docking (including a 5× clean boost to 0.97 Å on Protenix-2) while producing zero false-positive pockets beating the crystal pose across 6/6 models on the Oct 2024 rigid control 9BT4 (5/6 preserving <1.0 Å Top-1).

![Figure 6: Zero-code-change steering transfer across 6 open-source AF3-class co-folding models](figures/fig_boltz2_transfer.png)

*Figure 6. Zero-code-change transfer of the exact same compiled attention-steering hooks across six independent open-source co-folding models (OpenBind-0, Boltz-2, RoseTTAFold3, Chai-1, Protenix-2, and IntelliFold-v2): (**a**) HSA + Diflunisal (2BXE) 3-pocket ladder (6/6 climb all three pockets), (**b**) HSA + Ibuprofen (2BXG) Site FA6 escape from 0/30 unsteered, (**c**) TEM-1 β-lactamase (1PZO) cryptic-core opening and boost, and (**d**) Oct 2024 rigid specificity control (9BT4) with zero false-positive pockets beating the crystal pose across all 6/6 models.*

---

## 5. Multi-Ligand Mechanisms, State Switches & Antibody–Antigen Steering

Three lightweight, opt-in extensions to the same compiled hooks — per-ligand targeting, cross-ligand pair softening, and bipartite protein–protein steering (all zero-diff when off) — extend training-free steering across complex multi-entity drug mechanisms and antibody–antigen docking:

- **Direct affinity competition & dual-ligand stacking**: On **HSP90α**, unsteered folding memorizes 20 µM ADP and ejects 10,000×-tighter 1.7 nM Luminespib (0/30); steering ADP alone snaps Luminespib onto the crystal pose 30/30 (0.43 Å, pLDDT 71.1 → 94.0, 0% ligand clash). On **DHFR**, steering reversibly toggles the exact same pocket 30/30 (0% clash) between 5 pM MTX (0.32 Å) and 180°-flipped 40 nM FOL (0.23 Å) while leaving native NADPH untouched. On **ABL1**, two drugs dock simultaneously into pockets 28 Å apart (Nilotinib + Asciminib, 0% clash) while cleanly rejecting counterfactual swaps; on **PPARγ**, providing true 2:1 stoichiometry cracks Stage 8's 0/30 single-ligand negative by stacking both copies of T2384 together inside the Y-shaped pocket (0.67 Å, 0% ligand clash).

![Figure 7: PyMOL 3D multi-ligand competition, dual-pocket pharmacology, and cooperative stacking](figures/fig_pymol_stage9_competition.png)

*Figure 7. Multi-ligand steering across direct affinity competition and dual-ligand mechanisms: (**a**) HSP90α Luminespib vs ADP (6LTI/1BYQ, 30/30 rescue), (**b**) DHFR reversible MTX vs 180°-flipped FOL toggle (1U72/2W3M, 30/30 clean), (**c**) ABL1 simultaneous ATP + myristoyl dual-pocket docking (5MO4), and (**d**) PPARγ cooperative 2× T2384 stacking in one pocket (3K8S).*

- **2026 state switches, molecular glues, wedges & blind antibody–antigen rescue**: On Dec 2026 **EGFR** (36JV), surgical αC-helix softening swings the helix from closed αC-in into αC-out (0.88 Å, 30/30 switched) and boosts clean A1DJT docking 14× (1/30 → 14/30, 0.95 Å). Gentle interface steering unlocks High CAPRI quality on the Nov 2026 **KRAS Q61H–CypA–A1AOL** neomorphic molecular glue (36JM, DockQ 0.815, 0% clash) and sharpens **Brefeldin A** wedging at the **Arf1–Sec7–GDP** interface (1S9D, 0.78 Å). Finally, on the FoldBench failure **KRas G12V + Nanobody 84** (8BE3), 100% blind cross-chain softening (zero epitope labels) rescues Nanobody 84 from a 60 Å decoy lock (DockQ 0.009) straight onto the Switch-I crystal epitope at Medium CAPRI quality (DockQ 0.541), while honestly separating hidden-basin rescue from genuinely absent epitope basins (8UP2, 9S9E Site 2).

![Figure 8: PyMOL 3D 2026 EGFR state switch, blind KRas-Nb84 rescue, molecular glue, and interfacial wedge](figures/fig_pymol_stage9_switches_ab.png)

*Figure 8. State switching, antibody–antigen rescue, and ternary drug mechanisms: (**a**) EGFR αC-in to αC-out switch + A1DJT (36JV, Dec 2026, 14× clean boost), (**b**) KRas G12V + Nanobody 84 100% blind rescue (8BE3, DockQ 0.541), (**c**) KRAS Q61H + CypA + A1AOL neomorphic molecular glue (36JM, Nov 2026, DockQ 0.815), and (**d**) Arf1–Sec7–GDP + Brefeldin A interfacial wedge (1S9D, 0.78 Å).*

---

## Dive Deeper

All full benchmark tables, statistical controls, PoseBusters chemistry checks, blind ranking analyses, post-cutoff validations, speed-vs-accuracy limit maps, CUDA patches, and showcase structures live in separate documents:

- **Multi-state benchmark & distogram analysis**: [`docs/01_ALTPOS_BENCHMARK.md`](docs/01_ALTPOS_BENCHMARK.md) · [`altpose_bench/`](altpose_bench/)
- **SERCA mechanism, GENIE random-mask & KITE omitted-mass controls**: [`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md) · [`Figure S1`](figures/fig1_serca_dial_and_controls.png)
- **Sparse attention speed-vs-accuracy limit map**: [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md) · [`Figure S2`](figures/fig2_sparse_limit_map.png)
- **Small-molecule steering methods, holdout tables, PoseBusters, specificity & post-cutoff tests**: [`docs/04_SMALL_MOLECULE_STEERING.md`](docs/04_SMALL_MOLECULE_STEERING.md) · [`Figure S3`](figures/fig3_before_after_pocket_discovery.png) · [`steering/results/`](steering/results/)
- **SI — Steering vs. brute-force sampling (N=100), MSA subsampling & high diffusion noise**: [`docs/05_BASELINES_SI.md`](docs/05_BASELINES_SI.md) · [`Figure S4`](figures/fig_si_baselines.png)
- **Multi-ligand competition, state switches, glues, wedges & antibody–antigen steering (23 targets, 107 arms)**: [`docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md`](docs/06_STAGE9_DRUG_MECHANISMS_AND_ANTIBODIES.md) · [`stage9_drugmech_summary.json`](steering/results/stage9_drugmech_summary.json)
- **CUDA patch, PyMOL & plotting scripts, and showcase `.cif` structures**: [`steering/patch/`](steering/patch/) · [`steering/scripts/`](steering/scripts/) · [`scripts/`](scripts/) · [`steering/showcase_structures/`](steering/showcase_structures/)
- **Full credits, challenge contributors, team & PDB citations**: [`docs/CREDITS.md`](docs/CREDITS.md)
