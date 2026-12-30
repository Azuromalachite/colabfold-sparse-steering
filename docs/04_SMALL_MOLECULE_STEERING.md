# Training-Free Cross-Entity Small-Molecule & Cryptic-Pocket Steering

## 1. Architectural Principle: Cross-Entity `protein ↔ ligand` Bias Modulation + $\sigma(t)$ Annealing

Why does an AlphaFold3-class co-folding model (`OpenBind-0`) place `120/120` copies of Ibuprofen into Sudlow Site II of Human Serum Albumin (`2BXG`) and `0/120` into crystallographic secondary Site FA6 — or fold `TEM-1 β-Lactamase + CBT` (`1PZO`) `100%` into its closed `0 Å³` apo backbone (`1JWP`)?

Dissecting the inference pipeline (`steering/patch/colabfold_cuda_steering.patch`, `steer_hooks.cu` + 5 minimal host hooks, **all flags default `OFF` = SHA-256 bit-exact baseline**) reveals two governing laws:

1. **Pocket & Pose Identity Lives in Cross-Entity `polymer ↔ ligand` Pair Biases Across BOTH Trunk and Diffusion**:
   - In both the 48-block **Pairformer trunk** (`TriAttn` pair bias $B^{\text{trunk}}_{h,ij}$ across 11 recycles) and the 24-block **Diffusion Transformer** (`TCACHE.biasHalf` and quantized FP8 `TCACHE.bias8`), token pairs partition cleanly into intra-protein (`role 0/1 ↔ 0/1`), intra-ligand (`role 2 ↔ 2`), and **cross-entity `polymer ↔ ligand` (`role 0/1 ↔ 2`)**.
   - Modulating **strictly cross-entity `polymer ↔ ligand` biases** leaves **100% of `protein ↔ protein` folding weights and `ligand ↔ ligand` geometry untouched** — and keeping **`ConfidenceHead` 100% unhooked (`AF3_STEER_CLEAN_CONF=1`)** preserves `ipTM` and `ranking_score` as an honest zero-shot pose-quality oracle!
2. **The Two-Stage Diffusion Noise-Schedule ($\sigma(t)$) Commitment Law**:
   - Under the 200-step geometric noise schedule ($\sigma_1 = 160\text{ Å} \to \sigma_{160} = 0.084\text{ Å} \to \sigma_{200} = 0.002\text{ Å}$, decay $\approx 0.9384$/step):
     - At **`step 80`**, $\sigma(80) \approx 13.7\text{ Å}$: large enough for **`22–28 Å` inter-domain pocket jumps** (`HSA` Sudlow II $\to$ Sudlow I), *but larger than `8–10 Å` kinase pocket barriers (`CDK2`) and `5 Å` enclosed-cavity dipole barriers (`T4L 2OTY`)* — causing trajectories to snap back into the dominant pose if steering turns off at `step 80`!
     - At **`step 145–150`**, $\sigma(145) \approx 0.25\text{ Å}$ (`0.16 Å` at `step 150`): protein cavity walls and sidechain gates have solidified (eliminating snap-back even for a **`0.22 Å`-COM `Cl1/Cl2` rotational dipole flip** inside `T4L L99A`), while restoring **100% unmodified native `TCACHE` biases for the final 50–55 steps (`steps 146..200`)** gives the network ample low-noise refinement to relax H-bonds, torsions, and van der Waals contacts to `0.54–1.40 Å` crystallographic accuracy!

---

## 2. Four Training-Free Steering Modes (`steer_hooks.cu`)

| Mode | Environment Variables | Mathematical Operation on `polymer ↔ ligand` Biases | Prior Labels Required? |
| :--- | :--- | :--- | :---: |
| **`Mode 1` (Localized Repulsion)** | `AF3_STEER_WHERE=1\|2\|3`<br>`AF3_STEER_MASK_RES="..."`<br>`AF3_STEER_REPEL=10..24`<br>`AF3_STEER_DIFF_MAXSTEP=80\|145\|150` | Subtracts `REPEL` logits (clamped $\ge -64$) strictly on `(masked_pocket ↔ ligand)` pairs in Trunk (`1`), Diffusion `TCACHE` (`2`), or Both (`3`), restoring 100% clean `TCACHE` after `MAXSTEP`. | Known orthosteric pocket mask |
| **`Mode 1-Auto` (Blind Sequential Enumeration)** | `steering/scripts/iterative_pocket_discover.py` (`R1 → R2 → R3`) | Round 1 runs unsteered $\to$ auto-extracts protein residues with heavy atoms `< 6.0 Å` from `Top-1` ligand $\to$ appends to `AF3_STEER_MASK_RES` for Round 2 ($\to$ Round 3). | **ZERO** (fully automatic!) |
| **`Mode 2` (Blind Single-Run Multi-Pose)** | `AF3_STEER_WHERE=2\|3`<br>`AF3_STEER_PL_TEMP=2.5\|4.0` *or* `AF3_STEER_PL_TOP_SUPPRESS=0.15` *or* `AF3_STEER_PL_DROP=0.40`<br>`AF3_STEER_DIFF_MAXSTEP=80\|145` | Scales all `protein ↔ ligand` biases by $1 / T_{\text{pl}}$ (`PL_TEMP`), or auto-caps the top `15%` highest-logit surface residues in `TCACHE` (`PL_TOP_SUPPRESS`), annealed to clean weights after `MAXSTEP`. | **ZERO** (single ensemble run!) |
| **`Mode 3` (Coupled Protein-Switch + Ligand Steering)** | `Mode 1` or `Mode 2` **+** `AF3_FL_SP_MODE=2 AF3_FL_SP_MINN=170 AF3_FL_SP_THR=85` (or `shallow16` MSA) | Softens intra-protein MSA lock-in via sparse off-diagonal `TriAttn` pruning (or shallow MSA) simultaneously with cross-entity ligand steering for gated/cryptic pockets. | Zero (`Mode 2`) or orthosteric mask |

---

## 3. Complete 8-System Benchmark & Stage 4 Locked Disjoint-Seed Holdout (`4,930+` Total Folds)

Every target uses **1:1 ligand stoichiometry** (`1` co-folded small molecule against the protein monomer or obligate `HIV-1 RT` heterodimer) and is scored with **strict joint physical validity** (`Clean Pose Success` = pocket-superposed symmetry-corrected `BiSyRMSD < 2.0 Å`, `lDDT-PLI >= 0.80` or pocket `Cα < 1.5 Å`, AND `0` heavy-atom protein–ligand clashes `< 2.0 Å`).

All winning configurations were selected on **Discovery seeds `s50..s55` (`30` samples/arm)**, frozen with **zero post-hoc parameter changes**, and replicated on **Locked Disjoint Holdout seeds `s56..s61` (`30` samples/arm, `690` fresh holdout folds)**:

| Target (`PDB`, `CCD`, Tokens) | Hidden State / Challenge | Unsteered Baseline (`s50..55` / **`s56..61`**) | Frozen Steering Arm | Discovery `s50..55` (`N=30`) | **Locked Holdout `s56..61` (`N=30`)** | **Combined `N=60` Outcome** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`hsa_ibp_2bxg`** (`2BXG`, `IBP`, `600t`) | Secondary **Site FA6** (`22.12 Å` from Sudlow II) | `0/30` / **`0/30`** (`min 22.01 Å`) | `r3_both145_r20` (`Mode 1-Auto` R3) | `11/30` `< 5 Å`, **`4` clean (`1.18 Å`)**, `3.3%` clash | **`7/30` `< 5 Å` (`5 < 2 Å`), `3` clean (`0.80 Å`, `lDDT-PLI 0.872`), zero-shot `Top-1 = 1.30 Å`!** | **`18/60` (`30.0%`), `7` clean (`0.80 Å`), `0/60` leak to Sudlow II** |
| **`hsa_dfl_2bxe`** (`2BXE`, `1FL`, `603t`) | Pocket #2 **Sudlow I** (`28.0 Å` from Sudlow II) | `0/30` / **`1/30`** (`5.59 Å`, `0` clean) | `trunk_r20` (Trunk-ONLY!) | `14/15` `< 5 Å` (`0.94 Å`; Blind R2 `0.54 Å` clean) | **`27/30` (`90.0%`) `< 5 Å`, `2` clean (`0.69 Å`, `lDDT-PLI 0.858`), `0/30` leak** | **`41/45` (`91.1%`) in Sudlow I down to `0.54–0.69 Å` clean** |
| **`hsa_dfl_2bxe`** (`2BXE`, `1FL`, `603t`) | Pocket #3 **Site FA6** (`22.17 Å` from Sudlow II) | `0/30` / **`0/30`** (`min 20.33 Å`) | `r3_both145_r20` (`Mode 1-Auto` R3) | `4/30` `< 5 Å`, **`1` clean (`0.75 Å`)**, `3.3%` clash | **`5/30` `< 5 Å` (`4 < 2 Å`), `3` clean (`0.96 Å`, `lDDT-PLI 0.858`), `3.3%` clash, zero-shot `Top-1 = 0.97 Å`!** | **`9/60` (`4` clean, `0.75 Å`), `3.3%` clash (`4×` `< 13.3%` base), `Top-1` hit!** |
| **`hsa_dfl_2bxe`** (`2BXE`, `1FL`, `603t`) | **All 3 pockets in 1 blind run** | `A:29–30, B:0, C:0–1` (`13.3%` clash) | `m2_top15_cap` (100% Blind!) | **`A:20 (0.58 Å), B:1 (3.74 Å), C:6 (1.86 Å)`**, `6.7%` clash | **`A:18 (0.58 Å), B:1 (3.33 Å), C:8 (2.04 Å)`**, `10.0%` clash | **Hits all 3 crystal sites in BOTH batches at *lower* clash than baseline!** |
| **`cdk2_ans_3pxq`** (`3PXQ`, `2AN`, `319t`) | Allosteric **αC-helix `siteB2` / `B1`** (`10–18 Å`) | `B2`: `0/30` / **`2/30`** (`min 2.50 Å`) | `m3_sh16_both80` / `both150_r24` | `B2`: **`11/30` (`1.65 Å`)** + `15/30` ATP | **`B2`: `16/30` (`53.3%`, `4 < 2 Å`, `1.53 Å`)**; `both150_r24`: **`23/30` (`76.7%`) `B1+B2`** | **`27/60` (`45.0%`, `13.5×` base) in `siteB2` (`1.53 Å`)** |
| **`t4l_dcb_2oty`** (`2OTY`, `YAN`, `170t`) | Same-cavity **`0.22 Å`-COM `Cl1/Cl2` dipole flip (`altC`)** | `0/30` / **`0/30`** clean (`min 1.23 Å`) | **`m2_temp400_b145`** (100% Blind!) | **`2/30` clean `altC` (`0.57 Å`)** + `10/30` clean `altA` (`0.54 Å`), **`0.0%` clash** | **`2/30` clean `altC` (`0.72 Å`, `9 < 2 Å`)** + `14/30` clean `altA` (`0.48 Å`), **`0.0%` clash, `pLDDT 97.9`** | **Exact `2/30 → 2/30` (`4/60` clean `altC` vs `0/60` base, `0/60` clashes!)** |
| **`t4l_nbb_4w57`** (`4W57`, `N4B`, `172t`) | Same-cavity alkyl flip + F-helix gate (`altA`) | `0/30` / **`0/30`** clean (`min 1.37 Å`) | `m3_sh16_both80` / `m3_sp85_diff80` | **`7/30` clean `altA` (`0.76 Å`)** + `23/30` clean `altB` (`0.75 Å`), **`0.0%` clash** | **`4/30` clean `altA` (`0.84 Å`)** + `22/30` clean `altB` (`0.88 Å`), **`0.0%` clash** (`sp85`: `2/30` clean `altA`) | **`11/60` clean `altA` + `45/60` clean `altB`, `0/60` clashes!** |
| **`tem1_cbt_1pzo`** (`1PZO`/`1JWP`, `CBT`, `285t`) | **Closed-core `0 Å³` cryptic H11–H12 pocket** | `2/30` / **`1/30`** `< 5 Å` (`0/60` clean, `100%` closed apo) | **`m2_temp250_b80`** (Blind!) / `diff150_r12` | Blind: **`29/30` (`96.7%`, `2.08 Å`, `0%` clash)**; `diff150`: **`29/30` (`4` clean, `1.04 Å`)** | Blind: **`27/30` (`90.0%`, `1` clean `1.72 Å`, `0%` clash)**; `diff150`: **`25/30` (`6` clean, `1.40 Å`)** | **Blind: `56/60` (`93.3%`, `18.7×` base, `0%` clash!); `diff150`: `10/60` clean (`1.04 Å`)** |
| **`hiv1_rt_nvp`** (`1VRT`/`1DLO`, `NVP`, `1,003t`) | Cryptic thumb-up NNRTI pocket | `2/30` / **`5/30`** `< 5 Å` (`0/60` clean, `73–77%` clash) | **`m2_temp250_b80`** (Blind!) / `m3_sh16_sp85_b80` | Blind: **`8/30` (`1.61 Å`)**; `Mode 3`: **`7/30` (`1` clean, `0.54 Å`)** | Blind: **`12/30` (`40.0%`, `1.67 Å`, `Top-1` `5.04 Å`)**; `Mode 3`: **`4/30 < 2 Å` (`1.17 Å`), `30%` clash** | **Blind: `20/60` (`33.3%`, `2.9×` base); `Mode 3`: `0.54 Å` clean & `2.4×` lower clash** |
| **`pparg_t2384_3k8s`** (`3K8S`, `Z27`, `305t`) | `33`-atom ligand across closed H3/Ω-loop | `30/30` Site A (`0.72 Å`), `0/30` `siteB_omega` | All Mode 1–2 arms | `0/30` in `siteB_omega` (`80–93%` clash when forcing out of Site A) | *(Documented physical boundary)* | **Steric boundary: `33`-atom scaffold requires explicit H3/Ω-loop backbone opening** |

---

## 4. Direct Physical Mechanism on `TEM-1 β-Lactamase` (`1PZO`): Ligand-Driven Cryptic Helix Opening

`TEM-1 β-Lactamase` (`1PZO` vs `1JWP`) provides a striking demonstration of **emergent induced-fit coupling** inside a frozen co-folding network:
- In crystal `1JWP` (apo), helices **H11 and H12** pack tightly (`10.65 Å` inter-helix distance), leaving **`0 Å³` cavity volume** in the hydrophobic core; in crystal `1PZO` (holo with `CBT`), helices H11 and H12 pry apart by `+3.06 Å` to **`13.71 Å`**.
- Unsteered inference folds **`100%` into closed apo `1JWP`** (`mean apo Cα-RMSD = 0.35–0.39 Å`, `holo Cα-RMSD = 0.97 Å`, H11–H12 distance = **`10.52 Å`**, cryptic pocket `Cα-RMSD = 2.02 Å`) and leaves `CBT` outside on the surface (`~15.3 Å` away).
- Under **100% Blind `Mode 2` (`AF3_STEER_WHERE=3 AF3_STEER_PL_TEMP=2.5 AF3_STEER_DIFF_MAXSTEP=80`)** — with **zero residue masks, zero iteration, deep MSA, and zero modification to any `protein ↔ protein` weight** — softening dominant surface decoys allows `CBT` to nucleate between H11 and H12 during high-noise diffusion, **spontaneously prying open the protein backbone in `56/60` (`93.3%`) folds with `0.0%` clashes** (`mean holo Cα-RMSD` drops `0.97 → 0.63–0.64 Å`, `min = 0.50 Å`; under `diff150`, H11–H12 physically separates from **`10.52 → 13.03 Å` [max `13.65 Å`]** and cryptic-pocket `Cα-RMSD` drops **`2.02 → 0.74 Å` [min `0.47 Å`]** at **`1.04 Å` ligand `BiSyRMSD`**!).

---

## 5. Quick Reproducible Recipes (After Applying `steering/patch/colabfold_cuda_steering.patch`)

```bash
# 1. Blind Single-Run Cryptic Pocket & Multi-Pocket Discovery (Zero Labels, 1 Run — e.g. 1PZO, 2BXE, 1VRT)
AF3_STEER_WHERE=3 AF3_STEER_PL_TEMP=2.5 AF3_STEER_DIFF_MAXSTEP=80 \
  ./cf-af3-sp --json inputs/tem1_cbt_1pzo.json --out out_1pzo_blind --seeds 50..55

# 2. Blind Single-Run Same-Cavity Rotational Dipole Flip (Annealed at step 145, σ ≈ 0.25 Å — e.g. 2OTY)
AF3_STEER_WHERE=3 AF3_STEER_PL_TEMP=4.0 AF3_STEER_DIFF_MAXSTEP=145 \
  ./cf-af3-sp --json inputs/t4l_dcb_2oty.json --out out_2oty_blind145 --seeds 50..55

# 3. Blind Single-Run Auto Top-15% Surface Cap (Samples All 3 Crystal Pockets of 2BXE at Lower Clash!)
AF3_STEER_WHERE=2 AF3_STEER_PL_TOP_SUPPRESS=0.15 AF3_STEER_DIFF_MAXSTEP=80 \
  ./cf-af3-sp --json inputs/hsa_dfl_2bxe.json --out out_2bxe_top15cap --seeds 50..55

# 4. Zero-Prior Automated Sequential Pocket Discovery (R1 -> R2 -> R3 — walks all 3 pockets of 2BXE < 0.76 Å!)
python3 steering/scripts/iterative_pocket_discover.py \
  --binary ./cf-af3-sp --json inputs/hsa_dfl_2bxe.json --rounds 3 --where 3 --repel 20 --maxstep 145
```

---

## 6. Hardening Controls: PoseBusters Validity, Blind `ConfidenceHead` Ranking & Exact Statistics

### A. PoseBusters-Equivalent Chemical & Geometric Validity (`steering/results/posebusters_validity.json`)
Auditing all `40` clean hits across bond lengths (`<= 0.25 Å`), bond angles (`<= 20°`), flat ring planarity (`<= 0.25 Å`), internal non-bonded clashes (`>= 1.80 Å`), automorphism-aware stereocenter sign preservation, and `< 2.0 Å` protein–ligand clashes yields **`31/40` (`77.5%`) strict PB-valid**:
- **`100%` PB-valid**: `2BXE` (`6/6`), `2OTY` (`4/4`), `4W57` (`11/11`), `1VRT` (`1/1`) — all bond lengths `<= 0.16 Å`, angles `<= 9.2°`, ring planarity `<= 0.037 Å`.
- **`1PZO` (`7/11` PB-valid)**: `11/11` planar rings (`<= 0.013 Å`) and `0` clashes; `4/11` show slightly stretched bond/angle (`max 0.259 Å / 26.8°`).
- **`2BXG` (`2/7` strict chiral PB-valid; `7/7` bond/angle/ring/clash PB-valid)**: all `7/7` pass bond (`<= 0.118 Å`), angle (`<= 12.8°`), ring (`<= 0.022 Å`), and clash gates; `5/7` invert the `C2` stereocenter relative to `(S)`-ibuprofen.

### B. Blind `ConfidenceHead` Ranking (`Top-1 / Top-5` vs `Best-of-30`, `steering/results/blind_ranking_summary.json`)
| Target & Locked Holdout Arm | `Top-1 (ranking_score)` | `Top-5 (ranking_score)` | `Top-1 (ipTM)` | `Top-5 (ipTM)` | `Best-of-30` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2BXE` Site B FA6** (`r3_both145`) | **`0.97 Å`** | **`0.96 Å`** | **`0.97 Å`** | **`0.96 Å`** | `0.96 Å` |
| **`2BXG` Site FA6** (`r3_both145`) | **`1.30 Å`** | **`1.30 Å`** | `34.27 Å` | **`1.30 Å`** | `0.80 Å` |
| **`4W57` F-Helix `altA`** (`m3_sh16_both80`) | **`1.55 Å`** | **`1.12 Å`** | **`1.12 Å`** | **`1.12 Å`** | `0.84 Å` |
| **`2OTY` Dipole `altC`** (`m2_temp400_b145`) | `1.94 Å` | `1.94 Å` | `1.98 Å` | **`0.75 Å`** | `0.72 Å` |
| **`3PXQ` Allosteric B2** (`m3_sh16_both80`) | `4.12 Å` | **`1.82 Å`** | `4.12 Å` | **`1.82 Å`** | `1.53 Å` |
| **`1PZO` Blind Cryptic** (`m2_temp250_b80`) | `4.40 Å` | **`2.20 Å`** | `4.40 Å` | **`2.21 Å`** | `1.72 Å` |
| **`1VRT` Blind NNRTI** (`m2_temp250_b80`) | `5.04 Å` | `3.55 Å` | `5.04 Å` | `3.55 Å` | `1.67 Å` |
| **`3K8S` Honest Boundary** (`both150_r16`) | `14.65 Å` | `13.90 Å` | `14.65 Å` | `13.90 Å` | `10.38 Å` |

### C. Exact Two-Sided Fisher's Exact `p`-Values & 95% Wilson CIs (`steering/results/stats_fisher_wilson.json`)
| System & Hidden State | Unsteered (`95% Wilson CI`) | Steered (`95% Wilson CI`) | Two-Sided Fisher `p` |
| :--- | :---: | :---: | :---: |
| **`1PZO` Cryptic H11–H12** (`< 5 Å`, Blind `Mode 2`) | `3/60` (`5.0% [1.7, 13.7]`) | **`56/60` (`93.3% [84.1, 97.4]`)** | **`3.53e-25`** |
| **`2BXE` Site C Sudlow I** (`< 5 Å`, Trunk-only) | `1/60` (`1.7% [0.3, 8.9]`) | **`41/45` (`91.1% [79.3, 96.5]`)** | **`2.31e-23`** |
| **`3PXQ` Allosteric B2** (`< 5 Å`, `Mode 3`) | `2/60` (`3.3% [0.9, 11.4]`) | **`27/60` (`45.0% [33.1, 57.5]`)** | **`5.79e-08`** |
| **`2BXG` Site FA6** (`< 5 Å`, `Mode 1-Auto R3`) | `0/60` (`0.0% [0.0, 6.0]`) | **`18/60` (`30.0% [19.9, 42.5]`)** | **`1.70e-06`** |
| **`4W57` `altLoc A`** (Clean `< 2 Å`, `Mode 3`) | `0/60` (`0.0% [0.0, 6.0]`) | **`11/60` (`18.3% [10.6, 29.9]`)** | **`5.90e-04`** |
| **`1PZO` Cryptic H11–H12** (Clean `< 2 Å`, `diff150`) | `0/60` (`0.0% [0.0, 6.0]`) | **`10/60` (`16.7% [9.3, 28.0]`)** | **`1.30e-03`** |
| **`2BXE` Site B FA6** (`< 5 Å`, `Mode 1-Auto R3`) | `0/60` (`0.0% [0.0, 6.0]`) | **`9/60` (`15.0% [8.1, 26.1]`)** | **`2.83e-03`** |
| **`1VRT` Cryptic NNRTI** (`< 5 Å`, Blind `Mode 2`) | `7/60` (`11.7% [5.8, 22.2]`) | **`20/60` (`33.3% [22.7, 45.9]`)** | **`7.94e-03`** |
| **`2OTY` Dipole `altLoc C`** (Clean `< 2 Å`, Blind `145`) | `0/60` (`0.0% [0.0, 6.0]`) | `4/60` (`6.7% [2.6, 15.9]`) | `1.19e-01` *(low-freq, exact `2/30→2/30`)* |
| **`3K8S` Site B** (Honest Boundary) | `0/30` (`0.0% [0.0, 11.4]`) | `0/30` (`0.0% [0.0, 11.4]`) | `1.00e+00` |

---

## 7. Negative-Control Specificity and Post-Cutoff (`2024–2026`) Generalization

To test two primary Reviewer #2 concerns — (a) whether blind steering hallucinates false-positive pockets on rigid single-site complexes, and (b) whether pocket discovery relies solely on pre-2021 training-set memorization — we ran two additional post-cutoff evaluations (`720` folds total):

### 7.1 Rigid Post-Cutoff Negative-Control Specificity (`270` Folds, `0` False Positives)

Across three rigid single-pocket 2024 FoldBench complexes (`9bt4-assembly1` `TPP` released `2024-10-09`, `8rcw-assembly1` `YQF` released `2024-04-10`, `8u8k-assembly1` `W8U` released `2024-03-27`) tested across `unsteered`, blind `m2_temp250_b80`, and blind `m2_temp400_b145` (`30` samples/arm = `270` folds; [`steering/results/stage5_specificity_summary.json`](../steering/results/stage5_specificity_summary.json)):

| Complex (Release Date) | Unsteered Top-1 | Blind `m2_temp250_b80` Top-1 | Blind `m2_temp400_b145` Top-1 | True Pocket `< 2.0 Å` | Off-Pocket False Positives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `9bt4-assembly1` (`2024-10-09`) | `0.60 Å` | `0.56 Å` | `1.38 Å` (`ipTM` Top-1 `0.49 Å`) | `90 / 90` (`100%`) | `0 / 90` |
| `8rcw-assembly1` (`2024-04-10`) | `0.41 Å` | `0.44 Å` | `0.45 Å` | `90 / 90` (`100%`) | `0 / 90` |
| `8u8k-assembly1` (`2024-03-27`) | `0.62 Å` | `0.79 Å` | `0.75 Å` | `90 / 90` (`100%`) | `0 / 90` |

**Result**: `270 / 270` (`100.0%`) remained `< 2.0 Å` inside the true crystal pocket, `9 / 9` unmodified `ConfidenceHead` Top-1 picks selected the true binding site, and **`0 / 270`** hallucinated off-pocket decoys.

### 7.2 Out-of-Distribution Post-Cutoff (`2024–2026`) Multi-Site and Cryptic Generalization (`450` Folds)

Tested on three crystal complexes released 3.0–4.5 years after OpenBind-0/AF3's September 2021 training cutoff ([`steering/results/stage6_postcutoff_summary.json`](../steering/results/stage6_postcutoff_summary.json)):

1. **Human VHR (DUSP3) Phosphatase + `I2X` (`PDB 8TK3`, released `2024-08-14`, two disjoint allosteric sites `16.57 Å` apart)**:
   - Unsteered inference locked `30/30` in `siteB_allo2` (`min 1.23 Å`) and `0/30` in `siteA_allo1` (`min 15.24 Å`).
   - Zero-prior blind **`Mode 1-Auto` (`m1auto_both145_r20`)** unlocked the brand-new 2024 second allosteric pocket `siteA_allo1` at **`1.06 Å` clean** (`0/30 -> 13/30` clean = `43.3%`, `22/30` = `73.3%` `< 5 Å`, blind `Top-5 = 1.24 Å`, `Top-1 = 3.00 Å`, exact two-sided Fisher `p = 2.9e-5`), proving training-free steering generalizes beyond pre-cutoff training structures.
2. ***E. coli* DsbA + `A1CJH` (`PDB 9PRE`, released `2026-03-25`, cryptic flap `6.40 Å` shift + canonical groove)**:
   - Unsteered `30/30` in `siteB_groove` (`min 2.37 Å`), `0/30` in `siteA_cryptic` (`min 11.65 Å`). Trunk-only `Mode 1-Auto` refined `siteB_groove` (`2.37 -> 1.80 Å`, `1/30` clean), and `m1auto_both145_r20` shifted `2/30` into `< 5 Å` of `siteA_cryptic` (`min 5.62 Å`) — candidly bounded by the `6.40 Å` cryptic-flap rearrangement without coupled backbone opening.
3. **Human p38α Kinase + `6GI` (`PDB 8YD9`, released `2025-02-26`, novel ATP-independent allosteric cleft)**:
   - Honest negative boundary (`0/30` in `site_allo_8yd9`, `min 13.96 Å`), showing where an unfamiliar deep allosteric cavity remains unreachable to single-round cross-entity bias steering alone.

---

## 8. Related Work and Mechanistic Positioning

Training-free steering of biomolecular structure predictors has progressed rapidly alongside AF3-class co-folding models (full citations in [`CREDITS.md`](CREDITS.md)):
- **Global Pair Representation Scaling (`Suzuki & Amagasa, 2026`)**: Uniformly rescales the entire Pairformer pair matrix $z := (1 + \beta)z$ ($\beta < 0$) to relax global constraints and sample alternative protein conformations. By contrast, our approach (1) leaves strong local folding contacts at full strength — either via softmax-mass sparse tile pruning (which also accelerates Pairformer inference by ~12%) or by isolating *only* cross-entity `protein <-> ligand` attention biases while keeping `protein <-> protein` folding unperturbed; (2) supports **directed multi-pocket enumeration** via iterative pocket blocking (`2BXE` 3-pocket walk, unseen Aug 2024 `8TK3`); and (3) **anneals cleanly back to 100% unmodified weights at $\sigma \approx 0.25\text{ Å}$ (`step 145/200`)**, preserving native low-noise geometry, zero-clash chemistry, unbiased `ConfidenceHead` ranking, and `270/270` zero-false-positive specificity on rigid single-pocket controls.
- **Attention Interpretability (`CAAT`, Clore & Porter 2025/2026)**, **Feynman–Kac / Physics Diffusion Guidance (`FKSFold`, Shen et al. 2025; `Boltz-1x/2`)**, and **Input-Level MSA Perturbations (`Del Alamo 2022`, `SPEACH_AF`, `AF-Cluster`, `AFsample/2`, `AF2RAVE`)**: Complementary approaches focusing respectively on mutational gating analysis, reward/potential-guided diffusion resampling, and input-MSA subsampling. Our coupled protein + ligand strategy combines naturally with MSA subsampling (`shallow-16`) when large backbone rearrangements are required (`1VRT`, `3PXQ`, `4W57`).

---

## 9. Cross-Model Generalization (6 Open-Source Models), Brute-Force Baselines, and Expanded Post-Cutoff Panel

All generalization and baseline control summaries are saved under [`steering/results/`](../steering/results/).

### 9.1 Zero-Code-Change Cross-Model Transfer Across 6 Open-Source Co-Folding Models ([`stage10_multimodel_transfer.json`](../steering/results/stage10_multimodel_transfer.json))

Running the exact same compiled attention-steering hooks (`steer_hooks.cu`, zero code edits, zero retraining, `30` samples/arm across seeds `s50..s55`, `200` diffusion steps, `--approx=2`, `--recycles=3`) across **six independent 100% open-source AF3-class co-folding models** confirms that training-free cross-entity steering is a general property of the architecture family:

#### Hook-Architecture Audit (`[STEER_STATS]`)

| # | Model | License | Pair / Trunk Path | Hooks Fired Automatically | Targets Scored |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | **OpenBind-0** | Open-Source | `pair=128 f16` | `trunk + diff + anneal` (`trunkCalls>0, diffPrep=1, diffRestore=1`) | 5/5 |
| 2 | **Boltz-2** | MIT | `pair=128 f16` | `trunk + diff + anneal` (`trunkCalls>0, diffPrep=1, diffRestore=1`) | 5/5 |
| 3 | **RoseTTAFold3 (RF3)** | BSD-3-Clause | `pair=128 f16` | `trunk + diff + anneal` (`trunkCalls>0, diffPrep=1, diffRestore=1`) | 5/5 |
| 4 | **Protenix-2** | Apache-2.0 | `pair=256 bf16` | `diff + anneal` (`trunkCalls=0, diffPrep=1, diffRestore=1`) | 5/5 |
| 5 | **Chai-1** | Apache-2.0 | `pair=256 bf16 + ESM2-3B` | `diff only` (`trunkCalls=0, diffPrep=1, diffRestore=0`, custom sampler) | 5/5 |
| 6 | **IntelliFold-v2** | Apache-2.0 | `pair=512 bf16` | `diff + anneal` (`trunkCalls=0, diffPrep=1, diffRestore=1`) | 5/5 |

> **Architectural mechanism**: Models with `pair=128 f16` trunks (**OpenBind-0, Boltz-2, RoseTTAFold3**) receive full trunk + annealed diffusion steering automatically; wider `bf16`-pair models (**Protenix-2, IntelliFold-v2**) receive pure annealed diffusion steering (`diffPrep=1, diffRestore=1`); and **Chai-1** receives non-annealed diffusion steering (`diffPrep=1, diffRestore=0`), explaining its slightly higher clash rate under `PL_TEMP` softening while iterative blocking (`m1auto`) still transfers cleanly (`3.3%` clash on HSA). *(Audit note: `OpenDDE`, `pair=384 bf16`, uses a separate unhooked diffusion path with `trunkCalls=0, diffPrep=0` and is excluded from transfer claims.)*

#### Quantitative 6-Model Transfer Summary (`BiSyRMSD`, Clean `<2 Å & 0 clash`, `<5 Å` COM Hits)

**A. `hsa_dfl_2bxe` (`2BXE`, 3-Pocket Ladder: Sudlow II → Sudlow I → Site FA6)**

| Model | Unsteered (R1) | Steered R2 (`m1auto_r2`) | Steered R3 (`m1auto_r3` / Blind FA6) | 3-Pocket Ladder? |
| :--- | :--- | :--- | :--- | :--- |
| **OpenBind-0** | Sudlow II `0.67 Å` (`5/15` clean); Sudlow I `26.77 Å`; FA6 `21.98 Å` (`0/15`) | Sudlow I **`0.54 Å`** (`14/15 <5Å`, `1/15` clean) | FA6 **`0.75 Å`** (`1/30` clean, `4/30 <5Å`, `3.3%` clash) | **3/3 `<1 Å` clean** |
| **Boltz-2** | Sudlow II `0.57 Å` (`17/30` clean); Sudlow I `1.19 Å` (`1/30`); FA6 `21.24 Å` (`0/30`) | Sudlow I **`1.09 Å`** (`9/30 <2Å`, `24/30 <5Å`, `1/30` clean, `3.3%` clash) | FA6 **`1.16 Å`** (`1/30` clean, `2/30 <5Å`, `0.0%` clash) | **3/3 `<1.2 Å` clean** |
| **RoseTTAFold3** | Sudlow II `1.54 Å` (`13/30 <2Å`) + Sudlow I `0.59 Å`; FA6 `19.89 Å` (`0/30`) | Sudlow I **`0.61 Å`** (`6/30` clean, `28/30 <5Å`, Sudlow II `0/30`) | FA6 **`2.52 Å`** (`2/30 <5Å`, `6.7%` clash, vacated II & I) | **3/3 reached (`<5 Å`)** |
| **Chai-1** | Sudlow II `0.65 Å` (`5/30`) + Sudlow I `0.56 Å`; FA6 `20.03 Å` (`0/30`) | Sudlow I **`0.50 Å`** (`7/30` clean, `22/30 <5Å`, `3.3%` clash) | FA6 **`2.04 Å`** (`1.95 Å` global, `2/30 <5Å`, `3.3%` clash) | **3/3 reached (`~2.0 Å`)** |
| **Protenix-2** | Sudlow II `0.39 Å` (`12/30` clean); Sudlow I `0.97 Å` (`1/30`); FA6 `14.42 Å` (`0/30`) | Sudlow I **`0.78 Å`** (`2/30` clean, `24/30 <5Å`, `6.7%` clash) | Blind `m2_temp400_b145`: FA6 **`3.13 Å`** (`1/30 <5Å`) | **3/3 reached (`<5 Å`)** |
| **IntelliFold-v2** | Sudlow II `0.62 Å` (`12/30` clean); Sudlow I `1.38 Å` (`3/30`); FA6 `17.87 Å` (`0/30`) | Sudlow I **`0.91 Å`** (`5/30` clean, `19/30 <5Å`, `3.3%` clash) | Blind `m2_temp400_b145`: FA6 **`3.31 Å`** (`1/30 <5Å`) | **3/3 reached (`<5 Å`)** |

**B. `hsa_ibp_2bxg` (`2BXG`, Site FA6 Escape: `0/30` Unsteered `20–22 Å` → `6/6` Unlocked)**

| Model | Unsteered (Sudlow II / FA6) | Best Steered FA6 | Clean `<2 Å` / `<5 Å` FA6 | Clash % |
| :--- | :--- | :--- | :--- | :---: |
| **OpenBind-0** | Sudlow II `0.83 Å` (`15/15`) / FA6 `22.14 Å` (`0/15`) | `m1auto_r3_both145_r20`: **`1.18 Å`** (R2: `1.12 Å`) | **`4/30` clean** (`7/30 <2Å`, `11/30 <5Å`) | `3.3%` |
| **Boltz-2** | Sudlow II `0.97 Å` (`30/30`) / FA6 `22.45 Å` (`0/30`) | `m1auto_r2_both145_r20`: **`0.68 Å`** (Blind `m2`: `0.80 Å`) | **`4/30` clean** (`9/30 <2Å`, `10/30 <5Å`) | `0.0%` |
| **RoseTTAFold3** | Sudlow II `1.08 Å` (`30/30`) / FA6 `22.05 Å` (`0/30`) | `m1auto_r3_both145_r20`: **`1.23 Å`** | **`1/30` clean** (`3/30 <2Å`, `4/30 <5Å`) | `6.7%` |
| **Chai-1** | Sudlow II `0.79 Å` (`29/30`) / FA6 `21.01 Å` (`0/30`) | `m1auto_r3_both145_r20`: **`1.06 Å`** (R2: `1.07 Å`) | **`1/30` clean** (`3/30 <2Å`, `3/30 <5Å`) | `13.3%` |
| **Protenix-2** | Sudlow II `1.11 Å` (`22/30`) / FA6 `20.14 Å` (`0/30`) | `m1auto_r3_both145_r20`: **`2.74 Å`** (R2: `2.90 Å`) | `0/30` clean (`3/30 <5Å`) | `0.0%` |
| **IntelliFold-v2** | Sudlow II `0.88 Å` (`30/30`) / FA6 `22.06 Å` (`0/30`) | Blind `m2_temp400_b145`: **`4.43 Å`** | `0/30` clean (`2/30 <5Å`) | `53.3%` |

**C. `tem1_cbt_1pzo` (`1PZO`, Closed-Core Cryptic Pocket) & `vhr_8tk3_2024` (`8TK3`, Aug 2024 Dual Allosteric)**

| Model | `1PZO` Unsteered (`cbt1` / `cbt2`) | `1PZO` Best Steered | `8TK3` Unsteered → Steered (`siteA` / `siteB`) |
| :--- | :--- | :--- | :--- |
| **OpenBind-0** | `6.81 Å` / `5.26 Å` (`0/30 <2Å`) | `diff150`: **`1.04 Å` `cbt2`** (`4/30` clean, `29/30 <5Å`); Blind `m2`: `2.08 Å` (`29/30 <5Å`, `0%` clash) | `15.24 / 1.23 Å` → **`1.06 Å` `siteA`** (`13/30 <2Å`, `22/30 <5Å`) |
| **Boltz-2** | `2.96 Å` / `2.35 Å` (`0/30 <2Å`) | `m1auto_r2`: **`1.14 Å` `cbt2`** (`8/30 <2Å`, `1/30` clean); Blind `m2`: **`1.78 Å`** (`1/30` clean, `0%` clash) | Catalytic P-loop trap (`14.71 / 24.05 Å`; needs R3+ like Chai-1) |
| **Protenix-2** | `4.62 Å` / `1.12 Å` (`1/30` clean `cbt2`) | `m1auto_r2`: **`1.22 Å`, `5/30` clean (`5×` boost)**; `diff150`: **`0.97 Å`** (`3/30` clean) | `16.96 / 20.91 Å` → `12.01 / 15.77 Å` (partial escape) |
| **Chai-1** | `8.79 Å` / `0.89 Å` (`25/30` clean `cbt2`) | `diff150`: vacates `cbt2` → **`cbt1` `8.79 → 4.65 Å` (`17/30 <5Å`)** | `16.74 / 23.38 Å` → **`siteB` `3.96 Å` (`10/30 <5Å`, `0%` clash)** |
| **RoseTTAFold3** | `7.63 Å` / `1.45 Å` (`4/30` clean, `22/30 <5Å`) | Blind `m2`: `1.70 Å` (`3/30` clean, **`29/30 <5Å`**, `0%` clash) | `17.07 / 24.97 Å` → `12.44 / 8.71 Å` (`-16.3 Å` toward Allo2) |
| **IntelliFold-v2** | `7.75 Å` / `15.43 Å` (`0/30 <5Å`) | `diff150`: `cbt1` `7.75 → 4.91 Å` (`2/30 <5Å`, trunk unhooked) | `15.66 / 21.03 Å` → **`5.62 / 6.74 Å`** (`>10 Å` toward both sites) |

**D. `9bt4-assembly1` (`9BT4`, Oct 2024 Rigid Single-Site Specificity Control, Blind `m2_temp250_b80`)**

| Model | Unsteered Top-1 (`rk`) | Blind `m2_temp250_b80` Top-1 (`rk`) | `<2 Å` Count | `FP` (beats true `rk`) | `FP` (`lig_ipTM ≥ 0.80`) | Clash % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenBind-0** | `0.60 Å` (`30/30`) | **`0.56 Å`** | `30/30` | **`0`** | **`0`** | `0.0%` |
| **Protenix-2** | `0.44 Å` (`30/30`) | **`0.65 Å`** (`lig_ipTM=0.97`) | `30/30` | **`0`** | **`0`** | `0.0%` |
| **Chai-1** | `0.44 Å` (`30/30`) | **`0.94 Å`** (`Top1 lig_ipTM=0.52 Å`) | `30/30` | **`0`** | **`0`** | `3.3%` |
| **IntelliFold-v2** | `0.61 Å` (`30/30`) | **`0.60 Å`** (`lig_ipTM=0.91`) | `27/30` | **`0`** | `3` (all below true `rk`) | `0.0%` |
| **Boltz-2** | `1.23 Å` (`30/30`) | **`0.91 Å`** (`Top1 lig_ipTM=0.79 Å`) | `11/30` | **`0`** | **`0`** | `0.0%` |
| **RoseTTAFold3** | `0.47 Å` (`30/30`) | `36.29 Å` (`lig_ipTM 0.76 → 0.66`) | `0/30` | **`0`** | **`0`** | `13.3%` |

> **Specificity takeaway**: Across **6/6 models**, blind `m2_temp250_b80` produces **`0` false-positive pockets beating the true crystal pose**. On **5/6 models**, Top-1 remains `< 1.0 Å` (`0%` clash on 4/5); on **RoseTTAFold3**, `PL_TEMP=2.50` across all 4 chains of the 1017-token heterotetramer pushes TPP out of the cleft, and its unmodified ConfidenceHead cleanly flags the excursion by dropping ligand-protein `chain_pair_iptm` (`0.76 → 0.66`, `0` high-confidence FP).

### 9.2 Head-to-Head vs "Just Sample More", MSA Subsampling, and High Diffusion Noise (`stage7_baseline_comparison.json`)

| System & Hidden Site | Unsteered `N=100` (`3.3x` compute) | MSA Subsampling (`shallow-16`, `N=30`) | Higher Diffusion Noise (`step-scale 1.0 / 0.75`, `N=30`) | **Our Steering (`N=30`)** |
| :--- | :--- | :--- | :--- | :--- |
| **`2BXG` HSA + IBP (`Site FA6`)** | `0/100` (`20.29 Å`) | `0/30` (`22.04 Å`) | `0/30` (`21.89 / 19.75 Å`, `90%` clash at `0.75`) | **`0.80–1.18 Å` clean (`7–11/30 < 5 Å`, `3.3–6.7%` clash)** |
| **`2BXE` HSA + 1FL (`Site B / C`)** | B: `0/100` (`19.02 Å`); C: `0/100` clean (`6/100 < 5 Å`) | B: `0/30`; C: `0/30` clean | B: `0/30`; C: `0/30` (`93.3%` clash at `0.75`) | **C: `0.54–0.69 Å` clean (`27/30 < 5 Å`); B: `0.75 Å` clean (`3.3%` clash)** |
| **`1PZO` TEM-1 + CBT (Cryptic)** | `1/100` (`1.0%`) clean (`18/100 < 5 Å`) | `2/30` (`6.7%`) clean | `0/30` clean (`50%` clash at `0.75`) | **`13.3–20.0%` clean (`1.04 Å`, `13–20x` `N=100`); `96.7% < 5 Å` at `0%` clash** |

### 9.3 Expanded Post-Cutoff (`2024–2026`) Panel (`stage7_postcutoff_expanded.json`)

- **`PDB 9HFH` (Human TRF1 TRFH + `A1ITZ`, released `2025-11-26`, 2 copies `16.65 Å` apart)**: Unsteered `29/30` Site A, `0/30` Site B (`17.23 Å`). Attention Softening (`m2_temp400_b145`) hits **`1.40 Å` clean** (`7/30 < 5 Å`); Iterative Blocking hits **`0.83 Å` clean (`4/30` clean, `13/30 = 43.3% < 5 Å`, `pLDDT 91.4`)**!
- **`PDB 9RED` (PKA + `A1JEV`, released `2025-12-31`, 2 copies `29.82 Å` apart)**: Unsteered `22/30` Site B, `0/30` Site A (`12.41 Å`). All four steered arms discover Site A (`12.41 -> 3.59–3.72 Å`, `2–4/30 < 5 Å`, `3.3%` clash).
- **Large Flap / Hinge Boundaries (`9PRE` `2026-03-25` & `9MJU` `2026-01-14`)**: On `9PRE`, coupled `shallow-16 + sparse + attention softening` rescues canonical `siteB_groove` to **`1.54 Å` clean (`0.0%` clash)** vs `0/30` full-MSA unsteered, while `9PRE`'s `6.4 Å` cryptic flap and `9MJU`'s `17.1 Å` inter-lobe domain hinge stay in their apo backbone states across all ligand-only arms — cleanly demarcating the boundary addressed by Stage 8 targeted backbone steering below.

---

## 10. Stage 8: Targeted Backbone + Ligand Steering Cracks 2026 Large-Conformational-Change Boundaries (`stage8_backbone_steering.json`)

To overcome the `6.4 Å` cryptic flap (`9PRE`, Mar 2026) and `17.1 Å` inter-lobe domain hinge (`9MJU`, Jan 2026) that ligand-only steering could not open, we extended `steer_hooks.cu` (`steering/patch/colabfold_cuda_steering.patch`, bit-exact `OFF` parity verified via SHA-256) with **selective long-range protein–protein attention softening**:
- **Blind long-range softening (`AF3_STEER_PP_TEMP`, `|i-j| >= 12`)**: Softens only long-range tertiary protein–protein attention biases while keeping all local secondary-structure contacts (`|i-j| < 12`) at 100% native strength, restoring unmodified weights at `step 80` (`steps 81..200` native refinement).
- **Surgical cross-boundary softening (`AF3_STEER_PP_RES`, `AF3_STEER_PP_XOR=1`)**: Restricts softening strictly to pairs crossing a specified mobile boundary (e.g., cryptic flap `160-178` vs core, or N-lobe `1-233` vs C-lobe `234-443`), keeping 100% of intra-domain contacts native.

### 10.1 Stage 8A vs 8B Ablation Summary (`30` Folds per Arm)

| Target (`PDB`, Release, Challenge) | Arm | Strategy | Prot `pLDDT` | P–L Clash (`<2 Å`) | Backbone Motion (`holo Cα` / Flap / Lobes) | Target Pose (`min global` / `pocket` BiSyRMSD) | Blind `Top-1` | Max `lDDT-PLI` | Hits (`<2 Å` / `<5 Å`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`9PRE`** (`2026-03-25`, DsbA + `A1CJH`, `6.4 Å` cryptic flap) | `ref_full_unsteered` | Unsteered baseline (full MSA) | `97.7` | `0.0%` | `holo 0.92 Å`; flap `1/30` open | `11.65 / 11.69 Å` | `13.17 Å` | `0.109` | `0 / 0` |
| **`9PRE`** | `8A_sh16_sp128_f60_t105_m1auto_b145` | Stage 8A sparse (`MINN=128`) + ligand | `96.3` | `40.0%` | `holo 1.60 Å`; flap `0/30` open (`208t` below `385t` stream threshold) | `8.65 / 8.55 Å` | `14.30 Å` | `0.218` | `0 / 0` |
| **`9PRE`** | **`8B_blind_full_ppT175_b80_m1auto`** | **100% Blind `PP_TEMP=1.75` (`|i-j|>=12`), full MSA, `b80`** | **`96.0`** | **`0.0%`** | **`holo 1.04 Å`; flap `10/30` open (`min 0.77 Å`)** | **`1.12 / 1.10 Å`** | **`1.12 Å` (`rank #1/30`, `ipTM 0.900`)** | **`0.821`** | **`1 / 7`** |
| **`9PRE`** | `8B_surg_sh16_flap_ppR4_b80_m1auto` | Surgical flap (`PP_RES=160-178, XOR=1`) + `sh16` | `94.7` | `0.0%` | `holo 1.68 Å` (winner `seed53_s3`) | **`0.98 / 1.09 Å`** | `rank #3/30` (`ipTM 0.910`) | `0.790` | `1 / 15` |
| **`9MJU`** (`2026-01-14`, WRN + `A1BL1`, `17.1 Å` N/C-lobe hinge) | `ref_full_unsteered` | Unsteered baseline (full MSA) | `86.0` | `0.0%` | `holo 16.03 Å` (`min 15.26 Å`); `N=1.02, C=1.37 Å` | `5.31 / 1.21 Å` | `6.15 Å` | `0.821` | `0 / 0` |
| **`9MJU`** | `8A_sh16_sp128_f60_t105_m2_t250_b80` | Stage 8A sparse (`MINN=128`, `avgKeep 0.819`) + ligand | `85.1` | `53.3%` | `holo 17.54 Å` (`min 16.37 Å`) — sparse alone fails to swing hinge | `6.62 / 1.83 Å` | `7.43 Å` | `0.722` | `0 / 0` |
| **`9MJU`** | **`8B_surg_full_lobe_ppT40_b80_plNat`** | **Inter-lobe boundary `PP_RES=1-233, XOR=1, PP_TEMP=4.0`, zero ligand steering** | **`84.2`** | **`0.0%`** | **`holo 13.84 Å` (`min 5.12 Å`, `~12 Å` swing); lobes intact `N=1.01, C=1.55 Å`** | **`0.97 / 0.61 Å`** | `6.34 Å` (`winner ipTM 0.980`) | **`0.851`** | **`2 / 7`** |
| **`9MJU`** | `8B_surg_full_lobe_ppR20_b80_plNat` | Inter-lobe repulsion (`PP_REPEL=20, XOR=1`), zero ligand steering | `84.1` | `23.3%` | `holo 16.03 Å` (`min 4.53 Å`); lobes intact `N=1.08, C=1.54 Å` | **`1.59 / 0.57 Å`** | `5.40 Å` | `0.843` | `1 / 4` |

### 10.2 Honest Negative & Mechanistic Insight on `PPARγ + T2384` (`PDB 3K8S`)

Across all Stage 8B blind and surgical Ω-loop arms on `3K8S` (`stage8_backbone_steering.json`), single-ligand steering remained **`0/30` on `siteB_omega`** (`min 8.09–9.71 Å`, while `siteA_u_pose` remained `0.89–1.05 Å` with `11–26/30 < 2 Å`). Inspection of the `3K8S` Chain B crystal structure explains why: `3K8S` Chain B is a **cooperative two-ligand stacked pocket** where `siteA_s_flip` and `siteB_omega` occupy the cavity simultaneously and stabilize each other's geometry. Modeling a single copy of `Z27` lacks the cooperative partner needed to hold the Ω-loop open — directly motivating **multi-ligand stoichiometric steering** as the natural next step.

![Figure S3: Before-and-after pocket coordinate gallery across steering modes](../figures/fig3_before_after_pocket_discovery.png)

*Figure S3. Detailed before-and-after pocket coordinate gallery comparing unsteered lock-in against training-free steered discovery across core benchmark systems.*
