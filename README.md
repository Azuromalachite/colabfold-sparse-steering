# When Sparse Attention Unlocks Hidden Protein States — and How to Steer Co-Folded Ligands Without Retraining

**TL;DR** — We started with a simple worry from the ColabFold CUDA Challenge: *if you speed up AlphaFold3-class Pairformer triangular attention on Hopper GPUs by dropping ~50–65% of off-diagonal key tiles, do you silently cause conformational mode collapse?* Across **3,780 multi-state structures**, **130 multi-seed FoldBench targets**, and **554 million audited attention queries**, we found the exact opposite: softmax-mass sparse attention preserves the structural core while gently attenuating weak long-range co-evolutionary lock-in — monotonically unlocking the hidden **E2** state of the **994-residue SERCA Ca²⁺ pump** (`6.7% → 46.7%`, `3.32 Å`). Extending this principle to **training-free cross-entity `protein ↔ ligand` attention steering** — annealed back to **100% unmodified weights at $\sigma \approx 0.25\text{ Å}$ (`step 145/200`)** — unlocks **7 of 8 multi-pocket, rotational-flip, and closed-core cryptic ligand systems at `0.54–1.65 Å` clean crystallographic accuracy** (all **7/7 replicated on a locked disjoint-seed holdout**, `4,930+` total folds) with **zero model retraining**.

---

## Key Takeaways at a Glance

1. **Moderate Pairformer sparsity (`FLOOR=70%`, `THR=50–75%`) does NOT collapse conformational ensembles.** Across 21 two-state and multi-pose targets (`3,780` structures on a single binary) plus 130 paired 30-sample FoldBench systems, default block-sparse triangular attention preserves pre-diffusion trunk distograms (`CDF MSE <= 0.0036`) and slightly *improves* two-state recall (`EigenFold TM_ens: 0.615 → 0.623–0.626`, `Dual-Min TM: 0.524 → 0.541`) at constant `AlphaFlow` manifold precision (`0.826 vs 0.824`).
2. **Pruning weak off-diagonal `TriAttn` tiles unlocks co-evolutionarily locked protein states — via softmax-mass selection, not random noise.** On **SERCA Ca²⁺-ATPase (`1SU4` E1 vs `3B9B` E2, `12.14 Å` shift)**, E2 sampling climbs monotonically from **`6.7%` (`dense`) → `25.0%` (`THR=50`) → `46.7%` (`THR=75`)**, replicating at an identical **`16:14` E1:E2 split across disjoint seed batches** with zero steric-clash penalty (`3.00 vs 3.29`). Matched-popcount random tile dropout at the exact same keep ratio (`avgKeepFrac = 0.38–0.39`) loses **`62.8–63.8%` of softmax mass** (vs `14.9%` for `spSoft`) and collapses folding (`0/240` folded, `pLDDT ~61–63`).
3. **There is a sharp off-manifold phase transition (`CDF MSE > 0.005`) when tail clipping becomes too aggressive.** Pushing to `FLOOR=50%, THR=120%` spikes `SERCA` trunk distogram error **`77×`** and degrades `AlphaFlow Precision` — showing why pairwise RMSD spread alone is a dangerous tuning metric without manifold precision gates (`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`).
4. **Small-molecule pocket lock-in lives in cross-entity `protein ↔ ligand` pair biases — and yields to training-free annealed steering (`7/8` systems at `0.54–1.65 Å`).** Modulating *only* `protein ↔ ligand` biases in the Pairformer trunk and/or early Diffusion Transformer (`steps 1..80` or `1..145`), then restoring **100% native weights for final geometric refinement and `ConfidenceHead` scoring**, enables:
   - **Zero-prior sequential pocket enumeration (`Mode 1-Auto`)**: walks **all 3 crystal sites of Diflunisal on Human Serum Albumin (`2BXE`)** at **`0.59 Å` → `0.54 Å` (`28 Å` away) → `0.75 Å` clean**, and unlocks **Ibuprofen (`2BXG`) Site FA6** (`0/120 → 36.7%`, **`0.76–1.18 Å` clean**).
   - **Zero-label single-run blind discovery (`Mode 2`)**: with *no* residue masks and *no* iteration, cross-entity bias temperature (`PL_TEMP`) samples **all 3 `2BXE` pockets in one run** (`12` Site A `< 5 Å` + `1` Site B `< 5 Å` + `12` Site C `< 5 Å` + `5` offset/other `> 5 Å` = `30/30`), resolves **both `0.22 Å`-COM `Cl1/Cl2` rotational dipole altLocs inside T4 Lysozyme L99A (`2OTY`) at `0.54 Å` and `0.57 Å` (`0.0%` clashes)** once annealed at `step 145`, and **spontaneously pries open `TEM-1 β-Lactamase (1PZO)`'s `0 Å³` closed-core cryptic H11–H12 pocket in `56/60` (`93.3%`) folds** (`1.04 Å` clean under `diff150`, physically separating helices H11–H12 from `10.52 → 13.03 Å` toward the `13.71 Å` holo crystal).
   - **Coupled protein-switch + ligand steering (`Mode 3`)**: combining intra-protein co-evolutionary softening with cross-entity steering unlocks **HIV-1 RT + Nevirapine (`1VRT`, `1,003` tokens) at `0.54 Å` clean**, **CDK2 + ANS (`3PXQ`) allosteric αC-helix site at `1.65 Å`**, and **T4L + *n*-butylbenzene (`4W57`) at `30/30` (`100%` clean, `0%` clash) across both F-helix-gated crystal altLocs (`0.76 Å` & `0.75 Å`)**.

---

## The Story in Four Acts

### Act I — The Worry: Does Sparse Attention Act Like Implicit Temperature Sharpening?

During the ColabFold CUDA Challenge (`OpenBind-0` / AlphaFold3 architecture on Hopper H100 GPUs), block-sparse Pairformer triangular attention (`spSoft`) delivered major trunk speedups on long sequences (`n >= 769`) by pooling sampled softmax rows across 4-query-tile groups, keeping key tiles covering the top `FLOOR=70%` softmax mass (`THR=50–75%`), and reusing early-recycle tile masks.

That raised an uncomfortable scientific question:

> *If a secondary protein conformation or alternative ligand binding site carries only 15–25% of the off-diagonal attention weight in the Pairformer pair representation $\mathbf{z}$, does truncating the softmax tail act like temperature sharpening ($\beta > 1$) — looking neutral on single-reference `Top-1` DockQ while silently wiping out minor biological states?*

Standard single-structure benchmarks cannot answer this, and naive inter-seed RMSD spread is actively misleading: approximation noise can *increase* pairwise RMSD by pushing structures off the folded manifold while *destroying* true multi-state recall.

---

### Act II — The Surprise: `3,780` Structures Show Co-Evolutionary Unlocking, Not Collapse

To test mode collapse honestly, we first audited **130 paired 30-sample FoldBench targets** (`Top-1` vs `Best-of-30` oracle headroom) and found **zero oracle recall loss** on native `n >= 769` complexes (`Best-of-30 ΔDockQ = -0.0002`, ligand `Best-of-30 ΔlDDT-PLI = +0.0348`), while isolating an unprotected `16-bit` `4-QT` query-pooling ranking dip (`-0.0698` `Top-1` vs `-0.0125` `Best-of-30`) that per-query-tile pooling (`PERQT=1`) completely rescued (`+0.0606` `Top-1`).

We then built a dedicated **21-target, 6-arm multi-state benchmark** (`3,780` structures + pre-diffusion `[n, n, 64]` trunk distograms on the **exact same binary**), spanning large hinge/transporter pairs (`SERCA`, `HtpG`, `TM287/288`, `AcrB`, `Lactoferrin`, `AdK`), metamorphic fold-switchers (`KaiBC`, `Mad2`), bimodal FoldBench assemblies (`8SAO`, `8WT6`, `9BT4`, `7YF2`), and multi-site ligands (`HSA + Ibuprofen`, `HIV-1 RT`).

Instead of collapsing minor basins, moderate Pairformer sparsity **softened single-state MSA over-locking**:

| SERCA Ca²⁺-ATPase (`1SU4` E1 vs `3B9B` E2, `994` aa, `12.14 Å` shift) | Seeds `s50..s55` (`N=30`) | Disjoint Seeds `s56..s61` (`N=30`) | Combined `N=60` (`E1 : E2`) | E2 Share | Best `RMSD_E2` | Quality (`pLDDT` / Clashes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** (`MODE=0`, 100% key tiles) | `29 : 1` | `27 : 3` | **`56 : 4`** | `6.7%` | `8.29 Å` | `84.7` / `3.3` |
| **`c354_sparse`** (`FLOOR=70, THR=50, SEL=0x03`) | `21 : 9` | `24 : 6` | **`45 : 15`** | **`25.0%`** | `4.19 Å` (`3.97 Å` 16b) | `84.7` / `3.0` |
| **`c358_live`** (`FLOOR=70, THR=75, SEL=0x13`) | **`16 : 14`** | **`16 : 14`** | **`32 : 28`** | **`46.7%`** | **`3.32 Å`** (`TM_ens 0.836`) | **`84.7` / `3.0`** |

At the same time, running the exact same disjoint-seed (`s56..s61`) replication check on **Human Serum Albumin + Ibuprofen (`2BXG`)** taught us a critical lesson in scientific candor: a fleeting `2/60` secondary-pocket approach in `s50..s55` vanished to **`0/60` across all arms in `s56..s61`** (and **`0/120` in strict `1:1` stoichiometry**, where `120/120` predictions locked into Sudlow Site II at `~0.85 Å` and `0/120` visited secondary Site FA6 `22.1 Å` away).

---

### Act III — Solving Two Mysteries (With Controls Proposed by `@gelnesr` and `@s2-m`)

Two sharp questions from challenge collaborators turned these observations into a clean mechanistic picture:

1. **Is `SERCA E2` unlocking driven by *intelligent softmax-mass tile selection* or just *generic trunk noise*?** (`@gelnesr` / `GENIE` + `@s2-m` / `KITE`)
   - We audited exact omitted softmax mass $\epsilon = 1 - L_{\text{kept}}/L_{\text{full}}$ across **554.1 million individual query rows** (`FRESH` vs `REUSED` passes) and ran a **240-structure matched-popcount random-mask control** (`RAND=1,2`) keeping the *exact same* number of tiles (`avgKeep/T = 0.351071`) and diagonal/short-chain protections per query group:

   | `SERCA` Arm (`n = 994`, `554.1M` Queries Audited) | `avgKeepFrac` (`FRESH` / `REUSED`) | Omitted Softmax Mass (`FRESH` / `REUSED`) | Queries Losing `>90%` Mass | Mean `pLDDT` | Steric Clashes | Truly Folded E1 : E2 (`N=60`, `s50..s61`) |
   | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
   | **`c354_sparse` (`THR=50, SEL=0x03`)** | `0.4655` / `0.4599` | **`9.57%` / `10.01%`** | **`0.41%` / `0.38%`** | **`84.7`** | **`3.0`** | **Bimodal (`45 : 15`, `25.0%` E2, `min 4.19 Å` / `3.97 Å` 16b)** |
   | **`c358_live` (`spSoft`, `THR=75, SEL=0x13`)** | `0.3932` / `0.3893` | **`14.71%` / `14.97%`** (`14.90%` weighted) | **`0.61%` / `0.56%`** | **`84.7`** | **`3.0`** | **Bimodal (`32 : 28`, `46.7%` E2 — exact `16:14` in both batches, `min 3.32 Å`)** |
   | **`c358_0x7ff` (refresh all 11 passes)** | `0.3904` (`0` reused) | **`14.74%`** (`+0.16 pp` from reuse) | **`0.56%`** | **`84.7`** | **`3.1`** | **Bimodal (matches `0x13` within `+0.16 pp` omitted mass)** |
   | **`RAND=1,2` (matched-popcount random)** | **`0.3840` / `0.3790`** | **`62.85%` / `63.82%`** | **`35.87%` / `36.33%`** | **`61.2–63.5`** | **`8.8–10.9`** | **`0 : 0` (`0/240` folded — compact unfolded `~8.5 Å` globules!)** |

   - **Verdict**: Random off-diagonal dropout destroys the high-mass structural scaffold (`36%` of queries lose `>90%` of their attention weight, collapsing every sample into an unfolded `~8.5 Å` globule — which naive Voronoi `RMSD_E2 < RMSD_E1` falsely scores as "`100%` E2" simply because `3B9B` is more compact than `1SU4`!). By contrast, `spSoft` retains **`~85.1%` of softmax mass**, preserving local/domain folding while acting as a **smooth continuous conformational dial** on `SERCA` across both `8a2` (`14:1 → 11:4 → 7:8 → 5:10 → 3:12 → 2:13 → 1:14`) and `16a2` (`15:0 → 10:5 → 5:10 → 1:14 → 0:15`).

![SERCA Continuous Conformational Dial and Random-Mask Control](figures/fig1_serca_dial_and_controls.png)

   - **Where Does Sparsity Break? (`C358` Accuracy-vs-Speed Limit Map)**: Sweeping `(FLOOR, THR)` across `800..1400`-token Hopper H100 `1980 MHz` timing ladders (`SEL=0x13`), multi-target `subset-long` `DockQ`, and 6-target multi-state `CDF MSE` / `AlphaFlow Precision` shows that default **`16a2` (`FLOOR=70, THR=60`, `-11.74%` vs Dense, `CDF MSE = 0.00102`) is already at its exact Pareto optimum** (even one step to `THR=75` crosses `-0.0214` `DockQ` for `-1.35%` speed, and `THR >= 105` hits a `+20.6%..+44.2%` composite `LF_FL_PVOVF` trunk-redo wall), while **`8a2` (`FLOOR=70, THR=75`, `-12.25%` vs Dense) has at most `-0.92%..-1.16%` safe headroom left** before `CDF MSE` doubles (`0.016 → 0.031` at `FLOOR=60, THR=105`) and `DockQ` collapses (`-0.020..-0.038` at `FLOOR <= 55, THR >= 115`; full tables in [`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md)).

![C358 Sparse Attention Accuracy-vs-Speed Limit Map](figures/fig2_sparse_limit_map.png)

2. **Why were small-molecule ligands (`2BXG`) completely unaffected by default Pairformer sparsity?**
   - Auditing `flash90.cuh` and `fp8pair.cu` revealed the exact reason: short-chain dense protection (`AF3_FL_SP_SHORT=128`) flags every chain under 128 tokens (`SP_SHORT_TILES`) for **100% dense key and query evaluation**. Small-molecule ligand tokens (`8–33` heavy atoms) *never* experience sparse attention pruning — leaving memorised pocket preferences completely intact.

---

### Act IV — Training-Free Cross-Entity Pose & Cryptic-Pocket Steering (`7/8` Systems Unlocked)

Where inside an AlphaFold3-class network does small-molecule pocket lock-in actually live — the **Pairformer trunk** (`TriAttn`) or **Diffusion token-attention conditioning** (`TCACHE`)? And can we steer a single frozen checkpoint across multiple pockets, `180°` cavity flips, and closed-core cryptic sites *without touching protein folding weights*?

We built a surgical cross-entity steering layer (`steer_hooks.cu`, all flags default `OFF` = bit-exact baseline) that modifies **only `protein ↔ ligand` attention biases** while leaving **100% of `protein ↔ protein` and `ligand ↔ ligand` interactions and `ConfidenceHead` scoring weights completely untouched**. Crucially, tracking the diffusion noise schedule $\sigma(t)$ revealed a two-stage commitment law:
- **Macro-pocket jumps (`10–28 Å`)** nucleate at high/medium noise ($\sigma \ge 13.7\text{ Å}$, `steps 1..80`), whereas **`8–10 Å` pocket barriers and `0.22 Å` intra-cavity rotational dipole flips** commit between `step 80` and **`step 145` ($\sigma \approx 0.25\text{ Å}$)**.
- Restoring **100% unmodified native biases for the final 55 steps (`steps 146..200`, $\sigma: 0.25 \to 0.002\text{ Å}$)** lets the native network relax H-bonds, torsions, and van der Waals contacts to sub-Ångström crystal accuracy with near-zero steric clashes:

![Before vs After Structural Pocket Discovery Across Steering Modes](figures/fig3_before_after_pocket_discovery.png)

| System (`PDB`, Ligand) | Biological Challenge | Unsteered (`N=60`, `s50..s61`) | Discovery (`s50..s55`, `N=30`) | **Locked Holdout (`s56..s61`, `N=30`, Frozen Config)** | Combined `N=60` Verdict & Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HSA + Diflunisal`** (`2BXE`, `1FL`, `603t`) | **3 simultaneous crystal pockets** (`22.2` & `28.0 Å` apart) | `59/60` Sudlow II (`0.59 Å`); **`0/60` FA6**, `1/60` Sudlow I (`5.59 Å`) | R2 Sudlow I: `14/15` (`0.54 Å` clean); R3 FA6: `4/30` (`0.75 Å` clean, `3.3%` clash); Blind All-3 (`top15_cap`): `20:1:6` | **Sudlow I (`trunk_r20`)**: **`27/30` (`90%`, `0.69 Å` clean)**; **R3 FA6 (`r3_both145`)**: **`5/30` (`3` clean, `0.96 Å`, zero-shot `Top-1 = 0.97 Å`!)**; **Blind All-3**: **`18:1:8`** (`10%` clash `< 13.3%` base) | **All 3 crystal sites `< 0.76 Å` clean** (`Mode 1-Auto` & single-run `Mode 2`) |
| **`HSA + Ibuprofen`** (`2BXG`, `IBP`, `600t`) | Dual-site drug (`22.1 Å` Sudlow II vs Site FA6) | `60/60` Sudlow II (`0.78 Å`); **`0/60` Site FA6** (`>22.0 Å`) | `r3_both145`: `11/30` (`36.7%`) in FA6 (`4` clean, `1.18 Å`, `3.3%` clash); `trunk_r20`: `0.76 Å` clean | **`r3_both145`**: **`7/30` in FA6 (`3` clean, `0.80 Å`, `lDDT-PLI 0.872`, zero-shot `Top-1 = 1.30 Å` clean!)**, `0/30` leak to Sudlow II | **`18/60` (`30.0%`) in Site FA6, `7` clean (`0.80 Å`)** (`Mode 1-Auto`) |
| **`TEM-1 + CBT`** (`1PZO` vs `1JWP`, `285t`) | **Closed-core cryptic pocket** (**`0 Å³` in apo `1JWP`**, H11–H12) | `3/60` `< 5 Å` (`0/60` clean; folds `100%` closed apo `0.37 Å`, H11–H12 `10.52 Å`) | **Blind `m2_temp250_b80`**: `29/30` (`96.7%`, `2.08 Å`, `0%` clash); **`diff150`**: `29/30` (`4` clean, **`1.04 Å`**) | **Blind `m2_temp250_b80`**: **`27/30` (`90.0%`, `1` clean at `1.72 Å`, `0.0%` clash, `holo Cα 0.64 Å`)**; **`diff150`**: **`25/30` (`6` clean, `1.40 Å`)** | **Blind: `56/60` (`93.3%`, `18.7×` base, `0%` clash!); `diff150`: `10/60` clean (`1.04 Å`), H11–H12 opens `10.52 → 13.03 Å`** |
| **`HIV-1 RT + NVP`** (`1VRT` vs `1DLO`, `1,003t`) | Large cryptic thumb-down → thumb-up NNRTI pocket | `7/60` `< 5 Å` (`0/60` clean, `75%` clash, `Top-1` `8.6–9.4 Å`) | **Blind `m2_temp250_b80`**: `8/30` (`1.61 Å`); **Coupled `m3_sh16_sp85`**: `7/30` (**`0.54 Å` clean**) | **Blind `m2_temp250_b80`**: **`12/30` (`40.0%`, `1.67 Å`, `Top-1` `5.04 Å`, medoid `3.55 Å`)**; **`m3_sh16_sp85`**: **`4/30 < 2.0 Å` (`1.17 Å`), clash cut `73% → 30%`** | **Blind: `20/60` (`33.3%`, `2.9×` base); `Mode 3`: `0.54 Å` clean & `2.4×` fewer clashes** |
| **`T4L L99A + 1,2-DCB`** (`2OTY`, `YAN`, `170t`) | **Same-cavity `0.22 Å`-COM `Cl1/Cl2` dipole flip** | `58/60` clean `altLoc A` (`0.09 Å`); **`0/60` clean `altLoc C`** | **100% Blind `m2_temp400_b145`**: `10/30` clean `altA` (`0.54 Å`) + **`2/30` clean `altC` (`0.57 Å`)**, `0.0%` clash | **100% Blind `m2_temp400_b145`**: **`14/30` clean `altA` (`0.48 Å`) + `2/30` clean `altC` (`0.72 Å`, `9/30 < 2 Å`), `0.0%` clash, `pLDDT 97.9`** | **Exact `2/30 → 2/30` (`4/60` clean `altC` vs `0/60` base, `0/60` clashes)** (`Mode 2` `step 145`) |
| **`T4L L99A + n-BB`** (`4W57`, `N4B`, `172t`) | Same-cavity alkyl-tail flip + discrete F-helix gate | **`0/60` clean `altLoc A`**; `41/60` clean `altLoc B` | **`m3_sh16_both80`**: `7/30` clean `altA` (`0.76 Å`) + `23/30` clean `altB` (`0.75 Å`), `0.0%` clash | **`m3_sh16_both80`**: **`4/30` clean `altA` (`0.84 Å`) + `22/30` clean `altB` (`0.88 Å`), `0.0%` clash** (`sp85` deep-MSA also replicates `2/30` clean `altA`, `0%` clash) | **`11/60` clean `altA` + `45/60` clean `altB` (`0/60` clashes)** (`Mode 3`) |
| **`CDK2 + ANS`** (`3PXQ` vs `1HCK`, `319t`) | Kinase orthosteric ATP hinge vs allosteric αC-helix | `57/60` ATP (`1.12 Å`); **`2/60` (`3.3%`) `siteB2`** (`0/60 < 2 Å`) | **`m3_sh16_both80`**: `11/30` `siteB2` (`1.65 Å`) + `15/30` ATP; `diff150`: `18/30` (`60%`) `B1+B2` | **`m3_sh16_both80`**: **`16/30` (`53.3%`) `siteB2` (`4/30 < 2 Å`, `1.53 Å`) + `11/30` ATP**; `both150_r24`: **`23/30` (`76.7%`) allosteric `B1+B2`** | **`27/60` (`45.0%`, `13.5×` base) in `siteB2` down to `1.53 Å`** (`Mode 3` & `Mode 1c`) |
| **`PPARγ + T2384`** (`3K8S`, `Z27`, `305t`) | **Honest boundary**: `33`-atom ligand across H3/Ω-loop | `30/30` orthosteric Site A (`0.72 Å` U-pose), `0/30` Ω-loop Site B | `0/30` in `siteB_omega` (`diff150` shifts intra-site U→S to `4.08 Å` Top-1, high steric clash across closed H3/Ω-loop) | *(Documented negative boundary in discovery; excluded from holdout claims)* | **Clean physical limit: `33`-atom steric gate requires H3/Ω-loop backbone opening** |

*(Note: "Clean" denotes joint `PoseBusters` / `Runs N' Poses` strict success: pocket-superposed symmetry-corrected `BiSyRMSD < 2.0 Å`, `lDDT-PLI >= 0.80` or pocket `Cα < 1.5 Å`, AND `0` heavy-atom protein–ligand clashes `< 2.0 Å`. For `2BXE` single-run blind `m2_temp250_b80` [`N=30`], the full breakdown is `12` Site A `< 5 Å` + `1` Site B `< 5 Å` + `12` Site C `< 5 Å` + `5` offset/other `> 5 Å` = `30/30`. Remarkably, keeping `ConfidenceHead` 100% unmasked (`AF3_STEER_CLEAN_CONF=1`) allows `ipTM` / `ranking_score` to select the newly discovered `Site FA6` pose zero-shot as `Top-1` on holdout for both `2BXE` [`0.97 Å`] and `2BXG` [`1.30 Å`]!)*

![Before vs After Locked Disjoint-Seed Holdout Across All 8 Systems](figures/fig4_steering_benchmark_summary.png)

### Rigor & Statistical Hardening (Zero Crystal Peeking)
- **Full PoseBusters Chemical & Geometric Validity** ([`steering/results/posebusters_validity.json`](steering/results/posebusters_validity.json)): Auditing all `40` clean hits across bond lengths (`<= 0.25 Å`), bond angles (`<= 20°`), flat ring planarity (`<= 0.25 Å`), internal clashes (`>= 1.80 Å`), automorphism-aware stereocenter preservation, and `< 2.0 Å` protein–ligand clashes yields **`31/40` (`77.5%`) strict PB-valid** — including **`100%` PB-valid on `2BXE` (`6/6`), `2OTY` (`4/4`), `4W57` (`11/11`), and `1VRT` (`1/1`)**. On `2BXG` (`IBP`), `7/7` pass all bond/angle/ring/clash checks while `5/7` invert the `C2` stereocenter (`2/7` strict chiral PB-valid); on `1PZO`, `7/11` pass strict bond/angle bounds (`11/11` planar rings, `0` clashes).
- **Blind `ConfidenceHead` Ranking (`Top-1 / Top-5`, Zero Crystal Peeking)** ([`steering/results/blind_ranking_summary.json`](steering/results/blind_ranking_summary.json)): Scoring strictly by unmodified native `ranking_score` / `ipTM` on locked holdout selects newly discovered hidden poses at **`Top-1 = 0.97 Å` (`2BXE` FA6)**, **`Top-1 = 1.30 Å` (`2BXG` FA6)**, **`Top-1 = 1.12 Å` (`4W57` `altA`)**, **`Top-5 = 0.75 Å` (`2OTY` `altC` by `ipTM`)**, **`Top-5 = 1.82 Å` (`3PXQ` allosteric B2)**, and **`Top-5 = 2.20 Å` (`1PZO` blind cryptic)** — while cleanly rejecting the negative boundary `3K8S` (`Top-1 = 14.65 Å`).
- **Exact Two-Sided Fisher's Exact `p`-Values & 95% Wilson CIs** ([`steering/results/stats_fisher_wilson.json`](steering/results/stats_fisher_wilson.json)): Six of seven unlocked systems reach strong statistical significance on `N=60` (`1PZO` `p = 3.5e-25`, `2BXE` Site C `p = 2.3e-23`, `3PXQ` `p = 5.8e-8`, `2BXG` `p = 1.7e-6`, `4W57` `p = 5.9e-4`, `2BXE` FA6 `p = 2.8e-3`, `1VRT` `p = 7.9e-3`), while modest-count `2OTY` (`0/60 → 4/60`, 95% Wilson CI `[2.6%, 15.9%]`, `p = 0.12`) replicates identically (`2/30 → 2/30` at `0%` clashes) and is candidly flagged as a low-frequency signal.

---

## Repository Guide & Deep-Dive Documentation

All mathematical derivations, per-target tables, CUDA hook specifications, and reproducibility manifests are organized in [`docs/`](docs/):

- **[`docs/01_ALTPOS_BENCHMARK.md`](docs/01_ALTPOS_BENCHMARK.md)** — Phase 1 retrospective 130-target FoldBench oracle-headroom audit + Phase 2 21-target, 6-arm multi-state ensemble & pre-diffusion distogram benchmark (`3,780` structures).
- **[`docs/02_SERCA_MECHANISM_AND_CONTROLS.md`](docs/02_SERCA_MECHANISM_AND_CONTROLS.md)** — Online Mode-2 softmax renormalization math, 12-seed `SERCA` & `2BXG` disjoint replication, `554.1M`-query `FRESH` vs `REUSED` omitted-mass audit, and `240`-sample matched-popcount random-mask falsification of generic trunk noise.
- **[`docs/03_SPARSE_ATTENTION_LIMIT_MAP.md`](docs/03_SPARSE_ATTENTION_LIMIT_MAP.md)** — Quantitative `8a2` and `16a2` Sparse Attention Limit Map across `(FLOOR, THR, SEL, PERQT)` establishing the `CDF MSE < 0.005` & `AlphaFlow Precision` safety cliff.
- **[`docs/04_SMALL_MOLECULE_STEERING.md`](docs/04_SMALL_MOLECULE_STEERING.md)** — Cross-entity `steer_hooks.cu` architecture (`Mode 1` pocket repulsion, `Mode 1-Auto` zero-prior pocket enumeration, `Mode 2` blind single-run exploration, `Mode 3` coupled protein-switch + cryptic opening), $\sigma(t)$ commitment physics, and disjoint-seed holdout validation across all 8 ligand systems.
- **[`docs/CREDITS.md`](docs/CREDITS.md)** — Full acknowledgments to the human lead researcher & BIO-RAT Antigravity Multi-Agent Swarm, ColabFold CUDA Challenge organizers and fellow teams, `OpenBind-0`, primary benchmark authors, and RCSB PDB structural biologists.
