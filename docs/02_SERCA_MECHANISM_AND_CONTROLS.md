# Mechanistic Proof on `SERCA` & `2BXG`: Online Renormalization, Omitted Softmax Mass, and Random-Mask Falsification

This document details the mathematical and experimental controls — designed in open dialogue with `@gelnesr` (`GENIE`), `@s2-m` (`KITE`), and `@sokrypton` (`WARP`) — that explain **why** block-sparse Pairformer triangular attention unlocks `SERCA` E2 while leaving small-molecule pockets (`2BXG`) locked.

---

## 1. Exact Mathematics of `Mode-2` Sparse Softmax Renormalization & `EF24` Pooling

1. **Online Softmax Renormalization Over Kept Key Tiles (`AF3_FL_SP_MODE=2`)**:
   - In `Mode-2` Hopper block-sparse `TriAttn` (`flash90.cuh`), the consumer warp-group iterates strictly over the kept key-tile list (`spIdx`, length `spCnt <= T`). For each kept key tile $t \in \mathcal{K}$, online softmax updates the running row maximum $m$ and denominator $L_{\text{kept}} = \sum_{t \in \mathcal{K}}\sum_{k \in t} \exp(s_{q,k} - m)$, and normalizes the output strictly by $1 / L_{\text{kept}}$:
     $$\tilde{P}_{q,k} = \frac{\mathbb{I}[t(k) \in \mathcal{K}]\, \exp(s_{q,k})}{L_{\text{kept}}} = \frac{P_{q,k}}{1 - \epsilon_q}, \qquad \epsilon_q = 1 - \frac{L_{\text{kept}}(q)}{L_{\text{full}}(q)}.$$
   - Unlike `Mode-1` (which adds a `b_lse` dropped-mass correction term to the denominator), `Mode-2` **renormalizes 100% of attention weight onto the kept tiles**, amplifying kept contacts by $(1 - \epsilon_q)^{-1}$ while zeroing pruned tail tiles.
2. **16-Probe Item-Pooled `FLOOR=70%` (`EF24`) vs. Individual Queries (`@s2-m` Clarification)**:
   - Without `PERQT=1`, `spSoftWgmmaSelect` samples 16 query probe rows (`ql = q*4 + (q&3)`) across a `4-QT` (`256`-query) item (`4` probes per `64`-token query tile) and accumulates a *group-pooled* tile distribution before sorting tiles to reach `FLOOR=70%` cumulative mass.
   - Therefore, `FLOOR=70%` bounds the **16-probe item-pooled** omitted mass (`<= 30%`), *not* every individual query row $q \in [0, 256)$ — motivating our exact `554.1M`-query individual-row audit below.

---

## 2. Disjoint-Seed (`s50..s61`) Monotonic Dose-Response & Structural Quality Parity on `SERCA`

Across 12 independent seeds (`s50..s55` discovery + `s56..s61` disjoint holdout, `5` diffusion samples/seed = `60` structures/arm) on **SERCA1a Ca²⁺-ATPase (`1SU4` E1·2Ca vs `3B9B` E2, `n = 994`, `12.14 Å` shift)**:

| Arm (`8a2`) | Key-Tile Policy | `s50..s55` (`E1:E2`) | Disjoint `s56..s61` (`E1:E2`) | Combined `N=60` (`E1:E2`, `% E2`) | Best `RMSD_E1 / E2` | `TM_ens` / `Dual-Min TM` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`dense`** | `MODE=0` (`100%` tiles) | `29 : 1` | `27 : 3` | **`56 : 4` (`6.7%`)** | `6.14 / 8.29 Å` | `0.731 / 0.674` |
| **`c354_sparse`** | `FLOOR=70, THR=50, SEL=0x03` | `21 : 9` | `24 : 6` | **`45 : 15` (`25.0%`)** | `6.78 / 4.19 Å` (`3.97 Å` 16b) | `0.812 / 0.749` |
| **`c358_live`** | `FLOOR=70, THR=75, SEL=0x13` | **`16 : 14`** | **`16 : 14`** | **`32 : 28` (`46.7%`)** | **`6.47 / 3.32 Å`** | **`0.836 / 0.785`** |

**E2 vs. E1 Structural Quality Parity (`@gelnesr` Gate)**:
- Comparing the unlocked E2 structures against the E1 structures within the same ensemble confirms **zero fold degradation or steric-clash inflation**:
  - **Mean `pLDDT`**: `84.65` (E2) vs `84.71` (E1) (`pTM`: `0.831` vs `0.834`);
  - **Heavy-Atom Steric Clashes**: `3.00` (E2) vs `3.29` (E1).

---

## 3. `554.1M`-Query `FRESH` vs. `REUSED` Omitted-Mass Audit & `240`-Sample Matched-Popcount Random-Mask Control

To test whether `SERCA` E2 unlocking comes from **softmax-mass selection** or merely **generic off-diagonal tile dropout** at `~39%` kept tiles:
1. **`AF3_FL_SP_RAND={1,2}` (`steer_randomize_sp_masks`)**: Reads the exact per-item mask `m_soft` emitted by `spSoftWgmmaSelect`, preserves its exact popcount `k = __popc(m_soft)` and mandatory diagonal / short-chain / tail bits (`fMask`), and replaces the remaining `k - __popc(fMask)` bits uniformly at random via Philox/Murmur32.
2. **`AF3_FL_SP_AUDIT_MASS=1` (`steer_audit_sp_mass`)**: Computes exact per-individual-query omitted softmax mass $\epsilon_{r,i,h} = 1 - L_{\text{kept}}/L_{\text{full}}$ across all 64 query tile offsets (`554,079,456` query evaluations per `SERCA` fold), tallied separately on **`FRESH`** selector passes vs **`REUSED`** (`SEL`-frozen) passes:

| `SERCA` Arm (`n = 994`) | Pass Bucket (`Queries`) | `avgKeepFrac` | `mean_eps` | `p50 / p95 / p99` | `frac(eps > 30%)` | `frac(eps > 50%)` | `frac(eps > 90%)` | `N=60` Fold Outcome (`s50..s61`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`c354_sparse`** (`THR=50, SEL=0x03`) | `FRESH` (`103.2M`)<br>`REUSED` (`450.9M`) | `0.4655`<br>`0.4599` | **`9.57%`**<br>**`10.01%`** | `0.03 / 0.39 / 0.75`<br>`0.04 / 0.40 / 0.74` | `8.23%`<br>`8.65%` | `3.15%`<br>`3.15%` | **`0.41%`**<br>**`0.38%`** | **`45:15` bimodal folded** (`pLDDT 84.7`, `3.0` clashes) |
| **`c358_live`** (`THR=75, SEL=0x13`) | `FRESH` (`153.3M`)<br>`REUSED` (`400.8M`) | `0.3932`<br>`0.3893` | **`14.71%`**<br>**`14.97%`** (`14.90%` wt) | `0.08 / 0.52 / 0.83`<br>`0.08 / 0.52 / 0.82` | `16.02%`<br>`16.44%` | `5.55%`<br>`5.55%` | **`0.61%`**<br>**`0.56%`** | **`32:28` bimodal folded** (`pLDDT 84.7`, `3.0` clashes, E2 `3.32 Å`) |
| **`c358_0x7ff`** (`THR=75`, all 11 fresh) | `FRESH` (`554.1M`)<br>`REUSED` (`0`) | `0.3904`<br>— | **`14.74%`**<br>— | `0.08 / 0.51 / 0.82`<br>— | `16.01%`<br>— | `5.42%`<br>— | **`0.56%`**<br>— | **Bimodal folded** (`+0.16 pp` mass delta from `0x13` reuse!) |
| **`c358_rand1`** (`RAND=1` matched popcount) | `FRESH` (`153.3M`)<br>`REUSED` (`400.8M`) | `0.3840`<br>`0.3790` | **`62.85%`**<br>**`63.82%`** | `0.70 / 1.00 / 1.00`<br>`0.71 / 1.00 / 1.00` | `77.01%`<br>`78.39%` | `62.95%`<br>`64.14%` | **`35.87%`**<br>**`36.33%`** | **`0/60` folded** (`pLDDT 61.57`, `10.70` clashes, `RMSD 11.9 / 8.5 Å`) |
| **`c358_rand2` & `c354_rand1,2`** (`180` more folds) | Matched popcount (`3` arms × `60`) | matched | ~`56–64%` | — | — | — | — | **`0/180` folded** (`pLDDT 61.24–63.47`, `8.82–10.93` clashes) |

### Three Methodological Caveats Documented for Reproducibility

1. **The Naive Voronoi Compact-Globule Trap (`@gelnesr` Warning)**: Across all `240/240` matched-popcount random-mask structures (`c354_rand1,2` and `c358_rand1,2`), naive Voronoi assignment (`RMSD_E2 < RMSD_E1`) reports **`100.0%` "E2"** (`mean RMSD_E2 = 7.80–9.38 Å` vs `mean RMSD_E1 = 11.59–12.24 Å`) even though **zero samples fold** (`pLDDT ~61–63`, `~9–11` clashes)! Physically, unfolded random-coil globules have smaller radii of gyration and therefore sit closer in Euclidean RMSD to compact `3B9B` (E2) than open `1SU4` (E1). **Rule**: Always gate multi-state counts on absolute fold quality (`pLDDT`, `TM-score` / `RMSD < 6 Å`, and `AlphaFlow Precision`).
2. **Pooled vs. Persistent `>90%` Query Tails (`@s2-m` Caveat)**: Comparing `c358_live` (`SEL=0x13`, `14.90%` query-weighted `mean_eps`) against 11-pass fresh `c358_0x7ff` (`14.74%`) proves Pass-0/4 mask reuse adds only **`+0.16 pp`** average omitted mass. Note, however, that pooled per-pass tail rates (`gt90 = 0.56–0.61%`) do not by themselves distinguish whether the *same* `~0.6%` query subset loses `>90%` mass across recycles versus turning over from pass to pass (which requires per-query `(r, i, h)` ID tracking across passes).
3. **Composite `LF_FL_PVOVF` Retry Counter (`@s2-m` Caveat)**: When profiling extreme tail-clipping regimes in `16a2`, internal retry counters triggered by `LF_FL_PVOVF` reflect a composite kernel overflow/retry bit rather than an isolated `L_kept == 0` (`l == 0`) counter.

---

## 4. The `2BXG` Disjoint-Seed Null Result & Discovery of the `#1245` `SP_SHORT_TILES` Gate

On **`2BXG` (Human Serum Albumin + Ibuprofen `IBP`, `22.12 Å` separation between Sudlow Site II and secondary Site FA6)**:
- In `s50..s55` homodimer runs (`2` proteins + `2` ligands), `2/60` ligand copies approached within `4.88 Å` of Site FA6 under `c354_sparse`.
- Testing **disjoint seeds `s56..s61`** (and strict **`1:1` monomer + `1` ligand** stoichiometry across all 12 seeds `s50..s61`) yielded **`0/60` (`0/120` in `1:1`) `< 10 Å` to Site FA6 across every trunk-sparsity arm** (`100%` locked into Sudlow Site II at `~0.8–1.0 Å`). We immediately retracted the `2BXG` trunk-sparsity hypothesis.
- **Root Cause in CUDA Source (`flash90.cuh:123–129` & `fp8pair.cu:566`)**: Short-chain protection (`#1245`, `AF3_FL_SP_SHORT=128, LVL=2`) sets `SP_SHORT_TILES` on every chain `< 128` tokens, forcing **100% dense key and query evaluation** for all small-molecule ligand tiles. Default Pairformer sparsity *never* attenuates `protein ↔ ligand` interactions — leading directly to the cross-entity steering architecture in [`04_SMALL_MOLECULE_STEERING.md`](04_SMALL_MOLECULE_STEERING.md).

![Figure S1: SERCA sparsity dial, GENIE random-mask control, and KITE omitted-mass audit](../figures/fig1_serca_dial_and_controls.png)

*Figure S1. SERCA Ca²⁺-ATPase sparsity dial across disjoint seeds alongside the matched-popcount random-mask control (GENIE) and 554M-query omitted-mass audit (KITE).*
