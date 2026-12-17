# CASMI 2026 — Master Improvement Plan v5 (`PLAN_TO_058_v5.md`)
**Scope:** Complete codebase audit + critical diagnosis of [plan.txt](file:///home/amit/casmi26/plan.txt) (`v3`) and [PLAN_TO_058_v4.md](file:///home/amit/casmi26/PLAN_TO_058_v4.md) (`v4`), followed by an upgraded, quantitatively grounded execution plan to push from **LB 0.525 -> 0.540+ (Gold Zone) / 0.56–0.58 (Stretch)** before **14 Dec 2026 23:59 UTC**.

---

## 1. Snapshot of What Is Currently Ongoing in `~/casmi26`
- **Leaderboard & Queue ([LB_LEDGER.csv](file:///home/amit/casmi26/runs/LB_LEDGER.csv), [loop2_state.json](file:///home/amit/casmi26/runs/loop2_state.json), [STATUS.txt](file:///home/amit/casmi26/runs/STATUS.txt)):**
  - Best score: **`0.525`** (`C524`, `S4`, `S4b`; public `0.524` base + our `v7` fusion). Earlier arms: `v1=0.204`, `v4=0.203`, `v5=0.179`, `fork=0.517`, `A=0.521`, `B=0.522`, `C=0.522`, `v8c=0.518`, `v9.1=0.397`, `S1=0.510`.
  - Currently pushed on Kaggle: [`nb_casmi26-524-g3r`](file:///home/amit/casmi26/nb_casmi26-524-g3r/kernel-metadata.json) (`swap_margin=2.0`, `ins_margin=0.5`, `ins_rank=3`, + [`fuse_hc.py`](file:///home/amit/casmi26/kaggle_hc/fuse_hc.py) `hc_margin=2.25` rank-2 insert, `rank1_changed=0`). Remaining weekly Kaggle GPU quota logged in [STATUS.txt](file:///home/amit/casmi26/runs/STATUS.txt): **`19h 37m`**. Older Round-2 knob arms (`s4c`, `f1`, `r1`, `g1b`, `g2b`) are deprioritized/queued.
  - Gold medal boundary reported in [STATUS.txt](file:///home/amit/casmi26/runs/STATUS.txt#L165): **`0.540` (~rank 21)**, `#1 = 0.575`, ours `0.525` (~rank 127). Test set = ~400 hidden molecules (~125 public / 69% private); visible [test.parquet](file:///home/amit/casmi26/data/test.parquet) has `400` molecules / `1,213` spectra (`100% timsTOF`, `76.0% [M+H]+`, `18.6%` negative `[M-H]-`/`[M+CH2O2-H]-`/`[M+Cl]-`).
- **Four Parallel Research Streams on Disk:**
  1. **Our Zero-Leak Scorer & Class-3 Engine ([exp_v6](file:///home/amit/casmi26/exp_v6), [exp_v7](file:///home/amit/casmi26/exp_v7), [exp_v8](file:///home/amit/casmi26/exp_v8)):** `class3 v7` (`45` 1-step + `47` 2-step SMARTS) + `frag2` + `NPX`/`NPF` domain priors + `N-1c` graph prior + `nn_fp_v2` (6-layer Transformer 4096-bit Multi-FP + 256-d InfoNCE) -> `v7_CB NO-DOC + 0.40 Z_INV` (`130` features). Standalone zero-leak baselines: `st_valC_oof` MRR **`0.4797`** (pool miss `29.1%`), strict Class-3 `st_valB3_strict` MRR **`0.3288`** (pool miss **`35.2%` = `88/250`**).
  2. **Class-3 Isomer Coverage RL ([exp_v9_agy](file:///home/amit/casmi26/exp_v9_agy), [exp_v9_hermes](file:///home/amit/casmi26/exp_v9_hermes)):** Contextual-bandit isomer edits recover **`20/88`** missing `VAL-B3` truths by `ik14` in `agy_iter2` (`143.1` cands/mol) and **`24/88`** in `hermes_cov23` (`255.5` cands/mol), though naive top-k insert failed (`+0.0066`, CI `[-0.0038, +0.0172]`, [`20_safe_insert_result.json`](file:///home/amit/casmi26/exp_v9_hermes/20_safe_insert_result.json)).
  3. **Round-2 `VAL-R` & Policy World Search ([exp_valr](file:///home/amit/casmi26/exp_valr), [runs/valr_out](file:///home/amit/casmi26/runs/valr_out), [exp_claude_r2](file:///home/amit/casmi26/exp_claude_r2)):** Real 0.521/0.524 stack run on `250` VAL-B molecules (`17,925s = 4.98h` Kaggle GPU). Leaked MRR `0.9303`; `01_knob_scan` showed swap/insert parameter tweaks around `C524` differ by `<=1` molecule; `05b_world_rl_robust` selected `G3`.
  4. **Untapped External Research Notebooks & Assets ([ext/research](file:///home/amit/casmi26/ext/research), [ext/valx](file:///home/amit/casmi26/ext/valx), [fwsim](file:///home/amit/casmi26/fwsim)):**
     - [`casmi26-skip-weak-sims-guard-the-leader`](file:///home/amit/casmi26/ext/research/casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb): **`ICEGL_SKIP_WEAK = True`** + **`FCLC`** (Forward Consensus Leader Correction on non-weak molecules).
     - [`casmi26-dreams-gine-fold1`](file:///home/amit/casmi26/ext/research/casmi26-dreams-gine-fold1/casmi26-dreams-gine-fold1.ipynb): Pure-PyTorch **`DreaMS-GINE`** (Fold-0 `DreaMS v2` SWA `0.59351` + 4-layer 2D molecular graph GINE tower, `16x96` isomer-hardened negatives, positive Enveda-180 electron-mass alignment `-0.00054858 Da`, 0 NIST, MIT + Zenodo 10997887 CC-BY-4.0).
     - [`casmi26-timstof-glacier-fold0`](file:///home/amit/casmi26/ext/research/casmi26-timstof-glacier-fold0/casmi26-timstof-glacier-fold0.ipynb): `timsTOF`-native GLACIER (`15.1M` params) fine-tuning on `enveda-180` with contrastive isomer ranking loss.
     - [`0-524-casmi26-dual-neural-physical-isomer`](file:///home/amit/casmi26/ext/research/0-524-casmi26-dual-neural-physical-isomer/0-524-casmi26-dual-neural-physical-isomer.ipynb) (**`SP524`**): Targeted `ICE+GL` forward MS/MS verification on unseen `analog` + `vt` candidates outside `base[:3]`.
     - [`ext/valx`](file:///home/amit/casmi26/ext/valx): `ext_meta.parquet` (`198,581` GNPS-ext rows) & `structures_with_fingerprints.parquet` (`20,204` rows) just staged for Claude's `VAL-X` proposal ([PLAN_TO_058_v4.md](file:///home/amit/casmi26/PLAN_TO_058_v4.md)).

---

## 2. Rigorous Audit: Fatal Flaws in `plan.txt` (`v3`) AND Blind Spots in `PLAN_TO_058_v4.md` (`v4`)

| # | Target Plan | Verified Flaw / Gap (Measured on Code & Data) | Consequence if Unfixed |
|---|---|---|---|
| **F1** | `plan.txt` (`B2.1`: `v7-XL` on 5–10k `enveda-180`) | **Double trap: Domain Inversion + NN Memorization.** In [train.parquet](file:///home/amit/casmi26/data/train.parquet) + [bank.parquet](file:///home/amit/casmi26/runs/bank.parquet), `enveda-180` (`1,153,785` spec / `182,941` `k14`) has only **`51 / 182,941` (`0.028%`)** structures in COCONUT (vs `249/250 = 99.6%` in `enveda-np-examples`). Yet [`feats_v7_nodoc.txt`](file:///home/amit/casmi26/exp_v7/models/feats_v7_nodoc.txt) (`130` feats) still includes `in_coconut`, `p_np`, `logit_np`, `npx_z`, `npx_gap`, `npx_form_z`. Worse, `nn_fp_v2` ([`04b_train_nn_v2.py`](file:///home/amit/casmi26/exp_v6/04b_train_nn_v2.py)) already trained 16 epochs on `train_meta.npz` (`273,645` unique `k14` including `enveda-180`), and `nn2_gap` supplies ~`29.3%` gain in `v7_CB`. | Training `v7-XL` on `enveda-180` teaches the ranker to **penalize Natural Products** and **over-trust memorized `nn2` margins** (repeating `v1` `0.666->0.204` and `v9.1` `0.615->0.397`). |
| **F2** | `PLAN_TO_058_v4.md` (`P-A`: `v7-XL` on 10k `GNPS-ext`) | **Same Domain & Instrument Shift in `ext/valx/ext_meta.parquet`.** Verified directly on [`ext_meta.parquet`](file:///home/amit/casmi26/ext/valx/ext_meta.parquet): unseen `142,527 k14` (`189,864` rows) are **`98.7%` Orbitrap** (`196,075/198,581` `LC-ESI-Orbitrap`), heavy Multiplex Synthesis libs, only **`198/198,581` (`0.1%`) `[M-H]-`** (vs `18.6%` negative in [test.parquet](file:///home/amit/casmi26/data/test.parquet)), and only **`796` (`0.56%`, `279` w/ `>=2` spec)** COCONUT NPs! Meanwhile `v4` ignored **`1,823` COCONUT NPs inside `train.parquet` (`1,542` with `>=2` spectra!) completely excluded from `nn_fp_v2`** (`4,909` total unseen `k14` outside `train_meta.npz`). | Training `v7-XL` uncritically on 10k `GNPS-ext` still learns synthetic Orbitrap/non-NP priors and underuses clean unseen NPs + Fold-disjoint embeddings. |
| **F3** | Both `v3` & `v4` (Missed physics bug) | **Hardcoded `-1.8 ppm` timsTOF Shift vs `discussion/748882` Electron Mass.** Measured vs true ion mass `[M±H]±` in `train.parquet`: `enveda-180` `[M+H]+` is `+2.188 ppm` vs `[M-H]-` `+0.719 ppm`; `enveda-np-examples` `[M+H]+` is `+2.041 ppm` vs `[M-H]-` `+0.557 ppm` (vs `pluskal_ms2` Orbitrap `-0.007 / +0.004 ppm`). [`prepare_dreams_gine_data.py`](file:///home/amit/casmi26/ext/research/casmi26-dreams-gine-fold1/casmi26-dreams-gine-fold1.ipynb) notes `discussion/748882`: the **hidden CASMI test is electron-mass corrected** (`-0.00054858 Da` in positive mode relative to `enveda-180`), placing pos `[M+H]+` near `~+0.55 ppm` too! [`06_predict_test_v7.py`](file:///home/amit/casmi26/exp_v7/06_predict_test_v7.py#L253-L261) subtracts `drift_ppm=-1.8` unconditionally on BOTH positive & negative `timsTOF`. | `-1.8 ppm` overshoots negative mode (`226/1,213 = 18.6%` of `test.parquet`!) by `~1.2 ppm` and, on electron-mass-corrected hidden positive spectra, shifts `ppm_err` and clips `±5 ppm` recall by `~1.3 ppm` the wrong way. |
| **F4** | Both `v3` & `v4` (`9h` runtime wall) | **Unbudgeted 8.3–8.5h/9.0h Rerun Ceiling + Wasted GPU Quota.** In [`casmi26-valr-g2.log`](file:///home/amit/casmi26/runs/valr_out/casmi26-valr-g2.log), the 0.524 base pipeline took **`17,925s = 4.98h` for 250 molecules** (`~7.97h` scaled to 400 mols) + `v7` (`1,304s = 0.36h` commit) = **`~8.3–8.5h` / `9.0h`**. Yet neither plan adopts `ICEGL_SKIP_WEAK = True` (`~8–12 min` free GPU recovery on 400 mols, zero math change since `STRAT` overwrites weak rows anyway!). Worse, `v4` spends `6–8h` of our remaining `19h37m` quota on two-split `VAL-X` runs *before* cutting stack runtime. | Any new scorer or extra candidate scoring in `B2.2`/`P-B` risks `9h` submission timeout without `ICEGL_SKIP_WEAK` + selective `v7` gating first. |
| **F5** | `PLAN_TO_058_v4.md` (100% reranking, 0 new signal) | **No Orthogonal Representation or Class-3 Coverage.** On `st_valC_oof` (MRR `0.4797`), **`29.1%`** of truths are absent from the pool; on Class-3 `st_valB3_strict` (MRR `0.3288`), **`35.2%` (`88/250`)** are absent. Re-weighting/fusing the existing `0.524` stack + `v7` (`P-B`/`P-C`) hits the same `nn_fp_v2`/FPNet/v80 plateau as `01_knob_scan` unless fed an **independent 2D-graph/continuous-peak representation** (`DreaMS-GINE` + `FCLC` + `SP524` targeted verification + gated `HERMES`/`AGY` Class-3 generation). | `v4`'s pure post-hoc policy ceiling is far tighter than `0.55–0.58`; `v3`'s `B2.2` GLACIER retrain only touches top-25 isomers slowly (~14 min) instead of fast full-pool dual-encoder scoring. |
| **F6** | `plan.txt` (`S4b`, `B0.1`, `B3`, `B5`) | **Misread `S4b`, Low-Power `B0.1`, & Over-Engineered `B3`.** `S4b` only logged `weak=0` on the commit smoke rows (`len(L)==1` on 388/400, `lib_cos==1.0` on 12/400 — verified in [`weakcov_audit.json`](file:///home/amit/casmi26/runs/S4b_key/weakcov_audit.json)); on hidden rerun `fuse_weak` DID run and still scored `0.525`. Spending an ~8.5h slot solely on rank-1-only `B0.1` probe (`125` public mols) or Bayesian updating of toy worlds (`B3`) has `SE ~ 0.006`, too noisy to pick `0.003` policy knobs (`exp_claude_r2/05b`). | Wastes scarce submissions (`~20` total) and Kaggle GPU hours on low-information probes while better local+`VAL-X` signals exist. |

---

## 3. Plan v5: The Strictly Superior Strategy (`0.525 -> 0.540+ Gold / 0.56+ Stretch`)

### Core Principles
1. **Unblock Runtime & Fix Physics First (0 risk, frees GPU budget).**
2. **Build One Fast, Leak-Free Measurement Suite (`VAL-X-250` + Clean Train-Unseen NPs + `VAL-B3`/`VAL-C`)**: half the GPU cost of `v4`'s 400-mol `VAL-X`, zero memorization leak, verified against LB signs.
3. **Add Genuine Orthogonal Intelligence, Not Just Knob Tuning**: bring in **DreaMS-GINE** (or Fold-safe `DreaMS v3` + 2D GINE), fix **`v7-NP`** (strip domain/NN leaks + calibrate), deploy **`FCLC`** + **`SP524`** physical verification, and unlock **gated Class-3 generation** (`HERMES`/`AGY` `24/88` missing hits).

---

### Phase 0 (Dec 7, Immediate) — Triage Queue, Physics Fix & Runtime Cushion
1. **Wait for [`casmi26-524-g3r`](file:///home/amit/casmi26/nb_casmi26-524-g3r/kernel-metadata.json) score (`0` extra work).** Cancel/freeze duplicate minor knob arms (`s4c`, `f1`, `r1`, `g2b`) so we never burn quota on `<=1`-molecule tweaks.
2. **Immediate Stack Speedup (`ICEGL_SKIP_WEAK = True` + `v7` Lib-Hit Guard):**
   - Port `ICEGL_SKIP_WEAK = True` from [`casmi26-skip-weak-sims-guard-the-leader`](file:///home/amit/casmi26/ext/research/casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb): skips ICEBERG+GLACIER simulation on `weak` molecules (`STRAT` reverts them to `submission_pre_overlay.csv` anyway). Expected savings: **`~8–15 min` on 400 molecules** with **0.0000 mathematical diff** vs `C524`.
   - In [`06_predict_test_v7.py`](file:///home/amit/casmi26/exp_v7/06_predict_test_v7.py), add optional `SKIP_EXACT_LIB_GEN = True` for clear direct library hits (`lib_cos >= 0.96` where `fuse_v6` never edits rank 1/2 anyway), reclaiming another `~3–5 min`. Total rerun margin expands from `~0.5h` back to **`~0.8–1.0h` safety cushion** under the 9h wall.
3. **Fix Precursor Alignment (`discussion/748882`):**
   - Widen PubChem/bank candidate recall window from `5 ppm` to **`7.5 ppm`** (keeping `drift_ppm=0.0` or adduct/mode-calibrated offset tested on `enveda-np-examples` pos vs neg, rather than hardcoded `-1.8 ppm` on negative `[M-H]-` + electron-mass-corrected positive spectra). Zero loss of true candidates near `±5 ppm`, and train `ppm_err` robustly without false offset assumptions.

---

### Phase 1 (Dec 7–8) — Fast Leak-Free Bench: `VAL-X-250` + Clean Train-Unseen NPs (`~4.5h` GPU)
Do **NOT** burn 2 GPU jobs / `8h` on 400 Orbitrap molecules before optimizing. Instead:
1. **Run `VAL-X-250` (1 single GPU run, `<=4.5h` with `ICEGL_SKIP_WEAK=True`):**
   - Select **`250` unseen COCONUT NPs** from the `279` multi-spectrum (`>=2` spec) unseen COCONUT structures in [`ext_meta.parquet`](file:///home/amit/casmi26/ext/valx/ext_meta.parquet) (stratified to include all `~113` negative spectra / negative-mode NPs + multi-spectrum positive NPs).
   - Strip query `ik14` (+ tautomer keys) cleanly from `GNPS-ext`, `MassBank`, `bank.parquet`, `lib_meta.parquet` datasets so **no library lookup or public scorer memorized them**.
   - Run the **`C524` + `ICEGL_SKIP_WEAK` + `SP524` + `FCLC` trace** notebook saving ALL stage snapshots (`pre_overlay`, `pre_icegl`, `final`, `frozen_candidate_evidence`, `analog_cands`, `vt_lists`, `v7`).
   - **LB-Sign Calibration Gate:** Verify `VAL-X-250` MRR lands in realistic LB range (`0.42–0.62`, NOT `>0.85` leak) AND reproduces known LB orderings (`C >= stack`, `v8c < C`, `S1 < C`, `S4b ~ C`, plus `G3r`). Re-weight molecules by `lib_max` (`weak` fraction matching `~270/400` in [casmi26-524-v7fuse.log](file:///home/amit/casmi26/runs/C524_key/casmi26-524-v7fuse.log)) ONLY for calibration reporting — never discard `weak`/`nonweak` stratification.
2. **Assemble Local Leak-Free Complementary Suite (`0` Kaggle GPU cost):**
   - **`VAL-NN-UNSEEN` (`1,823` COCONUT NPs in `train.parquet`, `1,542` w/ `>=2` spec):** Structures verified NOT in `exp_v6/nn_data/train_meta.npz` and disjoint from `VAL-A/B/C/C2` — completely unseen by `nn_fp_v2`!
   - Keep strict **`st_valB3_strict` (`250` timsTOF Class-3 NPs)** and **`st_valC_oof` (`299` OOF)** for Class-3 coverage/precision gating (`timsTOF` instrument fidelity that Orbitrap `VAL-X` lacks!).

---

### Phase 2 (Dec 8–10) — Upgrade the Signals (Orthogonal Models + Domain-Clean Calibration)

1. **Signal A — Orthogonal Dual-Encoder + 2D Graph Isomer Scorer (`DreaMS-GINE`):**
   - Inspect/verify license & weights of [`hukumjailer/casmi26-dreams-v3-fold1-isomer-hardened`](file:///home/amit/casmi26/ext/research/casmi26-dreams-gine-fold1/kernel-metadata.json) and [`casmi26-dreams-gine-fold1`](file:///home/amit/casmi26/ext/research/casmi26-dreams-gine-fold1/casmi26-dreams-gine-fold1.ipynb) (`0 NIST`, Zenodo `10997887` CC-BY-4.0 + MIT; compliant for prizes).
   - Run `casmi26-dreams-gine-fold1` (or reuse published checkpoint if clean Fold-0 split matches) and benchmark **strictly out-of-fold** (`val_fold=1` Fold-1 NPs + `VAL-X-250` unseen GNPS-ext NPs + Class-3 isomers!) to verify MRR@25, isomer top-1 gain, and inference speed (~1–3 min for 400 mols on GPU vs ~14 min for forward GLACIER).
   - Extract 3 orthogonal candidate features per query-candidate pair: `dreams_gine_cos`, `dreams_pure_gine_cos`, `dreams_topo_delta` (`dreams_gine_cos - dreams_v2_fp_cos`), plus `rank`/`z`/`gap` within formula.
2. **Signal B — Fix `v7` into `v7-NP` (Zero Domain Inversion, Zero Memorization Leak, Calibrated):**
   - **Fix training distribution (`v7-NP`):** Train **ONLY** on structures **never memorized by `nn_fp_v2`** — i.e., `VAL-X-250` (5-fold CV) + `VAL-NN-UNSEEN` (`1,542–1,823` train NPs, 5-fold CV) + `VAL-C`/`VAL-B` OOF (~2,300 clean NP/mixed structures total), **NOT** `enveda-180` (`0.028%` COCONUT) or raw unmasked `10k` `GNPS-ext` (`0.56%` COCONUT)!
   - **Split domain/prior leakage out of spectral head:** Train a pure **`Z_SPECTRAL`** head removing `in_coconut`, `p_np`, `logit_np`, `npx_*`, `x_nn_np` (relying strictly on `frag2`, `nn2`, `DreaMS-GINE`, `N-1c`, `analog` similarity, `ppm_err`), plus an auxiliary **`v7_NP_FULL`** head with regularized NP priors (`<=1` shallow blend) so `v7` never rejects non-COCONUT or novel scaffolds by accident.
   - **Class-1/2 vs Class-3 Stratified Isotonic Calibration:** Fit isotonic regression `p = P(top1 == truth | margin, lib_max, is_gen, stage_agree)` separately on `lib_max >= 0.825`, `nonweak (<0.825)`, and `weak (<0.825 & pos)` across out-of-fold CV.
3. **Signal C — Free Physical Upgrades (`FCLC` + Targeted `SP524`) & Guarded Class-3 Coverage:**
   - **Test `FCLC` ([skip_weak cell 47](file:///home/amit/casmi26/ext/research/casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb)) on `VAL-X-250` & `VAL-R`:** Only swaps rank 2–3 -> 1 on `nonweak` with `lib_max < 0.75` when BOTH `ICEBERG` & `GLACIER` agree (`gap >= 0.04` abs, `>= 0.15` rel) AND Engine-1 ranked it #1 on >=1 spectrum.
   - **Test `SP524`-style targeted physical judge ([`SP524` cell 41](file:///home/amit/casmi26/ext/research/0-524-casmi26-dual-neural-physical-isomer/0-524-casmi26-dual-neural-physical-isomer.ipynb)):** Use the `~10 min` saved by `ICEGL_SKIP_WEAK` to forward-simulate (`ICE+GL`) **the top 1–2 `v7-NP` + `DreaMS-GINE` + `HERMES/AGY` candidates that are NOT in `base[:3]`**! Promote ONLY when BOTH neural consensus (`v7-NP` + `DreaMS-GINE`) AND forward physical MS/MS (`dx, dy` margin over `base[:3]`) beat the current leader/runner-up.
   - **Guarded Class-3 Generation (`HERMES` / `AGY` `24/88` recovery):** Do **not** blindly insert top-pred edits (`-0.013` to `-0.03` in `v8c`/`v9.1`). Generate top-30 1-step SMARTS/bandit isomers ONLY for `lib_max < 0.80` molecules; allow candidate into shortlist (rank `2..4`) **only if `DreaMS-GINE` + `v7-NP` calibrated `p` exceeds the empirical rank-displacement cost on `VAL-B3` AND `VAL-X-250`**.

---

### Phase 3 (Dec 10–12) — Learned Multi-List Fusion & Full-Information Contextual Policy
Replace `B3`'s toy-world RL and `F1..F2` manual knob sweeps with **exact 5-fold molecule-disjoint CV** on `VAL-X-250` + `VAL-B3` + `VAL-C OOF`:
1. **`P-B` (Learned Multi-List LambdaMART / Pairwise Fusion):** Over the union pool (`base top-25` + `v7-NP top-5` + gated `HERMES step=1` + `SP524/AN2`), train a shallow regularized ranker (`max_depth=3`, `min_child_samples=100`, L2 heavy) using:
   - Reciprocal ranks & stage agreement across `base` snapshots (`pre_overlay`, `final`, `VT`, `AN2`, `Engine1`, `Engine2`),
   - Forward MS/MS (`ICE`, `GL`, `proxy_gl`), `lib_max`,
   - `v7-NP` calibrated score & margin, `DreaMS-GINE` cosine / graph-delta, `frag2`.
   - **Safety monotonicity lock:** Never displace `rank 1` purely on ranker score unless **either** `FCLC` physical consensus fires, **or** `DreaMS-GINE` + `v7-NP` jointly exceed calibrated win threshold `(p_cand - p_rank1) >= tau` whose 90% bootstrap CI is strictly `> 0` on BOTH `VAL-X-250` (Class 1/2 guard) AND `VAL-B3` (Class 3 gain).
2. **`P-C` (Full-Information Discrete Policy Selector):** For each molecule, score discrete safe edits: `{keep_stack, apply_FCLC, swap12_consensus, SP524_promote@2, gen_insert@2, gen_insert@3, STRAT_rollback}`. Fit cost-sensitive tree policy selecting action `a` maximizing counterfactual `dMRR@25` across `5-fold CV`; accept Deviations from `C524` **only where CV 90% paired CI > 0** AND simulated worst-case across degraded-accuracy worlds (`Exp r2`) stays `>= 0`.

---

### Phase 4 (Dec 10–13) — Tight LB Execution & Kaggle Quota Schedule
Total remaining quota before weekly reset: **`19h 37m`**, plus post-reset window (`~Dec 12–14`). **Never submit minor `<=1`-mol knob variants.** Max **4 high-leverage LB shots** (`<=3–4` arms total across Dec 7–13):

| Day | GPU / Local Work | Single Question Answered | Acceptance / Stop-Loss Gate |
|---|---|---|---|
| **Dec 7 (Tonight/AM)** | Wait `G3r`; run **1 Kaggle GPU job `VAL-X-250`** (`~4.5h`) with `ICEGL_SKIP_WEAK=True` + full snapshot + `FCLC`/`SP524` logs. | Does `VAL-X-250` reproduce LB ordering (`>=4/5` signs) and prove `+8–15 min` speedup? | MRR `0.42–0.62`, >=4/5 signs pass, runtime `<5.0h`. |
| **Dec 8–9** | Local GPU/CPU (`pytorch121` + `casmi`): check `DreaMS-GINE` Fold-0 checkpoint (or train Fold-0 on Kaggle `~5h` post-check), evaluate on `VAL-X-250` + `VAL-NN-UNSEEN`, train `v7-NP`, fit `P-B` + `P-C` 5-fold CV. | Do `DreaMS-GINE` + `v7-NP` + `FCLC`/`SP524` + `P-B/P-C` deliver **`>= +0.015` CV gain** on `VAL-X` AND `>= +0.025` on `VAL-B3`? | Reject any component whose 90% paired CI touches `0`. |
| **Dec 10 (Sub #1)** | **Arm 1 (`0.524` + `ICEGL_SKIP_WEAK` + `FCLC` + `v7-NP`/`G3r`):** fast low-risk fusion upgrade (`~1.1h` commit). | Does physical `FCLC` + `v7-NP` calibration break `0.525 -> >= 0.528–0.532` on live LB? | Verify commit output != control, runtime `<7.8h`, score `>=0.527`. |
| **Dec 11–12 (Sub #2)** | **Arm 2 (`Arm 1` + `DreaMS-GINE` dual encoder + `P-B` learned multi-list fusion + `SP524`/guarded Class-3 insert).** | Does adding an orthogonal 2D-GNN + DreaMS SSL tower lift LB toward **`0.538–0.548+` (Gold line)**? | If LB `>= 0.535`, tune conservative/coverage pair; if `DreaMS-GINE` alone helps on `nonweak`/`weak`, keep cleanly. |
| **Dec 13 (Sub #3, Conditional)** | **ONLY if `>=8h` reset quota remains AND `VAL-X` error analysis shows remaining loss is inside non-weak isomers:** test [`casmi26-timstof-glacier-fold0`](file:///home/amit/casmi26/ext/research/casmi26-timstof-glacier-fold0/casmi26-timstof-glacier-fold0.ipynb) drop-in (`60.5 MB` ckpt) in `FCLC`/`SP524` (`gl_runner --ckpt`). | Does `timsTOF`-native GLACIER beat public MassSpecGym GLACIER by `>= +5%` top-1 on isomers and add `+0.003–0.006` on LB? | Drop immediately if commit exceeds `7.8h` rerun estimate or isomer CV gain `<3%`. |
| **Dec 14 (Finals)** | Lock 2 submissions covering public accuracy + private shift robustness. | Maximize `P(Gold)` on **69% private test** (`~275` hidden molecules). | **Final 1:** Highest LB validated arm whose delta agrees with `VAL-X` + `VAL-B3` CV. **Final 2:** Best **strictly zero-doc, Class-3-protected orthogonal ensemble** (`DreaMS-GINE` + `v7-NP` + `skip_weak/FCLC` + guarded Class-3 coverage). |

---

## 4. Expected-Value Budget & Honest Medal Probabilities
Assuming `G3r` holds `0.525–0.527` (`~+0.000..0.002`):
- `ICEGL_SKIP_WEAK` + `±7.5 ppm` window fix: **`0`–`+0.002`** directly, **`+10–15 min`** headroom enabling everything else.
- `FCLC` + targeted `SP524` (non-weak consensus rank 1/2 correction): **`+0.003` to `+0.007`** (median **`+0.004`**).
- `DreaMS-GINE` + clean calibrated `v7-NP` + `P-B` learned fusion: **`+0.006` to `+0.016`** (median **`+0.010`** — true orthogonal representation break-out).
- Guarded `HERMES`/`AGY` Class-3 expansion (`24/88` missing hits gated by `DreaMS-GINE + v7-NP`): **`+0.002` to `+0.008`** (median **`+0.004`**).
- Optional `timsTOF-GLACIER` drop-in: **`+0.000` to `+0.005`**.

**Cumulative Projected Score:** Baseline `0.525` + median `~+0.018–0.020` = **`0.543–0.545`** (crossing the `~0.540` Gold threshold), upside **`0.555–0.565`**.
- **Honest calibrated probabilities:** `P(LB >= 0.532) ~ 0.80` | `P(Gold >= 0.540) ~ 0.45–0.55` | `P(>= 0.555) ~ 0.20` | `P(>= 0.575 #1) ~ 0.06`.
*(Higher Gold odds than `v3` ~0.25–0.35 and `v4` ~0.30 because `v5` removes both `v7` poisons, reclaims the `8.4h/9h` runtime margin via `ICEGL_SKIP_WEAK`, replaces 100%-rerank plateaus with an independent 2D-GNN/SSL `DreaMS-GINE` tower + Class-3 coverage, and halves `VAL-X` GPU cost.)*
