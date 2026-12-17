# Past submissions = calibration data (Claude + Antigravity, shared)   — started 4 Dec 23:55 IST
Rule: a simulated gain counts only for evidence whose simulated-vs-real transfer has been CHECKED on the public LB.

| # | submission | evidence that carried the change | validation claimed | public LB | transfer |
|---|---|---|---|---|---|
| 1 | v1 own pipeline | own lib + analog (COCONUT+train) | VAL-A/B ~0.66 | 0.204 | **x0.3 (optimistic)**: VAL-B 94% in COCONUT |
| 2 | v4 own | own analog, ppm/drift tuning | VAL-B 0.506 | 0.203 | **optimistic** |
| 3 | v5 own + PubChem tier | own + doc prior | VAL-C 0.196 | 0.179 | ~0.9 (VAL-C ok for own pipeline) |
| 4 | fork (V66AG) | public stack | B3/F x0.7 + B/FD x0.3 = 0.518 | 0.517 | **1.0 (calibrated)** |
| 5 | A (0.521 base) | fork + formula overlay + ICEBERG/GLACIER isomer fusion | sim ICE fusion +0.028 | +0.004 | **x0.14: ICE leak** (MassSpecGym trained on public spectra of 248/250 val truths) |
| 6 | B | A + v6 swap / tail RRF | (old VAL, not re-simulated) | 0.522 (+0.001) | small change, small effect |
| 7 | C | A + v7 fusion (swap, gen-only insert @3, tail) | 0.523 | 0.522 | **1.0 (calibrated)** |
| 8 | v8c | A + v7 tiered inserts (pre-fix) | 0.534 | pending | tests moderate own-pipeline (v7) gain |
| 9 | v9.1 | A + union learned ranker (fork conf + v7 cands/evidence + chemistry) | 0.615 (robust floor 0.592) | pending (~07:30 IST) | tests LARGE gain |

## Lessons
1. Validation built from `train` molecules is optimistic for any model that was trained on those molecules' public spectra:
   - ICEBERG / MassSpecGym;
   - possibly v7's networks and the fork ranker.
   - Only the fork stack and small rules are LB-calibrated so far.
2. Coverage optimism: VAL-B (np-examples, 94% in COCONUT) inflated own-pipeline retrieval. B3 (truth stripped from every DB) fixes that.
3. Gains that rest on our own pipeline have never been confirmed on the LB. v8c and v9.1 are the first tests.
4. 0.69 needs about +0.17 over the stack. The only area big enough is class-3 COVERAGE (gap map: 0.196 LB points lost).
   - It must come from generation evidence that does not depend on memorizing models.
   - Its rank must be confirmed with LB-calibrated scores (fork pred), never ICE.
## Open calibration questions (answered by tonight's scores)
- v8c: does own-pipeline (v7) insertion transfer at 1.0 or at ~0.3?
- v9.1: does the union ranker transfer? If it gets ~0.52 + 0.3 x 0.097 ≈ 0.55, own-pipeline evidence is discounted like v1.

## Iteration 44 (Claude, 00:05): v9.1's predicted gain decomposed by evidence source (fresh split)
fork-only re-ranker 0.553 (+0.035, fork evidence = calibrated) | +v7 candidates 0.556 | +v7 ranks 0.581 | full v9.1 0.617.
=> +0.064 of v9.1's +0.099 rests on OUR OWN pipeline (v7) evidence, which has never been LB-confirmed (v1/v4 transferred at ~0.3).
Forecast: k_v7 = 1.0 -> 0.617 ; k_v7 = 0.3 -> 0.572.  v9.1's LB score gives k_v7 directly: k_v7 = (LB - 0.553) / 0.064.
Implication for v9.2 -> 0.69: build on calibrated evidence (fork-style generation and fork pred), and on own-pipeline evidence only
in proportion to the measured k_v7.

## 00:30 5 Dec — LEAK IN OUR OWN SIMULATOR (found by Antigravity, confirmed + fixed by Claude) and its consequences
- `_filter_lib` never filtered: ac.Library.__post_init__ rebuilt by_adduct unfiltered -> the "leak-free" fork saw the truths' spectra.
  Fixed: exp_v8_claude/strictlib.py (assertion-checked). Strict B3 fork: top-1 87 (leaky 100), top-25 159 (162).
- STRICT calibration: proxy 0.501 vs real fork LB 0.517. The real stack is stronger than the analog-channel proxy, so predictions are now
  anchored on the real stack (0.521) + simulated gain.
- STRICT decomposition: the fork-only re-ranker gain was entirely leak (+0.035 leaky -> -0.004..-0.020 strict).
  => ALL of v9.1's gain rests on our own pipeline's (v7) evidence. Its transfer factor k_v7 is still unknown (v1/v4 history: ~0.3).
- Submitted v9.1 (leaky-trained) evaluated on strict data: predicted 0.596-0.601. A strict retrain (v9.1s) gives 0.610-0.623
  (+0.009..+0.027). v9.1s models trained (EQUIV_PASS); leaky ones kept as kaggle_v9/models_leaky_v91submitted.
- Expected v9.1 LB: k_v7 = 1 -> ~0.60 ; k_v7 = 0.3 -> ~0.55.  k_v7 = (LB - 0.521) / 0.08.

## Update 01:45 IST 5 Dec (Claude iter 50-58, Hermes H1-H4)
- Isomer generator (Antigravity's LinUCB, continued by Claude iter2 + Hermes iter3): strict baseline 3/70 -> iter2 18/70 (median rank 28.5,
  @30=10) -> union of generators 23/70 coverage (Hermes). Search truth-free (truth only in evaluation), reward = fork pred, NOT ICE.
- Coverage alone transfers weakly (+0.004..+0.010 in the union). The missing piece was a leak-free DISCRIMINATOR:
  plausibility = nearest Tanimoto to the STRICT train library (truth + every val mid forbidden; 0 truths share a metric key with a library
  structure). Reached truths: median rank by fork pred 34 -> by plausibility 4.
- In the v9.1s union: +lib features +0.011..+0.025 (noisy, LightGBM run-to-run ~0.005); k=30 isomers by pred + lib +0.029..+0.033.
  Ordering the inserted isomers by plausibility reaches more truths (@30 28 vs 10) but gains LESS (+0.013..+0.029): high-plausibility
  decoys hurt. Robustness over 6 fold assignments: iter 58.
- Transfer factor: lib features use structures only (no spectra of the truths) -> not the ICE failure mode; but like everything else on
  VAL-B they inherit the k_v7 uncertainty of the v9.1 base. Do NOT pre-register until the v9.1 LB gives k_v7.
- Lesson (iter 55/56, retracted): the visible test.parquet is an enveda-180 dummy; nothing about the hidden test can be read from the
  public notebook output.
- Hermes H2: VAL-B is excluded from every learned component of v9.1's features, BUT v9.1 is trained on v7_C features and served v7_CB
  features (stronger model, trained on C + 0.35*B) -> a train/serve shift, a candidate cause of k_v7 < 1. Fix options for v9.2: serve v7_C
  at test time (consistent) or accept the shift.

## v8c LB result (02:00 IST 5 Dec) — the gold-mine lesson
v8c (0.521 base + v7 tiered inserts at rank 1/2): pre-registered 0.534 -> LB **0.518** (Kaggle API publicScore; Amit saw 0.513).
Either way BELOW the 0.521 base: predicted own-pipeline gain +0.013, realised -0.003 (or -0.008) -> **k_v7 <= 0 for inserts**.
Full table of own-pipeline (v7/v6) changes: B swap +0.001 (LB) | C swap/insert@3 +0.001 (pred +0.002) | v8c insert@1/2 -0.003/-0.008
(pred +0.013). Pattern: the further v7 candidates are pushed to the TOP, the worse the transfer. VAL says v7 is strong; the LB says no.
Consequences: (1) v9.1 (all gain from v7 evidence) is at high risk of landing ~0.52 or below. (2) Any v9.2 must have a component that
does NOT depend on v7 -> iter 66-68: v7-FREE re-ranker of the stack list + self-excluded plausibility: +0.042 sim (6/6 fold assignments),
vs -0.010 for the same re-ranker without plausibility. (3) Self-exclusion (iter 67) removes the "candidate is a library compound" shortcut
(4% of candidates) that would demote a test truth present in the training library; v9.2a gain unchanged (+0.110 vs fork list).

## v9.1 LB = 0.397 (07:45 IST 5 Dec) — pre-registered 0.615 -> error -0.218; -0.124 vs the 0.521 base
| # | name | sim/pred | LB | error |
| C | v7 swap | 0.523 | 0.522 | -0.001 |
| v8c | v7 inserts | 0.534 | 0.518 | -0.016 |
| v9.1 | union LambdaGBM | 0.615 | 0.397 | -0.218 |
Diagnosis (hypothesis, strongly supported): v9 was trained with stack == fork list; the real stack overlaps the fork list little, so stack
candidates look like "no fork evidence" and are demoted. Small, local edits (C) transfer; anything that learns from the fork/stack relation
does not. v9.2a / v9.2L are on hold. Required before any further learned re-ranker: a VAL world built from the real public pipeline.

## S1 LB = 0.510 (scored 21:14 IST 5 Dec) — C (0.522) + plausibility re-rank of ranks 2-25, rank 1 locked -> -0.012
Proxy predicted +0.0095 [CI +0.005..+0.014]; LB says -0.012. Rank 1 was locked, so the whole loss is answers at ranks 2-5 pushed down:
the plausibility prior ranks AGAINST the hidden truths (same failure the forum reports for popularity/"knownness" priors: dev +0.023 -> LB -0.031).
Rule: NO prior-based reordering of ranks 2-25 on non-weak molecules. Allowed edits: weak-group only, tail (>=16) inserts, rank-1-safe.
Plausibility direction CLOSED (S2 rejected). S4 checked: uses fuse_weak only, no plausibility.

## C524 LB = 0.525 (scored 04:03 IST 6 Dec) — public 0.524 + C v7 fusion -> +0.001, NEW BEST. v7 fusion transfers on two bases (+0.001 each).
## S4 LB = 0.525 (6 Dec 16:40) = C524: weak-coverage step was a no-op (weak ids empty after v7). Confirms C524 reproduces.
## S4b LB = 0.525 (= C524): weak-coverage cell was a NO-OP (weak ids empty after v7). Rule R1: submit only if the audit proves the change fired and output != base.
