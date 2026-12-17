# CASMI26 GRAVEYARD — do NOT repeat (LB-measured or proven dead). Updated 8 Dec 2026.
| Idea | Evidence | Verdict |
|---|---|---|
| Own pipelines from scratch (lib search + analog) | v1 0.204, v4 0.203, v5 0.179 | dead: far below public stack |
| v8c v7 fusion inserts (T1/T2 rank-1/2 inserts) | pred 0.534 -> LB 0.518 | single-signal rank-1 override hurts |
| v9.1 union LambdaGBM ranker (fork conf + v7 + chem consensus) | pred 0.615 -> LB 0.397 | learned ranker on simulated stack: collapse |
| S1 plausibility rerank ranks 2-25 (rank1 locked, W=5) | LB 0.510 (-0.012 vs C) | tail rerank hurts |
| S4 weak-group own coverage (fuse_weak) | LB 0.525 (= C524) | no gain |
| P1b rank-1-locked layers (HC + C4 DreaMS lock1 + C2) | est ~0.525, not submitted | rank-1-locked layers cannot move MRR |
| C3 new NP data for v7 (exp_v7np) | VAL-B3 MRR 0.290 -> 0.238 | dropped |
| Tuning on VAL-X (98% COCONUT) | NP prior gives truth away | biased set |
| Tuning rank-1 on VAL-X2 | truth absent 94% of P2a lists, 15 positives | not an instrument |
| Plain "v7 prefers challenger" as confirmation | true on 72% of lists | too weak; only v7 own top-1 margin>=1 |
| Engine 2 coverage for unseen molecules | truth in 4/250 Engine-2 lists | Engine 2 adds ~0 on unseen |
| Simulated-MRR figures in public notebooks | synthetic | ignore |
| Tier 3: micro-tuning swap thresholds / caps, rank 2-25 reranks | <+0.005 expected | banned unless >+0.005 expected |
- BCE fingerprint-MLP on DreaMS emb (Dec 8): solo MRR 0.040; per-bit BCE can't separate isomers. Use contrastive (CLIP) only.
- CLIPv3 4C (Dec 8): adduct/mass conditioning + counts/AP/TT/desc + 75% hard negatives -> solo 0.113 (v2 0.181), fused B3 0.374 / C 0.641 (v2 0.392/0.640). Richer struct tower + heavy hard-negs overfit.
- 4E ListNet reranker over v7+kNN+CLIPv2 z-features (Dec 8): cross-set xfer B3 0.354 / C 0.644 vs champion 0.392 / 0.639, solo below v7 on C (0.582 vs 0.689). A learned fusion on 250-300 lists does not transfer; keep the z-blend.
- v7 swap 2.0 + HC rank-2 insert 2.25 on the 0.531 public spine (P2a, LB 0.531 on Dec 8) = net 0.000 over the raw public 0.531. Stop tuning v7/HC thresholds (Tier 3).
- P3b arm-b neural rank-1 swap (ICE-covered lists, e160 fused margin > 0, cap 15) on top of P2a: LB 0.531 = tie with P2a (+0.000, Dec 8). agy lineage now runs AGY_T1_ON=False (P2a-equivalent).
- agy-r3-clip (Dec 8): LB 0.525 = -0.006 vs P2a/P3b 0.531. The whole r1-r5 hard rank-1 override architecture is QUARANTINED.
  BANNED from now on: hard rank-1 overrides on positive / ICE+GL-covered molecules; unverified runtime skips (weak-molecule ICE/GL skip); unverified pc_ppm drift.
  P3b arm-b (0.531 = P2a) adds nothing. r4-clipv2 / r5-clipv2-gine / r6-timstof-glacier (r-lineage) are NOT to be pushed.
- Rule (Dec 9): every new submission starts from a byte-for-byte copy of nb_casmi26-531-p2a and passes agy's red-team diff (exp_agy/redteam_diff.py) before any push.
- timsTOF-GLACIER fold1 as a hard swap for P2a's GLACIER (Dec 9, local gl_runner on VAL top-25): VAL-B3 (timsTOF) fold-1 clean solo 0.303 vs base 0.344, blend 0.375 vs 0.378; VAL-C (non-timsTOF) fold-1 solo 0.335 vs 0.320, blend 0.426 vs 0.411. Mixed, ~0 under e160 keep1 rerank_multi (agy sim). agy REDTEAM_S1 = REJECT. Only revisit as a 50/50 add-on, never a replacement.
- [dec9] aideesis/casmi26-dn-model-v1 (de novo Transformer, 1.39M non-E180 spectra): 0/0/0 Recall@4/10/25 on 150 never-seen Enveda-180 structures (median best Tanimoto 0.22) vs 52/60 @1 on leaked VAL-B3 = memorisation; adds 0 truths analog_gen v2 misses; 2.4 s/spectrum. DROPPED permanently (exp_spine/dn/).
- [dec9] analog_gen v3 2-step edits, unconditional / sparse-fallback (<4 one-step) / slot-4 quota (margin 0-1.0 z): never beat 1-step S5 on BOTH sets (B3 +0.0117/+0.0136/+0.0141 vs +0.0155; C quota +0.0248 vs +0.0222) and Enveda-150 @4 stays 10 (only unconditional 2-step reaches 12). exp_spine/s6/expA_*.json
- [dec9] Phase-A pre-ranker z(CLIPv2)+z(DreaMS kNN): kNN-inflated analogs, B3 Phase C +0.0163 -> +0.0021, full-pool B3 -0.066 (40 solved hurt).
- [dec9] Transductive test-to-test congener seeding into analog_gen neighbours: +0 truths on VAL-C47 and Enveda-150.
- [dec9] timsTOF-GLACIER 50/50 blend inside e160 keep1 same-formula rerank_multi: B3 fold1 -0.0010..+0.0010 (truth down 3 vs up 0-2), C 0..+0.0020 -> noise, not shipped. exp_spine/s6/expB_glacier_blend.json
- dec9 mass-delta library retrieval (dM in {0,+-CH2,+-C2H4,+-C2H2,+-O,+-H2,+-H2O,+-CO,+-C2H2O}, 10 ppm, CLIPv2 top-15 replacing nbrs[15:30]): recall_all up (valC47 25->30) but Recall@4 flat on valC47 (13) and e180novel150 (10); 5x gen time. No effect on the K=4 injected set.
- dec9 dual-consensus FUSE_KEEP1 unlock (existing rank 2-10 -> 1 if NEU z +1.5 AND CLIPv2 z +0.75 over rank 1): v7+kNN-base bench B3 +0.0168 / C +0.0103, but S0-base bench C -0.0017 and end-to-end hardtest_s6 (real GLACIER) B3 +0.0038 (2:1) / C -0.0023 (0:1, 1 solved_hurt). Fails gate; coded OFF in S6 (S6U_ON=False).
- dec9 Phase C rank-1 rule 'beats original rank 1 only': C +0.005 but B3 -0.0027. Rejected (keep 'beats every original').
- dec9 tautomer-IK14 dedup: real Kaggle stack lists (VAL-R, 5 snapshots x 250) have 0 duplicate metric keys; local S6-like 5/3 dup slots -> dMRR 0.0000. No free MRR.
- dec9 zero-popularity PubChem + delta rescue funnel (+-10 ppm labelled adduct, Morgan-Tanimoto to DreaMS neighbours top-200, CLIPv2 top-4/6): VAL-C absent 88 -> window 35 -> top-200 22 -> top-4 9; dMRR +0.001 (tail) / -0.0036 (Phase-C placement, 33 truths pushed down); 1.35 s/mol. Dead.
- dec9 VAL-R as a 'real output' testbed: VAL-R = VAL-B3 (250/250 mapped by spectrum), Dec-5 stack lists (not P2a), MRR 0.93 / r1 223 (0.94 on lib<0.825) because the truths are popular, documented compounds -> no headroom, not hidden-like. Do not use for tuning.
- dec10 S6 (nb_casmi26-s6-analog-v3-push v5) = LB 0.515 (-0.016 vs P2a 0.531): first run where Phase A (analog_gen v3 + CLIPv2 top-4 into slots 22-25 BEFORE e160) and Phase C (post-STRAT CLIPv2/kNN/e160 placement) actually executed. Local validator said +0.019/+0.022 -> sign flip. RETIRED: s6a, s6c, analog_gen-into-e160, any DreaMS-CLIPv2 override of P2a lists (also r3-clip 0.525). Root-cause autopsy: exp_spine/s7 (noana e160 comparison).
- dec10 S7 C47 native post-ArmA (Lever A weak R2-25 refill + native meta-ranker tau 2.0 + strict Arm B cap 45) = LB 0.523 (-0.008 vs P2a 0.531) despite local VAL-C unseen +0.039 (10:0) / VAL-R +0.0009. Do not ship Arm B cap45 again; Lever A / meta-ranker untested alone on LB (Slot #2 S8A+combo1 pending).
- dec10 RETIRED (Amit): post-hoc rank-1 overrides on ICE-covered P2a lists (strict Arm B, weak-proxy meta-rankers): r3-clip 0.525, S6 0.515, S7 0.523 all lost; only LB-positive rank-1 lever = C41 Arm A on ICE-blind lists (cap 15, +0.004). Rule: no feature whose time guard can silently skip it or push v7 (C39, 7.50 h) into a skip.
- dec10 S8A+Combo1 (nb_casmi26-s8a-outsiders-e160 v1: e160 OUTSIDERS + npflags + dual ICE||GL + v7-aware guard + C47 Lever A + meta-ranker tau 2.0) = LB 0.526 (-0.005 vs P2a 0.531; +0.003 vs S7 0.523 which had Lever A + meta + Arm B cap45). Shared Lever A + meta is the prime suspect; S9-lite (S8A e160 + AN2@3 + Lever A only) pending isolates it.
- 2026-12-10: TIMS-IsoRanker v1 objective (true vs mixed-source same-formula decoys, selected on in-domain e180 val) -> no transfer to real lists (VAL-R isomer MRR 0.143 < random 0.171; fusion <=0). Never select S10 models on in-domain e180 val; negatives must be pos-only.
- 2026-12-10: FragX-L (explanation-feature ranker) fused into C36 via KEEP1 -> negative at every lam on VAL-R and VAL-C unseen; standalone isomer MRR 0.22/0.37 far below every e160 member. Gate new forward models against the member isomer-MRR bar, not random.
- 2026-12-11: S9-lite (P2a + C36 same-formula outsiders 25->35 + npflags + AN2@rank3 + C47 Lever A, no meta-ranker) = LB 0.528 < P2a 0.531. Outsiders/Lever A recall path does not beat P2a on hidden LB; meta-ranker cost ~0.002 (S8A 0.526).
- 2026-12-11: S11B (nb_casmi26-s11b-derrf-fusion, C47 = odyssey189 DERRF Apache-2.0 dual encoder, leader-safe RRF w_top 0.25 / w_mid 0.75 / offset 3, lib_max < 0.80, applied AFTER C38 STRAT on the final list) = LB 0.518 (-0.013 vs P2a 0.531).
  Autopsy (exp_spine/rock/s11b_autopsy.py, exact formula replayed on cached DERRF scores): rank 1 can only flip #1->#2 when DERRF puts #1 at >= 18th and #2 1st, so R1 barely moves (VAL-C 4 changes 1W/0L, VAL-R 0);
  the damage is the w_mid 0.75 ranks 2-25 re-sort of ~every non-library list, overwriting e160's ICE/GL tail with a weak scorer (standalone VAL-R 0.318): VAL-R tail 2 better / 12 worse, MRR -0.0046 -- this sign predicted the LB;
  VAL-C +0.0117 (20/13) did NOT transfer. Also: query embedding = mean over ALL spectra of a molecule (pos and neg averaged for dual lists). No upstream auto-discovery hit (pack files are derrf_pack__*; P2a globs final_model.pt / fpnet_*.pt / ranker_0.pkl).
  Runtime: no timeout sign (scored; guards start 8.40 h / stop 8.75 h, fast-commit so no audit); 14:35 -> 23:02 = 8 h 27 m incl. queue vs S10B 7 h 41 m. Rule: no post-e160 ranks 2-25 re-sort by any scorer that loses the VAL-R tail h2h.
- 2026-12-11 (S11B ranks 2-25 rule): VAL-R -0.0046 over 250 lists comes only from the 27 lists (10.8%) whose truth is outside rank 1 = -0.0426 reciprocal rank per non-R1 list (2W/12L); at 20-30% of hidden truths in ranks 2-25 that scales to -0.0085..-0.0128, matching the live -0.013. BANNED: overwriting the e160 (ICE/GL) ranks 2-25 order at heavy weight (w_mid >= ~0.5, here 0.75) with any ~0.30-0.32 standalone-VAL-R scorer.
