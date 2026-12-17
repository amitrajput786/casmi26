# TOP-5 PLAN (13 Dec 17:40 IST) - from "we have an engine" to "the engine decides rank 1"

## What we learned today (the facts the plan is built on)
1. Hidden test = 100% Enveda timsTOF (400 mols, 79% [M+H]+, CE 20/40/60, 21% stepped "20,40,60").
   Our local validators VAL-R / VAL-C do NOT look like this -> that is why 32 submissions were mis-predicted locally.
   The ENV reserve gate (Enveda molecules held out from ICE-T / GL-T training) DOES look like the test.
2. Every public judge (V9, V10, CP, V11, the frozen 0.465 engine) was trained on train.parquet = it has SEEN every Enveda
   train molecule. So no Enveda-based validator is leak-free for them. Only our own engines (ICE-T, GL-T) and the base
   ICEBERG / GLACIER are leak-free there. -> The public LB is the only honest test of the full stack.
3. Our engines on the test-like ENV gate:  ICE base 0.824 -> ICE-T P2A 0.861 -> ICE-T B (summed CE + [M-H]-) 0.874.
   GL-T held-out (training run, step 1800): MRR 0.781 -> 0.840, top-1 64% -> 74%.
4. Kaggle code competitions rerun the notebook and score the output file you SELECT (-f). One notebook can write several
   variant files -> one 9 h GPU commit buys many LB experiments (5 slots on 14 Dec). GPU quota left ~23 h (Amit).
5. Research (FOAM 2026, ICEBERG 2.0, MS-AGG): structure generation is limited by the simulator's accuracy -> no new
   generators (S6 analogs already lost, 0.515). The lever that wins in the papers is STRONGER SIMULATORS + LEARNED
   AGGREGATION of simulators. That is exactly ICE-T + GL-T + the Council.

## The bet
Today the frozen public 0.465 engine decides rank 1 on non-library lists; our engines only touch rank 1 in rare Council
fires (rules tuned on the wrong validators). The bet: on Enveda timsTOF, ICE-T B + GL-T together are better rank-1
judges than the frozen engine -> let them decide rank 1 more often. We test this with a DOSE-RESPONSE on the LB
(same notebook, several output files, from cautious to aggressive), then keep the best.

## Variant files written by ONE notebook (S14 tonight, S15 with GL-T tomorrow)
- submission.csv  = SAFE: Council v2 exactly as in council2 (default file, never worse than our tested path)
- sub_none.csv    = ICE-T B in the stack, no Council (measures summed-CE + neg ICE-T alone)
- sub_mid.csv     = Council, looser: K=5, lead margin 0.75, support 1.0, 2 supports
- sub_engine.csv  = ENGINE-LED: same-formula challenger in ranks 2..5 becomes rank 1 when our engines agree
                    (ICE-T z-margin >= 0.75 and GL z-margin >= 0.5 over rank 1), library guard kept
Every variant keeps the full 25-candidate list (only order changes), and any error falls back to submission.csv.

## Timeline
- 13 Dec ~17:40-20:00  build S14 (ICE-T B + variant writer), test the exact cell locally on the e160 VAL-C/VAL-R lists, push.
- 13 Dec 22:00          #1 score (ICE-T in stack) arrives. #2 score later. #3 council2 after #2 is scored.
- 13 Dec ~22:40         GL-T done -> gate on ENV (job 7, ~1 h) -> package amit8218/casmi26-glacier-t.
- 14 Dec ~00:30         push S15 = ICE-T B + GL-T + same variant files (ready ~09:00).
- 14 Dec ~04:30         S14 ready -> slot #4 (before the 05:30 reset): sub_engine.csv = the most informative test.
- 14 Dec 05:30-20:00    5 submissions: dose-response on S15 files, each choice from the previous score (~3 h apart).
- 14 Dec evening        final 2 picks = best LB + best "safe" (submission.csv of the best notebook).
GPU quota: S14 9 h + S15 9 h = 18 h of ~23 h. 5 h spare (one emergency re-push only if short).

## Stop rules (risk control)
- If #1 (ICE-T in stack) < 0.528: ICE-T hurts on the real test -> S14/S15 variants still run, but engine-led files are
  only used after sub_none shows ICE-T B >= 0.531.
- If an engine-led file loses vs its own submission.csv, never go more aggressive; go back one step.

## STATUS LOG (kept current by Claude)
- 13 Dec 20:30: ON PLAN, ahead of schedule.
  - GL-T stopped early at its plateau (20:15) -> gate PASS on test-like ENV (GLACIER 0.851 -> 0.900, top1 75.5% -> 82.7%).
  - S14 (ICE-T B + 4 files) COMPLETE, all checks ok. S15 (ICE-T B + GL-T + 4 files) pushed 20:25, RUNNING.
  - Change vs plan: S15 pushed at 20:25 instead of ~00:30 (Kaggle commit runs take ~2.5 h, not 8.5 h).
  - Tonight slots: #3 council2 after #2 is scored (hourly check) | #4 S14 sub_engine ~22:50 after #1 score (sub_none if #1 < 0.528)
    | #5 S15 submission.csv (safe) ~23:45 once S15 COMPLETE + checks ok.
- 13 Dec 20:36: S15 QUEUED on Kaggle (not running). Likely cause: max 2 concurrent GPU sessions (#1 + #2 scoring reruns occupy both).
  Expected start when #1 finishes scoring (~22:00) -> S15 ready ~00:30 -> #5 (S15 safe) ~00:45, still inside the 13 Dec quota (until 05:29).
  Note: each new submission also takes a GPU session while scoring, so #4 (S14) will queue behind S15/#2 - fine, it only delays its score.
- 13 Dec 21:35: E4 (MS-AGG idea) done on the free laptop: on test-like ENV, GL-T is the strongest single judge (0.900 / 82.7%), ICE-T B adds nothing on top.
  -> Council v4 adds sub_gllead.csv (GL-T leads, K=5, margin >= 1.0 z, ICE-T B must not oppose). S16 (S15 + v4, 5 files) pushed, queued behind S15.
  14 Dec dose-response order (from S16): none / mid / engine / gllead, choosing each from the previous score.
- 13 Dec 21:40: #1 s13-icet-p2a = 0.531 (= P2a; ICE-T weights in the stack are neutral). Stop rule passed (>= 0.528) -> engine-led variants go ahead.
  S16 started RUNNING at once (freed GPU session); S15 still QUEUED and is now redundant (S16 = S15 + sub_gllead).
  Tonight slots (13 Dec quota, until 05:29): #3 council2 after #2 scored (hourly check) | #4 S16 sub_engine | #5 S16 sub_gllead.
  Fallback if S16 fails: #4 S14 sub_engine, #5 S15 submission.csv.
- 13 Dec 23:05: KAGGLE RULE FOUND: this competition accepts ONLY "submission.csv" (400: Submission files must be named submission.csv).
  -> multi-file plan replaced by ONE KERNEL PER VARIANT (Council v4 cell switch CN_SUBMIT; tested: submission.csv == chosen variant).
  s16e-engine (CN_SUBMIT=engine) pushed + RUNNING -> #4 when COMPLETE (~01:30). s16g-gllead built, push refused (max 2 GPU sessions:
  s16e + the redundant queued S15). Push s16g as soon as a session frees (or Amit cancels S15) -> #5 before 05:29.
  14 Dec: same method for none / mid / best-of-tonight follow-ups (~2.5 h GPU each; ~15 h quota left).
- 14 Dec 00:55: DECISION after #2 = 0.513 (Council v1) vs #1 = 0.531 (same stack, no Council).
  Real-test verdict: rank-1 swaps led by our engines LOSE (-0.018). ENV lineups (truth vs PubChem decoys) overstate engine power:
  the test lists are top-25 near-isomers already ranked by scorers trained on Enveda data, and the frozen engine wins rank 1 there.
  -> Stop rule applied: council2, s16e-engine, s16g-gllead, S15 all BLOCKED/cancelled. No more rank-1 overrides.
  -> Engines move to the zero-risk role: judges inside the e160 ranks 2-25 order (as ICE/GL already are). #1 proved ICE-T is safe there.
  -> s16n-noswap pushed 00:55 (ICE-T B + GL-T in the stack, no Council; short dataset slugs iceberg-tb / glacier-t so the pick is
     ours under both mount styles). Tonight #3 = s16n at the 03:30 check-in if COMPLETE + guards ok (before 05:29).

## REVISED PLAN after #2 = 0.513 (14 Dec 01:05) - research-checked
Why the Council failed (papers):
- Two-stage retrieval audit (arXiv 2611.28096): rerankers both RESCUE and DAMAGE rank-1 answers; even gated systems damaged 5-10% of
  correct rank-1s; widening the shortlist raised damage. Their fix: keep the rerank RESIDUAL to the base score (anchor + small
  correction), gate on input applicability. Our Council did hard swaps that ignored the anchor -> damage > rescue (-0.018).
- MS-AGG (arXiv 2611.40614): gains come from LEARNED BLENDING of scores (not overriding), and learned weights TRANSFER POORLY across
  datasets. That is exactly our VAL-C/VAL-R vs test mismatch; we have no labelled test-domain lists to fit weights.
- Rerankers cannot recover a truth missing from the shortlist (coverage). Generation is closed (S6 0.515, FOAM oracle limit).
New rules: (1) no rank-1 overrides; (2) engines only as residual weight inside the existing ranks 2-25 fusion (KEEP1 lock);
(3) the LB is the only weight-fitting signal -> one-parameter dose-response, one kernel per level.
Steps:
- 14 Dec ~03:30  #3 = s16n-noswap (ICE-T B + GL-T inside the e160 fusion, rank 1 untouched).
- If s16n >= 0.532: s17 = same + GL-T weight x1.5 and x2.0 inside the same-formula fusion (rank 1 locked) -> 2 submissions,
  keep the better, stop when a step loses. Local check on VAL-C/VAL-R: list-preserving, rank-1 unchanged.
- If s16n <= 0.531: engines give no LB gain -> final picks = best 0.531-level runs; remaining slots on low-risk probes only.
- Final 2 picks by ~14 Dec 22:00: best LB + the safest 0.531 config. Last kernel push ~19:00 (2.5 h run + queue).
Honest ceiling: residual reordering of ranks 2-25 is worth +0.001..+0.01; reaching the top 5 (+0.05) would need a coverage or
rank-1 breakthrough that the last 5 days of tests have not found.

## CORRECTION 14 Dec 01:15: #2 s13-icet-council = 0.531 (API), NOT 0.513. Council v1 swaps were NEUTRAL (rescue ~= damage).
The 00:55 block was based on a wrong number -> undone. Stop rule not triggered -> dose-response continues.
- #3 SUBMITTED 01:12: s16e-engine (ICE-T B lead + GL-T support, K5, more fires than v1).
- s16g2-gllead pushed 01:15 (robust slugs iceberg-tb/glacier-t) -> #5 at the 04:35 check-in. #4 = s16n-noswap at the 03:30 check-in.
- S15 cancelled by Amit.
Research reading of "neutral": rerankers rescue AND damage (audit arXiv 2611.28096); the net depends on precision -> push precision, not volume.
14 Dec next lever = RESIDUAL council (audit: keep the rerank residual to the anchor): the challenger at rank k replaces rank 1 only if
  w * [z(GL-T) + z(ICE-T)](challenger - rank1) > log(k) + m   (rank-dependent anchor). One kernel per w level, chosen from tonight's 3 scores.

## FINAL PLAN (14 Dec 03:20) - from the deep-research report (reports: "CASMI26 engine improvement research.md")
Core: our engine is an independent witness; it may take rank 1 ONLY where the public anchor is unsure (selective prediction).
- Council v5 GATED (kaggle_s13/cell_council_v5.py): challenger at rank 2-3, same formula; GL-T and ICE-T B both prefer it by >= 0.5 z;
  anchor confidence a = mean(V9,V10) z(r1)-z(c) in the bottom 20% of lists; cap 25.
  Local rescues/damages: VAL-R (= enveda-np-examples, test-like) gated 3 fires 2W/0L (ungated 6 fires 2W/3L: the gate removed all 3 damages);
  VAL-C 25 fires 8W/0L.
- S17 = amit8218/casmi26-s17-v5gate (s16n base: ICE-T B + GL-T in the stack, robust slugs + v5 gate) pushed 03:20 (QUEUED).
- 05:20: GL-T2 hard gate + shuffled-spectrum control -> if GL-T2 passes, S18 = S17 with GL-T2.
- 14 Dec submissions (5), order by the report's decision rule once #3 s16e / #4 s16n / #5 s16g2 are scored.
- ~22:00: Amit selects final 2 in the Kaggle UI (best score + safest run). Last push ~23:00, last submit before 15 Dec 05:29.

## STATUS 14 Dec 09:10 - s16e-engine = 0.506 (-0.025). What it teaches (checked against the deep-research report)
Validator check: VAL-R (= enveda-np-examples, host-measured) vs VAL-C vs LB, same rules, production judges:
  rule                        VAL-C (W/L)   VAL-R (W/L, net)   public LB
  Council v1 (ICE-T lead)     7/0           2/1  (+1)          0.531 (neutral)
  v4 engine (s16e)            9/0           3/4  (-1)          0.506 (-0.025)
  v4 gllead (s16g2)           10/1          3/7  (-4)          pending (expected below 0.531)
  v5 gated  (S17 / S18)       8/0           2/0  (+2)          pending
=> VAL-R ranks the rules in the same order as the LB; VAL-C was wrong every time. The report's claim (only np-examples tracks the
   LB) is now confirmed with our own data. Ungated engine swaps DAMAGE on the real test (report: rescues ~= damages or worse vs a
   stronger anchor). The test is harsher than VAL-R (VAL-R net -1 -> LB -0.025): more swaps fire on novel molecules, lower precision.
Decision: no new swap variants unless S17/S18 beat 0.531. Final picks: SAFE = best no-swap run (s16n / s19n / 0.531);
AGGRESSIVE = S17 or S18 only if >= 0.532, else the second no-swap run. Last GPU kernel (~2.5 h quota) only after S17/S18 scores.
14 Dec used: S17 05:35, S18 06:35, S19n 09:0x. 2 slots left.

## STATUS 14 Dec 09:30 - where the score is (and is not)
- Ranks 2-25 fusion weights (offline re-ranking with saved judge scores): VAL-C default 0.4884 / lowsim 0.4898 / highsim 0.4876 / nosim 0.4886;
  VAL-R 0.9238 / 0.9266 / 0.9211 / 0.9272 -> all within +-0.002: ranks 2-25 is NOT where the gap is.
- Competitor write-up (mxm-1x): on np-examples with the structure removed from the library, a database-candidate pipeline gets MRR 0.27
  (recall@25 0.72) -> public ~0.53 relies on library-type hits; the gap to 0.59 sits in rank 1 on novel molecules and in coverage.
- Only actionable rank-1 lever before the deadline = the anchor-confidence-gated swap (v5), now on the LB as S17 (GL-T) and S18 (GL-T2).
Loopholes found and fixed:
  1) judged rules on VAL-C (not test-like) -> now VAL-R (np-examples) only; it ranks rules exactly like the LB.
  2) ungated rank-1 swaps (s16e 0.506) -> anchor-confidence gate (v5: VAL-R 2W/0L).
  3) engines trained on easy decoys -> GL-T2 on near-isomer decoys (hard MRR 0.551 -> 0.582).
Decision for the last GPU kernel (~2.5 h quota) and 2 slots:
  - S17/S18 >= 0.533 (gate helps): push S21 = v5 one step looser (Q 0.30, cap 40) + GL-T2 + lowsim weights; submit S21.
  - S17/S18 <= 0.531: swaps are dead -> push S20-lowsim (built: kaggle_s13/casmi26-s20-lowsim) as the safe final candidate.
  - Final 2 picks: best score + safest no-swap run.

## STATUS 14 Dec 10:15 - top-5 research (10 tracks, ~60 papers + public CASMI26 repos) and local tests of its levers
Report: claude project doc "CASMI26 top5 breakthrough research.md". Its ranked levers, tested locally today:
  1 library rank-1 protection (gnshx V60): our e160 already protects library lists (33 on VAL-R); its rank-1 moves are net positive
    (VAL-C 3 fixed / 2 demoted, VAL-R 3 / 2) -> nothing to fix.
  2 gated rank-1 swap: = Council v5 (S17/S18 on the LB, pending). Only lever positive on VAL-R.
  3 moonshot (generated one-edit analogs at ranks 2-3 on weak lists): analogs hit the truth in 6.7-10.6% of truth-absent VAL-C lists, BUT
    pushing ranks 2-3 down costs more: every setting negative (-0.002..-0.012; e.g. gated GL-ordered N=1: 4 better / 24 worse). DEAD.
  4 fill slots 16-25: already tested on LB as s4/s5 (0.531, no effect).
  collisions between test lists ~0; NP/knownness priors: papers say no; new retriever/aggregator: not feasible or not better than 40% top-1.
Decision: the last 2 submissions are decided by S17/S18 scores (~13:30): gate dose-response if positive; else highest-variance distinct lines.

## GAMBLE PLAN (14 Dec 10:30, Amit: go for the gamble)
- Moonshot v2 = one generated analog to rank 2 only when GL-T2 beats rank 2 by >= 0.5 z (rank 1 locked). Exact cell B on VAL-C: +0.0040 (66 inserts, 4 better / 9 worse). Plain moonshot was negative.
- GAMBLE 1 = S20m (S18 v5 gate + moonshot A/B) pushed 10:30 -> submit ~12:10.
- GAMBLE 2 pre-built: g2-loose (gate Q0.40 cap60 + moonshot) if S17/S18 win; else g2-noswap (S19n + moonshot). Push after S17/S18 scores (~13:30).
- Final picks: the two highest-upside lines that did not lose (report rule): gamble lines first.

## 11:10 Gamble 2 = g2-bold (S20m with moonshot D 0.25). D sweep exact cell B: D0.25 B3 +0.0108 / C +0.0070; D0.5 +0.0050/+0.0040; D1.0 +0.0031/+0.0018. Loose gate dropped (same fires). Pushed 11:10. LB: s16n-noswap 0.527, s16g2 0.511.
