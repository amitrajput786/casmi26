# CASMI26 — DETAILED PLAN to 0.58 (v6.1, 6 Dec 2026, plan only)
Target: public 0.58 (= top-5 level; prize decided on the private board). Build finishes 10 Dec; LB rounds 10-14 Dec.
Resources: Kaggle GPU 19.6 h this week (1 job at a time) + laptop CPU ~20 h/day (RTX 3050 4 GB, 14 GB RAM).

## 1. Units and the size of the gap
Public board ~125 molecules. Score unit u = 0.004 = one molecule moving rank 2 -> 1.
missing -> rank 1 = 2u | missing -> rank 2 = 1u | rank 2 -> 1 = 1u | rank 3 -> 1 = 1.3u | rank 3 -> 2 = 0.3u.
0.525 -> 0.58 = +0.055 = ~14u. Target allocation (what each part must deliver):
| where the molecules come from | moves | units |
| missing answers found and put at rank 1 (two votes) | 3 mols | 6u |
| missing answers found and put at rank 2 | 3 mols | 3u |
| rank 2-3 answers promoted to rank 1 (two votes) | 4 mols | 4.5u |
| G3-line trust policy | 1 mol | 1u |
| losses from wrong edits (budget) | | -0.5u |
| total | | ~14u = 0.581 |

## 2. What worked, why, and what we reuse (approach map)
| step | LB | mechanism | reuse |
| own pipeline v1-v5 | .20 | library + analog search, small pool, no learned scorer | v7 generator + features live on inside v7 |
| fork | .517 | learned spectrum->fingerprint scorers over 106M PubChem + COCONUT + many evidence layers | the base; never rebuild it |
| A | .521 | forward-simulated spectra decide same-formula isomers | evidence type that works |
| B, C | .522 | our independent v7 ranker, swap rank 1<->2 only when confident | the core mechanism to scale up |
| 0.524 base | .524 | per-group rollback of late rerankers (weak molecules) | decide per molecule group |
| C524 | .525 | v7 swap on the 0.524 base | current best |
| v8c / S1 / v9.1 | .518/.510/.397 | over-trusting v7 at rank 1 / documentation prior / fake-stack training | rules R2-R4 |
Lesson: the score rises only when NEW INDEPENDENT evidence is applied where it is RELIABLE. To reach 0.58 we need
(a) a second strong independent scorer, (b) better reliability estimates for v7, (c) a policy that decides per molecule.

## 3. Components (what / why / how / success / time / kill)
### C1. VAL-X-250 — the leak-free bench   [enabler]
What: 250 natural products whose spectra are in the GNPS external library but whose structures are NOT in train.parquet,
run through the real C524 pipeline exactly like the hidden test.
Why: every miss so far came from leaky benches (public models were trained on every labelled molecule we had).
How: (1) pick 250 of the 808 unseen COCONUT NPs (all 282 with >= 2 spectra first, positive + negative mode);
(2) cut their spectra from ext_mz.npy / ext_in.npy into test.parquet format (molecule_id, precursor_mz, adduct, mode, peaks);
(3) make patched copies of the GNPS-ext and MassBank inputs with these InChIKey-14s removed; (4) reuse exp_valr/01-06 to
build the dataset + notebook (competition detached) and push; (5) export every stage snapshot (pre_overlay, pre_icegl,
final, frozen_candidate_evidence, v7 output).
Success: stack MRR 0.42-0.62 (LB-like) AND signs match >= 4 of: C > stack, v8c < C, S1 < C, F1 ~ C, G3 (when scored).
Time: CPU 7 Dec 00-09 (build), GPU 7 Dec 09-15 (~5 h). Kill: MRR >= 0.85 -> a leak remains, find it before use.
### C2. ICEGL_SKIP_WEAK — buy runtime   [enabler]
What: skip ICEBERG+GLACIER for weak molecules. Why: the 0.524 rollback discards that work anyway; the hidden rerun has only
~30-60 min headroom (base = 4.98 h per 250 molecules). How: port the flag from the public "Skip Weak Sims" notebook; the
VAL-X run measures minutes saved and confirms identical final lists. Success: same lists, >= 15 min saved.
### C3. v7-NP — a reliable v7   [+1..3u, P 0.4]
What: retrain v7's LightGBM ranker on molecules our own neural features never saw, and calibrate its confidence.
Why: v7 was trained on ~550 molecules; right 62% on easy, 23% on novel; its NN features are memorised on train molecules.
How: training queries = remaining 558 unseen GNPS-ext NPs + ~3-5k unseen non-NP (down-weighted) + train NPs not in the NN's
training set (verify the 1,823 claim) + VAL-B/C; features from exp_v7/06_predict_test_v7.py (130 no-doc features);
5-fold molecule CV; isotonic calibration p(right | margin, weak, lib_max bucket, provenance).
Success: on VAL-X and VAL-B3, precision at p >= 0.6 is >= 0.6 and better than v7 at equal coverage. Time: CPU 7-8 Dec
(feature extraction ~6 h for 5k molecules). Kill: no gain -> keep v7 with the new calibration only.
### C4. DreaMS-NN — the second independent scorer   [+2..6u, P 0.3]
What: DreaMS (pluskal-lab, MIT, self-supervised on public MassIVE spectra) turns each spectrum into a 1024-d embedding.
Nearest library spectra in that space vote for candidate structures by Tanimoto similarity (an analog channel with a learned
similarity) and propose new candidates with matching mass (coverage for missing answers).
Why: the board moves on new independent evidence; the stack's similarity is cosine on peaks, DreaMS is learned on ~millions
of spectra and finds analogs cosine misses.
How: (1) laptop: install DreaMS, embed 25k spectra to measure speed; (2) Kaggle GPU job: embed the 2.5M library spectra once,
save float16 embeddings + structure ids as our dataset (~5 GB); (3) in the notebook: embed test spectra (~2.5k, minutes),
top-k neighbours by matrix product in chunks, score every stack candidate s = sum_k w_k * Tanimoto(c, struct_k), and add
neighbour-derived candidates within 5 ppm. Provenance logged (eligibility).
Success: on VAL-X, DreaMS-NN alone MRR >= 0.15 and, as a vote, raises two-vote promotion precision above v7 alone.
Time: CPU 7 Dec; GPU 7 Dec 15-24 (1-2 h); evaluation 8 Dec. Kill: below thresholds -> drop.
### C5. RL fusion policy — decide per molecule   [+2..5u, P 0.35]
What: a learned policy that picks one edit per molecule on top of C524.
State: lib_max, ion mode, weak flag, do the stack snapshots agree on rank 1, v7-NP calibrated p and where its pick sits,
DreaMS-NN score and where its pick sits, provenance (PubChem / COCONUT / generated), list entropy.
Actions: keep | swap 1<->2 | move pick to rank 2 | move pick to rank 1 (only if v7-NP AND DreaMS agree) | roll back to a
snapshot | insert a new candidate at rank 2.
Learning: on VAL-X the truth is known, so the reward (reciprocal rank) of EVERY action is computed exactly per molecule
(full-information contextual bandit). Train one boosted regressor per action predicting the gain over keep; 5-fold molecule
CV; bootstrap ensemble of 20; act only when the lower confidence bound of the gain is > 0 (pessimistic, so it does not
overfit 250 molecules); hyperparameters by nested CV; worlds from exp_claude_r2/05b as a stress test.
Success: CV gain over C524 with LCB > 0 and >= +3u on VAL-X; no loss on VAL-B3. Time: CPU 9 Dec. Kill: LCB <= 0 -> no submit.
### C6. LB rounds (online RL)
Up to 3 policies: P0 = best G3 line, P1 = C524 + v7-NP policy, P2 = P1 + DreaMS-NN. Thompson sampling on LB pulls
(noise ~1 molecule), each result also checks VAL-X's prediction (if VAL-X predicted it, trust VAL-X more).

## 4. Calendar (IST)
| day | GPU track | CPU track | decision |
| 7 Dec 00-09 | G3r finishes + scoring | build VAL-X-250 queries and stripped libraries; upload | — |
| 7 Dec 09-15 | VAL-X-250 run (C524 + C2 + snapshots) | DreaMS install + speed test; v7-NP training table | — |
| 7 Dec 15-24 | DreaMS library embedding job | v7-NP features + training + calibration | — |
| 8 Dec | free / G3-line arm if G3r > 0.525 | VAL-X gate; DreaMS-NN on VAL-X; v7-NP on VAL-X | GATE 1 (C1, C3, C4 pass/fail) |
| 9 Dec | P1 commit | RL policy C5; runtime budget (added <= freed minutes) | P1 audit |
| 10 Dec | P2 commit | code freeze 23:59 | STOP-LOSS: gate failed -> G3 line + C2 only |
| 11-14 Dec | LB rounds P0/P1/P2 | — | finals 14 Dec: safe (best C524 line) + moonshot (best VAL-X-CV that didn't lose) |

## 5. Rules
R1 every arm prints an audit; submit only if the change fired, output != base, runtime <= budget.
R2 v7 (or any single signal) never takes rank 1 alone. R3 no documentation priors. R4 no training on simulated stacks.
R5 one GPU job at a time; check Active Events if queued > 30 min with quota left. R6 log provenance of every asset.

## 6. Honest odds
P(>= 0.530) ~0.65 | P(>= 0.540) ~0.35 | P(>= 0.556 top-5 today) ~0.12 | P(0.58) ~0.05.
The plan is built so that every failure is detected within a day by a gate, and the safe line (C524 / G3) stays submittable.
