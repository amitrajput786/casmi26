# CASMI26 ENGINE PLAN: "ICE-T Council" (Claude, 12 Dec 2026, 15:30 IST)
Deadline: competition closes 14 Dec 23:59 UTC = 15 Dec 05:29 IST. Engine must be trained, validated and inside a Kaggle notebook by 14 Dec morning IST. Final 2 picks on 14 Dec.

## Why this engine (from research + our 32 submissions)
- Our data: rank 1 on non-library lists comes from the frozen public 0.465 engine; the strong judges (ICE/GL/V9/V10) are locked to ranks 2-25 (KEEP1). Every rank-1 change we tried used ONE weak judge -> lost.
- ICE/GL in the pipeline = ICEBERG 2.1 code with a MassSpecGym checkpoint: wrong instrument (not timsTOF), positive mode only, stepped-CE bug (68% of covered molecules), never contrastive-trained for our isomers.
- Research: ICEBERG 2.0 (Nature Methods 2026) lifted NIST top-1 25% -> 40% with CE input + contrastive (1 true vs decoys, Sinkhorn top-1 loss, decoys 50% same-formula PubChem + 50% one-step mutations). MS-AGG: forward + inverse judges combined 36% -> 47% Hit@1. MARASON: reference retrieval 19% -> 28% top-1.
- Our code (fwsim/casmi26-iceberg/src/ms_pred, commit 708148c) ALREADY contains IntenContrDataset + Sinkhorn contrastive loss; inten.pt supports adduct ([M-H]- slot 10), collision and instrument embeddings.

## Engine = 3 judges + council
1. FORWARD judge ICE-T: ICEBERG-Score fine-tuned on Enveda-180 timsTOF (pos + neg, real CE, instrument=QTOF slot), then contrastive vs isomer decoys. Generator gen.pt frozen (no MAGMa needed). Stepped CE = predict each energy and sum (paper recipe).
2. INVERSE judge: FragX v3 (ours, isomer MRR 0.559 VAL-C unseen, pos+neg) + V9/V10 scores already computed in the pipeline.
3. NEIGHBOUR judge (MARASON / NAP idea): DreaMS top-k spectral neighbours in the training libraries; candidate score = similarity-weighted Tanimoto to neighbour structures.
Council: changes rank 1 on non-library lists (lib_max < 0.80) only when ICE-T + >=1 other judge prefer the challenger over the current rank 1 with a calibrated margin. Ranks 2-25: ICE-T replaces ICE in the e160 fusion slot.

## Phases
P0 Feasibility (laptop GPU, ~1.5 h): load gen/inten on 3050; baseline ICE on 60 reserve molecules (pos/neg) vs isomer decoys; neg-mode DAG peak coverage; speed + VRAM.
P1 Data (laptop CPU+GPU, ~4 h): ~20-25k Enveda-180 molecules (exclusions + reserve + VAL removed), real spectra with CE/adduct; 3-7 decoys/mol (half same-formula PubChem/bank, half one-step mutations); DAGs for truths + decoys with gen.pt.
P2 Training (Kaggle T4, ~10-12 h): Stage A spectrum fine-tune warm from inten.pt; Stage B contrastive (contr_weight 1, sk_tau 0.05). Eval on reserve each epoch, keep best.
P3 Judges 2 & 3 (laptop GPU, parallel): FragX v3 scores + DreaMS neighbour judge on the reserve lists.
P4 Validation (13 Dec morning): 1,259 reserve molecules, pipeline-like candidate lists. Gate: ICE-T isomer top-1 > ICE base on pos AND dual AND neg slices; Council rank-1 wins >> losses vs the old rank 1.
P5 Integration (13 Dec): casmi26-icet dataset (new inten.pt + runner instrument/stepped-CE fix); Council cell after e160; drop v7 cells (LB 0.000) to free runtime; Kaggle dry run for 9 h limit.
P6 Submissions: 13 Dec 2-3 (ICE-T swap only; + Council); 14 Dec 2-3 (margin variants) -> final 2 picks = best engine run + safest.

## Fallbacks
- ICE-T fails gate -> Council with ICE base + FragX + neighbour + stepped-CE fix only.
- Neg DAGs poor -> ICE-T positive only; neg lists judged by FragX + neighbour.
- Runtime over 9 h -> ICE-T scores top-15 instead of top-25.
