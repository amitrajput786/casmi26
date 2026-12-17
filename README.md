# CASMI26 — a fine-tuned fragmentation engine for natural-product MS/MS identification

**Amit Kumar** · Research work with Prof. Sasmita Mohapatra, Department of Chemistry, NIT Rourkela
Integrated M.Sc. Chemistry (AI & Computational Chemistry), NIT Rourkela, 2026
amitrajput51169@gmail.com · [Google Scholar](https://scholar.google.com/citations?user=CpKjVvoAAAAJ) · DOI [10.1016/j.bspc.2026.109666](https://doi.org/10.1016/j.bspc.2026.109666)

Everything from my entry to the **Enveda CASMI26 "Molecule ID from mass spectra"** Kaggle
competition (2–15 Dec 2026): the engine I trained, the plans I worked to, every experiment, every
measured result, what I concluded, and what went wrong.

**The task.** 400 natural-product-like molecules on a Bruker timsTOF — ~1,213 MS/MS spectra, 79%
[M+H]+, 16% [M-H]−, collision energies 20/40/60 eV plus stepped. For each molecule, submit 25
ranked candidate structures. Metric: **MRR@25** on the tautomer-aware InChIKey first block.

**The outcome.** Best public score **0.531**, which was also the score of the public baseline I
started from. Across ~40 submissions, my own changes netted roughly +0.002 on the public board.
I did not place.

**Why publish it anyway.** Three of the measurements contradict what I expected, and one of them
contradicts the public leaderboard itself. Those are in §4 and §5, with the code and raw logs that
produced them. I would rather someone tell me I am wrong than keep them in a folder.

---

## Contents

| | |
|---|---|
| [1. Engine](#1-engine) | what I trained, and how |
| [2. Plans](#2-plans) | what I intended to do, as written at the time |
| [3. Experiments](#3-experiments) | every line of attack I tried |
| [4. Results](#4-results) | all measured numbers, including the leaderboard |
| [5. Observations](#5-observations) | the three findings worth reading |
| [6. Problems](#6-problems) | what failed, and what is still unresolved |
| [7. Citations](#7-citations) | the papers the plans were built on |

```
01_engine/        training core, data builders, packaging
02_plans/         the plan documents, unedited
03_experiments/   council (rank-1), moonshot (coverage), evaluation harnesses
04_results/       engine benchmarks, parameter sweeps, all 40+ submissions
05_observations/  the findings, written out
06_problems/      the graveyard of failures and the open problems
```

---

## 1. Engine

The competition pipeline ranks candidates with public neural scorers. My idea was to replace the
weakest part of it — the forward fragmentation simulators, which were running MassSpecGym
checkpoints on the wrong instrument — with versions fine-tuned on the actual data.

**Two engines, built from published models:**

| Name | Base | What I changed |
|---|---|---|
| **ICE-T** | ICEBERG 2.0 [[1]](#7-citations) | fine-tuned on Enveda timsTOF + NP library spectra; real CE values; [M−H]− support; stepped CE predicted per-energy and summed; contrastive candidate-ranking loss |
| **GL-T** | GLACIER [[2]](#7-citations) | same recipe |
| **GL-T2** | GLACIER | GL-T retrained with substituent-migration near-isomer hard negatives |

Three bugs in the public pipeline's use of these models motivated the work: the checkpoint was
trained on Orbitrap/Q-TOF data rather than timsTOF; negative mode was unsupported though 16% of
spectra are [M−H]−; and stepped-CE spectra (21% of the test set) were scored against a single
merged prediction instead of the per-energy sum the ICEBERG 2.0 paper specifies.

```
01_engine/core/icet_core.py        shared fine-tuning core: contrastive lineup loss, stepped-CE summing, negative mode
01_engine/core/icet_train.py       ICEBERG 2.0 → ICE-T
01_engine/core/glt_train.py        GLACIER → GL-T, and GL-T2 when pointed at the hard-negative data
01_engine/data/build_icet_data.py  builds the fine-tuning set from timsTOF + NP library spectra
01_engine/data/build_hard_data.py  builds the substituent-migration hard negatives
01_engine/packaging/               packages trained weights for the Kaggle runtime
```

Trained on an RTX 3050 (4 GB) and Kaggle T4s.

---

## 2. Plans

The plan documents are in `02_plans/`, unedited, including the parts that turned out wrong.

| Document | Written | What it proposed |
|---|---|---|
| `ENGINE_PLAN_ICET.md` | 12 Dec | the engine above, as a three-judge "council": forward simulator, inverse scorer, spectral-neighbour judge, with rank 1 changed only on agreement |
| `PLAN_DEC5.md` | 5 Dec | early plan, before the engine |
| `PLAN_TO_058_v5.md` | ~10 Dec | route from 0.531 to 0.58, by coverage and fusion |
| `PLAN_TOP5_DETAILED.md`, `TOP5_PLAN.md` | 13–14 Dec | the final-days plan: two protected submissions plus one deliberate gamble |

The engine plan's reasoning was sound and its central bet was wrong. It assumed the fine-tuned
engines would be strong enough to take rank 1 where the public anchor was weak. §4 shows what
happened.

---

## 3. Experiments

Three lines of attack, each with its own folder.

**A. Rank 1 — the Council** (`03_experiments/council/`)
Let the fine-tuned engines override the pipeline's first-ranked candidate. Versions v1 through v5,
progressively more restricted: v1 unconditional on agreement, v4 variants with lead-margin
thresholds, v5 gated on the anchor's own confidence being in the bottom 20% with the challenger
already at rank 2–3 and both engines agreeing by ≥0.5 z.

**B. Coverage — the Moonshot** (`03_experiments/moonshot/`)
In ~1/3 of lists the true structure is simply absent, so no reordering can reach it. Generate
one-edit analogs of DreaMS [[7]](#7-citations) library neighbours, filter to the precursor mass,
score with GLACIER, insert the best at rank 2 behind a z-margin gate, rank 1 locked. A bolder
variant allowed rank 1. Design follows BAM's guarded expansion [[8]](#7-citations).

**C. Ranks 2–25 — fusion weights** (`03_experiments/evaluation/fusion_weights_sim.py`)
Reweight the existing scorer fusion over the tail. Abandoned: moves MRR by ±0.002 offline.

**Evaluation harnesses** (`03_experiments/evaluation/`)
`hard_env_eval.py` builds the near-isomer benchmark; `list_similarity.py` measures how similar real
decoys are; `test_council_v5.py` and `test_moonshot_b.py` run the exact competition cells offline;
`ms_policy_sim.py` sweeps insertion policies.

---

## 4. Results

### 4.1 Engine benchmarks — the central result

Three evaluations of the same models. `04_results/engine_benchmarks/`

**(a) Against easy decoys** — the Enveda reserve set, leak-free, decoys drawn broadly:

| Engine | MRR | Top-1 |
|---|---|---|
| base ICEBERG | 0.8241 | 71.3% |
| **ICE-T** | **0.8735** | **78.7%** |
| base GLACIER | 0.8509 | 75.5% |
| **GL-T** | **0.9003** | **82.7%** |

Fine-tuning gains +6 to +7 top-1 points. On this evidence the engine was a success.

**(b) Against near-isomers** — truth plus its most Tanimoto-similar same-formula decoys, which is
what real candidate lists look like:

| Engine | MRR | Top-1 |
|---|---|---|
| base ICEBERG | 0.5166 | 27.9% |
| ICE-T | 0.5335 | 29.2% |
| base GLACIER | 0.5797 | 33.7% |
| **GL-T** | **0.5512** | **30.8%** ⚠ |
| GL-T2 (hard negatives) | 0.5823 | 34.1% |

**The sign reverses.** GL-T, which gained 7 points against easy decoys, *loses* 2.9 points against
near-isomers. Hard-negative retraining recovers it to 0.5823 — essentially the un-fine-tuned
baseline (+0.0026 MRR), not past it.

**(c) On real pipeline lists (VAL-R)** — the only validation set that tracked the public board:

| Engine | MRR | Top-1 |
|---|---|---|
| base ICEBERG | 0.4884 | 32.2% |
| ICE-T | 0.5124 | 36.5% |
| base GLACIER | 0.5457 | 37.2% |
| GL-T | 0.5382 | 37.7% |

Roughly flat. Whatever the fine-tuning bought, it did not survive to here.

**Why the lists are hard:** the closest wrong candidate has a **median Tanimoto of ~0.72** to the
truth, against ~0.41 in the decoy sets used for training (`list_similarity.py`). Published
near-isomer top-1 for this class of model sits at 20–28% [[4]](#7-citations), so 34% is near the
state of the art — but almost none of that came from my fine-tuning.

### 4.2 Council gate sweep — `04_results/sweeps/v5_loose_glt2.log`

On VAL-R: 3 swaps fired, 2 rescues, 0 damages, net +2 at every threshold from Q=0.2 to Q=0.4.
On VAL-C: 25–26 swaps, 8 rescues, 0 damages. Loosening the gate changed almost nothing, because the
agreement condition, not the confidence threshold, was the binding constraint.

### 4.3 Moonshot threshold sweep — `04_results/sweeps/ms_dsweep*.log`

Exact competition cell, two validation sets, rank 1 unchanged throughout:

| Insert threshold D | VAL-B3 ΔMRR | VAL-C ΔMRR |
|---|---|---|
| 1.0 | +0.0031 | +0.0018 |
| 0.5 | +0.0050 | +0.0040 |
| 0.25 | +0.0108 | +0.0070 |
| 0.1 | +0.0126 | +0.0076 |
| 0.0 | +0.0151 | +0.0070 |
| −0.25 | +0.0133 | +0.0048 |

Positive on both sets at every threshold. The rank-1 variant gave +0.0098 / +0.0109, changing rank
1 on 40–49 of ~250–300 lists (`r1test.log`).

### 4.4 Leaderboard — `04_results/leaderboard/all_submissions.csv`

All 40+ submissions with both scores. The ones that matter:

| Submission | Change over the 0.531 baseline | Public | Private |
|---|---|---|---|
| p2a | baseline + ICE-T weights only | **0.531** | 0.369 |
| P3b | baseline variant | 0.531 | 0.373 |
| s16n | GL-T in ranks 2–25, rank 1 untouched | 0.527 | 0.369 |
| s19n | GL-T2 in ranks 2–25, rank 1 untouched | 0.527 | 0.369 |
| s16e | ungated rank-1 swap | 0.506 | 0.367 |
| s16g2 | ungated GL-T-led swap | 0.511 | 0.363 |
| **s17** | GL-T + Council v5 gate | **0.523** | **0.377** |
| s18 | GL-T2 + Council v5 gate | 0.527 | 0.375 |
| s20m | s18 + analog at rank 2 | 0.525 | 0.375 |
| final-r1 | analog allowed at rank 1 | **ERROR** | — |
| v9.1 | learned LambdaGBM reranker | 0.397 | 0.293 |

---

## 5. Observations

Written out in full in `05_observations/OBSERVATIONS.md`. In short:

### 5.1 Fine-tuning gains lived entirely in the decoy distribution

+7 top-1 points against the decoys I trained on; −2.9 points against near-isomers; ~0 on real
lists. The model learned to recognise my decoys rather than to read spectra better. This matches
the warning in [[5]](#7-citations) that spectrum-blind separability accounts for much of the
apparent gain in this class of model, and the ICEBERG 2.0 ablation itself [[1]](#7-citations),
where the contrastive stage adds only ~0.6 top-1 points while the physics terms carry far more.

**Open:** was GL-T2's recovery real discrimination, or a better decoy detector? A shuffled-spectrum
control would settle it. I built it and ran out of time.

### 5.2 Public and private leaderboards ranked my changes in opposite order

The gated runs (s17, s18, s20m) score **0.375–0.377 private**; the ungated ones (p2a, s16n, s19n)
score **0.369**. On public, the ordering is exactly reversed. **My worst public submission, s17 at
0.523, was my best private one at 0.377.**

I judged every change on public score, because that was the only feedback available. It pointed the
wrong way on six consecutive submissions. The absolute levels differ sharply too — ~0.53 public vs
~0.37 private — which suggests the slices are not drawn the same way.

**Open:** with a feedback slice this small (~128 molecules, where one molecule is worth ~0.004), is
there any way to detect that it is unrepresentative before committing? Paired rescue/damage counts
and a damage budget [[3]](#7-citations) did not catch it.

### 5.3 Coverage and scoring work against each other

~1/3 of truths are absent from the lists, so coverage is the larger loss. But every structure added
to fix coverage becomes one more near-isomer for a scorer already at its ceiling. The analog
insertion was positive on both validation sets at every threshold and produced **no measurable
change** on the hidden test (0.375 private either way).

**Open:** is the gap in the generator, or in the DreaMS neighbourhoods it starts from? DreaMS was
pre-trained on an Orbitrap/Q-TOF-skewed corpus; this is timsTOF. If the neighbours are structurally
further from the query under that shift, the generator starts from the wrong molecules.

---

## 6. Problems

`06_problems/GRAVEYARD.md` is the full log of everything that failed, written as it happened, with
the leaderboard evidence. `06_problems/PAST_SUBMISSIONS_LESSONS.md` tracks predicted-vs-realised
gain for every submission.

**The pattern across ~40 submissions:** every validation set I built was optimistic, and the
optimism scaled with how much the change depended on my own pipeline.

| Failure | Predicted | Actual | Why |
|---|---|---|---|
| Own pipeline from scratch | VAL ~0.66 | 0.204 | validation built from common NPs with many reference spectra |
| ICEBERG fusion | +0.028 | +0.004 | the model had seen 248/250 validation truths' public spectra |
| v9.1 learned reranker | 0.615 | **0.397** | trained on a candidate distribution the real stack does not share |
| v8c rank-1/2 inserts | 0.534 | 0.518 | the further own-pipeline candidates are pushed up, the worse the transfer |
| S1 tail reranking | +0.0095 | −0.012 | the plausibility prior ranks against hidden truths |
| S6 analog insertion | +0.019 | 0.515 | ungated insertion creates phantom hits |
| Ungated rank-1 swaps | — | 0.506–0.525 | a weaker challenger overriding a stronger anchor trades rescues for damages ~1:1 |

A separate, earlier bug deserves naming: our "leak-free" validation library was not filtering —
`Library.__post_init__` rebuilt the index unfiltered, so the supposedly held-out fork saw the
truths' own spectra. Found and fixed on 5 Dec. Every gain measured before that is suspect.

**Still unresolved:** the three open questions in §5, plus the fact that the final rank-1 submission
errored on Kaggle and was never scored, so that line has no test evidence at all.

---

## 7. Citations

Papers the plans and experiments were built on.

**Forward simulators (the engine)**
1. Wang R., Manjrekar M., Mahjour B., *et al.*, Coley C.W. *Neural spectral prediction for structure elucidation with tandem mass spectrometry* (ICEBERG 2.0). **Nature Methods**, 2026. https://pmc.ncbi.nlm.nih.gov/articles/PMC12154671/
2. Wang R.-X., Wang R., Coley C.W. *GLACIER: Rethinking mass spectrum prediction as an object detection problem.* **NeurIPS 2026**. https://arxiv.org/abs/2606.29161
4. Wang R., Wang R.-X., Manjrekar M., Coley C.W. *Neural graph matching improves retrieval augmented generation in molecular machine learning* (MARASON). **ICML 2025**. https://arxiv.org/abs/2502.17874
10. Nowatzky Y., Russo F.F., Lisec J., Kister A., Reinert K., Muth T., Benner P. *FIORA: local neighborhood-based prediction of compound mass spectra from single fragmentation events.* **Nature Communications** 16, 2025. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11889238/
11. Zhong Y., *et al.*, Xia J. *Transferable mass spectrum prediction via reference-guided test-time specialization* (SPARC). https://arxiv.org/abs/2609.35649

**Evaluation, leakage and reranker safety**
3. Xue J., Wu Y., Zhang Q. *Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5: reranking gains, candidate priors and spectrum dependence.* https://arxiv.org/abs/2611.28096
5. Musielinski K., Teh F.C.E., Koyama T., Dubrawski A. *Separability is not alignability: representations for spectrum-to-molecule retrieval.* https://arxiv.org/abs/2610.37979
6. Jürgens M., De Waele G., Rakhshaninejad M., Waegeman W. *When should we trust the annotation? Selective prediction for molecular structure retrieval from mass spectra.* https://arxiv.org/abs/2603.10950
7. Liu H., Bushuiev R., *et al.*, Šivic J., Pluskal T., Coley C.W. *MassSpecGym in the Wild: uncovering and correcting evaluation pitfalls in AI-driven molecule discovery.* https://arxiv.org/abs/2606.19624
9. Wang Y., Chen Y.Z., Hassoun S. *MS-AGG: learning to aggregate tandem mass spectrometry annotation scores and features for improved molecular retrieval.* https://arxiv.org/abs/2611.40614
13. Kalia A., Chen Y.Z., Krishnan D., Hassoun S. *JESTR: joint embedding space technique for ranking candidate molecules.* https://arxiv.org/abs/2411.14464

**Candidate coverage and expansion**
8. Martin M.R., Bittremieux W., Hassoun S. *Molecular structure discovery for untargeted metabolomics using biotransformation rules and global molecular networking* (BAM). **Analytical Chemistry**, 2024/25. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11841678/
12. Schymanski E.L., *et al.* *Critical assessment of small molecule identification 2016: automated methods.* **J. Cheminformatics**, 2017. https://jcheminf.biomedcentral.com/articles/10.1186/s13321-017-0219-x
14. Dührkop K., Böcker S., *et al.* *Searching molecular structure databases with tandem mass spectra using CSI:FingerID.* **PNAS**, 2015. https://pmc.ncbi.nlm.nih.gov/articles/PMC4611636
15. Hoffmann M.A., Böcker S., *et al.* *COSMIC: high-confidence metabolite annotation.* https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923

**Fusion and ranking**
16. Bruch S., Gai S., Ingber A. *An analysis of fusion functions for hybrid retrieval.* **TOIS**, 2023. https://arxiv.org/abs/2210.11934
17. Jacob D., *et al.* *Drowning in documents: consequences of scaling reranker inference.* https://arxiv.org/abs/2411.11767

---

## What is not here

Competition data, trained weights, and the public baseline notebook — none of those are mine to
redistribute. Paths in the scripts point at the competition layout and will not run without it.
What is here is the part I wrote.

## Licence

Code: MIT. Written material: CC BY 4.0. If you use the observations, a citation to this repository
is enough.
