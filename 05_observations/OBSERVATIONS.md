# Observations

Three findings from the CASMI26 competition, each with the measurement behind it. Written to be
contradicted — if any of these is a known artefact, I would like to be told.

---

## Observation 1 — The fine-tuning gain lived in the decoy distribution, not in the spectra

### What I did

Fine-tuned ICEBERG 2.0 and GLACIER on Enveda timsTOF and natural-product library spectra, with a
contrastive candidate-ranking loss, per-energy stepped-CE summing, and negative-mode support.
Training decoys were drawn the way the ICEBERG 2.0 paper describes: roughly half same-formula
structures from the candidate pool, half one-step graph mutations.

### What I measured

The same checkpoints, three evaluations:

| | base ICE | ICE-T | base GL | GL-T | GL-T2 |
|---|---|---|---|---|---|
| **easy decoys** (Enveda reserve) MRR | 0.8241 | **0.8735** | 0.8509 | **0.9003** | — |
| top-1 | 71.3% | 78.7% | 75.5% | 82.7% | — |
| **near-isomers** MRR | 0.5166 | 0.5335 | 0.5797 | **0.5512** | 0.5823 |
| top-1 | 27.9% | 29.2% | 33.7% | **30.8%** | 34.1% |
| **real lists (VAL-R)** MRR | 0.4884 | 0.5124 | 0.5457 | 0.5382 | — |
| top-1 | 32.2% | 36.5% | 37.2% | 37.7% | — |

Files: `04_results/engine_benchmarks/gate_*.eval` (easy), `hardgate_*.eval` (near-isomer),
`gate_*_valr.eval` / `glgate_*_valr.eval` (real lists).
Harness: `03_experiments/evaluation/hard_env_eval.py`.

### The observation

GL-T gains **+7.2 top-1 points** against the decoys it was trained against and **loses 2.9 points**
against near-isomers. The sign reverses. On real pipeline lists it is flat.

Rebuilding the training decoys as substituent-migration near-isomers
(`01_engine/data/build_hard_data.py`) and retraining gives GL-T2 at 0.5823 MRR / 34.1% top-1 —
+0.0026 MRR over the *un-fine-tuned* baseline. The hard negatives repaired the damage. They did not
produce a gain.

### Why the lists are this hard

`03_experiments/evaluation/list_similarity.py`: in real competition lists the closest wrong
candidate has a **median Tanimoto of ~0.72** to the truth. In the decoy sets I had been training
against it is ~0.41. These are different problems.

Published near-isomer top-1 for this class of model is 20–28% (MARASON measures exactly this
setting), so 34% is roughly state of the art. None of that margin came from my fine-tuning.

### What I think is happening

The model learned a property of my decoys rather than a better reading of spectra. "Separability is
not alignability" argues that spectrum-blind ranking accounts for a large share of apparent gains
in this class of model — a model can rank well by recognising what a decoy looks like.

The ICEBERG 2.0 ablation supports the same reading from the other side: its contrastive stage adds
about **+0.6 top-1 points** (0.288 → 0.294), while the entropy loss and charge-migration terms carry
far more. I spent my GPU budget on the term with the smallest published effect.

### Unresolved

Whether GL-T2's recovery is genuine discrimination or a better decoy detector. The test is a
shuffled-spectrum control: score the near-isomer set with each list's real spectrum, then with a
spectrum from a different molecule of the same mass. If top-1 stays well above chance, it is reading
decoys, not spectra. I wrote the control and did not get it run before the deadline.

---

## Observation 2 — The public and private leaderboards ranked my changes in opposite order

### Setup

The public leaderboard covers roughly a third of the 400 molecules; the private ~270 decide
placement. During the competition only the public score is visible, so every decision was made on
it.

### What happened

| Submission | Change | Public | Private |
|---|---|---|---|
| p2a | none (baseline) | **0.531** | 0.369 |
| s16n | GL-T in ranks 2–25, rank 1 locked | 0.527 | 0.369 |
| s19n | GL-T2 in ranks 2–25, rank 1 locked | 0.527 | 0.369 |
| **s17** | GL-T + Council v5 gate | **0.523** | **0.377** |
| s18 | GL-T2 + Council v5 gate | 0.527 | 0.375 |
| s20m | s18 + analog at rank 2 | 0.525 | 0.375 |

File: `04_results/leaderboard/all_submissions.csv`

**Three gated runs: 0.375–0.377 private. Three ungated runs: 0.369.** On public, the ordering is
exactly reversed. The submission with my worst public score has my best private score.

### Why this is not obviously just noise

One molecule moving rank 2 → 1 is worth about 0.004 on a ~128-molecule public slice, so individual
gaps are within noise. But the sign is consistent across all six submissions, and the two groups
separate cleanly with no overlap. The absolute levels also differ a great deal — ~0.53 public
against ~0.37 private — which is hard to explain if the slices are drawn the same way.

### What it cost

I treated the gate as a failure on 13–14 December and spent the final day building increasingly
elaborate replacements for it. The last of those errored on Kaggle and was never scored. The gate I
was trying to replace was my best submission.

### Unresolved

With a feedback slice this small and apparently non-exchangeable, is there a diagnostic that
detects it before the decision is locked in? I was using paired per-molecule rescue/damage counts
with an ~8% damage budget, the design from the MassSpecGym v1.5 audit. The method was fine. The set
it was calibrated on was not.

---

## Observation 3 — Coverage and scoring pull against each other

### The two losses

**Coverage:** in about a third of validation lists the true structure is absent from the top 25.
No reordering can reach those. This is the larger of the two losses.

**Scoring:** where the truth is present, its competitors are near-isomers at median Tanimoto ~0.72,
and the best available scorer reaches ~34% top-1 on them (Observation 1).

### The attempt

Generate one-edit analogs of DreaMS library neighbours, mass-filter to the precursor within ~10 ppm,
score with GLACIER, insert the best at rank 2 only when it beats the current rank 2 by a z-margin D.
Rank 1 locked. Guarded design following BAM, whose recall is 24.2% of anchor–suspect cases (37.7%
above Tanimoto 0.9) — not high enough to insert unguarded.

### What I measured

Exact competition cell, two validation sets (`04_results/sweeps/ms_dsweep*.log`):

| D | VAL-B3 ΔMRR | VAL-C ΔMRR |
|---|---|---|
| 1.0 | +0.0031 | +0.0018 |
| 0.5 | +0.0050 | +0.0040 |
| 0.25 | +0.0108 | +0.0070 |
| 0.1 | +0.0126 | +0.0076 |
| 0.0 | +0.0151 | +0.0070 |
| −0.25 | +0.0133 | +0.0048 |

Positive on both sets at every threshold tested, monotone in the expected direction.

On the hidden test: s20m (D=0.5) scored 0.525 public / 0.375 private, against s18's 0.527 / 0.375.
**No measurable change.** An earlier unguarded version had been clearly negative (0.515 public), so
the gate did its job — it simply had nothing to protect.

### The tension

Each structure added to close the coverage gap becomes one more near-isomer the scorer must
separate, and the scorer is already at its ceiling on exactly those. The gate is supposed to
resolve this, but it can only act on the scorer's own confidence — which is the thing that is
unreliable on near-isomers.

### Unresolved

Is the gap in the generator or in the neighbourhoods it starts from? DreaMS was pre-trained on a
corpus skewed toward Orbitrap and Q-TOF; these are Bruker timsTOF spectra. If the retrieved
neighbours are structurally further from the query under that instrument shift, every generated
analog starts from the wrong seed molecule and no downstream gating recovers it.

The measurement that would settle it: DreaMS neighbour quality — Tanimoto of retrieved neighbours
to the query — stratified by instrument family.

A second open question, for the expansion literature: when the truth is not recovered, is it because
the rule set never generated the molecule, or because the scorer could not recognise it once
generated? Without labels I could not separate these, and they imply opposite next steps.

---

## A note on what these have in common

All three are failures of transfer. In each case a measurement that looked solid on the data I had
pointed the wrong way on the data that counted:

- fine-tuning gains → measured on my decoys, absent on real lists
- the gate → measured on public, reversed on private
- analog insertion → positive on both validation sets, zero on test

The competition rewarded whoever had a validation set that resembled the hidden test. I never built
one, and about 40 submissions went into finding that out.
