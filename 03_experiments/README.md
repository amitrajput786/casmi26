# 03_experiments

## council/ — changing rank 1
Versions of the rank-1 override, from unconditional to tightly gated.

| File | Rule |
|---|---|
| `cell_council_v4.py` | lead-margin variants |
| `cell_council_v4_engine.py` | ICE-T leads, GL-T supports (submitted as s16e: public 0.506) |
| `cell_council_v4_gllead.py` | GL-T leads (submitted as s16g2: public 0.511) |
| `cell_council_v5.py` | gated: anchor confidence in the bottom 20%, challenger already at rank 2-3, both engines agree >=0.5 z, cap 25 (submitted as s17/s18: **best private scores**) |

## moonshot/ — fixing coverage
The truth is absent from ~1/3 of lists; these generate candidates to fill that gap.

| File | Purpose |
|---|---|
| `analog_gen_v3.py` | one-edit analog enumerator: 30+ chemical edit rules, mass-filtered to the precursor |
| `cell_moonshot_a.py` | generation stage: DreaMS neighbours -> analogs -> CLIP pre-ranking |
| `cell_moonshot_b.py` | gated insertion at rank 2, rank 1 locked |
| `cell_moonshot_b_r1.py` | variant allowing rank 1 (errored on Kaggle, never scored) |

## evaluation/ — how every claim was measured

| File | Produces |
|---|---|
| `hard_env_eval.py` | the near-isomer benchmark -> `hardgate_*.eval` |
| `list_similarity.py` | Tanimoto of the closest wrong candidate (0.72 vs 0.41) |
| `test_council_v5.py` | gate sweep over Q / M / K -> `v5_loose_glt2.log` |
| `test_moonshot_b.py` | runs the exact competition cell offline -> `ms_dsweep*.log` |
| `ms_policy_sim.py` | insertion-policy sweep (threshold, analog count, rank-1 mode) |
| `fusion_weights_sim.py` | ranks 2-25 fusion sensitivity (+-0.002 MRR: why that lever was dropped) |
