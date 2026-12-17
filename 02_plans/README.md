# 02_plans

The plan documents as they were written during the competition, unedited, including the parts that
turned out to be wrong.

| Document | Written | Proposed |
|---|---|---|
| `PLAN_DEC5.md` | 5 Dec | early strategy, before the engine existed |
| `PLAN_TO_058_v5.md` | ~10 Dec | route from 0.531 to 0.58 via coverage and fusion |
| `ENGINE_PLAN_ICET.md` | 12 Dec | the ICE-T / GL-T engine as a three-judge council |
| `PLAN_TOP5_DETAILED.md` | 13 Dec | final-days plan: protected submissions plus one gamble |
| `TOP5_PLAN.md` | 13-14 Dec | the same, with a running status log of the last two days |

`ENGINE_PLAN_ICET.md` is the central one. Its diagnosis was right: the pipeline was running
MassSpecGym checkpoints on the wrong instrument, without negative mode, and with stepped-CE
spectra scored against a single merged prediction instead of the per-energy sum.

Its bet was wrong. It assumed engines fine-tuned on the right data would be strong enough to take
rank 1 where the public anchor was weak. They were not - see `../05_observations/OBSERVATIONS.md`
section 1.
