# 04_results

## engine_benchmarks/
`.eval` files, one line each: `n=<lists> mrr=<MRR> top1=<top-1>`, split by adduct
(pos / dual / neg).

- `gate_*_env.eval` — easy decoys, Enveda reserve set. `gate_base` = base ICEBERG,
  `gate_a4B` = ICE-T, `glgate_base` = base GLACIER, `glgate_g1best` = GL-T.
- `hardgate_*.eval` — near-isomer decoys. `base`/`ice0` = base models, `iceB` = ICE-T,
  `glt` = GL-T, `glt2` = GL-T2.
- `gate_*_valr.eval` — real pipeline lists (VAL-R), the only set that tracked the public board.

The three groups give three different answers about the same models. See
`../05_observations/OBSERVATIONS.md` section 1.

## sweeps/
- `v5_loose_glt2.log` — Council v5 gate sweep (rescues / damages per threshold)
- `ms_dsweep.log`, `ms_dsweep2.log` — moonshot insertion-threshold sweep
- `ms_g4test.log` — the same with base GLACIER instead of GL-T2
- `r1test.log` — the rank-1 insertion variant

## leaderboard/
`all_submissions.csv` — every submission with its public **and** private score.
