# 01_engine — the fine-tuned fragmentation simulators

| File | Purpose |
|---|---|
| `core/icet_core.py` | shared fine-tuning core: contrastive lineup loss, stepped-CE per-energy summing, negative-mode support |
| `core/icet_train.py` | ICEBERG 2.0 -> ICE-T |
| `core/glt_train.py` | GLACIER -> GL-T; the same script builds GL-T2 when pointed at the hard-negative dataset |
| `data/build_icet_data.py` | builds the fine-tuning set from Enveda timsTOF + natural-product library spectra, with real CE values and adducts |
| `data/build_hard_data.py` | builds substituent-migration near-isomer hard negatives (the GL-T2 fix) |
| `packaging/build_icet_pkg.py` | packages ICE-T weights for the Kaggle runtime |
| `packaging/build_glt_pkg.py` | packages GL-T / GL-T2 weights |

Trained on an RTX 3050 (4 GB) and Kaggle T4s. Weights are not in this repository.

Results for these models: `../04_results/engine_benchmarks/`, discussed in
`../05_observations/OBSERVATIONS.md` section 1.
