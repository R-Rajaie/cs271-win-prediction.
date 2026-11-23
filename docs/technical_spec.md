# Technical Specification

## Hardware

| Stage | Machine | CPU | RAM | GPU |
|---|---|---|---|---|
| Data collection and feature extraction | Personal desktop (Windows; extraction ran in a Linux VM on it) | AMD Ryzen 7 7800X3D (VM limited to 2 cores) | 32 GB DDR5 (VM limited to 3 GB) | Not used |
| Baseline training (results in `docs/baseline_results.md`) | Cloud Linux workspace | Intel Xeon @ 2.30 GHz, 2 vCPU | 7 GB | None (CPU only) |
| Planned: sequence models | Personal desktop | AMD Ryzen 7 7800X3D | 32 GB DDR5 | NVIDIA RTX 3070 (8 GB) |

The training script uses CUDA automatically when available and falls back to the CPU otherwise. The baselines are small (5,249 MLP parameters) and train in about 10 seconds per seed on the CPU, so hardware does not affect their results beyond floating-point noise.

## Software

| Component | Version |
|---|---|
| Python | 3.13 (training); 3.10 (feature extraction) |
| NumPy | 2.5.3 |
| scikit-learn | 1.9.1 |
| PyTorch | 2.15.0 |
| OS | Linux (x86_64) |

Exact dependencies are in `requirements.txt`. Feature extraction uses only the Python standard library and NumPy.

## Data pipeline

1. **Collection.** Match and timeline JSON downloaded from the Riot Games Match-V5 API with the `lol-scraper` project: 30 players per rank group in each of NA, EUW and KR, 20 most recent ranked solo/duo games per player. Result: 21,852 timelines.
2. **Feature extraction** (`src/extract_features.py`). For each timeline frame (one per minute), compute cumulative blue minus red differences in 14 team-level quantities. Gold, XP, creep score, level and damage come from participant frames; kills and objectives are accumulated from events. The winner is taken from the `GAME_END` event. 21,847 games extracted; 3 files were malformed and 2 had no recorded winner.
3. **Filtering.** Drop games with fewer than 10 full minutes. 21,127 games remain.
4. **Rows.** One row per (game, minute) for minutes 1 through the last full minute. The final partial-minute frame is excluded to avoid leaking the result. Minute is added as a 15th feature.
5. **Split.** Random 70/15/15 split by game with NumPy seed 42.
6. **Scaling.** `StandardScaler` fit on training rows only, applied to all splits.

## Models and hyperparameters

**Logistic regression** (scikit-learn `LogisticRegression`):

| Hyperparameter | Value |
|---|---|
| Regularization | L2, C = 1.0 |
| Solver | lbfgs |
| Max iterations | 1,000 |
| Features | gold + minute (gold-only model); all 15 (full model) |

**MLP** (PyTorch):

| Hyperparameter | Value |
|---|---|
| Architecture | 15 → 64 → 64 → 1 |
| Activation | ReLU |
| Dropout | 0.1 after each hidden layer |
| Output | Single logit, sigmoid for probability |
| Loss | Binary cross-entropy (`BCEWithLogitsLoss`) |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 512 |
| Max epochs | 50 |
| Early stopping | Patience 5 on validation log loss; best weights restored |
| Seeds | 0, 1, 2 (results reported as mean ± SD) |
| Epochs actually run | 7, 6, 8 (best epoch 2, 1, 3) |

## Evaluation

- **Metrics:** log loss (primary), ROC AUC, accuracy at a 0.5 threshold, and Brier score, computed on the 89,676 test rows.
- **By minute:** the same metrics restricted to rows at minutes 5, 10, 15, 20, 25 and 30.
- **Selection:** the validation set is used only for MLP early stopping. No hyperparameters were tuned on the test set.

## Reproducing

```
python src/extract_features.py <timeline_dir> <id_list.txt> <start> <stop> data/processed/chunk_<start>.npz
python src/train_baselines.py data/processed results
```

`results/baseline_results.json` records every metric, the configuration and the software environment of the run.
