# Technical Specification

## Hardware

All reported results come from one laptop, running on the CPU.

| Stage | Machine | CPU | GPU |
|---|---|---|---|
| Feature extraction | Laptop, Windows 11 (extraction ran in a Linux VM on it) | AMD Ryzen 5 5500U | Not used |
| All model training and evaluation (reported results) | Laptop, Windows 11 | AMD Ryzen 5 5500U (6 cores) | None (CPU only) |

The training scripts use CUDA automatically when a GPU is available and fall back to the CPU otherwise. Training times on the laptop: about 30 seconds per seed for the MLP (5,249 parameters) and 4 to 6 minutes per seed for the GRU (40,577 parameters).

An independent rerun from the same code and feature files in a cloud Linux workspace (Intel Xeon, 2 vCPU; Python 3.13, NumPy 2.5.3, scikit-learn 1.9.1) produced identical logistic regression results and neural-model metrics within 0.001 of the laptop's, so the findings do not depend on the machine.

## Software

| Component | Version |
|---|---|
| OS | Windows 11 |
| Python | 3.12.4 (training); 3.10 (feature extraction) |
| PyTorch | 2.15.0 (CUDA 13.2 build, run on CPU) |
| scikit-learn | 1.8.0 |
| NumPy | 2.1.1 |

Dependencies are listed in `requirements.txt`. Feature extraction uses only the Python standard library and NumPy.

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


**GRU sequence model** (PyTorch):

| Hyperparameter | Value |
|---|---|
| Architecture | 2-layer GRU, hidden size 64, linear head (64 → 1) at every minute |
| Input | All 15 features at minutes 1 through t |
| Dropout | 0.1 between GRU layers |
| Loss | Binary cross-entropy averaged over every minute in the batch |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 64 games |
| Gradient clipping | Norm 1.0 |
| Max epochs | 50 |
| Early stopping | Patience 5 on validation log loss; best weights restored |
| Seeds | 0, 1, 2 (results reported as mean ± SD) |
| Epochs actually run | 13, 16, 10 (best epoch 8, 11, 5) |

## Evaluation

- **Metrics:** log loss (primary), ROC AUC, accuracy at a 0.5 threshold, and Brier score, computed on the 89,676 test rows.
- **By minute:** the same metrics restricted to rows at minutes 5, 10, 15, 20, 25 and 30.
- **GRU vs MLP:** each model's predictions are averaged over its three seeds; the difference in log loss and AUC is recomputed on 1,000 bootstrap resamples of test games (all minutes of a game kept together) to give 95% confidence intervals.
- **Selection:** the validation set is used only for early stopping. No hyperparameters were tuned on the test set.

## Reproducing

```
python src/extract_features.py <timeline_dir> <id_list.txt> <start> <stop> data/processed/chunk_<start>.npz
python src/train_baselines.py data/processed results
python src/train_sequence.py data/processed results
python src/compare.py results
```

`results/baseline_results.json`, `results/sequence_results.json` and `results/comparison.json` record every metric, the configuration and the software environment of the run.
