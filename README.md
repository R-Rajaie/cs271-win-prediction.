# Calling the Game Early: Does Match History Add Information Beyond the Current State?

**Author:** Ryan Rajaie
**Course:** CS 271, San José State University, Fall 2026

This project tests whether the history of a ranked League of Legends match adds information about the winner beyond the current game state. Snapshot models that see only minute *t* (two logistic regressions and an MLP) are compared with a two-layer GRU that reads minutes 1 through *t*, using the same features, the same match-level split and the same test rows.

The final paper is in `paper/cs271_final_paper.pdf`.

## Result in brief

| Model | Test log loss | AUC | Accuracy | ECE |
|---|---|---|---|---|
| LR (gold + minute) | 0.5462 | 0.795 | 71.3% | 0.026 |
| LR (all features) | 0.5373 | 0.800 | 71.5% | 0.017 |
| MLP (2 x 64) | 0.5376 | 0.799 | 71.5% | 0.011 |
| GRU (2 x 64) | 0.5350 | 0.801 | 71.7% | 0.006 |

The GRU's advantage over the MLP is 0.0027 (95% bootstrap CI [0.0002, 0.0051]); over the all-features logistic regression it is 0.0024 (95% CI [-0.0008, 0.0054]), which is not significant. See `docs/results.md` for the full breakdown.

## Structure

```
271 proj/
├── pipeline/                Raw Riot timelines -> per-minute dataset
│   ├── index_matches.py     Pass 1: index every raw match summary
│   ├── select_matches.py    Patch, region, remake filters; tier groups
│   ├── features.py          Blue-minus-red features at minute t
│   ├── extract_states.py    Pass 2: one row per minute (1 to 25)
│   ├── combine_states.py    Pass 3: data/processed/states.csv.gz
│   └── test_leakage.py      Checks that no row uses data after minute t
├── src/
│   ├── data.py              Loading, stratified match-level split, scaling
│   ├── train.py             LR baselines, MLP and GRU (3 seeds each)
│   ├── evaluate.py          Metrics by minute, cohort and tier; bootstrap
│   ├── figures.py           Figures in results/
│   └── paper_figures.py     Figures and tables for the paper
├── results/                 Metrics, bootstrap results, test predictions, figures
├── docs/results.md          Results summary
├── paper/                   LaTeX source and PDF of the final paper
└── data/                    Generated data (not in the repository)
```

## Reproducing

The raw matches come from the `lol-scraper` project (Riot Games Match-V5 API, `lol-scraper/data/raw`). The pipeline scripts read them from `~/mnt/lol-scraper/data/raw` by default; `index_matches.py` also takes the raw folder as an argument. The two long passes are resumable and stop after `BUDGET_S` seconds, so run them until they report every match done.

```
pip install -r requirements.txt

# Dataset (writes data/interim and data/processed)
python pipeline/index_matches.py /path/to/lol-scraper/data/raw
python pipeline/select_matches.py
python pipeline/extract_states.py
python pipeline/combine_states.py
python pipeline/test_leakage.py

# Models and results
python src/train.py
python src/evaluate.py
python src/figures.py
python src/paper_figures.py
```

The rebuilt dataset should have 10,255 matches and 238,939 rows, with a 7,178 / 1,538 / 1,539 split.

## Data license

Match data comes from the Riot Games API and is subject to the [Riot Developer Portal policies](https://developer.riotgames.com/policies/general). Raw and processed match data are not redistributed in this repository; `results/test_predictions.npz` contains only match IDs, minutes, labels, tier groups and model predictions. This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties.

## Use of external resources

Anthropic's Claude Opus 5.5 wrote the data pipeline, training and evaluation code, ran the experiments, and drafted `docs/results.md` and the paper in `paper/`.
