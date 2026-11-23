# Does Match History Matter? Win Prediction from League of Legends Timelines

**Author:** Ryan Rajaie
**Course:** CS 271 (Deep Learning), San José State University, Fall 2026

This project asks whether the history of a ranked League of Legends match adds information about the winner beyond the current game state. Current-state baselines (logistic regression and an MLP on minute-t snapshots) are compared against sequence models that see the full timeline up to minute t.

## Structure

```
271 proj/
├── README.md
├── requirements.txt
├── src/
│   ├── extract_features.py   Timeline JSON -> per-minute blue-minus-red features
│   ├── data.py               Loading, filtering, game-level splits, row building
│   └── train_baselines.py    Logistic regression and MLP baselines
├── data/
│   └── processed/            Extracted feature chunks (not in the repository)
├── results/
│   └── baseline_results.json All baseline metrics, configs and environment
└── docs/
    ├── baseline_results.md
    └── technical_spec.md
```

## Running

```
pip install -r requirements.txt
python src/train_baselines.py data/processed results
```

Raw data comes from the `lol-scraper` project (Riot Games Match-V5 API). See `docs/technical_spec.md` for the full pipeline.

## Data license

Match data comes from the Riot Games API and is subject to the [Riot Developer Portal policies](https://developer.riotgames.com/policies/general). Raw and processed match data are not redistributed in this repository. This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties.

## Use of external resources

Anthropic's Claude Opus 5.5 wrote the feature extraction and baseline training code, ran the baseline experiments, and drafted `docs/baseline_results.md` and `docs/technical_spec.md`.
