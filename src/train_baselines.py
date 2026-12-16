"""Train and evaluate the current-state baselines.

Every baseline sees only the game state at minute t (blue minus red
differences plus the minute itself), never the path that led there. The
proposed sequence model will see the full history up to minute t, so these
models are the control group for the question "does match history add
information beyond the current state?"

Models:
  1. gold_lr  - logistic regression on gold difference and minute only
  2. lr       - logistic regression on all current-state features
  3. mlp      - multilayer perceptron on all current-state features (3 seeds)

Usage: python src/train_baselines.py <feature_dir> <results_dir>
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from data import filter_games, load_games, split_indices, to_rows

EVAL_MINUTES = [5, 10, 15, 20, 25, 30]

MLP_CONFIG = {
    "hidden_sizes": [64, 64],
    "activation": "ReLU",
    "dropout": 0.1,
    "optimizer": "Adam",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 50,
    "early_stopping_patience": 5,
    "early_stopping_metric": "validation log loss",
    "loss": "binary cross-entropy",
    "seeds": [0, 1, 2],
}
LR_CONFIG = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}


def metrics(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "log_loss": float(log_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "brier": float(brier_score_loss(y, p)),
        "n_rows": int(len(y)),
    }


def by_minute(y, p, minute):
    out = {}
    for m in EVAL_MINUTES:
        mask = minute == m
        if mask.sum() > 0 and len(np.unique(y[mask])) == 2:
            out[m] = metrics(y[mask], p[mask])
    return out


class MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, seed, device):
    cfg = MLP_CONFIG
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(Xtr.shape[1], cfg["hidden_sizes"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr_t, ytr_t = torch.tensor(Xtr, device=device), torch.tensor(ytr, device=device)
    Xva_t = torch.tensor(Xva, device=device)
    best, best_state, bad, history = np.inf, None, 0, []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(cfg["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen).to(device)
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xva_t)).cpu().numpy()
        val_ll = log_loss(yva, np.clip(pva, 1e-7, 1 - 1e-7))
        history.append(val_ll)
        if val_ll < best - 1e-5:
            best, bad = val_ll, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"epochs_run": len(history), "best_epoch": int(np.argmin(history)) + 1,
                   "best_val_log_loss": float(best)}


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, device=device))).cpu().numpy()


def main():
    feature_dir, results_dir = Path(sys.argv[1]), Path(sys.argv[2])
    results_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seqs, labels, ids, names = load_games(feature_dir)
    n_raw = len(seqs)
    seqs, labels, ids = filter_games(seqs, labels, ids)
    tr, va, te = split_indices(len(seqs))
    Xtr, ytr, mtr, _ = to_rows(seqs, labels, tr)
    Xva, yva, mva, _ = to_rows(seqs, labels, va)
    Xte, yte, mte, _ = to_rows(seqs, labels, te)
    feat_names = names + ["minute"]

    scaler = StandardScaler().fit(Xtr)
    Str, Sva, Ste = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
    Str, Sva, Ste = (a.astype(np.float32) for a in (Str, Sva, Ste))

    results = {"overall": {}, "by_minute": {}, "training": {}}
    gold_cols = [feat_names.index("gold"), feat_names.index("minute")]

    t0 = time.time()
    gold_lr = LogisticRegression(**LR_CONFIG).fit(Str[:, gold_cols], ytr)
    p = gold_lr.predict_proba(Ste[:, gold_cols])[:, 1]
    results["overall"]["gold_lr"] = metrics(yte, p)
    results["by_minute"]["gold_lr"] = by_minute(yte, p, mte)
    results["training"]["gold_lr"] = {"seconds": time.time() - t0}

    t0 = time.time()
    lr = LogisticRegression(**LR_CONFIG).fit(Str, ytr)
    p = lr.predict_proba(Ste)[:, 1]
    results["overall"]["lr"] = metrics(yte, p)
    results["by_minute"]["lr"] = by_minute(yte, p, mte)
    results["training"]["lr"] = {"seconds": time.time() - t0}

    seed_runs, mlp_preds = [], []
    for seed in MLP_CONFIG["seeds"]:
        t0 = time.time()
        model, info = train_mlp(Str, ytr, Sva, yva, seed, device)
        p = predict(model, Ste, device)
        info["seconds"] = time.time() - t0
        mlp_preds.append(p)
        seed_runs.append({"seed": seed, "overall": metrics(yte, p),
                          "by_minute": by_minute(yte, p, mte), "training": info})
        print(f"mlp seed {seed}: {seed_runs[-1]['overall']}  {info}", flush=True)

    def agg(getter):
        keys = ["log_loss", "auc", "accuracy", "brier"]
        vals = [getter(r) for r in seed_runs]
        return {k: float(np.mean([v[k] for v in vals])) for k in keys} | \
               {k + "_sd": float(np.std([v[k] for v in vals], ddof=1)) for k in keys} | \
               {"n_rows": vals[0]["n_rows"]}

    results["overall"]["mlp"] = agg(lambda r: r["overall"])
    results["by_minute"]["mlp"] = {m: agg(lambda r: r["by_minute"][m])
                                   for m in seed_runs[0]["by_minute"]}
    results["training"]["mlp"] = [r["training"] | {"seed": r["seed"]} for r in seed_runs]
    results["mlp_seed_runs"] = seed_runs

    results["data"] = {
        "games_extracted": n_raw,
        "games_after_filter": len(seqs),
        "games": {"train": len(tr), "val": len(va), "test": len(te)},
        "rows": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "blue_win_rate_test_rows": float(yte.mean()),
        "blue_win_rate_games": float(labels.mean()),
        "test_rows_per_eval_minute": {m: int((mte == m).sum()) for m in EVAL_MINUTES},
        "features": feat_names,
    }
    results["config"] = {"mlp": MLP_CONFIG, "logistic_regression": LR_CONFIG,
                         "split": "70/15/15 by game, numpy seed 42",
                         "filter": "games with at least 10 full minutes",
                         "rows": "minutes 1 .. final full minute (end frame excluded)",
                         "scaling": "StandardScaler fit on training rows"}
    results["environment"] = {
        "device": device,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    # Mean MLP test predictions across seeds, for paired comparison with the GRU
    np.savez_compressed(results_dir / "mlp_test_predictions.npz",
                        p=np.mean(mlp_preds, axis=0), y=yte, minute=mte)
    (results_dir / "baseline_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["overall"], indent=2))


if __name__ == "__main__":
    main()
