"""Train and evaluate the history model (GRU) against the current-state baselines.

The GRU reads a game one minute at a time and outputs a win probability at
every minute. Its prediction at minute t depends only on minutes 1..t (the
recurrence is causal), so it is scored on exactly the same (game, minute)
rows, features, split and metrics as the baselines in train_baselines.py.

Usage: python src/train_sequence.py <feature_dir> <results_dir>
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import filter_games, load_games, split_indices, to_rows
from train_baselines import by_minute, metrics

GRU_CONFIG = {
    "cell": "GRU",
    "hidden_size": 64,
    "num_layers": 2,
    "dropout_between_layers": 0.1,
    "head": "Linear(64 -> 1) applied at every minute",
    "optimizer": "Adam",
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size_games": 64,
    "gradient_clip_norm": 1.0,
    "max_epochs": 50,
    "early_stopping_patience": 5,
    "early_stopping_metric": "validation log loss (per row)",
    "loss": "binary cross-entropy averaged over every valid minute in the batch",
    "seeds": [0, 1, 2],
}


def game_sequences(seqs, scaler, game_idx):
    """Per-game scaled feature sequences for minutes 1..len-2, plus the minute column.

    Row order matches data.to_rows, so predictions line up with its labels.
    """
    out = []
    for g in game_idx:
        s = seqs[g]
        t = np.arange(1, len(s) - 1)
        x = np.column_stack([s[t], t]).astype(np.float32)
        out.append(scaler.transform(x).astype(np.float32))
    return out


class GRUModel(nn.Module):
    def __init__(self, n_in, cfg):
        super().__init__()
        self.gru = nn.GRU(n_in, cfg["hidden_size"], num_layers=cfg["num_layers"],
                          dropout=cfg["dropout_between_layers"], batch_first=True)
        self.head = nn.Linear(cfg["hidden_size"], 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.head(out).squeeze(-1)  # (batch, time) logits


def make_batch(xs, ys, idx, device):
    lengths = torch.tensor([len(xs[i]) for i in idx])
    T = int(lengths.max())
    X = torch.zeros(len(idx), T, xs[idx[0]].shape[1])
    Y = torch.zeros(len(idx), T)
    for j, i in enumerate(idx):
        X[j, :len(xs[i])] = torch.from_numpy(xs[i])
        Y[j, :len(xs[i])] = float(ys[i])
    mask = torch.arange(T)[None, :] < lengths[:, None]
    return X.to(device), Y.to(device), mask.to(device), lengths


def predict(model, xs, device, batch=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            idx = list(range(i, min(i + batch, len(xs))))
            X, _, mask, lengths = make_batch(xs, np.zeros(len(xs)), idx, device)
            p = torch.sigmoid(model(X, lengths))
            for j, n in enumerate(lengths.tolist()):
                preds.append(p[j, :n].cpu().numpy())
    return np.concatenate(preds)


def train_gru(xtr, ytr, xva, yva_rows, seed, device):
    cfg = GRU_CONFIG
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GRUModel(xtr[0].shape[1], cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(cfg["max_epochs"]):
        model.train()
        order = rng.permutation(len(xtr))
        for i in range(0, len(order), cfg["batch_size_games"]):
            idx = order[i:i + cfg["batch_size_games"]].tolist()
            X, Y, mask, lengths = make_batch(xtr, ytr, idx, device)
            opt.zero_grad()
            loss = (loss_fn(model(X, lengths), Y) * mask).sum() / mask.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
            opt.step()
        pva = predict(model, xva, device)
        val_ll = log_loss(yva_rows, np.clip(pva, 1e-7, 1 - 1e-7))
        history.append(val_ll)
        print(f"  seed {seed} epoch {epoch + 1}: val log loss {val_ll:.4f}", flush=True)
        if val_ll < best - 1e-5:
            best, bad = val_ll, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"epochs_run": len(history), "best_epoch": int(np.argmin(history)) + 1,
                   "best_val_log_loss": float(best),
                   "n_parameters": sum(p.numel() for p in model.parameters())}


def main():
    feature_dir, results_dir = Path(sys.argv[1]), Path(sys.argv[2])
    results_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, torch.get_num_threads()))

    seqs, labels, ids, names = load_games(feature_dir)
    seqs, labels, ids = filter_games(seqs, labels, ids)
    tr, va, te = split_indices(len(seqs))
    Xtr_rows, _, _, _ = to_rows(seqs, labels, tr)
    _, yva, _, _ = to_rows(seqs, labels, va)
    _, yte, mte, gte = to_rows(seqs, labels, te)
    scaler = StandardScaler().fit(Xtr_rows)  # identical to the baselines' scaler

    xtr = game_sequences(seqs, scaler, tr)
    xva = game_sequences(seqs, scaler, va)
    xte = game_sequences(seqs, scaler, te)
    ytr = labels[tr].astype(np.float32)

    runs = []
    for seed in GRU_CONFIG["seeds"]:
        t0 = time.time()
        model, info = train_gru(xtr, ytr, xva, yva, seed, device)
        p = predict(model, xte, device)
        assert len(p) == len(yte)
        info["seconds"] = time.time() - t0
        runs.append({"seed": seed, "overall": metrics(yte, p),
                     "by_minute": by_minute(yte, p, mte), "training": info,
                     "test_pred": p})
        print(f"gru seed {seed}: {runs[-1]['overall']}  {info}", flush=True)

    keys = ["log_loss", "auc", "accuracy", "brier"]

    def agg(vals):
        return {k: float(np.mean([v[k] for v in vals])) for k in keys} | \
               {k + "_sd": float(np.std([v[k] for v in vals], ddof=1)) for k in keys} | \
               {"n_rows": vals[0]["n_rows"]}

    results = {
        "overall": agg([r["overall"] for r in runs]),
        "by_minute": {m: agg([r["by_minute"][m] for r in runs]) for m in runs[0]["by_minute"]},
        "seed_runs": [{k: v for k, v in r.items() if k != "test_pred"} for r in runs],
        "config": GRU_CONFIG,
        "environment": {
            "device": device, "python": platform.python_version(), "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    (results_dir / "sequence_results.json").write_text(json.dumps(results, indent=2))
    # Mean test predictions across seeds, for paired comparison with the MLP
    np.savez_compressed(results_dir / "gru_test_predictions.npz",
                        p=np.mean([r["test_pred"] for r in runs], axis=0),
                        y=yte, minute=mte, game=gte)
    print(json.dumps(results["overall"], indent=2))


if __name__ == "__main__":
    main()
