"""Paired comparison of the GRU (history) and MLP (current state) on the same test rows.

Both models are scored on identical (game, minute) rows, so the difference in
log loss and AUC can be compared directly. Uncertainty comes from a game-level
bootstrap: test games are resampled with replacement (all minutes of a game
stay together), and the difference is recomputed on each resample.

Usage: python src/compare.py <results_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

N_BOOT = 1000
SEED = 0
MINUTES = [5, 10, 15, 20, 25, 30]


def row_ll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    rd = Path(sys.argv[1])
    g = np.load(rd / "gru_test_predictions.npz")
    m = np.load(rd / "mlp_test_predictions.npz")
    y, minute, game = g["y"], g["minute"], g["game"]
    assert np.array_equal(y, m["y"]) and np.array_equal(minute, m["minute"])
    pg, pm = g["p"], m["p"]

    # Per-game sums let the bootstrap resample games cheaply
    games, inv = np.unique(game, return_inverse=True)
    d_ll = row_ll(y, pm) - row_ll(y, pg)  # positive = GRU better
    game_dll = np.bincount(inv, weights=d_ll)
    game_n = np.bincount(inv)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(games))]

    rng = np.random.default_rng(SEED)
    boot_ll, boot_auc = [], []
    for _ in range(N_BOOT):
        s = rng.integers(0, len(games), len(games))
        boot_ll.append(game_dll[s].sum() / game_n[s].sum())
        idx = np.concatenate([rows_of[k] for k in s])
        boot_auc.append(roc_auc_score(y[idx], pg[idx]) - roc_auc_score(y[idx], pm[idx]))

    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    out = {
        "note": "Differences are MLP minus GRU for log loss and GRU minus MLP for AUC; positive = GRU better. "
                "Predictions are each model's mean over 3 seeds. 95% CIs from a "
                f"{N_BOOT}-sample bootstrap over test games.",
        "overall": {
            "log_loss_improvement": float(d_ll.mean()),
            "log_loss_improvement_ci95": ci(boot_ll),
            "auc_improvement": float(roc_auc_score(y, pg) - roc_auc_score(y, pm)),
            "auc_improvement_ci95": ci(boot_auc),
            "share_of_bootstrap_samples_gru_better_log_loss": float(np.mean(np.array(boot_ll) > 0)),
        },
        "by_minute": {},
    }
    for t in MINUTES:
        mask = minute == t
        gi = inv[mask]
        dl = d_ll[mask]
        bl = []
        for _ in range(N_BOOT):
            s = rng.integers(0, mask.sum(), mask.sum())  # one row per game at a fixed minute
            bl.append(dl[s].mean())
        out["by_minute"][t] = {
            "n_games": int(len(np.unique(gi))),
            "log_loss_improvement": float(dl.mean()),
            "log_loss_improvement_ci95": ci(bl),
            "auc_gru": float(roc_auc_score(y[mask], pg[mask])),
            "auc_mlp": float(roc_auc_score(y[mask], pm[mask])),
        }
    (rd / "comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
