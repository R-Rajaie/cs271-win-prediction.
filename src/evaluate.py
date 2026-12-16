"""Score every model on the same test rows; bootstrap the MLP vs GRU gap.

Metrics: log loss (main), Brier, ROC AUC, accuracy, ECE. Reported pooled over
all test rows, at minutes 5/10/15/20/25, on the fixed cohort of test matches
lasting past minute 25, and by tier group. The bootstrap resamples test
MATCHES (1,000 draws) and recomputes the pooled log-loss difference.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

MODELS = ["lr_gold", "lr_all", "mlp", "gru"]
NAMES = {"lr_gold": "LR (gold + minute)", "lr_all": "LR (all features)", "mlp": "MLP", "gru": "GRU"}
MINUTES = [5, 10, 15, 20, 25]
B = 1000
EPS = 1e-7

d = np.load("results/test_predictions.npz", allow_pickle=True)
y, minute, mid, tier = d["y"].astype(float), d["minute"], d["match_id"], d["tier"]


def ll_rows(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, yy, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[b == k].mean() - yy[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())


def metrics(sel):
    out = {"n_rows": int(sel.sum()), "n_matches": int(len(np.unique(mid[sel])))}
    for m in MODELS:
        p = d[m][sel]
        yy = y[sel]
        out[m] = {"log_loss": float(ll_rows(d[m])[sel].mean()), "brier": float(((p - yy) ** 2).mean()),
                  "auc": float(roc_auc_score(yy, p)), "accuracy": float(((p > 0.5) == yy).mean()),
                  "ece": float(ece(p, yy))}
    return out


res = {"overall": metrics(np.ones_like(y, bool))}
res["by_minute"] = {t: metrics(minute == t) for t in MINUTES}
long_ids = np.unique(mid[minute == 25])
cohort = np.isin(mid, long_ids)
res["past25_cohort_by_minute"] = {t: metrics(cohort & (minute == t)) for t in MINUTES}
res["by_tier"] = {g: metrics(tier == g) for g in ["low", "mid", "high", "elite"]}
res["seed_spread"] = {
    m: [float(ll_rows(d[f"{m}_seed{s}"]).mean()) for s in range(3)] for m in ("mlp", "gru")}

# Bootstrap over matches: per-match sums let each draw be a weighted sum.
uniq, inv = np.unique(mid, return_inverse=True)
rng = np.random.default_rng(271)
W = rng.multinomial(len(uniq), np.ones(len(uniq)) / len(uniq), size=B)  # B x matches


def boot(a, b, sel):
    diff = ll_rows(d[a]) - ll_rows(d[b])
    s = np.bincount(inv[sel], weights=diff[sel], minlength=len(uniq))
    n = np.bincount(inv[sel], minlength=len(uniq))
    est = s.sum() / n.sum()
    draws = (W @ s) / np.maximum(W @ n, 1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"diff": float(est), "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}


all_rows = np.ones_like(y, bool)
res["bootstrap"] = {
    "mlp_minus_gru": {"overall": boot("mlp", "gru", all_rows),
                       **{f"minute_{t}": boot("mlp", "gru", minute == t) for t in MINUTES},
                       **{f"cohort_minute_{t}": boot("mlp", "gru", cohort & (minute == t)) for t in MINUTES},
                       **{f"tier_{g}": boot("mlp", "gru", tier == g) for g in ["low", "mid", "high", "elite"]}},
    "lr_all_minus_gru": {"overall": boot("lr_all", "gru", all_rows)},
    "lr_all_minus_mlp": {"overall": boot("lr_all", "mlp", all_rows)},
}
res["per_minute_curve"] = {m: [float(ll_rows(d[m])[minute == t].mean()) for t in range(1, 26)] for m in MODELS}
res["per_minute_n"] = [int((minute == t).sum()) for t in range(1, 26)]
json.dump(res, open("results/results.json", "w"), indent=2)

# Short readable summary
o = res["overall"]
print(f"test rows {o['n_rows']}, matches {o['n_matches']}")
for m in MODELS:
    r = o[m]
    print(f"{NAMES[m]:20s} logloss {r['log_loss']:.4f} brier {r['brier']:.4f} auc {r['auc']:.4f} acc {r['accuracy']:.4f} ece {r['ece']:.4f}")
for k, v in res["bootstrap"]["mlp_minus_gru"].items():
    print(f"MLP-GRU {k:18s} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {'*' if v['excludes_zero'] else ''}")
for k in ("lr_all_minus_gru", "lr_all_minus_mlp"):
    v = res["bootstrap"][k]["overall"]
    print(f"{k} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
print("seed spread", res["seed_spread"])
