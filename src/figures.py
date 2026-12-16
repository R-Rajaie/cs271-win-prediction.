"""Figures: log loss by minute, MLP-GRU gap by minute with bootstrap CIs,
and reliability diagrams on the test set."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("results/test_predictions.npz", allow_pickle=True)
r = json.load(open("results/results.json"))
y, minute, mid = d["y"].astype(float), d["minute"], d["match_id"]
MODELS = {"lr_gold": "LR (gold + minute)", "lr_all": "LR (all features)", "mlp": "MLP", "gru": "GRU"}
COL = {"lr_gold": "#9aa0a6", "lr_all": "#5f6368", "mlp": "#1a73e8", "gru": "#e8710a"}
mins = np.arange(1, 26)

def ll(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

fig, ax = plt.subplots(figsize=(7, 4))
for m, name in MODELS.items():
    ax.plot(mins, r["per_minute_curve"][m], label=name, color=COL[m], lw=2 if m in ("mlp", "gru") else 1.2)
ax.set_xlabel("Minute"); ax.set_ylabel("Test log loss (lower is better)")
ax.set_title("Log loss by minute, all test matches still running")
ax.legend(frameon=False); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("results/fig_logloss_by_minute.png", dpi=200)

uniq, inv = np.unique(mid, return_inverse=True)
rng = np.random.default_rng(271)
W = rng.multinomial(len(uniq), np.ones(len(uniq)) / len(uniq), size=1000)
diff = ll(d["mlp"]) - ll(d["gru"])
est, lo, hi = [], [], []
for t in mins:
    sel = minute == t
    s = np.bincount(inv[sel], weights=diff[sel], minlength=len(uniq)); n = np.bincount(inv[sel], minlength=len(uniq))
    draws = (W @ s) / np.maximum(W @ n, 1)
    est.append(s.sum() / n.sum()); a, b = np.percentile(draws, [2.5, 97.5]); lo.append(a); hi.append(b)
json.dump({"minute": mins.tolist(), "diff": est, "lo": lo, "hi": hi}, open("results/gap_by_minute.json", "w"), indent=2)
fig, ax = plt.subplots(figsize=(7, 4))
ax.axhline(0, color="black", lw=0.8)
ax.fill_between(mins, lo, hi, color=COL["gru"], alpha=0.2, label="95% bootstrap CI")
ax.plot(mins, est, color=COL["gru"], lw=2, label="MLP minus GRU log loss")
ax.set_xlabel("Minute"); ax.set_ylabel("Log loss gap (above 0: GRU better)")
ax.set_title("History's advantage by minute")
ax.legend(frameon=False); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("results/fig_gap_by_minute.png", dpi=200)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
for m in ("lr_all", "mlp", "gru"):
    p = d[m]; b = np.minimum((p * 10).astype(int), 9)
    xs = [p[b == k].mean() for k in range(10) if (b == k).sum() > 50]
    ys = [y[b == k].mean() for k in range(10) if (b == k).sum() > 50]
    ax.plot(xs, ys, marker="o", color=COL[m], label=f"{MODELS[m]} (ECE {r['overall'][m]['ece']:.3f})")
ax.set_xlabel("Predicted blue win probability"); ax.set_ylabel("Observed blue win rate")
ax.set_title("Calibration on the test set"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("results/fig_calibration.png", dpi=200)
print([f"{t}:{e:+.4f}[{a:+.4f},{b:+.4f}]" for t, e, a, b in zip(mins, est, lo, hi)])
