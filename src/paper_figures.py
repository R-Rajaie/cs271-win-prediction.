"""Column-width figures and LaTeX tables for the paper."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
OUT = "paper"
r = json.load(open("results/results.json")); g = json.load(open("results/gap_by_minute.json"))
d = np.load("results/test_predictions.npz", allow_pickle=True); y = d["y"].astype(float)
M = {"lr_gold": "LR (gold + minute)", "lr_all": "LR (all features)", "mlp": "MLP", "gru": "GRU"}
C = {"lr_gold": "#9aa0a6", "lr_all": "#3c4043", "mlp": "#1a73e8", "gru": "#e8710a"}
LS = {"lr_gold": ":", "lr_all": "--", "mlp": "-", "gru": "-"}
mins = np.arange(1, 26)

fig, ax = plt.subplots(figsize=(3.4, 2.3))
for m in M:
    ax.plot(mins, r["per_minute_curve"][m], LS[m], color=C[m], lw=1.4 if m in ("mlp", "gru") else 1, label=M[m])
ax.set_xlabel("Minute"); ax.set_ylabel("Test log loss"); ax.grid(alpha=0.25, lw=0.4); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_logloss.pdf")

fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.axhline(0, color="black", lw=0.6)
ax.fill_between(g["minute"], g["lo"], g["hi"], color=C["gru"], alpha=0.25, lw=0, label="95% bootstrap CI")
ax.plot(g["minute"], g["diff"], color=C["gru"], lw=1.4, label="MLP $-$ GRU log loss")
ax.set_xlabel("Minute"); ax.set_ylabel("Log-loss gap (>0: GRU better)"); ax.grid(alpha=0.25, lw=0.4); ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_gap.pdf")

fig, ax = plt.subplots(figsize=(3.2, 2.9))
ax.plot([0, 1], [0, 1], color="black", lw=0.6, ls="--")
for m in ("lr_all", "mlp", "gru"):
    p = d[m]; b = np.minimum((p * 10).astype(int), 9)
    ks = [k for k in range(10) if (b == k).sum() > 50]
    ax.plot([p[b == k].mean() for k in ks], [y[b == k].mean() for k in ks], LS[m], marker="o", ms=3, color=C[m], lw=1.2,
            label=f"{M[m]} (ECE {r['overall'][m]['ece']:.3f})")
ax.set_xlabel("Predicted blue win probability"); ax.set_ylabel("Observed blue win rate"); ax.legend(frameon=False, fontsize=7); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_calibration.pdf")

# Tables
o = r["overall"]
best = {k: min(o[m][k] for m in M) for k in ("log_loss", "brier", "ece")}
bestmax = {k: max(o[m][k] for m in M) for k in ("auc", "accuracy")}
def bf(v, cond, fmt): s = fmt.format(v); return f"\\textbf{{{s}}}" if cond else s
rows = []
for m in M:
    x = o[m]
    rows.append(f"{M[m]} & {bf(x['log_loss'], x['log_loss']==best['log_loss'], '{:.4f}')} & {bf(x['brier'], x['brier']==best['brier'], '{:.4f}')} & "
                f"{bf(x['auc'], x['auc']==bestmax['auc'], '{:.3f}')} & {bf(100*x['accuracy'], x['accuracy']==bestmax['accuracy'], '{:.1f}')} & {bf(x['ece'], x['ece']==best['ece'], '{:.3f}')} \\\\")
open(f"{OUT}/tab_overall.tex", "w").write("\n".join(rows))

rows = []
for t in ["5", "10", "15", "20", "25"]:
    x = r["by_minute"][t]; ll = [x[m]["log_loss"] for m in M]; mn = min(ll)
    rows.append(f"{t} & {x['n_matches']:,} & " + " & ".join(bf(v, v == mn, '{:.4f}') for v in ll) + " \\\\")
open(f"{OUT}/tab_minute.tex", "w").write("\n".join(rows))

rows = []
for t in ["5", "10", "15", "20", "25"]:
    x = r["past25_cohort_by_minute"][t]; ll = [x[m]["log_loss"] for m in M]; mn = min(ll)
    rows.append(f"{t} & " + " & ".join(bf(v, v == mn, '{:.4f}') for v in ll) + " \\\\")
open(f"{OUT}/tab_cohort.tex", "w").write("\n".join(rows))

B = r["bootstrap"]
def brow(label, v):
    star = "yes" if v["excludes_zero"] else "no"
    return f"{label} & ${v['diff']:+.4f}$ & $[{v['ci95'][0]:+.4f},\\ {v['ci95'][1]:+.4f}]$ & {star} \\\\"
rows = [brow("MLP $-$ GRU, all rows", B["mlp_minus_gru"]["overall"]),
        brow("LR (all) $-$ GRU, all rows", B["lr_all_minus_gru"]["overall"]),
        brow("LR (all) $-$ MLP, all rows", B["lr_all_minus_mlp"]["overall"]), "\\midrule"]
rows += [brow(f"MLP $-$ GRU, minute {t}", B["mlp_minus_gru"][f"minute_{t}"]) for t in (5, 10, 15, 20, 25)]
open(f"{OUT}/tab_boot.tex", "w").write("\n".join(rows))

rows = []
for gname in ["low", "mid", "high", "elite"]:
    x = r["by_tier"][gname]; v = B["mlp_minus_gru"][f"tier_{gname}"]
    rows.append(f"{gname.capitalize()} & {x['n_matches']} & {x['lr_all']['log_loss']:.4f} & {x['mlp']['log_loss']:.4f} & {x['gru']['log_loss']:.4f} & ${v['diff']:+.4f}$ $[{v['ci95'][0]:+.4f},\\ {v['ci95'][1]:+.4f}]$ \\\\")
open(f"{OUT}/tab_tier.tex", "w").write("\n".join(rows))
print(open(f"{OUT}/tab_overall.tex").read()); print(open(f"{OUT}/tab_boot.tex").read()); print(open(f"{OUT}/tab_tier.tex").read())
print(r['seed_spread'])
