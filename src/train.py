"""Train the snapshot baselines and the GRU; save test predictions.

Snapshot models see one minute (features + minute). The GRU reads minutes
1..t and predicts after each one, so every GRU prediction lines up with a
snapshot row. Neural models: Adam, BCE, early stopping on validation log loss
(patience 5), three seeds each.
"""
import json, sys, time
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
sys.path.insert(0, "src")
from data import load, sequences, INPUTS

torch.set_num_threads(2)
SEEDS = [0, 1, 2]
PATIENCE, MAX_EPOCHS, LR = 5, 200, 1e-3

df, m, X = load()
y = df["blue_win"].to_numpy(np.float32)
idx = {s: np.flatnonzero(df["split"].to_numpy() == s) for s in ("train", "val", "test")}
preds = {}
log = {}

# Logistic regressions
gi = [INPUTS.index("gold"), INPUTS.index("minute")]
for name, cols in [("lr_gold", gi), ("lr_all", list(range(len(INPUTS))))]:
    clf = LogisticRegression(max_iter=2000).fit(X[idx["train"]][:, cols], y[idx["train"]])
    preds[name] = clf.predict_proba(X[idx["test"]][:, cols])[:, 1]
    log[name] = {"val_logloss": log_loss(y[idx["val"]], clf.predict_proba(X[idx["val"]][:, cols])[:, 1])}
    print(name, log[name])


def bce(p, t):
    return nn.functional.binary_cross_entropy_with_logits(p, t, reduction="none")


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GRU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gru = nn.GRU(d, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.gru(x)[0]).squeeze(-1)


def fit(model, batches, evaluate, seed):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb, mb in batches():
            opt.zero_grad()
            loss = (bce(model(xb), yb) * mb).sum() / mb.sum()
            loss.backward()
            opt.step()
        v = evaluate(model)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return best, ep


# MLP on single rows
Xt = {s: torch.from_numpy(X[idx[s]]) for s in idx}
yt = {s: torch.from_numpy(y[idx[s]]) for s in idx}
mlp_preds = []
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLP(X.shape[1])
    def batches():
        perm = torch.randperm(len(Xt["train"]))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            yield Xt["train"][b], yt["train"][b], torch.ones(len(b))
    def evaluate(mo):
        mo.eval()
        with torch.no_grad():
            return bce(mo(Xt["val"]), yt["val"]).mean().item()
    t0 = time.time()
    best, ep = fit(model, batches, evaluate, seed)
    model.eval()
    with torch.no_grad():
        mlp_preds.append(torch.sigmoid(model(Xt["test"])).numpy())
    log[f"mlp_seed{seed}"] = {"val_logloss": best, "epochs": ep, "seconds": round(time.time() - t0)}
    print("mlp", seed, log[f"mlp_seed{seed}"])
preds["mlp"] = np.mean(mlp_preds, 0)
for s, p in zip(SEEDS, mlp_preds):
    preds[f"mlp_seed{s}"] = p

# GRU on padded sequences
seq = {s: sequences(df, X, s) for s in idx}
T = {s: tuple(torch.from_numpy(a) for a in seq[s][:3]) for s in idx}
gru_preds = []
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = GRU(X.shape[1])
    xs, ms, ys = T["train"]
    def batches():
        perm = torch.randperm(len(xs))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            yield xs[b], ys[b, None].expand(-1, xs.shape[1]), ms[b].float()
    def evaluate(mo):
        mo.eval()
        xv, mv, yv = T["val"]
        with torch.no_grad():
            l = bce(mo(xv), yv[:, None].expand(-1, xv.shape[1]))
        return (l * mv).sum().item() / mv.sum().item()
    t0 = time.time()
    best, ep = fit(model, batches, evaluate, seed)
    model.eval()
    xte, mte, _ = T["test"]
    with torch.no_grad():
        p = torch.sigmoid(model(xte)).numpy()
    rows = seq["test"][3]
    out = np.full(len(df), np.nan, np.float32)
    out[rows[mte.numpy()]] = p[mte.numpy()]
    gru_preds.append(out[idx["test"]])
    log[f"gru_seed{seed}"] = {"val_logloss": best, "epochs": ep, "seconds": round(time.time() - t0)}
    print("gru", seed, log[f"gru_seed{seed}"])
assert not np.isnan(np.stack(gru_preds)).any()
preds["gru"] = np.mean(gru_preds, 0)
for s, p in zip(SEEDS, gru_preds):
    preds[f"gru_seed{s}"] = p

test = df.iloc[idx["test"]][["match_id", "minute", "blue_win", "tier", "region"]].reset_index(drop=True)
np.savez_compressed("results/test_predictions.npz", match_id=test.match_id.to_numpy(), minute=test.minute.to_numpy(),
                    y=test.blue_win.to_numpy(), tier=test.tier.to_numpy(), **preds)
json.dump(log, open("results/training_log.json", "w"), indent=2)
