"""Load the per-minute states, attach match metadata, split by match, scale.

Split: stratified on the label, by match, 70/15/15 with a fixed seed, so every
minute of a match lands in the same set. Scaling is fit on training rows only.
"""
import gzip
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "gold", "xp", "level", "lane_cs", "jungle_cs",
    "kills", "first_blood",
    "towers", "inhibitors", "plates", "first_tower",
    "dragons", "elders", "grubs", "heralds", "barons", "atakhan", "soul",
    "wards_placed", "wards_killed",
]
INPUTS = FEATURES + ["minute"]
MAX_MIN = 25
SPLIT_SEED = 271


def load(states="data/processed/states.csv.gz", matches="data/interim/matches.csv"):
    s = pd.read_csv(states)
    m = pd.read_csv(matches, keep_default_na=False)  # region "NA" is not missing
    df = s.merge(m, on="match_id", validate="many_to_one")
    ids = m["match_id"].to_numpy()
    y = m["blue_win"].to_numpy()
    tr, rest = train_test_split(ids, test_size=0.30, stratify=y, random_state=SPLIT_SEED)
    y_rest = m.set_index("match_id").loc[rest, "blue_win"].to_numpy()
    va, te = train_test_split(rest, test_size=0.50, stratify=y_rest, random_state=SPLIT_SEED)
    split = {**{i: "train" for i in tr}, **{i: "val" for i in va}, **{i: "test" for i in te}}
    df["split"] = df["match_id"].map(split)
    m["split"] = m["match_id"].map(split)
    df = df.sort_values(["match_id", "minute"]).reset_index(drop=True)
    tr_rows = df["split"] == "train"
    mu = df.loc[tr_rows, INPUTS].mean()
    sd = df.loc[tr_rows, INPUTS].std().replace(0, 1)
    X = ((df[INPUTS] - mu) / sd).to_numpy(np.float32)
    return df, m, X


def sequences(df, X, split):
    """Pad each match to 25 minutes; mask marks real minutes."""
    sub = df.index[df["split"] == split].to_numpy()
    mids = df.loc[sub, "match_id"].to_numpy()
    uniq, start = np.unique(mids, return_index=True)
    order = np.argsort(start)
    uniq, start = uniq[order], start[order]
    n = len(uniq)
    seq = np.zeros((n, MAX_MIN, X.shape[1]), np.float32)
    mask = np.zeros((n, MAX_MIN), bool)
    row_idx = -np.ones((n, MAX_MIN), np.int64)
    ends = np.append(start[1:], len(sub))
    for k, (a, b) in enumerate(zip(start, ends)):
        rows = sub[a:b]
        L = len(rows)
        seq[k, :L] = X[rows]
        mask[k, :L] = True
        row_idx[k, :L] = rows
    y = df.loc[sub[start], "blue_win"].to_numpy(np.float32)
    return seq, mask, y, row_idx
