"""Load extracted per-minute features and build train/val/test splits.

Splits are made by game, never by row, so no game's minutes appear in more
than one split.
"""
from pathlib import Path

import numpy as np

SEED = 42
SPLIT = (0.70, 0.15, 0.15)


def load_games(feature_dir):
    """Return a list of per-game arrays (minutes x features), labels, ids, feature names."""
    seqs, labels, ids, names = [], [], [], None
    for path in sorted(Path(feature_dir).glob("chunk_*.npz")):
        d = np.load(path)
        names = [str(f) for f in d["features"]]
        X, lengths = d["X"], d["lengths"]  # read each array once
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        for i in range(len(lengths)):
            seqs.append(X[offsets[i]:offsets[i + 1]])
        labels.extend(d["y"].tolist())
        ids.extend(d["match_id"].tolist())
    return seqs, np.array(labels), np.array(ids), names


def filter_games(seqs, labels, ids, min_minutes=10):
    """Drop remakes and very early surrenders (fewer than min_minutes full minutes)."""
    keep = [i for i, s in enumerate(seqs) if len(s) - 2 >= min_minutes]
    return [seqs[i] for i in keep], labels[keep], ids[keep]


def split_indices(n, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(SPLIT[0] * n)
    b = a + int(SPLIT[1] * n)
    return idx[:a], idx[a:b], idx[b:]


def to_rows(seqs, labels, game_idx):
    """Flatten games into (game, minute) rows.

    Uses frames 1 .. len-2: frame 0 is the empty start state and the last
    frame is the partial minute that ends with the nexus falling, which
    would leak the result. Minute is appended as a feature.
    """
    X, y, minute, game = [], [], [], []
    for g in game_idx:
        s = seqs[g]
        t = np.arange(1, len(s) - 1)
        X.append(np.column_stack([s[t], t]))
        y.append(np.full(len(t), labels[g]))
        minute.append(t)
        game.append(np.full(len(t), g))
    return (np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.float32),
            np.concatenate(minute), np.concatenate(game))
