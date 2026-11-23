"""Build per-minute, blue-minus-red team state features from Match-V5 timelines.

For each game, row t holds the cumulative state at the end of minute t
(frame t of the timeline). Every feature is blue team (100) minus red team (200).
Label: 1 if blue won.

Usage: python extract_features.py <timeline_dir> <id_list.txt> <start> <stop> <out.npz>
"""
import json
import sys
from pathlib import Path

import numpy as np

FEATURES = [
    "gold", "xp", "cs", "level", "dmg_to_champs",
    "kills", "towers", "plates", "inhibitors",
    "dragons", "grubs", "heralds", "barons", "elders",
]
FIDX = {f: i for i, f in enumerate(FEATURES)}
MONSTER = {"DRAGON": "dragons", "HORDE": "grubs", "RIFTHERALD": "heralds",
           "BARON_NASHOR": "barons", "ELDER_DRAGON": "elders"}


def sign(team_id):
    return 1.0 if team_id == 100 else -1.0


def game_features(tl):
    info = tl["info"]
    frames = info["frames"]
    winner = None
    cum = np.zeros(len(FEATURES), dtype=np.float32)  # cumulative event counts
    rows = []
    for fr in frames:
        for e in fr["events"]:
            t = e["type"]
            if t == "CHAMPION_KILL":
                k = e.get("killerId", 0)
                if 1 <= k <= 10:
                    cum[FIDX["kills"]] += 1 if k <= 5 else -1
                else:  # execute: credit the victim's opponent
                    v = e.get("victimId", 0)
                    if 1 <= v <= 10:
                        cum[FIDX["kills"]] += -1 if v <= 5 else 1
            elif t == "BUILDING_KILL":
                # teamId is the team that LOST the building
                s = -sign(e.get("teamId"))
                if e.get("buildingType") == "TOWER_BUILDING":
                    cum[FIDX["towers"]] += s
                elif e.get("buildingType") == "INHIBITOR_BUILDING":
                    cum[FIDX["inhibitors"]] += s
            elif t == "TURRET_PLATE_DESTROYED":
                cum[FIDX["plates"]] += -sign(e.get("teamId"))
            elif t == "ELITE_MONSTER_KILL":
                m = MONSTER.get(e.get("monsterType"))
                if m and e.get("killerTeamId") in (100, 200):
                    cum[FIDX[m]] += sign(e["killerTeamId"])
            elif t == "GAME_END":
                winner = e.get("winningTeam")
        row = cum.copy()
        for pid_s, pf in fr["participantFrames"].items():
            s = 1.0 if int(pid_s) <= 5 else -1.0
            row[FIDX["gold"]] += s * pf["totalGold"]
            row[FIDX["xp"]] += s * pf["xp"]
            row[FIDX["cs"]] += s * (pf["minionsKilled"] + pf["jungleMinionsKilled"])
            row[FIDX["level"]] += s * pf["level"]
            row[FIDX["dmg_to_champs"]] += s * pf["damageStats"]["totalDamageDoneToChampions"]
        rows.append(row)
    if winner not in (100, 200):
        return None, None
    return np.stack(rows), int(winner == 100)


def main():
    tl_dir, id_list, start, stop, out = sys.argv[1:6]
    ids = Path(id_list).read_text().split()[int(start):int(stop)]
    seqs, labels, kept = [], [], []
    for fname in ids:
        try:
            tl = json.loads((Path(tl_dir) / fname).read_text(encoding="utf-8"))
            X, y = game_features(tl)
        except Exception as exc:  # corrupt or partial file
            print(f"skip {fname}: {exc}", file=sys.stderr)
            continue
        if X is None:
            continue
        seqs.append(X)
        labels.append(y)
        kept.append(fname.removesuffix(".json"))
    lengths = np.array([len(s) for s in seqs], dtype=np.int32)
    np.savez_compressed(out, X=np.concatenate(seqs) if seqs else np.zeros((0, len(FEATURES))),
                        lengths=lengths, y=np.array(labels, dtype=np.int8),
                        match_id=np.array(kept), features=np.array(FEATURES))
    print(f"{out}: {len(kept)} games")


if __name__ == "__main__":
    main()
