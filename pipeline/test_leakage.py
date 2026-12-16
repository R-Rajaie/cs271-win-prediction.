"""Leak test: a state at minute t must not depend on anything after t.

For a random sample of matches and minutes, rebuild the timeline with every
frame after t and every event after t * 60000 ms removed, and check that the
features come out identical. Also checks that the frame used for minute t was
recorded before minute t + 1.
"""
import copy, csv, json, os, random, sys
sys.path.insert(0, os.path.dirname(__file__))
from features import state_at

RAW = os.path.join(os.path.expanduser(os.environ.get("LOL_RAW", "../lol-scraper/data/raw")), "timelines")
random.seed(0)
ids = [r["match_id"] for r in csv.DictReader(open("data/interim/matches.csv"))]
checked = 0
for mid in random.sample(ids, int(os.environ.get("N", "100"))):
    tl = json.load(open(f"{RAW}/{mid}.json"))
    frames = tl["info"]["frames"]
    end = frames[-1]["timestamp"]
    for t in range(1, 26):
        if t >= len(frames) or t * 60000 >= end:
            break
        assert frames[t]["timestamp"] < (t + 1) * 60000, (mid, t)
        cut = copy.deepcopy(tl)
        cut["info"]["frames"] = cut["info"]["frames"][: t + 1]
        for fr in cut["info"]["frames"]:
            fr["events"] = [e for e in fr["events"] if e["timestamp"] <= t * 60000]
        assert state_at(cut, t) == state_at(tl, t), (mid, t)
        checked += 1
print(f"leak test passed on {checked} match-minutes")
