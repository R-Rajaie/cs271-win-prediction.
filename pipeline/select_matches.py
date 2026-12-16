"""Apply the data-acquisition filters to the match index.

Order and counts follow the Data Acquisition section:
  1. keep patches 16.17 and 16.18
  2. keep NA1, EUW1, KR with a timeline, a winner and 10 players in queue 420
  3. each match is stored once; its tier group is the most common tier group
     among the seed players in it (ties go to the lower tier)
  4. drop remakes (gameEndedInEarlySurrender)
Writes data/interim/matches.csv (no account IDs).
"""
import collections, csv, json

ORDER = ["low", "mid", "high", "elite"]
REGION = {"NA1": "NA", "EUW1": "EUW", "KR": "KR"}

def patch(v):
    return ".".join((v or "").split(".")[:2])

def tier(b):
    c = collections.Counter(b)
    return max(b, key=lambda x: (c[x], -ORDER.index(x)))

rows = [json.loads(l) for l in open("data/interim/match_index.jsonl")]
print("raw", len(rows))
rows = [r for r in rows if patch(r.get("version")) in ("16.17", "16.18")]
print("after patch filter", len(rows))
rows = [r for r in rows if r.get("platform") in REGION and r["has_timeline"] and r.get("blue_win") is not None
        and r.get("n_participants") == 10 and r.get("queue") == 420]
print("after region/missing filter", len(rows))
rows = [r for r in rows if not r["remake"]]
print("after remake filter", len(rows))
with open("data/interim/matches.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["match_id", "region", "patch", "tier", "duration_s", "surrender", "blue_win"])
    for r in sorted(rows, key=lambda r: r["match_id"]):
        w.writerow([r["match_id"], REGION[r["platform"]], patch(r["version"]), tier(r["seed_buckets"]),
                    r["duration"], int(r["surrender"]), int(r["blue_win"])])
