"""Pass 2: one row per minute (1 to 25) while each kept match is still running.

A minute t counts when the game was still being played at t * 60000 ms, i.e.
the timeline's final (game-end) frame comes after it. Resumable and
time-limited; writes data/interim/states/part_*.csv.
"""
import csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURES, state_at

RAW = os.path.join(os.path.expanduser(os.environ.get("LOL_RAW", "../lol-scraper/data/raw")), "timelines")
OUT = "data/interim/states"
BUDGET = float(os.environ.get("BUDGET_S", "150"))
MAX_MIN = 25

def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    matches = [r["match_id"] for r in csv.DictReader(open("data/interim/matches.csv"))]
    done = set()
    for p in glob.glob(f"{OUT}/done_*.txt"):
        done.update(open(p).read().split())
    todo = [m for m in matches if m not in done]
    part = len(glob.glob(f"{OUT}/part_*.csv"))
    n = 0
    with open(f"{OUT}/part_{part:03d}.csv", "w", newline="") as f, open(f"{OUT}/done_{part:03d}.txt", "w") as d:
        w = csv.writer(f)
        w.writerow(["match_id", "minute", "end_ms"] + FEATURES)
        for mid in todo:
            if time.time() - t0 > BUDGET:
                break
            tl = json.load(open(f"{RAW}/{mid}.json"))
            frames = tl["info"]["frames"]
            end_ms = frames[-1]["timestamp"]
            for t in range(1, MAX_MIN + 1):
                if t >= len(frames) or t * 60000 >= end_ms:
                    break
                w.writerow([mid, t, end_ms] + state_at(tl, t))
            d.write(mid + "\n")
            n += 1
    print(f"extracted {n} this run, {len(done) + n}/{len(matches)}, {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
