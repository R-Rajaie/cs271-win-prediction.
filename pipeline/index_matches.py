"""Pass 1: index every raw match summary (resumable, time-limited).

Reads lol-scraper/data/raw/matches/*.json and writes one JSON line per match to
data/interim/match_index.jsonl with only what the filters need. No account IDs
or names are written: seed players are reduced to their tier-group labels.
"""
import json, os, sys, time

RAW = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LOL_RAW", "../lol-scraper/data/raw"))
OUT = "data/interim/match_index.jsonl"
BUDGET = float(os.environ.get("BUDGET_S", "150"))

def main():
    t0 = time.time()
    buckets = json.load(open(os.path.join(RAW, "rank_meta", "puuid_buckets.json")))
    timelines = set(os.listdir(os.path.join(RAW, "timelines")))
    files = sorted(os.listdir(os.path.join(RAW, "matches")))
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                done.add(json.loads(line)["file"])
    todo = [f for f in files if f not in done]
    n = 0
    with open(OUT, "a") as out:
        for fn in todo:
            if time.time() - t0 > BUDGET:
                break
            rec = {"file": fn, "match_id": fn[:-5], "has_timeline": fn in timelines}
            try:
                m = json.load(open(os.path.join(RAW, "matches", fn)))
                info = m["info"]
                parts = info.get("participants") or []
                teams = {t["teamId"]: t.get("win") for t in info.get("teams") or []}
                rec.update(
                    platform=info.get("platformId"),
                    version=info.get("gameVersion"),
                    queue=info.get("queueId"),
                    duration=info.get("gameDuration"),
                    end_result=info.get("endOfGameResult"),
                    blue_win=teams.get(100),
                    n_participants=len(parts),
                    remake=any(p.get("gameEndedInEarlySurrender") for p in parts),
                    surrender=any(p.get("gameEndedInSurrender") for p in parts),
                    seed_buckets=[buckets[p["puuid"]] for p in parts if p.get("puuid") in buckets],
                )
            except Exception as e:
                rec["error"] = repr(e)[:200]
            out.write(json.dumps(rec) + "\n")
            n += 1
    print(f"indexed {n} this run, {len(done) + n}/{len(files)} total, {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
