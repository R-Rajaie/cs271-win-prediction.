"""Pass 3: combine the per-minute parts into data/processed/states.csv.gz."""
import csv, glob, gzip, os

parts = sorted(glob.glob("data/interim/states/part_*.csv"))
os.makedirs("data/processed", exist_ok=True)
n, header = 0, None
with gzip.open("data/processed/states.csv.gz", "wt", newline="") as out:
    w = csv.writer(out)
    for p in parts:
        r = csv.reader(open(p))
        h = next(r)
        if header is None:
            header = h
            w.writerow(h)
        assert h == header, p
        for row in r:
            w.writerow(row)
            n += 1
print(f"{n} rows from {len(parts)} parts")
