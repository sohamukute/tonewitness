"""Spectrograms for the search for a better front end: learning half of SD-RR only. For each recording its own, and that of the 14 s of its song it was made from (2 s early).
usage: python3 tests/v9_cache.py FROM TO     recordings FROM to TO (one per song first), to data/v9_dev/spec.pkl, dB in half steps below the loudest. What is there is not made again."""
import json, pickle, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v8_learn as L
from sdrr8 import stored

FILE = sdrr.HERE / "data/v9_dev/spec.pkl"
small = lambda S: np.clip((S.max() - S) * 2, 0, 255).round().astype(np.uint8)          # 0 is the loudest, 2 steps a dB
order = lambda rows: sorted(rows, key=lambda r: (r["query_id"].split("-q")[1], r["query_id"]))

if __name__ == "__main__":
    have, t0 = set(stored(FILE, trim=True)), time.time(); at = json.loads((L.DATA / "places.json").read_text()); rows = order([r for r in sdrr.manifest() if r["reference_id"] in L.DEV])[int(sys.argv[1]):int(sys.argv[2])]
    with open(FILE, "ab") as f:
        for r in rows:
            n = r["query_id"]
            if n in have: continue
            x, y, a = v8.decode(sdrr.HOME / r["query_path"]), v8.decode(sdrr.HOME / r["reference_path"]), at[n]; i = int(round((a - 2) * v8.SR)); y = np.pad(y, (max(-i, 0), 0))[max(i, 0):][:14 * v8.SR]; y = np.pad(y, (0, 14 * v8.SR - len(y)))
            pickle.dump((n, (r["reference_id"], small(v8.spectrum(x)), small(v8.spectrum(y)))), f, protocol=5); f.flush()
    print(len(rows), "recordings", f"{time.time() - t0:.0f} s, {FILE.stat().st_size / 1e6:.0f} MB")
