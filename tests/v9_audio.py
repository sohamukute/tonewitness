"""Audio for the phase experiments: learning half of SD-RR only. For each recording its own 10 s, and 14 s of its song starting 2 s before the true place, 32 kHz, 16 bit.
usage: python3 tests/v9_audio.py N     the recordings v8 missed first, then one per song, up to N, to data/v9_dev/audio.pkl. What is there is not made again."""
import json, pickle, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v8_learn as L
from sdrr8 import stored
from v9_cache import order
from v8_try import TWINS

FILE = sdrr.HERE / "data/v9_dev/audio.pkl"
i16 = lambda x: np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)

def missed():
    """Learning recordings whose own song v8 did not put first."""
    rows = pickle.loads((sdrr.HERE / "results/v8_try_same.pkl").read_bytes()); return [r["n"] for r in rows if not r["found"] or r["found"][0][0] not in (r["clip"], TWINS.get(r["clip"]))]

if __name__ == "__main__":
    have, t0, bad = set(stored(FILE, trim=True)), time.time(), set(missed()); at = json.loads((L.DATA / "places.json").read_text())
    rows = sorted(order([r for r in sdrr.manifest() if r["reference_id"] in L.DEV]), key=lambda r: r["query_id"] not in bad)[:int(sys.argv[1])]
    with open(FILE, "ab") as f:
        for r in rows:
            n = r["query_id"]
            if n in have: continue
            x, y = v8.decode(sdrr.HOME / r["query_path"]), v8.decode(sdrr.HOME / r["reference_path"]); i = int(round((at[n] - 2) * v8.SR)); y = np.pad(y, (max(-i, 0), 0))[max(i, 0):][:14 * v8.SR]
            pickle.dump((n, (r["reference_id"], i16(x), i16(np.pad(y, (0, 14 * v8.SR - len(y)))))), f, protocol=5); f.flush()
    print(len(rows), "recordings", f"{time.time() - t0:.0f} s, {FILE.stat().st_size / 1e6:.0f} MB")
