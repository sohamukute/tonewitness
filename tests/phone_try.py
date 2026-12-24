"""Which change to the QUERY side brings back votes on the real recording? The index stays as it is.
Tuning data: these 40 clips are used up by this script.
usage: python3 tests/phone_try.py FILE"""
import json, multiprocessing as mp, pickle, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "versions"))
import phone as P, retrace as R, scale

key = json.loads(P.KEY.read_text()); own = {k["clip"] for k in key}
SMALL = P.HERE / "data/phone/dev_index.pkl"


def small():
    """The 40 played tracks and 960 others, as stored for F7."""
    if not SMALL.exists():
        rows, rest = [], []
        for s in sorted((P.HERE / "data/scale").glob("*.pkl")):
            part = pickle.loads(s.read_bytes()); rows += [r for r in part if r["clip"] in own]; rest += [r for r in part if r["clip"] not in own][:64]
        SMALL.write_bytes(pickle.dumps(rows + rest[:960]))
    idx = scale.Shard(cap=R.CAP)
    for r in pickle.loads(SMALL.read_bytes()):
        idx.add(r["clip"], r["keys"], r["dur"], r["peaks"])
    return idx.build()


def setup(per_s, fan, low, quota):
    global FAN; FAN = fan
    return per_s, low, quota


def pick(S, per_s, low, quota):
    """peaks() of retrace.py, from bin `low` up; quota splits the budget evenly over the octaves."""
    S = S[low:] if low else S
    if not quota:
        t, k, g = R.peaks(S, per_s); return t, k + low, g
    t, k, g = R.peaks(S, 10 ** 6)
    prom = S - R.uniform_filter(S, size=(2 * R.PEAK_BINS + 1, 4 * R.PEAK_FRAMES + 1))
    p = prom[np.clip(np.rint(k).astype(int), 0, len(S) - 1), np.clip((t * R.FPS - 0.5).round().astype(int), 0, S.shape[1] - 1)]
    bands = int(np.ceil(len(S) / 36)); cell = t.astype(int) * bands + (k // 36).astype(int)
    o = np.lexsort((-p, cell)); c = cell[o]; keep = np.sort(o[np.arange(len(c)) - np.searchsorted(c, c) < max(round(per_s / bands), 1)])
    return t[keep], k[keep] + low, g[keep]


def job(a):
    i, conf = a
    per_s, low, quota = setup(*conf); p = pick(SPEC[i], per_s, low, quota)
    tq, sq, hit = R._hits(IDX, p, 10.0, fan=FAN)
    mine = IDX.track[hit[1]] == IDX.names.index(key[i]["clip"])
    o = R._vote(IDX, tuple(v[mine] for v in hit), tq, 1); w = R._vote(IDX, tuple(v[~mine] for v in hit), tq, 5)
    return (o[0]["score"] if o else 0), (w[0]["score"] if w else 0), len(tq)


def line(name, r, t):
    o, w, n = np.array(r).T
    print(f"{name:<44} first {(o > w).sum():>2}  over every wrong {(o > w.max()).sum():>2}  own median {np.median(o):>5.1f}  wrong median {np.median(w):>4.1f} max {w.max():>3}  own/wrong {np.exp(np.mean(np.log(np.maximum(o, 1) / w))):.2f}  keys {np.median(n):>6.0f}  {t:.0f} s", flush=True)


if __name__ == "__main__":
    x = R.decode(sys.argv[1]).astype(float); at = P.find(x, key)
    SPEC = [R.cqt(x[int(t * R.SR):int((t + P.CLIP) * R.SR)]) for t in at]; IDX = small()
    HZ = {f: int(round(36 * np.log2(f / 110))) for f in (160, 220, 310, 440)}
    tries = [("v3 as it is", (25, 5, 0, 0))] + [(f"from {f} Hz up", (25, 5, HZ[f], 0)) for f in HZ] + [("same budget in each octave", (25, 5, 0, 1))]
    tries += [("50 peaks a second", (50, 5, 0, 0)), ("50 peaks, 10 partners", (50, 10, 0, 0)), ("25 peaks, 10 partners", (25, 10, 0, 0)), ("50 peaks, 10 partners, from 310 Hz", (50, 10, HZ[310], 0)), ("40 peaks, 8 partners, from 310 Hz", (40, 8, HZ[310], 0)), ("50 peaks, 10 partners, octave budget", (50, 10, 0, 1))]
    with mp.get_context("fork").Pool(8) as pool:
        for name, conf in tries:
            t0 = time.time(); line(name, pool.map(job, [(i, conf) for i in range(len(key))], chunksize=1), time.time() - t0)
