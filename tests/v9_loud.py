"""Why does a crowd on top of real recordings (F24) cost so much more than in the simulated pub (F20)? Looked at after the test, a description and no test. For every question of F24: the evidence at the
right place, which v9 itself is never told, the rank that the index gave this place, and the quick look there; and in six parts of the spectrum the level of recording and song against the crowd.
usage: python3 tests/v9_loud.py ask      rows to results/v9/v9_loud.pkl, can go on after a stop
       python3 tests/v9_loud.py show"""
import pickle, sys
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v9   # fresh first: one thread for each library
import numpy as np
from scipy import signal
import v9_bench as B, v9_crowd as K, v9_worst as W
from sdrr8 import stored
from v9_miss import index, tones

OUT, E = sdrr.HERE / "results/v9/v9_loud.pkl", v9.EDGES
def levels(x):
    """Power in the six parts of the spectrum and in 150 Hz to 13 kHz."""
    f, p = signal.welch(np.asarray(x, np.float64), v9.SR, nperseg=4096); return np.array([p[(f >= lo) & (f < hi)].sum() for lo, hi in [*zip(E, E[1:]), (150, 13000)]])

def ask():
    C, D, have = v9.Collection(B.DIR), stored(K.OUT), stored(OUT, trim=True); num = {n: i for i, (n, *_) in enumerate(C.songs)}; R = {r["query_id"]: r for r in B.recordings("new")}
    with open(OUT, "ab") as f:
        for q in dict.fromkeys(k[0] for k in D):
            if (q, K.LEVELS[-1]) in have: continue
            r, m = R[q], num[R[q]["reference_id"]]; y, a = C.song(m), int(B.AT[q] * v9.SR); clean = B.sound(r, 10.0).astype(np.float64)
            z = W.crowd(np.random.default_rng([24, int(r["reference_id"])]), 10)[:len(clean)]; z = z * np.sqrt(levels(clean)[6] / levels(z)[6])                                  # as loud as the recording
            f0, g0 = tones(v9.phases(clean), y, a); n = 640; share = -np.expm1(-g0 / (n - 1)); part = np.array([np.mean(np.maximum(share[(f0 >= lo) & (f0 < hi)] - 1 / n, 0)) for lo, hi in zip(E, E[1:])])   # how much of the recording is the song
            for db in K.LEVELS:
                x = K.heard(r, db); U = v9.phases(x); tries = sorted(((g, d, way) for k in range(-160, 161, 32) for g, _, d, way in v9.judge(U, y, a + k)), key=lambda t: -t[0])[:4]; nats = max(float(v9.law(way, d)) for _, d, way in tries); rank, quick = index(C, x, U, C.songs[m][1] + a)
                pickle.dump(((q, db), dict(nats=nats, rank=rank, quick=quick, recording=levels(clean), crowd=levels(z), part=part)), f, protocol=5)
            f.flush()

def show():
    D, L, bar = stored(K.OUT), stored(OUT), v9.Collection(B.DIR).bar
    for db in K.LEVELS:
        k = [k for k in L if k[1] == db]; z = np.array([L[q]["nats"] for q in k]); first = np.array([bool(D[q]["found"]) and D[q]["found"][0][0] in B.own(D[q]["clip"]) for q in k]); over = z >= bar; rank = np.array([L[q]["rank"] for q in k])
        print(f"{db:4} dB, {len(k)}: right song first {first.mean():.0%}; the judge is over the bar at the right place in {over.mean():.0%}, so a search of every place would give at least {(first | over).mean():.0%}; middle evidence there {np.median(z):.0f} nats; missed though over the bar: {(over & ~first).sum()}, ranks in the index {np.percentile(rank[over & ~first], [0, 50, 100]).astype(int) if (over & ~first).any() else '-'}; quick look over the bar in {np.mean([L[q]['quick'] >= bar for q in k]):.0%}")
    r = [v for k, v in L.items() if k[1] == 0]; db = lambda v: 10 * np.log10(np.median(v, 0)); rec, cro, part = (np.array([v[n] for v in r]) for n in ("recording", "crowd", "part"))
    print("parts of the spectrum, Hz:", [f"{int(a)}-{int(b)}" for a, b in zip(E, E[1:])]); print("recording against crowd, both equally loud from 150 Hz to 13 kHz, dB:", db(rec[:, :6] / cro[:, :6]).round(1)); print("share of the recording that is the song:", np.median(part, 0).round(3)); print("song against crowd, dB:", db(part * rec[:, :6] / cro[:, :6]).round(1))

if __name__ == "__main__": ask() if sys.argv[1] == "ask" else show()
