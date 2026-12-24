"""F24: real phone recordings of SD-RR with a crowd on top. F20 made room, loudspeaker, phone and crowd by computer; here only the crowd is made (sixteen synthetic voices, the same as in F20).
The third recording of the first N songs of the learning half, 10 s, in the order that F19 used. Level: power of the recording as it is, with its own room and noise, over that of the crowd, 150 Hz to 13 kHz.
v9 without its full scan, v8 and the pair hash get the same sound. The limits were written before the first run.
usage: python3 tests/v9_crowd.py ask N       rows to results/v9/v9_crowd.pkl, can go on after a stop
       python3 tests/v9_crowd.py show"""
import pickle, sys, tempfile
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v9   # fresh first: one thread for each library
import numpy as np
from scipy import signal
from scipy.io import wavfile
import v9_bench as B, v9_worst as W
from sdrr8 import stored

OUT, LEVELS = sdrr.HERE / "results/v9/v9_crowd.pkl", (0, -5, -10, -15)
BAND = signal.butter(2, (150, 13000), "band", fs=v9.SR, output="sos")

def heard(r, db):
    x = B.sound(r, 10.0).astype(np.float64); z = W.crowd(np.random.default_rng([24, int(r["reference_id"])]), 10); p = lambda y: np.mean(signal.sosfilt(BAND, y) ** 2)
    x = x + z[:len(x)] * np.sqrt(p(x) / p(z) / 10 ** (db / 10)); return x / np.abs(x).max() * 20000

def systems():
    import retrace as R7
    songs = {k[1]: v for k, v in stored(sdrr.HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()}; V, I = v8.Catalogue(songs), R7.Index(invariant=False, cap=R7.CAP)
    for r in sdrr.load("same"): I.add(r["clip"], R7.pairs(*r["peaks"]), r["dur"])
    fresh.PAIR = I.build(); return R7, V, I

def ask(N, levels=LEVELS, out=OUT, which="new"):
    C, have = v9.Collection(B.DIR), stored(out, trim=True); R7, V, I = systems(); R = [r for r in B.recordings(which) if which != "new" or r["query_id"].endswith("-q3")][:N]
    with open(out, "ab") as f:
        for r in R:
            for db in levels:
                if (r["query_id"], db) in have: continue
                x = heard(r, db); (found, step), = v9.ask(C, [x]); g = V.search(v8.peaks((x / 32767).astype(np.float32)), len(x) / v9.SR)
                with tempfile.NamedTemporaryFile(suffix=".wav") as w: wavfile.write(w.name, v9.SR, (x / 32767).astype(np.float32)); p = fresh.answer("pair", None, R7.peaks(R7.cqt(R7.decode(w.name)), R7.QUERY_PER_S), len(x) / v9.SR)
                pickle.dump(((r["query_id"], db), {"clip": r["reference_id"], "found": found[:6], "step": step, "v8": g[:6], "v8 names": V.name(g, len(x) / v9.SR), "pair": I.names[p["track"]] if p["track"] >= 0 else None}), f, protocol=5); f.flush()

def counts(D, bar):
    """For each level: recordings, and for each: v9 first, start right, named, wrong names; v8 first, named; pair hash first."""
    out = {}
    for db in sorted({k[1] for k in D}, reverse=True):
        r = [(k[0], q) for k, q in D.items() if k[1] == db]; own = [B.own(q["clip"]) for _, q in r]; top = lambda f: f[0][0] if f else None
        out[db] = dict(who=[q["clip"] for _, q in r], first=[top(q["found"]) in o for (_, q), o in zip(r, own)], start=[top(q["found"]) in o and abs(q["found"][0][2] - B.AT[n]) < .1 for (n, q), o in zip(r, own)], named=[top(q["found"]) in o and q["found"][0][1] >= bar for (_, q), o in zip(r, own)],
                       wrong=[(n, x[0], round(x[1], 1)) for (n, q), o in zip(r, own) for x in q["found"] if x[1] >= bar and x[0] not in o], v8=[top(q["v8"]) in o for (_, q), o in zip(r, own)], v8_named=[q["v8 names"] in o for (_, q), o in zip(r, own)], pair=[q["pair"] in o for (_, q), o in zip(r, own)])
    return out

if __name__ == "__main__":
    if sys.argv[1] == "ask": ask(int(sys.argv[2]))
    else:
        c, say = counts(stored(OUT), v9.Collection(B.DIR).bar), lambda hit, who: f"{np.mean(hit):6.1%} ({sdrr.bounds(hit, who)[0]:.1%} to {sdrr.bounds(hit, who)[1]:.1%})"
        for db, m in c.items(): print(f"{db:4} dB, {len(m['who'])} recordings:", "  ".join(f"{k} {say(m[k], m['who'])}" for k in ("first", "start", "named", "v8", "v8_named", "pair")), "  wrong names", m["wrong"])
        who, a, b = [w for db in (-5, -10) for w in c[db]["who"]], [h for db in (-5, -10) for h in c[db]["first"]], [h for db in (-5, -10) for h in c[db]["v8"]]; print("v9 less v8 at -5 and -10 dB:", say(np.subtract(a, b, dtype=float), who))
