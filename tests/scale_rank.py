"""A look and no test: would the two quick steps still find the song in a collection a hundred times larger? They judge the 1,000 places with the most votes of the keys, so what counts is how many wrong places
get more votes than the right one, and that number grows with the hours of music. It is counted here among 85.5 h (8,708 songs); in n times more music of the same kind it should be n times as large. What it cannot say: that the
other music is of the same kind, and what the time of a question will be.
closed   SD-RR's closed half, one recording for each of 237 songs, first 10, 5 and 2 s. The right place is the one that version 10 found with 10 s (F26: right in all of them).
london   the 213 recordings of F29 with silence in front of every song; the right place is that of F32. Recordings that were not right there count as lost.
usage: python3 tests/scale_rank.py ask closed 0 1 | show | clock          rows in results/scale/scale_rank_SET_LANE.pkl, summary in results/scale/scale_rank.json; clock, on an idle computer: seconds of one core for the votes, results/scale/scale_clock.json"""
import json, pickle, sys, time; sys.path[:0] = ["versions", "tests"]
import fresh, lean, numpy as np, v9, v9_bench as B, v10_new as N, v10_bench as V, v10_lead as L
from sdrr8 import stored
out = lambda which, i: N.HERE / f"results/scale/scale_rank_{which}_{i}.pkl"
LENGTHS, HOURS = {"closed": (10, 5, 2), "london": (10,)}, (16.3, 85.5, 1000, 8000)

def closed(number, C):
    same = N.same(); T = {k: f[0] for k, (_, f) in V.answers("ask", "closed", 10.0).items() if f}
    for r in B.recordings("closed")[:237]:
        name, _, at, *_ = T[r["query_id"]]; own = B.own(r["reference_id"]) | same.get(r["reference_id"], set()); yield r["query_id"], own, name if name in own else None, at, lambda r=r: B.sound(r, 10)

def london(number, C):
    same, A = N.same(), L.answers("silent")
    for k, own, sound, _ in N.london(): own = same.get(own, {own}); name, _, at, *_ = (A[k]["found"] or [(None, 0, 0)])[0]; yield k, own, name if name in own else None, at + L.LEAD / v9.SR, sound

def ask(which, i, n):
    C = L.collection() if which == "london" else N.collection("big"); number = {s[0]: m for m, s in enumerate(C.songs)}; have = stored(out(which, i), trim=True)
    with open(out(which, i), "ab") as f:
        for q, own, name, at, sound in [*globals()[which](number, C)][i::n]:
            if q in have: continue
            x, d = sound(), {}
            for s in LENGTHS[which]:
                if name is None: d[s] = 10 ** 9; continue
                v = C.votes(x[:s * v9.SR]); v[:-1] += v[1:]; p = int((C.songs[number[name]][1] + at * v9.SR) // C.half); best, more = v[max(p - 6, 0):p + 7].max(), 0
                for a in range(0, len(v), 1 << 21): g = np.unique(np.flatnonzero(v[a:a + (1 << 21)] >= best) // 4) * 4 + a; m = np.searchsorted(C.begin, g * C.half, "right") - 1; more += len(m) - int(np.isin(m, [number[n] for n in own if n in number]).sum())
                d[s] = more if best > 0 else 10 ** 9
            pickle.dump((q, d), f, protocol=5); f.flush()

def show():
    R = {}
    for which in LENGTHS:
        D = {k: v for f in sorted((N.HERE / "results/scale").glob(f"scale_rank_{which}_[0-9]*.pkl")) for k, v in stored(f).items()}
        for s in LENGTHS[which] if D else (): q = np.array([d[s] for d in D.values()]); R[f"{which} {s}"] = {"recordings": len(q), "no wrong place before it": round(100 * float(np.mean(q == 0)), 1), "in the best 1,000 of": {h: round(100 * float(np.mean(q * h / 85.5 < 1000)), 1) for h in HOURS}}; print(which, s, "s", R[f"{which} {s}"])
    (N.HERE / "results/scale/scale_rank.json").write_text(json.dumps(R))

def clock():
    C = N.collection("big"); xs = [B.sound(r, 10) for r in B.recordings("closed")[:12]]; C.votes(xs[0]); R = {}
    for s in (10, 2):
        a = b = 0.0
        for x in xs[2:]: t = time.process_time(); q = C.votes(x[:s * v9.SR]); u = time.process_time(); C.places(q, 1000); a += u - t; b += time.process_time() - u; del q            # one table at a time: ten do not fit
        R[s] = {"votes": round(a / 10, 3), "best 1,000": round(b / 10, 3)}
    (N.HERE / "results/scale/scale_clock.json").write_text(json.dumps(R)); print("seconds of one core for one recording among 85.5 h:", R)

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*[int(x) if x.isdigit() else x for x in a])
