"""Why does v9 miss a song: does the judge not see it, or did the search never look there? For every recording of F19 whose song is not first: the evidence at the right place, which v9 itself is never
told. Looked at after the test, a description and no test. usage: python3 tests/v9_miss.py SET     to results/v9/v9_miss.json"""
import json, sys
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
import v9, v9_bench as B
from sdrr8 import stored

def tones(U, y, a):
    """Evidence of every tone at one place, 1 is chance: Hz, nats."""
    for _, _, _, way in v9.judge(U, y, a):
        w, _, u, Y, P = way
        if way[1] or w != v9.W: continue
        n = len(u); return v9.bins(w)[2], -np.log1p(-np.minimum(P / (n * (np.abs(Y) ** 2).sum(0) + 1e-3), .999999)) * (n - 1)

def parts(U, y, a):
    """At the right place: mean evidence of a tone in the six parts of the spectrum; how much of all evidence over chance lies above 2,400 Hz; mean below 1,200 Hz, and the same at six wrong places near by."""
    f, g = tones(U, y, a); more = np.maximum(g - 1, 0); low = f < 1200; near = [t for t in (tones(U, y, a + int(d * v9.SR)) for d in (-.75, -.5, -.35, .35, .5, .75)) if t]
    return [round(float(g[(f >= lo) & (f < hi)].mean()), 1) for lo, hi in zip(v9.EDGES, v9.EDGES[1:])], round(float(more[f >= 2400].sum() / more.sum()), 2), round(float(g[low].mean()), 1), round(float(np.mean([t[1][low].mean() for t in near])), 1)

def index(C, x, U, at):
    """Where the index put the right place (1 is best, places next to each other count once), and the nats of the quick look (step 2) there."""
    v = C.votes(x); v = v[:-1] + v[1:]; p = at // C.half
    return int((np.maximum.reduceat(v, np.arange(0, len(v), 4)) > v[max(p - 2, 0):p + 3].max()).sum()) + 1, round(float(max(v9.glance(U, C.sound, [at - 256, at, at + 256]))), 1)

if __name__ == "__main__":
    which, out = sys.argv[1], Path("results/v9/v9_miss.json"); C = v9.Collection(B.DIR); num = {n: i for i, (n, *_) in enumerate(C.songs)}; R = {r["query_id"]: r for r in B.recordings(which)}; old = json.loads(out.read_text()) if out.exists() else {}
    for s in (10.0, 5.0, 3.0, 2.0, 1.0):
        D, S, rows = stored(B.rows("ask", which, s)), stored(B.rows("askscan", which, s)), []
        if not D or any(d["step"] == 0 and q not in S for q, d in D.items()): continue
        for q, d in D.items():
            f = v9.merge(d["found"], S.get(q, [])); best = f[0] if f else (None, -99.0)
            if best[0] in B.own(d["clip"]): continue
            x, m = B.sound(R[q], s), num[d["clip"]]; U, y, a = v9.phases(x), C.song(m), int(B.AT[q] * v9.SR); z, k = max((float(v9.evidence(U, y, a + k)[0]), k) for k in range(-160, 161, 16)); rows.append((q, round(z, 1), best[0], round(float(best[1]), 1), *parts(U, y, a + k), *index(C, x, U, C.songs[m][1] + a)))
        old[f"{which} {s:g}"] = dict(asked=len(D), missed=rows)
        over, more = sum(r[1] >= C.bar for r in rows), sum(r[1] > r[3] for r in rows)
        print(f"{which}, {s:g} s: {len(D)} asked, {len(rows)} not first. At the right place {over} of them are over the bar: had the search looked there, {(len(D) - len(rows) + over) / len(D):.1%} would be right instead of {1 - len(rows) / len(D):.1%}. {more - over} more hold more nats than the song that was put first, but under the bar: a search of every place could find a wrong place with as much. Each line: recording, nats at the right place, song put first, its nats, mean evidence of a tone between {', '.join(str(int(e)) for e in v9.EDGES)} Hz (chance is 1), share of the evidence above 2,400 Hz, mean below 1,200 Hz here and at six wrong places near by, rank of the right place in the index, nats of the quick look there.")
        for r in sorted(rows, key=lambda r: -r[1]): print("  ", *r)
    out.write_text(json.dumps(old, indent=1))
