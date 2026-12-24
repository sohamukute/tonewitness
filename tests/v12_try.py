"""An idea for the next judge, tried after F28 on questions that had been asked before: a look, no test. Bands of one part count as one as far as they rise and fall together
at the very place that is judged (each moment as one group, as in the statistics of repeated measurements), on top of what v11 counts.
(1) The wrong names of A19 and F28 that came from a pump. (2) Recordings of the learning half whose right song version 9 had put first: what is still over the limit.
usage: python3 tests/v12_try.py bad | SECONDS HOWMANY; answers to results/v12/v12_try_*.json"""
import json, sys
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v11, v11_test as F, v9_attack as A, v10_attack as P, v9_bench as B   # fresh first: one thread for each library
import numpy as np
from sdrr8 import stored

SR, old = v9.SR, v11.v9_alike
def together_here(u, Y, s, w):
    p = u * Y; c = p.sum(0); g = (p * np.exp(-1j * np.angle(c))).real / np.sqrt((np.abs(Y) ** 2).sum(0) + 1e-9); r = (g - g.mean(0)) * s; a = np.r_[0, v9.bins(w)[3].cumsum()[:-1]]
    return (np.add.reduceat(r, a, axis=1) ** 2).sum(0) / (np.add.reduceat(r ** 2, a, axis=1).sum(0) + 1e-9)

def law(way, drift):
    w, q, u, Y, _ = way
    if q: i = np.arange(0, len(Y), q); u = u * np.repeat(np.exp(-1j * np.angle(np.add.reduceat(u * Y, i, axis=0))), np.diff(np.r_[i, len(Y)]), 0)      # the number of a band may change: turn each quarter to its own angle
    else: u = u * np.exp(-2j * np.pi * v9.bins(w)[2] * drift * (np.arange(len(Y)) * w / 2 / SR)[:, None]).astype(np.complex64)
    v9.alike = lambda g, s, w: np.maximum(old(g, s, w), together_here(u, Y, s, w)); return v11.v9_law(way, drift)

def nats(U, y, s):
    """Evidence at a place by v11, by the idea and by v9."""
    J, out = v9.judge(U, y, s), []
    for l in (v11.law, law): v9.law = l; out.append(float(max(l(way, d) for _, _, d, way in J)))
    v9.alike = old; return out + [float(max(v11.v9_law(way, d) for _, _, d, way in J))]

def bad():
    clips = scale.clips()
    for test, p in (("A19", A.OUT), ("F28", F.out("ask_pump")), ("F28", F.out("ask_dull"))):
        new = test == "F28"; A.OLD = {F.NEW + i: c for i, c in enumerate(clips[320:640])} if new else clips[:320]
        for k, d in sorted(stored(p).items()):
            kind, i = (p.stem.split("_")[-1], k) if new else k
            if kind not in ("pump", "dull") or i < 100 or not d["found"] or d["found"][0][1] < d["bar"]: continue
            name, _, b, _ = d["found"][0]; G = F if new else A; y = G.song(kind, int(name.split()[1]), False)
            yield [test, kind, i, name, d["bar"], *nats(v9.phases(F.piece(kind, i) if new else P.piece(kind, i)), np.round(16000 * y / np.abs(y).max()), int(b * SR))]

def right(s, n):
    C, R = v9.Collection(B.DIR), {r["query_id"]: r for r in B.recordings("new")}; number = {m: i for i, (m, *_) in enumerate(C.songs)}; D = stored(B.rows("ask", "new", s))
    for k in list(D)[::max(1, len(D) // n)][:n]:
        d = D[k]
        if d["found"] and d["found"][0][0] in B.own(d["clip"]): yield [k, C.bar, *nats(v9.phases(B.sound(R[k], s)), C.song(number[d["found"][0][0]]), int(d["found"][0][2] * SR))]

if __name__ == "__main__":
    rows = list(bad() if sys.argv[1] == "bad" else right(float(sys.argv[1]), int(sys.argv[2]))); (scale.HERE / f"results/v12/v12_try_{sys.argv[1]}.json").write_text(json.dumps(rows))
    Z = np.array([r[-3:] for r in rows]); over = (Z >= np.array([[r[-4]] for r in rows])).sum(0)
    print(sys.argv[1], len(rows), "over the limit: v11 %d, the idea %d, v9 %d" % tuple(over), "highest by the idea %.1f" % Z[:, 1].max(), "middle by the idea %.0f" % np.median(Z[:, 1]))
