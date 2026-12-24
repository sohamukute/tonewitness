"""F27: v10 as frozen in the collection of F22, the 496 songs of SD-RR and our 7,989 clips of 30 s. v9's first two steps come from tests/v9_big.py ask SET SECONDS N; what they leave open goes
through v10's complete search. Four clips share one transform, which would hold a song of 128 s, so the search costs five times as much and not seventeen times.
usage: python3 tests/v10_big.py every SET SECONDS 0|1  the even or the odd ones of them, so that two can run side by side; rows to results/v10/v10_askbig_SET_SECONDS_HALF.pkl, can go on after a stop
       python3 tests/v10_big.py show SET SECONDS      next to v10's answers in the small collection
       python3 tests/v10_big.py check                 four clips in one transform give the places that each clip gives alone"""
import pickle, sys, time
sys.path[:0] = ["versions", "tests"]
import fresh, v9, v10   # fresh first: one thread for each library
import numpy as np
import sdrr, v9_bench as B, v9_big, v10_bench as T
from sdrr8 import stored

def rows(which, s, half): return sdrr.HERE / f"results/v10/v10_askbig_{which}_{s}_{half}.pkl"

class Packed:
    """The songs of a collection for the complete search: neighbouring clips as one piece of at most 126 s."""
    def __init__(self, C):
        self.C, self.songs = C, []
        for m, (name, a, z) in enumerate(C.songs):
            if name.startswith("clip ") and self.songs and C.songs[self.songs[-1][0]][0].startswith("clip ") and z - C.songs[self.songs[-1][0]][1] <= 126 * v9.SR: self.songs[-1].append(m)
            else: self.songs.append([m])
    def song(self, g): return self.C.sound[self.C.songs[self.songs[g][0]][1]:self.C.songs[self.songs[g][-1]][2]]
    def back(self, g, s):
        """A place in a piece as song and sample; it belongs to the clip in which it begins."""
        s += self.C.songs[self.songs[g][0]][1]; m = next(m for m in self.songs[g] if s < self.C.songs[m][2]); return m, s - self.C.songs[m][1]

def every(which, s, half):
    C = v9_big.both(); P, E, D, have, t0 = Packed(C), v10.Everywhere(), stored(B.rows("askbig", which, s)), stored(rows(which, s, half), trim=True), time.time()
    R = {r["query_id"]: r for r in B.recordings(which)}; ask = [k for k in [k for k, d in D.items() if not T.sure(d["found"], C.bar)][half::2] if k not in have]; print(len(C.songs), "songs and clips in", len(P.songs), "pieces;", len(ask), "of", len(D), "to ask", flush=True)
    with open(rows(which, s, half), "ab") as f:
        for a in range(0, len(ask), 20):
            part = ask[a:a + 20]; xs = [B.sound(R[k], s) for k in part]; t = time.process_time(); places = E.places(P, xs); t = (time.process_time() - t) / len(part)
            for k, x, p in zip(part, xs, places): pickle.dump((k, {"found": C.looked(v9.phases(x), [P.back(*q) for q in p], 8), "s": t}), f, protocol=5); f.flush()
            print(a + len(part), f"{time.time() - t0:.0f} s", flush=True)

def show(which, s):
    C, D, S, small = v9.Collection(B.DIR), stored(B.rows("askbig", which, s)), stored(rows(which, s, 0)) | stored(rows(which, s, 1)), T.answers("ask", which, s); bar = next(iter(D.values()))["bar"]
    if missing := [k for k, d in D.items() if not T.sure(d["found"], bar) and k not in S]: print(len(missing), "not asked yet"); return
    big = {k: v9.merge(d["found"], S[k]["found"]) if k in S else d["found"] for k, d in D.items()}; who = [d["clip"] for d in D.values()]; F = {"496 songs": ({k: small[k][1] for k in D}, C.bar), "with the clips": (big, bar)}; hit = {}
    for name, (A, b) in F.items():
        first = [bool(f) and f[0][0] in B.own(c) for f, c in zip(A.values(), who)]; named = [ok and f[0][1] >= b for ok, f in zip(first, A.values())]; hit[name] = first, named
        print(f"{name}: {len(A)} recordings, limit {b:.1f}; right song first {np.mean(first):.2%} {[f'{v:.2%}' for v in sdrr.bounds(first, who)]}, named {np.mean(named):.2%}; other songs over the limit {[(k, *f[0][:2]) for (k, f), ok in zip(A.items(), first) if f and not ok and f[0][1] >= b]}")
    for i, what in enumerate(("right first", "named")): d = np.subtract(hit["with the clips"][i], hit["496 songs"][i], dtype=float); print(f"  {what}: {100 * d.mean():+.2f} points {[f'{100 * v:.2f}' for v in sdrr.bounds(d, who)]}")
    print(f"complete search: {len(S)} recordings, {np.mean([r['s'] for r in S.values()]):.0f} s of one core each; clips first {[(k, f[0][0], round(f[0][1], 1)) for k, f in big.items() if f and f[0][0].startswith('clip')]}")

def check():
    """Songs of the small collection cut into pieces of 30 s and packed: the best places are those of the whole songs."""
    C = v9.Collection(B.DIR); P = Packed(C); assert len(P.songs) == len(C.songs) and P.back(3, 5) == (3, 5)
    a = C.songs[40][1]; n = 30 * v9.SR; cut = type("C", (), dict(songs=[[f"clip {i}", a + i * n, a + (i + 1) * n] for i in range(7)], sound=C.sound))(); Q = Packed(cut); assert [len(g) for g in Q.songs] == [4, 3] and Q.back(1, n + 7) == (5, 7)
    x = cut.sound[a + 5 * n + 9 * v9.SR:a + 5 * n + 11 * v9.SR].astype(np.float64); x = x + x.std() * np.random.default_rng(0).normal(size=len(x)); m, s = Q.back(*v10.Everywhere().places(Q, [x])[0][0]); assert m == 5 and abs(s / v9.SR - 9) < .02, (m, s / v9.SR); print("checks pass")

if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "check": check()
    elif what == "every": every(a[0], float(a[1]), int(a[2]))
    else: show(a[0], float(a[1]))
