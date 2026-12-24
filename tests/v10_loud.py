"""After F26 (a): what is still missed with a crowd on top, and would version 9 with its full scan have done as well? Two looks at the 400 questions of the closed half, no tests and without lines.
ask: the judge at the right place, which the system itself is never told (the start that v9 found in the recording without the crowd, 5 ms to both sides). scan: v9's own last step for what its keys left open.
usage: python3 tests/v10_loud.py ask       rows to results/v10/v10_loud.pkl, can go on after a stop
       python3 tests/v10_loud.py scan      rows to results/v9/v9_crowdscan_closed.pkl, can go on after a stop
       python3 tests/v10_loud.py show"""
import pickle, sys
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v9   # fresh first: one thread for each library
import numpy as np
import v9_bench as B, v9_crowd as K, v10_bench as T
from sdrr8 import stored

OUT, SCAN = sdrr.HERE / "results/v10/v10_loud.pkl", sdrr.HERE / "results/v9/v9_crowdscan_closed.pkl"

def ask():
    C, D, have, A = v9.Collection(B.DIR), stored(T.CROWD["closed"]), stored(OUT, trim=True), {k: {"found": v9.merge(*f)} for a, b in [(stored(B.rows("ask", "closed", 10.0)), stored(B.rows("askscan", "closed", 10.0)))] for k, d in a.items() for f in [(d["found"], b.get(k, []))]}; num = {n: i for i, (n, *_) in enumerate(C.songs)}; R = {r["query_id"]: r for r in B.recordings("closed")}
    with open(OUT, "ab") as f:
        for q, db in D:
            if (q, db) in have: continue
            r = R[q]; y = C.song(num[r["reference_id"]]); a = round(next(t for n, _, t, *_ in A[q]["found"] if n in B.own(r["reference_id"])) * v9.SR); U = v9.phases(K.heard(r, db))
            best = sorted(((g, d, way) for k in range(-160, 161, 32) for g, _, d, way in v9.judge(U, y, a + k)), key=lambda t: -t[0])[:4]; pickle.dump(((q, db), max(float(v9.law(way, d)) for _, d, way in best)), f, protocol=5); f.flush()

def scan():
    C, S, D, have = v9.Collection(B.DIR), v9.Scan(), stored(T.CROWD["closed"]), stored(SCAN, trim=True); R = {r["query_id"]: r for r in B.recordings("closed")}; todo = [k for k, d in D.items() if not T.sure(d["found"], C.bar) and k not in have]
    with open(SCAN, "ab") as f:
        for a in range(0, len(todo), 5):
            part = todo[a:a + 5]; xs = [K.heard(R[q], db) for q, db in part]
            for k, x, p in zip(part, xs, S.places(C, xs, leave=[()] * len(xs))): pickle.dump((k, C.looked(v9.phases(x), p, 8)), f, protocol=5)
            f.flush()

def show():
    D, L, S, E, bar = stored(T.CROWD["closed"]), stored(OUT), stored(SCAN), T.answers("crowd", "closed"), v9.Collection(B.DIR).bar; own = lambda k: B.own(D[k]["clip"]); right = lambda f, k: bool(f) and f[0][0] in own(k)
    for db in K.LEVELS:
        k = [q for q in D if q[1] == db and q in L]; ten = np.array([right(E[q][1], q) for q in k]); sure = np.array([T.sure(E[q][1], bar) for q in k]); over = np.array([L[q] >= bar for q in k])
        full = [v9.merge(D[q]["found"], S.get(q, [])) for q in k]; done = all(q in S or T.sure(D[q]["found"], bar) for q in k)
        print(f"{db:4} dB, {len(k)}: version 10 right first {ten.mean():.0%}, sure {sure.mean():.0%}; the judge is over the limit at the right place in {over.mean():.0%}; missed {(~ten).sum()}, of these over the limit there {(~ten & over).sum()}; right but silent {(ten & ~sure).sum()}, of these over the limit there {(ten & ~sure & over).sum()}; "
              + (f"version 9 with its full scan right first {np.mean([right(f, q) for f, q in zip(full, k)]):.0%}, named {np.mean([right(f, q) and f[0][1] >= bar for f, q in zip(full, k)]):.0%}, wrong names {sum(T.sure(f, bar) and not right(f, q) for f, q in zip(full, k))}" if done else "version 9's scan has not been asked yet"))

if __name__ == "__main__": {"ask": ask, "scan": scan, "show": show}[sys.argv[1]]()
