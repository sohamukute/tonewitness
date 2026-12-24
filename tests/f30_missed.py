"""After F30, a look and no test: which pieces of the Athens recordings were missed, how loud the clean song is there, and whether a neighbour that was named is really at its end.
usage: python3 tests/f30_missed.py        writes results/f30/f30_missed.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_new as N
if __name__ == "__main__":
    A, C, SR = N.answers("athens"), N.collection("small"), v9.SR; num = {s[0]: m for m, s in enumerate(C.songs)}; Y = {k: C.song(num[k]).astype(float) for k in {d["own"] for d in A.values()} | {q[0] for d in A.values() for q in d["found"] if q[0].startswith("athens")}}
    db = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-3); rows = {}
    for k, d in A.items():
        if d["open"] or (d["found"] and d["found"][0][0] == d["own"]): continue
        y, at, s = Y[d["own"]], d["at"], k[1]; i = int(at * SR); piece = y[i:i + s * SR]; f = d["found"][0] if d["found"] else ("", -99, 0, 0)
        rows[str(k)] = dict(own=d["own"], piece=int(k[3]), seconds=int(s), at=float(at), left=float(len(y) / SR - at), loud=float(db(piece) - db(y)) if len(piece) else None, first=f[0], nats=float(f[1]), own_nats=max([float(q[1]) for q in d["found"] if q[0] == d["own"]], default=None))
    print(len(rows), "missed of", sum(not d["open"] for d in A.values()))
    G = {}
    for r in rows.values(): G.setdefault((r["own"][7:35], "begin" if r["at"] < 6 else "end" if r["left"] < 13 else "middle"), []).append(r)
    for g, v in sorted(G.items(), key=lambda q: -len(q[1])): print(g, len(v), "at", sorted({round(r["at"], 1) for r in v})[:8], "loudness against the whole song, dB", sorted(round(r["loud"]) for r in v if r["loud"] is not None)[:12])
    W = [(k, d["own"], q) for k, d in A.items() for q in d["found"] if q[1] >= d["bar"] and q[0] != d["own"]]; near = [dict(key=str(k), own=own, named=q[0], nats=float(q[1]), still=float(len(Y[q[0]]) / SR - q[2])) for k, own, q in W if q[0] in Y]; (N.HERE / "results/f30/f30_missed.json").write_text(json.dumps(dict(missed=rows, neighbours=near, others=len(W) - len(near), asked=len(A)), indent=0)); print("named neighbours", len(W)); [print(k, "named", q[0][7:30], round(q[1], 1), "nats at", round(q[2], 1), "of", round(len(Y[q[0]]) / SR, 1), "s") for k, _, q in W if q[0] in Y]; print("others", [w for w in W if w[2][0] not in Y])
