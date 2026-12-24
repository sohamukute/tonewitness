"""After F29, a look and no test: how much of each London recording is the clip at all? With the place known, one complex number for each band is fitted to clip and recording;
what it explains, less what chance explains, is the clip's share of the power. usage: python3 tests/f29_share.py        writes results/f29/f29_share.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_new as N
from f29_lead import OUT
from sdrr8 import stored
if __name__ == "__main__":
    L = {}; [L.update(stored(OUT(i))) for i in range(3)]; C, S, out = N.collection("small"), N.same(), {}; number = {s[0]: m for m, s in enumerate(C.songs)}; own = {k: next((q for q in d["found"] if q[0] in S[d["own"]]), None) for k, d in L.items()}
    early = {}                                                                         # the three recordings of a clip are cut from one: how much later than the clip's piece they begin
    for k, q in own.items():
        if q and q[1] > 25 and q[0] == L[k]["own"] and abs(q[2] - L[k]["at"]) < 3: early.setdefault(L[k]["own"], []).append((q[1], q[2] - L[k]["at"], q[3]))
    for k, name, sound, note in N.london():
        if name not in early: continue
        _, late, d = max(early[name]); x = sound(); s = int(round((note["at"] + late) * v9.SR)); y, song = np.zeros(len(x)), C.song(number[name]).astype(float); i, j = max(0, -s), min(len(x), len(song) - s); y[i:j] = song[s + i:s + j]
        z, s2, d2 = v9.evidence(v9.phases(x), C.song(number[name]), s); lo, hi, f, _ = v9.bins(v9.W); X, Y = v9.frames(x, v9.HOP, lo, hi), v9.frames(y, v9.HOP, lo, hi) * np.exp(2j * np.pi * f * d * (np.arange(len(v9.frames(x, v9.HOP, lo, hi))) * v9.HOP / v9.SR)[:, None])
        best = max(((np.abs((X.conj() * Y * np.exp(2j * np.pi * f * t)).sum(0)) ** 2 / (v9.power(Y).sum(0) + 1e-3), t) for t in np.arange(-32, 33) / 8000), key=lambda r: r[0].sum()); P = v9.power(X).sum(0); part = np.maximum(best[0] - P / len(X), 0)
        out[k] = dict(share=float(part.sum() / P.sum()), median=float(np.median(part / P)), nats=float(z), named=bool(own[k] and own[k][1] >= 29.92), right=bool(L[k]["found"] and L[k]["found"][0][0] in S[name]))
    (N.HERE / "results/f29/f29_share.json").write_text(json.dumps(out, indent=0)); q = lambda v: np.percentile(v, [5, 25, 50, 75, 95]).round(4) if len(v) else v
    for g, K in (("named with silence in front", [k for k in out if out[k]["named"]]), ("not named", [k for k in out if not out[k]["named"]])): print(g, len(K), "clip's share of the power", q([out[k]["share"] for k in K]), "median band", q([out[k]["median"] for k in K]))
    print("not named:", [(k, f"{out[k]['share']:.2%}", f"{out[k]['median']:.2%}", round(out[k]["nats"], 1)) for k in out if not out[k]["named"]]); print("no place known:", sorted({d["own"] for d in L.values()} - set(early)))
    for lo, hi in ((0, .001), (.001, .003), (.003, .01), (.01, .03), (.03, 1)): K = [k for k in out if lo <= out[k]["median"] < hi]; print(f"median band {lo:.1%} to {hi:.1%}:", len(K), "recordings, named", sum(out[k]["named"] for k in K))
