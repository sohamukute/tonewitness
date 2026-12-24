"""After F31, a closer look at its one name besides the own clip: clip 072134 in a metro station was also named clip 072129. Do the two clean clips share sound at that place? usage: python3 tests/f31_stranger.py      writes results/f31/f31_stranger.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_new as N
if __name__ == "__main__":
    SR = v9.SR; C = N.collection("big"); num = {s[0]: m for m, s in enumerate(C.songs)}; a, b = (C.song(num[f"clip 0721{k}"]).astype(float) for k in (34, 29)); k, d = [q for q in N.rows("first", "noise").items() if q[0][0] == 822][0]
    t, s = d["at"], [r[2] for r in d["found"] if r[0] == "clip 072129"][0]; move = s - t; ev = lambda q, y, at: round(float(v9.evidence(v9.phases(q + np.random.default_rng(0).normal(size=len(q))), y, int(round(at * SR)))[0]), 1)
    out = {"recording": k, "names": [(r[0], round(r[1], 1), round(r[2], 2)) for r in d["found"][:3]], "clean, the same ten seconds": ev(a[int(t * SR):int((t + 10) * SR)], b, s), "clean, 2 s at a time": [(i, ev(a[i * SR:(i + 2) * SR], b, i + move)) for i in range(max(0, int(-move) + 1), 28, 2) if 0 <= i + move < len(b) / SR - 2],
           "clean, moved by 7 s as a check": ev(a[int(t * SR):int((t + 10) * SR)], b, s + 7), "clips": [round(len(y) / SR, 2) for y in (a, b)]}
    (N.HERE / "results/f31/f31_stranger.json").write_text(json.dumps(out)); print(out)
