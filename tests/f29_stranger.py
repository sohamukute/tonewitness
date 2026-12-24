"""After F29, a closer look at its one name besides the own song: pop.00074-snippet-10-0 was named pop.00064. Which seconds of the recording speak for which clip, and do the clean clips share sound?
usage: python3 tests/f29_stranger.py        writes results/f29/f29_stranger.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_new as N
if __name__ == "__main__":
    SR = v9.SR; C = N.collection("small"); num = {s[0]: m for m, s in enumerate(C.songs)}; a, b = (C.song(num[f"london pop.000{k}"]).astype(float) for k in (64, 74)); x = {q[0]: q for q in N.london()}["pop.00074-snippet-10-0"][2]()
    ev = lambda q, y, at: round(float(v9.evidence(v9.phases(q), y, int(round(at * SR)))[0]), 1)
    out = {"clean 74 against 64": ev(b[:5 * SR] + np.random.default_rng(0).normal(size=5 * SR), a, 24.97), "whole, 64": ev(x, a, 24.14), "whole, 74": ev(x, b, -.83), "seconds": [(t, t + 2, ev(x[t * SR:(t + 2) * SR], a, 24.14 + t) if t < 5 else None, ev(x[t * SR:(t + 2) * SR], b, -.83 + t) if t else None) for t in range(9)]}
    (N.HERE / "results/f29/f29_stranger.json").write_text(json.dumps(out)); print(out)
