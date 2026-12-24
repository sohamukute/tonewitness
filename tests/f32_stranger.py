"""A look after F32: do the songs that were named besides the own one sound in the recordings? For every such name the clean own clip, only the part that the recording holds, is compared with the clean other song at
the place that was named. Evidence alone does not settle it: clean music that was only built on the same beat also gives some (tests A19, F28). The free numbers of the bands do. A sample that both files hold has one gain
and one delay for all bands; two different sounds with the same beat have another number in every band. one gain: 1 if all bands agree after one delay is taken out; chance: about what numbers at random would give.
usage: python3 tests/f32_stranger.py          writes results/f32/f32_stranger.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_lead as L, v10_new as N
C, S, R = N.collection("big"), N.same(), []; number = {s[0]: m for m, s in enumerate(C.songs)}; lo, hi, f, _ = v9.bins(v9.W); lag = np.arange(-1600, 1601) / v9.SR
for which in ("silent", "plain"):
    for k, d in L.answers(which).items():
        for other, z, t, *_ in d["found"]:                                             # t: second of the other song at which the recording begins
            if isinstance(k, str) or z < d["bar"] or other in S.get(d["own"], {d["own"]}): continue
            y, o = C.song(number[d["own"]]), C.song(number[other]); a, e = max(d["at"], 0), min(d["at"] + 10, len(y) / v9.SR); U = v9.phases(y[int(a * v9.SR):int(e * v9.SR)].astype(np.float64)); clean, s, _ = v9.evidence(U, o, int(round((t + a - d["at"]) * v9.SR)))
            n = len(U[0]); part = np.zeros((n - 1) * v9.HOP + v9.W, np.float32); i, j = max(-s, 0), min(len(part), len(o) - s); part[i:j] = o[s + i:s + j]; Y = v9.frames(part, v9.HOP, lo, hi); P = (U[0] * Y).sum(0); w = np.maximum(v9.power(P) / (v9.power(Y).sum(0) + 1e-9) - 2, 0)
            gain = np.abs(np.exp(2j * np.pi * lag[:, None] * f) @ (w * P / (np.abs(P) + 1e-12))).max() / w.sum(); R.append(dict(set=which, recording=list(k), own=d["own"], other=other, nats=round(float(z), 1), clean=round(float(clean), 1), gain=round(float(gain), 2), chance=round(float(2.5 * np.sqrt((w ** 2).sum()) / w.sum()), 2), seconds=round(e - a, 1))); print(R[-1], flush=True)
(N.HERE / "results/f32/f32_stranger.json").write_text(json.dumps(R)); print(len(R), "names,", sum(r["clean"] < 14.4 or r["gain"] < 1.5 * r["chance"] for r in R), "do not hold the same sound")
