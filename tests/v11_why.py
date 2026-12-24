"""Why v11 still named strangers in F28: a look after the test, no test. For each wrong name in the kinds with a beat of half a second (pump, dull): the share of the song's energy above 2,400 Hz,
and of the agreement there, in the frames that hold the beat; how many bins of the highest band v9 and v11 count as one; and the evidence when the frames that hold the beat are taken out.
usage: python3 tests/v11_why.py      to results/v11/v11_why.json"""
import json, sys
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v11, v9_attack as A, v11_test as F   # fresh first: one thread for each library
import numpy as np
from sdrr8 import stored

SR, HIGH = v9.SR, 2400

def best(U, y, s):
    """The best try at a place, as v9.evidence takes it: nats, sample, drift, try."""
    return max(((v9.law(way, d), at, d, way) for _, at, d, way in v9.judge(U, y, s)), key=lambda r: r[0])

if __name__ == "__main__":
    A.OLD, out = {F.NEW + i: f for i, f in enumerate(scale.clips()[320:640])}, []
    for kind in ("pump", "dull"):
        for i, d in sorted(stored(F.out(f"ask_{kind}")).items()):
            if i < 100 or not d["found"] or d["found"][0][1] < d["bar"]: continue
            name, nats, b, _ = d["found"][0]; j = int(name.split()[1]); y = F.song(kind, j, False); y = np.round(16000 * y / np.abs(y).max()); U = v9.phases(F.piece(kind, i))
            n, s, dr, (w, q, u, Y, P) = best(U, y, int(b * SR)); f = v9.bins(w)[2]; t = (s / SR + (np.arange(len(Y)) + 0.5) * w / 2 / SR + w / 4 / SR) % 0.5; near = np.minimum(t, 0.5 - t); beat = near <= w / 2 / SR + 1e-6
            p = u * np.exp(-2j * np.pi * f * dr * (np.arange(len(Y)) * w / 2 / SR)[:, None]) * Y; g = (p * np.exp(-1j * np.angle(p.sum(0)))).real; hi = f >= HIGH; g, e = g[:, hi] / (np.abs(Y[:, hi]).sum(0) + 1e-9), np.abs(Y[:, hi]) ** 2 / ((np.abs(Y[:, hi]) ** 2).sum(0) + 1e-9)
            keep = np.where(beat, 0, 1)[:, None]; rest = v11.law((w, q, u * keep, Y * keep, v9.power((u * keep * Y * keep).sum(0))), dr)
            seen = {}; v9.alike = lambda g, s, w: seen.setdefault("old", v11.v9_alike(g, s, w)); old = v11.v9_law((w, q, u, Y, P), dr); u2 = u * np.exp(-2j * np.pi * f * dr * (np.arange(len(Y)) * w / 2 / SR)[:, None]).astype(np.complex64)
            v = np.maximum(v9.chance_one(u2, Y), 0.8); new = v11.together(u2, Y, v9.weight(np.maximum(len(Y) / v - 1, 0), v9.power(Y).sum(0), w), w)
            out.append({"kind": kind, "piece": i, "named": j, "clip": A.OLD[F.NEW + j].stem, "nats": round(float(nats), 1), "again": round(float(n), 1), "nats_v9": round(float(old), 1), "nats_without_beat": round(float(rest), 1), "frame": w, "frames_on_beat": round(float(beat.mean()), 3), "energy_on_beat": round(float(e[beat].sum(0).mean()), 3),
                        "agreement_on_beat": round(float(g[beat].sum() / g.sum()), 3), "bins_highest_band": int((np.searchsorted(v9.EDGES, f, "right") == len(v9.EDGES) - 1).sum()), "one_v9": round(float(seen["old"][-1]), 1), "one_v11": round(float(new[-1]), 1)})
            print(out[-1], flush=True)
    (scale.HERE / "results/v11/v11_why.json").write_text(json.dumps(out, indent=1))
