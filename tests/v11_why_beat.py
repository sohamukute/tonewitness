"""Why v11 named strangers among the dance pieces of F28: a look after the test, no test. For each wrong name the judge is asked again at the same place, with both songs whole, with their notes alone and with their
drums alone; and the notes that both songs play at the same moment are counted, against every place of all 100 songs on the same grid of eighths.
usage: python3 tests/v11_why_beat.py      to results/v11/v11_why_beat.json"""
import json, sys
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v11, v9_attack as A, v11_test as F   # fresh first: one thread for each library
import numpy as np
from sdrr8 import stored

SR, N, Q = v9.SR, 30 * v9.SR, 0.25

def parts(i):
    """The song whole, its notes, its drums (as in A.song), and its score: chord, bass and tune for each eighth."""
    rng = np.random.default_rng([19, 0, F.NEW + i]); x = A.notes(rng, N, True); d = A.drums(rng, N); d = 2 * d * A.level(x) / A.level(d); r, s = np.random.default_rng([19, 0, F.NEW + i]), []; r.uniform(0.2, 1, 12); r.uniform(0, 6.28, 12)
    for _ in range(15):
        root = int(r.integers(7))
        for _ in range(8): b = (root + 2 * int(r.integers(3))) % 7; s.append((root, b, int(r.integers(7)) if r.random() < 0.8 else -1))
    return (x + d, x, d), np.array(s)

def same(p, q):
    """Share of the bass and tune notes of piece p that song q plays too, at the same moment."""
    return float(((p[:, 1] == q[:, 1]).sum() + ((p[:, 2] == q[:, 2]) & (p[:, 2] >= 0)).sum()) / (len(p) + (p[:, 2] >= 0).sum()))

if __name__ == "__main__":
    out, scores = [], [parts(j)[1] for j in range(100)]
    for i, d in sorted(stored(F.out("ask_beat")).items()):
        if i < 100 or d["found"][0][1] < d["bar"]: continue
        name, nats, b, _ = d["found"][0]; j = int(name.split()[1]); a = int(np.random.default_rng([28, 1, i]).integers(20 * SR)) / SR; X, sx = parts(i); Y, sy = parts(j)
        assert np.allclose(X[0], F.song("beat", i, True)) and np.allclose(Y[0], F.song("beat", j, False)); k, m = round(a / Q), round(b / Q); off = (a - b + Q / 2) % Q - Q / 2; n = min(40, 120 - m); p = sx[k:k + n]
        ask = lambda x, y: float(v9.evidence(v9.phases(16000 * (z := x[int(a * SR):int(a * SR) + 10 * SR]) / np.abs(z).max()), np.round(16000 * y / np.abs(y).max()), int(b * SR))[0])
        rest = sorted((same(sx[k:k + 40], s[c:c + 40]) for s in scores for c in range(81)), reverse=True); here = same(p, sy[m:m + n])
        out.append({"piece": i, "named": j, "step": d["step"], "nats": round(float(nats), 1), **{w: round(ask(x, y), 1) for w, x, y in zip(("again", "notes_alone", "drums_alone"), X, Y)}, "apart_ms": round(1000 * off, 1), "same_notes": round(here, 3), "same_chord": round(float((p[:, 0] == sy[m:m + n, 0]).mean()), 3),
                    "places": len(rest), "places_with_more": int(sum(r > here for r in rest)), "middle_place": round(rest[len(rest) // 2], 3)})
        print(out[-1], flush=True)
    (scale.HERE / "results/v11/v11_why_beat.json").write_text(json.dumps(out, indent=1))
