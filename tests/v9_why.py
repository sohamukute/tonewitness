"""Why v9 named strangers in attack A19: a look after the test, no test. slow: how much of the time the two songs play the same chord, and how far apart their beats are. The others: where in
time and frequency the agreement arises. For the kinds with a beat of half a second (pump) the share of the song's energy, and of the agreement, in the frames that hold the beat.
usage: python3 tests/v9_why.py      to results/v9/v9_why.json"""
import json, sys
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v9_attack as A, v10_attack as P   # fresh first: one thread for each library
import numpy as np
from sdrr8 import stored

SR, HIGH = v9.SR, 2400

class Spy:
    """A random generator that remembers the whole numbers it gave: in "slow" these are the roots of the chords, one each 2 s."""
    def __init__(self, seed): self.rng, self.seen = np.random.default_rng(seed), []
    def __getattr__(self, name): return getattr(self.rng, name)
    def integers(self, *a, **k): r = self.rng.integers(*a, **k); self.seen.append(int(r)); return r

def roots(i): s = Spy([19, A.KINDS.index("slow"), i]); A.notes(s, 30 * SR, False); return s.seen
def levels(y):
    """Energy above HIGH against the energy below it, in dB."""
    lo, hi, f, _ = v9.bins(v9.W); e = (np.abs(v9.frames(y, 500, 0, hi)) ** 2).mean(0); f = np.arange(hi) * 32; return float(10 * np.log10(e[f >= HIGH].sum() / e[(f > 0) & (f < HIGH)].sum()))

if __name__ == "__main__":
    A.OLD, D, out = scale.clips()[:320], stored(A.OUT), []
    for (kind, i), d in sorted(D.items()):
        if kind == "kit" or i < 100 or not d["found"] or d["found"][0][1] < d["bar"]: continue
        name, nats, b, _ = d["found"][0]; j, a = int(name.split()[1]), d["start"]; r = {"kind": kind, "piece": i, "named": j, "nats": round(float(nats), 1)}
        if kind == "slow":
            X, Y = roots(i), roots(j); m = [(X[int((a + t) // 2)], Y[int((b + t) // 2)]) for t in np.arange(0.05, 10, 0.1) if (b + t) < 30]; off = (a - b + 1) % 2 - 1
            r |= {"apart_ms": round(1000 * abs(off), 1), "overlap_s": round(min(10, 30 - b), 1), "same_chord": round(float(np.mean([p == q for p, q in m])), 3), "same_notes": round(float(np.mean([len({p % 7, (p + 2) % 7, (p + 4) % 7} & {q % 7, (q + 2) % 7, (q + 4) % 7}) / 3 for p, q in m])), 3)}
        else:
            y = A.song(kind, j, False); y = np.round(16000 * y / np.abs(y).max()); u = v9.phases(P.piece(kind, i))[0]; tries = v9.judge(v9.phases(P.piece(kind, i)), y, int(b * SR)); s = max((v9.law(w, dr), at) for _, at, dr, w in tries)[1]; lo, hi, f, _ = v9.bins(v9.W)
            Y = v9.frames(np.pad(y, (0, 11 * SR))[s:s + (len(u) - 1) * 500 + 1000], 500, lo, hi)[:, f >= HIGH]; p = u[:, f >= HIGH] * Y; g = (p * np.exp(-1j * np.angle(p.sum(0)))).real / (np.abs(Y).sum(0) + 1e-9); e = np.abs(Y) ** 2 / ((np.abs(Y) ** 2).sum(0) + 1e-9)
            t = (s / SR + np.arange(len(u)) / 64) % 0.5; beat = (t > 0.5 - 1 / 32) | (t < 1e-9); r |= {"clip": A.OLD[j].stem, "high_against_low_db": round(levels(y), 1), "energy_on_beat": round(float(e[beat].sum(0).mean()), 3), "agreement_on_beat": round(float(g[beat].sum() / g.sum()), 3), "frames_on_beat": round(float(beat.mean()), 3)}
        out.append(r); print(r, flush=True)
    (scale.HERE / "results/v9/v9_why.json").write_text(json.dumps(out, indent=1))
