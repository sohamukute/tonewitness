"""A19: made-up songs against v9 as frozen, clean sound, no room and no noise: the most dangerous strangers we can build. For each kind a collection of 100 songs of 30 s and
200 recordings of 10 s cut out of other songs of the same kind, none of them in the collection; and 20 cut out of songs that are, to see that they can be found at all.
usage: python3 tests/v9_attack.py ask KIND ...     rows to results/v9/v9_attack.pkl
       python3 tests/v9_attack.py show
beat    dance music, all at exactly 120 beats a minute and in one key, each with its own drum sounds and its own synthesizer
slow    chords of 2 s in exact tuning, one key, each song with its own synthesizer
tick    real music, each song with its own ticking sound, 10 dB over the music in the recording
pump    real music, all of it pumping 12 dB in time at 120 beats a minute
kit     as beat, but all songs use the same drum sounds: they do share sound"""
import functools, pickle, sys, tempfile, time
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
from scipy.signal import butter, sosfilt
import scale, v8, v9
from sdrr8 import stored

OUT, SR, KINDS = scale.HERE / "results/v9/v9_attack.pkl", v9.SR, ("beat", "slow", "tick", "pump", "kit")
level = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9


def noise(rng, n, lo, hi): return sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), rng.standard_normal(n))


def drums(rng, n):
    """Four to the floor, snare on 2 and 4, hats on eighths, at 120 a minute; the three sounds are this song's own."""
    t = np.arange(int(0.4 * SR)) / SR; hit = lambda d: np.exp(-t / d); y = np.zeros(n + SR)
    kick = np.sin(2 * np.pi * (rng.uniform(42, 60) * t + rng.uniform(60, 160) * 0.03 * (1 - np.exp(-t / 0.03)))) * hit(rng.uniform(0.06, 0.15)) + rng.uniform(0.1, 0.5) * noise(rng, len(t), 1000, 6000) * hit(0.003)
    snare = noise(rng, len(t), rng.uniform(500, 1500), 9000) * hit(rng.uniform(0.03, 0.09)) + 0.5 * np.sin(2 * np.pi * rng.uniform(170, 260) * t) * hit(0.05)
    hat = noise(rng, len(t), rng.uniform(4000, 6000), 13000) * hit(rng.uniform(0.01, 0.04)); q = SR // 4
    for e in range(n // q):
        for s, g, on in ((kick, 0.9, e % 2 == 0), (snare, 0.6, e % 4 == 2), (hat, 0.3, True)):
            if on: y[e * q:e * q + len(s)] += g * s / np.abs(s).max()
    return y[:n]


def notes(rng, n, beat):
    """C major. beat: chords of 2 s, a bass and a tune on strict eighths. Else chords of 2 s that swell and fade. The sound of the synthesizer is this song's own."""
    a, p, scale_ = rng.uniform(0.2, 1, 12) / np.arange(1, 13), rng.uniform(0, 6.28, 12), np.array([0, 2, 4, 5, 7, 9, 11]); y, q = np.zeros(n + 3 * SR), SR // 4
    @functools.cache
    def tone(m, d):
        t, f = np.arange(int(d * SR)) / SR, 440 * 2 ** ((m - 69) / 12); h = np.arange(1, 13); h = h[h * f < 14000]; return a[h - 1] @ np.sin(2 * np.pi * f * np.outer(h, t) + p[h - 1, None]) * np.minimum(1, np.minimum(t / 0.005, (d - t) / 0.02)) * (np.exp(-t / 0.7) if beat else np.sin(np.pi * t / d) ** 0.5)
    for b in range(0, n, 2 * SR):
        root = int(rng.integers(7)); chord = [int(scale_[(root + k) % 7]) for k in (0, 2, 4)]
        for c in chord: s = tone(60 + c, 2.0); y[b:b + len(s)] += 0.3 * s
        for e in range(8 if beat else 0):
            s = tone(36 + chord[int(rng.integers(3))], 0.25); y[b + e * q:b + e * q + len(s)] += 0.6 * s
            if rng.random() < 0.8: s = tone(72 + int(scale_[rng.integers(7)]), 0.25); y[b + e * q:b + e * q + len(s)] += 0.5 * s
    return y[:n]


def song(kind, i, recording):
    """Song number i of a kind, 30 s."""
    n, rng = 30 * SR, np.random.default_rng([19, KINDS.index(kind), i])
    if kind == "slow": return notes(rng, n, False)
    if kind in ("beat", "kit"): x = notes(rng, n, True); d = drums(np.random.default_rng(7) if kind == "kit" else rng, n); return x + 2 * d * level(x) / level(d)
    x = np.asarray(v8.decode(OLD[i]), float)[:n]; x = np.pad(x, (0, n - len(x))); t = np.arange(n) / SR
    if kind == "pump": return x * 10 ** (-12 * np.exp(-(t % 0.5) / 0.12) / 20)
    k = np.arange(int(0.06 * SR)) / SR; f = rng.uniform(500, 1400); y = np.zeros(n + len(k)); s = [np.sin(2 * np.pi * f * k), sum(g * np.sin(2 * np.pi * f * r * k) for g, r in ((1, 1), (0.6, 1.52), (0.4, 2.27))), rng.standard_normal(len(k))][i % 3] * np.minimum(k / 0.004, 1) * np.exp(-k / 0.02)
    for a in np.arange(0, n, SR / rng.uniform(3, 8)).astype(int): y[a:a + len(k)] += s
    return x + y[:n] * level(x) / level(y) * 10 ** (0.5 if recording else 0)


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        OLD = scale.clips()[:320]; have = stored(OUT, trim=True)
        for kind in sys.argv[2:]:
            t0 = time.time()
            with tempfile.TemporaryDirectory(dir=scale.HERE / "data") as d, open(OUT, "ab") as out:
                C = v9.Collection.build([(f"{kind} {i}", 0.5 * x / np.abs(x).max()) for i in range(100) for x in [song(kind, i, False)]], d)
                for i in range(80, 300):                                       # 80 to 99 are in the collection
                    if (kind, i) in have: continue
                    x = song(kind, i, True); a = int(np.random.default_rng([20, i]).integers(20 * SR)); (found, step), = v9.ask(C, [16000 * x[a:a + 10 * SR] / np.abs(x).max()]); pickle.dump(((kind, i), {"found": found[:5], "start": a / SR, "bar": C.bar}), out, protocol=5); out.flush()
            print(kind, f"{time.time() - t0:.0f} s", flush=True)
    else:
        D = stored(OUT)
        for kind in KINDS:
            mine, other = ([(k[1], q) for k, q in D.items() if k[0] == kind and (k[1] < 100) == b] for b in (True, False))
            if not other: continue
            top = lambda q: q["found"][0][1] if q["found"] else -99; bad = [(i, q["found"][0][0], round(top(q))) for i, q in other if top(q) >= q["bar"]]; wrong = [i for i, q in mine if any(r[1] >= q["bar"] and r[0] != f"{kind} {i}" for r in q["found"])]
            print(f"{kind}: {len(bad)} of {len(other)} strangers named, highest {np.sort([top(q) for _, q in other])[::-1][:5].round(1).tolist()}, bar {other[0][1]['bar']:.1f}; own song in the collection: right in {sum(q['found'][0][0] == f'{kind} {i}' and top(q) >= q['bar'] for i, q in mine)} of {len(mine)}, another song named beside it in {len(wrong)}; {bad[:6]}")
