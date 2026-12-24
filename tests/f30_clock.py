"""Do the Athens recordings run on the clock of the songs they hold? A look, no test. For every second the exact arrival of the song, from the phases of 2 s (200 to 4,000 Hz) against the clean song, around the place that version 10 found.
The slope between neighbouring seconds gives the drift, sudden changes the jumps. usage: python3 tests/f30_clock.py LEVEL      (low, mid, high) writes results/f30/f30_clock_LEVEL.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import v10_new as N, numpy as np
from scipy import signal
from scipy.io import wavfile

level = sys.argv[1]; r, X = wavfile.read(N.ATHENS / f"recordings__{level}_t.wav", mmap=True); E = N.borders() / r; A, C, out = N.answers("athens"), N.collection("small"), []; number = {s[0]: m for m, s in enumerate(C.songs)}; f = np.fft.rfftfreq(4 * r, 1 / r) > 200
for m, n in enumerate(N.PLAYED):
    o = "athens " + n; zero = float(np.median([E[m] + d["at"] - d["found"][0][2] for k, d in A.items() if k[:2] == (level, 10) and k[2] == m and d["found"] and d["found"][0][0] == o])); y = signal.resample_poly(C.song(number[o]).astype(np.float32), 1, 4); t, ms = [], []
    for s in np.arange(5.0, len(y) / r - 8, 1.0):
        x, q = X[int((zero + s) * r):][:2 * r].astype(float), y[int(s * r):][:2 * r].astype(float); a, b = np.fft.rfft(x, 4 * r), np.fft.rfft(q, 4 * r); c = np.fft.irfft(a * b.conj() / (np.abs(a * b) + 1e-9) * f, 4 * r); c = np.r_[c[-800:], c[:800]]; p = int(np.abs(c).argmax())
        if abs(c[p]) > 7 * c.std(): t.append(s); ms.append((p - 800) / 8)
    t, ms = np.array(t), np.array(ms); near = np.diff(t) == 1; d = np.diff(ms)[near]; i = np.arange(len(t) - 10); lag = [(ms[j + 10] - ms[j]) / (t[j + 10] - t[j]) for j in i if t[j + 10] - t[j] < 14]
    out.append(dict(song=n, seconds=len(t), drift=round(float(np.median(lag)) * 1000), step=round(float(np.median(np.abs(d))), 2), jumps=int(np.sum(np.abs(d) > 6)), jump=round(float(np.median(d[np.abs(d) > 6])), 1) if (np.abs(d) > 6).any() else None, spread=round(float(np.percentile(ms, 95) - np.percentile(ms, 5)), 1))); print(level, out[-1], flush=True)
(N.HERE / f"results/f30/f30_clock_{level}.json").write_text(json.dumps(out)); print(level, "drift, middle of the songs:", np.median([q["drift"] for q in out]), "millionths; jumps", sum(q["jumps"] for q in out), "in", sum(q["seconds"] for q in out), "s")
