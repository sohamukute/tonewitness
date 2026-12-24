"""The clocks of the Athens recordings once more, a look and no test. f30_clock.py took the slope over ten seconds, and a jump inside them blurs it. Here only stretches of at least 8 s without a jump count; each gets a straight line.
usage: python3 tests/f30_clock2.py low mid high       writes results/f30/f30_clock2.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import v10_new as N, numpy as np
from scipy import signal
from scipy.io import wavfile

A, C, R = N.answers("athens"), N.collection("small"), {}; number = {s[0]: m for m, s in enumerate(C.songs)}
for level in sys.argv[1:]:
    r, X = wavfile.read(N.ATHENS / f"recordings__{level}_t.wav", mmap=True); E = N.borders() / r; f = np.fft.rfftfreq(16 * r, 1 / r); f = (np.fft.rfftfreq(4 * r, 1 / r) > 200); drift, jumps, heard, apart = [], [], 0, []
    for m, n in enumerate(N.PLAYED):
        o = "athens " + n; zero = float(np.median([E[m] + d["at"] - d["found"][0][2] for k, d in A.items() if k[:2] == (level, 10) and k[2] == m and d["found"] and d["found"][0][0] == o])); y = signal.resample_poly(C.song(number[o]).astype(np.float32), 1, 4); t, ms = [], []
        for s in np.arange(5.0, len(y) / r - 8, 1.0):
            x, q = X[int((zero + s) * r):][:2 * r].astype(float), y[int(s * r):][:2 * r].astype(float); a, b = np.fft.rfft(x, 4 * r), np.fft.rfft(q, 4 * r); c = np.fft.irfft(a * b.conj() / (np.abs(a * b) + 1e-9) * f, 16 * r); c = np.r_[c[-3200:], c[:3200]]; p = int(np.abs(c).argmax())
            if abs(c[p]) > 7 * c.std(): t.append(s); ms.append((p - 3200) / 32)
        t, ms = np.array(t), np.array(ms); heard += len(t); cut = np.flatnonzero((np.abs(np.diff(ms)) > 3) | (np.diff(t) > 3)) + 1; runs = [q for q in np.split(np.arange(len(t)), cut) if len(q) >= 8]
        for q in runs: drift.append((len(q), 1000 * float(np.polyfit(t[q], ms[q], 1)[0])))
        for q, w in zip(runs, runs[1:]):
            if t[w[0]] - t[q[-1]] <= 3: jumps.append(float(ms[w[0]] - ms[q[-1]])); apart.append(float(t[w[0]] - t[q[0]]))
    w, v = np.array(drift).T; i = np.argsort(v); mid = lambda share: float(v[i][np.searchsorted(np.cumsum(w[i]), share * w.sum())]); R[level] = dict(seconds=heard, stretches=len(v), drift=mid(.5), low=mid(.1), high=mid(.9), jumps=len(jumps), jump=float(np.median(jumps)) if jumps else None, apart=float(np.median(apart)) if apart else None, whole=mid(.5) + (1000 * sum(jumps) / heard if jumps else 0)); print(level, R[level], flush=True)
(N.HERE / "results/f30/f30_clock2.json").write_text(json.dumps(R, indent=1))
