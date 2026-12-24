"""Does the phase know a song that is stored as another file? Two songs are in SD-RR twice, as two uploads of the same recording (392 and 521, 223 and 604). No test: F19's stored answers, read again.
usage: python3 tests/v9_twins.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["versions", "tests"]
import v9, v9_bench as B
from sdrr8 import stored

PAIRS, OUT = (("392", "521"), ("223", "604")), Path("results/v9/v9_twins.json")

if __name__ == "__main__":
    C, rows, files = v9.Collection(B.DIR), [], []; N = [s[0] for s in C.songs]
    for a, b in PAIRS:
        x, y = (np.asarray(C.song(N.index(q))[:v9.SR * 100], np.float64) for q in (a, b)); n = min(len(x), len(y)); x, y = x[:n], y[:n]
        c = np.fft.irfft(np.fft.rfft(x, 2 * n) * np.conj(np.fft.rfft(y, 2 * n))); k = int(np.argmax(c)); k -= 2 * n * (k > n)
        x, y = (x[k:], y[:n - k]) if k >= 0 else (x[:n + k], y[-k:]); r = x - (x @ y) / (y @ y) * y; files.append([a, b, k, 10 * np.log10(r @ r / (x @ x))])
        for which in ("new", "closed"):
            for q, d in stored(B.rows("ask", which, 10.0)).items():
                if d["clip"] in (a, b): F = {f[0]: f[1] for f in d["found"]}; rows.append([q, F.get(d["clip"]), F.get(b if d["clip"] == a else a)])
    OUT.write_text(json.dumps({"files": files, "rows": rows}))
    for f in files: print(f"{f[0]} and {f[1]}: {f[2]} samples apart, after taking one from the other {f[3]:.1f} dB are left")
    for q, own, other in rows: print(q, "own file", round(own, 1), "nats, other file", round(other, 1))
