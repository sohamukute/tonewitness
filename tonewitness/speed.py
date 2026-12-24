"""Does a recording hold this title at another speed? The three functions of ../tests/v9_speed.py as tested in F25 (b), without what they needed for the test."""
import numpy as np
from scipy import fft
import v9

SR, D, STEP = v9.SR, 10, 1.2e-4
NEAR = np.arange(-41, 42)[20:-20:2], (np.arange(-5, 6) * 8 * v9.FINE)[3:-3]            # speeds and starts around v8's proposal
MORE = np.log(2 * np.log(1.7) / STEP)                                                # nats for all speeds from x0.6 to x1.7


def finer(x, top):
    """Eight times as many samples, nothing above top Hz."""
    n = fft.next_fast_len(len(x) + SR, real=True); X = fft.rfft(x, n); X[int(top * n / SR):] = 0
    return fft.irfft(np.pad(X, (0, 8 * n // 2 + 1 - len(X))), 8 * n)[:8 * len(x)] * 8


def played(o8, start, speed, n):
    return np.interp((start + speed * np.arange(n) / SR) * 8 * SR, np.arange(len(o8)), o8, 0, 0)


def judged(e, o, middle, speed, at, near=NEAR, laws=6):
    """10 s of the recording around its second middle, against the title around its second at. Nats, speed, start in the title."""
    cut = max(0, int((at - speed * (D / 2 + 1)) * SR)); at -= cut / SR
    o8, pad = finer(o[cut:int((at + speed * (D / 2 + 1)) * SR) + cut], min(16000, 16000 / speed)), SR // 4

    def tries(d, ks, starts):
        U, out = v9.phases(e[int((middle - d / 2) * SR):][:int(d * SR)]), []
        for k in ks:
            s = speed * (1 + k * STEP); y = played(o8, at - s * (d / 2 + .25), s, int(d * SR) + 2 * pad)
            out += [(g, k, m, w - pad, c, way) for m in starts for g, w, c, way in v9.judge(U, y, pad + int(m))]
        return sorted(out, key=lambda r: -r[0])
    best = list(dict.fromkeys((k, w) for _, k, _, w, *_ in tries(D / 4, *near)))[:4]
    best = sorted((r for k, w in best for r in tries(D, range(k - 4, k + 5), [w])), key=lambda r: -r[0])[:laws]
    z, k, w, c = max((v9.law(way, c), k, w, c) for _, k, _, w, c, way in best); s = speed * (1 + k * STEP)
    return float(z), float(s * (1 - c)), float(cut / SR + at + s * (w / SR - D / 2))
