"""Retrace v10: v9 with another last step. v9 looks for the place with keys, and in noise or in one second of sound nearly all keys break, although the
judge would still know the song (F24, red). When the keys fail, v10 asks the judge's own first question, one free number for each band, at every place of
every song: the correlation of the recording's phases with the song, by Fourier transform along time. Keys, judge and bar are those of v9:
    v9.ask(collection, recordings, v10.Everywhere())"""
import ctypes
import subprocess
from pathlib import Path
import numpy as np
from scipy import fft
import v9
from v9 import EDGES, HOP, MOST, SR, W

HERE = Path(__file__).parent


def library():
    so = HERE / "data" / "v10.so"
    if not so.exists() or so.stat().st_mtime < max((HERE / f).stat().st_mtime for f in ("v10.c", "v9.c")):
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "v10.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


class Everywhere:
    N = 8192                                                                          # frames of 1/64 s in one transform, as in v10.c: songs up to 128 s
    LONG, EVERY = 5.0, 4                                                              # recordings of more than LONG seconds hold enough in every fourth band
    CLOCKS = -3e-5, 0.0, 3e-5                                                         # how much faster the player's clock may run than the phone's

    def __init__(self):
        self.lib = library()
        self.lo, self.hi, self.f, _ = v9.bins(W)
        self.part = (np.searchsorted(EDGES, self.f, "right") - 1).astype(np.int32)

    def recording(self, x, every):
        """Transform of its phases for each clock, bands x N, and its number of frames. In 2.5 s no clock runs far enough to matter."""
        X = v9.frames(np.asarray(x), HOP, self.lo, self.hi)[:, ::every].T
        u, t = X / (np.abs(X) + 1e-9), np.arange(X.shape[1]) * HOP / SR
        return [fft.fft((u * np.exp(2j * np.pi * d * self.f[::every, None] * t)).astype(np.complex64), self.N).conj() for d in (self.CLOCKS if len(x) > 2.5 * SR else (0.0,))], len(t)

    def song(self, y, every):
        """Transform of its spectra, bands x N, and their running energy."""
        S = np.ascontiguousarray(v9.frames(y, HOP, self.lo, self.hi)[:, ::every].T)
        e = np.zeros((len(S), S.shape[1] + 1))
        np.cumsum(S.real ** 2 + S.imag ** 2, axis=1, out=e[:, 1:], dtype=np.float64)
        return fft.fft(S, self.N), e

    def weights(self, e, n):
        """One over n times the song's energy under the recording, for each start, filled up to a multiple of 8."""
        E = (e[:, n:] - e[:, :-n]).astype(np.float32)
        w = np.zeros((len(E), -(-E.shape[1] // 8) * 8), np.float32)
        w[:, :E.shape[1]] = 1 / (n * (E + 1e-3 * E.max(1, keepdims=True) + 1e-3))
        return w, E.shape[1]

    def nats(self, Q, F, w, starts, n, every):
        """For each start in the song, the best over the clocks."""
        p, l, best, part = lambda a: a.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64, 0, self.part[::every].copy()
        K = np.bincount(part)[:, None]
        for q in Q:
            out = np.zeros((len(K), w.shape[1]), np.float32)
            self.lib.everywhere(p(q), p(F), p(w), l(len(F)), l(w.shape[1]), l(starts), ctypes.c_float(n), ctypes.c_float(MOST), p(part), p(out))
            r = np.maximum(out[:, :starts] / K, 1)
            best = np.maximum(best, ((r - 1 - np.log(r)) * K).sum(0))
        return best

    def places(self, collection, xs, most=60, each=3, leave=None):
        """For each recording of xs the best places of the collection: song, sample. At most `each` in one song, none in the songs of leave."""
        every = self.EVERY if min(map(len, xs)) > self.LONG * SR else 1
        Q, best = [self.recording(x, every) for x in xs], [[] for _ in xs]
        for m in range(len(collection.songs)):
            F, e = self.song(collection.song(m), every)
            w = {n: self.weights(e, n) for n in {n for _, n in Q} if n < e.shape[1]}
            for b, (q, n), no in zip(best, Q, leave or [()] * len(xs)):
                if m in no or n not in w:
                    continue
                T = self.nats(q, F, *w[n], n, every)
                for _ in range(min(each, len(T))):
                    s = int(T.argmax())
                    b.append((float(T[s]), m, s * HOP))
                    T[max(s - 2, 0):s + 3] = -1
        return [[(m, s) for _, m, s in sorted(b, reverse=True)[:most]] for b in best]


def check():
    """The C part against the plain sum, and a made-up song with a room, noise and a wrong clock: the place is found, among others."""
    rng, E = np.random.default_rng(0), Everywhere()
    songs = [np.concatenate([np.convolve(rng.normal(size=4000), np.hanning(40))[:4000] * rng.uniform(.1, 1) for _ in range(160)]).astype(np.float32) * 900 for _ in range(6)]     # 20 s each
    C = type("C", (), dict(songs=[[str(i), 0, len(y)] for i, y in enumerate(songs)], song=lambda self, m: songs[m]))()
    for d, ppm, noise in ((1.0, 0, 1.0), (5.0, 30, 4.0)):
        at = 7.3 + np.arange(int(d * SR)) / SR * (1 + ppm * 1e-6)
        x = np.interp(at * SR, np.arange(len(songs[4])), songs[4])
        x = np.convolve(x, rng.normal(size=3000) * np.exp(-np.arange(3000) / 500))[:len(x)]
        x = x / x.std() + noise * rng.normal(size=len(x))
        m, s = E.places(C, [x])[0][0]
        assert m == 4 and abs(s / SR - 7.3) < 0.02, (d, m, s / SR)
    every, x, y = 4, x[:SR], songs[2]
    (q, *_), n = E.recording(x, every); F, e = E.song(y, every); w, starts = E.weights(e, n); T = E.nats([q], F, w, starts, n, every)
    U = v9.frames(x, HOP, E.lo, E.hi)[:, ::every]; U, Y = U / (np.abs(U) + 1e-9), v9.frames(y, HOP, E.lo, E.hi)[:, ::every]
    r = np.stack([np.abs((U.conj() * Y[s:s + n]).sum(0)) ** 2 for s in range(starts)]) * w[:, :starts].T
    g = np.minimum(-np.log1p(-np.minimum(r, .9999999)) * np.maximum(n / np.maximum(r.mean(0) * n, 1.045) - 1, 0), MOST)
    K = np.bincount(E.part[::every]); a = np.maximum(np.stack([g[:, E.part[::every] == p].sum(1) for p in range(len(K))], 1) / K, 1)
    assert np.abs(((a - 1 - np.log(a)) * K).sum(1) - T).max() < 1e-2, "C part"
    print("checks pass")


if __name__ == "__main__":
    check()
