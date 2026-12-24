#!/usr/bin/env python3
"""Retrace v8: which song is this a recording of, where in it, and how was it edited?

There are no keys. The strongest peaks of the recording are laid over every song, at every start and with every usual edit,
and counted (v8.c). The best places are then weighed: how much more likely are peaks that meet like this if the recording
comes from this place than if it does not? The table for that is learned from phone recordings (v8_table.json). A song is
named if its evidence is high and well above that of the next song.

usage: python3 v8.py check"""
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter, uniform_filter

import retrace

HERE = Path(__file__).resolve().parent
SR, FPS, B, OCTAVES, FMIN = 32000, 100, 36, 7, 110.0
FREQS = FMIN * 2.0 ** (np.arange(OCTAVES * B) / B)
NEAR_BINS, NEAR_FRAMES, PROM_DB = 9, 11, 3.0            # a peak is the highest of this neighbourhood, and this far above its surroundings
MOST = 13                                               # peaks kept per octave and second

FINE, SLOT, PAD, LONGEST = 3, 0.04, 64, 17.5             # map: rows per bin, s per slot, empty slots around a track, s a query may cover. A hit is within one row and one slot
STRONG = 6                                               # of a track, that many peaks per octave and second stand in the map
COUNTED = np.array([[0, 0, 0, 0, 0, 0], [3, 4, 0, 0, 0, 0], [2, 3, 4, 0, 0, 0], [1, 2, 3, 4, 4, 0],      # which peaks of a query are counted, by octave (down) and rank: those that
                    [1, 2, 3, 3, 4, 4], [1, 2, 2, 3, 4, 4], [1, 2, 3, 3, 4, 4]])                           # tell most in run 1, 40 in 10 s; then 60, 80 and 100 more; 0 never
COUNTED = np.pad(COUNTED, ((0, 0), (0, MOST - 6)))
PASS = (2.0, 5.0, 6.0, 0.0)                              # nats an edit of a song needs after each of these four runs

WEIGHED = 50                                             # of the 100 best places that many are weighed
ABOVE, TIMES, MORE, SAME = 7.0, 1.8, 14.0, 0.5           # when a song may be named, see Catalogue.name

DT, DK, RANK = np.array([0, .005, .01, .015, .02, .03, .04]), np.array([0, .1, .2, .3, .45, .6, .8]), np.array([0, 1, 2, 3, 5, 8, 13])
CLEAR = np.array([.05, .1, .2, .4, .8, 1.6, 3.2])       # how clearly a recording may show its song, against the average one


def decode(path):
    return retrace.decode(path, SR)


def spectrum(x):
    """Constant-Q spectrogram in dB, bins x frames of 10 ms. A Gaussian band-pass one bin wide around every bin: a change of speed only shifts and stretches it."""
    hop, pad = SR // FPS, SR // 2
    frames = fft.next_fast_len((len(x) + 2 * pad) // hop + 1)
    n = frames * hop
    X, df, S = fft.rfft(np.pad(np.asarray(x, np.float32), (pad, n - pad - len(x)))), SR / n, np.empty((len(FREQS), frames), np.float32)
    for i, f in enumerate(FREQS):
        s = f * (2 ** (1 / B) - 1)
        lo, hi = int((f - 4 * s) / df), int((f + 4 * s) / df) + 1
        u = fft.next_fast_len(-(-(hi - lo) // frames))
        band = X[lo:hi] * np.exp(-0.5 * ((np.arange(lo, hi, dtype=np.float32) - np.float32(f / df)) * np.float32(df / s)) ** 2)
        S[i] = np.abs(fft.ifft(band, frames * u, norm="forward")).reshape(frames, u).mean(1)
    return 20 * np.log10(S[:, pad // hop: pad // hop + len(x) // hop] + 1e-12)


def peaks(x):
    """The MOST most prominent peaks of every octave and second: rows time in s, bin, octave, rank. Sorted by time."""
    S = spectrum(x)
    if S.shape[1] < 3:
        return np.zeros((4, 0), np.float32)
    prom = S - uniform_filter(S, (2 * NEAR_BINS + 1, 4 * NEAR_FRAMES + 1))
    top = (S == maximum_filter(S, (NEAR_BINS, NEAR_FRAMES))) & (prom > PROM_DB) & (S > S.max() - 60)
    top[[0, -1], :] = top[:, [0, -1]] = False
    k, f = np.nonzero(top)
    t = (f + 0.5 + retrace._vertex(S[k, f - 1], S[k, f], S[k, f + 1])) / FPS
    b = k + retrace._vertex(S[k - 1, f], S[k, f], S[k + 1, f])
    o, cell = k // B, f // FPS * OCTAVES + k // B
    i = np.lexsort((-prom[k, f], cell))
    rank = np.empty(len(i), int)
    rank[i] = np.arange(len(i)) - np.searchsorted(cell[i], cell[i])
    i = np.argsort(t, kind="stable")
    i = i[rank[i] < MOST]
    return np.stack([t[i], b[i], o[i], rank[i]]).astype(np.float32)


# ---- evidence: a log likelihood ratio in nats

def meet(q, s, start, speed=1.0, shift=0.0, far=DT[-1]):
    """Peaks of the query and of the song that nearly meet: their indices, and by how much the song's is late (s) and high (bins)."""
    t = start + speed * q[0]
    i, j = np.searchsorted(s[0], t - far), np.searchsorted(s[0], t + far)
    n = j - i
    a = np.repeat(np.arange(len(t)), n)
    e = np.repeat(i - np.cumsum(n) + n, n) + np.arange(n.sum())
    d = s[1][e] - q[1][a] + shift
    ok = np.abs(d) < DK[-1]
    a, e = a[ok], e[ok]
    return a, e, s[0][e] - t[a], d[ok]


def cells(q, s, a, e, dt, dk):
    """Where a meeting stands in the three tables: octave; ranks of both peaks; how well they meet."""
    of = lambda edges, x: np.searchsorted(edges, x, "right") - 1
    return np.stack([q[2][a].astype(int), OCTAVES + of(RANK, q[3][a]) * 6 + of(RANK, s[3][e]), OCTAVES + 36 + np.minimum(of(DT, np.abs(dt)), 5) * 6 + np.minimum(of(DK, np.abs(dk)), 5)])


class Table:
    def __init__(self, w, per_s):
        self.w, self.per_s = np.asarray(w), per_s       # log odds, true meetings against chance ones; true meetings a second in an average recording

    def ratio(self, c):
        """True meetings over chance ones, for each cell."""
        return np.maximum(np.exp(self.w[c].sum(0)) - 1, 0)

    def nats(self, r, seconds):
        """Chance plus some of the signal, against chance alone. How clear the recording is stays open."""
        v = np.log1p(CLEAR[:, None] * r).sum(1) - CLEAR * self.per_s * seconds
        return v.max() + np.log(np.mean(np.exp(v - v.max())))


def closer(table, q, s, start, speed, shift, free=True):
    """The counter's steps are coarse. The start, and one of five speeds next to this one, on which most of the peaks around this place agree, by the votes of their log odds."""
    a, e, dt, dk = meet(q, s, start, speed, shift, 0.14)
    w, t, best = np.log1p(table.ratio(cells(q, s, a, e, np.full(len(a), 0.006), dk))), q[0][a], (0.0, start, speed)
    for d in np.arange(-2, 3) * 0.004 * speed if free and len(a) else (0.0,):
        v = np.convolve(np.bincount(((dt - d * (t - 5) + 0.25) / 0.01).astype(int).clip(0, 50), w, 51), (1, 2, 1), "same")
        x = int(v.argmax())
        best = max(best, (float(v[x]), start + (x + 0.5) * 0.01 - 0.25 - 5 * d, speed + d))
    return best


def settle(table, q, s, dur, start, speed=1.0, shift=0.0, free=True, rounds=5):
    """Moves a place to where the peaks meet best. Returns its evidence, start, speed and shift."""
    for _ in range(rounds):
        a, e, dt, dk = meet(q, s, start, speed, shift)
        r = table.ratio(cells(q, s, a, e, dt, dk))
        w = r / (1 + r)
        n = w.sum()
        if n < 3:
            break
        t, late, slope = q[0][a], (w * dt).sum() / n, 0.0
        m = (w * t).sum() / n
        if free and n > 8:
            slope = (w * (t - m) * dt).sum() / max((w * (t - m) ** 2).sum(), 1e-9)
            shift -= (w * dk).sum() / n
        start, speed = start + late - slope * m, speed + slope
    a, e, dt, dk = meet(q, s, start, speed, shift)
    over = min(start + speed * dur, float(s[0][-1]) if len(s[0]) else 0.0) - max(start, 0.0)
    return table.nats(table.ratio(cells(q, s, a, e, dt, dk)), max(over / speed, 0.0)), start, speed, shift


def starts(table, q, s, speed, shift, most=3):
    """The places of a song that suit the query best at this speed and shift: every pair of peaks of about one pitch votes for a start with its log odds."""
    o = np.argsort(s[1])
    k, at = s[1][o], q[1] - shift
    i, j = np.searchsorted(k, at - 0.45), np.searchsorted(k, at + 0.45)
    n = j - i
    a = np.repeat(np.arange(len(at)), n)
    e = o[np.repeat(i - np.cumsum(n) + n, n) + np.arange(n.sum())]
    c = cells(q, s, a, e, np.full(len(a), 0.006), s[1][e] - at[a])
    step, back = 0.02, 2 * LONGEST                                                              # a query may be sped up to 1.7 times: 17.5 s of it cover 30 s
    x = np.floor((s[0][e] - speed * q[0][a] + back) / step).astype(np.int64)
    v = np.bincount(x, np.log1p(table.ratio(c)), int((s[0][-1] + back) / step) + 2) if len(x) else np.zeros(3)
    v = np.convolve(v, (1, 1, 1), "same")
    out = []
    for _ in range(most):
        x = int(v.argmax())
        out.append((x + 0.5) * step - back)
        v[max(x - 5, 0):x + 6] = 0
    return out


def alike(table, p, r, a, b, dur):
    """Do two places hold the same sound? The share of the strong peaks of song p at place a that song r has too at place b. A place is start, speed, shift."""
    x = p[:, (p[0] >= a[0]) & (p[0] < a[0] + a[1] * dur) & (p[2] > 0) & (p[3] < 4)]
    if x.shape[1] < 20:
        return 0.0
    x = np.stack([(x[0] - a[0]) / a[1], x[1] + a[2], x[2], x[3]])                                # as a recording of it would show them
    at = settle(table, x, r, dur, *b)[1:]
    i, _, dt, dk = meet(x, r, *at)
    return len(np.unique(i[(np.abs(dt) < 0.01) & (np.abs(dk) < 0.2)])) / x.shape[1]


# ---- the search

def library():
    c, so = HERE / "v8.c", HERE / "data" / "v8.so"
    if not so.exists() or so.stat().st_mtime < c.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def edits():
    """The usual edits: kind, speed, shift in bins. Speed up to 9 semitones and pitch up to 7 either way, tempo by up to a half."""
    out = [(0, 1.0, 0.0)] + [(1, 2 ** (j * 2 / 3 / B), j * 2 / 3) for j in range(-40, 41) if j] + [(2, float(np.exp(j / 50)), 0.0) for j in range(-21, 22) if j]
    return np.array(out + [(3, 1.0, j * 2 / 3) for j in range(-32, 33) if j])


class Map:
    """Tracks of about the same length, as bits. The lowest octave is left out: it says nothing through a phone."""

    def __init__(self, tracks, lib):
        self.names, self.rows, self.lib = list(tracks), (OCTAVES - 1) * B * FINE + 2, lib
        ends = np.array([float(p[0][-1]) if p.shape[1] else 0.0 for p in tracks.values()])
        self.starts = -(-(int(ends.max() / SLOT) + PAD) // 512) * 4                             # words, a bit for every second slot
        self.words = self.starts + int(LONGEST / SLOT) // 128 + 6
        assert self.starts <= 1024, "a track is longer than an hour"
        self.map = np.zeros((len(tracks), self.rows, 2, self.words), np.uint64)
        for m, p in zip(self.map, tracks.values()):
            p = p[:, (p[3] < STRONG) & (p[2] > 0)]
            self.call("draw", m, self.rows, self.words, p.shape[1], *self.place(p[0], p[1]))
        self.share = np.ascontiguousarray((np.bitwise_count(self.map).sum((2, 3)) * SLOT / np.maximum(ends, 1.0)[:, None]).astype(np.float32))

    def call(self, name, *args):
        getattr(self.lib, name)(*(a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else ctypes.c_int64(a) for a in args))

    def place(self, t, k, pad=PAD):
        """Row and slot of peaks."""
        return tuple(np.ascontiguousarray(v, np.int32) for v in (np.floor((np.asarray(k, float) - B) * FINE) + 1, np.floor(np.asarray(t, float) / SLOT) + pad))

    def scan(self, q, E, runs=4):
        """For each track and kind of edit: how surprising its highest count is, in nats, and the start, speed and shift that give it. -1: not counted to the end."""
        run = COUNTED[q[2].astype(int), q[3].astype(int)]
        i = np.argsort(run, kind="stable")
        q, run = q[:, i[(run[i] > 0) & (run[i] <= runs)]], np.sort(run[(run > 0) & (run <= runs)])
        row, slot = self.place(q[0] * E[:, 1:2], q[1] - E[:, 2:], 0)
        row[(row < 0) | (row >= self.rows) | (slot >= int(LONGEST / SLOT))] = -1
        kinds = int(E[:, 0].max()) + 1
        best, what, self.worked = np.zeros((len(self.names), kinds), np.float32), np.zeros((len(self.names), kinds, 2), np.int32), np.zeros(1, np.int64)
        i32 = lambda v: np.ascontiguousarray(v, np.int32)
        self.call("scan", self.map, self.share, len(self.names), self.rows, self.words, self.starts, q.shape[1], runs, i32(np.searchsorted(run, np.arange(1, runs + 1), "right")),
                  np.array(PASS[:runs], np.float32), len(E), row, slot, i32(E[:, 0]), kinds, best, what, self.worked)
        e = what[:, :, 0]
        return best, (what[:, :, 1] - PAD) * SLOT, E[e, 1], E[e, 2]


class Catalogue:
    def __init__(self, tracks, table=None):
        """tracks: name -> peaks()."""
        self.tracks, self.lib = tracks, library()
        self.table = table or Table(**json.loads((HERE / "v8_table.json").read_text()))
        length = {n: float(p[0][-1]) if p.shape[1] else 0.0 for n, p in tracks.items()}
        groups = {}
        for n in sorted(tracks, key=length.get):                                                # tracks of like length share a map: no space for the longest one in all
            groups.setdefault(int(np.ceil(np.log(max(length[n], 10.0) / 10) / np.log(1.25))), {})[n] = tracks[n]
        self.maps = [Map(g, self.lib) for g in groups.values()]
        self.places = np.log(len(edits()) * sum(length.values()) / SLOT / 2)                         # in nats: how many places a search looks at

    def search(self, q, dur, keep=100):
        """Songs that may be in a recording with peaks q, best first: name, nats, start in s, speed, shift in bins."""
        found, E = [], edits()
        often = np.log(np.bincount(E[:, 0].astype(int)))                                        # of 80 speeds one is high by chance more often than of one
        for m in self.maps:
            best, *place = m.scan(q, E)
            z = np.where(best > 0, best - often, -99)
            for i in np.argsort(-z, axis=None)[:keep]:
                i = np.unravel_index(i, z.shape)
                if z[i] > -99:
                    found.append((float(z[i]), m.names[i[0]], int(i[1]), *(float(p[i]) for p in place)))
        near, out = [], {}
        for _, n, kind, start, speed, shift in sorted(found, reverse=True)[:keep]:
            near.append((*closer(self.table, q, self.tracks[n], start, speed, shift, kind > 0), shift, kind > 0, n))
        self.near = sorted(near, reverse=True)

        def weigh(n, at, speed, shift, free):
            r = settle(self.table, q, self.tracks[n], dur, at, speed, shift, free)
            if n not in out or r[0] > out[n][0]:
                out[n] = (*map(float, r), speed, shift, free)

        for _, start, speed, shift, free, n in self.near[:WEIGHED]:
            weigh(n, start, speed, shift, free)
        for n in sorted(out, key=lambda n: -out[n][0])[:6]:                      # music repeats itself: the best songs are searched for a better start
            for at in starts(self.table, q, self.tracks[n], *out[n][4:6]):
                weigh(n, at, *out[n][4:])
        return sorted(((n, *r[:4]) for n, r in out.items()), key=lambda r: -r[1])

    def name(self, found, dur):
        """The song that may be named, or None. Its evidence must be ABOVE the places searched, and beat TIMES that of every other song by MORE, unless that
        song holds the same sound. Songs in one key or beat meet more often than by chance, so the lead over the next song counts most."""
        if not found or found[0][1] < self.places + ABOVE:
            return None
        n, nats, *at = found[0]
        for m, y, *b in found[1:]:
            if nats < TIMES * y + MORE and alike(self.table, self.tracks[n], self.tracks[m], at, b, dur) < SAME:
                return None
        return n


def check():
    """The counter against a slow count, and one of each kind of edit found, on made-up tracks."""
    rng = np.random.default_rng(0)

    def track(d):
        n = int(60 * d)
        k = rng.uniform(0, OCTAVES * B, n)
        return np.stack([np.sort(rng.uniform(0, d, n)), k, k // B, rng.integers(0, 9, n)]).astype(np.float32)

    T = {str(i): track(d) for i, d in enumerate((30, 60, 12, 45))}
    M, E = Map(T, library()), edits()
    s, a = T["1"], 7.0
    for kind, speed, shift in ((0, 1.0, 0.0), (1, 1.19, B * np.log2(1.19)), (2, 0.88, 0.0), (3, 1.0, -11.2)):
        ok = (s[0] > a) & (s[0] < a + 10 * speed) & (rng.random(s.shape[1]) < 0.5)
        k = s[1][ok] + shift
        q = np.stack([(s[0][ok] - a) / speed, k, np.clip(k // B, 0, OCTAVES - 1), s[3][ok]]).astype(np.float32)
        best, start, sp, sh = M.scan(q, E)
        i = np.unravel_index(best.argmax(), best.shape)
        assert i == (1, kind) and abs(sp[i] / speed - 1) < 0.011 and abs(sh[i] - shift) < 0.4 and abs(start[i] - a) < 0.1, (i, sp[i], sh[i], start[i])
        n, nats, *at = Catalogue(T).search(q, 10.0)[0]
        assert n == "1" and nats > 50 and np.all(np.abs(np.subtract(at, (a, speed, shift))) < (0.02, 0.003, 0.1)), (n, nats, at)
        q = q[:, COUNTED[q[2].astype(int), q[3].astype(int)] > 0]
        for r, p in enumerate(T.values()):
            if best[r, kind] < 0:                                                               # the counter gave up on it early
                continue
            bits, p = np.zeros((M.rows + 2, M.words * 128), int), p[:, (p[3] < STRONG) & (p[2] > 0)]
            for x, y in zip(*M.place(p[0], p[1])):
                bits[max(x - 1, 0):x + 2, y - 1:y + 2] = 1
            hits = [(x, y) for x, y in zip(*M.place(q[0] * sp[r, kind], q[1] - sh[r, kind], 0)) if 0 <= x < M.rows]
            v, mean = sum(bits[x, y:y + M.starts * 128:2] for x, y in hits), 1e-3 + sum(bits[x].sum() for x, _ in hits) * SLOT / float(T[str(r)][0][-1])
            z = v.max() * np.log(v.max() / mean) - v.max() + mean
            assert abs(z - best[r, kind]) < 0.01 and 2 * v.argmax() == round(start[r, kind] / SLOT) + PAD, (r, kind, z, best[r, kind])
    none = np.zeros((4, 0), np.float32)
    C = Catalogue(T | {"silent": none})
    assert C.name(C.search(none, 10.0), 10.0) is None and C.name(C.search(q[:, :5], 1.0), 1.0) is None and peaks(np.zeros(SR)).shape == (4, 0) == peaks(np.zeros(9)).shape
    print("the counter agrees with a slow count, and the search tells each kind of edit")


if __name__ == "__main__":
    check()
