"""v9: names a recording by the phase of its sound.

A room, a loudspeaker and a microphone multiply every narrow frequency band by one number that stays the same. So the step of the phase from one
moment to a later one is the same in the song and in the recording of it, however bad the sound is, and noise only blurs it.

  1. keys    bin and J steps of the phase, each rounded to a quarter turn, look up places of songs
  2. judge   at the best places: one free number for each of 402 bins, and how well it explains the recording. If the song is not there, the
             answer follows a known law, so the evidence is in nats and needs no learned threshold. Notes that last, beats that come back and
             drum hits that fill many bins are counted once
  3. scan    if no place is sure: the test of 2, coarse, at every place of every song

usage: python3 v9.py            a check on made-up sound"""
import ctypes
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d
from scipy.special import gammaincc, gammaln, logsumexp

HERE = Path(__file__).resolve().parent
SR, W, HOP, FINE = 32000, 1000, 500, 125                       # frames of 1/32 s, 32 Hz a bin; steps of 1/64 s, in the fine places 1/256 s
LO, HI = 9, 312                                                # bins of the keys: 288 to 9,984 Hz
J, PER_S = 5, 200                                              # steps in a key; keys of a song for every second
LOUD, GAIN = (0.8, 0.9, 0.95), (-2.5, -1.5, -0.5)              # a recording asks with the loudest cells of each bin; what louder ones add, in nats
PATCH = (4, 16)                                                # bins and steps of 1/128 s that vote once for a place
LONG = 4000                                                    # the judge's long frames, 1/8 s: more of the room's echo fits in, and the start may be 8 ms off
EDGES = np.array([150, 300, 600, 1200, 2400, 4800, 13000])     # bands of the judge, 160 to 13,000 Hz: one song may show only below, another only above
MOST = 8.0                                                     # nats one bin can give
SHARES = np.array([0, .0005, .0015, .005, .015, .05, .15, .4, .8])                      # how much of the recording's sound may come from the song
DRIFT = np.arange(-60, 61, 4) * 1e-6                           # two clocks never agree
SURE = 7.0                                                     # nats beyond the number of places: 1 wrong name in 1,000 recordings


@lru_cache
def library():
    """v9.c, built when it is new."""
    so = HERE / "data/v9.so"
    if not so.exists() or so.stat().st_mtime < (HERE / "v9.c").stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "v9.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


@lru_cache
def window(w):
    return np.hanning(w + 1)[:-1].astype(np.float32)


@lru_cache
def bins(w):
    """The judge's bins in frames of w samples: the first, the one after the last, their frequencies, and how many there are in each band."""
    a, z = 160 * w // SR, (13000 * w - 1) // SR + 1
    f = np.arange(a, z) * SR / w
    return a, z, f, np.bincount(np.searchsorted(EDGES, f, "right") - 1)


def frames(x, hop, a, z, w=W):
    """Spectra of x, frames of w samples x bins a to z."""
    return fft.rfft(np.lib.stride_tricks.sliding_window_view(x, w)[::hop].astype(np.float32) * window(w), axis=1)[:, a:z]


def code(S, t, k, step):
    """The key of cells: quarter turns from frame t to t + step, t + 2 step, ... in bin k, two bits each, and the bin."""
    a, key = S[t, k].conj(), k.astype(np.uint32)
    for j in range(1, J + 1):
        p = S[t + j * step, k] * a
        key = key << 2 | (p.real < 0).astype(np.uint32) << 1 | (p.imag < 0)
    return key


def keys(y):
    """The loudest cells of each second of a song, loud against the middle of their bin and in all of the key's frames: key, frame."""
    S = frames(y, HOP, LO, HI)
    m, L = len(S) - J, np.abs(S)
    if m < 1:
        return np.zeros(0, np.uint32), np.zeros(0, np.int64)
    L /= np.median(L, 0) + 1e-3 * L.max() + 1e-9
    low = L[:m].copy()
    for j in range(1, J + 1):
        np.minimum(low, L[j:m + j], out=low)
    out, s = [], SR // HOP
    for a in range(0, m, s):
        c = low[a:a + s].ravel()
        n = min(PER_S * len(low[a:a + s]) // s, len(c) - 1)
        i = np.argpartition(-c, n)[:n]
        out.append(i[c[i] > 0] + a * low.shape[1])
    t, k = np.divmod(np.concatenate(out), low.shape[1])
    return code(S, t, k, 1), t


def bound(g, K):
    """Nats: -ln of a bound on the chance of the evidence g of each bin (bins first; K of them in each band), if there is nothing. Chernoff's bound
    for each band, neighbouring bins counted as half; then the chance of the sum of B such exponents."""
    K = K.reshape(-1, *[1] * (g.ndim - 1))
    r = np.maximum(np.add.reduceat(np.minimum(g, MOST), K.ravel().cumsum() - K.ravel(), axis=0) / K, 1)
    T = np.maximum(((r - 1 - np.log(r)) * K).sum(0) / 1.94, 1e-9)
    j = np.arange(len(K)).reshape(K.shape)
    return T - logsumexp(j * np.log(T) - gammaln(j + 1), axis=0)


def power(p):
    return p.real ** 2 + p.imag ** 2


def one(z, e, n, v=1.045):
    """Evidence of each bin if its number stays the same: z the power of the sum of its n products of the recording's phase and the song, e the song's energy,
    v how much repeated sound adds to it by chance (1.045: only that frames overlap by half)."""
    return -np.log1p(-np.minimum(z / (n * e + 1e-3), 0.999999)) * np.maximum(n / v - 1, 0)


def many(q, e, v=1.045):
    """The same if the number may change every quarter of a second (axis 1), because the phone or a person moves: q the sum of the powers of the quarters."""
    k = e.sum(1) ** 2 / ((e ** 2).sum(1) + 1e-9) + 1e-9
    return -np.log(gammaincc(k, k * q / (e.sum(1) + 1e-3) / v) + 1e-300)


def lags(x, n):
    """Sums over t of x[t] conj(x[t + p]) for p = 0 to n - 1, for each bin."""
    N = fft.next_fast_len(2 * n - 1)
    return fft.ifft(power(fft.fft(x, N, axis=0)), axis=0).conj()[:n]


def repeats(u, Y):
    """What two unrelated sounds can have in common by repeating themselves: a note lasts, a beat comes back, and then many frames say one thing (Bartlett's
    law for two series). For p frames: how alike the recording is to itself p frames later, where the song is loud; the song's own products; what the match
    itself puts there, to be taken off; and the energy of the song."""
    n, a = len(Y), np.abs(Y)
    A = np.maximum(lags(a.astype(np.complex64), n).real, 1e-6 * (a ** 2).sum(0) + 1e-9)
    share = power((u * Y).sum(0)) / (a.sum(0) ** 2 + 1e-3)
    return lags(a * u, n) / A, lags(Y, n), share / A, a ** 2, A


def chance_one(u, Y):
    """v of one() for each bin."""
    r, c, m, e, _ = repeats(u, Y)
    return 1 + 2 * ((r[1:] * c[1:]).real - m[1:] * lags(e.astype(np.complex64), len(Y))[1:].real).sum(0) / (e.sum(0) + 1e-3)


def chance_many(u, Y, q):
    """v and shape of many() for each bin, blocks of q frames: a beat that comes back makes the blocks all alike. From every second frame: a pair of frames
    stands for four."""
    u, Y, q = u[::2], np.ascontiguousarray(Y[::2]), q // 2
    (n, K), (r, _, m, e, A) = Y.shape, repeats(u, Y)
    noise = lags(e.astype(np.complex64), n).real / A ** 2                                # of r, which comes from fewer frames the longer the lag
    all_e = 2 * np.add.reduceat(e, np.arange(0, n, q), axis=0)
    own, others, p, l = np.zeros((len(all_e), K)), np.zeros(K), lambda a: a.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64
    r, m, noise, e, room = r.astype(np.complex64), m.astype(np.float32), noise.astype(np.float32), e.astype(np.float32), np.empty(3 * K, np.float32)
    library().pairs(l(n), l(K), l(q), p(Y), p(r), p(m), p(noise), p(e), p(room), p(own), p(others))
    own = np.maximum(1.045 * all_e + 8 * own, 0.8 * all_e)
    return own.sum(0) / (all_e.sum(0) + 1e-3), own.sum(0) ** 2 / ((own ** 2).sum(0) + np.maximum(32 * others, 0) + 1e-9)


def weight(looks, e, w):
    """How much each bin counts: its independent looks, and more where the song is louder than next to it."""
    return looks * np.sqrt(e / (uniform_filter1d(e, 400 * w // SR | 1, mode="nearest") + 1e-9))


def alike(g, s, w):
    """How many bins of a band say one thing, because one drum hit is in all of them. g: evidence of each bin (axis 1) with the recording moved against the
    song, where nothing should agree: how much the band's sum spreads, and by how much it is too high. 1.94 if only neighbours share the edges of a frame."""
    a = np.r_[0, bins(w)[3].cumsum()[:-1]]
    x = np.add.reduceat((np.minimum(g, MOST) - 1) * s, a, axis=1)
    return np.maximum((x.var(0) + np.maximum(x.mean(0), 0) ** 2) / (np.add.reduceat(s ** 2, a) + 1e-9), 1.94)


def moves(n, w, step=1):
    """Moves of the recording by p of its n frames, round and round. Only to earlier moments, for an echo comes after its sound and never before; and by half a
    second at least, or a quarter of a short recording."""
    return np.arange(min(SR // w, n // 4), n // 2 + 1, step)


def nats(g, s, w, D=1.94):
    """The evidence of all bins together. g: of each bin (last axis), s: how much it counts. For a share of the recording's sound that comes from the song, g
    grows by share x s. The likelihood ratio is averaged over the shares, each band with its own and all bands with the same: its mean is 1 at most if the
    song is not there, so nats of n come up with a chance of e^-n at most. D bins of a band count as one."""
    s, g, a = SHARES[:, None] * s, np.minimum(g, MOST), np.r_[0, bins(w)[3].cumsum()]
    L = np.stack([g[..., i:j] @ (s / (1 + s))[:, i:j].T - np.log1p(s)[:, i:j].sum(1) for i, j in zip(a[:-1], a[1:])], -1) / D
    m = np.log(len(SHARES))
    return np.logaddexp(logsumexp(L.sum(-1), axis=-1) - m, (logsumexp(L, axis=-2) - m).sum(-1)) - np.log(2)


@lru_cache(8)
def turns(w, n):
    """How far each drift has turned each bin by the start of each quarter of a second, n of them: bins x drifts x quarters."""
    return np.exp(-2j * np.pi * bins(w)[2][:, None, None] * DRIFT[:, None] * np.arange(n) / 4).astype(np.complex64)


def phases(x):
    """The recording's phases, conjugate, in frames of W and of LONG samples: frames x bins."""
    out = []
    for w in (W, LONG):
        S = frames(np.pad(x, (0, max(0, w - len(x)))), w // 2, *bins(w)[:2], w).conj()
        out.append(S / (np.abs(S) + 1e-9))
    return out


def judge(U, y, s, wide=4):
    """Recording U (its phases) against the song y, where the recording begins at sample s, give or take wide fine steps. Three tries: short frames, long
    frames, short frames with a number that changes. For each: nats as if no sound ever came back, sample, drift, and what law() needs."""
    found = []
    for u, w, step in zip(U, (W, LONG), (FINE, 3 * FINE)):
        n, hop, q, (lo, hi, f, K) = len(u), w // 2, SR // 2 // w, bins(w)                # q frames in a quarter of a second
        a, size = s - wide * FINE // step * step, (n - 1) * hop + w
        z = 2 * s - a + size
        part = np.asarray(y[max(a, 0):max(z, 0)], np.float32)
        part = np.pad(part, (max(-a, 0), max(z - max(len(y), a, 0), 0)))[:z - a]
        part = np.pad(part, (0, z - a - len(part)))
        near = [frames(part[d:d + size], hop, lo, hi, w) for d in range(0, 2 * (s - a) + 1, step)]
        i = np.arange(0, n, q)
        quarters = lambda Ys: np.stack([np.add.reduceat(Y, i, axis=0) for Y in Ys], 2).transpose(1, 0, 2)          # bins x quarters x tries
        p, e = quarters(u * Y for Y in near), quarters(power(Y) for Y in near)
        P = power(turns(w, len(i)) @ p)                                                  # bins x drifts x tries
        g = bound(one(P, e.sum(1)[:, None], n), K)
        d, t = np.unravel_index(g.argmax(), g.shape)
        found.append((float(g[d, t]), a + int(t) * step, float(DRIFT[d]), (w, 0, u, near[t], P[:, d, t])))
        if w == W and len(i) >= 4:
            P = power(p).sum(1)
            g = bound(many(P, e), K)
            t = int(g.argmax())
            found.append((float(g[t]), a + t * step, 0.0, (w, q, u, near[t], P[:, t])))
    return found


def law(way, drift):
    """Nats of one of judge's tries, with all that comes back counted once, in time and over the bins. They must also be there without any quarter of a second
    of the recording: one loud hit at the same moment in two songs fills every bin and proves nothing."""
    w, q, u, Y, P = way
    n, f, e = len(Y), bins(w)[2], power(Y).sum(0)
    if q:                                                                                # the number changes
        v, shape = chance_many(u, Y, q)
        g = lambda P, e, part=1: -np.log(gammaincc(shape * part, shape * part * P / (v * e + 1e-3)) + 1e-300)
        s, i = weight(np.maximum(q / v, 0) * np.sqrt(shape), e, w), np.arange(0, n, q)
        moved = np.stack([power(np.add.reduceat(np.roll(u, p, 0) * Y, i, axis=0)).sum(0) for p in moves(n, w, 5)])
    else:
        u, q = u * np.exp(-2j * np.pi * f * drift * (np.arange(n) * w / 2 / SR)[:, None]).astype(np.complex64), SR // 2 // w
        v = np.maximum(chance_one(u, Y), 0.8)
        g = lambda P, e, part=1: one(P, e, n * part, v)
        s = weight(np.maximum(n / v - 1, 0), e, w)
        moved = power(fft.ifft(fft.fft(Y, axis=0) * fft.fft(u.conj(), axis=0).conj(), axis=0))[moves(n, w)]
    D = alike(g(moved, e), s, w)
    full = nats(g(P, e), s, w, D)
    i, part = np.arange(0, n, q // 2), 1 - q / n                                         # eighths of a second; two of them are taken away
    if len(i) < 6:
        return float(full)
    p, E = np.add.reduceat(u * Y, i, axis=0), np.add.reduceat(power(Y), i, axis=0)
    left = np.maximum(e - E[:-1] - E[1:], 1e-3 * e)                                      # less than that is rounding
    if way[1]:
        gone = np.abs(np.arange(len(p)) - np.arange(len(p) - 1)[:, None] - 0.5) < 1
        rest = np.stack([power(np.add.reduceat(np.where(k[:, None], 0, p), np.arange(0, len(p), 2), axis=0)).sum(0) for k in gone])
    else:
        rest = power(p.sum(0) - p[:-1] - p[1:])
    return float(min(full, nats(g(rest, left, part), s * part, w, D).min()))


def evidence(U, y, s):
    """Nats, sample and drift of the best of the three tries at a place."""
    return max((law(way, d), s, d) for _, s, d, way in judge(U, y, s))


def glance(U, sound, starts, seconds=3, best=100):
    """The judge in short: long frames up to 4,800 Hz, the first 3 s at most, one start, no drift. Nats at each of these places; the law of sounds that come
    back only at the best 100 of them, the others get -99."""
    lo, hi, _, K = bins(LONG)
    k = K[:-1].sum()
    u = U[1][:seconds * SR // (LONG // 2) - 1, :k]
    n, out, size = len(u), np.full(len(starts), -99.0), (len(u) + 1) * LONG // 2
    look = lambda s: frames(sound[s:s + size], LONG // 2, lo, lo + k, LONG)
    for i, s in enumerate(starts):
        if 0 <= s <= len(sound) - size:
            Y = look(s)
            out[i] = bound(one(power((u * Y).sum(0)), power(Y).sum(0), n), K[:-1])
    order = np.argsort(-out)
    r = np.stack([(u[:n - p] * u[p:].conj()).mean(0) for p in range(1, n)]) if n > 1 else np.zeros((1, k), np.complex64)
    for i in order[:best]:
        if out[i] > -99:
            Y = look(starts[i])
            e, P = power(Y).sum(0), power((u * Y).sum(0))
            c = np.stack([(Y[:n - p] * Y[p:].conj()).sum(0) for p in range(1, n)]) if n > 1 else r
            v = np.maximum(1 + 2 * ((r * c).real.sum(0) / (e + 1e-3) - P / (n * e + 1e-3)), 0.8)
            g, q = np.zeros((2, hi - lo))
            g[:k], q[:k] = one(P, e, n, v), weight(np.maximum(n / v - 1, 0), e, LONG)
            out[i] = nats(g, q, LONG)
    out[order[best:]] = -99
    return out


class Collection:
    """Songs in a folder: songs.i16 (their sound one after the other, 16 bit), songs.json (name, first and last sample), keys.npz."""

    def __init__(self, folder):
        f = Path(folder)
        self.sound, self.songs = np.memmap(f / "songs.i16", np.int16, "r"), json.loads((f / "songs.json").read_text())
        d = np.load(f / "keys.npz")
        self.at, self.first = d["at"], d["first"]
        self.begin, self.half = np.array([a for _, a, _ in self.songs]), HOP // 2
        self.size = self.songs[-1][2] // self.half + 1                                # places: every 1/128 s
        n = np.diff(self.first)                                                       # what a hit is worth: a rare key says more than that of a steady tone
        b = np.arange(len(n)) >> 2 * J
        self.worth = np.log(np.maximum(np.bincount(b, n)[b], 1) / np.maximum(n, 1)).astype(np.float32)
        self.bar = np.log(self.songs[-1][2] / FINE * len(DRIFT) * 3) + SURE           # every place, drift and way the judge could have tried

    @staticmethod
    def build(tracks, folder):
        """tracks: pairs of a name and its sound, 32 kHz, one channel, -1 to 1."""
        f, songs, a = Path(folder), [], 0
        with open(f / "songs.i16", "wb") as out:
            for name, y in tracks:
                y = np.clip(np.round(np.asarray(y) * 32767), -32768, 32767).astype(np.int16)
                y = np.pad(y, (0, -len(y) % HOP))
                out.write(y.tobytes())
                songs.append([name, a, a + len(y)])
                a += len(y)
        (f / "songs.json").write_text(json.dumps(songs))
        return Collection.index(f)

    @staticmethod
    def index(folder):
        """The keys of the songs in a folder, sorted."""
        f, ks, ts = Path(folder), [], []
        sound = np.memmap(f / "songs.i16", np.int16, "r")
        for _, a, b in json.loads((f / "songs.json").read_text()):
            k, t = keys(sound[a:b])
            ks.append(k)
            ts.append((t + a // HOP).astype(np.uint32))
        k = np.concatenate(ks)
        np.savez(f / "keys.npz", at=np.concatenate(ts)[np.argsort(k, kind="stable")], first=np.r_[0, np.bincount(k, minlength=(HI - LO) << 2 * J).cumsum()])
        return Collection(f)

    def votes(self, x):
        """For every place of the collection, how much the keys say that the recording begins there. Only the loudest cells of the recording ask:
        the loudest fifth holds nine tenths of the song's keys that come back."""
        S = frames(x, self.half, LO, HI)
        m, L = len(S) - 2 * J, np.abs(S)
        if m < 1:
            return np.zeros(self.size, np.float32)
        low = L[:m].copy()
        for j in range(2, 2 * J + 1, 2):
            np.minimum(low, L[j:m + j], out=low)
        least = 1 - min(1 - LOUD[0], max(1 - LOUD[-1], 0.5 * SR / len(x)))                     # a long recording has enough of them with fewer cells
        loud = np.stack([low > q for q in np.quantile(low, LOUD, axis=0)]).sum(0)
        k, t = np.nonzero(((low > np.quantile(low, least, axis=0)) & (loud > 0)).T)
        key = code(S, t, k, 2)
        w = self.worth[key] + np.array(GAIN, np.float32)[loud[t, k] - 1]
        s, n = self.first[key], self.first[key + 1] - self.first[key]
        ok = (n > 0) & (w > 0)
        s, n, w, t, patch = s[ok], n[ok], w[ok], t[ok], (k // PATCH[0] * (m // PATCH[1] + 1) + t // PATCH[1])[ok]
        i = np.repeat(s - np.r_[0, n[:-1].cumsum()], n) + np.arange(n.sum())
        at = np.maximum(self.at[i].astype(np.int64) * 2 - np.repeat(t, n), 0)
        hit = np.sort((np.repeat(patch, n) * self.size + at) << 8 | np.repeat(np.minimum(w * 16, 255).astype(np.int64), n))
        hit = hit[np.r_[hit[1:] >> 8 != hit[:-1] >> 8, True]]                          # one tone or one drum hit makes many hits in a small patch: only the best one counts
        v = np.bincount((hit >> 8) % self.size, (hit & 255) / 16, self.size).astype(np.float32)
        v[0] = 0                                                                      # where all hits before the first song fell
        return v

    def places(self, v, most):
        """The best places by votes, best first, none next to a better one: song, sample."""
        v = v[:-1] + v[1:]                                                            # the true place lies between two
        i = np.argpartition(-v, most * 6)[:most * 6]
        out, seen = [], set()
        for p in i[np.argsort(-v[i])]:
            if p // 4 in seen or v[p] <= 0:
                continue
            seen.update((p // 4 - 1, p // 4, p // 4 + 1))
            s = int(p) * self.half + self.half // 2
            m = int(np.searchsorted(self.begin, s + W, "right")) - 1
            out.append((m, s - self.songs[m][1]))
        return out[:most]

    def song(self, m):
        return self.sound[self.songs[m][1]:self.songs[m][2]]

    def judged(self, U, places, others=3):
        """Best nats for each song at these places: name, nats, start in s, drift. The law of sounds that come back takes time: it is asked where the first
        look says enough to name a song, and at the best others."""
        tries, best = sorted(((z, m, *r) for m, s in places for z, *r in judge(U, self.song(m), s)), key=lambda r: -r[0]), {}
        for z, m, s, d, way in tries:
            if m in best and best[m][0] >= self.bar:
                continue
            if z < self.bar:
                others -= not way[1]
                if others < 0 or way[1]:
                    continue
            z = law(way, d)
            if m not in best or z > best[m][0]:
                best[m] = (z, s / SR, d)
        return sorted(((self.songs[m][0], *r) for m, r in best.items()), key=lambda r: -r[1])

    def looked(self, U, places, first=0):
        """The judge at the first places and at the 12 that are best at a glance."""
        z = glance(U, self.sound, [self.songs[m][1] + s for m, s in places])
        return self.judged(U, places[:first] + [places[j] for j in np.argsort(-z)[:12] if j >= first])


class Scan:
    """The judge's test, coarse, at every place of every song: frames of half a second, 200 to 1,600 Hz, where rooms and noise harm least."""
    W, HOP, STEP, TOP = SR // 2, SR // 8, 2, 1500                                     # song frames each 1/8 s, the recording's each 1/4 s
    LO, BINS = 100, 696

    def __init__(self):
        self.lib, self.win = library(), np.hanning(self.W + 1)[:-1].astype(np.float32)
        f = ((self.LO + np.arange(self.BINS)) * SR / self.W).reshape(-1, 8).mean(1)
        self.band = np.searchsorted([200, 300, 400, 600, 800, 1200], f, "right").astype(np.int32) - 1
        self.K = np.bincount(self.band) * 8

    @staticmethod
    def even(shape, kind):
        """An array on a 32-byte boundary."""
        n = int(np.prod(shape)) * np.dtype(kind).itemsize
        b = np.empty(n + 32, np.uint8)
        a = -b.ctypes.data % 32
        return b[a:a + n].view(kind).reshape(shape)

    def spectra(self, x, hop):
        i = np.arange(0, len(x) - self.W + 1, hop)
        out = np.empty((len(i), self.BINS), np.complex64)
        for a in range(0, len(i), 64):
            out[a:a + 64] = fft.rfft(np.stack([x[j:j + self.W] for j in i[a:a + 64]]).astype(np.float32) * self.win, axis=1)[:, self.LO:self.LO + self.BINS]
        return out

    def blocks(self, S):
        """16-bit pairs, blocks of 8 bins x frames x 8 x 2."""
        out, z = self.even((self.BINS // 8, len(S), 8, 2), np.int16), S.view(np.float32).reshape(len(S), -1, 8, 2)
        out[:] = np.rint(z, out=z).transpose(1, 0, 2, 3)
        return out

    def recording(self, x):
        X = self.spectra(x, self.HOP * self.STEP)
        U = X / (np.abs(X) + 1e-9) * self.TOP
        return self.blocks(U), self.blocks(U * 1j), len(X)

    def song(self, y):
        """Its spectra, each bin scaled to 16 bits (its gain is free anyway), and the running energy of every second frame."""
        Y = self.spectra(y, self.HOP)
        Y *= 4000 / (np.maximum(np.abs(Y.real), np.abs(Y.imag)).max(0) + 1e-9)
        b, e = self.blocks(Y), (Y.real ** 2 + Y.imag ** 2).astype(np.float64)
        for a in range(self.STEP):
            e[a::self.STEP] = e[a::self.STEP].cumsum(0)
        run = self.even((self.BINS // 8, len(Y), 8), np.float64)
        run[:] = e.reshape(len(Y), -1, 8).transpose(1, 0, 2)
        return b, run

    def nats(self, q, y, run):
        """For each start in the song."""
        (u, v, n), l, p = q, ctypes.c_int64, lambda a: a.ctypes.data_as(ctypes.c_void_p)
        starts = y.shape[1] - (n - 1) * self.STEP
        if starts < 1 or n < 2:
            return np.zeros(0, np.float32)
        out = np.zeros((starts, len(self.K), 2), np.float32)
        self.lib.scan(p(y), p(run), l(y.shape[0]), l(y.shape[1]), p(u), p(v), l(n), l(self.STEP), ctypes.c_float(1 / (n * self.TOP ** 2)),
                      ctypes.c_float(MOST / (n - 1)), p(self.band), l(len(self.K)), l(starts), p(out))
        r = np.maximum(out[..., 1] * (n - 1) / 1.045 / self.K, 1)
        return ((r - 1 - np.log(r)) * self.K).sum(-1) / 1.94

    def places(self, collection, xs, most=60, each=3, leave=None):
        """For each recording of xs the best places of the collection: song, sample. At most `each` in one song, none in the songs of leave."""
        Q, best = [self.recording(x) for x in xs], [[] for _ in xs]
        for m in range(len(collection.songs)):
            y, run = self.song(collection.song(m))
            for b, q, no in zip(best, Q, leave or [()] * len(xs)):
                if m in no:
                    continue
                z = self.nats(q, y, run)
                for _ in range(min(each, len(z))):
                    s = int(z.argmax())
                    b.append((float(z[s]), m, s * self.HOP))
                    z[max(s - 2, 0):s + 3] = -1
        return [[(m, s) for _, m, s in sorted(b, reverse=True)[:most]] for b in best]


def ask(collection, xs, scan=None, not_in=None):
    """For each recording (sound at 32 kHz, any level): songs with nats, start, drift, best first, and the step that decided: 1 the 8 best places by the keys,
    2 the best 12 of the 1,000 best ones at a glance, 3 the scan, 0 nothing. A song may be named if its nats reach collection.bar.
    not_in: for tests, a set of song names to leave out for each recording."""
    U, out, rest = [phases(x) for x in xs], [], []
    out_of = [{i for i, s in enumerate(collection.songs) if s[0] in n} for n in not_in] if not_in else [set()] * len(xs)
    sure = lambda r: bool(r) and r[0][1] >= collection.bar
    for i, x in enumerate(xs):
        p = [q for q in collection.places(collection.votes(x), 1000 + 200 * len(out_of[i])) if q[0] not in out_of[i]][:1000]
        r, step = collection.judged(U[i], p[:8]), 1
        if not sure(r):
            r, step = merge(r, collection.looked(U[i], p)), 2
        if not sure(r):
            step = 0
            rest.append(i)
        out.append((r, step))
    if scan and rest:
        for i, p in zip(rest, scan.places(collection, [xs[i] for i in rest], leave=[out_of[i] for i in rest])):
            r = merge(out[i][0], collection.looked(U[i], p, 8))
            out[i] = (r, 3 if sure(r) else 0)
    return out


def merge(*found):
    best = {}
    for n, z, *more in (r for f in found for r in f):
        if n not in best or z > best[n][0]:
            best[n] = (z, *more)
    return sorted(((n, *r) for n, r in best.items()), key=lambda r: -r[1])


def check():
    """On made-up sound: a room, noise, a drifting clock; keys, judge and scan each find the place, and nothing is found when the song is not there."""
    import tempfile
    rng = np.random.default_rng(0)

    def song(d):                                                                   # notes: decaying tones and bursts
        t, y = np.arange(int(d * SR)) / SR, np.zeros(int(d * SR))
        for a in np.arange(0, d - 1, 0.12):
            i = slice(int(a * SR), int((a + 0.9) * SR))
            n = i.stop - i.start
            y[i] += np.exp(-t[:n] * 6) * sum(np.sin(2 * np.pi * f * t[:n] + rng.uniform(0, 6)) for f in rng.uniform(200, 6000, 4)) * rng.uniform(0.2, 1)
        return 0.1 * y

    def recorded(y, a, d, ppm, noise):
        room = rng.normal(size=6400) * np.exp(-np.arange(6400) / 900)
        room[0] = 5
        x = np.convolve(y[int(a * SR):int((a + d + 1) * SR)], room)[:int((d + 1) * SR)]
        x = np.interp(np.arange(int(d * SR)) * (1 + ppm * 1e-6), np.arange(len(x)), x)
        x += rng.normal(0, noise * x.std(), len(x))
        return x / np.abs(x).max() * 0.5 * 32767

    songs = {f"song {i}": song(d) for i, d in enumerate((40, 25, 60, 33))}
    with tempfile.TemporaryDirectory(dir=HERE / "data") as f:
        C, scan = Collection.build([s for s in songs.items() if s[0] != "song 3"], f), Scan()
        xs = [recorded(songs["song 0"], 12.3456, 5, 0, 1), recorded(songs["song 2"], 33.3, 10, 30, 2), recorded(songs["song 3"], 11.1, 10, 0, 0.5)]
        (a, _), (b, _), (c, _) = ask(C, xs, scan)
        print("5 s, noise as loud:", a[:2], "\n10 s, noise twice as loud, 30 ppm:", b[:2], "\nnot there:", c[:2], f"\nbar {C.bar:.1f}")
        # the room delays the sound by up to 30 ms, so the place found is that much early
        assert a[0][0] == "song 0" and a[0][1] > C.bar and abs(a[0][2] - 12.3456) < 0.03
        assert b[0][0] == "song 2" and b[0][1] > C.bar and abs(b[0][2] - 33.3) < 0.03
        assert c[0][1] < C.bar
        p = scan.places(C, xs[:2])
        assert C.songs[p[0][0][0]][0] == "song 0" and C.songs[p[1][0][0]][0] == "song 2", p
        noise = [max(t[0] for t in judge(phases(rng.normal(0, 3000, 5 * SR)), C.song(2), int(s))) for s in rng.integers(0, 50 * SR, 60)]
        beat = lambda: np.tile(np.r_[rng.normal(size=800) * np.exp(-np.arange(800) / 200), np.zeros(SR // 2 - 800)], 24)          # the same hit every half second
        tries = judge(phases(beat() + rng.normal(0, 0.02, 12 * SR)), beat(), 0)
        print("only the same beat: nats before and after the law of sounds that come back:", [(round(z, 1), round(law(way, d), 1)) for z, _, d, way in tries])
        assert max(t[0] for t in tries) > C.bar > 5 > max(law(way, d) for _, _, d, way in tries)
        print("60 places against noise, highest nats:", max(noise), "of at most about", np.log(60 * 9 * len(DRIFT)))
        assert max(noise) < np.log(60 * 9 * len(DRIFT)) + 3
    print("ok")


if __name__ == "__main__":
    check()
