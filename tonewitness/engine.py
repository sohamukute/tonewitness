"""Tonewitness as a product: your own titles in a folder, and these questions about any recording.
    ask        which title is it, and where in it are we
    follow     is that title still playing at that place (needs no search, and is sure a little more often, because only one place is tried)
    confirm    the same for a place that somebody else has proposed and that may be a quarter of a second off
    log        what played from when to when, in a long recording or in a stream that never ends
    line_up    where in a master recording does this take begin, to a fraction of a millisecond, and how fast does its clock run
    changed    is it one of the titles, played faster or slower
    measure    by how many millionths does the clock of this recorder differ from the player's
Search and judge are version 10 as tested (../versions/v10.py, ../versions/v9.py); nothing of them is changed here."""
import json, os, pickle, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "versions"))
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread for each library, before numpy comes in
import numpy as np
from scipy import fft, signal
import v9, v10, lean   # lean: v9's votes with a tenth of the memory

SR = v9.SR                                                                            # 32,000 samples a second
WINDOW, STEP = 10.0, 5.0                                                              # what one question hears, and how often one is asked, in seconds
LEAD = 8 * SR                                                                         # silence before every title in the folder: a question may begin before the title does (test F32)
STAY = np.log(len(v9.DRIFT) * 3) + v9.SURE                                            # 11.5 nats: the limit where only one place is tried
CORES = max(1, (os.cpu_count() or 2) // 2)
SAFE = ["-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", "wav,w64,mp3,ogg,flac,aac,aiff,caf,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,s16le"]   # no playlists: they could name other files


class NoSound(ValueError): pass


def decode(source, most=None):
    """The sound of a file or of bytes: 32 kHz, one channel, -1 to 1; at most `most` seconds."""
    name = "the upload" if isinstance(source, (bytes, bytearray)) else str(source)
    if name != "the upload" and not os.path.isfile(name): raise NoSound(f"{name}: there is no such file")
    with tempfile.NamedTemporaryFile() as t, tempfile.TemporaryFile() as out:
        if name == "the upload": t.write(source); t.flush(); source = t.name
        subprocess.run(["ffmpeg", *SAFE, "-i", os.path.abspath(source), *(["-t", str(most)] if most else []), "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], stdout=out, stderr=subprocess.DEVNULL); out.seek(0); x = np.fromfile(out, np.float32)
    if not len(x): raise NoSound(f"{name}: no sound in it that can be read")
    np.nan_to_num(x, copy=False, posinf=0, neginf=0); return np.clip(x, -4, 4, out=x)


def ready(x):
    """One loudness and one 16-bit step of noise, as in the tests. None if there is nothing to hear."""
    x = np.asarray(x, np.float64); top = np.abs(x).max() if len(x) else 0
    return None if top < 1e-4 or len(x) < SR // 2 else x / top * 20000 + np.random.default_rng(len(x)).normal(size=len(x))


def stretched(x, ppm):
    """x at a clock that is ppm millionths faster, as many samples as before."""
    if not ppm or not len(x): return x
    y = signal.resample(np.asarray(x, np.float64), int(round(len(x) * (1 + ppm * 1e-6)))); return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def keys(y, part=600 * SR):
    """v9's keys, made for ten minutes at a time: for a film at once they would need 5 GB. Up to ten minutes nothing differs."""
    more = v9.W + (v9.J - 1) * v9.HOP; K = [(*v9.keys(y[a:a + part + more]), a // v9.HOP) for a in range(0, max(1, len(y) - more - v9.HOP + 1), part)]
    return np.concatenate([k for k, _, _ in K]), np.concatenate([t + a for _, t, a in K])


class Pieces:
    """The titles for the complete search, whose transform holds 128 s: short ones together, long ones cut, with 16 s in common."""
    MOST, LAP = 126 * SR, 16 * SR
    def __init__(self, C):
        self.C, self.songs = C, []
        for _, a, z in C.songs:
            if self.songs and z - self.songs[-1][0] <= self.MOST: self.songs[-1][1] = z
            else: self.songs += [[b, min(b + self.MOST, z)] for b in range(a, max(z - self.LAP, a + 1), self.MOST - self.LAP)]
    def song(self, g): return self.C.sound[self.songs[g][0]:self.songs[g][1]]
    def back(self, g, s): s += self.songs[g][0]; m = int(np.searchsorted(self.C.begin, s, "right")) - 1; return m, s - self.C.songs[m][1]


class Everywhere:
    """v10's search at every place of every title: v10.Everywhere.places line by line, but each core takes the next piece and all share the questions' transforms."""
    def __init__(self, C): self.E, self.P, self.pool = v10.Everywhere(), Pieces(C), ThreadPoolExecutor(CORES)
    def places(self, C, xs, most=60, leave=None, each=3, only=None):
        E, P = self.E, self.P; every = E.EVERY if min(map(len, xs)) > E.LONG * SR else 1; Q = [E.recording(x, every) for x in xs]
        def piece(g):
            F, e = E.song(P.song(g), every); w = {n: E.weights(e, n) for n in {n for _, n in Q} if n < e.shape[1]}; out = []
            for q, n in Q:
                T = E.nats(q, F, *w[n], n, every) if n in w else (); best = []
                for _ in range(min(each, len(T))): s = int(T.argmax()); best.append((float(T[s]), g, s * v10.HOP)); T[max(s - 2, 0):s + 3] = -1
                out.append(best)
            return out
        rows = list(self.pool.map(piece, only or range(len(P.songs)))); return [[P.back(g, s) for _, g, s in sorted((r for b in rows for r in b[i]), reverse=True)[:most]] for i in range(len(xs))]


class Catalogue:
    """Your titles in one folder: their sound (230 MB an hour), the index, and facts.json. clock: by how many millionths the recorder runs faster than the titles. The judge looks at 60 to each side only, so a worse clock costs evidence unless it is known."""
    def __init__(self, folder, clock=0.0):
        self.folder, self.lock, self.clock = Path(folder), threading.RLock(), clock; self.folder.mkdir(parents=True, exist_ok=True); self.open()

    def open(self):
        f = self.folder; self.facts = json.loads((f / "facts.json").read_text()) if (f / "facts.json").exists() else {}
        self.C = v9.Collection(f) if self.facts else None; self.number = {s[0]: m for m, s in enumerate(self.C.songs)} if self.C else {}
        self.every = Everywhere(self.C) if self.C else None; self.old = None

    @property
    def hours(self): return (self.C.songs[-1][2] - LEAD * len(self.C.songs)) / SR / 3600 if self.C else 0.0
    @property
    def limit(self): return float(self.C.bar) if self.C else 0.0

    def title(self, name): return self.C.song(self.number[name])[LEAD:]

    def change(self, add=(), remove=()):
        """New titles (name, sound or a function that reads it, facts) come in, others go; the folder is only changed when all of it has worked."""
        with self.lock, tempfile.TemporaryDirectory(dir=self.folder) as d:
            d, songs, ks, ts, a = Path(d), [], [], [], 0; remove = set(remove) | {n for n, *_ in add}; facts = {n: v for n, v in self.facts.items() if n not in remove}
            if self.C: key = np.repeat(np.arange(len(self.C.first) - 1, dtype=np.uint32), np.diff(self.C.first)); own = np.searchsorted(self.C.begin, self.C.at.astype(np.int64) * v9.HOP, "right") - 1; order = np.argsort(own, kind="stable"); cut = np.searchsorted(own[order], np.arange(len(self.C.songs) + 1))
            with open(d / "songs.i16", "wb") as out:
                for m, (n, b, z) in enumerate(self.C.songs if self.C else []):
                    if n in facts: out.write(self.C.sound[b:z]); i = np.sort(order[cut[m]:cut[m + 1]]); ks.append(key[i]); ts.append((self.C.at[i].astype(np.int64) + (a - b) // v9.HOP).astype(np.uint32)); songs.append([n, a, a + z - b]); a += z - b
                for n, y, more in add:
                    y = np.asarray(y() if callable(y) else y); top = max(y.max(initial=0), -y.min(initial=0))       # read only now: a film alone holds a gigabyte
                    if len(y) < SR: raise NoSound(f"{n}: shorter than a second")
                    if top < 1e-3: raise NoSound(f"{n}: silent")
                    long, z = len(y) / SR, np.zeros(LEAD + len(y) + -len(y) % v9.HOP, np.int16)
                    for i in range(0, len(y), 60 * SR): b = y[i:i + 60 * SR]; z[LEAD + i:LEAD + i + len(b)] = np.rint(np.asarray(b, np.float32) * (0.5 / top) * 32767)
                    y = z; k, t = keys(y); out.write(y)
                    ks.append(k); ts.append((t + a // v9.HOP).astype(np.uint32)); songs.append([n, a, a + len(y)]); a += len(y); facts[n] = dict(seconds=round(long, 2), added=time.strftime("%F %T"), **more)
            k = np.concatenate(ks) if ks else np.zeros(0, np.uint32); np.savez(d / "keys.npz", at=np.concatenate(ts)[np.argsort(k, kind="stable")] if ks else k, first=np.r_[0, np.bincount(k, minlength=(v9.HI - v9.LO) << 2 * v9.J).cumsum()]); (d / "songs.json").write_text(json.dumps(songs)); (d / "facts.json").write_text(json.dumps(facts, indent=1))
            for f in ("songs.i16", "songs.json", "keys.npz", "facts.json"): os.replace(d / f, self.folder / f)
            (self.folder / "peaks.pkl").unlink(missing_ok=True); self.open()

    # ---- questions

    def hear(self, x): return ready(stretched(np.asarray(x), self.clock))

    def measure(self, x):
        """By how many millionths does this recorder run faster than the title that it heard? Up to 660 to each side; x: 10 s in which a title is clear. The answer is for `clock`, in every later question to the same recorder; measure two or three recordings, they should agree.
        The keys are too short to feel a clock, so their 8 best places are judged at 11 clocks."""
        x = np.asarray(x)[:int(WINDOW * SR)]; q, R = ready(x), []
        if q is None or self.C is None: return None
        P = self.C.places(self.C.votes(q), 100)[:8]
        for c in range(-600, 601, 120): R += [(z, round(c - d * 1e6), n) for n, z, _, d, *_ in self.judged(v9.phases(ready(stretched(x, c))), P)[:1]]
        z, c, n = max(R, default=(0, 0, None)); return dict(title=n, clock=c, evidence=round(float(z), 1)) if z >= self.C.bar + np.log(11) else None

    def ask(self, x, thorough=None, brief=False):
        """x: sound at 32 kHz. None, or title, second in it (less than 0 if the title has not begun yet), evidence, by how much the evidence is over the limit, ppm (millionths by which the recording runs faster than the title), and the step that found it.
        thorough: search every place where the quick steps find nothing; by itself if that takes 3 s at most.
        brief: for the log, which hears a title many times. The keys' 8 best places are judged, then the 12 best of the complete search, on all cores; the glance at the keys' 1,000 best places and the judge's full law for places that its first look already turns down are left out. With sound that is not in the catalogue they took most of the time (test F33)."""
        x, C = self.hear(np.asarray(x)[:int(WINDOW * SR)]), self.C
        if x is None or C is None: return None
        if thorough is None: thorough = C.songs[-1][2] / SR / 3600 * 1.5 / CORES < 3
        if thorough and brief:
            U = v9.phases(x); found, step = self.judged(U, C.places(C.votes(x), 100)[:8]), 1
            if not found: found, step = self.search([x])[0], 3
            step *= bool(found)
        else: (found, step), = v9.ask(C, [x], self.every if thorough else None)
        return self.exact(x, self.told(found[0], step)) if step else None

    def told(self, found, step): n, z, s, d = found[:4]; return dict(title=n, at=round(s - LEAD / SR, 4), evidence=round(float(z), 1), over=round(float(z - self.C.bar), 1), ppm=round(-d * 1e6), step=step)

    def exact(self, x, r):
        """The place once more, by the complete search in the title that was found and nowhere else. A song that repeats itself agrees at several places, and the keys may have proposed only a wrong one (test F34)."""
        m = self.number[r["title"]]; _, a, z = self.C.songs[m]; P = self.every.places(self.C, [x], each=8, only=[g for g, (b, e) in enumerate(self.every.P.songs) if b < z and e > a])[0]
        best = self.judged(v9.phases(x), [p for p in P if p[0] == m][:8]); return self.told(best[0], r["step"]) if best and best[0][1] > r["evidence"] else r

    def judged(self, U, places):
        """v9's judge at these places, one for each core at a time; only what is over the limit, best first."""
        best = {}
        for r in self.every.pool.map(lambda p: self.C.judged(U, [p], 0), places):
            for n, z, *more in r:
                if z >= self.C.bar and z > best.get(n, (0,))[0]: best[n] = (z, *more)
        return sorted(((n, *r) for n, r in best.items()), key=lambda r: -r[1])

    def search(self, xs, without=None):
        """The complete search for each sound, and the judge at its best places: 8 by the search, 4 more at a glance. without: for each sound a title that does not count."""
        C, out = self.C, []; more = dict(most=10 ** 6, each=20) if without else {}               # the title itself would take most places
        for i, (x, P) in enumerate(zip(xs, self.every.places(C, xs, **more))):
            P, U = [p for p in P if not without or C.songs[p[0]][0] != without[i]][:60], v9.phases(x); look = np.argsort(-v9.glance(U, C.sound, [C.songs[m][1] + s for m, s in P])) if P else []; out.append(self.judged(U, P[:8] + [P[j] for j in look[:4] if j >= 8]))
        return out

    def follow(self, x, title, at):
        """The same if the title plays at that second of it, give or take 16 ms; else None. A recording that begins before the title or goes on after its end is allowed."""
        x = self.hear(x)
        if x is None: return None
        z, s, d = v9.evidence(v9.phases(x), self.title(title), int(round(at * SR)))
        return dict(title=title, at=s / SR, evidence=round(float(z), 1), over=round(float(z - STAY), 1), ppm=round(-d * 1e6), step=0) if z >= STAY else None

    def confirm(self, x, title, at, give=0.25):
        """A second opinion for another recogniser: does the title sound in x, which begins about at that second of it? Every place up to `give` seconds beside it is tried, and the limit grows with their number."""
        x = self.hear(np.asarray(x)[:int(WINDOW * SR)])
        if x is None: return None
        U, y, P = v9.phases(x), self.title(title), [int(round((at + k / 32) * SR)) for k in range(-int(give * 32), int(give * 32) + 1)]; z, s, d = max(self.every.pool.map(lambda p: v9.evidence(U, y, p), P)); limit = STAY + np.log(len(P))
        return dict(title=title, at=round(s / SR, 4), evidence=round(float(z), 1), over=round(float(z - limit), 1), ppm=round(-d * 1e6), step=0) if z >= limit else None

    def alike(self, every=30.0, group=24):
        """Which titles can be mixed up? Ten seconds of each one's own clean sound, taken every so many seconds, are asked with the title itself left out: so test F28 found its wrong names. For each pair the strongest case."""
        Q = [(n, a / SR) for n in self.number for a in range(0, max(1, len(self.title(n)) - int(WINDOW * SR) + 1), int(every * SR))]; pairs = {}
        for i in range(0, len(Q), group):
            q = [(n, t, x) for n, t in Q[i:i + group] if (x := ready(self.title(n)[int(t * SR):int((t + WINDOW) * SR)] / 32768)) is not None]
            for (n, t, _), found in zip(q, self.search([x for *_, x in q], [n for n, *_ in q]) if q else []):
                for other, z, s, _ in found:
                    if z > pairs.get(k := frozenset((n, other)), {"evidence": 0})["evidence"]: pairs[k] = dict(title=n, at=round(t, 1), other=other, there=round(s - LEAD / SR, 1), evidence=round(float(z), 1), over=round(float(z - self.C.bar), 1))
        return sorted(pairs.values(), key=lambda p: -p["evidence"])

    def kin(self, title, at):
        """Other titles that hold the same sound as this one in the ten seconds from `at` on, each with the seconds by which its place lies later: other versions of a spot, or a second copy of it (test F37).
        To the sample: 4 ms beside its best place a title loses some hundredths of its evidence, and versions differ by less."""
        y, w, K = self.title(title), 1024, {}; a = int(max(0, min(at, len(y) / SR - WINDOW)) * SR); x = y[a:a + int(WINDOW * SR)] / 32768; q = ready(x)
        for n, _, s, *_ in self.judged(v9.phases(q), [p for p in self.C.places(self.C.votes(q), 100) if p[0] != self.number[title]][:8]) if q is not None else []:
            b, z = int(round(s * SR)) - LEAD + v9.HOP - w, self.title(n); part = np.zeros(len(x) + 2 * w); i, j = max(0, b), min(len(z), b + len(part)); part[i - b:j - b] = z[i:j]; k = fft.next_fast_len(len(part))
            K[n] = (b + int(np.argmax(np.abs(fft.irfft(fft.rfft(part, k) * fft.rfft(x, k).conj(), k)[:2 * w + 1]))) - a) / SR
        return K

    def level(self, x, title, at, ppm=0.0):
        """How loud the title is in x, which begins at second `at` of it, and how loud everything else is; two powers, weighted like the ear (A). In each band x is predicted from the title's last 0.4 s, because that is what a room adds.
        What this cannot explain is the rest. So many free numbers explain a little of anything, as much as they do with the title a quarter, a half and three quarters later. A compressor and a codec leave some of the title in the rest:
        up to 0 dB the reading is right, and it ends at about 5 dB, however loud the title is (test F37)."""
        s, y, z, (lo, hi, f, _) = int(round(at * SR)) + v9.HOP, self.title(title), np.zeros(len(x), np.float32), v9.bins(v9.W); i, j = max(0, -s), min(len(x), len(y) - s)
        if j > i: z[i:j] = y[s + i:s + j]
        X, Y = v9.frames(np.asarray(x, np.float32) * 20000, v9.HOP, lo, hi), v9.frames(z, v9.HOP, lo, hi); n, m, K = *X.shape, 24; Y = Y * np.exp(2j * np.pi * ppm * 1e-6 * v9.HOP / SR * np.arange(n)[:, None] * f).astype(np.complex64)
        def rest(Y):
            Z = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros((K - 1, m), Y.dtype), Y]), K, axis=0).transpose(1, 0, 2)); H = Z.conj().transpose(0, 2, 1); G = H @ Z; b = H @ X.T[:, :, None]
            G += np.eye(K) * (np.trace(G, axis1=1, axis2=2).real[:, None, None] / K * 1e-3 + 1e-3); return p - (b.conj() * np.linalg.solve(G, b)).sum((1, 2)).real
        p = v9.power(X).sum(0) + 1e-3; r = np.clip(rest(Y) / np.mean([rest(np.roll(Y, n * k // 4, 0)) for k in (1, 2, 3)], 0), 0, 1) * p
        ear = (f ** 4 / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2)) * (f ** 2 + 12194 ** 2))) ** 2; return float((ear * (p - r)).sum()), float((ear * r).sum())

    def speaks(self, x, title, at, a, z):
        """For every 1/16 s of x, which begins at second `at` of the title: how much speaks for the title (above 0) or against it, when it surely sounds from a to z. Every quarter of a second is judged by itself, because the clocks of
        player and recorder may differ by hundreds of millionths and jump (test F33). In each band: the power that is left when the title's phases are taken off, in units of what the same title
        gives when it is moved by some seconds. How far a band rises over that is learned from a to z."""
        s, y, sound = int(round(at * SR)), self.title(title), np.zeros(max(len(x), v9.W), np.float32); i, j = max(0, -s), min(len(x), len(y) - s)
        if j > i: sound[i:j] = y[s + i:s + j]
        U, Y = v9.phases(self.hear(x))[0], v9.frames(sound, v9.HOP, *v9.bins(v9.W)[:2]); i = np.arange(0, max(len(Y) - 15, 1), 4); t = (i + 8) * v9.HOP / SR
        def quarters(q): c = np.cumsum(np.concatenate([np.zeros((1, q.shape[1]), q.dtype), q]).astype(np.complex128 if np.iscomplexobj(q) else float), 0); return c[np.minimum(i + 16, len(q))] - c[i]
        e = quarters(v9.power(Y)) + 1e-3; loud, n = e > e.mean(0) * 1e-3, len(U); chance = np.mean([np.where(loud, v9.power(quarters(np.roll(U, p, 0) * Y)) / e, 1).mean(0) for p in range(n // 6, n - n // 6, max(n // 9, 1))], 0)
        A = min(int(np.searchsorted(t, a)), len(t) - 1); Z = max(int(np.searchsorted(t, z)), A + 1); p = v9.power(quarters(U * Y)) / e / np.maximum(chance, .8)
        rise = .3 * np.maximum(p[A:Z].mean(0) - 1, 0) * np.minimum(e / e[A:Z].mean(0), 1); L = (rise / (1 + rise) * np.minimum(p, 30) - np.log1p(rise)).sum(1)      # .3: a soft beginning agrees less than the surest part
        return t, L, A, Z

    def between(self, x, title, at, a, z):
        """From where to where the title sounds in x: up to where the sums of what speaks for it are highest."""
        t, L, A, Z = self.speaks(x, title, at, a, z)
        b, e = t[A - int(np.argmax(np.r_[0, np.cumsum(L[:A][::-1])]))], t[Z - 1 + int(np.argmax(np.r_[0, np.cumsum(L[Z:])]))]; first, last = -at, len(self.title(title)) / SR - at
        return max(first, 0.0) if b < first + .25 else b if b > t[0] else 0.0, min(last, len(x) / SR) if e > last - .25 else e if e < t[-1] else len(x) / SR

    def meet(self, x, one, two, at1, at2, a, z):
        """Two titles both claim the seconds a to z of x: `one` surely sounds before, `two` after. Music with the same notes speaks a little for both, but only what is there speaks as loudly as in its own seconds. So each has to speak
        at least half as loudly as the other. Returns where one stops and two begins; in a cross-fade the first is the later one."""
        (t, L, A, Z), (_, M, B, Y) = self.speaks(x, one, at1, 0, a), self.speaks(x, two, at2, z, len(x) / SR); L, M = L / max(L[A:Z].mean(), 1e-9), M / max(M[B:Y].mean(), 1e-9); own, other = np.cumsum(L - np.maximum(M, 0) / 2), np.cumsum((M - np.maximum(L, 0) / 2)[::-1])[::-1]
        return t[int(np.argmax(own))], t[int(np.argmax(other))]

    def log(self, blocks, thorough=None, tell=None, gap=20.0):
        """blocks: sound as it comes, pieces of any length. Yields a play when it is over: title, start and end in seconds of the recording, the place in the title where it began, evidence.
        tell(kind, facts) hears at once of 'start', 'place' (every STEP seconds) and 'end'."""
        tell = tell or (lambda kind, facts: None); have, t0, t, now = np.zeros(0, np.float32), 0.0, 0.0, None                     # t0: when `have` begins
        part = lambda a, z: have[max(0, int((a - t0) * SR)):max(0, int((z - t0) * SR))]
        def edge(p, a, way):
            """Second of the recording where title p begins (way -1) or stops (1); the ten seconds from a on hold some of it."""
            shift = p["shift"]; sound = lambda b, e: v9.evidence(v9.phases(q), self.title(p["title"]), int(round((shift + b) * SR)))[0] if (q := self.hear(part(b, e))) is not None else 0
            a = max(max(range(0, 8, 2), key=lambda k: sound(a + k, a + k + 3)) + a, t0); z = a + 3               # its surest three seconds
            while True:
                b, e = (max(t0, a - 8), z) if way < 0 else (a, min(t0 + len(have) / SR, z + 8)); s = b + self.between(part(b, e), p["title"], shift + b, a - b, z - b)[way > 0]
                if way < 0 and (s > b + .3 or b <= t0) or way > 0 and (s < e - .3 or e >= t0 + len(have) / SR - .01): return s
                a, z = (b, b + 4) if way < 0 else (e - 4, e)                             # it goes on: again from there, as the clocks drift
                if not (r := self.follow(part(a, z), p["title"], shift + a)): return s
                shift = r["at"] - a
        def loud(p, n, upto):
            """Adds up how loud the title and the rest are, ten seconds at a time."""
            while p["done"] < upto - 1: a = p["done"]; p["done"] = min(a + WINDOW, upto); v = p["all"][n]; p["loud"] += self.level(part(a, p["done"]), n, v[0] + a, v[4])
        def close(new=None):
            """The play is over: the title that explains most of it, from where to where, and how loud. If several explain it equally well, the shortest: of that one the most was heard."""
            A = now["all"]; same = [m for m, v in A.items() if v[1] > max(v[1] for v in A.values()) - v9.SURE]; n = min(same, key=lambda m: len(self.title(m))); last = max(v[3] for v in A.values()); end = float(max(edge(dict(title=m, shift=v[0]), last - WINDOW, 1) for m, v in A.items() if v[3] == last))
            if n != now["first"]: now["start"] = min(now["start"], max(t0, edge(dict(title=n, shift=A[n][2]), now["start"], -1)))            # it may begin otherwise than the version that was believed at first
            if new and end > new["start"] + .3 and (b := max(new["start"] - 4, now["start"], t0)) < new["start"] - 1:         # both claim some seconds
                end, start = (float(b + s) for s in self.meet(part(b, end + 4), n, new["title"], A[n][0] + b, new["shift"] + b, new["start"] - b, end - b)); new.update(start=start)
            end = max(end, now["start"] + .1); loud(now, n, end); u, r = now["loud"]
            play = dict(title=n, start=round(now["start"], 2), end=round(end, 2), seconds=round(end - now["start"], 2), begins_at=round(max(0, A[n][2] + now["start"]), 2), level=round(float(np.clip(10 * np.log10((u + 1e-9) / (r + 1e-9)), -30, 30)), 1), evidence=round(A[n][1], 1), windows=now["windows"], also=[m for m in same if m != n]); tell("end", play); return play
        for b in blocks:
            have = np.concatenate([have, np.asarray(b, np.float32)])
            while t + WINDOW <= t0 + len(have) / SR:
                x, K, r, kept = part(t, t + WINDOW), {}, None, None
                if now:                                                                # the title, and those that hold the same sound and explain the play nearly as well
                    K = {q["title"]: q for q in self.every.pool.map(lambda m: self.follow(x, m, now["all"][m][0] + t), now["all"]) if q}; kept = K.pop(now["title"], None)
                    r = self.exact(self.hear(x), kept) if kept and now["windows"] == 1 else kept or max(K.values(), key=lambda q: q["evidence"], default=None)            # exact: the first window may have held only a second of the title, and too early for its true place
                if r := r or self.ask(x, thorough, True):
                    n, shift = r["title"], r["at"] - t
                    if now and n not in now["all"] and abs(shift - now["shift"]) < 1: now["all"][n] = [shift, 0.0, shift, 0, 0]                       # the same second of another title: a second copy of it, and the same play
                    if not now or n not in now["all"] or abs(shift - now["all"][n][0]) >= .1:                                                   # another title, or another place in it
                        new = dict(title=n, first=n, shift=shift, windows=0, loud=np.zeros(2), all={m: [shift + d, 0.0, shift + d, 0, 0] for m, d in {n: 0, **self.kin(n, r["at"])}.items()}); new["start"] = new["done"] = max(0, edge(new, t, -1))
                        one = now and n == now["title"] and (kept or abs(shift - now["shift"]) < 2 or new["start"] < edge(now, now["last"] - WINDOW, 1) - 2)        # still the same play
                        if one and new["start"] >= now["start"] + WINDOW: loud(now, n, min(now["last"], new["start"])); now["done"] = new["start"]; now["all"][n][0] = shift        # some sound was lost, and it goes on at another place
                        else:
                            if one: now.update(start=new["start"], done=new["start"], all=new["all"])                            # a song that repeats itself was heard at the wrong place first
                            else:
                                if now: yield close(new)
                                now = new; tell("start", dict(title=n, start=round(now["start"], 1), at=r["at"]))
                            K = {q["title"]: q for q in self.every.pool.map(lambda m: self.follow(x, m, now["all"][m][0] + t), now["all"]) if q}; r = K.pop(n, r)            # all from the same start, or a version loses by some milliseconds
                    for m, q in {**K, n: r}.items(): v = now["all"][m]; v[0], v[1], v[3], v[4] = q["at"] - t, v[1] + q["evidence"], t + WINDOW, q["ppm"]
                    best = max(now["all"], key=lambda m: now["all"][m][1]); now.update(title=best, shift=now["all"][best][0], last=t + WINDOW, windows=now["windows"] + 1, all={m: v for m, v in now["all"].items() if v[1] > .9 * now["all"][best][1] - 4 * v9.SURE}); tell("place", dict({**K, n: r}.get(best, r), heard=t))
                    if t - now["done"] > 60: loud(now, best, t)
                elif now and t + WINDOW - now["last"] > gap: yield close(); now = None
                t += STEP if now else WINDOW                                         # nothing plays: no sound is asked twice
            keep = min(t, now["last"] - 6 if now else t) - 110                         # what edges may still need
            if keep - t0 > 30: have = part(keep, 1e12).copy(); t0 = t0 + int((keep - t0) * SR) / SR
        if now: yield close()

    def changed(self, x):
        """Is it one of the titles at another speed? v8 proposes title, place and speed, the phase decides (tests F17 and F25). x: 10 s."""
        import v8, speed as S
        x = np.asarray(x[:10 * SR]); f = self.folder / "peaks.pkl"
        if len(x) < 10 * SR or ready(x) is None or not self.C: return None
        if self.old is None:
            if not f.exists(): f.write_bytes(pickle.dumps({n: v8.peaks(self.title(n) / 32768) for n in self.number}, protocol=5))
            self.old = v8.Catalogue(pickle.loads(f.read_bytes()))
        d, best = len(x) / SR, None
        for n, _, place, speed in [tuple(g[:4]) for g in self.old.search(v8.peaks(x), d)[:2]]:
            z, s, at = S.judged(np.r_[x, np.zeros(SR)] * 32767.0, self.title(n).astype(float), d / 2, speed, place + speed * d / 2)
            if not best or z > best["evidence"]: best = dict(title=n, speed=round(float(s), 5), at=round(float(at), 3), evidence=round(float(z), 1), over=round(float(z - self.limit - S.MORE), 1))
        return best if best and best["over"] >= 0 else None


def arrival(x, y, s, d):
    """x begins about at sample s of y, whose clock differs by d: the second of the strongest arrival, looked for in steps of a sample, 16 ms to each side."""
    u, w = v9.phases(x)[1], v9.LONG; n, (lo, hi, f, _), sound = len(u), v9.bins(w), np.zeros((len(u) + 1) * w // 2, np.float32); i, j = max(0, -s), min(len(sound), len(y) - s); sound[i:j] = y[s + i:s + j]; Y = v9.frames(sound, w // 2, lo, hi, w)
    P = (u * Y * np.exp(-2j * np.pi * f * d * (np.arange(n) * w / 2 / SR)[:, None])).sum(0); P *= np.maximum(v9.power(P) / (n * v9.power(Y).sum(0) + 1e-3) - 1 / n, 0) / (np.abs(P) + 1e-9)          # bands count as far as they agree
    lag = np.arange(-512, 513) / SR; return s / SR + float(lag[np.abs(np.exp(2j * np.pi * lag[:, None] * f) @ P).argmax()])


def line_up(master, takes):
    """Where in the master does each take begin (seconds), and by how many millionths must it be stretched to fit (ppm). None for a take that is not in it."""
    with tempfile.TemporaryDirectory() as d:
        C = Catalogue(d); C.change([("master", master, {})]); out = []
        for x in takes:
            best = None
            for a in range(0, max(1, len(x) - 5 * SR), 10 * SR):                       # the first ten seconds that agree are enough
                if r := C.ask(x[a:], True): best = dict(at=round(arrival(ready(x[a:a + 10 * SR]), C.title("master"), int(round(r["at"] * SR)), -r["ppm"] * 1e-6) - a / SR, 5), ppm=r["ppm"], evidence=r["evidence"]); break
            out.append(best)
        return out


def stream(source, seconds=1.0, live=False):
    """Sound from a file, an address or a microphone (mic, or mic:NAME of a PulseAudio or PipeWire source), as it comes."""
    if source.split(":")[0] == "mic": where = ["-f", "pulse", "-i", source[4:] or "default"]
    elif "://" in source: where = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "30", "-i", source]
    else: where = [*SAFE[3:], *(["-re"] if live else []), "-i", os.path.abspath(source)]
    p = subprocess.Popen(["ffmpeg", *SAFE[:3], *where, "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL); n, some = int(seconds * SR) * 4, False
    try:
        while b := p.stdout.read(n): some = True; yield np.nan_to_num(np.frombuffer(b[:len(b) // 4 * 4], np.float32)).clip(-4, 4)
        if not some: raise NoSound(p.stderr.read().decode(errors="replace").strip()[-300:] or "no sound in it that can be read")
    finally: p.kill(); p.wait()


# ---- a play log in the forms other programs read

def clock(s, mark="."): s = round(s * 1000); return f"{s // 3600000:02d}:{s // 60000 % 60:02d}:{s // 1000 % 60:02d}{mark}{s % 1000:03d}"

def written(plays, form, name="recording"):
    if form == "json": return json.dumps(plays, indent=1, ensure_ascii=False)
    if form == "labels": return "".join(f"{p['start']:.3f}\t{p['end']:.3f}\t{p['title']}\n" for p in plays)                                  # Audacity: File, Import, Labels
    if form == "cue":                                                                  # a CUE sheet, as mixes and live recordings carry
        q = lambda t: t.replace('"', "'").replace("\n", " "); return f'FILE "{q(name)}" WAVE\n' + "".join(f'  TRACK {i:02d} AUDIO\n    TITLE "{q(p["title"])}"\n    INDEX 01 {int(p["start"] // 60):02d}:{int(p["start"] % 60):02d}:{int(p["start"] % 1 * 75):02d}\n' for i, p in enumerate(plays, 1))
    if form == "srt": return "".join(f"{i}\n{clock(p['start'], ',')} --> {clock(p['end'], ',')}\n{p['title']}\n\n" for i, p in enumerate(plays, 1))
    import csv, io
    f = io.StringIO(); w = csv.writer(f); w.writerow(["title", "start", "end", "seconds", "begins at second of the title", "dB over everything else", "evidence in nats", "windows", "could also be"])
    for p in plays: w.writerow([("'" if p["title"][:1] in "=+-@\t\r" else "") + p["title"], clock(p["start"]), clock(p["end"]), p["seconds"], p["begins_at"], p["level"], p["evidence"], p["windows"], "; ".join(p["also"])])          # ' : a title must not become a formula in a spreadsheet
    return f.getvalue()
