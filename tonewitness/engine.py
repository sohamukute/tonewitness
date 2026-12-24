"""Retrace as a product: your own titles in a folder, and these questions about any recording.
    ask        which title is it, and where in it are we
    follow     is that title still playing at that place (works in far more noise than a search, because only one place is tried)
    log        what played from when to when, in a long recording or in a stream that never ends
    line_up    where in a master recording does this take begin, to a fraction of a millisecond, and how fast does its clock run
    changed    is it one of the titles, played faster or slower
Search and judge are version 10 as tested (../versions/v10.py, ../versions/v9.py); nothing of them is changed here."""
import json, os, pickle, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "versions"))
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread for each library, before numpy comes in
import numpy as np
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
    with tempfile.NamedTemporaryFile() as t:
        if name == "the upload": t.write(source); t.flush(); source = t.name
        p = subprocess.run(["ffmpeg", *SAFE, "-i", os.path.abspath(source), *(["-t", str(most)] if most else []), "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
    x = np.frombuffer(p.stdout[:len(p.stdout) // 4 * 4], np.float32)
    if not len(x): raise NoSound(f"{name}: no sound in it that can be read")
    return np.nan_to_num(x, posinf=0, neginf=0).clip(-4, 4)


def ready(x):
    """One loudness and one 16-bit step of noise, as in the tests. None if there is nothing to hear."""
    x = np.asarray(x, np.float64); top = np.abs(x).max() if len(x) else 0
    return None if top < 1e-4 or len(x) < SR // 2 else x / top * 20000 + np.random.default_rng(len(x)).normal(size=len(x))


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


class Share:
    """Every so-and-so-many-th piece, for one core."""
    def __init__(self, P, i, n): self.P, self.g = P, range(i, len(P.songs), n); self.songs = [P.songs[g] for g in self.g]
    def song(self, j): return self.P.song(self.g[j])


class Everywhere:
    """v10's search at every place of every title, on several cores."""
    def __init__(self, C): self.E, self.P, self.pool = v10.Everywhere(), Pieces(C), ThreadPoolExecutor(CORES)
    def places(self, C, xs, most=60, leave=None):
        def part(i):
            S = Share(self.P, i, CORES); return [[(S.g[j], s) for j, s in b] for b in self.E.places(S, xs)] if S.songs else [[] for _ in xs]
        out = []
        for shares in zip(*self.pool.map(part, range(CORES))):                         # each share's best first: taken in turn, as the judge looks at all of them again
            out.append([self.P.back(*p) for p in [q for row in zip_longest(shares) for q in row][:most]])
        return out


def zip_longest(rows): return [[r[j] for r in rows if j < len(r)] for j in range(max(map(len, rows), default=0))]


class Catalogue:
    """Your titles in one folder: their sound (230 MB an hour), the index, and facts.json."""
    def __init__(self, folder):
        self.folder, self.lock = Path(folder), threading.RLock(); self.folder.mkdir(parents=True, exist_ok=True); self.open()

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
                    if n in facts: out.write(self.C.sound[b:z].tobytes()); i = np.sort(order[cut[m]:cut[m + 1]]); ks.append(key[i]); ts.append((self.C.at[i].astype(np.int64) + (a - b) // v9.HOP).astype(np.uint32)); songs.append([n, a, a + z - b]); a += z - b
                for n, y, more in add:
                    if callable(y): y = y()                                       # read only now: a film alone holds a gigabyte
                    if len(y) < SR: raise NoSound(f"{n}: shorter than a second")
                    if np.abs(y).max() < 1e-3: raise NoSound(f"{n}: silent")
                    y = np.rint(np.asarray(y, np.float32) * (0.5 / np.abs(y).max()) * 32767).astype(np.int16); long = len(y) / SR; y = np.pad(y, (LEAD, -len(y) % v9.HOP)); k, t = v9.keys(y); out.write(y.tobytes())
                    ks.append(k); ts.append((t + a // v9.HOP).astype(np.uint32)); songs.append([n, a, a + len(y)]); a += len(y); facts[n] = dict(seconds=round(long, 2), added=time.strftime("%F %T"), **more)
            k = np.concatenate(ks) if ks else np.zeros(0, np.uint32); np.savez(d / "keys.npz", at=np.concatenate(ts)[np.argsort(k, kind="stable")] if ks else k, first=np.r_[0, np.bincount(k, minlength=(v9.HI - v9.LO) << 2 * v9.J).cumsum()]); (d / "songs.json").write_text(json.dumps(songs)); (d / "facts.json").write_text(json.dumps(facts, indent=1))
            for f in ("songs.i16", "songs.json", "keys.npz", "facts.json"): os.replace(d / f, self.folder / f)
            (self.folder / "peaks.pkl").unlink(missing_ok=True); self.open()

    # ---- questions

    def ask(self, x, thorough=None):
        """x: sound at 32 kHz. None, or title, second in it (less than 0 if the title has not begun yet), evidence, by how much the evidence is over the limit, ppm (millionths by which the recording runs faster than the title), and the step that found it.
        thorough: search every place where the quick steps find nothing; by itself if that takes 3 s at most."""
        x, C = ready(np.asarray(x)[:int(WINDOW * SR)]), self.C
        if x is None or C is None: return None
        if thorough is None: thorough = C.songs[-1][2] / SR / 3600 * 1.5 / CORES < 3
        (found, step), = v9.ask(C, [x], self.every if thorough else None)
        return dict(title=found[0][0], at=round(found[0][2] - LEAD / SR, 4), evidence=round(found[0][1], 1), over=round(found[0][1] - C.bar, 1), ppm=round(-found[0][3] * 1e6), step=step) if step else None

    def follow(self, x, title, at):
        """The same if the title plays at that second of it, give or take 16 ms; else None. A recording that begins before the title or goes on after its end is allowed."""
        x = ready(x)
        if x is None: return None
        z, s, d = v9.evidence(v9.phases(x), self.title(title), int(round(at * SR)))
        return dict(title=title, at=s / SR, evidence=round(float(z), 1), over=round(float(z - STAY), 1), ppm=round(-d * 1e6), step=0) if z >= STAY else None

    def between(self, x, title, at, a, z):
        """From where to where the title sounds in x, which begins at second `at` of it, when it surely sounds from a to z. There each band's factor is learned; then every 1/64 s
        speaks for or against the title, and the sums say where it begins and stops."""
        s, y, sound = int(round(at * SR)), self.title(title), np.zeros(max(len(x), v9.W), np.float32); i, j = max(0, -s), min(len(x), len(y) - s); q = ready(x)
        if j > i: sound[i:j] = y[s + i:s + j]
        Y = v9.frames(sound, v9.HOP, *v9.bins(v9.W)[:2]); P = v9.phases(q)[0] * Y; A, Z = int(a * SR / v9.HOP), max(int(z * SR / v9.HOP), int(a * SR / v9.HOP) + 8); n = len(P[A:Z])
        h, e = P[A:Z].sum(0), v9.power(Y[A:Z]).sum(0) + 1e-3; r = np.abs(h) / np.sqrt(n * e); r *= np.maximum(1 - 1 / (n * r ** 2 + 1e-9), 0); k = h.conj() / (np.abs(h) + 1e-9) * r / np.sqrt(e / n)      # a band counts as far as it agrees
        c, m, v = (P * k).real.sum(1), (np.abs(Y * k) * r).sum(1), v9.power(Y * k).sum(1) / 2 + 1e-6; g = np.clip((c[A:Z] * m[A:Z]).sum() / ((m[A:Z] ** 2).sum() + 1e-9), .2, 1.5) * m; L = (g * c - g ** 2 / 2) / v
        return (A - int(np.argmax(np.r_[0, np.cumsum(L[:A][::-1])]))) * v9.HOP / SR, (Z + int(np.argmax(np.r_[0, np.cumsum(L[Z:])]))) * v9.HOP / SR

    def log(self, blocks, thorough=None, tell=None, gap=20.0):
        """blocks: sound as it comes, pieces of any length. Yields a play when it is over: title, start and end in seconds of the recording, the place in the title where it began, evidence.
        tell(kind, facts) hears at once of 'start', 'place' (every STEP seconds) and 'end'."""
        tell = tell or (lambda kind, facts: None); have, t0, t, now = np.zeros(0, np.float32), 0.0, 0.0, None                     # t0: when `have` begins
        part = lambda a, z: have[max(0, int((a - t0) * SR)):max(0, int((z - t0) * SR))]
        def edge(p, a, way):
            """Second of the recording where title p begins (way -1) or stops (1); the ten seconds from a on hold some of it."""
            shift = p["shift"]; sound = lambda b, e: v9.evidence(v9.phases(q), self.title(p["title"]), int(round((shift + b) * SR)))[0] if (q := ready(part(b, e))) is not None else 0
            a = max(max(range(0, 8, 2), key=lambda k: sound(a + k, a + k + 3)) + a, t0); z = a + 3               # its surest three seconds
            while True:
                b, e = (max(t0, a - 8), z) if way < 0 else (a, min(t0 + len(have) / SR, z + 8)); s = b + self.between(part(b, e), p["title"], shift + b, a - b, z - b)[way > 0]
                if way < 0 and (s > b + .3 or b <= t0) or way > 0 and (s < e - .3 or e >= t0 + len(have) / SR - .01): return s
                a, z = (b, b + 4) if way < 0 else (e - 4, e)                             # it goes on: again from there, as the clocks drift
                if not (r := self.follow(part(a, z), p["title"], shift + a)): return s
                shift = r["at"] - a
        def close():
            end = max(edge(now, now["last"] - WINDOW, 1), now["start"] + .1); play = dict(title=now["title"], start=round(now["start"], 2), end=round(end, 2), seconds=round(end - now["start"], 2), begins_at=round(max(0, now["shift"] + now["start"]), 2), evidence=round(now["evidence"], 1), windows=now["windows"]); tell("end", play); return play
        for b in blocks:
            have = np.concatenate([have, np.asarray(b, np.float32)])
            while t + WINDOW <= t0 + len(have) / SR:
                x = part(t, t + WINDOW); r = self.follow(x, now["title"], now["shift"] + t) if now else None
                if not r and (r := self.ask(x, thorough)) and now and r["title"] == now["title"] and abs(r["at"] - t - now["shift"]) < 0.1: pass
                elif r and r["step"]:                                                 # another title, or another place in it
                    if now: yield close()
                    now = dict(title=r["title"], shift=r["at"] - t, evidence=0, windows=0); now["start"] = max(0, edge(now, t, -1)); tell("start", dict(title=r["title"], start=round(now["start"], 1), at=r["at"]))
                if r: now.update(shift=r["at"] - t, last=t + WINDOW, evidence=now["evidence"] + r["evidence"], windows=now["windows"] + 1); tell("place", dict(r, heard=t))
                elif now and t + WINDOW - now["last"] > gap: yield close(); now = None
                t += STEP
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
    f = io.StringIO(); w = csv.writer(f); w.writerow(["title", "start", "end", "seconds", "begins at second of the title", "evidence in nats", "windows"])
    for p in plays: w.writerow([("'" if p["title"][:1] in "=+-@\t\r" else "") + p["title"], clock(p["start"]), clock(p["end"]), p["seconds"], p["begins_at"], p["evidence"], p["windows"]])          # ' : a title must not become a formula in a spreadsheet
    return f.getvalue()
