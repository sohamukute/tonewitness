"""F37: is an advert found in a shop, once, under its own name, and is it said how clearly it was heard? No shop was visited. Everything that can be real is real, and the parts are put together here:
adverts     from the loudspeaker tapes of an American chain of department stores (1988 to 1991) and from the shop radio of another chain (2025), cut at their pauses (data/dl_shopradio, Internet Archive)
music       songs of that shop radio between the adverts, never in the catalogue
shops       twelve grocery shops in Finland, recorded with microphones worn in the ears (TUT Acoustic Scenes 2016, data/dl_shops)
rooms       the measured answers of eleven shops (Traer and McDermott 2016): four ceiling loudspeakers, each at its own distance, with four of these rooms
in between  AAC at 48 kbit/s, a compressor 4:1, loudspeakers from 150 Hz to 10 kHz, a recorder whose clock is off by up to 50 millionths
Shops, rooms and tapes are divided by lot into one half to learn with and one half for the test, which is asked once, after its limits were written.
usage: python3 tests/f37_shop.py make_titles learn | make learn 0 | run learn 0 | single learn 0 | speech learn 0 | show learn [new or old [100]]          (learn or test; 0 to 5: the shop, 6: amplifier off, 7: a programme of unknown adverts, 8: versions)"""
import functools, json, math, os, subprocess, sys, time; sys.path[:0] = ["versions", "tests", "tonewitness"]
import fresh, numpy as np, rooms
from pathlib import Path
from scipy import signal
import engine as E

HERE = Path(__file__).resolve().parent.parent; D, DIR, SR = HERE / "data", HERE / "data/f37", 32000
LEVELS, PLAYS = (10, 5, 0, -5, -10, -15, -20), 40                                               # dB of the advert over the shop, A-weighted; plays of catalogue titles in each shop
WHAT = {7: "strange", 8: "versions"}
SHOPS = "a050 a051 a105 a110 a113 a116 b084 b085 b086 b087 b103 b106".split()
SHOP = ("SuperMarket", "Supermarket", "Supermerket", "ToyStore", "Bookstore", "DepartmentStore", "DryCleaners")
out = lambda half, k, which="new": HERE / f"results/f37/f37_{which}_{half}_{k}.json"

def halves(names): names = sorted(names); o = np.random.default_rng(37).permutation(len(names)); return dict(learn=sorted(names[i] for i in o[:len(o) // 2]), test=sorted(names[i] for i in o[len(o) // 2:]))
def tapes(): return [f for d in ("kmart_adverts", "kmart_pharmacy") for f in sorted((D / "dl_shopradio" / d).glob("*.ogg"))]
read = functools.lru_cache(2)(lambda f: E.decode(f))

def spots(f, low=8, high=65):
    """The adverts of a tape as (begin, end) in seconds. A pause is where it is 32 dB below its loud parts for a quarter of a second. Cut at every pause of a second; what is still longer than 65 s is cut at its longest pause."""
    x = read(f); k = SR // 50; e = 10 * np.log10(np.mean(x[:len(x) // k * k].reshape(-1, k) ** 2, 1) + 1e-10); q = np.r_[False, e < np.percentile(e, 90) - 32, False]; P = [(a / 50, b / 50) for a, b in np.flatnonzero(np.diff(q.astype(int))).reshape(-1, 2) if b - a >= 12]
    def cut(a, z):
        inside = [p for p in P if p[0] > a and p[1] < z]; b, e = max(inside, key=lambda p: p[1] - p[0], default=(0, 0)); return cut(a, b) + cut(e, z) if e - b >= 1 or e and z - a > high else [(a, z)]
    first, last = (P[0][1] if P and P[0][0] == 0 else 0), (P[-1][0] if P and P[-1][1] >= len(e) / 50 else len(e) / 50); return [(a, z) for a, z in cut(first, last) if low <= z - a <= high]

def shop(code):
    """All that was recorded in one shop, one after the other."""
    return np.concatenate([E.decode(f) for f in sorted((D / "dl_shops/audio").glob(f"{code}_*.wav"), key=lambda f: int(f.stem.split("_")[1]))])

def through(x):
    """x as AAC at 48 kbit/s and back."""
    raw = ("-f", "f32le", "-ar", str(SR), "-ac", "1"); f = lambda b, *a: subprocess.run(["ffmpeg", "-v", "error", *a, "-"], input=b, capture_output=True, check=True).stdout
    y = np.frombuffer(f(f(x.astype(np.float32).tobytes(), *raw, "-i", "-", "-c:a", "aac", "-b:a", "48k", "-f", "adts"), "-f", "aac", "-i", "-", *raw), np.float32)[1024:]; return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]      # 1,024 samples: the codec's own delay

def squeezed(x, ratio=4):
    """A compressor as in a shop's amplifier: 50 ms, 4:1 from 15 dB below the loudest parts on."""
    a = math.exp(-1 / (.05 * SR)); e = np.sqrt(np.maximum(signal.lfilter([1 - a], [1, -a], x.astype(np.float64) ** 2), 1e-12)); t = np.percentile(e, 99) * 10 ** (-15 / 20); return x * np.minimum(1, (e / t) ** (1 / ratio - 1))

def sent(x):
    """One item of the programme on its way to the loudspeaker: loudness, codec, compressor, 150 Hz to 10 kHz."""
    return np.float32(signal.sosfilt(np.r_[signal.butter(2, 150, "high", fs=SR, output="sos"), signal.butter(4, 10000, fs=SR, output="sos")], squeezed(through(x / x.std() * .1))))

def heard(x, H, rng):
    """Out of four ceiling loudspeakers: the nearest 2 to 4 m from the microphone, the others further away, each in another shop's room but the first."""
    r = [rng.uniform(2, 4), rng.uniform(4, 8), rng.uniform(6, 12), rng.uniform(8, 16)]; z = np.zeros(len(x), np.float32)
    for d, h in zip(r, H): h = h / np.sqrt(np.sum(h ** 2)); k = int((d - r[0]) / 343 * SR); z[k:] += signal.oaconvolve(x, np.float32(h * r[0] / d))[:len(x) - k]
    return z

ear = lambda f: (12194 ** 2 * f ** 4 / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2)) * (f ** 2 + 12194 ** 2))) ** 2 * 1.585
def loud(x): f, p = signal.welch(x, SR, nperseg=2048); return 10 * np.log10(np.sum(ear(np.maximum(f, 1)) * p) + 1e-20)      # dB, A-weighted

def make_titles(half):
    """Three catalogues out of this half's tapes: the titles; every fifth advert, which the program shall not know; and versions of ten titles."""
    F = halves([f.stem for f in tapes()] + ["familydollar2025"])[half]; A = []
    for f in tapes():
        if f.stem in F: x = read(f); A += [(f"{f.stem} {i + 1:02}", x[int(a * SR):int(b * SR)].copy(), {}) for i, (a, b) in enumerate(spots(f))]
    if "familydollar2025" in F: A += [(f.stem, E.decode(f), {}) for f in sorted((D / "dl_shopradio/familydollar2025").glob("*z-FD*"))]
    K = E.Catalogue(DIR / f"all_{half}"); K.change(A); L = {n: len(y) / SR for n, y, _ in A}; same = {n: {n} for n in L}       # an advert that is on several tapes, as long to 2% and with ten seconds in common, comes in once
    for n in L:
        if any(m != n and abs(v / L[n] - 1) < .02 for m, v in L.items()):
            for m in {m for q in (.25, .5, .75) for m in K.kin(n, q * L[n] - 5) if abs(L[m] / L[n] - 1) < .02}: g = same[n] | same[m]; same |= {k: g for k in g}
    first = [next(n for n in L if n in same[k]) for k in L]; print(half, len(A), "adverts, further copies:", [n for n, f in zip(L, first) if n != f], flush=True); A = [a for a, f in zip(A, first) if a[0] == f]; S, T = A[::5], [a for i, a in enumerate(A) if i % 5]; rng = np.random.default_rng([37, half == "test", 8]); V = []
    for i in rng.permutation([i for i, a in enumerate(T) if len(a[1]) >= 25 * SR])[:10]:                                      # three versions of ten adverts: whole; its first 10 and last 5 seconds; the last 5 seconds spoken by somebody else
        n, y, _ = T[i]; other = S[int(rng.integers(len(S)))][1]; join = lambda a, b: np.concatenate([a[:-640], a[-640:] * np.linspace(1, 0, 640) + b[:640] * np.linspace(0, 1, 640), b[640:]]).astype(np.float32); V += [(f"{n}, whole", y, {}), (f"{n}, short", join(y[:10 * SR], y[-5 * SR:]), {}), (f"{n}, other end", join(y[:-5 * SR], other[SR:6 * SR] * (y.std() / other.std())), {})]
    for what, a in (("strange", S), ("titles", T), ("versions", V)): K = E.Catalogue(DIR / f"{what}_{half}"); assert not K.facts, "is there already"; K.change(a); print(half, what, len(a), "adverts", round(K.hours * 60, 1), "min, limit", round(K.limit, 1))

def drift(y, ppm):
    """y as a recorder hears it whose clock runs ppm millionths faster."""
    n, k = int(len(y) * (1 + ppm * 1e-6)), 30 * SR; out = np.empty(n, np.float32)
    for i in range(0, n, k): p = np.arange(i, min(i + k, n)) / (1 + ppm * 1e-6); a = max(int(p[0]) - 64, 0); part = signal.resample_poly(y[a:int(p[-1]) + 66], 4, 1); out[i:i + len(p)] = np.interp((p - a) * 4, np.arange(len(part)), part)
    return out

def day(A, played, songs, noise, H, rng, levels=LEVELS):
    """A programme as the microphone hears it, and what was played: title, begin, end, dB over the shop. Some seconds of a song, then a block of one to three adverts with the shop as loud as `levels` says, and so on."""
    P, x, L, todo = [], [np.zeros(3 * SR, np.float32)], [], list(played); quiet = lambda: x.append(np.zeros(int(rng.uniform(.2, .8) * SR), np.float32))
    while todo:
        y = read(songs[int(rng.integers(len(songs)))]); n = int(rng.uniform(12, 25) * SR); a = int(rng.integers(5 * SR, len(y) - n - 5 * SR)); y = y[a:a + n]; x.append(sent(y) * np.float32(np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / SR))); quiet()
        L = L or [int(l) for l in rng.permutation(levels)]; level = L.pop()
        for n in todo[:int(rng.integers(1, 4))]: todo.pop(0); a = sum(map(len, x)); y = A(n); x.append(sent(y)); P.append((n, a, a + len(y), level)); quiet()
    x = np.concatenate([*x, np.zeros(8 * SR, np.float32)]); x = heard(x, H, rng); z = np.roll(np.tile(np.float32(noise), len(x) // len(noise) + 1)[:len(x)], int(rng.integers(len(noise)))); ppm = float(rng.uniform(-50, 50))
    t, g = zip(*[(s, loud(x[a:b]) - loud(z[a:b]) - l) for _, a, b, l in P for s in (a, b)])                       # the shop gets louder or quieter during the music; nobody touches the amplifier
    for a in range(0, len(x), 60 * SR): z[a:a + 60 * SR] *= np.float32(10 ** (np.interp(np.arange(a, min(a + 60 * SR, len(x))), t, g) / 20))
    c = (1 + ppm * 1e-6) / SR; return drift(x + z, ppm), dict(ppm=round(ppm, 1), plays=[dict(title=n, start=round(a * c, 3), end=round(b * c, 3), level=l) for n, a, b, l in P])

def make(half, k):
    """Shop k of this half; 6: its shops with the amplifier off; 7: a programme of adverts that are not in the catalogue; 8: three versions of each of ten adverts."""
    k = int(k); rng = np.random.default_rng([37, half == "test", k]); K = E.Catalogue(DIR / f"{WHAT.get(k, 'titles')}_{half}"); own = sorted(K.number); shops = halves(SHOPS)[half]; M = {n: h for n, h in rooms.mit().items() if any(s in n for s in SHOP)}; H = [M[n] for n in halves(M)[half]]
    if k == 6: x, T = np.concatenate([shop(c) for c in shops]), dict(plays=[])
    else:
        deck = [n for j in range(6) for n in np.random.default_rng([37, half == "test", 99, j]).permutation(own)][PLAYS * k:PLAYS * (k + 1)] if k < 6 else rng.permutation(own)       # every advert once before any comes again
        x, T = day(lambda n: K.title(str(n)) / 32768, deck, halves([f for f in sorted((D / "dl_shopradio/familydollar2025").glob("*.m4a")) if "z-FD" not in f.stem])[half], shop(shops[k % 6]), [H[(k + j) % len(H)] for j in range(4)], rng, LEVELS if k < 6 else LEVELS[:3])
    x *= np.float32(20000 / np.abs(x).max()); f = DIR / f"{half}_{k}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", f"{f}.flac"], input=b"".join(np.rint(x[a:a + SR] + rng.normal(size=len(x[a:a + SR])) * .5).astype(np.int16).tobytes() for a in range(0, len(x), SR)), check=True)
    f.with_suffix(".json").write_text(json.dumps(dict(T, shop=shops[k] if k < 6 else "all", seconds=len(x) / SR))); print(half, k, round(len(x) / SR / 60, 1), "min,", len(T["plays"]), "plays, clock", T.get("ppm"), flush=True)

def run(half, k, which="new"):
    t = time.time(); r = subprocess.run([sys.executable, "-W", "ignore", dict(new="tonewitness", old="older/f35")[which], "-c", str(DIR / f"{'versions' if int(k) == 8 else 'titles'}_{half}"), "log", str(DIR / f"{half}_{k}.flac"), "--as", "json"], capture_output=True, text=True, cwd=HERE, env={**os.environ, "PYTHONPATH": f"{HERE}:{HERE}/review"})
    assert r.returncode == 0, r.stderr[-600:]; out(half, k, which).write_text(r.stdout); print(which, half, k, len(json.loads(r.stdout)), "entries,", round(time.time() - t), "s", flush=True)

def speech(half, k):
    """The same shop through a microphone path made for calls: noise suppression, automatic level, Opus at 24 kbit/s. Station k + 100."""
    f = lambda n: DIR / f"{half}_{n}"; k = int(k)
    with open(f(f"{k + 100}.opus"), "wb") as o: subprocess.run(["ffmpeg", "-v", "error", "-i", f(f"{k}.flac"), "-af", "highpass=f=100,afftdn=nr=20:nf=-30:tn=1,dynaudnorm=f=250:g=15", "-c:a", "libopus", "-b:a", "24k", "-application", "voip", "-f", "ogg", "-"], stdout=o, check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f(f"{k + 100}.opus"), "-ar", str(SR), f(f"{k + 100}.flac")], check=True); f(f"{k + 100}.json").write_text(f(f"{k}.json").read_text()); print(half, k + 100, "made", flush=True)

def single(half, k):
    """For comparison: only the middle ten seconds of every play, asked once: the classic pair hash (our copy, it always gives an answer) and this program's `ask`, which names a title or none."""
    import tempfile, retrace as R7; from scipy.io import wavfile
    def cqt(x):
        with tempfile.NamedTemporaryFile(suffix=".wav") as w: wavfile.write(w.name, SR, np.float32(x / np.abs(x).max())); y = R7.decode(w.name); return R7.cqt(y), len(y) / R7.SR
    K = E.Catalogue(DIR / f"titles_{half}"); I = R7.Index(invariant=False, cap=R7.CAP); x = E.decode(DIR / f"{half}_{k}.flac"); rows = []
    for n in K.number: S, d = cqt(K.title(n) / 32768); I.add(n, R7.pairs(*R7.peaks(S)), d)
    fresh.PAIR = I.build()
    for p in json.loads((DIR / f"{half}_{k}.json").read_text())["plays"]:
        m = (p["start"] + p["end"]) / 2; q = x[int((m - 5) * SR):int((m + 5) * SR)]; S, d = cqt(q); a = fresh.answer("pair", None, R7.peaks(S, R7.QUERY_PER_S), d); r = K.ask(q); rows.append([int(k), p["title"], p["level"], I.names[a["track"]] if a["track"] >= 0 else None, r and r["title"]])
    out(half, k, "single").write_text(json.dumps(rows)); print("single", half, k, len(rows), "pair hash right", sum(r[1] == r[3] for r in rows), "ask right", sum(r[1] == r[4] for r in rows), flush=True)

def result(half, which="new", ks=range(6)):
    """One row for each play: shop, title, level, seconds long; then its entries, the share of it that they hold, how far off beginning and end are, the level that was read. And every entry of a title that did not play then."""
    R, wrong = [], []
    for k in ks:
        if not out(half, k, which).exists(): continue
        T, log = json.loads((DIR / f"{half}_{k}.json").read_text())["plays"], json.loads(out(half, k, which).read_text()); both = lambda p, q: min(p["end"], q["end"]) - max(p["start"], q["start"])
        for p in T: q = [e for e in log if e["title"] == p["title"] and both(p, e) > .5]; R.append(dict(shop=k, title=p["title"], level=p["level"], long=p["end"] - p["start"], n=len(q), share=sum(both(p, e) for e in q) / (p["end"] - p["start"]), start=min((e["start"] for e in q), default=math.nan) - p["start"], end=max((e["end"] for e in q), default=math.nan) - p["end"], read=q[0].get("level") if q else None))
        wrong += [(k, e["title"], e["start"], e["seconds"], e["evidence"], next((p["title"] for p in T if both(p, e) > 0), "nothing")) for e in log if not any(p["title"] == e["title"] and both(p, e) > .5 * e["seconds"] for p in T)]
    return R, wrong

def show(half, which="new", first=0):
    ks = range(int(first), int(first) + 6); R, wrong = result(half, which, ks); med = lambda v: f"{np.median(np.abs(v)):.2f}" if len(v) else "-"; one = {}
    for k in range(6):
        if out(half, k, "single").exists():
            for _, n, l, pair, ask in json.loads(out(half, k, "single").read_text()): one.setdefault(l, []).append((pair == n, ask == n, ask not in (n, None)))
    for l in LEVELS:
        r = [p for p in R if p["level"] == l]; f = [p for p in r if p["n"]]; off = [p["read"] - l for p in f if p["read"] is not None]; s = np.array(one.get(l, np.zeros((0, 3)))).sum(0)
        print(f"{l:4} dB: {len(r):3} plays, once in the log and at least 80% of it {sum(p['n'] == 1 and p['share'] >= .8 for p in r):3} (missing {len(r) - len(f)}, more than one entry {sum(p['n'] > 1 for p in r)}); begins off by {med([p['start'] for p in f])} s, over 1 s {sum(abs(p['start']) > 1 for p in f):2}; ends {med([p['end'] for p in f])} s, over 1 s {sum(abs(p['end']) > 1 for p in f):2}; loudness read {np.median(off) + l if off else math.nan:5.1f} dB, within 3 dB {sum(abs(v) <= 3 for v in off):3}; ten seconds alone: pair hash {s[0]:.0f}, ask {s[1]:.0f}, wrong name {s[2]:.0f} of {len(one.get(l, []))}")
    print("entries of a title that did not play then:", len(wrong)); [print("  ", *w) for w in wrong]
    if ks[0]: return
    for k, what in ((6, "amplifier off"), (7, "adverts that are not in the catalogue")):
        if out(half, k, which).exists(): print(what, round(json.loads((DIR / f"{half}_{k}.json").read_text())["seconds"] / 60, 1), "min:", [(e["title"], e["start"], e["seconds"], e["evidence"]) for e in json.loads(out(half, k, which).read_text())] or "no entry")
    if out(half, 8, which).exists():
        R, wrong = result(half, which, [8]); log = json.loads(out(half, 8, which).read_text())
        for v in ("whole", "short", "other end"): r = [p for p in R if p["title"].endswith(v)]; print(f"versions, {v}: {len(r)} plays, once and under its own name {sum(p['n'] == 1 and p['share'] >= .8 for p in r)}")
        print("   entries under another name:", [(w[1], w[2], "played:", w[5]) for w in wrong], "\n   with more than one name:", [(e["title"], e["also"]) for e in log if e.get("also")])

def lines(half="test"):
    """The limits of F37: for each line what came out, green, red (or amber between them)."""
    R, wrong = result(half); good = lambda p: p["n"] == 1 and p["share"] >= .8; up = [p for p in R if p["level"] >= -10]; E = [abs(p[k]) for p in up if p["n"] for k in ("start", "end")]; a = sum(map(good, up)) / len(up); c, w = float(np.median(E)), float(np.mean([e <= 1 for e in E]))
    low, high = ([p for p in R if p["n"] and p["level"] in l] for l in ((0, -5, -10, -15), (5, 10))); d, h = np.mean([abs(p["read"] - p["level"]) <= 3 for p in low]), np.mean([p["read"] >= 0 for p in high]); got = lambda which, k: json.loads(out(half, k, which).read_text()); empty = [e for k in (6, 7) for e in got("new", k)]
    def v(which): P, w = result(half, which, [8]); return sum(good(p) and p["title"] not in {e[5] for e in w} for p in P), len(w)          # a version counts if it is in the log once and no other title is booked while it plays
    (new, x), (old, y) = v("new"), v("old")
    return dict(a=(a, a >= .95, a < .85), b=(len(wrong), not wrong, len(wrong) > 2), c=((c, w), c <= .1 and w >= .95, c > .5 or w < .85), d=((float(d), float(h)), min(d, h) >= .9, min(d, h) < .75), e=(len(empty), not empty, len(empty) > 1), f=((new, old, x, y), new >= 28 and new > old, new < 25),
                plays=len(R), up=len(up), worst=max(E), by={l: (sum(good(p) for p in R if p["level"] == l), sum(p["level"] == l for p in R), sum(p["n"] > 1 for p in R if p["level"] == l), sum(not p["n"] for p in R if p["level"] == l), round(float(np.median([p["read"] for p in R if p["level"] == l and p["n"]] or [math.nan])), 1)) for l in LEVELS})

def verdict(half="test"):
    for k, v in lines(half).items(): print(f"({k})", v[0], "GREEN" if v[1] else "RED" if v[2] else "AMBER") if len(k) == 1 else print(k, v)

if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "cut":
        for f in tapes(): x = read(f); R = spots(f); print(f"{f.name[:30]:30} {len(x) / SR:6.0f} s, {len(R):3} adverts, together {sum(b - a for a, b in R):5.0f} s:", " ".join(f"{b - a:.0f}" for a, b in R))
    else: globals()[what](*a)
