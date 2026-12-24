"""F36: does the repair for songs that repeat themselves do anything? F35 was green, but the program before the repair did just as well on its stations, so F35 says nothing about the repair.
Here the worst case is forced in every play. The limits were written before the first run.
make   three made-up radio stations with 30 plays each of clips that nobody was asked about, picked as the most dangerous ones: a window of 10 s that ends 1.5 s after the clip has begun agrees, over 27 nats, with another place of
       the same clip, although its true place lies before the 8 s of silence in front of the title and cannot be found. The log asks every 5 s, windows of 10 s; every play begins 8 to 14 s after the one before,
       so that the first window that hears it holds only 1 to 2 s of it and nothing of the clip before.
       Station 0 without noise, 1 with a restaurant 10 dB below the music, 2 with a canteen as loud as the music; rooms that no test has used. Catalogue: these 90 clips.
new    the program of F35, with the repair        old    the program of F34, without it
fault  of a play: not exactly one entry with its title, or beginning, end or the place in the title off by more than 1 s
usage: python3 tests/f36_loops.py make | run new 0 | run old 0 | show        (old: the program before the repair, from an older commit, in older/)"""
import concurrent.futures as cf, functools, itertools, json, math, multiprocessing, os, subprocess, sys, time; sys.path[:0] = ["versions", "tests", "tonewitness"]
import fresh, numpy as np, rooms, f34_log as G, f35_log as H, v10_new as N, v9, v10
from scipy import signal
from scipy.io import wavfile

HERE, SR, RATE, DIR, LEAD, SHORT = N.HERE, N.SR, G.RATE, N.HERE / "data/f36", 8, 1.5
out = lambda which, k: HERE / f"results/f36/f36_{which}_{k}.json"
every = functools.cache(v10.Everywhere)

def danger(y):
    """The most evidence for a wrong place when a window of 10 s holds only the clip's first 1.5 s, at its end. The clip has 8 s of silence in front, as in the program's catalogue, so the true place lies half a second before
    the catalogue's sound begins and cannot be found; a copy of these 1.5 s half a second or more later can. The copies are looked for with the 1.5 s alone, which is quick, and judged with the whole window, as the log does."""
    noise, short = np.random.default_rng(1).normal(size=10 * SR), int(SHORT * SR); x = np.r_[np.zeros(10 * SR - short), y[:short].astype(float)] + noise
    P = [s for _, s in every().places(H.One(songs=[("it", 0, len(y))], song=lambda m: y), [x[-short:]], each=8)[0] if s >= SR / 2][:3]
    if not P: return 0.0
    U, z = v9.phases(x), np.r_[np.zeros(LEAD * SR, y.dtype), y]; return max(v9.evidence(U, z, s + LEAD * SR - (10 * SR - short))[0] for s in P)

def look(m): return m, danger(LOOK.song(m))

def make():
    global LOOK
    import engine as E
    C, M, T, titles = N.collection("big"), rooms.mit(), [], []; LOOK = C; DIR.mkdir(exist_ok=True); names, asked = sorted(M), {n for q in json.loads((H.DIR / "asked.json").read_text()).values() for n in q}
    it = (m for m in N.quiet(C) if C.songs[m][0] not in asked and H.loud(C.song(m))); used = {C.songs[m][0] for m in itertools.islice(it, 120 + 135)}; before = [t for d in (G.DIR, H.DIR) for t in json.loads((d / "station.json").read_text())]; assert all(p[0] in used for t in before for p in t["plays"]); gone = {t["room"] for t in before}
    mine, seen = [], 0
    with cf.ProcessPoolExecutor(4, multiprocessing.get_context("fork")) as pool:
        while len(mine) < 90:
            for m, z in pool.map(look, list(itertools.islice(it, 80)), chunksize=5): seen += 1; mine += [m] if z >= 27 and len(mine) < 90 else []
            print(seen, "clips,", len(mine), "dangerous", flush=True)
    for s in range(3):
        rng = np.random.default_rng([36, s]); x, at, plays = [], 0, []
        for m in rng.permutation(mine[30 * s:30 * s + 30]):
            y = signal.resample_poly(C.song(int(m)).astype(float), 1, 2); u = rng.uniform(1, 2); a = int(round((5 * math.ceil((at / RATE + 10) / 5) - u) * RATE)); x += [np.zeros(a - at, np.float32), (y / y.std()).astype(np.float32)]; at = a + len(y); plays.append((C.songs[int(m)][0], a / RATE, at / RATE)); titles.append(plays[-1][0])
        x = np.concatenate([*x, np.zeros(12 * RATE, np.float32)]); name = [n for n in names if n not in gone][int(rng.integers(len(names) - len(gone)))]; gone.add(name); x = signal.oaconvolve(x, signal.resample_poly(M[name], 1, 2).astype(np.float32))[:len(x)]; music = np.concatenate([x[int(a * RATE):int(z * RATE)] for _, a, z in plays]); place = (None, "PRESTO", "PCAFETER")[s]
        if place: z = rooms.noise(place)[0].astype(np.float32); band = signal.butter(2, (150, 7900), "band", fs=RATE, output="sos"); power = lambda y: np.mean(signal.sosfilt(band, y) ** 2); z = np.roll(np.tile(z, len(x) // len(z) + 1)[:len(x)], int(rng.integers(len(z)))); x = x + z * np.sqrt(power(music) / power(z) * (1, .1, 1)[s])
        wavfile.write(DIR / f"station_{s}.wav", RATE, np.rint(x / np.abs(x).max() * 20000 + rng.normal(size=len(x))).astype(np.int16)); T.append(dict(room=name, noise=place or "none", seconds=len(x) / RATE, plays=plays)); print(s, name, T[-1]["noise"], round(len(x) / RATE), "s", len(plays), "plays", flush=True)
    number = {s[0]: m for m, s in enumerate(C.songs)}
    K = E.Catalogue(DIR / "titles"); assert not K.facts, "is there already"; K.change([(n, lambda n=n: C.song(number[n]) / 32768, {}) for n in titles]); (DIR / "station.json").write_text(json.dumps(T)); print(len(K.facts), "titles", round(K.hours, 2), "h, limit", round(K.limit, 1), "nats")

def run(which, s):
    t = time.time(); r = subprocess.run([sys.executable, "-W", "ignore", dict(new="tonewitness", old="older/f34")[which], "-c", str(DIR / "titles"), "log", str(DIR / f"station_{s}.wav"), "--as", "json"], capture_output=True, text=True, cwd=HERE, env={**os.environ, "PYTHONPATH": str(HERE)}); assert r.returncode == 0, r.stderr[-2000:]
    plays = json.loads(r.stdout); assert plays, "nothing found: is the catalogue there?"; out(which, s).write_text(json.dumps(plays)); print(which, s, len(plays), "entries", round(time.time() - t), "s", flush=True)

def result(which="new"):
    """rows: station, title, entries, how far off at most, fault. wrong: entries of titles that do not play in that station."""
    T, R, W = json.loads((DIR / "station.json").read_text()), [], []
    for s, t in enumerate(T):
        log = json.loads(out(which, s).read_text()); W += [(s, q["title"], q["start"], q["evidence"]) for q in log if q["title"] not in {p[0] for p in t["plays"]}]
        for n, a, b in t["plays"]: off = max([max(abs(q["start"] - a), abs(q["end"] - b), abs(q["start"] - q["begins_at"] - a)) for q in log if q["title"] == n], default=None); k = sum(q["title"] == n for q in log); R.append((s, n, k, off if off is None else round(off, 2), k != 1 or off > 1))
    return dict(rows=R, wrong=W, faults=sum(r[4] for r in R), missed=sum(not r[2] for r in R), twice=sum(r[2] > 1 for r in R), by=[sum(r[4] for r in R if r[0] == s) for s in range(len(T))])

def show():
    new, old = result("new"), result("old"); b = sum(o[4] and not n[4] for n, o in zip(new["rows"], old["rows"])); c = sum(n[4] and not o[4] for n, o in zip(new["rows"], old["rows"])); p = sum(math.comb(b + c, k) for k in range(b, b + c + 1)) / 2 ** (b + c)
    for w, r in (("new", new), ("old", old)): print(f"{w}: faults in {r['faults']} of {len(r['rows'])} plays, by station {r['by']}; missed {r['missed']}, more than one entry {r['twice']}; titles that do not play: {r['wrong'] or 'none'}"); print("    ", [x[:4] for x in r["rows"] if x[4]])
    print(f"faults only without the repair {b}, only with it {c}, one-sided sign test p = {p:.2g}")

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*[int(x) if x.isdigit() else x for x in a])
