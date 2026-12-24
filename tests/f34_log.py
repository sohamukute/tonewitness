"""F34: the play log after its two faults that test F33 had shown were repaired: it was far too slow with sound that is not in its catalogue, and beginnings and ends were off. The limits were written before the first run.
station  three made-up radio stations with exactly known times: 30 clips of 30 s each that nobody was asked about, one after another, with pauses of 2 to 12 s, and after every third a clip that is not in the catalogue.
         Through a measured room of MIT; station 0 without noise, 1 with the noise of a place as loud as the music, 2 with noise 5 dB louder. 16 kHz
own      F33's three recordings of 52 minutes again. They showed the faults, so this only says whether the repair repairs them
foreign  the first 20 minutes of each of the same recordings with a catalogue that holds none of their songs. F33 had not finished that
usage: python3 tests/f34_log.py make | run station 0 | run own low | run foreign low | speed | show        speed: on an idle computer"""
import json, subprocess, sys, time; sys.path[:0] = ["versions", "tests", "tonewitness"]
import fresh, numpy as np, rooms, f33_log as F, v10_new as N
from scipy import signal
from scipy.io import wavfile

HERE, SR = N.HERE, N.SR; DIR, RATE = HERE / "data/f34", 16000; PLAYS, STATIONS = 30, 3
out = lambda which, k: HERE / f"results/f34/f34_{which}_{k}.json"
sound = lambda which, k: DIR / f"{which}_{k}.wav" if which != "own" else N.ATHENS / f"recordings__{k}_t.wav"

def clips(C, which):
    """Clips that begin and end loudly, so that it is clear from when to when they can be heard. dev: of F31, for building; station: never asked about, not even in F31 and F32."""
    import v10_lead as L
    asked = [q[1] for w in ("rooms", "noise") for q in N.played(C, w)]; number = {s[0]: m for m, s in enumerate(C.songs)}; gone = {*asked, *(q[1] for q in L.edges(C))}
    for m in [number[n] for n in asked] if which == "dev" else [m for m in N.quiet(C) if C.songs[m][0] not in gone]:
        y = C.song(m).astype(float); p = [np.mean(y[a:a + SR // 2] ** 2) for a in (0, len(y) - SR // 2)]
        if min(p) > np.mean(y ** 2) / 10 and y.std() > 300: yield m

def make(which="station"):
    import engine as E
    C, M, T = N.collection("big"), rooms.mit(), []; DIR.mkdir(exist_ok=True); names, order = sorted(M), clips(C, which); titles = []
    for s in range(STATIONS):
        rng = np.random.default_rng([34, which == "station", s]); x, at, plays = [], 0, []
        def add(y): nonlocal at; x.append(np.asarray(y, np.float32)); at += len(y)
        for i in range(PLAYS + PLAYS // 3):
            m = next(order); y = signal.resample_poly(C.song(m).astype(float), 1, 2); add(np.zeros(int(rng.uniform(2, 12) * RATE))); foreign = i % 4 == 3
            if not foreign: plays.append((C.songs[m][0], at / RATE, (at + len(y)) / RATE)); titles.append(C.songs[m][0])
            add(y / y.std())
        add(np.zeros(12 * RATE)); x = np.concatenate(x); name = names[int(rng.integers(len(names)))]; x = signal.oaconvolve(x, signal.resample_poly(M[name], 1, 2).astype(np.float32))[:len(x)]; music = np.concatenate([x[int(a * RATE):int(z * RATE)] for _, a, z in plays]); place = N.NOISES[s]
        if s: z = rooms.noise(place)[0].astype(np.float32); band = signal.butter(2, (150, 7900), "band", fs=RATE, output="sos"); power = lambda y: np.mean(signal.sosfilt(band, y) ** 2); z = np.roll(np.tile(z, len(x) // len(z) + 1)[:len(x)], int(rng.integers(len(z)))); x = x + z * np.sqrt(power(music) / power(z) * (1, 1, 10 ** .5)[s])
        wavfile.write(sound(which, s), RATE, np.rint(x / np.abs(x).max() * 20000 + rng.normal(size=len(x))).astype(np.int16)); T.append(dict(room=name, noise=place if s else "none", seconds=len(x) / RATE, plays=plays)); print(which, s, name, T[-1]["noise"], round(len(x) / RATE), "s", len(plays), "plays", flush=True)
    if which == "station":
        for l in ("low", "mid", "high"): r, y = wavfile.read(sound("own", l), mmap=True); wavfile.write(sound("foreign", l), r, np.asarray(y[:20 * 60 * r]))
    (DIR / f"{which}.json").write_text(json.dumps(T)); number = {s[0]: m for m, s in enumerate(C.songs)}; same = N.same(); others = [] if which == "dev" else [s[0] for s in C.songs if s[0].startswith("london") and not same.get(s[0], set()) & set(titles)]
    K = E.Catalogue(DIR / f"{which}_titles"); assert not K.facts, "is there already"; K.change([(n, lambda n=n: C.song(number[n]) / 32768, {}) for n in titles + others]); print(len(K.facts), "titles", round(K.hours, 2), "h, limit", round(K.limit, 1), "nats")

def run(which, k):
    home = DIR / f"{which}_titles" if which in ("station", "dev") else F.DIR / which; t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "tonewitness", "-c", str(home), "log", str(sound(which, k)), "--as", "json"], capture_output=True, text=True, cwd=HERE); assert r.returncode == 0, r.stderr[-2000:]; plays = json.loads(r.stdout); out(which, k).write_text(json.dumps(plays)); print(which, k, len(plays), "plays", round(time.time() - t), "s", flush=True)

def speed(seconds=300):
    import engine as E
    C, x = E.Catalogue(F.DIR / "foreign"), E.decode(sound("foreign", "low"), seconds); t, w = time.process_time(), time.time(); plays = list(C.log([x])); r = dict(sound=seconds, hours=round(C.hours, 2), wall=round(time.time() - w, 1), core=round(time.process_time() - t, 1), plays=len(plays)); out("speed", "idle").write_text(json.dumps(r)); print(r)

def against(plays, true, loose):
    """For each true play the share that the log covers and its two errors; and the log's entries that are wrong."""
    rows, wrong = [], []
    for n, a, b in true: mine = [q for q in plays if q["title"] == n and min(q["end"], b) > max(q["start"], a)]; rows.append((n, sum(min(q["end"], b) - max(q["start"], a) for q in mine) / (b - a), *((min(q["start"] for q in mine) - a, max(q["end"] for q in mine) - b) if mine else (None, None))))
    for q in plays: t = [(a, b) for n, a, b in true if n == q["title"]]; stray = min((max(0, a - q["start"]) + max(0, q["end"] - b) for a, b in t), default=1e9); wrong += [(q["title"], q["start"], q["end"], q["evidence"])] if stray > loose else []
    return rows, wrong

def result(which="station"):
    T, R, W, n = json.loads((DIR / f"{which}.json").read_text()), [], [], []
    for s, t in enumerate(T): plays = json.loads(out(which, s).read_text()); r, w = against(plays, t["plays"], 3); R.append(r); W += [(s, *q) for q in w]; n.append(len(plays))
    off = [np.abs([e for r in q for e in r[2:] if e is not None]) for q in R]; every = np.concatenate(off)
    return dict(plays=sum(map(len, R)), found=[sum(r[1] >= .8 for r in q) for q in R], wrong=W, entries=sum(n), middle=float(np.median(every)), within=float(np.mean(every <= 1)), worst=float(every.max()), each=[(float(np.median(o)), float(np.mean(o <= 1))) for o in off], missed=[(s, *r) for s, q in enumerate(R) for r in q if r[1] < .8])

def show():
    r = result(); print(f"stations: (a) in the log for at least 80% of their time: {sum(r['found'])} of {r['plays']} {r['found']}  (b) wrong: {r['wrong'] or 'none'}  (c) edges off by {r['middle']:.2f} s in the middle case, {r['within']:.1%} within 1 s, worst {r['worst']:.1f} s, by station {[(round(a, 2), round(b, 3)) for a, b in r['each']]}  (d) entries {r['entries']}\n   missed: {r['missed']}")
    if all(out("own", l).exists() for l in ("low", "mid", "high")): F.out = lambda which, level: out(which, level); print("(e) and (f), F33 again:"); F.show()
    if out("speed", "idle").exists(): q = json.loads(out("speed", "idle").read_text()); print(f"(g) {q['sound']} s of foreign music with {q['hours']} h of titles: {q['wall']} s, {q['wall'] / q['sound']:.0%} of its length; {q['core'] / q['sound'] * 60:.0f} s of a core for a minute")

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*[int(x) if x.isdigit() else x for x in a])
