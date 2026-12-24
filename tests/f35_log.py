"""F35: the play log and songs that repeat themselves. F34 had booked one play twice, 3.9 s apart, and another one 2.4 s too early: both songs are made of loops, sound the same at several places,
and the log had believed the first place that was sure enough. The limits were written before the first run.
make   three made-up radio stations as in F34, of clips that nobody was asked about, not even there. 15 of the 30 plays of each repeat themselves: their first ten seconds are also found, over the limit for a name, at another place of the same clip.
       Station 0 without noise, 1 with a restaurant as loud as the music, 2 with a canteen 5 dB louder; new rooms. Catalogue: these 90 clips. Clips that F31, F32 and F34 used: data/f35/asked.json
new    the repaired program        old    the program of F34, for comparison
usage: python3 tests/f35_log.py make | run new 0 | run old 0 | show        (old: the program before the repair, from an older commit, in older/)"""
import itertools, json, os, subprocess, sys, time; sys.path[:0] = ["versions", "tests", "tonewitness"]
import fresh, numpy as np, rooms, f34_log as G, v10_new as N, v9, v10
from scipy import signal
from scipy.io import wavfile
from types import SimpleNamespace as One

HERE, SR, RATE, DIR = N.HERE, N.SR, G.RATE, N.HERE / "data/f35"
out = lambda which, k: HERE / f"results/f35/f35_{which}_{k}.json"

def repeats(y, E=v10.Everywhere()):
    """The most evidence that the clip's first ten seconds have at another place of the clip, at least a quarter of a second away."""
    x = y[:10 * SR].astype(float); U = v9.phases(x + np.random.default_rng(1).normal(size=len(x))); P = E.places(One(songs=[("it", 0, len(y))], song=lambda m: y), [x], each=12)[0]
    return max([v9.evidence(U, y, s)[0] for _, s in P if abs(s) > SR / 4], default=0.0)

def loud(y): y = y.astype(float); return min(np.mean(y[a:a + SR // 2] ** 2) for a in (0, len(y) - SR // 2)) > np.mean(y ** 2) / 10 and y.std() > 300      # as in F34

def make():
    import engine as E
    C, M, T, titles = N.collection("big"), rooms.mit(), [], []; DIR.mkdir(exist_ok=True); names, asked = sorted(M), {n for q in json.loads((DIR / "asked.json").read_text()).values() for n in q}; it = (m for m in N.quiet(C) if C.songs[m][0] not in asked and loud(C.song(m))); used = {C.songs[m][0] for m in itertools.islice(it, 3 * 40)}; before = json.loads((G.DIR / "station.json").read_text()); assert all(p[0] in used for t in before for p in t["plays"]); gone = {t["room"] for t in before}
    loops, plain = [], []
    for m in it:
        z = repeats(C.song(m)); (loops if z >= C.bar else plain).append(m)
        if len(loops) >= 45 and len(plain) >= 75: break
    print(len(loops), "clips that repeat themselves among", len(loops) + len(plain), flush=True)
    for s in range(3):
        rng = np.random.default_rng([35, s]); x, at, plays = [], 0, []; mine = [(m, True) for m in loops[15 * s:15 * s + 15]] + [(m, False) for m in plain[15 * s:15 * s + 15]]; rng.shuffle(mine); other = iter(plain[45 + 10 * s:55 + 10 * s])
        def add(y): nonlocal at; x.append(np.asarray(y, np.float32)); at += len(y)
        for i, (m, loop) in enumerate(mine):
            for m, title in [(m, True)] + ([(next(other), False)] if i % 3 == 2 else []):
                y = signal.resample_poly(C.song(int(m)).astype(float), 1, 2); add(np.zeros(int(rng.uniform(2, 12) * RATE)))
                if title: plays.append((C.songs[int(m)][0], at / RATE, (at + len(y)) / RATE, bool(loop))); titles.append(plays[-1][0])
                add(y / y.std())
        add(np.zeros(12 * RATE)); x = np.concatenate(x); name = [n for n in names if n not in gone][int(rng.integers(len(names) - len(gone)))]; gone.add(name); x = signal.oaconvolve(x, signal.resample_poly(M[name], 1, 2).astype(np.float32))[:len(x)]; music = np.concatenate([x[int(a * RATE):int(z * RATE)] for _, a, z, _ in plays]); place = (None, "PRESTO", "PCAFETER")[s]
        if place: z = rooms.noise(place)[0].astype(np.float32); band = signal.butter(2, (150, 7900), "band", fs=RATE, output="sos"); power = lambda y: np.mean(signal.sosfilt(band, y) ** 2); z = np.roll(np.tile(z, len(x) // len(z) + 1)[:len(x)], int(rng.integers(len(z)))); x = x + z * np.sqrt(power(music) / power(z) * (1, 1, 10 ** .5)[s])
        wavfile.write(DIR / f"station_{s}.wav", RATE, np.rint(x / np.abs(x).max() * 20000 + rng.normal(size=len(x))).astype(np.int16)); T.append(dict(room=name, noise=place or "none", seconds=len(x) / RATE, plays=plays)); print(s, name, T[-1]["noise"], round(len(x) / RATE), "s", len(plays), "plays", sum(p[3] for p in plays), "of them repeat themselves", flush=True)
    number = {s[0]: m for m, s in enumerate(C.songs)}
    K = E.Catalogue(DIR / "titles"); assert not K.facts, "is there already"; K.change([(n, lambda n=n: C.song(number[n]) / 32768, {}) for n in titles]); (DIR / "station.json").write_text(json.dumps(T)); print(len(K.facts), "titles", round(K.hours, 2), "h, limit", round(K.limit, 1), "nats")

def run(which, s):
    t = time.time(); r = subprocess.run([sys.executable, "-W", "ignore", *(["tonewitness"] if which == "new" else ["older/f34"]), "-c", str(DIR / "titles"), "log", str(DIR / f"station_{s}.wav"), "--as", "json"], capture_output=True, text=True, cwd=HERE, env={**os.environ, "PYTHONPATH": str(HERE)}); assert r.returncode == 0, r.stderr[-2000:]
    plays = json.loads(r.stdout); assert plays, "nothing found: is the catalogue there?"; out(which, s).write_text(json.dumps(plays)); print(which, s, len(plays), "plays", round(time.time() - t), "s", flush=True)

def result(which="new"):
    T, R, W, n = json.loads((DIR / "station.json").read_text()), [], [], []
    for s, t in enumerate(T): plays = json.loads(out(which, s).read_text()); r, w = G.against(plays, [p[:3] for p in t["plays"]], 3); R += [(s, p[3], *q) for p, q in zip(t["plays"], r)]; W += [(s, *q) for q in w]; n.append(len(plays))
    off = lambda loops: np.abs([e for r in R if loops is None or r[1] == loops for e in r[4:] if e is not None])
    return dict(plays=len(R), found=[sum(r[3] >= .8 for r in R if r[0] == s) for s in range(len(T))], wrong=W, entries=sum(n), far=[(r[0], r[2], round(r[4], 2), round(r[5], 2)) for r in R if r[4] is not None and max(abs(r[4]), abs(r[5])) > .1], **{k: dict(middle=float(np.median(o)), within=float(np.mean(o <= 1)), worst=float(o.max()), edges=len(o)) for k, o in (("all", off(None)), ("loops", off(True)), ("plain", off(False)))})

def show():
    for w in ("new", "old"):
        if all(out(w, s).exists() for s in range(3)):
            r = result(w); print(f"{w}: (a) {sum(r['found'])} of {r['plays']} {r['found']}  (b) wrong: {r['wrong'] or 'none'}  (d) entries {r['entries']}"); [print(f"   (c) {k}: off by {r[k]['middle']:.2f} s in the middle case, {r[k]['within']:.1%} of {r[k]['edges']} within 1 s, worst {r[k]['worst']:.1f} s") for k in ("all", "loops", "plain")]; print("   more than 0.1 s:", r["far"])

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*[int(x) if x.isdigit() else x for x in a])
