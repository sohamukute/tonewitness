"""Worst conditions, made from published numbers, on songs of the learning half. Rooms: direct sound, then Gaussian noise that dies away exponentially, longest in the
middle of the spectrum (Traer and McDermott 2016), its level from the critical distance .057 sqrt(V / T). Living room, pub and underground station have the volumes and
decay times measured by the Oldenburg and Munich groups (arXiv 2512.02891). A moving phone hears 24 groups of echoes from all directions, each with its own Doppler shift.
Levels: power of the music at the microphone over that of what is on top, 150 Hz to 13 kHz.
usage: python3 tests/v9_worst.py ask N [NAME...]     v9 without its scan, v8 and the pair hash in the whole collection, 10 s from each of N songs; rows to results/v9/v9_worst.pkl, can go on after a stop
       python3 tests/v9_worst.py look N [NAME...]    v9 only, rows to results/v9/v9_worst_look.pkl; show look
       python3 tests/v9_worst.py scan               the full scan for those that nothing was sure about
       python3 tests/v9_worst.py show"""
import json, pickle, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy import fft, signal
from scipy.io import wavfile
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v9
from sdrr8 import DEV, stored
from v8_try import TWINS
SR, DIR, OUT = v9.SR, sdrr.HERE / "data/v9_dev", sdrr.HERE / "results/v9/v9_worst.pkl"
BATH, HOME, KITCHEN, PUB, STATION, HALL, GYM, CHURCH, CAR = (10, .8, 2), (51, .54, 3), (78, .66, 5.7, 0), (442, .7, 8), (11000, 1.6, 20), (15000, 2.2, 25), (8000, 4, 20), (20000, 8, 25), (3, .08, 1)
CASES = {                                                                                                                        # room; what is on top and its level; phone
    "bathroom": dict(room=BATH), "living room": dict(room=HOME), "from the kitchen, no direct sound": dict(room=KITCHEN), "concert hall, 25 m": dict(room=HALL), "sports hall, 4 s": dict(room=GYM), "church, 8 s": dict(room=CHURCH),
    "pub, crowd 0 dB": dict(room=PUB, top="crowd", db=0), "pub, crowd -5 dB": dict(room=PUB, top="crowd", db=-5), "pub, crowd -10 dB": dict(room=PUB, top="crowd", db=-10), "station, crowd 0 dB": dict(room=STATION, top="crowd", db=0), "car, -10 dB": dict(room=CAR, top="car", db=-10),
    "other song 0 dB": dict(room=HOME, top="song", db=0), "other song -5 dB": dict(room=HOME, top="song", db=-5), "other song -10 dB": dict(room=HOME, top="song", db=-10),
    "tiny loudspeaker": dict(room=HOME, tiny=1, top="crowd", db=5), "four loudspeakers in a hall": dict(room=HALL, n=4), "clipped 20 dB": dict(room=HOME, phone="clip"), "noise suppression": dict(room=HOME, top="crowd", db=5, phone="speech"),
    "telephone AMR 4.75": dict(room=HOME, top="crowd", db=5, phone="amr"), "GSM": dict(room=HOME, top="crowd", db=5, phone="gsm"), "Opus 8 kbit/s": dict(room=HOME, top="crowd", db=5, phone="opus"),
    "hand, 5 cm/s": dict(room=HOME, v=.05), "strolling, .5 m/s": dict(room=HOME, v=.5), "walking, 1.4 m/s": dict(room=HOME, v=1.4), "clock 200 ppm off": dict(room=HOME, ppm=200),
    "pub, crowd -15 dB": dict(room=PUB, top="crowd", db=-15, limit=1), "pub, crowd -20 dB": dict(room=PUB, top="crowd", db=-20, limit=1), "through a wall": dict(room=HOME, wall=1, top="crowd", db=0, limit=1),
    "voice message from a bar": dict(room=PUB, top="crowd", db=-5, phone="speech+opus", limit=1), "strolling in a loud station": dict(room=STATION, top="crowd", db=-5, v=.5, limit=1), "filmed loud party, 2 s": dict(room=HOME, tiny=1, top="crowd", db=0, phone="clip+speech", cut=2, limit=1)}

def echoes(rng, V, T, d, direct=1, share=1):
    n = int(min(T, 4) * SR); t, f, w, h = np.arange(n) / SR, fft.rfftfreq(n, 1 / SR), fft.rfft(rng.normal(size=n)), np.zeros(n)
    for c, s in zip((125, 250, 500, 1000, 2000, 4000, 8000, 16000), (.8, .9, 1, 1, .95, .8, .55, .35)): h += fft.irfft(w * ((f >= c / 2 ** .5) & (f < c * 2 ** .5)), n) * np.exp(-6.91 * t / (T * s))
    h *= d / (.057 * (V / T) ** .5) * share ** .5 / np.sqrt((h ** 2).sum()); return np.r_[np.zeros(int(2 / 3 * V ** (1 / 3) / 343 * SR)), h]      # the first echo after the mean free path

def played(rng, y, a, d, room, v=0, n=1, tiny=0, ppm=0, **_):
    """d seconds of the song y from second a on, as a microphone in the room hears it."""
    b = max(0, int((a - min(room[1], 4) - 1) * SR)); y = np.asarray(y[b:int((a + d + 2) * SR)], np.float64) / 32768; at = a * SR - b + np.arange(int(d * SR)) * (1 + ppm * 1e-6)
    if tiny: y = np.tanh(4 * signal.sosfilt(signal.butter(4, 500, "high", fs=SR, output="sos"), y) / (y.std() * 3 + 1e-9))
    direct, out, groups = (*room, 1)[3], np.zeros(len(at)), 24 if v else 1
    for late in np.r_[0, rng.uniform(.01, .06, n - 1)]:
        for c in np.linspace(-1, 1, groups) if v else [0]: out += np.interp(at + (v * c / 343) * np.arange(len(at)) - late * SR, np.arange(len(y)), signal.oaconvolve(y, echoes(rng, *room[:3], share=1 / groups))[:len(y)])
        out += direct * np.interp(at + (v * .7 / 343) * np.arange(len(at)) - late * SR, np.arange(len(y)), y)
    return out

def crowd(rng, d):
    """Sixteen synthetic voices talking at once. In the tests they read another text; any long one will do."""
    f = DIR / "crowd.npy"
    if not f.exists():
        words, out = (sdrr.HERE / "README.md").read_text().split(), np.zeros(60 * SR); r = np.random.default_rng(1)
        for i in range(16):
            with tempfile.NamedTemporaryFile(suffix=".wav") as w:
                k = int(r.integers(len(words) - 400)); subprocess.run(["espeak-ng", "-v", f"{('en', 'de', 'fr', 'es', 'it', 'hi', 'pt', 'nl')[i % 8]}+{'fm'[i % 2]}{1 + i % 4}", "-s", str(int(r.integers(130, 200))), "-p", str(int(r.integers(20, 80))), "-w", w.name, " ".join(q for q in words[k:k + 400] if q.isalpha())], check=True)
                x = v8.decode(w.name); x = np.tile(x, 60 * SR // len(x) + 1)[:60 * SR]; out += np.roll(x / x.std(), int(r.integers(len(out)))) * r.uniform(.4, 1)
        np.save(f, (out / out.std()).astype(np.float32))
    x = np.load(f); i = int(rng.integers(len(x) - d * SR)); return x[i:i + int(d * SR)].astype(np.float64)

def through(x, *how, kind="wav"):
    with tempfile.TemporaryDirectory() as t:
        run = lambda *a, **k: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True, **k)
        run("-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", *how, f"{t}/a.{kind}", input=(x / (np.abs(x).max() + 1e-9) * .7).astype(np.float32).tobytes()); return v8.decode(f"{t}/a.{kind}").astype(np.float64)

PHONE = {"clip": lambda x: np.clip(x * 10 / np.sqrt(np.mean(x ** 2)) * .3, -1, 1), "amr": lambda x: through(x, "-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "4.75k", kind="amr"), "gsm": lambda x: through(x, "-ar", "8000", "-c:a", "libgsm", kind="gsm"),
         "opus": lambda x: through(x, "-ar", "16000", "-c:a", "libopus", "-b:a", "8k", "-application", "voip", kind="ogg"), "speech": lambda x: through(x, "-af", "highpass=f=120,afftdn=nr=30:nf=-30:tn=1,dynaudnorm=f=100:g=5:m=30,alimiter=limit=0.5")}

def heard(case, C, m, a, d, seed):
    """The recording of song m from second a on, 32 kHz, 16-bit size."""
    q, rng = CASES[case], np.random.default_rng([seed, list(CASES).index(case)]); heard.other = None; x = played(rng, C.song(m), a, d, **q); x = signal.sosfilt(signal.butter(2, 125, fs=SR, output="sos"), x) if "wall" in q else x; band = signal.butter(2, (150, 13000), "band", fs=SR, output="sos"); power = lambda z: np.mean(signal.sosfilt(band, z) ** 2)
    if "top" in q:
        if q["top"] == "crowd": z = crowd(rng, d)
        elif q["top"] == "car": z = np.cumsum(rng.normal(size=len(x))); z = signal.sosfilt(signal.butter(2, 30, "high", fs=SR, output="sos"), z) + 5 * rng.normal(size=len(x))
        else:
            while True:
                o = int(rng.integers(len(C.songs)))
                if C.songs[o][0] in DEV and o != m and (C.songs[o][2] - C.songs[o][1]) / SR > d + 20: break
            heard.other = C.songs[o][0]; z = played(rng, C.song(o), rng.uniform(5, (C.songs[o][2] - C.songs[o][1]) / SR - d - 5), d, HOME)
        x = x + z * np.sqrt(power(x) / power(z) / 10 ** (q["db"] / 10))
    for p in q["phone"].split("+") if "phone" in q else (): x = PHONE[p](x)[:int(d * SR)]
    x = x[:int(q.get("cut", d) * SR)]
    return x / np.abs(x).max() * 20000

def KIND(case): q = CASES[case]; return "how far it goes" if "limit" in q else "another song on top" if q.get("top") == "song" else "moving, clock" if "v" in q or "ppm" in q else "processed" if q.get("phone", "clip") != "clip" else "still phone"

def pieces(C, N, d=10):
    """N songs of the learning half and a place in each: song number, second. Not the three that the judge's windows were chosen with (N = 3)."""
    own = [m for m, s in enumerate(C.songs) if s[0] in DEV and s[0] not in TWINS]; rng = np.random.default_rng(9); place = lambda m, r: (int(m), float(r.uniform(5, (C.songs[m][2] - C.songs[m][1]) / SR - d - 5)))
    used = rng.choice(own, 3, replace=False)
    return [place(m, rng) for m in used] if N == 3 else [place(m, np.random.default_rng([9, m])) for m in np.random.default_rng(10).permutation([m for m in own if m not in used])[:N]]

if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]; OUT = OUT.with_name("v9_worst_look.pkl") if "look" in sys.argv else OUT; C = v9.Collection(DIR); names = [c for c in CASES if len(a) < 2 or any(q in c for q in a[1:])]
    if what in ("ask", "look"):
        import retrace as R7
        have = stored(OUT, trim=True)
        if what == "ask":
            songs = {k[1]: v for k, v in stored(sdrr.HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()}; V, I = v8.Catalogue(songs), R7.Index(invariant=False, cap=R7.CAP)
            for r in sdrr.load("same"): I.add(r["clip"], R7.pairs(*r["peaks"]), r["dur"])
            fresh.PAIR = I.build()
        with open(OUT, "ab") as f:
            for i, (m, at) in enumerate(pieces(C, int(a[0]) + (4 if what == "ask" else 0))):
                if what == "ask" and i < 4: continue                                 # the four songs of the first look
                for c in names:
                    if (c, i) in have: continue
                    x = heard(c, C, m, at, 10, i); (found, step), = v9.ask(C, [x]); sure = {n for n, z, *_ in found if z >= C.bar}
                    if heard.other and sure: found = v9.merge(found, v9.ask(C, [x], not_in=[sure])[0][0])          # what else is playing?
                    s = int(at * SR); near = [i for i, (o, t) in enumerate(C.places(C.votes(x), 1000)) if o == m and abs(t - s) < SR // 20]; others = {"v8": [], "v8 names": None, "pair": None}
                    if what == "ask":
                        g = V.search(v8.peaks((x / 32767).astype(np.float32)), len(x) / SR)
                        with tempfile.NamedTemporaryFile(suffix=".wav") as w: wavfile.write(w.name, SR, (x / 32767).astype(np.float32)); p = fresh.answer("pair", None, R7.peaks(R7.cqt(R7.decode(w.name)), R7.QUERY_PER_S), len(x) / SR)
                        others = {"v8": g[:6], "v8 names": V.name(g, len(x) / SR), "places": V.places, "pair": I.names[p["track"]] if p["track"] >= 0 else None}
                    pickle.dump(((c, i), {"clip": C.songs[m][0], "other": heard.other, "at": at, "found": found[:6], "step": step, "rank": near[0] if near else None, "true": v9.evidence(v9.phases(x), C.song(m), s)[0]} | others), f, protocol=5); f.flush()
    elif what == "scan":
        D, S, out = stored(OUT), v9.Scan(), OUT.with_name(OUT.stem + "_scan.pkl"); have, P = stored(out, trim=True), pieces(C, 1000); todo = [k for k, q in D.items() if q["step"] == 0 and k not in have]
        with open(out, "ab") as f:
            for b in range(0, len(todo), 40):
                xs = [heard(c, C, *P[i], 10, i) for c, i in todo[b:b + 40]]
                for k, x, p in zip(todo[b:b + 40], xs, S.places(C, xs)): pickle.dump((k, C.looked(v9.phases(x), p, 8)), f, protocol=5)
                f.flush(); print(b + len(xs), "of", len(todo), flush=True)
    else:
        D, more = stored(OUT), stored(OUT.with_name(OUT.stem + "_scan.pkl")); B = C.bar; T = lambda n: {n, TWINS.get(n)}
        for k, q in D.items(): q["index"], q["found"] = q["found"], v9.merge(q["found"], more.get(k, []))
        over = lambda q, how="found": [n for n, z, *_ in q[how] if z >= B]; top = lambda r: r[0][0] if r else None; plays = lambda q: T(q["clip"]) | T(q["other"]) if q["other"] else T(q["clip"]); see = lambda hit: f"{np.mean(hit):6.0%}"
        def line(name, r):
            print(f"{name:34}{len(r):4} |{see([q['clip'] in over(q, 'index') for q in r])}{see([q['clip'] in over(q) for q in r])}{see([bool(q['found']) and q['found'][0][0] == q['clip'] and abs(q['found'][0][2] - q['at']) < .1 for q in r])} |{see([top(q['v8']) == q['clip'] for q in r])}{see([q['v8 names'] == q['clip'] for q in r])} |{see([q['pair'] == q['clip'] for q in r])} |{sum(any(n not in plays(q) for n in over(q)) for q in r):4}{sum(q['v8 names'] is not None and q['v8 names'] not in plays(q) for q in r):4} |{see([q['rank'] is not None and q['rank'] < 8 for q in r])}{see([q['rank'] is not None for q in r])} |{min(q['true'] for q in r):6.0f}{np.median([q['true'] for q in r]):6.0f}")
        print(f"bar {B:.1f}; {len(D)} recordings of {len({q['clip'] for q in D.values()})} songs, {len(more)} scanned\n{'':38} | v9 names it: index only, with scan, and start | v8 first, names | pair hash | others named v9, v8 | true place among 8, 1000 | nats there: lowest, middle")
        for g in dict.fromkeys(map(KIND, CASES)):
            for c in CASES:
                if KIND(c) == g and (r := [q for k, q in D.items() if k[0] == c]): line(c, r)
            if r := [q for k, q in D.items() if KIND(k[0]) == g]: line("== " + g, r); print()
        print("named, but not playing:", [(k, q["clip"], n) for k, q in D.items() for n in over(q) if n not in plays(q)])
        said = lambda name, hit, who: print(f"  {name:<60} {np.mean(hit):7.2%}  ({sdrr.bounds(hit, who)[0]:.2%} to {sdrr.bounds(hit, who)[1]:.2%})")
        sets = {g: [q for k, q in D.items() if KIND(k[0]) == g and not k[0].startswith("walking")] for g in ("still phone", "processed", "moving, clock")}
        for (g, r), n in zip(sets.items(), "abc"): said(f"({n}) {g}: named right by phase", [q["clip"] in over(q) for q in r], [q["clip"] for q in r])
        r = [q for k, q in D.items() if KIND(k[0]) == "another song on top"]; w = [q["clip"] for q in r]; both = [(bool(T(q["clip"]) & set(over(q))), bool(T(q["other"]) & set(over(q)))) for q in r]
        said("(d) another song on top: one of the two named", [a or b for a, b in both], w); said("    both named", [a and b for a, b in both], w)
        r = sum(sets.values(), []); w = [q["clip"] for q in r]; first = [top(q["found"]) == q["clip"] for q in r]; old = [top(q["v8"]) == q["clip"] for q in r]
        said("(f) v9, right song first in (a) to (c)", first, w); said("    v8", old, w); said("    pair hash", [q["pair"] == q["clip"] for q in r], w); said("    v9 less v8", np.subtract(first, old, dtype=float), w)
