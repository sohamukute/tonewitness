"""F33, the product's play log on the Athens recordings (Nikou and Giannakopoulos 2025): three times 52 minutes in which a laptop plays 15 songs one after another and a second loudspeaker makes noise. The limits were written before the first run.
usage: python3 tests/f33_log.py make              two catalogues: the 15 songs with the 200 London clips (own), and the London clips alone (foreign)
       python3 tests/f33_log.py run own low       the program's own command line on one recording; also mid, high, and foreign
       python3 tests/f33_log.py show"""
import json, subprocess, sys; sys.path[:0] = ["versions", "tests", "tonewitness"]
import fresh, numpy as np, v10_new as N

DIR, SR = N.HERE / "data/f33", N.SR
out = lambda which, level: N.HERE / f"results/f33/f33_{which}_{level}.json"

def make():
    import engine as E
    C = N.collection("small"); mine = {f"athens {n}" for n in N.PLAYED}; S = N.same(); copies = set().union(*(S[n] for n in mine))
    for which in ("own", "foreign"):
        songs = [s[0] for s in C.songs if s[0] in mine and which == "own" or s[0].startswith("london") and s[0] not in copies]; number = {s[0]: m for m, s in enumerate(C.songs)}
        K = E.Catalogue(DIR / which); assert not K.facts, "is there already"; K.change([(n, lambda n=n: C.song(number[n]) / 32768, {}) for n in songs]); print(which, len(K.facts), "titles", round(K.hours, 2), "h, limit", round(K.limit, 1), "nats", flush=True)

def run(which, level):
    r = subprocess.run([sys.executable, "-W", "ignore", "tonewitness", "-c", str(DIR / which), "log", str(N.ATHENS / f"recordings__{level}_t.wav"), "--as", "json"], capture_output=True, text=True, cwd=N.HERE); assert r.returncode == 0, r.stderr[-2000:]; plays = json.loads(r.stdout); out(which, level).write_text(json.dumps(plays)); print(which, level, len(plays), "plays")

def truth():
    """For each level the songs in order: name, and the seconds of the recording between which each can be heard. Where the song's first sample lies follows from the places that version 10 found in test F30 (middle value); it can be heard where the clean song, second by second, is less than 30 dB below its mean."""
    A, C, E = N.answers("athens"), N.collection("small"), N.borders() / 8000; number, T = {s[0]: m for m, s in enumerate(C.songs)}, {}
    for level in ("low", "mid", "high"):
        T[level] = []
        for m, n in enumerate(N.PLAYED):
            o = "athens " + n; zero = [E[m] + d["at"] - d["found"][0][2] for k, d in A.items() if k[0] == level and k[2] == m and d["found"] and d["found"][0][0] == o and d["found"][0][1] >= d["bar"]]; y = C.song(number[o]).astype(float); p = np.array([np.mean(y[i:i + SR] ** 2) for i in range(0, len(y) - SR, SR // 4)]); heard = np.flatnonzero(p > np.mean(y ** 2) / 1000)
            T[level].append((o, float(np.median(zero)) + heard[0] / 4, float(np.median(zero)) + heard[-1] / 4 + 1, float(np.ptp(zero))))
        for i in range(14): a, b = T[level][i], T[level][i + 1]; T[level][i] = (a[0], a[1], min(a[2], b[1]), a[3])      # a player that goes on early cuts the end
    return T

def show():
    T, covered, off, pieces, wrong = truth(), [], [], 0, []; when = lambda q: (q["start"], q["end"])
    for level in T:
        plays = json.loads(out("own", level).read_text()); pieces += len(plays)
        for o, a, b, spread in T[level]:
            mine = [q for q in plays if q["title"] == o and min(when(q)[1], b) - max(when(q)[0], a) > 0]; share = sum(min(when(q)[1], b) - max(when(q)[0], a) for q in mine) / (b - a); covered.append(share)
            if mine: off += [min(when(q)[0] for q in mine) - a, max(when(q)[1] for q in mine) - b]
            print(f"{level:5}{o[7:40]:35}{a:8.1f} to {b:7.1f} s, places agree within {spread:.2f} s; log", [tuple(round(x, 1) for x in when(q)) for q in mine], f"covers {share:.1%}")
        for q in plays:
            true = [(a, b) for o, a, b, _ in T[level] if o == q["title"]]; stray = max(0, true[0][0] - q["start"]) + max(0, q["end"] - true[0][1]) if true else 1e9
            if stray > 5: wrong.append((level, q["title"], q["start"], q["end"], q["evidence"]))
    off = np.array(off); print(f"(a) in the log for at least 90% of the time: {sum(c >= .9 for c in covered)} of {len(covered)}, least {min(covered):.1%}"); print("(b) titles in the log that do not play, or more than 5 s beside their time:", wrong or "none")
    print(f"(c) {len(off)} beginnings and ends: off by {np.median(np.abs(off)):.2f} s in the middle case, {np.mean(np.abs(off) <= 3):.1%} within 3 s, worst {off[np.abs(off).argmax()]:.1f} s"); print("(d) entries for 45 plays:", pieces)
    alien = {l: json.loads(out("foreign", l).read_text()) for l in T if out("foreign", l).exists()}; print("(e) foreign music, entries:", {l: len(v) for l, v in alien.items()}, [q for v in alien.values() for q in v][:5])

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*a)
