"""F29, F30 and F31: version 10 as frozen on recordings and places that no version was ever asked about, all published by others. The limits were written before the first run.
london   213 recordings of 10 s, several makes of phone at several places with noise (Queen Mary University of London, course ECS7006), of clips of 30 s from GTZAN at 22 kHz
athens   three recordings of 52 minutes by a laptop's own microphone: it plays 15 songs, a second loudspeaker at three distances plays noise (Nikou and Giannakopoulos 2025). 8 kHz. Cut and labelled as its
         authors do it: borders from the lengths of the songs. 10 s: every piece; 5 s: every fourth; 2 s: every fifth
rooms    10 s of clips that nobody was asked about, through 421 measured rooms (rooms.py). noise: the same through rooms of MIT with the noise of four real places on top, 0, 5, 10 and 15 dB louder
A set with _hide: the own song and its copies taken out. Version 10 = the first two steps of v9, then its complete search. Every answer is stored at once; a stopped run goes on.
usage: python3 tests/v10_new.py make                 the 215 new songs and both collections, data/f29
       python3 tests/v10_new.py clean I N            which songs hold the same recording: clean pieces asked, before any recording is
       python3 tests/v10_new.py peaks I N            for the rivals: peaks of the new songs and clips
       python3 tests/v10_new.py ask SET I N [MOST]   lane I of N
       python3 tests/v10_new.py rivals SET I N       v8 and the classic pair hash on the same sound
       python3 tests/v10_new.py show"""
import json, pickle, sys, tempfile, time
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v9, v10, lean   # fresh first: one thread for each library; lean: v9's votes, bit for bit the same, with a tenth of the memory
import numpy as np
from scipy import fft, signal
from scipy.io import wavfile
import rooms, v9_bench as B
from sdrr8 import stored
from v9_big import NEW as CLIPS, Two

HERE, SR = sdrr.HERE, v9.SR
DIR, LONDON, ATHENS = HERE / "data/f29", HERE / "data/dl_london", HERE / "data/dl_athens"
PLAYED = ["Coldplay_-_Viva_La_Vida", "Creedence_Clearwater_Revival_-_Looking_Out_my_Back_Door", "Brad_Paisley_-_We_Danced", "Sam_Smith_-_How_do_you_sleep", "The_Four_Seasons_-_Spring_-_Allegro", "Roxette_-_It_Must_Have_Been_Love", "Firehouse_-_Love_of_A_Lifetime",
          "Frank_Sinatra_-_I_ve_got_you_under_my_skin", "Pink_-_You_and_Your_Hand", "Rihanna_-_Rude_Boy", "Brenda_Lee_-_Sweet_s_Nothing", "Chicago_-_I_Don_t_Wanna_Live_Without_Your_Love", "Ice_Cube_-_A_Bird_in_The_Hand", "Alexia_-_Summer_is_Crazy", "Billie_Eilish_-_Bad_Guy"]
NOISES, LEVELS = ("PRESTO", "TMETRO", "TCAR", "PCAFETER"), (0, -5, -10, -15)
BIG = {"london", "rooms", "noise"}                                                    # these are asked among all clips too, the rest among the 711 songs
def out(kind, which, i): return HERE / f"results/f29/f29_{kind}_{which}_{i}.pkl"
def rows(kind, which): return {k: v for f in sorted((HERE / "results/f29").glob(f"f29_{kind}_{which}_[0-9]*.pkl")) for k, v in stored(f).items()}

# ---- songs and collections

def tracks():
    for f in sorted(LONDON.glob("database*.wav")): yield "london " + f.name.split("__")[1][:-4], f
    for n in PLAYED: yield "athens " + n, ATHENS / f"recordings__true_songs__{n}.wav"

def make():
    (DIR / "new").mkdir(parents=True, exist_ok=True); N = v9.Collection.build([(n, 0.5 * x / np.abs(x).max()) for n, x in ((n, v8.decode(f)) for n, f in tracks())], DIR / "new")
    for name, home in (("small", B.DIR), ("big", CLIPS / "one")):
        A = v9.Collection(home); end = A.songs[-1][2]; f = DIR / name; f.mkdir(exist_ok=True)
        k = np.concatenate([np.repeat(np.arange(len(C.first) - 1, dtype=np.uint32), np.diff(C.first)) for C in (A, N)]); at = np.concatenate([A.at, N.at + np.uint32(end // v9.HOP)])[np.argsort(k, kind="stable")]
        np.save(f / "at.npy", at); np.savez(f / "keys.npz", at=at[:1], first=A.first + N.first); (f / "songs.json").write_text(json.dumps(A.songs + [[n, a + end, z + end] for n, a, z in N.songs])); (f / "songs.i16").write_bytes(b"\0\0")
        C = collection(name); assert len(C.sound) == C.songs[-1][2]; print(name, len(C.songs), "songs", round(C.songs[-1][2] / SR / 3600, 1), "h, limit", round(float(C.bar), 1), flush=True)

def collection(name):
    C, m = v9.Collection(DIR / name), lambda f: np.memmap(f, np.int16, "r"); C.at = np.load(DIR / name / "at.npy", mmap_mode="r")
    old = m(B.DIR / "songs.i16"); C.sound = Two(Two(old, m(CLIPS / "songs.i16")) if name == "big" else old, m(DIR / "new/songs.i16")); return C

class Pieces:
    """The sound of a collection for the complete search, whose transform holds 128 s: short songs together, long ones cut, with 16 s in common."""
    MOST, LAP = 126 * SR, 16 * SR
    def __init__(self, C):
        self.C, self.songs = C, []
        for _, a, z in C.songs:
            if self.songs and z - self.songs[-1][0] <= self.MOST: self.songs[-1][1] = z
            else: self.songs += [[b, min(b + self.MOST, z)] for b in range(a, max(z - self.LAP, a + 1), self.MOST - self.LAP)]
    def song(self, g): return self.C.sound[self.songs[g][0]:self.songs[g][1]]
    def back(self, g, s): s += self.songs[g][0]; m = int(np.searchsorted(self.C.begin, s, "right")) - 1; return m, s - self.C.songs[m][1]

# ---- questions: name, the song that plays, 10 s or less of sound at 32 kHz, notes

def ready(x, top=None):
    """Nothing above `top` Hz, a floor of one step of 16 bit as every recorder has it, and one loudness. Without the floor the emptied part would hold rests of the filters, the same in song and recording."""
    if top: X = fft.rfft(x); X[fft.rfftfreq(len(x), 1 / SR) > top] = 0; x = fft.irfft(X, len(x))
    return x / np.abs(x).max() * 20000 + np.random.default_rng(len(x)).normal(size=len(x))

def london():
    for f in sorted(LONDON.glob("query*.wav")):
        song, cut = f.name.split("__")[1][:-4].split("-snippet-10-"); yield f.name.split("__")[1][:-4], "london " + song, lambda f=f: ready(v8.decode(f).astype(float)), {"at": float(cut)}

def borders(): return np.r_[0, np.cumsum([wavfile.read(ATHENS / f"recordings__true_songs__{n}.wav", mmap=True)[1].shape[0] for n in PLAYED])]
def athens():
    E = borders()
    for level in ("low", "mid", "high"):
        x = wavfile.read(ATHENS / f"recordings__{level}_t.wav", mmap=True)[1]
        for s, every in ((10, 1), (5, 4), (2, 5)):
            n = 0
            for m, (a, z) in enumerate(zip(E, E[1:])):
                for j in range((z - a) // (s * 8000)):
                    n += 1
                    if n % every == 0: b = a + j * s * 8000; yield (level, s, m, j), "athens " + PLAYED[m], lambda p=x[b:b + s * 8000]: ready(signal.resample(p.astype(float), 4 * len(p)), 3900), {"at": j * float(s), "left": (z - b) / 8000}

def quiet(C):
    """Clips of our collection that neither v9 nor v10 was ever asked about, in a fixed order by chance."""
    used = {k["clip"] for f in ("key.json", "key_2.json", "key_3.json") for k in json.loads((HERE / "data/phone" / f).read_text())}
    c = [m for m, (n, a, z) in enumerate(C.songs) if n.startswith("clip ") and n[5:] not in used and z - a > 29 * SR]; return [c[i] for i in np.random.default_rng(31).permutation(len(c))]

def played(C, part):
    """rooms: one clip for each room. noise: 30 clips for each place and level."""
    H = rooms.hdf5(rooms.DATA / "dl_church/ROAM-JIL-Omnidirectional.sofa", ["Data.IR"])["Data.IR"]; M = rooms.mit()
    R = [("mit " + n, h) for n, h in M.items()] + [("echothief " + n, h) for n, h in rooms.echothief().items()] + [(f"church source {i // 3 + 1} microphone {j + 1}", rooms.at32(H[i, j].astype(float), 48000)) for i in (0, 3, 6, 9) for j in range(9)]
    Z, names, order, i = {n: signal.resample_poly(rooms.noise(n)[0], 2, 1) for n in NOISES}, sorted(M), iter(quiet(C)), 0; band = signal.butter(2, (150, 8000), "band", fs=SR, output="sos"); power = lambda y: np.mean(signal.sosfilt(band, y) ** 2)
    while i < len(R) + 480:
        m = next(order); a = int(np.random.default_rng([31, i]).uniform(1, (C.songs[m][2] - C.songs[m][1]) / SR - 10.5) * SR)
        if C.song(m)[a:a + 10 * SR].std() < 200: continue                              # silent there
        def sound(m=m, a=a, i=i):                                                      # the same sound every time it is asked for
            rng = np.random.default_rng([31, i, 1]); h = R[i][1] if i < len(R) else M[names[int(rng.integers(len(names)))]]; x = signal.oaconvolve(C.song(m)[:a + 10 * SR].astype(float), h)[a:a + 10 * SR]
            if i < len(R): return ready(x)
            place, db = NOISES[(i - len(R)) % 4], LEVELS[(i - len(R)) // 4 % 4]; b = int(rng.integers(len(Z[place]) - 10 * SR)); z = Z[place][b:b + 10 * SR]; return ready(x + z * np.sqrt(power(x) / power(z) / 10 ** (db / 10)), 7900)
        if (part == "rooms") == (i < len(R)): yield (i, R[i][0] if i < len(R) else (NOISES[(i - len(R)) % 4], LEVELS[(i - len(R)) // 4 % 4])), C.songs[m][0], sound, {"at": a / SR}
        i += 1

def questions(which, C):
    which = which.split("_")[0]; return list(london() if which == "london" else athens() if which == "athens" else played(C, which))

def lane(which, C, i, n, have=()):
    Q = questions(which, C)
    if which == "athens_hide": Q = [q for q in Q if q[0][1] == 10][1::3]
    return [Q[j] for j in np.random.default_rng(29).permutation(len(Q))[i::n] if Q[j][0] not in have]

# ---- asking

def same():
    """Song: the songs whose clean sound holds the same recording, itself among them."""
    out = {}
    for w in ("london", "athens", "rooms", "noise"):
        for own, names in rows("clean", w).values(): out.setdefault(own, {own}).update(names)
    return out

def clean(i, n):
    """What the clean sound itself is named by v9's first two steps, at the places the questions will ask for. No recording is read."""
    C = collection("big"); number = {s[0]: m for m, s in enumerate(C.songs)}
    for which in ("london", "athens", "rooms", "noise"):
        f = out("clean", which, i); have = stored(f, trim=True); Q = [(q[0], q[1], q[3]["at"]) for q in questions(which, C)]; Q = [q for q in Q if q[0][:2] == ("low", 10)][::3] if which == "athens" else Q
        with open(f, "ab") as g:
            for k, own, at in Q[i::n]:
                if k in have: continue
                y = C.song(number[own])[int(at * SR):int(at * SR) + 10 * SR].astype(float); (found, _), = v9.ask(C, [y + np.random.default_rng(0).normal(size=len(y))]); pickle.dump((k, (own, [r[0] for r in found if r[1] >= C.bar])), g, protocol=5); g.flush()
        print("clean", which, i, time.strftime("%T"), flush=True)

def ask(which, i, n, most=None):
    C = collection("big" if which in BIG else "small"); hide, twins, t0 = which.endswith("_hide"), same(), time.time(); first, last = stored(out("first", which, i), trim=True), stored(out("last", which, i), trim=True); Q = lane(which, C, i, n)[:most]
    drop = lambda own, found: [r for r in found if r[0] not in twins[own]] if hide else found
    with open(out("first", which, i), "ab") as f:
        for k, own, sound, note in Q:
            if k in first: continue
            x = sound(); t = time.process_time(); (found, step), = v9.ask(C, [x], not_in=[twins[own]] if hide else None); first[k] = {"own": own, "found": found[:20], "step": step, "s": time.process_time() - t, "bar": float(C.bar), **note}; pickle.dump((k, first[k]), f, protocol=5); f.flush()
    rest = [q for q in Q if q[0] not in last and not (first[q[0]]["found"] and first[q[0]]["found"][0][1] >= C.bar)]; print(which, i, len(Q), "asked,", len(rest), f"left for the complete search, {time.time() - t0:.0f} s", flush=True)
    P, E = Pieces(C), v10.Everywhere(); names = [s[0] for s in C.songs]
    with open(out("last", which, i), "ab") as f:
        for s in sorted({q[0][1] for q in rest}, reverse=True) if which.startswith("athens") else [None]:
            part = [q for q in rest if s is None or q[0][1] == s]; size = {5: 6, 2: 16}.get(s, 24)
            for a in range(0, len(part), size):
                q = part[a:a + size]; xs = [p[2]() for p in q]; t = time.process_time(); W = E.places(P, xs); t = (time.process_time() - t) / len(q)
                for (k, own, _, _), x, w in zip(q, xs, W):
                    places = [r for r in dict.fromkeys(P.back(*r) for r in w) if not (hide and names[r[0]] in twins[own])]; pickle.dump((k, {"found": drop(own, C.looked(v9.phases(x), places, 8))[:20], "s": t}), f, protocol=5)
                f.flush(); print(which, i, s or "", a + len(q), "of", len(part), f"{time.time() - t0:.0f} s", flush=True)

# ---- rivals

def both(x):
    """Peaks for v8 and for the pair hash, from the same sound."""
    import retrace as R7
    with tempfile.NamedTemporaryFile(suffix=".wav") as w: wavfile.write(w.name, SR, (x / 32767).astype(np.float32)); y = R7.decode(w.name)
    return v8.peaks((x / 32767).astype(np.float32)), R7, R7.cqt(y), len(y) / R7.SR

def peaks(i, n):
    C = collection("big"); number = {s[0]: m for m, s in enumerate(C.songs)}; f = out("peaks", "songs", i); have = stored(f, trim=True); want = sorted({n for n in number if n[:6] in ("london", "athens")} | {q[1] for w in ("rooms", "noise") for q in played(C, w)})
    with open(f, "ab") as g:
        for name in want[i::n]:
            if name not in have: p, R7, S, d = both(C.song(number[name]).astype(float)); pickle.dump((name, (p, R7.peaks(S), d)), g, protocol=5); g.flush()

def rivals(which, i, n):
    import retrace as R7
    P = rows("peaks", "songs"); mine = {k: v for k, v in P.items() if (k[:4] == "clip") == (which in ("rooms", "noise"))}; V = v8.Catalogue({k[1]: v for k, v in stored(HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()} | {k: v[0] for k, v in mine.items()}); I = R7.Index(invariant=False, cap=R7.CAP)
    for r in sdrr.load("same"): I.add(r["clip"], R7.pairs(*r["peaks"]), r["dur"])
    for k, (_, p, d) in mine.items(): I.add(k, R7.pairs(*p), d)
    fresh.PAIR = I.build(); C = collection("big" if which in BIG else "small"); have = stored(out("rivals", which, i), trim=True)
    with open(out("rivals", which, i), "ab") as f:
        for k, own, sound, _ in lane(which, C, i, n, have):
            x = sound(); p, _, S, d = both(x); g = V.search(p, d); a = fresh.answer("pair", None, R7.peaks(S, R7.QUERY_PER_S), d); pickle.dump((k, {"v8": g[:6], "v8 names": V.name(g, d), "pair": I.names[a["track"]] if a["track"] >= 0 else None}), f, protocol=5); f.flush()
    print("rivals", which, i, time.strftime("%T"), flush=True)

# ---- results

def answers(which):
    F, L = rows("first", which), rows("last", which); return {k: {**d, "v9": d["found"], "found": v9.merge(d["found"], L[k]["found"]) if k in L else d["found"], "open": k not in L and not (d["found"] and d["found"][0][1] >= d["bar"])} for k, d in F.items()}

def measure(A, V, S):
    """For each recording: the song (for the bounds), v10 right first, named, how far it leads every other song, v9's first two steps, v8, pair hash; and names of songs that share no sound."""
    t = lambda f: f[0] if f else (None, -99.); m = {k: [] for k in ("who", "first", "named", "lead", "nats", "v9", "v8", "pair")}; wrong = []
    for k, d in A.items():
        own = S[d["own"]]; z = max([r[1] for r in d["found"] if r[0] in own], default=-99.); o = max([r[1] for r in d["found"] if r[0] not in own], default=0.); m["who"].append(d["own"]); m["first"].append(t(d["found"])[0] in own); m["named"].append(z >= d["bar"]); m["nats"].append(z); m["lead"].append(z - max(o, 0.))
        m["v9"].append(t(d["v9"])[0] in own); r = V.get(k); m["v8"].append(r and t(r["v8"])[0] in own); m["pair"].append(r and r["pair"] in own); wrong += [(k, d["own"], r[0], round(r[1], 1), round(r[2], 2), {q: d[q] for q in ("at", "left") if q in d}) for r in d["found"] if r[1] >= d["bar"] and r[0] not in own]
    return m, wrong

def show():
    S = same(); print("same recording more than once among the songs:", sorted({tuple(sorted(v)) for v in S.values() if len(v) > 1}))
    say = lambda h, w: f"{np.mean(h):7.2%} ({sdrr.bounds(h, w)[0]:.1%} to {sdrr.bounds(h, w)[1]:.1%})"
    def line(name, A, V):
        if not A: return
        m, wrong = measure(A, V, S); w = m["who"]; print(f"{name}: {len(A)} recordings of {len(set(w))} songs" + (f", {sum(d['open'] for d in A.values())} NOT FINISHED" if any(d["open"] for d in A.values()) else "")); print("   right first", say(m["first"], w), " named", say(m["named"], w), " v9's first two steps", say(m["v9"], w))
        if all(r is not None for r in m["pair"]): print("   v8", say(m["v8"], w), " pair hash", say(m["pair"], w), " v10 less v8", say(np.subtract(m["first"], m["v8"], dtype=float), w), " less pair hash", say(np.subtract(m["first"], m["pair"], dtype=float), w))
        if wrong: print("   other songs over the limit:", wrong[:12], len(wrong))
        return m
    A = {w: answers(w) for w in ("london", "athens", "rooms", "noise", "london_hide", "athens_hide")}; V = {w: rows("rivals", w) for w in ("london", "athens", "rooms", "noise")}
    m = line("F29 london", A["london"], V["london"])
    for g in ("classical", "pop"): line(f"   {g}", {k: d for k, d in A["london"].items() if k.startswith(g)}, V["london"])
    hours = collection("small").songs[-1][2] / SR / 3600; lead = {"285 h": np.log(285 / hours), "8,000 h": np.log(8000 / hours)}; print("lead asked for, nats:", {k: round(float(v), 2) for k, v in lead.items()})
    for s, T2, T4 in ((10, (94.52, 90.32, 74.19), (93.2, 86.1, 46.1)), (5, (92.66, 80.06, 62.52), (86.1, 68.5, 34.1)), (2, (85.03, 62.65, 41.92), (60.8, 42.1, 19.2))):
        for level, a, b in zip(("low", "mid", "high"), T2, T4):
            m = line(f"F30 athens {level} {s} s", {k: d for k, d in A["athens"].items() if k[:2] == (level, s)}, V["athens"])
            if m: print(f"   right with the lead for 285 h {np.mean(np.array(m['lead']) > lead['285 h']):.2%}, published {a}; for 8,000 h {np.mean(np.array(m['lead']) > lead['8,000 h']):.2%}, published {b}")
    for g in ("mit", "echothief", "church"): line(f"F31 rooms {g}", {k: d for k, d in A["rooms"].items() if k[1].startswith(g)}, V["rooms"])
    for db in LEVELS: line(f"F31 noise {db} dB", {k: d for k, d in A["noise"].items() if k[1][1] == db}, V["noise"])
    for p in NOISES: line(f"F31 noise {p}", {k: d for k, d in A["noise"].items() if k[1][0] == p}, V["noise"])
    for w in ("london_hide", "athens_hide"):
        if A[w]: print(w, len(A[w]), "asked, not finished", sum(d["open"] for d in A[w].values()), "; names:", [(k, d["own"], *d["found"][0][:3]) for k, d in A[w].items() if d["found"] and d["found"][0][1] >= d["bar"]], "highest", sorted((round(d["found"][0][1], 1) for d in A[w].values() if d["found"]), reverse=True)[:5])

if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "make": make()
    elif what in ("clean", "peaks"): globals()[what](*map(int, a))
    elif what in ("ask", "rivals"): globals()[what](a[0], *map(int, a[1:]))
    else: show()
