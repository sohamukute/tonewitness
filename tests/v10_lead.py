"""F32: version 10 with eight seconds of silence in front of every song, so that a recording may begin before the song does. The limits were written before the first run.
Search, judge and limit are version 10 as frozen; only the collection differs: 8,708 songs, 85.5 h of music and 19.4 h of silence.
london   the 213 recordings of F29 again: they showed the fault, so this only says whether the repair repairs it
edges    300 recordings of 10 s of clips that nobody was asked about: 200 begin 1 to 7 s before the clip does, 100 go on 1 to 7 s after its end. Through a measured room of MIT by chance,
         every second one with the noise of a restaurant, a metro, a car or a cafeteria as loud as the music; nothing above 7.9 kHz
plain    every third of the 300 with version 10 as frozen, without the silence
The complete search is cut by pieces of the collection instead of by recordings: every part goes through its pieces with all recordings that are still open and keeps the best 60 places,
and the best 60 of all parts are those that v10.Everywhere.places would give (python3 tests/v10_lead.py same).
usage: python3 tests/v10_lead.py make | same | ask SET I N | parts SET I N | judge SET | show        SET: silent (london and edges) or plain"""
import json, pickle, sys, time
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v9, v10, lean, rooms   # fresh first: one thread for each library
import numpy as np
from scipy import signal
import v10_new as N
from sdrr8 import stored

SR, HERE = v9.SR, N.HERE; LEAD, DIR = 8 * SR, HERE / "data/f29/silent"

class Silent:
    """The sound of a collection with LEAD samples of silence before every song."""
    def __init__(self, sound, songs): self.sound, self.songs = sound, songs; self.begin = np.array([a for _, a, _ in songs])
    def __len__(self): return self.songs[-1][2]
    def __getitem__(self, s):
        out = np.zeros(max(min(s.stop, len(self)) - s.start, 0), np.int16)
        for m in range(max(int(np.searchsorted(self.begin, s.start, "right")) - 1, 0), len(self.songs)):
            _, a, z = self.songs[m]; b, e = max(a + LEAD, s.start), min(z, s.stop)
            if a >= s.stop: break
            if e > b: d = (m + 1) * LEAD; out[b - s.start:e - s.start] = self.sound[b - d:e - d]
        return out

def make():
    C = N.collection("big"); DIR.mkdir(exist_ok=True); own = np.searchsorted(C.begin, np.asarray(C.at).astype(np.int64) * v9.HOP, "right"); np.save(DIR / "at.npy", (C.at + own * (LEAD // v9.HOP)).astype(np.uint32)); np.savez(DIR / "keys.npz", at=C.at[:1], first=C.first)
    (DIR / "songs.json").write_text(json.dumps([[n, a + m * LEAD, z + (m + 1) * LEAD] for m, (n, a, z) in enumerate(C.songs)])); (DIR / "songs.i16").write_bytes(b"\0\0"); D = collection(); print(len(D.songs), "songs", round(D.songs[-1][2] / SR / 3600, 1), "h, limit", round(float(D.bar), 2))
    for m in (0, 5, 495, 496, 700, 8707): y = D.song(m); assert not y[:LEAD].any() and (y[LEAD:] == C.song(m)).all(); k, t = v9.keys(y); i = np.flatnonzero((D.at >= D.songs[m][1] // v9.HOP) & (D.at < D.songs[m][2] // v9.HOP)); assert abs(len(i) - len(k)) <= 400, (m, len(i), len(k))   # at most the second in which the silence ends: the keys are those of the song alone

def collection(): C = v9.Collection(DIR); C.at = np.load(DIR / "at.npy", mmap_mode="r"); C.sound = Silent(N.collection("big").sound, C.songs); return C

def edges(C):
    """Name, clip, sound, notes: `at` is the second of the clip where the recording begins, less than 0 if it begins before."""
    M = rooms.mit(); names = sorted(M); Z = {n: signal.resample_poly(rooms.noise(n)[0], 2, 1) for n in N.NOISES}; used = {q[1] for w in ("rooms", "noise") for q in N.played(C, w)}; order = (m for m in N.quiet(C) if C.songs[m][0] not in used)
    band = signal.butter(2, (150, 8000), "band", fs=SR, output="sos"); power, i = lambda y: np.mean(signal.sosfilt(band, y) ** 2), 0
    while i < 300:
        m = next(order); rng = np.random.default_rng([32, i]); b, y = int(rng.uniform(1, 7) * SR), C.song(m); a = -b if i % 3 < 2 else len(y) - 10 * SR + b; part = y[:SR] if a < 0 else y[-SR:]
        if part.std() < 200: continue                                                 # silent there: nothing could be heard
        def sound(m=m, a=a, i=i):
            rng = np.random.default_rng([32, i, 1]); y = C.song(m).astype(float); x = np.zeros(10 * SR); s = max(a - 4 * SR, 0); j = y[s:max(a, 0) + 10 * SR]; h = M[names[int(rng.integers(len(names)))]]; w = signal.oaconvolve(np.r_[j, np.zeros(10 * SR)], h)
            x[max(-a, 0):] = w[max(a, 0) - s:][:10 * SR - max(-a, 0)]; on = x[max(-a, 0):min(len(y) - a, 10 * SR)]
            if i // 3 % 2: place = N.NOISES[i // 6 % 4]; z = Z[place]; k = int(rng.integers(len(z) - 10 * SR)); z = z[k:k + 10 * SR]; x = x + z * np.sqrt(power(on) / power(z))
            return N.ready(x, 7900)
        yield (i, "before" if a < 0 else "after", N.NOISES[i // 6 % 4] if i // 3 % 2 else "still"), C.songs[m][0], sound, {"at": a / SR}; i += 1

def questions(which): B = N.collection("big"); return [*N.london(), *edges(B)] if which == "silent" else [*edges(B)][::3]
def home(which): return N.collection("big") if which == "plain" else collection()
def rows(kind, which): return {k: v for f in sorted((HERE / "results/f32").glob(f"f32_{kind}_{which}_[0-9]*.pkl")) for k, v in stored(f).items()}
def out(kind, which, i): return HERE / f"results/f32/f32_{kind}_{which}_{i}.pkl"

def ask(which, i, n):
    """The first two steps, one recording after the other."""
    C, have = home(which), stored(out("first", which, i), trim=True)
    with open(out("first", which, i), "ab") as g:
        for k, own, sound, note in questions(which)[i::n]:
            if k not in have: (found, step), = v9.ask(C, [sound()]); pickle.dump((k, {"own": own, "found": found[:20], "bar": float(C.bar), **note}), g, protocol=5); g.flush()
    print("ask", which, i, time.strftime("%T"), flush=True)

def left(which):
    """The recordings that the first two steps leave open, all of them."""
    F, Q = rows("first", which), questions(which); assert len(F) == len(Q), (len(F), len(Q)); return [q for q in Q if not (F[q[0]]["found"] and F[q[0]]["found"][0][1] >= F[q[0]]["bar"])]

def best(E, P, xs, pieces):
    """v10.Everywhere.places, line by line, over some pieces, with the values kept."""
    every = E.EVERY if min(map(len, xs)) > E.LONG * SR else 1; Q, B = [E.recording(x, every) for x in xs], [[] for _ in xs]
    for m in pieces:
        F, e = E.song(P.song(m), every); w = {n: E.weights(e, n) for n in {n for _, n in Q} if n < e.shape[1]}
        for b, (q, n) in zip(B, Q):
            if n not in w: continue
            T = E.nats(q, F, *w[n], n, every)
            for _ in range(min(3, len(T))): s = int(T.argmax()); b.append((float(T[s]), m, s * v10.HOP)); T[max(s - 2, 0):s + 3] = -1
    return [sorted(b, reverse=True)[:60] for b in B]

def parts(which, i, n):
    """Part i of n of the complete search. Waits for the first two steps of all recordings."""
    if stored(out("part", which, i)): return
    while len(rows("first", which)) < (513 if which == "silent" else 100): time.sleep(5)
    Q, P = left(which), N.Pieces(home(which)); E = v10.Everywhere(); B = []
    for s in sorted({len(q[2]()) for q in Q}): W = [q for q in Q if len(q[2]()) == s]; B += zip([q[0] for q in W], best(E, P, [q[2]() for q in W], range(i, len(P.songs), n)))
    with open(out("part", which, i), "wb") as g: pickle.dump((i, (n, B)), g, protocol=5)
    print("part", which, i, "of", n, len(Q), "recordings", time.strftime("%T"), flush=True)

def judge(which):
    R = rows("part", which); n = R[0][0]; assert sorted(R) == list(range(n)); C, B = home(which), [dict(R[i][1]) for i in range(n)]; P = N.Pieces(C)
    with open(out("last", which, 0), "wb") as g:
        for k, own, sound, _ in left(which): w = sorted((r for b in B for r in b[k]), reverse=True)[:60]; pickle.dump((k, {"found": C.looked(v9.phases(sound()), [*dict.fromkeys(P.back(g_, s) for _, g_, s in w)], 8)[:20]}), g, protocol=5)
    print("judged", which, time.strftime("%T"), flush=True)

def same():
    """The cut search against v10's own, on 14 pieces and four recordings."""
    C = N.collection("small"); P = N.Pieces(C); P.songs = P.songs[-14:]; xs = [q[2]() for q in [*N.london()][:4]]; E = v10.Everywhere(); a = E.places(P, xs); p = [best(E, P, xs, range(i, 14, 3)) for i in range(3)]
    b = [[(g, s) for _, g, s in sorted((r for q in p for r in q[j]), reverse=True)[:60]] for j in range(len(xs))]; assert a == b and all(a), "not the same"; print("the same", sum(map(len, a)), "places in the same order")

def answers(which):
    lead, L = 0 if which == "plain" else LEAD / SR, rows("last", which); return {k: dict(d, open=k not in L and not (d["found"] and d["found"][0][1] >= d["bar"]), found=[(s, z, t - lead, c) for s, z, t, c in (v9.merge(d["found"], L[k]["found"]) if k in L else d["found"])]) for k, d in rows("first", which).items()}

def show():
    S = N.same(); say = lambda h, w: "{:.2%} ({:.1%} to {:.1%})".format(np.mean(h), *sdrr.bounds([bool(x) for x in h], w)); A = answers("silent"); R = {"london": {k: d for k, d in A.items() if isinstance(k, str)}, "edges": {k: d for k, d in A.items() if not isinstance(k, str)}, "plain": answers("plain")}; t = lambda f: f[0] if f else (None, -99., 0, 0)
    own = lambda d: S.get(d["own"], {d["own"]}); first = lambda d: t(d["found"])[0] in own(d); named = lambda d: max([z for s, z, *_ in d["found"] if s in own(d)], default=-99) >= d["bar"]
    for name, D in (("london", R["london"]), ("  begins within the clip", {k: d for k, d in R["london"].items() if not k.endswith("-0")}), ("  name ends in -0", {k: d for k, d in R["london"].items() if k.endswith("-0")}), *((f"edges {e} {p}", {k: d for k, d in R[w].items() if k[1] == e and (p == "" or (k[2] == "still") == (p == "still"))}) for w in ("edges", "plain") for e in ("before", "after") for p in ("", "still", "noise"))):
        if D: print(name, len(D), "right first", say([first(d) for d in D.values()], [d["own"] for d in D.values()]), " named", say([named(d) for d in D.values()], [d["own"] for d in D.values()]))
    print("not finished:", {w: sum(d["open"] for d in D.values()) for w, D in R.items()})
    if R["plain"]: K = [k for k in R["plain"] if k in R["edges"] and k[1] == "before"]; d = np.subtract([first(R["edges"][k]) for k in K], [first(R["plain"][k]) for k in K], dtype=float); print("begins before, with silence less without:", f"{d.mean():.2%}", [f"{b:.1%}" for b in sdrr.bounds(d, [R["plain"][k]["own"] for k in K])], len(K))
    for w in R: print(w, "other songs over the limit:", [(k, d["own"], *q[:3]) for k, d in R[w].items() for q in d["found"] if q[1] >= d["bar"] and q[0] not in own(d)], "not named:", [(k, "first" if first(d) else "wrong", [(round(q[1], 1), round(q[2] - d["at"], 2)) for q in d["found"] if q[0] in own(d)][:1]) for k, d in R[w].items() if not named(d)][:40])

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*[int(x) if x.isdigit() else x for x in a])
