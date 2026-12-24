"""v8's data and table, from the learning half of SD-RR (tests/sdrr_split.json) and all songs of its index. One process, and what is done is kept when it is stopped.
usage: python3 tests/v8_learn.py make     peaks of the learning recordings, of all songs, and of the learning songs with one of F16's edits undone, to data/v8_dev/peaks.pkl
       python3 tests/v8_learn.py table    learns versions/v8_table.json; and one table per half of the songs, so that no song is judged by a table it helped to learn"""
import hashlib, json, pickle, random, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import fresh                                                                   # first: one thread; and the corrected list of real speeds
import bench, sdrr, v8
from sdrr8 import stored

DATA = sdrr.HERE / "data/v8_dev"; DEV = set(json.loads((sdrr.HERE / "tests/sdrr_split.json").read_text())["dev"]); bench.SR = v8.SR
half = lambda songs: {n: i % 2 for i, n in enumerate(sorted(songs))}


def edited(i, name, x):
    """The song with one edit undone, its kind drawn by a hash of the name, how much as in F16: the edit as (speed, semitones), and the audio."""
    a, t, s = random.Random(f"F16 {name}").choice(bench.MEASURED), (0.9, 1.1, 1.2)[i % 3], (-2, 2, 4)[i % 3]; kind = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 3
    if kind == 0: y, f = bench.speed(x, 1 / a); return (1 / f, 12 * np.log2(1 / f)), y
    return ((t, 0.0), bench.rubberband(x, tempo=1 / t)) if kind == 1 else ((1.0, float(s)), bench.rubberband(x, semitones=-s))


def read(file=DATA / "peaks.pkl"):
    """What make() wrote: recordings, songs as they are, songs edited."""
    out = {"recording": {}, "same": {}, "edited": {}}
    for (what, name), x in stored(file).items(): out[what][name] = x
    return out


def make(file=DATA / "peaks.pkl", who=DEV):
    """Recordings and edits of the songs in who, and every song as it is."""
    stored(file, trim=True); rows, have = sdrr.manifest(), read(file); songs = sorted({r["reference_id"]: r["reference_path"] for r in rows}.items()); t0 = time.time()
    with open(file, "ab") as f:
        put = lambda what, name, x: (pickle.dump(((what, name), x), f, protocol=5), f.flush())
        for r in rows:
            if r["reference_id"] in who and r["query_id"] not in have["recording"]: put("recording", r["query_id"], {"clip": r["reference_id"], "begin": float(r["reference_begin_seconds"]), "peaks": v8.peaks(v8.decode(sdrr.HOME / r["query_path"]))})
        print("recordings", f"{time.time() - t0:.0f} s", flush=True)
        for i, (name, path) in enumerate(songs):
            if name in have["same"] and (name in have["edited"] or name not in who): continue
            x = v8.decode(sdrr.HOME / path)
            if name not in have["same"]: put("same", name, v8.peaks(x))
            if name in who and name not in have["edited"]: e, y = edited(i, name, x); put("edited", name, (e, v8.peaks(y)))
            if i % 100 == 99: print(i + 1, "songs", f"{time.time() - t0:.0f} s", flush=True)
    print("done", f"{time.time() - t0:.0f} s")


def place(z):
    """Where a recording really starts: the published second, moved to where most peaks meet."""
    q, s = z; p, s = q["peaks"][:, q["peaks"][3] < 5], s[:, s[3] < 5]; close = lambda x: v8.meet(p, s, x); g = q["begin"] + np.arange(-.12, .121, .01); at = g[int(np.argmax([np.sum((np.abs(m[2]) < .02) & (np.abs(m[3]) < .4)) for m in map(close, g)]))]
    for w in (.03, .015): _, _, dt, dk = close(at); m = (np.abs(dt) < w) & (np.abs(dk) < .4); at += np.median(dt[m]) if m.sum() > 5 else 0
    return at


def meetings(z, k=4):
    """Meetings of the recording's peaks with its song at the true place, and with k others at any place."""
    i, q, at = z; rng = np.random.default_rng(i); names = list(S); T = v8.cells(q["peaks"], S[q["clip"]], *v8.meet(q["peaks"], S[q["clip"]], at)); N = []
    for _ in range(k): s = S[names[rng.integers(len(names))]]; N.append(v8.cells(q["peaks"], s, *v8.meet(q["peaks"], s, rng.uniform(5, 105))))
    return T, np.concatenate(N, 1)


def fit(T, N, k, n, dur=10.0):
    """Logistic regression, true meetings against chance ones, on their cells in the three tables. n recordings."""
    size = v8.OCTAVES + 72; X = np.concatenate([T, N], 1); y = np.r_[np.ones(T.shape[1]), np.zeros(N.shape[1])]; w, b = np.zeros(size), 0.0
    for _ in range(300):
        p = 1 / (1 + np.exp(-(w[X].sum(0) + b))); g = np.array([np.bincount(x, y - p, size) for x in X]).sum(0) - 0.5 * w; h = np.array([np.bincount(x, p * (1 - p), size) for x in X]).sum(0) + 0.5; w += 0.4 * g / h; b += 0.4 * (y - p).sum() / (p * (1 - p)).sum()
    w[:v8.OCTAVES] += b + np.log(k); return {"w": w.round(4).tolist(), "per_s": round((T.shape[1] - N.shape[1] / k) / n / dur, 3)}


def table():
    global S
    D = read(); S, Q = D["same"], [q | {"n": n} for n, q in D["recording"].items()]; by = half({q["clip"] for q in Q}); at = [place((q, S[q["clip"]])) for q in Q]; C = [meetings((i, q, a)) for i, (q, a) in enumerate(zip(Q, at))]
    learn = lambda ok: fit(np.concatenate([t for (t, _), q in zip(C, Q) if ok(q)], 1), np.concatenate([n for (_, n), q in zip(C, Q) if ok(q)], 1), 4, sum(map(ok, Q)))
    (sdrr.HERE / "versions/v8_table.json").write_text(json.dumps(learn(lambda q: True)) + "\n"); (DATA / "halves.json").write_text(json.dumps([learn(lambda q: by[q["clip"]] != h) for h in (0, 1)])); (DATA / "places.json").write_text(json.dumps({q["n"]: float(a) for q, a in zip(Q, at)}))
    t = json.loads((sdrr.HERE / "versions/v8_table.json").read_text()); w = np.array(t["w"]); np.set_printoptions(precision=1, suppress=True, linewidth=200); print("true meetings a second", t["per_s"], "\nby octave", w[:7], "\nranks, recording down, song across\n", w[7:43].reshape(6, 6), "\ntime down, pitch across\n", w[43:].reshape(6, 6))


if __name__ == "__main__": {"make": make, "table": table}[sys.argv[1]]()
