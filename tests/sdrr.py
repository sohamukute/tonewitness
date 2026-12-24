#!/usr/bin/env python3
"""F16: SD-RR, a public set of real phone recordings (Zenodo 22169646). 496 songs, 3 recordings of 10 s from
each, made with a laptop's speaker and a phone at about 1.6 m. Published answers: arXiv 2609.14820, table 2.

The songs were played as they are. To ask about edited releases, the index gets each song with an edit undone: what the
phone heard is then, say, the sped-up release of a slower original.

usage: python3 tests/sdrr.py prepare       fingerprints of songs and recordings, to data/sdrr
       python3 tests/sdrr.py v34 SET ...   v3 and v4 on the processor
       python3 tests/sdrr.py pair SET ...  our copy of the classic pair hash, asked at one speed and at 24 (fresh.py). No line, a rival to compare with
       python3 tests/sdrr.py v7 SET ...    v7, the module itself on 8 cores. SET: same, speed, tempo, pitch
       python3 tests/sdrr.py more          v7 on the graphics card, our 7,989 clips in the index too, the first recording of each song
       python3 tests/sdrr.py show          everything against the lines of F16
"""
import csv
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
import time

import fresh  # first: it limits every worker to one thread
import numpy as np

import bench
import judge
import retrace as R
import scale
import v4

HERE, OUT = scale.HERE, scale.HERE / "data/sdrr"
HOME = OUT / "SD-RR-v1.0"                             # as unpacked
SETS = ("same", "speed", "tempo", "pitch")
PUBLISHED = {"POLARIS-F": 84.61, "POLARIS-A": 84.61, "POLARIS-O": 79.57, "NMFP (neural)": 74.33, "Audfprint, more query hashes": 67.20,
             "Audfprint": 61.02, "OLAF": 24.40, "Panako": 4.84}


def manifest():
    return list(csv.DictReader(open(HOME / "manifest.csv")))


def versions(i, name, x):
    """The song as it is, and with an edit undone: the factor of a real release, a tempo or a pitch change as in F10. Each with that edit, as (speed, semitones)."""
    a, t, s = random.Random(f"F16 {name}").choice(bench.MEASURED), (0.9, 1.1, 1.2)[i % 3], (-2, 2, 4)[i % 3]
    yield "same", (1.0, 0.0), x
    slow, f = bench.speed(x, 1 / a)
    yield "speed", (1 / f, 12 * math.log2(1 / f)), slow
    yield "tempo", (t, 0.0), bench.rubberband(x, tempo=1 / t)
    yield "pitch", (1.0, float(s)), bench.rubberband(x, semitones=-s)


def song(z):
    i, (name, path) = z
    out = {}
    for k, edit, x in versions(i, name, R.decode(HOME / path)):
        p = R.peaks(R.cqt(x))
        key, *rest = R.triplets(*p)
        out[k] = {"clip": name, "edit": edit, "peaks": p, "keys": (key, *(c.astype(np.float32) for c in rest)), "dur": len(x) / R.SR}
    return out


def heard(r):
    x = R.decode(HOME / r["query_path"])
    return {"clip": r["reference_id"], "n": r["query_id"], "begin": float(r["reference_begin_seconds"]), "place": r["recording_id"],
            "query": R.peaks(R.cqt(x), R.QUERY_PER_S), "dur": len(x) / R.SR}


def prepare():
    rows, t0 = manifest(), time.time()
    songs = sorted({r["reference_id"]: r["reference_path"] for r in rows}.items())
    with mp.get_context("fork").Pool(8) as pool:
        Q = pool.map(heard, rows, chunksize=8)
        scale.write(OUT / "recordings.pkl", pickle.dumps(Q, protocol=5))
        print(f"{len(Q)} recordings, {time.time() - t0:.0f} s", flush=True)
        done = pool.map(song, list(enumerate(songs)), chunksize=1)
    for k in SETS:
        scale.write(OUT / f"{k}.pkl", pickle.dumps([d[k] for d in done], protocol=5))
    print(f"{len(done)} songs, {sum(d['same']['dur'] for d in done) / 3600:.1f} hours, {time.time() - t0:.0f} s")


def load(name):
    return pickle.loads((OUT / f"{name}.pkl").read_bytes())


def v34(name):
    rows = v4.answers(load("recordings"), [OUT / f"{name}.pkl"])
    scale.write(HERE / f"results/sdrr/sdrr_v34_{name}.json", json.dumps(rows).encode())


def _pair(q):
    return [fresh.answer(system, None, q["query"], q["dur"]) for system in ("pair", "pair1d")]


def pair(name):
    """Best track of the pair hash for every recording: it always names one, like the published systems."""
    I, t0 = R.Index(invariant=False, cap=R.CAP), time.time()
    for r in load(name):
        I.add(r["clip"], R.pairs(*r["peaks"]), r["dur"])
    fresh.PAIR = I.build()
    Q = load("recordings")
    with mp.get_context("fork").Pool(8) as pool:
        out = pool.map(_pair, Q, chunksize=8)
    rows = [{"clip": q["clip"], "n": q["n"]} | {k: [I.names[a["track"]] if a["track"] >= 0 else None, a["score"]] for k, a in zip(("pair", "pair1d"), o)} for q, o in zip(Q, out)]
    scale.write(HERE / f"results/sdrr/sdrr_pair_{name}.json", json.dumps(rows).encode())
    print(f"pair hash, {name}: right at one speed {np.mean([r['pair'][0] == r['clip'] for r in rows]):.1%}, at 24 speeds {np.mean([r['pair1d'][0] == r['clip'] for r in rows]):.1%}, {time.time() - t0:.0f} s", flush=True)


def row(c):
    """What to keep of one of search()'s candidates. Speed, pitch and start are those of its longest piece."""
    w = max(c["pieces"], key=lambda w: w["end"] - w["start"], default=None)
    return [c["name"], c["kind"], int(c["score"]), None if c["margin"] == -math.inf else round(float(c["margin"]), 4), round(float(c["coverage"]), 4),
            round(float(c["strict"]), 4), int(c["inside"])] + ([round(float(w[k]), 4) for k in ("speed", "semitones", "ref_start")] if w else [None] * 3)


def _v7(z):
    q, hide = z
    INDEX.hide = INDEX.names.index(q["clip"]) if hide else -1
    return [row(c) for c in R.search(INDEX, q["query"], q["dur"])]


def keep(name, Q, own, hidden):
    rows = [{k: q[k] for k in ("clip", "n", "begin", "place")} | {"own": a, "hidden": b} for q, a, b in zip(Q, own, hidden)]
    scale.write(HERE / f"results/sdrr/sdrr_v7_{name}.json", json.dumps(rows).encode())
    print(f"v7, {name}: right in {np.mean([named(r['own']) == r['clip'] for r in rows]):.1%} of {len(rows)}", flush=True)


def v7(name):
    """Every recording against one version of the songs. With its own song hidden as well, for the songs as they are."""
    global INDEX
    INDEX, Q, t0 = v4.whole([OUT / f"{name}.pkl"]), load("recordings"), time.time()
    for line in R.ALONG:
        INDEX.along(line)                                    # before the workers start, so that they share it
    todo = [(q, hide) for hide in (False, True)[:2 if name == "same" else 1] for q in Q]
    with mp.get_context("fork").Pool(8) as pool:
        out = pool.map(_v7, todo, chunksize=4)
    keep(name, Q, out[:len(Q)], out[len(Q):] or [[]] * len(Q))
    print(f"  {len(todo)} searches, {time.time() - t0:.0f} s", flush=True)


def more():
    import v7_gpu
    Q = list({q["clip"]: q for q in reversed(load("recordings"))}.values())
    whole, v4.whole = v4.whole, lambda: whole([OUT / "same.pkl"] + v4.STORES + [HERE / "data/reserve/15.pkl"])       # so that v7_gpu frees what it does not need of it
    both = [[[row(c) for c in x] for x in pair] for pair in v7_gpu.many(Q, 4, None, 3)]
    keep("more", Q, [b[1] for b in both], [b[0] for b in both])


def best(c):
    """The track v7 finds: the highest margin, if it is at least 0."""
    c = [x for x in c if x[3] is not None and x[3] >= 0]
    return max(c, key=lambda x: x[3], default=None)


def named(c):
    return (best(c) or [None])[0]


def forced(c):
    """The paper's rule: always an answer. The highest margin, however low; if no track lines up 10 peaks, the most votes."""
    return max(c, key=lambda x: (-math.inf if x[3] is None else x[3], x[2]), default=[None] * 10)


def bounds(hit, clips):
    """One-sided 95% bounds of a mean, songs drawn again."""
    at = {c: i for i, c in enumerate(dict.fromkeys(clips))}
    who = np.array([at[c] for c in clips])
    s, n = np.bincount(who, np.asarray(hit, float)), np.bincount(who)
    i = np.random.default_rng(0).integers(len(s), size=(10000, len(s)))
    return np.quantile(s[i].sum(1) / n[i].sum(1), (0.05, 0.95))


def _steady(z):
    a, b = (R.decode(f) for f in z)
    return float(max(judge.steady(a, b)[0], judge.steady(b, a)[0]))


def shares(pairs):
    """How much of its sound each pair of tracks shares (judge.steady, the higher direction)."""
    files = {r["reference_id"]: HOME / r["reference_path"] for r in manifest()} | {f.stem: f for f in scale.clips() + v4.reserve()}
    pairs = list(dict.fromkeys(pairs))
    with mp.get_context("fork").Pool(2) as pool:
        return dict(zip(pairs, pool.map(_steady, [(files[a], files[b]) for a, b in pairs])))


def show():
    get = lambda what, sets: {k: json.loads(f.read_text()) for k in sets if (f := HERE / f"results/sdrr/sdrr_{what}_{k}.json").exists()}
    O, V, P = get("v34", SETS), get("v7", SETS + ("more",)), get("pair", SETS)
    order = [r["n"] for r in V["same"]]
    assert all([r["n"] for r in rows] == order for d in (O, V, P) for k, rows in d.items() if k != "more")
    clips = [r["clip"] for r in V["same"]]
    line = lambda name, hit, who=clips: print(f"  {name:<54} {np.mean(hit):7.2%}  ({bounds(hit, who)[0]:.2%} to {bounds(hit, who)[1]:.2%})")
    print(f"{len(order)} recordings of {len(set(clips))} songs. Bounds: one-sided 95%, songs drawn again")
    print("(a) Right song, some answer always given, as in the paper. Published: " + ", ".join(f"{k} {v}" for k, v in PUBLISHED.items()))
    first = {"v3": [max(r["v3 own"] + r["v3 hidden"], key=lambda a: a[1], default=[None])[0] == r["clip"] for r in O["same"]],
             "v4": [max(r["v4 own"] + r["v4 hidden"], key=lambda a: ((a[3] - R.FOUND[1]) * a[4] if a[4] >= R.INSIDE else -99, a[1]), default=[None])[0] == r["clip"] for r in O["same"]],
             "v7": [forced(r["own"])[0] == r["clip"] for r in V["same"]]}
    first |= {n: [r[k][0] == r["clip"] for r in P["same"]] for k, n in (("pair", "pair hash, our copy, one speed"), ("pair1d", "pair hash, our copy, 24 speeds"))}
    for k, hit in first.items():
        line(k, hit)
    for p in dict.fromkeys(r["place"] for r in V["same"]):
        g = [i for i, r in enumerate(V["same"]) if r["place"] == p]
        print(f"      {p:<26} {len(g):>5} recordings: " + ", ".join(f"{k.split(',')[0]} {np.mean([h[i] for i in g]):.1%}" for k, h in first.items() if "24" not in k))
    print("(b) The same, and the start within 0.1 s. Published: POLARIS-F 76.21, POLARIS-A 75.34")
    off = [abs(f[9] - r["begin"]) if (f := forced(r["own"]))[0] == r["clip"] and f[9] is not None else 99 for r in V["same"]]
    line("v7", [o <= 0.1 for o in off])
    print(f"      median error {np.median([o for o in off if o < 99]) * 1000:.0f} ms, more than 0.1 s off {sum(0.1 < o < 99 for o in off)}")
    print("(c) Other songs named, each at its own bar")
    say = {(k, h): [named(r[h]) for r in rows] for k, rows in V.items() for h in ("own", "hidden") if any(r[h] for r in rows)}
    bad = [(k, h, r, n, best(r[h])) for (k, h), x in say.items() for r, n in zip(V[k], x) if n not in (None, r["clip"])]
    old = [(rule, h, r, v) for r in O["same"] for h in (False, True) for rule in ("v3", "v4") if (v := v4.says(r, rule, h)) and v[0] != r["clip"]]
    sh = shares([(r["clip"], n) for _, _, r, n, _ in bad] + [(r["clip"], v[0]) for _, _, r, v in old])
    for k, h in say:
        g = [(r["clip"], n, b) for a, c, r, n, b in bad if (a, c) == (k, h)]
        w = [z for z in g if sh[z[:2]] <= 0.07]
        print(f"  v7, {k}, own song {'hidden' if h == 'hidden' else 'in the index'}: {len(g)} recordings; no sound shared: {len(w)}, from {len({z[0] for z in w})} songs, {sum(z[2][5] >= R.STRICT for z in w)} of them strict enough for a certificate")
    for rule in ("v3", "v4"):
        g = [(r["clip"], v) for a, _, r, v in old if a == rule]
        print(f"  {rule}, same, own song in the index or hidden: {len(g)}; no sound shared: {sum(sh[c, v[0]] <= 0.07 for c, v in g)}, certified {sum(v[5] == 'certified' for _, v in g)}")
        r = [v4.says(x, rule, False) or [None] * 6 for x in O["same"]]
        print(f"      {rule} certifies the right song in {np.mean([v[0] == c and v[5] == 'certified' for v, c in zip(r, clips)]):.1%}")
    for k, h, r, n, b in sorted(bad, key=lambda z: sh[z[2]["clip"], z[3]])[:30]:
        print(f"      {k} {h} {r['n']} [{r['clip']}] -> {n}, {b[1]}, margin {b[3]:.1f}, votes {b[2]}, coverage {b[4]:.2f} of {b[6]}, strict {b[5]:.2f}, shares {sh[r['clip'], n]:.2f}")
    print("(d) Right song at its own bar, silence allowed")
    right = {k: [n == r["clip"] for n, r in zip(say[k, "own"], V[k])] for k in V}
    o4 = {k: [(v4.says(r, "v4", False) or [None])[0] == r["clip"] for r in rows] for k, rows in O.items()}
    for k in (k for k in SETS if k in V):
        line(f"v7, {k}", right[k])
        if k in o4:
            line(f"v4, {k}", o4[k])
            line("    v7 minus v4", np.subtract(right[k], o4[k], dtype=float))
        for how, n in (("pair", "one speed"), ("pair1d", "24 speeds")):
            if k in P:
                line(f"pair hash, {k}, {n}, always an answer", [r[how][0] == r["clip"] for r in P[k]])
        if k != "same":
            print("(e)", end="")
            line(f" v7, {k} minus same", np.subtract(right[k], right["same"], dtype=float))
            edit = {r["clip"]: r["edit"] for r in load(k)}
            told = [(best(r["own"])[7:9], edit[r["clip"]]) for r, h in zip(V[k], right[k]) if h]
            print(f"      tells the edit (speed within 1%, pitch within half a semitone) in {np.mean([abs(a / e[0] - 1) <= 0.01 and abs(s - e[1]) <= 0.5 for (a, s), e in told]):.1%} of them")
            for e in sorted(set(edit.values())) if k != "speed" else ():
                g = [i for i, r in enumerate(V[k]) if edit[r["clip"]] == e]
                print(f"      speed {e[0]}, pitch {e[1]:+.0f}: {len(g)} recordings, {np.mean([right[k][i] for i in g]):.1%}, unedited {np.mean([right['same'][i] for i in g]):.1%}")
    if "more" in V:
        at = {n: i for i, n in enumerate(order)}
        print("(f)", end="")
        line(" v7, 7,989 other clips in the index", right["more"], [r["clip"] for r in V["more"]])
        line("    minus the same recordings without them", np.subtract(right["more"], [right["same"][at[r["n"]]] for r in V["more"]], dtype=float), [r["clip"] for r in V["more"]])


if __name__ == "__main__":
    sys.path[:0] = [str(HERE / "tests")]
    what = {"prepare": prepare, "v34": v34, "pair": pair, "v7": v7, "more": more, "show": show}[sys.argv[1]]
    [what(s) for s in sys.argv[2:]] if sys.argv[2:] else what()
