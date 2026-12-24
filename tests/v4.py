#!/usr/bin/env python3
"""F11: the frozen v4 rule on the first 400 clips of the reserve, not opened before.

phone  400 queries of 10 s, edits as in F10, then the simulated speaker, room and phone of phone.room
clean  the same 400 without the room, MP3 at 128 kbps
hard   200: speech as loud as the music, 2 s of reverb, slowed + reverb
time   200: cuts, loops, shuffles, stutters and ramps, then phone.room
junk   100 without music: speech, room noise, beeps and ticks, hum
Index: the 7,490 clips of F7 and the whole reserve. Every query is asked with its own track hidden and with it, by v3 and v4.
The last 100 clips of the reserve are only indexed here. They are kept for real recordings (F12, phone.py make 2).

usage: python3 tests/v4.py run | show      add "rehearsal" for 40 old clips against 1,000 tracks
       python3 tests/v4.py sound | heard   F14: is recorded sound of the track that v4 named in each query of F11 (retrace.same_sound)?
"""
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
import phone
import retrace as R
import scale

HERE, SR = scale.HERE, R.SR
STORES = sorted((HERE / "data/scale").glob("*.pkl"))
ASKED = 400


def whole(stores=None):
    """One index of all 7,989 tracks, or of the given stores."""
    index = scale.Shard(cap=R.CAP)
    for store in stores or STORES + [HERE / "data/reserve/15.pkl"]:
        for r in pickle.loads(store.read_bytes()):
            index.add(r["clip"], r["keys"], r["dur"], r["peaks"])
    return index.build()


def reserve():
    new = sorted((HERE / "data/fma_small_rest").glob("*.mp3"))
    random.Random(2).shuffle(new)
    return new[-scale.RESERVE:]


def usable(x):
    return x is not None and len(x) >= 29 * SR and np.abs(x).max() > 0.01


def make(z, sound=False):
    """The index entry of one clip and its three queries. sound: the clip and the queries as audio instead."""
    i, f = z
    x = fresh.decode(f)
    if not usable(x):
        return None
    p, rng, j = R.peaks(R.cqt(x)), random.Random(f"F11 {f.stem}"), i // 4
    key, *rest = R.triplets(*p)
    ref = {"clip": f.stem, "peaks": p, "keys": (key, *(r.astype(np.float32) for r in rest)), "dur": len(x) / SR}
    if i >= ASKED:
        return ref, []
    kind, v = (("speed", 1.0), ("speed", rng.choice(bench.MEASURED)), ("tempo", (0.9, 1.1, 1.2)[j % 3]), ("pitch", (-2, 2, 4)[j % 3]))[i % 4]
    q = np.asarray(bench.make_query(x, kind, v, rng)[0], np.float32)
    room = lambda y, n: phone.room(y, np.random.default_rng([11, i, n]))
    asked = [("phone", kind, v, room(q, 0)), ("clean", kind, v, bench.mp3(0.9 * q / (np.abs(q).max() + 1e-9), 128))]
    if i % 2:
        kind, v = fresh.HARD[i // 2 % 3]
        asked.append(("hard", kind, v, fresh.ask(x, kind, v)[0]))
    else:
        kind, v = fresh.TIME[i // 2 % 7]
        asked.append(("time", kind, v, room(fresh.ask(x, kind, v)[0], 1)))
    assert all(np.isfinite(y).all() for *_, y in asked), f.stem
    if sound:
        return x, asked
    return (ref,
            [{"clip": f.stem, "set": s, "cond": k, "value": v, "query": R.peaks(R.cqt(y), R.QUERY_PER_S), "dur": len(y) / SR} for s, k, v, y in asked])


def junk(i):
    """10 s without music, through the room."""
    rng, t = np.random.default_rng([11, 999, i]), np.arange(10 * SR) / SR
    kind = ("speech", "room noise", "beeps", "hum")[i % 4]
    if kind == "speech":
        at = rng.integers(len(fresh.SPEECH) - 10 * SR)
        x = fresh.SPEECH[at: at + 10 * SR]
    elif kind == "room noise":
        x = np.cumsum(rng.standard_normal(10 * SR)) * 0.01 + rng.standard_normal(10 * SR) * 0.1
        x -= np.convolve(x, np.ones(400) / 400, "same")
    elif kind == "beeps":
        x = sum(np.sin(2 * np.pi * f * t) * (((t + rng.uniform(0, 1)) % p) < 0.08) for f, p in zip(rng.uniform(300, 3000, 3), rng.uniform(0.15, 1.2, 3)))
    else:
        x = sum(np.sin(2 * np.pi * 50 * h * t + rng.uniform(0, 6)) / h ** 0.7 for h in range(1, 40)) + 0.3 * rng.standard_normal(len(t))
    y = phone.room(np.asarray(x, float), rng)
    return {"clip": "", "set": "junk", "cond": kind, "value": None, "query": R.peaks(R.cqt(y), R.QUERY_PER_S), "dur": 10.0}


def one_shard(q):
    """What both rules say about one query on the shard in memory: v3's first track, v4's TOP tracks. Own track hidden,
    and once more with it if it is in this shard."""
    I = scale.INDEX
    own, out = I.names.index(q["clip"]) if q["clip"] in I.names else -1, {}
    for name, hide in (("hidden", own), ("own", -1)):
        if name == "own" and own < 0:
            continue
        I.hide = hide
        for rule, f in (("v3", R.identify), ("v4", R.recognise)):
            c = f(I, q["query"], q["dur"])
            c = c[:1] if rule == "v3" else c
            if name == "own":
                c = [a for a in c if a["track"] == own]
            out[f"{rule} {name}"] = [[I.names[a["track"]], a["score"], round(a["strict"], 6), round(a["coverage"], 6), a["inside"], a["verdict"]] for a in c]
    return out


def answers(queries, stores):
    """Both rules on one index made of all stores: the tracks with most votes over all shards, then each rule's own choice."""
    parts = [[] for _ in queries]
    for store in stores:
        t0, scale.INDEX = time.time(), scale.load(store)
        with mp.get_context("fork").Pool(scale.WORKERS) as pool:
            for p, r in zip(parts, pool.map(one_shard, queries, chunksize=2)):
                p.append(r)
        print(f"  {store.stem}: {time.time() - t0:.0f} s", flush=True)
    seconds = sum(r["dur"] for s in stores for r in pickle.loads(s.read_bytes()))
    return [{k: q[k] for k in q if k != "query"} | {"seconds": seconds} | {k: sum((r.get(k, []) for r in p), []) for k in ("v3 hidden", "v3 own", "v4 hidden", "v4 own")} for q, p in zip(queries, parts)]


def says(r, rule, hidden):
    """The answer of a rule for one row: [track, votes, strict, coverage, inside, verdict], or None if it names nothing."""
    c = sorted(r[f"{rule} hidden"] + ([] if hidden else r[f"{rule} own"]), key=lambda a: -a[1])
    if rule == "v4":                                        # a shard is a small index, so v3's part of the certificate is redone here
        sure = says(r, "v3", hidden)
        c = [a[:5] + ["certified" if sure and sure[5] == "certified" and sure[0] == a[0] and a[2] >= R.STRICT else "found"] for a in c[:R.TOP] if a[5] != "none"]
        return max(c, key=lambda a: (a[5] == "certified", (a[3] - R.FOUND[1]) * a[4]), default=None)
    ok = c and c[0][1] >= R.VOTES + math.log2(r["seconds"] / R.VOTES_AT) and c[0][4] >= R.INSIDE and c[0][3] >= R.PARTIAL_COVER
    return c[0][:5] + ["certified" if c[0][2] >= R.STRICT else "partial"] if ok else None


def run(name="F11"):
    fresh.SPEECH = fresh.espeak()
    files = scale.clips()[:40] if name == "rehearsal" else reserve()
    with mp.get_context("fork").Pool(scale.WORKERS) as pool:
        made = [m for m in pool.map(make, list(enumerate(files)), chunksize=1) if m]
        queries, stores = [q for _, qs in made for q in qs] + pool.map(junk, range(12 if name == "rehearsal" else 100)), STORES[:2]
    if name != "rehearsal":
        scale.write(HERE / "data/reserve/15.pkl", pickle.dumps([ref for ref, _ in made]))
        stores = STORES + [HERE / "data/reserve/15.pkl"]
    print(f"{len(made)} clips usable, {len(queries)} queries, {len(stores)} shards", flush=True)
    (HERE / f"results/v4_{name}.json").write_text(json.dumps(answers(queries, stores)))


def bound(k, n, high=True):
    from scipy.stats import beta
    return beta.ppf(0.95, k + 1, n - k) if high else (beta.ppf(0.05, k, n - k + 1) if k else 0.0)


def show(name="F11", rows=None):
    rows, meta = rows or json.loads((HERE / f"results/v4_{name}.json").read_text()), scale.titles()
    t = lambda c: "{0}, {1}".format(*meta[c])[:50] + f" [{c}]"
    print("right answers, own track in the index    v3 first  v3 answers  v3 certifies |  v4 answers (lower bound)  v4 certifies")
    for s in dict.fromkeys(r["set"] for r in rows if r["clip"]):
        for cond in [None] + sorted({r["cond"] for r in rows if r["set"] == s}):
            g = [r for r in rows if r["set"] == s and cond in (None, r["cond"])]
            first = sum(bool(r["v3 own"]) and r["v3 own"][0][1] > max((a[1] for a in r["v3 hidden"]), default=0) for r in g)
            a = {rule: [v for r in g for v in [says(r, rule, False)] if v and v[0] == r["clip"]] for rule in ("v3", "v4")}
            sure = {rule: sum(v[5] == "certified" for v in a[rule]) for rule in a}
            n = len(g)
            print(f"  {s if cond is None else '   ' + cond:<18} {n:>4} queries {first / n:>12.1%} {len(a['v3']) / n:>10.1%} {sure['v3'] / n:>12.1%}  | {len(a['v4']) / n:>9.1%} ({bound(len(a['v4']), n, False):.1%}) {sure['v4'] / n:>18.1%}")
    d = np.array([[(says(r, rule, False) or [0])[0] == r["clip"] for rule in ("v4", "v3")] for r in rows if r["set"] == "phone"], float)
    if len(d):
        d = d[:, 0] - d[:, 1]
        print(f"phone, right answers of v4 minus v3: {d.mean():+.1%}, lower bound {np.quantile(np.random.default_rng(0).choice(d, (10000, len(d))).mean(1), 0.05):+.1%}")
    old, clips, clips_n = {}, {f.stem: f for f in scale.clips() + reserve()}, len({r["clip"] for r in rows if r["clip"]})
    def shared(a, b):
        if (a, b) not in old:
            x, y = fresh.decode(clips[a]), fresh.decode(clips[b])
            old[a, b] = max(judge.steady(x, y)[0], judge.steady(y, x)[0])
        return old[a, b]
    print("\nwrong answers")
    for rule in ("v3", "v4"):
        for hidden in (True, False):
            w = [(r, v, shared(r["clip"], v[0]) if r["clip"] else 0.0) for r in rows for v in [says(r, rule, hidden)] if v and v[0] != r["clip"]]
            real = [x for x in w if x[2] <= 0.07]
            print(f"  {rule}, own track {'hidden' if hidden else 'in the index'}: {len(w)} of {len(rows)}, {len(w) - len(real)} of them share sound with the query's clip; "
                  f"wrong {len(real)}, from {len({r['clip'] for r, *_ in real if r['clip']})} of {clips_n} clips and {sum(not r['clip'] for r, *_ in real)} without music; certified {sum(v[5] == 'certified' for _, v, _ in real)}")
            for r, v, sh in w:
                print(f"      {v[5]}, coverage {v[3]:.2f}, strict {v[2]:.2f}, votes {v[1]}, peaks {v[4]}, shared {sh:.2f}: {r['set']} {r['cond']} {r['value'] or ''} {t(r['clip']) if r['clip'] else ''} -> {t(v[0])}")


def hear(r, y, path):
    """v4's answer to the query with audio y, own track in the index and hidden: the track it names, and same_sound of the two."""
    said = [says(r, "v4", hidden) for hidden in (False, True)]
    return {k: r[k] for k in ("clip", "set", "cond", "value")} | {"named": [v and v[0] for v in said], "same": [R.same_sound(np.asarray(y, np.float32), fresh.decode(path[v[0]])) if v else 0.0 for v in said]}


def laid(q, r):
    """same_sound() of q and r for the best line-up there is, also one that recognise() does not call found."""
    index = R.Index(cap=R.CAP)
    index.add_audio("", r)
    c = [c for c in R.recognise(index.build(), R.peaks(R.cqt(q), R.QUERY_PER_S), len(q) / R.SR) if c["pieces"]]
    return R._locked(q, r, max(c[0]["pieces"], key=lambda w: w["end"] - w["start"])) if c else 0.0


def _hear(z):
    asked = make(z[:2], sound=True)[1]
    assert [(r["set"], r["cond"]) for r in z[2]] == [a[:2] for a in asked]
    return [hear(r, a[3], z[3]) for r, a in zip(z[2], asked)]


def sound():
    """Makes the queries of F11 once more, as audio, and asks same_sound about the track that v4 named there."""
    fresh.SPEECH = fresh.espeak()
    rows, path = json.loads((HERE / "results/v4_F11.json").read_text()), {f.stem: f for f in scale.clips() + reserve()}
    jobs = [(i, f, [r for r in rows if r["clip"] == f.stem], path) for i, f in enumerate(reserve()[:ASKED])]
    with mp.get_context("fork").Pool(scale.WORKERS) as pool:
        out = [r for o in pool.map(_hear, [j for j in jobs if j[2]], chunksize=1) for r in o]
    (HERE / "results/v6_F14.json").write_text(json.dumps(out))


def heard(rows=None):
    rows, meta = rows or json.loads((HERE / "results/v6_F14.json").read_text()), scale.titles()
    kind = lambda r: f"{r['set']}: " + ("tempo or pitch" if r["cond"] in ("tempo", "pitch") else "as it is, faster or slower" if r["cond"] in ("speed", "as it is") else r["cond"])
    print("right track named, own track in the index      asked   named   same sound, of all asked (lower bound)   median of same_sound")
    for name in dict.fromkeys(map(kind, rows)):
        g = [r for r in rows if kind(r) == name]
        n, own = len(g), [r["same"][0] for r in g if r["named"][0] == r["clip"]]
        ok = sum(v >= R.SAME for v in own)
        print(f"  {name:<42} {n:>6} {len(own) / n:>8.1%} {ok / n:>8.1%} ({bound(ok, n, False):.1%}) {np.median(own or [0]):>24.2f}")
    path = {f.stem: f for f in scale.clips() + reserve()}
    for k, how in enumerate(("in the index", "hidden")):
        w = [r for r in rows if r["named"][k] and r["named"][k] != r["clip"]]
        loud = [(r, max(judge.steady(x, y)[0], judge.steady(y, x)[0])) for r in w if r["same"][k] >= R.SAME for x, y in [[fresh.decode(path[c]) for c in (r["clip"], r["named"][k])]]]
        print(f"own track {how}: another track named {len(w)} times, same sound {len(loud)} times, and {sum(s <= 0.07 for _, s in loud)} of these share no sound with the query's clip")
        for r, s in loud:
            print(f"    {r['same'][k]:.2f}, shared {s:.2f}: {r['set']} {r['cond']} {r['value'] or ''} " + " -> ".join("{0}, {1}".format(*meta[c])[:50] + f" [{c}]" for c in (r["clip"], r["named"][k])))


if __name__ == "__main__":
    {"run": run, "show": show, "sound": sound, "heard": heard}[sys.argv[1]](*(["rehearsal"] if "rehearsal" in sys.argv else []))
