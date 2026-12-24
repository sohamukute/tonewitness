#!/usr/bin/env python3
"""Runs F6 and F7: fresh twins, and every clip against every other.

Usage: python3 tests/scale.py twins [MS]
       python3 tests/scale.py run [CLIPS]    CLIPS: a rehearsal on so many old clips, up to 600
       python3 tests/scale.py show [scale_rehearsal]

In F7 each clip is queried once under one standard edit, with its own track hidden and then not. The index is split
into shards of 500 clips, so the best wrong track of the first j shards is the result for an index of 500·j.
Fingerprints are kept in data/scale and answers in results/scale, one file per shard. Only one shard is in memory
at a time, and a stopped run goes on where it was.
"""
import csv
import io
import json
import math
import multiprocessing as mp
import pickle
import random
import re
import sys
import time
import zipfile
from collections import Counter

import fresh  # first: it limits every worker to one thread
import numpy as np
import retrace as R
from fresh import HERE, STANDARD, WORKERS

SHARD, RESERVE = 500, 500


RULES = {"v3": R.identify, "v4": R.recognise}


class Shard(R.Index):
    """An index that can hide one track, so a clip meets everything but itself."""
    hide = -1

    def lookup(self, key, common=None):
        qi, ei = super().lookup(key, common)
        keep = self.track[ei] != self.hide
        return qi[keep], ei[keep]


def clips():
    """All old clips and all new ones but the reserve, in the seeded order of fresh.clips."""
    new = sorted((HERE / "data/fma_small_rest").glob("*.mp3"))
    random.Random(2).shuffle(new)
    old = sorted((HERE / "data/fma_small").glob("*.mp3"))
    return new[:-RESERVE] + old


def prepare(z):
    """Fingerprint of one clip and the peaks of its one query."""
    i, f = z
    x = fresh.decode(f)
    if x is None or len(x) < 29 * R.SR or np.abs(x).max() <= 0.01:
        return None
    p, (kind, v) = R.peaks(R.cqt(x)), STANDARD[i % len(STANDARD)]
    q, _ = fresh.ask(x, kind, v)
    key, *rest = R.triplets(*p)
    return {"clip": f.stem, "cond": kind, "value": v, "peaks": p, "keys": (key, *(r.astype(np.float32) for r in rest)),
            "dur": len(x) / R.SR, "query": R.peaks(R.cqt(q), R.QUERY_PER_S), "query_dur": len(q) / R.SR}


def brief(c):
    c = c[0] if c else None
    return c and [INDEX.names[c["track"]], c["score"], round(c["strict"], 3), round(c["coverage"], 3), c["inside"]]


def job(q):
    """One query against the shard in memory, its own track hidden. If the track is in this shard, once more with it."""
    own = INDEX.names.index(q["clip"]) if q["clip"] in INDEX.names else -1
    INDEX.hide = own
    out = {k: q[k] for k in ("clip", "cond", "value")} | {"wrong": brief(R.identify(INDEX, q["query"], q["query_dur"]))}
    if own >= 0:
        INDEX.hide = -1
        out["own"] = brief(R.identify(INDEX, q["query"], q["query_dur"]))
    return json.dumps(out)


def load(store):
    """The index of one stored shard."""
    idx = Shard(cap=R.CAP)
    for r in pickle.loads(store.read_bytes()):
        idx.add(r["clip"], r["keys"], r["dur"], r["peaks"])
    return idx.build()


def write(path, data):
    """Whole or not at all, so a stopped run leaves no half file."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(path)


def run(limit=None):
    global INDEX
    t0, ctx, name = time.time(), mp.get_context("fork"), "scale" if limit is None else "scale_rehearsal"
    files = list(enumerate(clips()[-(limit or 0):]))  # a rehearsal takes the last ones: old clips
    shards = [(HERE / f"data/{name}/{j // SHARD:02d}.pkl", HERE / f"results/{name}/{j // SHARD:02d}.jsonl", files[j: j + SHARD])
              for j in range(0, len(files), SHARD)]
    for store, _, part in shards:
        if not store.exists():
            with ctx.Pool(WORKERS) as pool:
                write(store, pickle.dumps([r for r in pool.imap(prepare, part, chunksize=4) if r], protocol=5))
            print(f"prepared {store.name}, {time.time() - t0:.0f} s", flush=True)
    queries = [{k: r[k] for k in ("clip", "cond", "value", "query", "query_dur")} for store, *_ in shards for r in pickle.loads(store.read_bytes())]
    for store, answers, _ in shards:
        if not answers.exists():
            INDEX = load(store)
            with ctx.Pool(WORKERS) as pool:
                write(answers, "\n".join(pool.imap(job, queries, chunksize=16)).encode())
            print(f"answered {answers.name}: {len(queries)} queries against {len(INDEX.names)} clips, {time.time() - t0:.0f} s", flush=True)
    print(f"done, {time.time() - t0:.0f} s")


def answers(name):
    """One record per clip, with the best wrong track of every shard."""
    rows = {}
    for f in sorted((HERE / f"results/{name}").glob("*.jsonl")):
        for r in map(json.loads, f.read_text().split("\n")):
            row = rows.setdefault(r["clip"], {**r, "wrong": []})
            row["wrong"].append(r["wrong"])
            row.update({"own": r["own"]} if "own" in r else {})
    return list(rows.values())


def titles():
    """FMA track id -> (artist, title), read from the metadata zip."""
    with zipfile.ZipFile(HERE / "data/dl_fma_metadata/fma_metadata.zip") as z, z.open("fma_metadata/tracks.csv") as f:
        rows = csv.reader(io.TextIOWrapper(f, "utf-8"))
        head = list(zip(next(rows), next(rows)))
        a, t = head.index(("artist", "name")), head.index(("track", "title"))
        return {r[0].zfill(6): (r[a].strip(), r[t].strip()) for r in rows if r[0].isdigit()}


def core(title):
    """A title without brackets and version words."""
    t = re.sub(r"[(\[{].*?[)\]}]", " ", title.lower())
    t = re.sub(r"\b(re)?mix(ed)?\b|\binstrumentals?\b|\blive\b|\bversion\b|\bedit\b|\bdemo\b|\bacoustic\b|\bremaster(ed)?\b|\breprise\b|\bdub\b|\bradio\b|\bextended\b|\boriginal\b", " ", t)
    return re.sub(r"[^\w]+", "", t)


def certified(w, seconds):
    return w is not None and w[1] >= R.VOTES + max(0.0, math.log2(seconds / R.VOTES_AT)) and w[4] >= R.INSIDE and w[2] >= R.STRICT


def show(name="scale"):
    from scipy.stats import beta
    rows, meta = answers(name), titles()
    path = {f.stem: f for f in clips()}
    J, N = len(rows[0]["wrong"]), len(rows)
    total = 30.0 * N
    # copies: every pair with 10 votes or more, and every pair with one artist and one title, settled by waveform
    pairs = {tuple(sorted((r["clip"], w[0]))) for r in rows for w in r["wrong"] if w and w[1] >= 10}
    same = {}
    for r in rows:
        a, t = meta.get(r["clip"], ("", ""))
        if a and core(t):
            same.setdefault((a.lower(), core(t)), []).append(r["clip"])
    twice = {(a, b) for g in same.values() for i, a in enumerate(sorted(g)) for b in sorted(g)[i + 1:]}
    todo = sorted(pairs | twice)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        corr = dict(zip(todo, pool.starmap(fresh.one_master, [(path[a], path[b]) for a, b in todo], chunksize=4)))
    copy = {p for p, c in corr.items() if c > 0.9}
    has_copy = {c for p in copy for c in p}
    print(f"{N} clips; {len(pairs)} pairs with 10+ votes and {len(twice)} pairs with one artist and title checked by waveform: "
          f"{len(copy)} copies, {len(has_copy)} clips have one ({len(has_copy) / N:.2%})")
    for p in sorted(copy, key=lambda p: -corr[p])[:12]:
        print(f"  copy {corr[p]:.3f}: " + " | ".join(f"{c} {meta.get(c, ('?', '?'))[0]}, {meta.get(c, ('?', '?'))[1]}" for c in p))
    print("\ncertified pairs that are not copies:")
    bad, seen = {}, set()
    for r in rows:
        for w in r["wrong"]:
            pair = tuple(sorted((r["clip"], w[0]))) if w else None
            if certified(w, total) and pair not in copy:
                (a, t), (b, u) = meta.get(r["clip"], ("?", "?")), meta.get(w[0], ("?", "?"))
                kind = "version" if a.lower() == b.lower() and core(t) == core(u) else "same artist" if a.lower() == b.lower() else "other artist"
                bad.setdefault(kind, set()).add(r["clip"])
                seen.add(pair)
                print(f"  {kind}: {r['clip']} {a}, {t} -> {w[0]} {b}, {u} | {r['cond']} {r['value']} | votes {w[1]}, strict {w[2]}, coverage {w[3]}, waveform {corr.get(pair, 0):.2f}")
    k, n = len(set().union(*(v for t, v in bad.items() if t != "version"))) if bad else 0, N - len(has_copy)
    print(f"  {len(seen)} pairs. Clips by kind: { {t: len(v) for t, v in bad.items()} }")
    print(f"\nwrong recording certified: {k} of {n} clean clips (95% bound {beta.ppf(0.95, k + 1, n - k):.3%})")
    ok = [r for r in rows if r["clip"] not in has_copy]
    best = lambda r, j: max((w[1] for w in r["wrong"][:j] if w), default=0)
    print("\nindex size: best wrong votes p50 p99 p99.9 max | highest strict coverage among wrong tracks with enough votes (copies out)")
    for j in [j for j in (1, 2, 4, 8, 15) if j <= J]:
        s = np.array([best(r, j) for r in ok])
        need = R.VOTES + math.log2(j)
        c = [w[2] for r in ok for w in r["wrong"][:j] if w and w[1] >= need and w[4] >= R.INSIDE]
        print(f"  {j * SHARD:>5}: {np.median(s):.0f} {np.quantile(s, .99):.0f} {np.quantile(s, .999):.0f} {s.max()} | {len(c)} pairs with {need:.1f}+ votes, highest strict {max(c, default=0):.2f}")
    # the right track wins if it beats every wrong one of the whole index; clips with a copy are left out
    first = [bool(r.get("own")) and r["own"][0] == r["clip"] and r["own"][1] > best(r, J) for r in ok]
    cert = [f and certified(r["own"], total) for f, r in zip(first, ok)]
    print(f"\nright track first {np.mean(first):.2%}; certified {np.mean(cert):.2%} of {len(ok)} (lower bound {beta.ppf(0.05, sum(cert), len(cert) - sum(cert) + 1):.2%})")
    by = {}
    for r, f, c in zip(ok, first, cert):
        by.setdefault((r["cond"], r["value"]), []).append((f, c))
    print("  by edit (first, certified, n): " + "; ".join(f"{c[0]} {c[1] or ''} {np.mean([x[0] for x in by[c]]):.0%} {np.mean([x[1] for x in by[c]]):.0%} {len(by[c])}" for c in STANDARD if c in by))
    hub = Counter(max((w for w in r["wrong"] if w), key=lambda w: w[1])[0] for r in ok if best(r, J) >= 10)
    print(f"  wrong first choices with 10+ votes: {sum(hub.values())}; tracks behind most of them: {hub.most_common(5)}")


def twin(z):
    from test_retrace import song
    fam, lead, again, rule = z
    rng = np.random.default_rng(20000 + fam)
    same = dict(key=int(rng.integers(12)), bpm=float(rng.uniform(85, 140)), prog=[int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)], lead_amp=lead, again=again)
    idx, refs, out = R.Index(cap=R.CAP), [song(100000 + 10 * fam + i, dur=34, **same) for i in range(4)], []
    for i, x in enumerate(refs):
        idx.add_audio(str(i), x)
    idx.build()
    for dur in (10, 30):
        q = song(200000 + fam, dur=dur, **same)
        c = RULES[rule](idx, R.peaks(R.cqt(np.asarray(q, np.float32)), R.QUERY_PER_S), len(q) / R.SR)
        out.append((lead, dur, c[0]["verdict"] if c else "none", c[0]["strict"] if c else 0.0, max(abs(np.corrcoef(q, x[:len(q)])[0, 1]) for x in refs)))
    return out


def twins(again=None, rule="v3"):
    """again: the backing is played anew, its timing spread by so many ms (see song). Without it all twins share one backing."""
    with mp.get_context("fork").Pool(WORKERS) as pool:
        r = sum(pool.map(twin, [(f, lead, again if again is None else int(again) / 1000, rule) for f in range(200) for lead in (0.3, 0.0)], chunksize=1), [])
    for lead, label in ((0.3, "with a melody"), (0.0, "without")):
        for dur in (10, 30):
            v = [x for x in r if x[:2] == (lead, dur)]
            s, w = np.sort([x[3] for x in v])[::-1], np.array([x[4] for x in v])
            print(f"{rule}, backing {'shared' if again is None else f'played again, {again} ms'}, {dur} s queries, twins {label}: {dict(Counter(x[2] for x in v))} of {len(v)}, "
                  f"highest strict {np.round(s[:5], 2).tolist()}; waveforms correlate {np.median(w):.2f} at the median, above 0.9 in {(w > 0.9).sum()}", flush=True)


if __name__ == "__main__":
    {"twins": lambda: twins(*sys.argv[2:]), "run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else None),
     "show": lambda: show(*sys.argv[2:])}[sys.argv[1]]()
