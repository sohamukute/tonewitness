#!/usr/bin/env python3
"""F9: does v3 certify another take of a song? Live, demo and acoustic takes against studio takes, from FMA.

usage: python3 tests/takes.py pick       the pairs, to results/takes/takes_pairs.json; the clips to fetch, to results/takes/takes_fetch.txt
       python3 -I data/fetch_fma.py data/fma_takes results/takes/takes_fetch.txt
       python3 tests/takes.py run        every pair, to results/takes/takes.json
       python3 tests/takes.py show
"""
import csv
import io
import json
import multiprocessing as mp
import re
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np

import fresh
import judge
import retrace as R
import scale

HERE, SR = scale.HERE, R.SR
RULE = sys.argv[2] if len(sys.argv) > 2 else "v3"
PAIRS, OUT = HERE / "results/takes/takes_pairs.json", HERE / f"results/takes/takes{'' if RULE == 'v3' else '_' + RULE}.json"
TAKE = re.compile(r"\blive\b|\bunplugged\b|\bsessions?\b|\bin concert\b|\bacoustic\b|\bdemo\b", re.I)
MIX = re.compile(r"mix|instrumental|dub|edit|remaster|version|no vocals|vip|bootleg|cover", re.I)
PER_ARTIST, LENGTHS, SHARED = 3, 0.1, 0.2


def on_disk():
    return {f.stem: f for d in ("fma_small", "fma_small_rest", "fma_takes") for f in (HERE / "data" / d).glob("*.mp3")}


def pick():
    with zipfile.ZipFile(HERE / "data/dl_fma_metadata/fma_metadata.zip") as z, z.open("fma_metadata/tracks.csv") as f:
        rows = csv.reader(io.TextIOWrapper(f, "utf-8"))
        head = list(zip(next(rows), next(rows)))
        at = [head.index(k) for k in (("artist", "name"), ("track", "title"), ("album", "title"), ("track", "duration"))]
        meta = {r[0].zfill(6): [r[i].strip() for i in at] for r in rows if r[0].isdigit()}
    have = {k for k, f in on_disk().items() if f.parent.name != "fma_takes"}
    reserve = have - {f.stem for f in scale.clips()}
    length = lambda k: int(meta[k][3] or 0)
    songs = defaultdict(list)
    for k, (artist, title, *_) in meta.items():
        c = scale.core(re.sub(r"\bunplugged\b|\bsessions?\b", "", title.lower()))
        if len(c) >= 4 and artist.lower() not in ("", "various artists", "unknown") and not MIX.search(title):
            songs[artist.lower(), c].append(k)
    pairs = []
    for g in songs.values():
        takes = [k for k in g if TAKE.search(meta[k][1]) or TAKE.search(meta[k][2])]
        plain = [k for k in g if k not in takes]
        if takes and plain:
            a = takes[0]
            b = min(plain, key=lambda k: (k not in have, abs(length(k) - length(a))))
            if 0 < abs(length(a) - length(b)) <= LENGTHS * length(b):
                pairs.append((abs(length(a) - length(b)) / length(b), a, b))
    seen, out = Counter(), []
    for _, a, b in sorted(pairs, key=lambda p: p[0]):
        artist = meta[a][0].lower()
        if seen[artist] < PER_ARTIST:
            seen[artist] += 1
            out.append((a, b))
    kept = [p for p in out if not reserve & set(p)]
    PAIRS.write_text(json.dumps([{"take": a, "plain": b, "artist": meta[a][0], "take_title": meta[a][1], "take_album": meta[a][2],
                                  "plain_title": meta[b][1], "plain_album": meta[b][2]} for a, b in kept], indent=1, ensure_ascii=False))
    fetch = sorted({k for p in kept for k in p} - have)
    (HERE / "results/takes/takes_fetch.txt").write_text("\n".join(fetch) + "\n")
    print(f"{len(out)} pairs; {len(out) - len(kept)} touch the reserve and are dropped; {len(kept)} left, {len({meta[a][0].lower() for a, _ in kept})} artists; {len(fetch)} clips to fetch")


def chroma(x):
    """Four frames a second of 12 pitch classes, each frame centred and scaled to length 1."""
    p = 10 ** (R.cqt(x) / 20)
    c = np.zeros((12, p.shape[1]))
    np.add.at(c, np.round(np.arange(R.NB) / 3).astype(int) % 12, p)
    c = c[:, :c.shape[1] // 25 * 25].reshape(12, -1, 25).mean(2).T
    c -= c.mean(1, keepdims=True)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)


def passage(a, b, off=0.5):
    """Do two clips play the same passage, in any key and at half to double tempo? Score of the best local alignment."""
    s = np.stack([a @ np.roll(b, k, axis=1).T for k in range(12)]) - off
    d = np.zeros((12, len(a) + 2, len(b) + 2))
    for i in range(len(a)):
        d[:, i + 2, 2:] = np.maximum(0, s[:, i] + np.maximum(np.maximum(d[:, i + 1, 1:-1], d[:, i, 1:-1]), d[:, i + 1, :-2]))
    return float(d.max())


SAME, EXCERPTS = 14.8, ((0, 10), (10, 10), (20, 10), (0, 30))  # the bar for passage(); start and length of the queries, s


def job(p):
    x = {k: fresh.decode(DISK[p[k]]) for k in ("take", "plain")}
    if any(v is None or len(v) < 29 * SR or np.abs(v).max() <= 0.01 for v in x.values()):
        return p | {"usable": False}
    a, b = x["take"], x["plain"]
    out = p | {"usable": True, "shared": max(judge.steady(a, b)[0], judge.steady(b, a)[0]), "passage": passage(chroma(a), chroma(b)), "answers": []}
    for q, r in (("take", "plain"), ("plain", "take")):
        peaks = R.peaks(R.cqt(x[r]))
        idx = R.Index(cap=R.CAP)
        idx.add(p[r], R.triplets(*peaks), len(x[r]) / SR, peaks)
        idx.build()
        for t, d in EXCERPTS:
            y = x[q][t * SR:(t + d) * SR]
            c = scale.RULES[RULE](idx, R.peaks(R.cqt(y), R.QUERY_PER_S), len(y) / SR)
            c = c[0] if c else {"verdict": "none"}
            out["answers"].append({"query": q, "start": t, "length": d} | {k: c.get(k, 0) for k in ("verdict", "score", "strict", "coverage", "inside", "speed", "semitones")})
    return out


def run():
    global DISK
    DISK = on_disk()
    with mp.get_context("fork").Pool(scale.WORKERS) as pool:
        OUT.write_text(json.dumps(pool.map(job, json.loads(PAIRS.read_text()), chunksize=2)))


def show():
    from scipy.stats import beta
    rows = json.loads(OUT.read_text())
    ok = [r for r in rows if r["usable"]]
    one, n = [r for r in ok if r["shared"] > SHARED], [r for r in ok if r["shared"] <= SHARED]
    name = lambda r: f"{r['artist']}, {r['take_title']} [{r['take_album']}] {r['take']} | {r['plain_title']} [{r['plain_album']}] {r['plain']}"
    top = lambda r: max(r["answers"], key=lambda a: (a["verdict"] == "certified", a["strict"]))
    line = lambda r: "certified {} of 8, highest strict {:.2f} at {} votes, speed {:.3f}, {:+.2f} semitones; shared {:.2f}, passage {:.1f}: ".format(
        sum(a["verdict"] == "certified" for a in r["answers"]), *(top(r)[k] for k in ("strict", "score", "speed", "semitones")), r["shared"], r["passage"]) + name(r)
    print(f"{len(rows)} pairs, {len(rows) - len(ok)} unusable, {len(one)} share sound (one take released twice, or a mix of it):")
    for r in one:
        print("  " + line(r))
    bad = [r for r in n if any(a["verdict"] == "certified" for a in r["answers"])]
    passages = [r for r in n if r["passage"] > SAME]
    print(f"\ncounted: {len(n)} pairs, {len({r['artist'].lower() for r in n})} artists; both clips play the same passage in {len(passages)} (needed: 50)")
    print(f"certified: {len(bad)} pairs (95% bound {beta.ppf(0.95, len(bad) + 1, len(n) - len(bad)):.1%} per pair); among those with the same passage {sum(r in passages for r in bad)} of {len(passages)}")
    for r in bad:
        print("  " + line(r))
    for label, g in (("all counted pairs", n), ("same passage", passages)):
        for d in (10, 30):
            a = [a for r in g for a in r["answers"] if a["length"] == d]
            v = np.sort([x["score"] for x in a])[::-1]
            print(f"  {label}, {d} s: {len(a)} queries, {dict(Counter(x['verdict'] for x in a))}; votes p99 {np.quantile(v, .01 * 99):.0f}, highest {v[:4].tolist()}; "
                  f"highest strict with enough votes {np.round(sorted((x['strict'] for x in a if x['score'] >= R.VOTES), reverse=True)[:5], 2).tolist()}")
    near = sorted((r for r in n if r not in bad), key=lambda r: -max(a["score"] for a in r["answers"]))[:8]
    print("\nmost votes without a certificate:")
    for r in near:
        a = max(r["answers"], key=lambda a: a["score"])
        print(f"  {a['score']} votes, coverage {a['coverage']:.2f}, strict {a['strict']:.2f}, speed {a['speed']:.3f}, {a['semitones']:+.2f} semitones; shared {r['shared']:.2f}, passage {r['passage']:.1f}: {name(r)}")


if __name__ == "__main__":
    {"pick": pick, "run": run, "show": show}[sys.argv[1]]()
