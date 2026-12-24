#!/usr/bin/env python3
"""Every system answers the same queries, on clips no rule was tuned on. The pass lines were written before the first run.

Usage: python3 tests/fresh.py run dev|A SYSTEMS     SYSTEMS: comma list of v3 v2 pair pair1d pair2d chroma chroma1d
       python3 tests/fresh.py show dev|A
       python3 tests/fresh.py clock dev|A

dev is a rehearsal on the 600 old clips. A is 1,100 clips of data/fma_small_rest: 300 indexed and queried,
200 indexed only, 600 never indexed and queried once each. After its edit every query passes an MP3 encoder at
128 kbps, so no query shares samples with the index. Queries depend only on the clip and the edit, so systems
can run in separate processes. Results: results/fresh_SET_SYSTEM.jsonl.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv
import json
import math
import multiprocessing as mp
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import correlate, fftconvolve

import bench
import retrace as R
from retrace import SR

HERE = Path(__file__).resolve().parents[1]
WORKERS = 14
bench.MEASURED = [float(r["alpha"]) for r in csv.DictReader(open(HERE / "tests/speed_ratios_v2.csv"))
                  if not r["drop"] and 0.6 < float(r["alpha"]) < 1.7]
STANDARD = bench.CONDITIONS
TIME = [(k, None) for k in ("cut", "loop 2 s", "loop 4 s", "shuffle 1 s", "stutter 0.5 s", "ramp 5%", "ramp 10%")]
HARD = [("speech 0 dB", None), ("reverb 2 s", None), ("slowed + reverb", 0.85)]
GRID = [("speed", 1.0), ("speed", 1.122), ("speed", 1.25), ("measured", None), ("speed+phone", 1.14),
        ("tempo", 0.9), ("tempo", 1.1), ("tempo", 1.2), ("pitch", -2), ("pitch", 2), ("pitch", 4)]
# the slow grids answer fewer conditions; every system answers all the negatives
ASKED = {"v3": STANDARD + TIME + HARD, "pair2d": GRID, "chroma1d": GRID[:5] + [("tempo", 1.1), ("pitch", 2)]}
SPEEDS = np.r_[1.0, np.exp(np.arange(math.log(0.76), math.log(1.46), math.log(1.03)))]
TEMPOS, PITCHES = np.exp(np.arange(-4, 6) * math.log(1.05)), np.arange(-5, 6)


def clips(name):
    """(indexed and queried, indexed only, queried only), fixed by a seed."""
    if name == "dev":
        f = sorted((HERE / "data/fma_small").glob("*.mp3"))
        random.Random(1).shuffle(f)
        return f[:50], f[50:500], f[500:600]
    f = sorted((HERE / "data/fma_small_rest").glob("*.mp3"))
    random.Random(2).shuffle(f)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        f = [g for g, ok in zip(f[:1130], pool.map(usable, f[:1130], chunksize=8)) if ok][:1100]
    return f[:300], f[300:500], f[500:1100]


def usable(f):
    x = decode(f)
    return x is not None and len(x) >= 29 * SR and np.abs(x).max() > 0.01


def decode(f):
    try:
        return R.decode(f)
    except subprocess.CalledProcessError:
        return None


def rms(x):
    return np.sqrt(np.mean(np.square(x))) + 1e-12


def reverb(x, tail=2.0, wet=0.5):
    """Simulated room: exponentially decaying noise, 20 ms pre-delay."""
    n = int(tail * SR)
    h = np.random.default_rng(3).standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h[: SR // 50] = 0
    y = fftconvolve(x, h)[: len(x)]
    return (1 - wet) * x / rms(x) + wet * y / rms(y)


def ramp(x, rise):
    """Speed climbs steadily from 1 to 1 + rise over the query."""
    n = int(bench.QUERY_S * SR)
    return np.interp(np.cumsum(1 + rise * np.arange(n) / n), np.arange(len(x)), x)


def ask(x, kind, v):
    """The query for one clip and one edit, and its true (speed, semitones, start) where there is one."""
    rng = random.Random(f"{len(x)}|{x[SR]:.6f}|{kind}|{v}")
    if (kind, v) in STANDARD:
        q, truth = bench.make_query(x, kind, v, rng)
    else:
        s = rng.uniform(0.5, len(x) / SR - 11.5)
        y, truth = x[int(s * SR): int((s + 11) * SR)], None
        part = [y[int(i * SR / 2): int((i + 1) * SR / 2)] for i in range(20)]  # half seconds
        if kind == "cut":
            s2 = (s + 12) % 24
            q = np.r_[y[: 5 * SR], x[int(s2 * SR): int((s2 + 5) * SR)]]
        elif kind.startswith("loop"):
            q = np.tile(y[: int(kind.split()[1]) * SR], 5)[: 10 * SR]
        elif kind.startswith("shuffle"):
            order = list(range(10))
            rng.shuffle(order)
            q = np.concatenate([p for i in order for p in part[2 * i: 2 * i + 2]])
        elif kind.startswith("stutter"):
            q = np.concatenate([p for p in part[:10] for _ in (0, 1)])
        elif kind.startswith("ramp"):
            q = ramp(y, float(kind.split()[1][:-1]) / 100)
        elif kind.startswith("speech"):
            at = rng.randrange(len(SPEECH) - 10 * SR)
            q = y[: 10 * SR] / rms(y[: 10 * SR]) + SPEECH[at: at + 10 * SR] / rms(SPEECH[at: at + 10 * SR])
        elif kind.startswith("reverb"):
            q = reverb(y[: 10 * SR])
        else:
            q = reverb(bench.speed(y[: int(10 * v * SR)], v)[0])
    q = np.asarray(q, np.float32)
    return bench.mp3(0.9 * q / (np.abs(q).max() + 1e-9), 128), truth


def espeak():
    """Ten sentences by four synthetic voices, one after the other."""
    text = ("Today I want to show you how I made this in one evening. First you cut the paper along the line. Then you wait. "
            "Most people stop here, but the best part comes next. Look at the edge and tell me what you see. ") * 2
    wav = [subprocess.run(["espeak-ng", "-v", v, "-s", "170", "--stdout", text], capture_output=True, check=True).stdout
           for v in ("en-us", "en-gb", "es", "hi")]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.concatenate([np.frombuffer(subprocess.run(cmd, input=w, capture_output=True, check=True).stdout, np.float32) for w in wav])


def features(f):
    x = decode(f)
    p = R.peaks(R.cqt(x))
    return f.stem, p, R.triplets(*p), R.pairs(*p), bench.chromaprint(x), len(x) / SR


def pair_search(p, dur, grid):
    """Best (score, track) of the pair hash over a grid of (speed, semitones). Undoing an edit
    only moves the query's peaks, so the grid needs no new spectrogram."""
    t, k, g = p
    best = (0, -1)
    for a, st in grid:
        tq, _, hit = R._hits(PAIR, (t * a, k - 3 * st, g), dur * a)
        for c in R._vote(PAIR, hit, tq, 1):
            best = max(best, (c["score"], c["track"]))
    return best


def answer(system, q, p, dur):
    if system == "v3":
        c = R.identify(TRI3, p, dur)
        if not c:
            return {"track": -1, "score": 0, "verdict": "none"}
        keep = ("track", "score", "verdict", "strict", "coverage", "inside", "speed", "semitones", "ref_start", "kind")
        return {f: round(c[0][f], 4) if isinstance(c[0][f], float) else c[0][f] for f in keep} | {"pieces": len(c[0]["pieces"])}
    if system == "v2":
        r = R.query(TRI2, q)
        c = r["candidates"][0] if r["candidates"] else {"track": -1, "score": 0}
        return {"track": c["track"], "score": c["score"], "certified": [p["track"] for p in r["certificate"] if p["certified"]]}
    if system.startswith("pair"):
        grid = {"pair": [(1.0, 0.0)], "pair1d": [(a, 12 * math.log2(a)) for a in SPEEDS],
                "pair2d": [(a, st) for a in TEMPOS for st in PITCHES]}[system]
        s, r = pair_search(p, dur, grid)
        return {"track": r, "score": s}
    s = np.zeros(len(CHROMA))
    for a in [1.0] if system == "chroma" else SPEEDS:
        s = np.maximum(s, bench.chroma_scores(bench.chromaprint(q if a == 1.0 else bench.speed(q, 1 / a)[0]), CHROMA))
    return {"track": int(s.argmax()), "score": round(float(s.max()), 4)}


def job(z):
    """One clip under one edit, one record per system that is asked this edit."""
    f, role, (kind, v), systems = z
    q, truth = ask(decode(f), kind, v)
    p, out = R.peaks(R.cqt(q), R.QUERY_PER_S), []
    for s in systems:
        t0 = time.perf_counter()
        a = answer(s, q, p, len(q) / SR)
        out.append((s, {"clip": f.stem, "role": role, "cond": kind, "value": v, "true": NAMES.get(f.stem), "edit": truth,
                        "ms": round(1000 * (time.perf_counter() - t0)), **a}))
    return out


def build(name):
    global TRI3, TRI2, PAIR, CHROMA, NAMES, SPEECH
    ctx = mp.get_context("fork")
    pos, dis, neg = clips(name)
    TRI3, TRI2, PAIR, CHROMA, NAMES = R.Index(cap=R.CAP), R.Index(), R.Index(invariant=False, cap=R.CAP), [], {}
    SPEECH = espeak()
    with ctx.Pool(WORKERS) as pool:
        for n, p, tri, pair, chroma, dur in pool.imap(features, pos + dis, chunksize=4):
            NAMES[n] = len(CHROMA)
            TRI3.add(n, tri, dur, p), TRI2.add(n, tri, dur), PAIR.add(n, pair, dur), CHROMA.append(chroma)
    TRI3.build(), TRI2.build(), PAIR.build()
    return pos, neg


def run(name, systems):
    t0, ctx = time.time(), mp.get_context("fork")
    pos, neg = build(name)
    tasks = [(f, "pos", c, [s for s in systems if c in ASKED.get(s, STANDARD)]) for f in pos for c in STANDARD + TIME + HARD]
    tasks = [t for t in tasks if t[3]] + [(f, "neg", STANDARD[i % len(STANDARD)], systems) for i, f in enumerate(neg)]
    random.Random(0).shuffle(tasks)
    print(f"{len(CHROMA)} tracks indexed, {len(tasks)} queries, {time.time() - t0:.0f} s", flush=True)
    files = {s: open(HERE / f"results/fresh_{name}_{s}.jsonl", "w") for s in systems}
    with ctx.Pool(WORKERS) as pool:
        for i, recs in enumerate(pool.imap_unordered(job, tasks, chunksize=2)):
            for s, r in recs:
                files[s].write(json.dumps(r) + "\n")
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    print(f"done, {time.time() - t0:.0f} s")


def clock(name):
    """Milliseconds per query after the spectrogram: one process, nothing else running, 22 queries for every system."""
    pos, _ = build(name)
    systems = ("v3", "v2", "pair", "pair1d", "pair2d", "chroma", "chroma1d")
    recs = [job((f, "pos", c, systems)) for f, c in zip(pos, GRID * 2)]
    ms = {s: float(np.median([r["ms"] for q in recs for t, r in q if t == s])) for s in systems}
    print(f"median ms per query on one core, {len(recs)} queries, {len(CHROMA)} tracks:", {s: round(v) for s, v in ms.items()}, flush=True)
    # larger indexes: every real entry repeated under new track numbers, so each added track costs what a real one does
    global TRI3, PAIR
    small = TRI3, PAIR
    qs = [ask(decode(f), *c)[0] for f, c in zip(pos, GRID)]
    qs = [(q, R.peaks(R.cqt(q), R.QUERY_PER_S), len(q) / SR) for q in qs]
    for k in (1, 4, 16):
        TRI3, PAIR = (grown(i, k) for i in small)
        out = {}
        for s in ("v3", "pair1d", "pair2d"):
            ms = []
            for q in qs:
                t0 = time.perf_counter()
                answer(s, *q)
                ms.append(1000 * (time.perf_counter() - t0))
            grid = {"v3": [(1.0, 0)], "pair1d": [(a, 12 * math.log2(a)) for a in SPEEDS], "pair2d": [(a, st) for a in TEMPOS for st in PITCHES]}[s]
            idx, (t, m, g) = TRI3 if s == "v3" else PAIR, qs[0][1]
            hits = sum(len(idx.lookup(idx.keyfn(t * a, m - 3 * st, g)[0])[0]) for a, st in grid)
            out[s] = f"{np.median(ms):.0f} ms, {hits / 1e6:.2f} M index entries touched"
        print(f"{500 * k} tracks:", out, flush=True)


def grown(idx, k):
    """The same index with every track repeated k times."""
    n, big = len(idx.names), R.Index(idx.invariant, idx.cap)
    for f in ("key", "ta", "ka", "span", "g1", "g2"):
        setattr(big, f, np.repeat(getattr(idx, f), k))
    big.track = np.repeat(idx.track, k) + np.tile(np.arange(k, dtype=np.int32) * n, len(idx.track))
    big.names, big.peaks, big.dur = idx.names * k, idx.peaks * k, np.tile(idx.dur, k)
    return big


def one_master(fa, fb):
    """Correlation of two clips' waveforms at their best alignment, over at least 5 s. Above 0.9: one master."""
    a, b = decode(fa).astype(np.float64), decode(fb).astype(np.float64)
    lag = int(np.abs(correlate(a, b, "full", method="fft")).argmax()) - (len(b) - 1)
    a, b = a[max(lag, 0):], b[max(-lag, 0):]
    n = min(len(a), len(b))
    return 0.0 if n < 5 * SR else float(abs(a[:n] @ b[:n]) / (np.linalg.norm(a[:n]) * np.linalg.norm(b[:n]) + 1e-12))


def _copy(z):
    return z[0], z[1], one_master(*z)


def show(name):
    from scipy.stats import beta
    data = {}
    for s in ("v3", "v2", "pair", "pair1d", "pair2d", "chroma", "chroma1d"):
        f = HERE / f"results/fresh_{name}_{s}.jsonl"
        if f.exists():
            data[s] = [json.loads(line) for line in open(f)]
    pos, dis, neg = clips(name)
    track = [f for f in pos + dis]
    # copies first: every negative against the first choice of every system, by waveform only
    pairs = {(f, track[r["track"]]) for s in data for r in data[s] if r["role"] == "neg" and r["track"] >= 0 for f in neg if f.stem == r["clip"]}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        corr = pool.map(_copy, sorted(pairs), chunksize=4)
    copies = {a.stem: (b.stem, round(c, 3)) for a, b, c in corr if c > 0.9}
    print(f"{len(pairs)} (negative, first choice) pairs checked; highest correlation {max(c for *_, c in corr):.3f}; copies: {copies or 'none'}")
    clean = {s: [r for r in data[s] if r["role"] == "neg" and r["clip"] not in copies] for s in data}
    thr = {s: float(np.quantile([r["score"] for r in clean[s]], 0.99)) for s in data}
    print("thresholds at 1% of", {s: len(clean[s]) for s in data}, "clean negatives:", {s: round(t, 3) for s, t in thr.items()})
    hit = {s: {} for s in data}  # condition -> {clip: found}
    for s in data:
        for r in data[s]:
            if r["role"] == "pos":
                hit[s].setdefault((r["cond"], r["value"]), {})[r["clip"]] = r["track"] == r["true"] and r["score"] > thr[s]
    sure = {"v3": lambda r: r["track"] == r["true"] and r["verdict"] == "certified", "v2": lambda r: r["true"] in r["certified"]}
    print(f"\n{'edit':<20}{'n':>4} | found at 1% false matches: " + " ".join(f"{s:>8}" for s in data) + " | certified: v3, v2 | v3 first, partial")
    for c in STANDARD + TIME + HARD:
        rs = {s: [r for r in data[s] if r["role"] == "pos" and (r["cond"], r["value"]) == c] for s in data}
        n = max(map(len, rs.values()))
        cells = [f"{np.mean(list(hit[s][c].values())):>8.1%}" if c in hit[s] else f"{'':>8}" for s in data]
        cert = [f"{sum(map(sure[s], rs[s]))}/{len(rs[s])}" if rs.get(s) else "" for s in ("v3", "v2")]
        extra = f"{sum(r['track'] == r['true'] for r in rs['v3'])}, {sum(r['verdict'] == 'partial' for r in rs['v3'])}" if rs.get("v3") else ""
        print(f"{c[0] + ' ' + str(c[1] or ''):<20}{n:>4} | {'':<26} " + " ".join(cells) + f" | {cert[0]:>9} {cert[1]:>9} | {extra}")
    for s in ("v3", "v2"):
        if s in data:
            wrong = lambda r: [t for t in ([r["track"]] if s == "v3" and r["verdict"] == "certified" else r.get("certified", [])) if t != r["true"]]
            bad = [r for r in data[s] if wrong(r)]
            real = [r for r in bad if r["clip"] not in copies]
            n = len(clean[s])
            k = len({r["clip"] for r in real if r["role"] == "neg"})
            print(f"{s}: wrong certificates {len(bad)}, of them copies {len(bad) - len(real)}; clean negatives {k} of {n} clips (95% bound {beta.ppf(0.95, k + 1, n - k):.2%})", sorted({(r["clip"], track[t].stem) for r in real for t in wrong(r)}))
    if "v3" in data:
        ok = [r for r in data["v3"] if r["role"] == "pos" and r["edit"] and r["track"] == r["true"]]
        e = [(abs(r["speed"] / r["edit"][0] - 1) <= 0.005, abs(r["semitones"] - r["edit"][1]) <= 0.25, abs(r["ref_start"] - r["edit"][2]) <= 0.05) for r in ok]
        print(f"v3 receipts on {len(ok)} right answers to standard edits: speed within 0.5% {np.mean([x[0] for x in e]):.1%}, pitch within 0.25 st {np.mean([x[1] for x in e]):.1%}, start within 50 ms {np.mean([x[2] for x in e]):.1%}")
    ms = {s: float(np.median([r["ms"] for r in data[s]])) for s in data}
    print("median ms after the spectrogram:", {s: round(t) for s, t in ms.items()})
    compare(data, hit, sure, ms)


def lower(diffs):
    """Mean of one difference per clip, with its two-sided 95% interval and one-sided lower bound, clips resampled."""
    d = np.array(diffs, float)
    m = d[np.random.default_rng(0).integers(len(d), size=(10000, len(d)))].mean(1)
    return f"{d.mean():+.1%} (95% interval {np.quantile(m, 0.025):+.1%} to {np.quantile(m, 0.975):+.1%}, lower bound {np.quantile(m, 0.05):+.1%})"


def compare(data, hit, sure, ms):
    """F4 and F5: the same clips and edits, so differences are paired."""
    if "v2" in data and "v3" in data:
        c = {s: {(r["clip"], r["cond"], r["value"]): bool(sure[s](r)) for r in data[s] if r["role"] == "pos"} for s in ("v3", "v2")}
        per = {}
        for z in c["v2"]:
            per.setdefault(z[0], []).append(c["v3"][z] - c["v2"][z])
        neg = {s: np.quantile([r["score"] for r in data[s] if r["role"] == "neg"], 0.99) for s in c}
        print(f"F4: certified, v3 minus v2 over {len(per)} clips: {lower([np.mean(d) for d in per.values()])}; 99th percentile of wrong votes {neg['v2']:.1f} -> {neg['v3']:.1f}")
    moved = [c for c in STANDARD if c[0] in ("tempo", "pitch")]
    for s in ("pair", "pair1d", "chroma", "chroma1d", "pair2d"):
        if s not in data or "v3" not in data:
            continue
        cs = [c for c in (hit[s] if s == "pair2d" else moved) if c in hit[s] and c[0] != "measured"]
        gap = [np.mean([hit["v3"][c][clip] - hit[s][c][clip] for c in cs]) for clip in hit[s][cs[0]]]
        every = {c: np.mean(list(hit["v3"][c].values())) - np.mean(list(hit[s][c].values())) for c in hit[s]}
        print(f"F5: found, v3 minus {s} over {len(cs)} edits: {lower(gap)}; largest gap on one edit {max(every.values()):+.1%}, smallest {min(every.values()):+.1%}; "
              f"time, v3 over {s}: {ms['v3'] / ms[s]:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3].split(","))
    else:
        {"show": show, "clock": clock}[sys.argv[1]](sys.argv[2])
