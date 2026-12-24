#!/usr/bin/env python3
"""Benchmark on real music.

Usage: python3 tests/bench.py DATA_DIR --split dev|test [--queries N] [--out results/NAME.jsonl]

Splits (seeded): registered tracks are indexed and queried (the first 50 are
dev, the rest test), distractors are indexed and never queried, negatives are
never indexed and are queried. Systems: Retrace, our Wang-style pair replica on
the same peaks, and Chromaprint (the real library, through FFmpeg).
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import correlate, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "versions"))
import retrace as R
from retrace import SR

REGISTERED, DISTRACTORS, NEGATIVES, DEV = 400, 100, 100, 50
QUERY_S = 10.0
CONDITIONS = ([("speed", v) for v in (0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.122, 1.15, 1.2, 1.25, 1.3, 1.4)]
              + [("tempo", 0.9), ("tempo", 1.1), ("tempo", 1.2), ("pitch", -2), ("pitch", 2), ("pitch", 4)]
              + [("measured", None), ("speed+mp3", 1.0), ("speed+mp3", 1.14), ("speed+phone", 1.0), ("speed+phone", 1.14)])
MEASURED = [float(r["alpha"]) for r in csv.DictReader(open(Path(__file__).with_name("speed_ratios.csv")))
            if 0.6 < float(r["alpha"]) < 1.7]


def speed(x, a):
    """Resample so the audio plays a times faster; pitch moves 12*log2(a)
    semitones. Returns the audio and the exact factor used."""
    fr = Fraction(1 / a).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator).astype(np.float32), fr.denominator / fr.numerator


def ff(x, *args):
    """Pipe float32 audio through FFmpeg with the given output options."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", *args]
    return subprocess.run(cmd, input=np.asarray(x, np.float32).tobytes(), capture_output=True, check=True).stdout


def rubberband(x, tempo=1.0, semitones=0.0):
    """Time stretch and pitch shift with Rubber Band (tempo > 1 is faster)."""
    af = f"rubberband=tempo={tempo}:pitch={2 ** (semitones / 12)}"
    return np.frombuffer(ff(x, "-af", af, "-f", "f32le", "-"), np.float32)


def mp3(x, kbps=64):
    """Round trip through an MP3 encoder."""
    data = ff(x, "-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3", "-")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    y = np.frombuffer(subprocess.run(cmd, input=data, capture_output=True, check=True).stdout, np.float32)
    # a piped MP3 carries no gapless info, so the encoder delay stays in: find it and cut it
    lag = int(np.argmax(correlate(y[: 2 * SR + 4000], x[: 2 * SR], "valid", method="fft")))
    return y[lag: lag + len(x)]


def phone(x, snr_db=15.0, seed=0):
    """Simulated phone channel, not a real one: 300 to 3,400 Hz band, then
    white noise at snr_db. Real re-recordings (SD-RR) come in M3."""
    y = np.frombuffer(ff(x, "-af", "highpass=f=300:poles=2,lowpass=f=3400:poles=2", "-f", "f32le", "-"), np.float32)
    noise = np.random.default_rng(seed).standard_normal(len(y)).astype(np.float32)
    return y + noise * np.sqrt(np.mean(y ** 2) / 10 ** (snr_db / 10))


def chromaprint(x):
    return np.frombuffer(ff(x, "-f", "chromaprint", "-fp_format", "raw", "-"), np.uint32)


def chroma_scores(q, refs):
    """Best share of agreeing bits over every alignment of q inside each ref."""
    out = np.zeros(len(refs))
    for i, r in enumerate(refs):
        if 0 < len(q) <= len(r):
            bits = np.bitwise_count(np.lib.stride_tricks.sliding_window_view(r, len(q)) ^ q).sum(1)
            out[i] = 1 - bits.min() / (32 * len(q))
    return out


def make_query(x, kind, v, rng):
    """Edit a random excerpt so the result is QUERY_S long.
    Returns the query and the truth: speed, semitones, start in the ref."""
    if kind == "measured":
        kind, v = "speed", rng.choice(MEASURED)
    stretch = v if kind.startswith(("speed", "tempo")) else 1.0
    start = rng.uniform(0.5, max(0.5, len(x) / SR - QUERY_S * stretch - 0.5))
    seg = x[int(start * SR): int((start + QUERY_S * stretch) * SR)]
    if kind.startswith("speed"):
        q, a = speed(seg, v)
        truth = (a, 12 * math.log2(a))
        if kind.endswith("mp3"):
            q = mp3(q)
        if kind.endswith("phone"):
            q = phone(q, seed=int(start * 1000))
    elif kind == "tempo":
        q, truth = rubberband(seg, tempo=v), (v, 0.0)
    else:
        q, truth = rubberband(seg, semitones=v), (1.0, float(v))
    return q, (*truth, start)


def run(task):
    qid, name, cond = task
    rng = random.Random(qid)
    q, (a, st, start) = make_query(AUDIO[name], *cond, rng)
    t0 = time.perf_counter()
    r = R.query(TRI, q)
    ms = 1000 * (time.perf_counter() - t0)
    keep = ("track", "score", "speed", "semitones", "kind", "ref_start", "coverage")
    pair = R.query(PAIR, q, certify=False)["candidates"]
    cs = chroma_scores(chromaprint(q), CHROMA)
    best = np.argsort(-cs)[:3]
    return {"qid": qid, "name": name, "cond": cond[0], "value": cond[1], "speed": a, "semitones": st, "start": start,
            "truth": NAMES.get(name), "ms": round(ms, 1),
            "retrace": [{k: c[k] for k in keep} for c in r["candidates"][:3]],
            "cert": [{"track": p["track"], "bits": round(p["bits"], 2), "verdict": p["verdict"],
                      "at": p["certified_at"], "coverage": round(p["coverage"], 3)} for p in r["certificate"]],
            "pair": [{"track": c["track"], "score": c["score"]} for c in pair[:3]],
            "chroma": [{"track": int(i), "score": round(float(cs[i]), 4)} for i in best]}


def features(name):
    x = AUDIO[name]
    return name, R.features(x), R.features(x, R.pairs), chromaprint(x), len(x) / SR


def main():
    global AUDIO, TRI, PAIR, CHROMA, NAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sizes", default=f"{REGISTERED},{DISTRACTORS},{NEGATIVES},{DEV}",
                    help="registered,distractors,negatives,dev")
    args = ap.parse_args()
    files = sorted(Path(args.data).glob("*.mp3"))
    random.Random(1).shuffle(files)
    nr, nd, nn, dev = map(int, args.sizes.split(","))
    if len(files) < nr + nd + nn:
        raise SystemExit(f"need {nr + nd + nn} clips, found {len(files)}")
    reg, dis, neg = files[:nr], files[nr:nr + nd], files[nr + nd:nr + nd + nn]
    asked = reg[:dev] if args.split == "dev" else reg[dev:dev + args.queries]
    # dev and test negatives are different clips, so a threshold picked on dev is tested on unseen audio
    neg_q = neg[:nn // 2] if args.split == "dev" else neg[nn // 2:]
    ctx = mp.get_context("fork")  # workers share the index and audio without copying

    AUDIO, failed = {}, []
    with ctx.Pool(args.workers) as pool:
        for f, x in zip(reg + dis + neg, pool.map(_decode, reg + dis + neg)):
            if x is not None and len(x) >= 20 * SR:
                AUDIO[f.stem] = x
            else:
                failed.append(f.stem)
    print(f"decoded {len(AUDIO)} clips; skipped {len(failed)} unreadable or under 20 s: {failed}")

    TRI, PAIR, CHROMA, NAMES = R.Index(), R.Index(invariant=False), [], {}
    indexed = [f.stem for f in reg + dis if f.stem in AUDIO]
    with ctx.Pool(args.workers) as pool:
        for name, ft, fp, cp, dur in pool.map(features, indexed):
            NAMES[name] = len(TRI.names)
            TRI.add(name, ft, dur)
            PAIR.add(name, fp, dur)
            CHROMA.append(cp)
    TRI.build(), PAIR.build()
    total = sum(TRI.dur)
    print(f"indexed {len(TRI.names)} tracks, {total / 3600:.2f} h: {len(TRI.key) / total:.0f} triplet entries/s, "
          f"{len(PAIR.key) / total:.0f} pair entries/s")

    tasks = []
    for name in [f.stem for f in asked + neg_q if f.stem in AUDIO]:
        for cond in CONDITIONS:
            tasks.append((len(tasks), name, cond))
    out = Path(args.out or f"results/{args.split}.jsonl")
    out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with ctx.Pool(args.workers) as pool, out.open("w") as fh:
        for i, rec in enumerate(pool.imap_unordered(run, tasks, chunksize=4)):
            fh.write(json.dumps(rec) + "\n")
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(tasks)} queries, {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {len(tasks)} queries to {out} in {time.time() - t0:.0f} s")
    summarize(out)


def _decode(f):
    try:
        return R.decode(f)
    except subprocess.CalledProcessError:
        return None


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    pos = [r for r in rows if r["truth"] is not None]
    neg = [r for r in rows if r["truth"] is None]

    def top(r, sys):
        return r[sys][0] if r[sys] else {"track": -1, "score": 0}

    def bits(r):
        return max([p["bits"] for p in r["cert"]] + [0.0])

    # one operating point per system: the 99th percentile of negative top-1 scores
    thr = {s: np.quantile([top(r, s)["score"] for r in neg], 0.99) for s in ("retrace", "pair", "chroma")}
    thr_bits = np.quantile([bits(r) for r in neg], 0.99)
    print(f"\nthresholds at 1% query-level FMR on {len(neg)} negative queries: "
          + ", ".join(f"{s} {v:.3g}" for s, v in thr.items()) + f", retrace bits {thr_bits:.1f}")
    from scipy.stats import beta

    def bound(k, n):  # one-sided 95% upper bound on a rate: k events in n trials
        return beta.ppf(0.95, k + 1, n - k)

    def v(p):  # records from before v2 carry bits and coverage only
        return p.get("verdict") or R.verdict(p["bits"], p.get("coverage", 0.0))

    wrong = [p for r in rows for p in r["cert"] if p["track"] != r["truth"]]
    bad = [r for r in rows if any(v(p) == "certified" and p["track"] != r["truth"] for p in r["cert"])]
    part = [r for r in rows if any(v(p) == "partial" and p["track"] != r["truth"] for p in r["cert"])]
    clips, bad_clips = {r["name"] for r in rows}, {r["name"] for r in bad}
    print(f"v2 false certificates: {len(bad)}/{len(rows)} queries (95% bound {bound(len(bad), len(rows)):.1e}), "
          f"{len(bad_clips)}/{len(clips)} clips (bound {bound(len(bad_clips), len(clips)):.1e}); "
          f"wrong-track partial matches: {len(part)} queries")
    wb = np.array([p["bits"] for p in wrong])
    wc = np.array([p.get("coverage", 0.0) for p in wrong])
    v1 = sum(any(p["bits"] >= math.log2(1e4) and p["track"] != r["truth"] for p in r["cert"]) for r in rows)
    print(f"wrong-track proposals: n={len(wb)}, bits p99.9 {np.quantile(wb, 0.999):.1f}, max {wb.max():.1f}; "
          f"{(wb >= R.CERT_BITS).sum()} at {R.CERT_BITS:.0f}+ bits, coverage of those max {wc[wb >= R.CERT_BITS].max(initial=0):.3f}; "
          f"v1 (13.3 bits alone) would certify a wrong track in {v1} queries")
    head = f"{'condition':<16}{'n':>4} | {'top-1: retrace':>14} {'pair':>6} {'chroma':>7} | {'detect@1%: retrace':>18} {'pair':>6} {'chroma':>7} | {'receipt ok':>10} {'certified':>9} {'partial':>7} {'true bits p5':>12}"
    print(head + "\n" + "-" * len(head))
    conds = []
    for r in pos:
        c = (r["cond"], r["value"])
        if c not in conds:
            conds.append(c)
    for c in conds:
        rs = [r for r in pos if (r["cond"], r["value"]) == c]
        t1 = {s: np.mean([top(r, s)["track"] == r["truth"] for r in rs]) for s in thr}
        det = {s: np.mean([top(r, s)["track"] == r["truth"] and top(r, s)["score"] > thr[s] for r in rs]) for s in thr}
        ok = [r for r in rs if top(r, "retrace")["track"] == r["truth"]]
        rc = np.mean([abs(top(r, "retrace")["speed"] / r["speed"] - 1) <= 0.005
                      and abs(top(r, "retrace")["semitones"] - r["semitones"]) <= 0.25
                      and abs(top(r, "retrace")["ref_start"] - r["start"]) <= 0.05
                      and top(r, "retrace")["kind"] == R.edit_kind(r["speed"], r["semitones"]) for r in ok]) if ok else float("nan")
        best = [max([v(p) for p in r["cert"] if p["track"] == r["truth"]] + ["none"], key=["none", "partial", "certified"].index) for r in rs]
        cert, partial = np.mean([b == "certified" for b in best]), np.mean([b == "partial" for b in best])
        tb = np.quantile([max([p["bits"] for p in r["cert"] if p["track"] == r["truth"]] + [0.0]) for r in rs], 0.05)
        label = f"{c[0]} {'' if c[1] is None else c[1]}"
        print(f"{label:<16}{len(rs):>4} | {t1['retrace']:>14.0%} {t1['pair']:>6.0%} {t1['chroma']:>7.0%} | "
              f"{det['retrace']:>18.0%} {det['pair']:>6.0%} {det['chroma']:>7.0%} | {rc:>10.0%} {cert:>9.0%} {partial:>7.0%} {tb:>12.1f}")
    ms = [r["ms"] for r in rows]
    print(f"\nretrace query time: median {np.median(ms):.0f} ms, p95 {np.quantile(ms, 0.95):.0f} ms (one core, {len(TRI.names) if 'TRI' in globals() else '?'} tracks)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summarize(sys.argv[2])
    else:
        main()
