"""C16: do real sped-up releases move pitch with speed (resample) or keep it (tempo only)?

Two readings per (original, sped-up) pair of iTunes previews:
1. Retrace: the original previews join the FMA index; each sped-up preview is a
   query. Where the two previews overlap, the receipt gives speed and pitch.
2. Pitch profile: peaks folded to one octave on a 0.1 bin grid, and the circular
   shift between the two profiles. Needs no overlap. Checked first on FMA
   halves with known edits (validate), before it sees any iTunes audio.

Usage:
  python3 tests/c16.py validate data/fma_small [fast|rest]
  python3 tests/c16.py measure data/fma_small data/itunes_previews results/c16/c16_pairs.csv
  python3 tests/c16.py baselines data/fma_small data/itunes_previews results/c16/c16_pairs.csv
"""
import csv
import math
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np

from bench import chroma_scores, chromaprint, rubberband, speed  # first: it knows where the versions are
import retrace as R

GRID = np.arange(0, R.B, 0.1)  # one octave in bins
SR = R.SR


def profile(x):
    _, k, _ = R.peaks(R.cqt(x), 40)
    d = (GRID[:, None] - (k % R.B)[None, :] + R.B / 2) % R.B - R.B / 2
    return np.exp(-0.5 * (d / 0.3) ** 2).sum(1)


def shift(a, b, lo=-3):
    """Semitones that b sits above a, folded into [lo, lo + 12), from pitch-class profiles."""
    r = np.fft.ifft(np.conj(np.fft.fft(profile(a))) * np.fft.fft(profile(b))).real
    st = int(np.argmax(r)) * 0.1 / 3
    return (st - lo) % 12 + lo


def moved(a, b, alpha):
    """Two-hypothesis read of the profiles: did b's pitch move with speed alpha
    (window 1 semitone below to 0.4 above 12*log2(alpha), since trims make alpha
    from lengths read high) or stay put (within 0.25)? A free argmax over all
    shifts confuses fourths and fifths between song sections (validate).
    None when the speed is within 0.6% of 1: nothing to tell apart."""
    want = 12 * math.log2(alpha)
    if abs(want) < 0.1:
        return None
    r = np.fft.ifft(np.conj(np.fft.fft(profile(a))) * np.fft.fft(profile(b))).real
    lo = -3 if want > 0 else -9  # fold so the window never wraps
    st = (np.arange(len(r)) * 0.1 / 3 - lo) % 12 + lo
    if want > 0:
        up = r[(st >= max(0.5, want - 1.0)) & (st <= want + 0.4)].max()
    else:  # slowed: the same window, kept below -0.5
        up = r[(st >= want - 1.0) & (st <= min(-0.5, want + 0.4))].max()
    keep = r[np.abs(st) <= 0.25].max()
    return bool(up > keep)


EDITS = {"fast": [("none", 1.0), ("speed", 1.05), ("speed", 1.14), ("speed", 1.25), ("tempo", 1.14), ("tempo", 1.25)],
         "rest": [("none", 1.0), ("speed", 1.04), ("speed", 0.8), ("speed", 0.9), ("tempo", 0.8), ("tempo", 0.9)]}


def validate(data, which="fast", n=40):
    files = sorted(Path(data).glob("*.mp3"))
    random.Random(1).shuffle(files)
    edits = EDITS[which]
    err = {e: [] for e in edits}
    right = {e: [] for e in edits if e[0] != "none"}
    rng = np.random.default_rng(0)
    for f in files[:n]:
        x = R.decode(f)
        a, b = x[: 14 * SR], x[15 * SR: 29 * SR]  # two halves that do not overlap
        for kind, v in edits:
            if kind == "speed":
                q, al = speed(b, v)
                want = 12 * math.log2(al)
            elif kind == "tempo":
                q, want = rubberband(b, tempo=v), 0.0
            else:
                q, want = b, 0.0
            err[kind, v].append(shift(a, q, -9 if v < 1 else -3) - want)
            if kind != "none":  # speed from lengths is noisy: trims make it read high
                m = moved(a, q, v * (1 + rng.uniform(-0.03, 0.08)))
                right[kind, v].append(None if m is None else m == (kind == "speed"))
    for (kind, v), e in err.items():
        e = np.abs(e)
        print(f"{kind} x{v}: |error| <= 0.5 st in {np.mean(e <= 0.5):.0%}, median {np.median(e):.2f} st, "
              f"worst {e.max():.2f} st (n={len(e)})")
    for (kind, v), ok in right.items():
        dec = [o for o in ok if o is not None]
        print(f"two-hypothesis read, {kind} x{v} with noisy speed: right {np.mean(dec):.0%} (n={len(dec)}"
              + (f", {len(ok) - len(dec)} undecided)" if len(dec) < len(ok) else ")"))


def load(path):
    x = R.decode(path)
    return x, R.features(x)


def measured(pairs_csv):  # results/c16/c16_pairs_slow.csv -> results/c16/c16_measured_slow.csv
    return Path(pairs_csv).with_name(Path(pairs_csv).name.replace("pairs", "measured"))


def measure(fma, previews, pairs_csv):
    rows = list(csv.DictReader(open(pairs_csv)))
    files = sorted(Path(fma).glob("*.mp3"))
    random.Random(1).shuffle(files)
    orig = [Path(previews) / f"{r['original_id']}.m4a" for r in rows]
    with mp.get_context("fork").Pool(14) as pool:
        loaded = pool.map(load, files[:500] + orig)
    idx = R.Index()
    for path, (x, f) in zip(files[:500] + orig, loaded):
        idx.add(path.stem, f, len(x) / SR)
    idx.build()
    out = []
    for r in rows:
        o = loaded[500 + rows.index(r)][0]
        e = R.decode(Path(previews) / f"{r['edited_id']}.m4a")
        res = R.query(idx, e)
        mine = [p for p in res["certificate"] if idx.names[p["track"]] == r["original_id"]]
        p = max(mine, key=lambda p: p["bits"], default=None)
        top = res["candidates"][0] if res["candidates"] else None
        aligned = p is not None and p["verdict"] != "none"
        wrong = [idx.names[q["track"]] for q in res["certificate"]
                 if q["verdict"] == "certified" and idx.names[q["track"]] != r["original_id"]]
        a = float(r["alpha_from_lengths"])
        out.append({
            "artist": r["artist"], "edited_title": r["edited_title"], "alpha_len": a,
            "resample_st": round(12 * math.log2(a), 2), "profile_st": round(shift(o, e, -9 if a < 1 else -3), 2),
            "profile_moved": moved(o, e, a),
            "aligned": aligned, "verdict": p["verdict"] if p else "none", "bits": round(p["bits"], 1) if p else 0.0,
            "coverage": round(p["coverage"], 3) if p else 0.0,
            "top1_is_original": bool(top) and idx.names[top["track"]] == r["original_id"],
            "speed": round(p["speed"], 4) if aligned else "", "semitones": round(p["semitones"], 2) if aligned else "",
            "ref_start": round(p["ref_start"], 3) if aligned else "",
            "kind": p["kind"] if aligned else "", "wrong_certified": ";".join(wrong),
        })
        print(out[-1], flush=True)
    with open(measured(pairs_csv), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def load_all(path):
    x = R.decode(path)
    return x, R.features(x), R.features(x, R.pairs), chromaprint(x)


def baselines(fma, previews, pairs_csv, thr_pair=35.0, thr_chroma=0.721):
    """Real sped-up releases against all three systems, on 10 s windows that the
    receipt says overlap the original preview. Thresholds: 1% FMR on the test split."""
    rows = list(csv.DictReader(open(pairs_csv)))
    meas = {r["edited_title"]: r for r in csv.DictReader(open(measured(pairs_csv)))}
    files = sorted(Path(fma).glob("*.mp3"))
    random.Random(1).shuffle(files)
    paths = files[:500] + [Path(previews) / f"{r['original_id']}.m4a" for r in rows]
    with mp.get_context("fork").Pool(14) as pool:
        loaded = pool.map(load_all, paths)
    tri, pair, refs = R.Index(), R.Index(invariant=False), []
    for path, (x, ft, fp, cp) in zip(paths, loaded):
        tri.add(path.stem, ft, len(x) / SR)
        pair.add(path.stem, fp, len(x) / SR)
        refs.append(cp)
    tri.build(), pair.build()
    hits = {"retrace": 0, "pair": 0, "chroma": 0}
    n = 0
    for r in rows:
        m = meas[r["edited_title"]]
        if m["aligned"] != "True":
            continue
        a, b = float(m["speed"]), float(m["ref_start"])
        e = R.decode(Path(previews) / f"{r['edited_id']}.m4a")
        # first 10 s window whose image in the original stays inside its 30 s preview
        t0 = next((t / 2 for t in range(0, 41) if b + a * t / 2 >= 0 and b + a * (t / 2 + 10) <= 29.5), None)
        if t0 is None:
            continue
        q = e[int(t0 * SR): int((t0 + 10) * SR)]
        want = tri.names.index(r["original_id"])
        rq = R.query(tri, q)
        got = {"retrace": any(p["certified"] and p["track"] == want for p in rq["certificate"])}
        c = R.query(pair, q, certify=False)["candidates"]
        got["pair"] = bool(c) and c[0]["track"] == want and c[0]["score"] > thr_pair
        cs = chroma_scores(chromaprint(q), refs)
        got["chroma"] = int(np.argmax(cs)) == want and cs.max() > thr_chroma
        n += 1
        for k in hits:
            hits[k] += got[k]
        print(r["artist"][:24], f"x{a:.3f} {m['kind']}", got, f"chroma best {cs.max():.3f} at {'own' if int(np.argmax(cs)) == want else 'other'}", flush=True)
    print(f"real sped-up releases, 10 s overlapping windows, n={n}: " + ", ".join(f"{k} {v}/{n}" for k, v in hits.items()))


if __name__ == "__main__":
    {"validate": validate, "measure": measure, "baselines": baselines}[sys.argv[1]](*sys.argv[2:])
