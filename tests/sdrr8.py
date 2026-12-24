#!/usr/bin/env python3
"""F17: v8 on the closed half of SD-RR, 237 songs and their 711 recordings. Nothing of v8 was learned from them or chosen with them.
The index holds all 496 songs. To ask about edited releases, the closed songs get F16's edits undone; the others stay as they are.

usage: python3 tests/sdrr8.py prepare recordings, or prepare songs     peaks of the closed recordings, or of their songs with each edit undone, to
                                      data/v8_closed.pkl. The songs are needed for speed, tempo and pitch only
       python3 tests/sdrr8.py ask SET ...   v8, one process, to results/sdrr8/sdrr8_SET.pkl. SET: same, speed, tempo, pitch, or more: our 7,989 clips in the
                                      index too, the first recording of each song. Can be stopped and started again.
       python3 tests/sdrr8.py show          everything against the lines of F17
With REHEARSE=1 the same on six songs of the learning half, which is no test."""
import hashlib
import json
import os
import pickle
import sys
import time

import fresh  # first: one thread; and the corrected list of real speeds
import numpy as np
from scipy import fft
from scipy.signal import resample_poly, sosfilt

import bench
import judge
import retrace as R
import scale
import sdrr
import v4
import v8

HERE, TRY = scale.HERE, "REHEARSE" in os.environ
FILE, TAG = HERE / ("data/v8_dev/rehearsal.pkl" if TRY else "data/v8_closed.pkl"), "_rehearsal" if TRY else ""
SETS, SONGS = ("same", "speed", "tempo", "pitch", "more"), sorted({r["reference_id"]: r["reference_path"] for r in sdrr.manifest()}.items())
DEV = json.loads((sdrr.HERE / "tests/sdrr_split.json").read_text())["dev"]
HALF = sorted(DEV)[:6] if TRY else sorted({n for n, _ in SONGS} - set(DEV))


def stored(file, keep=lambda key: True, trim=False):
    """What was dumped to a file piece by piece, as {key: value}. trim: cuts off a last piece that was not written to its end."""
    out, good = {}, 0
    if file.exists():
        with open(file, "r+b" if trim else "rb") as f:
            while True:
                try:
                    k, v = pickle.load(f)
                except (EOFError, pickle.UnpicklingError):
                    break
                good = f.tell()
                if keep(k):
                    out[k] = v
            if trim:
                f.truncate(good)
    return out


def steady(a, b, block=12):
    """judge.steady's first number, in pieces of 12 s, so that it needs 0.2 GB and not 2."""
    a, b = (resample_poly(sosfilt(judge.BAND, x), 1, 2).astype(np.float32) for x in (a, b))
    n = judge.SR // 2
    x = a[:len(a) // n * n].reshape(-1, n)
    size, e = fft.next_fast_len(len(b) + n, real=True), np.cumsum(np.r_[0, b.astype(float) ** 2])
    norm, B, at = np.sqrt(np.maximum(e[n:] - e[:-n], 1e-6)).astype(np.float32), fft.rfft(b, size), []
    for i in range(0, len(x), block):
        c = np.abs(fft.irfft(B * np.conj(fft.rfft(x[i:i + block], size, axis=1)), size, axis=1)[:, :len(norm)])
        at.append((c / (norm * (np.linalg.norm(x[i:i + block], axis=1)[:, None] + 1e-6))).argmax(axis=1) - n * np.arange(i, i + len(c)))
    return float(np.mean(np.abs(np.diff(np.concatenate(at))) <= n / 1000))


def shares(pairs):
    """How much of its sound each pair of tracks shares, the higher direction, as sdrr.shares."""
    files, out = {n: sdrr.HOME / p for n, p in SONGS} | {f.stem: f for f in scale.clips() + v4.reserve()}, {}
    for a, b in dict.fromkeys(pairs):
        x, y = R.decode(files[a]), R.decode(files[b])
        out[a, b] = max(steady(x, y), steady(y, x))
    return out


def prepare(part):
    have, t0 = set(stored(FILE, trim=True)), time.time()
    bench.SR = v8.SR
    with open(FILE, "ab") as f:
        def put(k, v):
            pickle.dump((k, v), f, protocol=5)
            f.flush()
        for r in sdrr.manifest() if part == "recordings" else ():
            if r["reference_id"] in HALF and ("recording", r["query_id"]) not in have:
                x = v8.decode(sdrr.HOME / r["query_path"])
                put(("recording", r["query_id"]), {"clip": r["reference_id"], "begin": float(r["reference_begin_seconds"]), "place": r["recording_id"], "dur": len(x) / v8.SR, "peaks": v8.peaks(x)})
        for i, (n, path) in enumerate(SONGS):
            if part == "songs" and n in HALF and any((k, n) not in have for k in SETS[1:4]):
                for k, edit, x in sdrr.versions(i, n, v8.decode(sdrr.HOME / path)):
                    if k != "same" and (k, n) not in have:
                        put((k, n), (edit, v8.peaks(x)))
    print(part, f"{time.time() - t0:.0f} s", flush=True)


def ask(name):
    songs = {k[1]: v for k, v in stored(HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()}
    assert set(songs) == {n for n, _ in SONGS}
    if name in SETS[1:4]:
        edited = {k[1]: v[1] for k, v in stored(FILE, lambda k: k[0] == name).items()}
        assert set(edited) == set(HALF)
        songs |= edited
    if name == "more":
        songs |= {k[1]: v for k, v in stored(HERE / "data/v8_dev/clips.pkl").items() if v.shape[1]}
    C, out = v8.Catalogue(songs), HERE / f"results/sdrr8/sdrr8_{name}{TAG}.pkl"
    Q = stored(FILE, lambda k: k[0] == "recording")
    assert len(Q) == sum(r["reference_id"] in HALF for r in sdrr.manifest())
    if name == "more":
        Q = {k: q for k, q in Q.items() if k == min(m for m, o in Q.items() if o["clip"] == q["clip"])}
    have, t0 = stored(out, trim=True), time.time()
    print(f"{name}: {len(songs)} songs, {sum(float(p[0][-1]) for p in songs.values()) / 3600:.1f} hours, {len(Q)} recordings, {len(have)} asked before", flush=True)
    with open(out, "ab") as f:
        for (_, n), q in Q.items():
            if n not in have:
                t = time.process_time()
                found = C.search(q["peaks"], q["dur"])
                hidden = [r for r in found if r[0] != q["clip"]]
                row = {k: q[k] for k in ("clip", "begin", "place")} | {"n": n, "found": found[:12], "own": C.name(found, q["dur"]), "hidden": C.name(hidden, q["dur"]), "s": time.process_time() - t}
                pickle.dump((n, row), f, protocol=5)
                f.flush()
    print(f"  {time.time() - t0:.0f} s", flush=True)


def show():
    V = {k: r for k in SETS if (r := list(stored(HERE / f"results/sdrr8/sdrr8_{k}{TAG}.pkl").values()))}
    clips = [r["clip"] for r in V["same"]]
    order = [r["n"] for r in V["same"]]
    old = {(w, k): {r["n"]: r for r in json.loads((HERE / f"results/sdrr/sdrr_{w}_{k}.json").read_text())} for w, sets in (("v7", SETS[:4]), ("pair", SETS[:4]), ("v34", SETS[:1])) for k in sets}
    line = lambda name, hit, who=clips: print(f"  {name:<58} {np.mean(hit):7.2%}  ({sdrr.bounds(hit, who)[0]:.2%} to {sdrr.bounds(hit, who)[1]:.2%})")
    print(f"{len(order)} recordings of {len(set(clips))} songs. Bounds: one-sided 95%, songs drawn again")
    print("(a) Right song first, some answer always given, as in the paper. Published, on all 1,488: " + ", ".join(f"{k} {v}" for k, v in sdrr.PUBLISHED.items()))
    first = {k: [r["found"][0][0] == r["clip"] for r in rows] for k, rows in V.items()}
    line("v8", first["same"])
    line("v7 on the same recordings", [sdrr.forced(old["v7", "same"][n]["own"])[0] == c for n, c in zip(order, clips)])
    for how, n in (("pair", "one speed"), ("pair1d", "24 speeds")):
        line(f"pair hash, our copy, {n}, on the same recordings", [old["pair", "same"][n][how][0] == c for n, c in zip(order, clips)])
    for p in dict.fromkeys(r["place"] for r in V["same"]):
        print(f"      {p:<26} {np.mean([h for h, r in zip(first['same'], V['same']) if r['place'] == p]):.1%}")
    print("(b) The same, and the start within 0.1 s. Published: POLARIS-F 76.21, POLARIS-A 75.34")
    off = [abs(r["found"][0][2] - r["begin"]) if h else 99 for h, r in zip(first["same"], V["same"])]
    line("v8", [o <= 0.1 for o in off])
    print(f"      median error {np.median([o for o in off if o < 99]) * 1000:.0f} ms, more than 0.1 s off {sum(0.1 < o < 99 for o in off)}")
    print("(c) Other songs named, at its own bar")
    bad = [(k, h, r) for k, rows in V.items() for h in ("own", "hidden") for r in rows if r[h] not in (None, r["clip"])]
    sh = shares([(r["clip"], r[h]) for _, h, r in bad]) if bad else {}
    for k, rows in V.items():
        for h in ("own", "hidden"):
            g = [r for a, b, r in bad if (a, b) == (k, h)]
            w = [r for r in g if sh[r["clip"], r[h]] <= 0.07]
            print(f"  {k}, own song {'taken out of the answers' if h == 'hidden' else 'in the index'}: {len(g)} of {len(rows)}; no sound shared: {len(w)}, from {len({r['clip'] for r in w})} songs")
    for k, h, r in bad[:40]:
        print(f"      {k} {h} {r['n']} [{r['clip']}] -> {r[h]}, shares {sh[r['clip'], r[h]]:.2f}; nats " + ", ".join(f"{f[0]} {f[1]:.0f}" for f in r["found"][:4]))
    print("(d, e) Right song named at its own bar, silence allowed")
    right = {k: [r["own"] == r["clip"] for r in rows] for k, rows in V.items()}
    for k in (k for k in SETS[:4] if k in V):
        r7 = [sdrr.named(old["v7", k][n]["own"]) == c for n, c in zip(order, clips)]
        line(f"v8, {k}", right[k])
        line("    v8 minus v7 on the same recordings", np.subtract(right[k], r7, dtype=float))
        line("    first guess, v8", first[k])
        line("    first guess, v7", [sdrr.forced(old["v7", k][n]["own"])[0] == c for n, c in zip(order, clips)])
        line("    first guess, pair hash, our copy, 24 speeds", [old["pair", k][n]["pair1d"][0] == c for n, c in zip(order, clips)])
        if k != "same":
            line(f"(e) v8, {k} minus same", np.subtract(right[k], right["same"], dtype=float))
            edit = {n: e for (_, n), (e, p) in stored(FILE, lambda z: z[0] == k).items()}
            told = [(r["found"][0], edit[r["clip"]]) for r, h in zip(V[k], right[k]) if h]
            print(f"      tells the edit (speed within 1%, pitch within half a semitone) in {np.mean([abs(f[3] / e[0] - 1) <= 0.01 and abs(f[4] / 3 - e[1]) <= 0.5 for f, e in told]):.1%} of them")
            for e in sorted(set(edit.values())) if k != "speed" else ():
                g = [i for i, r in enumerate(V[k]) if edit[r["clip"]] == e]
                print(f"      speed {e[0]}, pitch {e[1]:+.0f}: {len(g)} recordings, {np.mean([right[k][i] for i in g]):.1%}, unedited {np.mean([right['same'][i] for i in g]):.1%}")
    if "more" in V:
        at, who = {n: i for i, n in enumerate(order)}, [r["clip"] for r in V["more"]]
        for what, x in (("named right", right), ("first guess", first)):
            line(f"(f) our 7,989 clips in the index too, {what}", x["more"], who)
            line("    minus the same recordings without them", np.subtract(x["more"], [x["same"][at[r["n"]]] for r in V["more"]], dtype=float), who)
    print("seconds of one core a search: " + ", ".join(f"{k} {np.median([r['s'] for r in rows]):.2f}" for k, rows in V.items()))


if __name__ == "__main__":
    print("v8", hashlib.sha256(b"".join((HERE / "versions" / f).read_bytes() for f in ("v8.py", "v8.c", "v8_table.json"))).hexdigest()[:16], "| songs", len(HALF), hashlib.sha256(",".join(HALF).encode()).hexdigest()[:16], flush=True)
    what = {"prepare": prepare, "ask": ask, "show": show}[sys.argv[1]]
    [what(s) for s in sys.argv[2:]] if sys.argv[2:] else what()
