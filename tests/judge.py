"""Do two clips hold the same sound? A check on F7 that does not use Retrace.

Every second of one clip is looked for in the whole other clip by plain waveform correlation (150 Hz to 3.5 kHz). If the
clips share sound, for example one backing track under two vocals, neighbouring seconds are found at the same offset to
the millisecond. Music that was played again does not do that, and neither do strangers: for them the best offset jumps.
Blind to pairs that differ in speed or pitch.

usage: python3 tests/judge.py          every candidate pair of F7 and 600 control pairs, to results/judge.json
       python3 tests/judge.py show
       python3 tests/judge.py listen ID,ID ...   both clips one after the other, to data/listen/
"""
import json
import multiprocessing as mp
import subprocess
import sys

import numpy as np
from scipy import fft
from scipy.signal import butter, resample_poly, sosfilt

import fresh
import retrace as R
import scale
from retrace import SR

BAND = butter(4, [150, 3500], "bandpass", fs=SR, output="sos")
OUT = scale.HERE / "results/judge.json"


def steady(a, b):
    """Share of neighbouring seconds of a found at one offset in b (within 1 ms), and the median correlation."""
    a, b = (resample_poly(sosfilt(BAND, x), 1, 2).astype(np.float32) for x in (a, b))
    n = SR // 2                                             # one second, now at 8 kHz
    x = a[:len(a) // n * n].reshape(-1, n)
    size, e = fft.next_fast_len(len(b) + n, real=True), np.cumsum(np.r_[0, b.astype(float) ** 2])
    norm = np.sqrt(np.maximum(e[n:] - e[:-n], 1e-6)).astype(np.float32)
    c = fft.irfft(fft.rfft(b, size) * np.conj(fft.rfft(x, size, axis=1)), size, axis=1)[:, :len(norm)]
    c = np.abs(c) / (norm * (np.linalg.norm(x, axis=1)[:, None] + 1e-6))
    at = c.argmax(axis=1) - n * np.arange(len(x))
    return float(np.mean(np.abs(np.diff(at)) <= n / 1000)), float(np.median(c.max(axis=1)))


def job(z):
    a, b = (fresh.decode(PATH[k]) for k in z[1:])
    return [*z, *steady(a, b), *steady(b, a)]


def run():
    global PATH
    PATH, meta, rows = {f.stem: f for f in scale.clips()}, scale.titles(), scale.answers("scale")
    pairs = {tuple(sorted((r["clip"], w[0]))) for r in rows for w in r["wrong"] if w and w[1] >= 10}
    group, artist = {}, {}
    for r in rows:
        a, t = meta.get(r["clip"], ("", ""))
        if a and scale.core(t):
            group.setdefault((a.lower(), scale.core(t)), []).append(r["clip"])
            artist.setdefault(a.lower(), []).append(r["clip"])
    pairs |= {(a, b) for g in group.values() for i, a in enumerate(sorted(g)) for b in sorted(g)[i + 1:]}
    rng, ids, many = np.random.default_rng(3), [r["clip"] for r in rows], [v for v in artist.values() if len(v) > 1]
    control = {("stranger", *sorted(rng.choice(ids, 2, replace=False).tolist())) for _ in range(300)}
    control |= {("same artist", *sorted(rng.choice(many[rng.integers(len(many))], 2, replace=False).tolist())) for _ in range(300)}
    todo = [("candidate", *p) for p in sorted(pairs)] + sorted(c for c in control if c[1:] not in pairs)
    with mp.get_context("fork").Pool(scale.WORKERS) as pool:
        OUT.write_text(json.dumps(pool.map(job, todo, chunksize=4)))
    print(len(todo), "pairs")


def show():
    rows, meta, r = scale.answers("scale"), scale.titles(), json.loads(OUT.read_text())
    best = {tuple(x[1:3]): max((x[3], x[4]), (x[5], x[6])) for x in r}
    for k in ("stranger", "same artist", "candidate"):
        v = np.array([best[tuple(x[1:3])][0] for x in r if x[0] == k])
        print(f"{k}: {len(v)} pairs, steady share in tenths {np.histogram(v, np.linspace(0, 1, 11))[0].tolist()}, highest {v.max():.2f}")
    bar = max(best[tuple(x[1:3])][0] for x in r if x[0] != "candidate")
    cert = {}
    for q in rows:
        for w in q["wrong"]:
            if scale.certified(w, 30.0 * len(rows)):
                cert.setdefault(tuple(sorted((q["clip"], w[0]))), []).append(w[2])
    label = lambda k: f"{k} {meta[k][0]}, {meta[k][1]}"
    print(f"\ncertified pairs, least steady first (controls reach {bar:.2f}):")
    full = 0
    for p in sorted(cert, key=lambda p: best[p]):
        if best[p][0] == 1 and best[p][1] > 0.95:
            full += 1
            continue
        print(f"  steady {best[p][0]:.2f}, correlation {best[p][1]:.2f}, strict {max(cert[p]):.2f}: {label(p[0])} | {label(p[1])}")
    print(f"  and {full} pairs that are one waveform")
    miss = [p for p, v in best.items() if v[0] > max(bar, 0.3) and p not in cert]
    print(f"\npairs that share sound but were not certified: {len(miss)}")
    for p in sorted(miss, key=lambda p: -best[p][0]):
        print(f"  steady {best[p][0]:.2f}, correlation {best[p][1]:.2f}: {label(p[0])} | {label(p[1])}")


def listen(pairs):
    """data/listen/N.mp3: 10 s of the first clip, a pause, then the 10 s of the second that Retrace says are the same."""
    path = {f.stem: f for f in scale.clips()}
    out = scale.HERE / "data/listen"
    out.mkdir(exist_ok=True)
    for n, (a, b) in enumerate(pairs, 1):
        x, y = fresh.decode(path[a]), fresh.decode(path[b])
        p = R.peaks(R.cqt(y))
        idx = R.Index(cap=R.CAP)
        idx.add(b, R.triplets(*p), len(y) / SR, p)
        c = R.identify(idx.build(), R.peaks(R.cqt(x), R.QUERY_PER_S), len(x) / SR)[0]
        w = max(c["pieces"], key=lambda w: w["end"] - w["start"])
        t = max(w["start"], -w["ref_start"] / w["speed"], 0.0)
        cut = "aformat=sample_rates=44100:channel_layouts=stereo,atrim=0:10,asetpts=PTS-STARTPTS"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", path[a], "-ss", f"{w['speed'] * t + w['ref_start']:.3f}", "-i", path[b], "-filter_complex",
                        f"[0:a]{cut},apad=pad_dur=1[a];[1:a]{cut}[b];[a][b]concat=n=2:v=0:a=1", "-b:a", "192k", out / f"{n}.mp3"], check=True)
        print(f"data/listen/{n}.mp3: {a} from {t:.1f} s, then {b} from {w['speed'] * t + w['ref_start']:.1f} s | speed {w['speed']:.3f}, {w['semitones']:+.2f} semitones, piece of {w['end'] - w['start']:.0f} s")


if __name__ == "__main__":
    if "listen" in sys.argv:
        listen([a.split(",") for a in sys.argv[2:]])
    else:
        show() if "show" in sys.argv else run()
