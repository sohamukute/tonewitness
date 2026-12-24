#!/usr/bin/env python3
"""F10 and F12: v3 and v4 through a real speaker, room and phone.

data/phone/play.mp3 holds 40 clips of 10 s: 10 as they are, 10 sped up or slowed, 10 with only the tempo and 10 with only the
pitch changed. A chirp before each clip lets this script find the clips in a recording of the whole file.
data/phone/play_2.mp3 and play_3.mp3 are made the same way from clips of the reserve that F11 did not ask, for F12 and F15.

usage: python3 tests/phone.py make [2|3]     data/phone/play.mp3 and data/phone/key.json, or play_2.mp3 and key_2.json, or the third pair
       python3 tests/phone.py rehearse [2]   the file itself, then a simulated speaker, room and phone
       python3 tests/phone.py run FILE [2]   a recording against all clips with v3 and v4, to results/phone_NAME_both.json
       python3 tests/phone.py hear FILE [2]  after run: the waveform check (v6) on the track that v4 named in each clip
       python3 tests/phone.py find FILE [2|3]  the same clips with v7, and the waveform check on the track it names
"""
import csv
import io
import json
import math
import multiprocessing as mp
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, correlate, fftconvolve, resample_poly, sosfilt

import bench
import fresh
import retrace as R
import scale

HERE, SR, RATE = scale.HERE, R.SR, 44100
TAKE = f"_{sys.argv[-1]}" if Path(sys.argv[0]).name == "phone.py" and sys.argv[-1] in ("2", "3") else ""
PLAY, KEY = HERE / f"data/phone/play{TAKE}.mp3", HERE / f"data/phone/key{TAKE}.json"
LEAD, CHIRP, GAP, CLIP, REST = 3.0, 0.25, 0.6, 10.0, 0.9  # seconds: before the first chirp, chirp, pause, clip, pause


def chirp(sr):
    t = np.arange(int(CHIRP * sr)) / sr
    return np.sin(2 * np.pi * (800 * t + (5000 - 800) / (2 * CHIRP) * t * t)) * np.hanning(len(t))


def cut(path, start, kind, v):
    """CLIP seconds of a clip after the edit, in stereo."""
    af = {"speed": f"asetrate={round(RATE * v)},aresample={RATE}", "tempo": f"rubberband=tempo={v}", "pitch": f"rubberband=pitch={2 ** (v / 12)}"}[kind]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{CLIP * (1 if kind == 'pitch' else v) + 0.5:.3f}", "-i", str(path),
           "-af", f"aresample={RATE},aformat=channel_layouts=stereo,{af}", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)[:int(CLIP * RATE)].copy()


def make():
    with zipfile.ZipFile(HERE / "data/dl_fma_metadata/fma_metadata.zip") as z, z.open("fma_metadata/raw_tracks.csv") as f:
        explicit = {r["track_id"].zfill(6) for r in csv.DictReader(io.TextIOWrapper(f, "utf-8")) if r["track_explicit"] in ("Radio-Unsafe", "Adults-Only")}
    related = {k for x in json.loads((HERE / "results/judge.json").read_text()) if max(x[3], x[5]) > 0.07 for k in x[1:3]} | {"000211", "000212", "145707", "145711", "144938"}
    known = {r["clip"] for r in scale.answers("scale")}
    rng, meta = random.Random({"": 10, "_2": 12, "_3": 15}[TAKE]), scale.titles()
    pool = [f for f in scale.clips() if f.parent.name == "fma_small_rest" and f.stem in known - related - explicit]
    if TAKE:                                                # clips of the reserve that F11 does not ask
        import v4
        played = {k["clip"] for k in json.loads((HERE / "data/phone/key_2.json").read_text())} if TAKE == "_3" else set()
        pool = [f for f in v4.reserve()[v4.ASKED:] if f.stem not in explicit | played and v4.usable(fresh.decode(f))]
    rng.shuffle(pool)
    edits = [("speed", 1.0)] * 10 + [("speed", rng.choice(bench.MEASURED)) for _ in range(10)] + [("tempo", (0.9, 1.1, 1.2)[i % 3]) for i in range(10)] + [("pitch", (-2, 2, 4)[i % 3]) for i in range(10)]
    rng.shuffle(edits)
    key, parts, artists, t = [], [np.zeros((int(LEAD * RATE), 2))], set(), LEAD
    mark, still = np.repeat(0.3 * chirp(RATE)[:, None], 2, 1), lambda s: np.zeros((int(s * RATE), 2))
    fade = np.minimum(1, np.minimum(np.arange(int(CLIP * RATE)), np.arange(int(CLIP * RATE))[::-1]) / (0.01 * RATE))[:, None]
    while len(key) < len(edits):
        f, (kind, v) = pool.pop(), edits[len(key)]
        artist, title = meta[f.stem]
        start = rng.uniform(0.5, 29.0 - CLIP * (1 if kind == "pitch" else v) - 1)
        x = cut(f, start, kind, v)
        level = float(np.sqrt(np.mean(x ** 2)))
        if artist.lower() in artists or len(x) < CLIP * RATE or level < 0.003:
            continue
        artists.add(artist.lower())
        x *= min(0.1 / level, 0.89 / np.abs(x).max())
        parts += [mark, still(GAP), x * fade, still(REST)]
        key.append({"clip": f.stem, "cond": kind, "value": v, "start": round(start, 3), "at": round(t + CHIRP + GAP, 6), "artist": artist, "title": title})
        t += CHIRP + GAP + CLIP + REST
    y = np.concatenate(parts + [mark, still(2)]).astype(np.float32)
    PLAY.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-", "-b:a", "320k", str(PLAY)], input=y.tobytes(), check=True)
    KEY.write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print(f"{PLAY}: {len(key)} clips by {len(artists)} artists, {len(y) / RATE / 60:.1f} min, {PLAY.stat().st_size / 1e6:.0f} MB, peak {np.abs(y).max():.2f}")


def find(x, key):
    """Where each clip starts in a recording. The chirps lie on one line, because a phone's clock runs evenly but a little off."""
    c = chirp(SR)
    e = np.cumsum(np.r_[0, x.astype(float) ** 2])
    m = np.abs(correlate(x.astype(float), c, "valid", method="fft")) / (np.sqrt(np.maximum(e[len(c):] - e[:-len(c)], 1e-9)) * np.linalg.norm(c))
    at = np.array([k["at"] - CHIRP - GAP for k in key] + [key[-1]["at"] + CLIP + REST])
    step = SR // 50
    p, i = maximum_filter1d(m[:len(m) // step * step].reshape(-1, step).max(1), 3), np.round(at * 50).astype(int)
    p = np.r_[np.zeros(i[-1]), p, np.zeros(i[-1] + 1)]       # so a recording may start late or stop early
    off = int(np.argmax([p[i + o].sum() for o in range(len(p) - i[-1])])) - i[-1]
    near = [(max(int((t + off / 50 - 0.08) * SR), 0), int((t + off / 50 + 0.1) * SR)) for t in at]
    seen = [(t, a + m[a:b].argmax()) for t, (a, b) in zip(at, near) if b > a + 1 and b <= len(m)]
    t, s = np.array([z[0] for z in seen]), np.array([z[1] / SR for z in seen])
    keep = np.ones(len(t), bool)
    for tol in (0.05, 0.01, 0.005):
        if keep.sum() >= 2:
            line = np.polyfit(t[keep], s[keep], 1)
            keep = np.abs(np.polyval(line, t) - s) <= tol
    print(f"{keep.sum()} of {len(at)} chirps on one line; the recording starts {-line[1]:+.2f} s into the file, clock ratio {line[0]:.6f}")
    if keep.sum() < 0.6 * len(t) or keep.sum() < 5:
        sys.exit("Too few chirps found: not a recording of play.mp3, or the app cut out the pauses.")
    return [float(np.polyval(line, k["at"])) for k in key]


def clips(path):
    """The played clips, cut out of a recording: (number, key entry, audio)."""
    x, key = fresh.decode(path), json.loads(KEY.read_text())
    cut = [(n + 1, k, x[max(int(t * SR), 0):int((t + CLIP) * SR)]) for n, (k, t) in enumerate(zip(key, find(x, key)))]
    return [c for c in cut if len(c[2]) >= 0.99 * CLIP * SR]


def run(path, name=None):
    """v3 and v4 on every clip of a recording."""
    import v4
    queries = [k | {"n": n, "set": "recording", "cond": "as it is" if k["cond"] == "speed" and k["value"] == 1 else k["cond"],
                    "query": R.peaks(R.cqt(q), R.QUERY_PER_S), "dur": len(q) / SR} for n, k, q in clips(path)]
    rows = v4.answers(queries, v4.STORES + ([HERE / "data/reserve/15.pkl"] if TAKE else []))
    (HERE / f"results/phone_{name or Path(path).stem}_both.json").write_text(json.dumps(rows, ensure_ascii=False))
    for r in rows:
        said = []
        for rule in ("v3", "v4"):
            v = v4.says(r, rule, False)
            said.append(f"{rule} {'WRONG' if v and v[0] != r['clip'] else v[5] if v else 'no answer':<10} coverage {v[3] if v else 0:.2f}")
        print(f"  {r['n']:>2} {r['cond']} {r['value']:<5.3g} {' | '.join(said)} | {r['artist']}, {r['title']}"[:150])
    v4.show(rows=rows)


def _laid(q, path):
    import v4
    return v4.laid(q, fresh.decode(path))


def hear(path):
    """After run: is recorded sound of the track that v4 named in each clip (retrace.same_sound)?"""
    import v4
    files = {f.stem: f for f in v4.scale.clips() + v4.reserve()}
    rows = json.loads((HERE / f"results/phone_{Path(path).stem}_both.json").read_text())
    cut = clips(path)
    with mp.get_context("fork").Pool(12) as pool:
        heard = pool.starmap(v4.hear, [(r, q, files) for r, (_, _, q) in zip(rows, cut)], chunksize=1)
    (HERE / f"results/phone_{Path(path).stem}_heard.json").write_text(json.dumps(heard))
    for r, h in zip(rows, heard):
        print(f"  {r['n']:>2} {r['cond']} {r['value']:<5.3g} {'right track' if h['named'][0] == r['clip'] else 'WRONG' if h['named'][0] else 'no answer':<12} {'same sound' if h['same'][0] >= R.SAME else '':<10} {h['same'][0]:5.2f} | {r['artist']}, {r['title']}"[:130])
    v4.heard(heard)
    own = [k["clip"] for _, k, _ in cut]
    with mp.get_context("fork").Pool(12) as pool:
        v = np.array(pool.starmap(_laid, [(q, files[c]) for _, _, q in cut for c in own], chunksize=4)).reshape(len(cut), -1)
    np.save(HERE / f"results/phone_{Path(path).stem}_laid.npy", v)
    right, whole = np.diag(v), np.array([k["cond"] == "speed" for _, k, _ in cut])
    print(f"laid over its own track, found by v4 or not: same sound in {(right[whole] >= R.SAME).sum()} of {whole.sum()} as they are, faster or slower; {(right[~whole] >= R.SAME).sum()} of {(~whole).sum()} tempo or pitch only")
    wrong = np.sort(v[~np.eye(len(cut), dtype=bool)])[::-1]
    print(f"laid over the other played tracks: same sound in {(wrong >= R.SAME).sum()} of {len(wrong)}; highest {wrong[:5].round(3).tolist()}")


def _seek(z):
    n, k, q = z
    p, out = R.peaks(R.cqt(q), R.QUERY_PER_S), {}
    for how, INDEX.hide in (("own", -1), ("hidden", INDEX.names.index(k["clip"]))):
        c = next(iter(R.find(INDEX, p, len(q) / SR)), None)
        out[how] = c and [c["name"], c["verdict"], round(float(c["margin"]), 1), c["score"], round(R.same_sound(q, fresh.decode(FILES[c["name"]])), 3)]
    return k | {"n": n} | out


def seek(path):
    """v7 on every clip of a recording, its own track in the index and hidden."""
    global INDEX, FILES
    import judge
    import v4
    INDEX, FILES, cut = v4.whole(), {f.stem: f for f in v4.scale.clips() + v4.reserve()}, clips(path)
    for line in R.ALONG:
        INDEX.along(line)                                    # before the workers start, so that they share it
    with mp.get_context("fork").Pool(3) as pool:          # 6 need more than 7 GB with the index of 4 GB
        rows = pool.map(_seek, cut, chunksize=1)
    (HERE / f"results/phone_{Path(path).stem}_v7.json").write_text(json.dumps(rows, ensure_ascii=False))
    for r in rows:
        c = r["own"]
        print(f"  {r['n']:>2} {r['cond']} {r['value']:<5.3g} {'no answer' if not c else 'right track' if c[0] == r['clip'] else 'WRONG':<12} "
              f"{f'margin {c[2]:5.1f}, {c[1]}, same sound {c[4]:5.2f}' if c else '':<42} | {r['artist']}, {r['title']}"[:150])
    right = [r for r in rows if r["own"] and r["own"][0] == r["clip"]]
    print(f"v7: right in {len(right)} of {len(rows)} (lower bound {v4.bound(len(right), len(rows), False):.1%}), certified {sum(r['own'][1] == 'certified' for r in right)}, same sound {sum(r['own'][4] >= R.SAME for r in right)}")
    for how in ("own", "hidden"):
        for r in rows:
            if r[how] and r[how][0] != r["clip"]:
                x, y = (fresh.decode(FILES[c]) for c in (r["clip"], r[how][0]))
                print(f"  own track {'in the index' if how == 'own' else 'hidden'}: clip {r['n']} [{r['clip']}] -> {r[how]}, shares {max(judge.steady(x, y)[0], judge.steady(y, x)[0]):.2f} of its seconds")


def hush(path=HERE / "data/phone/iphone_1.m4a"):
    """Loudness per frequency of the pauses in a recording: what the room and the phone add. Saved for room()."""
    x, key = fresh.decode(path), json.loads(KEY.read_text())
    s = [x[int((t - GAP - CHIRP - 0.38) * SR):][:5120] for t in find(x, key)[1:]]
    p = np.mean([np.abs(np.fft.rfft(a * np.hanning(5120))) ** 2 for a in s], 0)
    np.save(HERE / "data/phone/hush.npy", np.convolve(np.pad(p, 8, "edge"), np.ones(17) / 17, "valid"))


def room(x, rng):
    """A simulated speaker, room and phone, drawn at random: a speaker without bass and with an uneven response, 0.2 to
    0.6 s of echo 0 to 10 dB under the direct sound, the noise of the first real recording 6 to 18 dB under the
    music, AAC at 64 kbps. x: mono at 16 kHz."""
    n, f = len(x), np.fft.rfftfreq(len(x) + SR, 1 / SR)
    lo, hi = rng.uniform(200, 450), rng.uniform(4000, 7000)
    knots = np.log2(np.geomspace(100, 8000, 14))
    eq = np.interp(np.log2(np.maximum(f, 50)), knots, rng.normal(0, 4, 14)) - 10 * np.log10(1 + (lo / np.maximum(f, 1)) ** 4) - 10 * np.log10(1 + (f / hi) ** 4)
    t = np.arange(int(0.7 * SR)) / SR
    echo = rng.standard_normal(len(t)) * 10 ** (-3 * t / rng.uniform(0.2, 0.6)) * (t > 0.0025)
    h = echo / np.linalg.norm(echo) * 10 ** (-rng.uniform(0, 10) / 20)
    h[0] = 1.0
    y = np.fft.irfft(np.fft.rfft(x, n + SR) * 10 ** (eq / 20) * np.fft.rfft(h, n + SR), n + SR)[:n]
    p = np.load(HERE / "data/phone/hush.npy")
    W = np.fft.rfft(rng.standard_normal(n + SR)) * np.sqrt(np.interp(f, np.linspace(0, SR / 2, len(p)), p))
    noise = np.fft.irfft(W, n + SR)[:n]
    band = butter(4, [300, 3500], "bandpass", fs=SR, output="sos")
    y = y + noise * np.sqrt(np.mean(sosfilt(band, y) ** 2) / np.mean(sosfilt(band, noise) ** 2)) * 10 ** (-rng.uniform(6, 18) / 20)
    y = (0.5 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)  # a silent passage stays silent
    with tempfile.NamedTemporaryFile(suffix=".m4a", dir=HERE / "data/phone") as g:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ar", "48000", "-c:a", "aac", "-b:a", "64k", g.name], input=y.tobytes(), check=True)
        return R.decode(g.name)[:n]


def rehearse():
    """Not a real channel: a small speaker, a room with 0.4 s of reverb, noise 20 dB down, a clock 50 ppm off, AAC at 64 kbps."""
    print(f"{PLAY.name} itself")
    run(PLAY, f"rehearsal_clean{TAKE}")
    x, g = R.decode(PLAY, 48000).astype(float), np.random.default_rng(0)
    x = sosfilt(butter(2, [250, 9000], "bandpass", fs=48000, output="sos"), x)
    t = np.arange(int(0.6 * 48000)) / 48000
    tail = g.standard_normal(len(t)) * 10 ** (-3 * t / 0.4)
    room = np.r_[1.0, 0.56 * tail / np.linalg.norm(tail)]    # direct sound 5 dB over the reverb
    y = resample_poly(fftconvolve(x, room)[:len(x)], 20000, 20001)
    y = np.r_[np.zeros(int(4.321 * 48000)), y, np.zeros(48000)]
    y += g.standard_normal(len(y)) * np.sqrt(np.mean(y ** 2)) * 0.1
    with tempfile.TemporaryDirectory(dir=HERE / "data/phone") as d:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "-", "-c:a", "aac", "-b:a", "64k", f"{d}/simulated.m4a"],
                       input=(0.5 * y / np.abs(y).max()).astype(np.float32).tobytes(), check=True)
        print("\nsimulated speaker, room and phone")
        run(f"{d}/simulated.m4a", f"rehearsal_simulated{TAKE}")


if __name__ == "__main__":
    {"make": make, "rehearse": rehearse, "run": lambda: run(sys.argv[2]), "hear": lambda: hear(sys.argv[2]), "find": lambda: seek(sys.argv[2])}[sys.argv[1]]()
