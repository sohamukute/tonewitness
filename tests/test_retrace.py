"""L0, L1 and synthetic L3 tests. Run: python3 -m pytest -q"""
import math

import numpy as np
import pytest

from bench import rubberband, speed
from retrace import B, FMIN, SR, Index, cqt, peaks, query


def song(seed, dur=16.0, key=None, bpm=None, prog=None):
    """Synthetic song from a seed: pad chords, bass, melody, hats and kick.
    Songs given the same key, bpm and prog differ only in melody, timbre
    and drums, which makes them hard negatives for each other."""
    rng = np.random.default_rng(seed)
    key = int(rng.integers(12)) if key is None else key
    bpm = float(rng.uniform(85, 140)) if bpm is None else bpm
    prog = prog or [int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)]
    beat, n = 60 / bpm, int(dur * SR)
    x = np.zeros(n)
    lead, pad = rng.uniform(0.2, 1, 6) / np.arange(1, 7), rng.uniform(0.2, 1, 4) / np.arange(1, 5) ** 2

    def note(t0, length, midi, amp, timbre, decay):
        i0 = int(t0 * SR)
        if i0 >= n:
            return
        tt = np.arange(min(n - i0, int(length * SR))) / SR
        f0 = 440 * 2 ** ((midi - 69) / 12)
        h = np.arange(1, len(timbre) + 1)
        h = h[f0 * h < 7000]
        env = amp * np.minimum(1, tt / 0.005) * np.exp(-decay * tt / length)
        x[i0: i0 + len(tt)] += env * (timbre[h - 1] @ np.sin(2 * np.pi * f0 * np.outer(h, tt)))

    scale = np.array([0, 2, 4, 5, 7, 9, 11])
    for bar in range(int(dur / (4 * beat)) + 1):
        t0, root = bar * 4 * beat, 48 + key + prog[bar % len(prog)]
        for iv in (0, 4, 7):
            note(t0, 4 * beat, root + 12 + iv, 0.10, pad, 1.0)
        note(t0, 2 * beat, root - 12, 0.25, pad, 2.0)
        note(t0 + 2 * beat, 2 * beat, root - 5, 0.25, pad, 2.0)
        for e in range(8):
            if rng.random() < 0.8:
                note(t0 + e * beat / 2, beat / 2, 72 + key + rng.choice(scale), 0.3, lead, 3.0)
        for e in range(8):  # hats: short noise bursts
            i0 = int((t0 + e * beat / 2) * SR)
            m = min(n - i0, int(0.03 * SR))
            if m > 0:
                x[i0: i0 + m] += 0.08 * np.diff(rng.standard_normal(m + 1)) * np.exp(-np.arange(m) / (0.008 * SR))
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def excerpt(x, start, length):
    return x[int(start * SR): int((start + length) * SR)]


@pytest.fixture(scope="module")
def lib():
    songs = [song(s) for s in range(24)]
    tri, pair = Index(), Index(invariant=False)
    for i, x in enumerate(songs):
        tri.add_audio(f"song{i}", x)
        pair.add_audio(f"song{i}", x)
    return songs, tri.build(), pair.build()


def make_query(x, kind, v, start=3.0, length=8.0):
    """Edit an excerpt so the result is about `length` seconds long.
    Returns the query and the true (speed, semitones, ref start)."""
    if kind == "speed":
        y, a = speed(excerpt(x, start, length * v), v)
        return y, (a, 12 * math.log2(a), start)
    if kind == "tempo":
        return rubberband(excerpt(x, start, length * v), tempo=v), (v, 0.0, start)
    return rubberband(excerpt(x, start, length), semitones=v), (1.0, float(v), start)


# L0: front end

def test_tone_lands_on_its_bin():
    tt = np.arange(3 * SR) / SR
    for f in (220.0, 523.25, 1000.0, 2500.0):
        t, k, _ = peaks(cqt(np.sin(2 * np.pi * f * tt) * (1 + 0.6 * np.sin(2 * np.pi * 2 * tt))))
        assert abs(np.median(k) - B * math.log2(f / FMIN)) < 0.1


@pytest.mark.parametrize("a", [0.8, 1.122, 1.3])
def test_resample_moves_peaks_as_theory_says(a):
    x = song(1)
    tp, kp, _ = peaks(cqt(x))
    y, a = speed(x, a)
    tq, kq, _ = peaks(cqt(y))
    dt = tq[:, None] - tp[None] / a
    dk = kq[:, None] - (kp[None] + B * math.log2(a))
    near = (np.abs(dt) <= 0.015) & (np.abs(dk) <= 0.5)
    j = np.where(near, np.abs(dk), 9).argmin(1)
    err = dk[np.arange(len(j)), j][near.any(1)]
    assert near.any(1).mean() >= 0.6
    assert np.median(np.abs(err)) <= 0.15 and abs(np.median(err)) <= 0.1


def test_bad_and_degenerate_input(lib):
    _, tri, _ = lib
    with pytest.raises(ValueError):
        cqt(np.array([0.0, np.nan]))
    assert len(peaks(cqt(np.zeros(5 * SR)))[0]) == 0
    for x in (np.zeros(5 * SR, np.float32), np.zeros(10, np.float32), np.ones(3000, np.float32)):
        r = query(tri, x)
        assert r["candidates"] == [] and r["certificate"] == []


def test_same_input_same_answer(lib):
    songs, tri, _ = lib
    q = excerpt(songs[3], 2, 8)
    assert query(tri, q) == query(tri, q)


# L1: end to end on synthetic music

CONDITIONS = [("speed", v) for v in (0.8, 0.9, 1.0, 1.05, 1.14, 1.25, 1.4)] + \
             [("tempo", 0.9), ("tempo", 1.2), ("pitch", -2), ("pitch", 2)]


@pytest.fixture(scope="module")
def runs(lib):
    songs, tri, _ = lib
    out = {}
    for kind, v in CONDITIONS:
        out[kind, v] = []
        for i in range(12):
            q, truth = make_query(songs[i], kind, v)
            out[kind, v].append((i, truth, query(tri, q)))
    return out


@pytest.mark.parametrize("cond", CONDITIONS)
def test_finds_source_after_edit(runs, cond):
    top1 = [r["candidates"] and r["candidates"][0]["track"] == i for i, _, r in runs[cond]]
    assert sum(top1) >= 11, f"{cond}: top-1 {sum(top1)}/12"


@pytest.mark.parametrize("cond", CONDITIONS)
def test_receipt_reads_the_edit(runs, cond):
    want = {"speed": "resample", "tempo": "tempo", "pitch": "pitch"}[cond[0]]
    if cond == ("speed", 1.0):
        want = "none"
    good = 0
    for i, (a, st, start), r in runs[cond]:
        c = r["candidates"][0] if r["candidates"] else None
        if c and c["track"] == i:
            good += (abs(c["speed"] / a - 1) <= 0.005 and abs(c["semitones"] - st) <= 0.25
                     and abs(c["ref_start"] - start) <= 0.05 and c["kind"] == want)
    assert good >= 11, f"{cond}: receipt right {good}/12"


@pytest.mark.parametrize("cond", CONDITIONS)
def test_true_source_is_certified(runs, cond):
    ok = sum(any(p["certified"] and p["track"] == i for p in r["certificate"]) for i, _, r in runs[cond])
    assert ok >= 11, f"{cond}: certified {ok}/12"


def test_pair_baseline_breaks_with_small_speed_change(lib):
    songs, _, pair = lib
    def top1(v):
        return sum(query(pair, make_query(songs[i], "speed", v)[0])["candidates"][:1] == [] or
                   query(pair, make_query(songs[i], "speed", v)[0])["candidates"][0]["track"] == i
                   for i in range(12))
    assert top1(1.0) >= 11
    assert top1(1.05) <= 3


# L3: attacks on synthetic audio

def junk():
    rng = np.random.default_rng(7)
    tt = np.arange(10 * SR) / SR
    white = rng.standard_normal(10 * SR) * 0.1
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.arange(len(tt) // 2 + 1) + 1)) * 30
    clicks = np.zeros(10 * SR)
    clicks[:: SR // 4] = 1.0
    sweep = np.sin(2 * np.pi * (100 * tt + 150 * tt ** 2))
    return {"white": white, "pink": pink, "tone": np.sin(2 * np.pi * 440 * tt), "sweep": sweep, "clicks": clicks}


def test_junk_queries_never_certify(lib):
    songs, tri, _ = lib
    cases = junk() | {"unindexed": song(999)[: 10 * SR], "reversed": songs[5][::-1].copy()[: 10 * SR],
                      "one second": excerpt(songs[2], 4, 1)}
    for name, q in cases.items():
        r = query(tri, np.asarray(q, np.float32))
        assert not any(p["certified"] for p in r["certificate"]), name


def test_junk_in_index_does_not_attract(lib):
    songs = lib[0]
    idx = Index()
    for name, x in junk().items():
        idx.add_audio(name, x)
    for i in range(6):
        idx.add_audio(f"song{i}", songs[i])
    idx.build()
    for i in range(6, 12):  # these songs are not in this index
        r = query(idx, excerpt(songs[i], 2, 8))
        assert not any(p["certified"] for p in r["certificate"]), i


def test_hard_negatives_never_certify():
    same = dict(key=2, bpm=120.0, prog=[0, 7, 9, 5])
    idx = Index()
    for s in range(12):
        idx.add_audio(f"twin{s}", song(100 + s, **same))
    idx.build()
    worst = 0.0
    for s in range(12):
        r = query(idx, excerpt(song(200 + s, **same), 2, 10))
        assert not any(p["certified"] for p in r["certificate"]), s
        worst = max([worst] + [p["bits"] for p in r["certificate"]])
    print(f"hard negatives: most evidence for a wrong track {worst:.1f} bits")
