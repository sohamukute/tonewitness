"""L0, L1 and synthetic L3 tests. Run: python3 -m pytest -q"""
import math

import numpy as np
import pytest
from scipy.signal import fftconvolve

from bench import rubberband, speed
from retrace import B, CAP, FMIN, QUERY_PER_S, SAME, SR, STRICT, Index, _coverage, _vote, cqt, find, identify, peaks, query, recognise, same_sound


def song(seed, dur=16.0, key=None, bpm=None, prog=None, pad=None, lead_amp=0.3, again=None):
    """Synthetic song from a seed: pad chords, bass, melody, hats and kick.
    Songs given the same key, bpm and prog differ only in melody, timbre
    and drums, which makes them hard negatives for each other. But their
    chords and bass start at the same phase, so without a melody they are
    nearly one waveform. again=s plays chords and bass anew: own phases,
    timbre, attack, decay, loudness and tuning, and timing spread by s seconds."""
    rng, own_take = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    key = int(rng.integers(12)) if key is None else key
    bpm = float(rng.uniform(85, 140)) if bpm is None else bpm
    prog = prog or [int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)]
    beat, n = 60 / bpm, int(dur * SR)
    x = np.zeros(n)
    lead, own = rng.uniform(0.2, 1, 6) / np.arange(1, 7), rng.uniform(0.2, 1, 4) / np.arange(1, 5) ** 2
    pad = own if pad is None else np.asarray(pad)  # pad and bass timbre: pass one to share a synth preset

    slower, attack = 1.0, 0.005
    if again is not None:
        h = np.arange(1, own_take.integers(4, 13))
        pad = h ** -own_take.uniform(0.5, 2.5) * 10 ** (own_take.normal(0, 3, len(h)) / 20)
        slower, attack = own_take.uniform(0.5, 2), own_take.uniform(0.002, 0.06)

    def backing(t0, length, midi, amp, decay):
        if again is None:
            return note(t0, length, midi, amp, pad, decay)
        note(max(0.0, t0 + own_take.normal(0, again)), length, midi + own_take.normal(0, 0.03), amp * 10 ** (own_take.normal(0, 2) / 20),
             pad, decay * slower, attack, own_take.uniform(0, 2 * np.pi, len(pad)))

    def note(t0, length, midi, amp, timbre, decay, attack=0.005, phase=np.zeros(12)):
        i0 = int(t0 * SR)
        if i0 >= n:
            return
        tt = np.arange(min(n - i0, int(length * SR))) / SR
        f0 = 440 * 2 ** ((midi - 69) / 12)
        h = np.arange(1, len(timbre) + 1)
        h = h[f0 * h < 7000]
        env = amp * np.minimum(1, tt / attack) * np.exp(-decay * tt / length)
        x[i0: i0 + len(tt)] += env * (timbre[h - 1] @ np.sin(2 * np.pi * f0 * np.outer(h, tt) + phase[h - 1, None]))

    scale = np.array([0, 2, 4, 5, 7, 9, 11])
    for bar in range(int(dur / (4 * beat)) + 1):
        t0, root = bar * 4 * beat, 48 + key + prog[bar % len(prog)]
        for iv in (0, 4, 7):
            backing(t0, 4 * beat, root + 12 + iv, 0.10, 1.0)
        backing(t0, 2 * beat, root - 12, 0.25, 2.0)
        backing(t0 + 2 * beat, 2 * beat, root - 5, 0.25, 2.0)
        for e in range(8):
            if rng.random() < 0.8:
                note(t0 + e * beat / 2, beat / 2, 72 + key + rng.choice(scale), lead_amp, lead, 3.0)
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


def test_coverage_needs_the_right_alignment(lib):
    """Coverage must be high under the true edit and collapse under a wrong one."""
    songs, tri, _ = lib
    for kind, v in (("speed", 1.14), ("pitch", 2)):
        q, _ = make_query(songs[0], kind, v)
        c = query(tri, q)["candidates"][0]
        t, k, _ = peaks(cqt(q), QUERY_PER_S)
        assert c["track"] == 0 and c["coverage"] >= 0.35, (kind, c["coverage"])
        assert _coverage(tri, {**c, "ref_start": c["ref_start"] + 0.5}, t, k) < 0.1
        assert _coverage(tri, {**c, "m0": c["m0"] + 1.5}, t, k) < 0.1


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
        assert not any(p["certified"] and p["name"] in junk() for p in r["certificate"]), i


RED_V2 = ("known limit (F6): these instrumental twins share one backing track and are nearly one "
          "waveform, so their peaks coincide enough (coverage 0.32) to pass the v2 coverage gate")


def test_unindexed_songs_never_certify(lib):
    songs = lib[0]
    idx = Index()
    for i in range(6):
        idx.add_audio(f"song{i}", songs[i])
    idx.build()
    bad = [i for i in range(6, 24) if any(p["certified"] for p in query(idx, excerpt(songs[i], 2, 8))["certificate"])]
    assert bad == []


@pytest.mark.parametrize("a", [0.5, 2.0])
def test_edits_outside_the_prior_never_certify_a_wrong_track(lib, a):
    songs, tri, _ = lib
    for i in range(12):
        q, _ = make_query(songs[i], "speed", a, start=1, length=6)
        assert not any(p["certified"] and p["track"] != i for p in query(tri, q)["certificate"]), i


def test_mix_of_two_songs_finds_the_louder(lib):
    songs, tri, _ = lib
    for i in range(0, 24, 2):
        r = query(tri, 0.7 * excerpt(songs[i], 3, 8) + 0.3 * excerpt(songs[i + 1], 3, 8))
        assert r["candidates"][0]["track"] == i
        assert not any(p["certified"] and p["track"] not in (i, i + 1) for p in r["certificate"]), i


def twin_queries(lead_amp):
    """Twins share key, tempo and chords, so their backing tracks line up.
    30 s queries: long enough for bursts to add up (v1 certified 4 of 24)."""
    same = dict(key=2, bpm=120.0, prog=[0, 7, 9, 5], lead_amp=lead_amp)
    idx = Index()
    for s in range(12):
        idx.add_audio(f"twin{s}", song(100 + s, dur=34, **same))
    idx.build()
    return [query(idx, song(800 + s, dur=30, **same))["certificate"] for s in range(12)]


def test_twins_with_melody_never_certify():
    """v1 certified these; v2 needs coverage, and twins top out near 0.29."""
    assert [i for i, ps in enumerate(twin_queries(0.3)) if any(p["certified"] for p in ps)] == []


@pytest.mark.xfail(strict=True, reason=RED_V2)
def test_instrumental_twins_never_certify():
    assert [i for i, ps in enumerate(twin_queries(0.0)) if any(p["certified"] for p in ps)] == []


# v3 rule

def ask(index, x):
    x = np.asarray(x, np.float32)
    return identify(index, peaks(cqt(x), QUERY_PER_S), len(x) / SR)


@pytest.fixture(scope="module")
def lib3(lib):
    idx = Index(cap=CAP)
    for i, x in enumerate(lib[0]):
        idx.add_audio(f"song{i}", x)
    return idx.build()


@pytest.mark.parametrize("kind,v", CONDITIONS)
def test_v3_certifies_the_source(lib, lib3, kind, v):
    top = [ask(lib3, make_query(lib[0][i], kind, v)[0])[0] for i in range(12)]
    assert sum(c["track"] == i and c["verdict"] == "certified" for i, c in enumerate(top)) >= 11


def test_v3_reads_a_cut_and_a_loop(lib, lib3):
    x = lib[0][3]
    cut = ask(lib3, np.concatenate([excerpt(x, 2, 4), excerpt(x, 9, 4)]))[0]
    assert cut["track"] == 3 and cut["verdict"] == "certified"
    long = [p for p in cut["pieces"] if p["end"] - p["start"] > 2]
    assert [round(p["ref_start"], 1) for p in long] == [2.0, 5.0]  # 9 s in the song is 4 s into the query
    assert abs(long[1]["start"] - 4) < 0.3
    loop = ask(lib3, np.tile(excerpt(x, 4, 2), 4))[0]
    assert loop["track"] == 3 and loop["verdict"] == "certified"


def test_v3_junk_never_certifies(lib, lib3):
    songs = lib[0]
    cases = junk() | {"unindexed": song(999)[: 10 * SR], "reversed": songs[5][::-1].copy()[: 10 * SR],
                      "one second": excerpt(songs[2], 4, 1)}
    for name, q in cases.items():
        assert not any(c.get("verdict") == "certified" for c in ask(lib3, q)), name
    for q in (np.zeros(5 * SR), np.zeros(10), np.ones(3000)):
        assert ask(lib3, q) == []


def twins(lead_amp, families, again=None):
    """Families that share key, tempo and chords, each family with its own; 10 s queries.
    Without `again` they also share one backing track, sample for sample (see song)."""
    out = []
    for fam in families:
        rng = np.random.default_rng(5000 + fam)
        same = dict(key=int(rng.integers(12)), bpm=float(rng.uniform(85, 140)),
                    prog=[int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)], lead_amp=lead_amp, again=again)
        idx = Index(cap=CAP)
        for i in range(3):
            idx.add_audio(f"twin{i}", song(6000 + 10 * fam + i, **same))
        out.append(ask(idx.build(), song(9000 + fam, dur=10, **same))[0])
    return out


def test_v3_twins_with_melody_never_certify():
    """Their peaks do coincide, so position alone would certify most of them. Their levels do not."""
    top = twins(0.3, range(8))
    assert sum(c["coverage"] >= STRICT for c in top) >= 4
    assert not any(c["verdict"] == "certified" for c in top)


def test_v3_twins_played_again_never_certify():
    """The same chords on the same grid from another synth. Families picked because position alone would certify them."""
    top = twins(0.0, (16, 96, 101), again=0.0)
    assert all(c["coverage"] >= STRICT and c["score"] >= c["votes_needed"] for c in top)
    assert not any(c["verdict"] == "certified" for c in top)


@pytest.mark.xfail(strict=True, reason="known limit (F6): one backing track under other drums; about 1 in 7 certifies")
def test_v3_instrumental_twins_never_certify():
    """Nearly one waveform, so not counted as a wrong recording. Families picked because they fail: 8 of 60 do."""
    assert not any(c["verdict"] == "certified" for c in twins(0.0, (8, 15, 16)))


# v4 rule

def ask4(index, x):
    x = np.asarray(x, np.float32)
    return recognise(index, peaks(cqt(x), QUERY_PER_S), len(x) / SR)


@pytest.mark.parametrize("kind,v", CONDITIONS)
def test_v4_certifies_the_source(lib, lib3, kind, v):
    top = [ask4(lib3, make_query(lib[0][i], kind, v)[0])[0] for i in range(12)]
    assert sum(c["track"] == i and c["verdict"] == "certified" for i, c in enumerate(top)) >= 11


def test_v4_reads_a_cut_and_a_loop(lib, lib3):
    x = lib[0][3]
    for q in (np.concatenate([excerpt(x, 2, 4), excerpt(x, 9, 4)]), np.tile(excerpt(x, 4, 2), 4)):
        c = ask4(lib3, q)[0]
        assert c["track"] == 3 and c["verdict"] != "none"


def test_v4_junk_is_not_found(lib, lib3):
    for name, q in junk().items():
        assert not any(c["verdict"] != "none" for c in ask4(lib3, q)), name
    for q in (np.zeros(5 * SR), np.zeros(10), np.ones(3000)):
        assert ask4(lib3, q) == []


@pytest.fixture(scope="module")
def strangers(lib, lib3):
    """Songs that are not in the index but use the same scale and the same strict note grid."""
    return [ask4(lib3, q)[0] for q in [song(900 + i, dur=10) for i in range(12)] + [lib[0][5][::-1].copy()[: 10 * SR]]]


def test_v4_strangers_never_certify(strangers):
    assert not any(c["verdict"] == "certified" for c in strangers)


@pytest.mark.xfail(strict=True, reason="known limit (A14): enough notes of two songs line up when both keep a strict grid")
def test_v4_strangers_on_one_grid_are_not_found(strangers):
    assert not any(c["verdict"] == "found" for c in strangers)


def test_v4_twins_played_again_never_certify():
    for families, lead in ((range(8), 0.3), ((16, 96, 101), 0.0)):
        for fam in families:
            rng = np.random.default_rng(5000 + fam)
            same = dict(key=int(rng.integers(12)), bpm=float(rng.uniform(85, 140)),
                        prog=[int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)], lead_amp=lead, again=0.0)
            idx = Index(cap=CAP)
            for i in range(3):
                idx.add_audio(f"twin{i}", song(6000 + 10 * fam + i, **same))
            assert not any(c["verdict"] == "certified" for c in ask4(idx.build(), song(9000 + fam, dur=10, **same)))


def ticking(x, hz, per_s):
    """x with a struck block of three resonances on a steady beat, 10 dB louder than the song."""
    t = np.arange(int(0.06 * SR)) / SR
    one = sum(a * np.sin(2 * np.pi * hz * r * t) for a, r in ((1, 1), (0.6, 1.52), (0.4, 2.27))) * np.minimum(t / 0.004, 1) * np.exp(-t / 0.02)
    y = np.zeros(len(x) + len(t))
    for s in np.arange(0, len(x), SR / per_s):
        y[int(s): int(s) + len(t)] += one
    y = y[: len(x)]
    return x + y * np.sqrt(10 * np.mean(x ** 2) / np.mean(y ** 2))


def test_v4_a_shared_tick_is_not_a_match():
    """Two songs with nothing in common but the sound of a steady tick, at another pitch and tempo. v3 certifies most."""
    v3, v4 = [], []
    for i in range(6):
        idx = Index(cap=CAP)
        idx.add_audio("other", ticking(song(700 + i), 900 * 2 ** (i / 24), 6.5 + 0.2 * i))
        idx.build()
        q = ticking(song(800 + i, dur=10), 900, 6.5)
        v3.append(ask(idx, q)[0]["verdict"])
        v4.append(ask4(idx, q)[0]["verdict"])
    assert v3.count("certified") >= 3  # the attack works
    assert v4 == ["none"] * 6


# v6: the same recorded sound

def room(x, seed):
    """Echo of 0.3 s, 5 dB under the direct sound, and noise 15 dB under the music. No level survives this, but it is a fixed filter."""
    rng, t = np.random.default_rng(seed), np.arange(int(0.4 * SR)) / SR
    echo = rng.standard_normal(len(t)) * 10 ** (-3 * t / 0.3)
    y = fftconvolve(x, np.r_[1, 10 ** (-5 / 20) * echo / np.linalg.norm(echo)])[:len(x)]
    return (y + rng.standard_normal(len(x)) * np.sqrt(np.mean(y ** 2)) * 10 ** (-15 / 20)).astype(np.float32)


def grain(x, seed):
    return (x * (1 + 0.3 * np.random.default_rng(seed).standard_normal(len(x)))).astype(np.float32)


def backing(fam):
    """Two songs from the same notes, played again: own phases, timbre and drums, no melody."""
    rng = np.random.default_rng(5000 + fam)
    same = dict(key=int(rng.integers(12)), bpm=float(rng.uniform(85, 140)), prog=[int(v) for v in rng.choice([0, 2, 4, 5, 7, 9], 4)], lead_amp=0.0, again=0.0)
    return song(6000 + 10 * fam, **same), song(9000 + fam, dur=10, **same), same["bpm"]


def chords(seed, notes, dur):
    """Slow music in exact tuning: a chord every 3 s, ten partials per note with phases of their own."""
    rng, n = np.random.default_rng(seed), 3 * SR
    x, t, amp = np.zeros(int(dur * SR)), np.arange(n) / SR, rng.uniform(0.2, 1, 10) / np.arange(1, 11)
    for b in range(int(dur // 3) + 1):
        for m in notes[b % len(notes)]:
            f = 440 * 2 ** ((m - 69) / 12) * np.arange(1, 11)
            y = np.exp(-t / 3) * (amp * (f < 7000) @ np.sin(2 * np.pi * np.outer(f, t) + rng.uniform(0, 6.28, 10)[:, None]))
            x[b * n:(b + 1) * n] += y[:max(len(x) - b * n, 0)]
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


@pytest.mark.parametrize("v", [1.0, 0.8, 1.14])
def test_v6_same_sound_through_a_room(lib, v):
    """Songs with some grain, as real sound has. Bare steady tones of exact pitch reach only about SAME here, because they agree beside the right place too."""
    for i in range(5):
        x = grain(lib[0][i], i)
        assert same_sound(room(make_query(x, "speed", v, 2, 10)[0], i), x) >= SAME


def test_v6_the_song_may_start_or_stop_inside_the_query(lib):
    for i in range(4):
        x, other = grain(lib[0][i], i), lib[0][i + 8]
        assert same_sound(np.r_[other[:4 * SR], x[:8 * SR]], x) >= SAME  # the line-up runs over the start of the track
        assert same_sound(np.r_[x[-8 * SR:], other[:4 * SR]], x) >= SAME  # and over its end


def test_v6_claims_nothing_about_stretched_audio(lib):
    assert all(same_sound(make_query(lib[0][i], kind, v, 2, 9)[0], lib[0][i]) < SAME for i in range(3) for kind, v in (("pitch", 2), ("tempo", 1.1)))


def test_v6_same_notes_played_again_are_another_sound():
    for fam in (*range(4), 16, 96, 101):
        r, q, bpm = backing(fam)
        assert same_sound(q, r) < SAME
        rng = np.random.default_rng(fam)  # and with a drum on every eighth note, each song its own
        for x in (r, q):
            hit = rng.standard_normal(800) * np.exp(-np.arange(800) / 150) * 0.5
            for i in np.arange(0, len(x) - 800, 30 / bpm * SR).astype(int):
                x[i:i + 800] += hit
        assert same_sound(q, r) < SAME


def test_v6_steady_tones_agree_anywhere_and_prove_nothing():
    """The phase between two steady tones of one pitch stands still as long as they last. Without the look beside, seed 52 reaches 0.8."""
    for seed in (52, 47, 1):
        rng = np.random.default_rng(seed)
        notes = [48 + rng.integers(12) + rng.choice([0, 4, 7, 12, 16], 4, replace=False) for _ in range(6)]
        r, q = chords([seed, 1], notes, 18), chords([seed, 2], notes, 10)
        idx = Index(cap=CAP)
        idx.add_audio("", r)
        assert ask4(idx.build(), q)[0]["verdict"] != "none"  # the attack gets as far as the check
        assert same_sound(q, r) < SAME


def test_v6_music_turned_down_under_speech_still_counts(lib):
    """15 dB down for 2 s of every 4: each moment as a whole, so no note is missing."""
    for i in range(4):
        x = grain(lib[0][i], i)
        gate = np.convolve(np.repeat([1, 10 ** (-15 / 20)] * 3, 2 * SR), np.ones(800) / 800, "same")[:10 * SR]
        assert same_sound((excerpt(x, 3, 10) * gate).astype(np.float32), x) >= SAME


def test_v6_missing_notes_count_against(lib):
    """The track is the query plus a second song of the same loudness. Every note of the query is there to the sample, half of the track's are not."""
    for i in range(4):
        x, other = grain(lib[0][i], i), grain(lib[0][i + 8], i + 8)
        q = excerpt(x, 3, 10)
        assert same_sound(q, x) >= SAME
        assert same_sound(q, x + other) < same_sound(q, x) - 0.3
        assert same_sound(excerpt(x + other, 3, 10), x) >= SAME  # the other way round: all of the track is in the query


def test_v6_nothing_found_or_too_short_is_no(lib):
    assert same_sound(np.zeros(10 * SR, np.float32), lib[0][0]) == 0
    assert same_sound(lib[0][1][: 2 * SR], lib[0][0]) < SAME
    assert same_sound(excerpt(lib[0][1], 0, 10), lib[0][0]) < SAME


# v7: a search that knows the usual edits

def ask7(index, x):
    return find(index, peaks(cqt(x), QUERY_PER_S), len(x) / SR)


@pytest.mark.parametrize("kind,v", CONDITIONS)
def test_v7_finds_the_source_through_a_room(lib, lib3, kind, v):
    """And tells which edit it was."""
    made = [make_query(lib[0][i], kind, v) for i in range(12)]
    top = [ask7(lib3, room(q, i))[:1] for i, (q, _) in enumerate(made)]
    assert sum(bool(c) and c[0]["track"] == i for i, c in enumerate(top)) >= 11
    assert not any(c and c[0]["track"] != i for i, c in enumerate(top))
    off = [(w["speed"] / speed - 1, w["semitones"] - st) for c, (_, (speed, st, _)) in zip(top, made) if c
           for w in [max(c[0]["pieces"], key=lambda w: w["end"] - w["start"])]]
    assert (np.median(np.abs(off), 0) < (0.01, 0.2)).all()


def test_v7_tempo_and_pitch_by_different_amounts(lib, lib3):
    top = [ask7(lib3, rubberband(excerpt(lib[0][i], 3, 10), tempo=1.15, semitones=-2))[:1] for i in range(6)]
    assert [c and c[0]["track"] for c in top] == list(range(6))


def test_v7_reads_a_cut_and_a_loop(lib, lib3):
    x = lib[0][3]
    for q, n in ((np.concatenate([excerpt(x, 2, 4), excerpt(x, 9, 4)]), 2), (np.tile(excerpt(x, 4, 2), 4), 4)):
        c = ask7(lib3, q)[0]
        assert c["track"] == 3 and len(c["pieces"]) >= n


def test_v7_junk_is_not_found(lib, lib3):
    hum = sum(np.sin(2 * np.pi * 50 * h * np.arange(10 * SR) / SR + h * h) / h ** 0.7 for h in range(1, 40))
    for name, q in (junk() | {"hum": hum}).items():
        assert ask7(lib3, q) == [], name
    for q in (np.zeros(5 * SR), np.zeros(10), np.ones(3000)):
        assert ask7(lib3, q) == []


def test_v7_strangers_and_shared_ticks_never_certify(lib, lib3):
    for i in range(12):
        assert not any(c["verdict"] == "certified" for c in ask7(lib3, song(900 + i, dur=10)))
    for i in range(6):
        idx = Index(cap=CAP)
        idx.add_audio("other", ticking(song(700 + i), 900 * 2 ** (i / 24), 6.5 + 0.2 * i))
        assert ask7(idx.build(), ticking(song(800 + i, dur=10), 900, 6.5)) == []


def test_v7_a_hidden_track_is_not_found_and_answers_repeat(lib, lib3):
    q = room(excerpt(lib[0][5], 3, 10), 1)
    a = ask7(lib3, q)
    assert a[0]["track"] == 5 and a == ask7(lib3, q)
    lib3.hide = 5
    try:
        assert not any(c["track"] == 5 for c in ask7(lib3, q) + ask4(lib3, q) + ask(lib3, q))
    finally:
        lib3.hide = -1


def test_v7_one_repetitive_track_cannot_crowd_out_the_others():
    """Track 0 fills 100 vote cells with 5 hits each, track 700 has one cell with 4. Each block of 500 tracks gets its own 80 cells."""
    qi = np.r_[np.tile(np.arange(5), 100), np.arange(4)]
    tq = np.arange(5) * 0.5
    c = np.r_[np.repeat(np.arange(100) * 1.0, 5), np.full(4, 3.0)]
    index = Index()
    index.track, index.names, index.ta = np.r_[np.zeros(500, int), np.full(4, 700)], [str(i) for i in range(1000)], c + tq[qi]
    hit = qi, np.arange(504), np.zeros(504), np.zeros(504), c
    assert [v["track"] for v in _vote(index, hit, tq, 20)] == [0]
    assert [(v["track"], v["score"]) for v in _vote(index, hit, tq, 20, block=500)] == [(0, 5), (700, 4)]
