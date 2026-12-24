"""F25: does the phase judge of v9 still know a song when an official release plays it faster or slower? v9 is blind to changed songs. But most official sped-up releases move the
pitch with the speed (C16), as a record that turns faster does. Then the original, played at the same speed, should agree with the release in phase again.
Data: the 30 s previews of official releases and their originals from C16, where an earlier version had lined both up (speed and start known to about 0.3% and 0.15 s).
From each release the 10 s in the middle of the common part, against the original played at speeds up to 0.5% around the known one, in steps of 0.012%, and at starts up to 0.17 s off.
Control: the same piece against the original of another pair, in the same way. The judge is v9's, frozen; its limit is raised by the number of speeds that a search would have to try.
Second part, through the air: SD-RR's real phone recordings, with the songs of the learning half in the collection at another speed, that of a real release (as in F16 and F17), so that the
phone heard "the edited release". v8 proposes song, place and speed, the phase judges v8's best two songs, and the best other song as a control.
usage: python3 tests/v9_speed.py ask look|test        look: 15 pairs to try things on; test: the others. Rows to results/v9/v9_speed_look.pkl or _test.pkl, can go on after a stop
       python3 tests/v9_speed.py show look|test
       python3 tests/v9_speed.py songs                learning songs at another speed, their peaks for v8
       python3 tests/v9_speed.py air look|new N       N recordings, one a song, from the known ones or from those of F19; rows to results/v9/v9_speed_air_look.pkl or _new.pkl
       python3 tests/v9_speed.py air_show look|new"""
import csv, pickle, random, sys
sys.path[:0] = ["versions", "tests"]
import fresh, bench, sdrr, v8, v9   # fresh first: one thread for each library
import numpy as np
from scipy import fft
import v9_bench as B
from sdrr8 import DEV, SONGS, stored

SR, D, STEP, SPEEDS, STARTS = v9.SR, 10, 1.2e-4, np.arange(-41, 42), np.arange(-5, 6) * 8 * v9.FINE          # the judge itself moves 4 fine steps either way
CLOSE = SPEEDS[20:-20:2], STARTS[3:-3]                                                                     # v8's speed was within 0.25% in 98% and its place within 0.05 s in 95% of the 667 changed songs that it found in F17
MORE = np.log(2 * np.log(1.7) / STEP)                                                                      # nats for all speeds from x0.6 to x1.7
OUT = lambda which: sdrr.HERE / f"results/v9/v9_speed_{which}.pkl"

def pairs(which):
    """Lined up pairs. look: those with speeds close to 1, and the first eight of the first list. test: all others."""
    out = []
    for part in ("near", "", "audit", "slow"):
        P, M = (list(csv.DictReader(open(sdrr.HERE / f"results/c16/c16_{kind}{'_' * bool(part)}{part}.csv"))) for kind in ("pairs", "measured"))
        out += [dict(p, **{k: m[k] for k in ("speed", "semitones", "ref_start", "kind")}, part=part) for p, m in zip(P, M, strict=True) if m["aligned"] == "True" and p["edited_title"] == m["edited_title"]]
    first = [p["part"] == "near" for p in out]; rest = [i for i, p in enumerate(out) if p["part"] == ""][:8]
    return [p for i, p in enumerate(out) if (first[i] or i in rest) == (which == "look")]

def load(i): return v8.decode(sdrr.HERE / f"data/itunes_previews/{i}.m4a").astype(np.float64) * 32767
def finer(x, top):
    """Eight times as many samples, nothing above top Hz."""
    n = fft.next_fast_len(len(x) + SR, real=True); X = fft.rfft(x, n); X[int(top * n / SR):] = 0; return fft.irfft(np.pad(X, (0, 8 * n // 2 + 1 - len(X))), 8 * n)[:8 * len(x)] * 8
def played(o8, start, speed, n): at = (start + speed * np.arange(n) / SR) * 8 * SR; return np.interp(at, np.arange(len(o8)), o8, 0, 0)

def judged(e, o, middle, speed, at, near=(SPEEDS[1::4], STARTS), laws=20):
    """10 s of the release around its second middle, against the original around its second at. Nats, speed, start in the original."""
    cut = max(0, int((at - speed * (D / 2 + 1)) * SR)); at -= cut / SR; o8, pad = finer(o[cut:int((at + speed * (D / 2 + 1)) * SR) + cut], min(16000, 16000 / speed)), SR // 4
    def tries(d, ks, starts):
        """Every speed and start for d seconds around the middle. A start is for the middle of the piece, in samples."""
        U, out = v9.phases(e[int((middle - d / 2) * SR):][:int(d * SR)]), []
        for k in ks:
            s = speed * (1 + k * STEP); y = played(o8, at - s * (d / 2 + .25), s, int(d * SR) + 2 * pad)
            out += [(g, k, m, w - pad, c, way) for m in starts for g, w, c, way in v9.judge(U, y, pad + int(m))]
        return sorted(out, key=lambda r: -r[0])
    best = list(dict.fromkeys((k, w) for _, k, _, w, *_ in tries(D / 4, *near)))[:4]                          # first a quarter of the piece, at some speeds only
    best = sorted((r for k, w in best for r in tries(D, range(k - 4, k + 5), [w])), key=lambda r: -r[0])[:laws]
    z, k, w, c = max((v9.law(way, c), k, w, c) for _, k, _, w, c, way in best); s = speed * (1 + k * STEP); return float(z), float(s * (1 - c)), float(cut / SR + at + s * (w / SR - D / 2))   # c: the drift that the judge itself found

def ask(which):
    P, have = pairs(which), stored(OUT(which), trim=True)
    with open(OUT(which), "ab") as f:
        for i, p in enumerate(P):
            if p["edited_id"] in have: continue
            v, a = float(p["speed"]), float(p["ref_start"]); e, o, x = load(p["edited_id"]), load(p["original_id"]), load(P[(i + 1) % len(P)]["original_id"])
            lo, hi = max(0, -a / v), min(len(e) / SR, (len(o) / SR - a) / v); m = (lo + hi) / 2; own = judged(e, o, m, v, a + v * m) if hi - lo > D + .6 else None
            pickle.dump((p["edited_id"], dict(title=p["edited_title"], artist=p["artist"], kind=p["kind"], speed=v, common=hi - lo, own=own, other=judged(e, x, m, v, 15.0))), f, protocol=5); f.flush()

CHANGED = sdrr.HERE / "data/v9_dev/speed_peaks.pkl"; PATH = dict(SONGS)
def changed(n):
    """Song n as the collection holds it: at 1/a of its speed, a drawn from the real releases as sdrr.versions does, so the recording plays it a times faster."""
    x = v8.decode(sdrr.HOME / PATH[n]); bench.SR = v8.SR
    return bench.speed(x, 1 / random.Random(f"F16 {n}").choice(bench.MEASURED)) if n in DEV else (x, 1.0)

def songs():
    have = stored(CHANGED, trim=True)
    with open(CHANGED, "ab") as f:
        for n in sorted(DEV):
            if n not in have: x, a = changed(n); pickle.dump((n, (1 / a, v8.peaks(x))), f, protocol=5); f.flush()

def air(which, N):
    P = {k[1]: v for k, v in stored(sdrr.HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()} | {n: p for n, (_, p) in stored(CHANGED).items()}; C = v8.Catalogue(P); out = OUT("air_" + which); have, seen, R = stored(out, trim=True), set(), []
    for r in B.recordings(which):
        if r["reference_id"] not in seen: seen.add(r["reference_id"]); R.append(r)
    with open(out, "ab") as f:
        for r in R[:N]:
            if r["query_id"] in have: continue
            x = v8.decode(sdrr.HOME / r["query_path"]); d = len(x) / SR; g = C.search(v8.peaks(x), d); own = B.own(r["reference_id"])
            look = lambda q: (q[0], *judged(x.astype(np.float64) * 32767, changed(q[0])[0].astype(np.float64) * 32767, d / 2, q[3], q[2] + q[3] * d / 2, CLOSE, 6)); near = [look(q) for q in g[:2]]; rest = [q for q in g if q[0] not in own][:1]
            pickle.dump((r["query_id"], dict(clip=r["reference_id"], v8=g[:3], v8_names=C.name(g, d), phase=near, other=next((n for n in near if rest and n[0] == rest[0][0]), None) or [look(q) for q in rest][0] if rest else None)), f, protocol=5); f.flush()

def air_counts(which):
    """For each recording: named by phase, named by v8, named by both together (v8's name, or the phase's where v8 is silent), first guess of each, whether v8 had the right song among its best two, and
    other songs named by phase."""
    R = stored(OUT("air_" + which)); bar = v9.Collection(B.DIR).bar + MORE; out = dict(n=list(R), who=[q["clip"] for q in R.values()], bar=bar, phase=[], v8=[], both=[], v8_first=[], first=[], two=[], wrong=[], nats=[], other=[])
    for n, q in R.items():
        own, best = B.own(q["clip"]), max(q["phase"], key=lambda r: r[1]); sure = best[1] >= bar; out["phase"].append(sure and best[0] in own); out["v8"].append(q["v8_names"] in own); out["both"].append((q["v8_names"] or (best[0] if sure else None)) in own); out["two"].append(any(r[0] in own for r in q["phase"])); out["v8_first"].append(q["v8"][0][0] in own)
        out["first"].append((best[0] if sure else q["v8"][0][0]) in own); out["nats"].append(max((r[1] for r in q["phase"] if r[0] in own), default=0.0)); out["other"].append(q["other"][1] if q["other"] else 0.0); out["wrong"] += [(n, r[0], round(r[1], 1)) for r in [*q["phase"], *[q["other"]] * bool(q["other"])] if r[1] >= bar and r[0] not in own]
    return out

if __name__ == "__main__":
    if sys.argv[1] == "ask": ask(sys.argv[2])
    elif sys.argv[1] == "songs": songs()
    elif sys.argv[1] == "air": air(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "air_show":
        m = air_counts(sys.argv[2]); say = lambda k: f"{np.mean(m[k]):.2%} ({sdrr.bounds(m[k], m['who'])[0]:.2%} to {sdrr.bounds(m[k], m['who'])[1]:.2%})"
        print(f"{len(m['n'])} recordings, limit {m['bar']:.1f} nats; named by phase {say('phase')}, by v8 {say('v8')}, by both {say('both')}, both less v8 {np.mean(np.subtract(m['both'], m['v8'], dtype=float)):.2%} ({sdrr.bounds(np.subtract(m['both'], m['v8'], dtype=float), m['who'])[0]:.2%}); right song among v8's best two in {sum(m['two'])}, there the phase is over the limit in {sum(m['phase'])}; first guess with phase {say('first')}, v8 {say('v8_first')}; other songs over the limit {sorted(set(m['wrong']))}; nats of the right song {np.percentile(m['nats'], [5, 25, 50, 75]).round(1)}, highest other {max(m['other']):.1f}")
    else:
        bar = v9.Collection(B.DIR).bar + MORE; R = list(stored(OUT(sys.argv[2])).values()); r = [q for q in R if q["own"]]; print(f"limit {bar:.1f} nats; {len(R)} pairs, {len(r)} with 10 s in common")
        for q in r: print(f"{q['title'][:44]:46}{q['kind']:13} x{q['speed']:.4f} -> {q['own'][1]:.5f}  own {q['own'][0]:8.1f}  other {q['other'][0]:6.1f}")
        for k in sorted({q["kind"] for q in r}): z = [q["own"][0] for q in r if q["kind"] == k]; print(f"{k:13} {sum(v > bar for v in z)} of {len(z)} over the limit, middle {np.median(z):.0f} nats")
        print("other songs over the limit:", sum(q["other"][0] > bar for q in R), "of", len(R), "highest", round(max(q["other"][0] for q in R), 1))
