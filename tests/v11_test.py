"""F28: v11, v10 with one more count in the judge, made after attack A19 was red.
(a) New look-alikes that no version was asked about, for v11 as a whole. The kinds beat, tick and pump of tests/v9_attack.py with new songs (new seeds, 320 other clips), and "dull", the
    worst case for what went wrong: real music with everything above 1.5 to 3 kHz cut away and then the pump, so that every song is like the one that was named. For each kind 100 songs of
    30 s, 200 pieces of 10 s from other songs, and 20 pieces of songs that are there. "slow" (the same chords at the same moments from other synthesizers) and "kit" (one drum kit for all
    songs) with new songs too, 60 pieces each, reported without a line: v11 does not claim to mend them.
(b) What the count costs. Every recording of the closed half that v10 was asked about (10, 2 and 1 s, and 10 s with a crowd): its answer judged again at its place. The evidence can only get smaller,
    so the next song of the answer is judged again only if the first one falls under what the next one had.
usage: python3 tests/v11_test.py ask KIND ...                                rows to results/v11/v11_ask_KIND.pkl, can go on after a stop
       python3 tests/v11_test.py price ask|crowd closed SECONDS PART PARTS   rows to results/v11/v11_price_KIND_SECONDS_PART.pkl
       python3 tests/v11_test.py show"""
import pickle, sys, tempfile, time
sys.path[:0] = ["versions", "tests"]
import fresh, scale, sdrr, v8, v9, v11   # fresh first: one thread for each library
import numpy as np
from scipy.signal import butter, sosfilt
import v9_attack as A, v9_bench as B, v9_crowd as K, v10_bench as T
from sdrr8 import stored

SR, KINDS, NEW = v9.SR, ("beat", "tick", "pump", "dull", "slow", "kit"), 1000                      # A19 had the songs 0 to 299; here they are 1000 to 1299
def out(name): return scale.HERE / f"results/v11/v11_{name}.pkl"

def song(kind, i, recording):
    if kind != "dull": return A.song(kind, NEW + i, recording)
    n, t = 30 * SR, np.arange(30 * SR) / SR; x = np.asarray(v8.decode(A.OLD[NEW + i]), float)[:n]; x = np.pad(x, (0, n - len(x)))
    return sosfilt(butter(8, np.random.default_rng([28, i]).uniform(1500, 3000), fs=SR, output="sos"), x) * 10 ** (-12 * np.exp(-(t % 0.5) / 0.12) / 20)

def piece(kind, i): x = song(kind, i, True); a = int(np.random.default_rng([28, 1, i]).integers(20 * SR)); return 16000 * x[a:a + 10 * SR] / np.abs(x).max()

def ask(kind):
    A.OLD, have, t0 = {NEW + i: f for i, f in enumerate(scale.clips()[320:640])}, stored(out(f"ask_{kind}"), trim=True), time.time()
    with tempfile.TemporaryDirectory(dir=scale.HERE / "data") as d, open(out(f"ask_{kind}"), "ab") as f:
        C = v9.Collection.build([(f"{kind} {i}", 0.5 * x / np.abs(x).max()) for i in range(100) for x in [song(kind, i, False)]], d); todo = [i for i in range(80, 160 if kind in ("slow", "kit") else 300) if i not in have]
        for a in range(0, len(todo), 20):
            part = todo[a:a + 20]
            for i, (found, step) in zip(part, v11.ask(C, [piece(kind, i) for i in part])): pickle.dump((i, {"found": found[:5], "step": step, "bar": C.bar}), f, protocol=5)
            f.flush()
    print(kind, f"{time.time() - t0:.0f} s", flush=True)

def price(kind, which, s, part, parts):
    C, R = v9.Collection(B.DIR), {r["query_id"]: r for r in B.recordings(which)}; number = {n: i for i, (n, *_) in enumerate(C.songs)}; D = T.answers(kind, which, s); name = out(f"price_{kind}_{s}_{part}"); have, t0 = stored(name, trim=True), time.time()
    with open(name, "ab") as f:
        for k in list(D)[part::parts]:
            if k in have: continue
            d, found = D[k]; r = R[k[0] if kind == "crowd" else k]; U = v9.phases(K.heard(r, k[1]) if kind == "crowd" else B.sound(r, s)); new = []
            for (n, _, at, *_), after in zip(found, found[1:4] + [(None, -99.0)]):
                new = v9.merge(new, [(n, *v9.evidence(U, C.song(number[n]), int(at * SR)))])
                if new[0][1] >= after[1]: break
            pickle.dump((k, {"clip": d["clip"], "old": found[:4], "found": [(n, z, at / SR, dr) for n, z, at, dr in new]}), f, protocol=5); f.flush()
    print(f"price {kind} {which} {s} {part}: {time.time() - t0:.0f} s", flush=True)

def strangers(kind):
    """Strangers named, how many were asked, the highest nats, own songs named, how many, bar."""
    D = stored(out(f"ask_{kind}")); top = lambda q: q["found"][0] if q["found"] else (None, -99.0); mine, other = ({i: q for i, q in D.items() if (i < 100) == b} for b in (True, False)); bar = next(iter(D.values()))["bar"]
    return [(i, top(q)[0], round(float(top(q)[1]), 1)) for i, q in other.items() if top(q)[1] >= bar], len(other), sorted((float(top(q)[1]) for q in other.values()), reverse=True), sum(top(q)[0] == f"{kind} {i}" and top(q)[1] >= bar for i, q in mine.items()), len(mine), bar

def paid(kind, s, level=None):
    """v10's and v11's answers next to each other: right first, named, wrong names, and the songs."""
    D = {}; [D.update(stored(p)) for p in sorted((scale.HERE / "results/v11").glob(f"v11_price_{kind}_{s}_*.pkl"))]; D = {k: d for k, d in D.items() if level is None or k[1] == level}; bar = v9.Collection(B.DIR).bar
    m = lambda f: ([bool(d[f]) and d[f][0][0] in B.own(d["clip"]) for d in D.values()], [bool(d[f]) and d[f][0][0] in B.own(d["clip"]) and d[f][0][1] >= bar for d in D.values()], [(k, d[f][0][0], round(d[f][0][1], 1)) for k, d in D.items() if d[f] and d[f][0][0] not in B.own(d["clip"]) and d[f][0][1] >= bar])
    return m("old"), m("found"), [d["clip"] for d in D.values()]

if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "ask": [ask(k) for k in a]
    elif what == "price": price(a[0], a[1], float(a[2]), int(a[3]), int(a[4]))
    else:
        for k in KINDS:
            if out(f"ask_{k}").exists(): bad, n, high, own, m, bar = strangers(k); print(f"{k}: {len(bad)} of {n} strangers named {bad[:5]}, highest {[round(h, 1) for h in high[:4]]}, bar {bar:.1f}; own song named {own} of {m}")
        for kind, s, level in (("ask", 10.0, None), ("ask", 2.0, None), ("ask", 1.0, None), ("crowd", 10.0, None), *(("crowd", 10.0, l) for l in K.LEVELS)):
            old, new, who = paid(kind, s, level)
            if who: d = 100 * (np.array(new[1], float) - np.array(old[1], float)); print(f"{kind} {s} {level if level is not None else ''}: {len(who)} recordings; right first {np.mean(old[0]):.2%} -> {np.mean(new[0]):.2%}, named {np.mean(old[1]):.2%} -> {np.mean(new[1]):.2%}, difference {d.mean():+.2f} points {[round(100 * b, 2) for b in sdrr.bounds(d / 100, who)]}, wrong names {len(old[2])} -> {new[2]}")
