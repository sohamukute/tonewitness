"""v10 on SD-RR. v10 is v9 with another last step. So the answers of v9's first two steps are taken from its rows (tests/v9_bench.py ask|hide|chance, tests/v9_crowd.py), and only what
they could not settle goes through the complete search. The phase alone makes the first guess, v8 is not asked.
usage: python3 tests/v10_bench.py every ask|hide|chance SET SECONDS [N]    rows to results/v10/v10_KIND_SET_SECONDS.pkl, can go on after a stop; N recordings at most
       python3 tests/v10_bench.py every crowd SET 10 [N]                   the same for the recordings with a crowd on top (F24 for new, F26 for closed)
       python3 tests/v10_bench.py show ask|hide|chance SET SECONDS... | show crowd SET"""
import pickle, sys, time
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v9, v10   # fresh first: one thread for each library
import numpy as np
import v9_bench as B, v9_crowd as K
from sdrr8 import stored

CROWD = {"new": K.OUT, "closed": K.OUT.with_name("v9_crowd_closed.pkl")}
def out(kind, which, s=10.0): return sdrr.HERE / (f"results/v10/v10_{kind}_{which}.pkl" if kind == "crowd" else f"results/v10/v10_{kind}_{which}_{s}.pkl")
def before(kind, which, s=10.0): return stored(CROWD[which] if kind == "crowd" else B.rows(kind, which, s))
def sure(found, bar): return bool(found) and found[0][1] >= bar

def every(kind, which, s=10.0, most=None):
    batch = 12 if 2.5 < s <= 5 else 40                                                # all bands and three clocks take 80 MB for each recording
    C, E, D, have, t0 = v9.Collection(B.DIR), v10.Everywhere(), before(kind, which, s), stored(out(kind, which, s), trim=True), time.time()
    R, number = {r["query_id"]: r for r in B.recordings(which)}, {n: i for i, (n, *_) in enumerate(C.songs)}
    ask = [k for k, d in D.items() if not sure(d["found"], C.bar) and k not in have][:most]
    with open(out(kind, which, s), "ab") as f:
        for a in range(0, len(ask), batch):
            part = ask[a:a + batch]; r = [R[k[0] if kind == "crowd" else k] for k in part]; xs = [K.heard(q, k[1]) if kind == "crowd" else B.sound(q, s, kind) for q, k in zip(r, part)]; t = time.process_time()
            P = E.places(C, xs, leave=[{number[c] for c in B.own(q["reference_id"])} if kind == "hide" else () for q in r]); t = (time.process_time() - t) / len(part)
            for k, x, p in zip(part, xs, P): pickle.dump((k, {"found": C.looked(v9.phases(x), p, 8), "best": p[:3], "s": t}), f, protocol=5); f.flush()
    print(f"complete search, {kind} {which} {s if kind != 'crowd' else ''}: {len(ask)} recordings, {time.time() - t0:.0f} s", flush=True)

def answers(kind, which, s=10.0):
    """For each recording: what v9's first two steps found, and v10's answer, best first."""
    D, S = before(kind, which, s), stored(out(kind, which, s)); return {k: (d, v9.merge(d["found"], S[k]["found"]) if k in S else d["found"]) for k, d in D.items()}

def measure(A, C, s=10.0):
    """Right song first, start within 0.1 s, named, and wrong names: recording, song named, nats, nats of clean song against clean song there."""
    top = lambda f: f[0] if f else (None, -99., 0., 0.); q = lambda k: k[0] if isinstance(k, tuple) else k; m = dict(who=[d["clip"] for d, _ in A.values()], first=[], start=[], named=[], nats=[], wrong=[])
    for k, (d, f) in A.items():
        n, z, at, *_ = top(f); ok = n in B.own(d["clip"]); m["first"].append(ok); m["start"].append(ok and abs(at - B.AT[q(k)]) < .1); m["named"].append(ok and z >= C.bar); m["nats"].append(z)
        if z >= C.bar and not ok: m["wrong"].append((k, d["clip"], n, round(z, 1), round(B.same_sound(C, d["clip"], B.AT[q(k)], n, at, s), 1)))
    return m

def show(kind, which, lengths):
    C = v9.Collection(B.DIR); say = lambda h, w: f"{np.mean(h):.2%} ({sdrr.bounds(h, w)[0]:.2%} to {sdrr.bounds(h, w)[1]:.2%})"
    for s in lengths:
        A = answers(kind, which, float(s)) if kind != "crowd" else {k: v for k, v in answers(kind, which).items() if k[1] == int(s)}; S = stored(out(kind, which, float(s)))
        if not A: continue
        m = measure(A, C, float(s) if kind != "crowd" else 10.0); n = sum(k in S for k in A); print(f"{kind} {which} {s}: {len(A)} recordings, {n} through the complete search; first {say(m['first'], m['who'])}, start {say(m['start'], m['who'])}, named {say(m['named'], m['who'])}; "
              f"songs named that share no sound {len({w[1] for w in m['wrong'] if w[4] < C.bar})}: {m['wrong'][:8]}; not first {[(k, f[0][0], round(f[0][1], 1)) for (k, (d, f)), ok in zip(A.items(), m['first']) if not ok and f][:12]}")

if __name__ == "__main__":
    what, kind, which, a = *sys.argv[1:4], sys.argv[4:]
    if what == "every": every(kind, which, float(a[0]), int(a[1]) if a[1:] else None)
    else: show(kind, which, a or list(K.LEVELS))
