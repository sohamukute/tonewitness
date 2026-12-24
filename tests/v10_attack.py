"""A21: the made-up strangers of attack A19 against v10. v9's keys look at a few places; v10 looks at every place with the judge's own measure and hands the best 60 on, so it has more chances to be wrong.
The same collections and the same clean pieces as tests/v9_attack.py: 100 songs of 30 s for each kind, 200 pieces of 10 s from other songs of this kind and 20 from songs that are there.
What v9's first two steps say is read from the rows of A19 (the program has no chance in it, so it would say the same again); only what they leave open is asked here.
usage: python3 tests/v10_attack.py ask KIND ...     rows to results/v10/v10_attack.pkl, can go on after a stop; needs the rows of A19 for this kind
       python3 tests/v10_attack.py show"""
import pickle, sys, tempfile, time
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v10, v9_attack as A   # fresh first: one thread for each library
import numpy as np
from sdrr8 import stored

OUT, SR = scale.HERE / "results/v10/v10_attack.pkl", v9.SR

def sure(q): return bool(q["found"]) and q["found"][0][1] >= q["bar"]
def piece(kind, i): x = A.song(kind, i, True); a = int(np.random.default_rng([20, i]).integers(20 * SR)); return 16000 * x[a:a + 10 * SR] / np.abs(x).max()

if __name__ == "__main__":
    if sys.argv[1] == "ask":
        A.OLD, have, E = scale.clips()[:320], stored(OUT, trim=True), v10.Everywhere()
        for kind in sys.argv[2:]:
            t0 = time.time(); D = stored(A.OUT); todo = [i for i in range(80, 300) if (kind, i) not in have]; assert all((kind, i) in D for i in todo), "A19 first"
            with tempfile.TemporaryDirectory(dir=scale.HERE / "data") as d, open(OUT, "ab") as out:
                C = v9.Collection.build([(f"{kind} {i}", 0.5 * x / np.abs(x).max()) for i in range(100) for x in [A.song(kind, i, False)]], d)
                for a in range(0, len(todo), 40):
                    part = todo[a:a + 40]; new = [i for i in part if not sure(D[kind, i])]; xs = [piece(kind, i) for i in new]; more = {i: C.looked(v9.phases(x), p, 8) for i, x, p in zip(new, xs, E.places(C, xs))} if new else {}
                    for i in part: pickle.dump(((kind, i), {"found": v9.merge(D[kind, i]["found"], more.get(i, []))[:5], "searched": i in more, "bar": C.bar}), out, protocol=5)
                    out.flush()
            print(kind, f"{time.time() - t0:.0f} s", flush=True)
    else:
        D, top = stored(OUT), lambda q: q["found"][0][1] if q["found"] else -99
        for kind in A.KINDS:
            mine, other = ([(k[1], q) for k, q in D.items() if k[0] == kind and (k[1] < 100) == b] for b in (True, False))
            if other: print(f"{kind}: {sum(top(q) >= q['bar'] for _, q in other)} of {len(other)} strangers named, highest {np.sort([top(q) for _, q in other])[::-1][:5].round(1).tolist()}, bar {other[0][1]['bar']:.1f}; own song in the collection: named in {sum(q['found'][0][0] == f'{kind} {i}' and top(q) >= q['bar'] for i, q in mine)} of {len(mine)}")
