"""v8 on the learning half of SD-RR, against all its 496 songs. Each recording is judged with the table that its song did not help to learn.
usage: python3 tests/v8_try.py SET N [TAG]    N recordings (one per song first) against the songs as they are (SET same) or with the learning songs edited (edited),
                                               to results/v8_try_SET[TAG].pkl. What is there already is not asked again."""
import json, pickle, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v8_learn as L

TWINS = {"392": "521", "521": "392", "223": "604", "604": "223"}                   # in SD-RR twice


def told(r, edit, begin):
    """Edit and place right: speed within 1%, pitch within half a semitone, start within 0.1 s of the song."""
    _, _, start, speed, shift = r; return abs(speed / edit[0] - 1) < .01 and abs(shift / 3 - edit[1]) < .5, abs(start / edit[0] - begin) < .1


def report(name, rows, edit):
    first = [r["found"][0] if r["found"] else (None, 0, 0, 1, 0) for r in rows]; hit = np.array([f[0] in (r["clip"], TWINS.get(r["clip"])) for f, r in zip(first, rows)]); ok = np.array([told(f, edit.get(r["clip"], (1.0, 0.0)), r["begin"]) for f, r in zip(first, rows)])
    other = [max((f[1] for f in r["found"] if f[0] not in (r["clip"], TWINS.get(r["clip"]))), default=0) for r in rows]; lo, hi = sdrr.bounds(hit, [r["clip"] for r in rows])
    print(f"{name:<6} {len(rows)} recordings: right song first {hit.mean():.1%} ({lo:.1%} to {hi:.1%}), start right too {np.mean(hit & ok[:, 1]):.1%}, edit right too {np.mean(hit & ok[:, 0]):.1%} | best wrong song, nats: 50, 90, 99, 100% points {np.round(np.quantile(other, [.5, .9, .99, 1]))} | {np.median([r['s'] for r in rows]):.2f} s a search", flush=True)


if __name__ == "__main__":
    name, n, tag = sys.argv[1], int(sys.argv[2]), "".join(sys.argv[3:]); D = L.read(); TABLES = [v8.Table(**t) for t in json.loads((L.DATA / "halves.json").read_text())]; BY = L.half(L.DEV); FILE = sdrr.HERE / f"results/v8_try_{name}{tag}.pkl"
    Q = sorted(D["recording"].items(), key=lambda z: (sum(o["clip"] == z[1]["clip"] and m < z[0] for m, o in D["recording"].items()), z[0]))[:n]; edit = {k: e for k, (e, p) in D["edited"].items()} if name == "edited" else {}
    C = v8.Catalogue({k: D["edited"][k][1] if k in edit else p for k, p in D["same"].items()}, TABLES[0]); rows = pickle.loads(FILE.read_bytes()) if FILE.exists() else []; have = {r["n"] for r in rows}
    for i, (k, q) in enumerate(Q):
        if k in have: continue
        C.table = TABLES[BY[q["clip"]]]; t = time.process_time(); found = C.search(q["peaks"], 10.0)[:12]; rows.append({"n": k, "clip": q["clip"], "begin": q["begin"], "found": found, "dur": 10.0, "near": [x[-1] for x in C.near], "s": time.process_time() - t})
        if i % 20 == 19 or i == len(Q) - 1: FILE.write_bytes(pickle.dumps(rows))
        if i % 100 == 99: report(name, rows, edit)
    report(name, rows, edit)
