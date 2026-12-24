"""Seconds of one processor core for one question with nothing else running: v9 with 496 songs (index and judge; its full scan for one recording alone and for each of five together), v9 with
the clips of F22 on top, v10's complete search (one recording alone, and each of 25 or 5 together), and v8. Made on 24 Dec, because the heat guard had stretched the seconds in the stored answers up to three times. 25 known recordings; no test, only a stopwatch.
usage: python3 tests/v9_time.py       writes results/v9/v9_time.json"""
import json, sys, time
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v9, v10   # fresh first: one thread for each library
import numpy as np
import v9_bench as B, v9_big
from sdrr8 import stored

def clock(f): t = time.process_time(); f(); return time.process_time() - t

R, out = B.recordings("look")[:25], {}
P = v8.Catalogue({k[1]: v for k, v in stored(sdrr.HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()})
for name, C in [("v9", v9.Collection(B.DIR))] + [("big", v9_big.both())] * (v9_big.NEW / "keys.pkl").exists():
    for s in (10.0, 2.0):
        xs = [B.sound(r, s) for r in R]; v9.ask(C, xs[:1]); out[f"{name} {s:.0f}"] = [clock(lambda: v9.ask(C, [x])) for x in xs]                              # one question first, not counted: it also loads the songs
        if name == "big": continue
        S = v9.Scan(); out[f"scan {s:.0f}"] = [clock(lambda: [C.looked(v9.phases(x), p, 8) for x, p in zip(xs[:n], S.places(C, xs[:n], leave=[()] * n))]) / n for n in (1, 5)]
        E = v10.Everywhere(); out[f"every {s:.0f}"] = [clock(lambda: [C.looked(v9.phases(x), p, 8) for x, p in zip(xs[:n], E.places(C, xs[:n]))]) / n for n in ((1, 25) if s > 5 else (5,))]
        ys = [v8.decode(sdrr.HOME / r["query_path"])[:int(s * v8.SR)] for r in R]; P.search(v8.peaks(ys[0]), s); out[f"v8 {s:.0f}"] = [clock(lambda: P.search(v8.peaks(y), s)) for y in ys]
for k, v in out.items(): print(f"{k:8} mean {np.mean(v):.2f} s, middle {np.median(v):.2f}, longest {max(v):.2f}")
(sdrr.HERE / "results/v9/v9_time.json").write_text(json.dumps(out))
