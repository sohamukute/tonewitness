"""F23: v9 as frozen with another phone, loudspeaker and room than those of SD-RR: our own five recordings, 40 clips of 10 s each, 10 as they are and 30 edited,
against the 496 songs and 7,989 clips of F22, without the scan. An edited clip is in the collection only at another speed, tempo or pitch: v9 should stay silent.
usage: python3 tests/v9_phone.py ask      rows to results/v9/v9_phone.pkl
       python3 tests/v9_phone.py show"""
import json, pickle, sys, time
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
import phone, scale, v8, v9, v9_big
from sdrr8 import stored

OUT = scale.HERE / "results/v9/v9_phone.pkl"
KEYS = {"iphone_1": "key.json", "A": "key_2.json", "B": "key_2.json", "C": "key_2.json", "D": "key_3.json"}


def cut(name):
    """The 40 clips of a recording: number, what was played, sound. The chirps are found as for v7 and v8."""
    f = scale.HERE / f"data/phone/{name}.m4a"; key = json.loads((f.parent / KEYS[name]).read_text()); x = v8.decode(f); at = phone.find(fresh.decode(f), key)
    return [(i + 1, k, x[int(t * v9.SR):int((t + 10) * v9.SR)] * 32767) for i, (k, t) in enumerate(zip(key, at)) if t >= 0]


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        C, have = v9_big.both(), stored(OUT, trim=True); print(len(C.songs), "songs and clips,", round(C.songs[-1][2] / v9.SR / 3600, 1), "h, bar", round(C.bar, 1), flush=True)
        with open(OUT, "ab") as f:
            for name in KEYS:
                for n, k, x in cut(name):
                    if (name, n) in have: continue
                    t = time.process_time(); (found, step), = v9.ask(C, [x]); pickle.dump(((name, n), {"key": k, "found": found[:20], "step": step, "s": time.process_time() - t, "bar": C.bar}), f, protocol=5); f.flush()
    else:
        D = stored(OUT); own = lambda q: "clip " + q["key"]["clip"]; first = lambda q: bool(q["found"]) and q["found"][0][0] == own(q); names = lambda q: [r[0] for r in q["found"] if r[1] >= q["bar"]]
        for name in [*KEYS, "all"]:
            r = [q for k, q in D.items() if name in (k[0], "all")]; same = [q for q in r if q["key"]["value"] == 1]; other = [q for q in r if q["key"]["value"] != 1]
            print(f"{name}: as they are, right first {sum(map(first, same))} of {len(same)}, named {sum(own(q) in names(q) for q in same)}, middle nats {np.median([q['found'][0][1] for q in same]):.0f}, start off by {1000 * np.median([abs(q['found'][0][2] - q['key']['start']) for q in same if first(q)]):.0f} ms; "
                  f"edited, right first {sum(map(first, other))} of {len(other)}, named {sum(own(q) in names(q) for q in other)}; {np.mean([q['s'] for q in r]):.1f} s each")
        print("wrong names:", [(k, q["key"]["cond"], round(q["key"]["value"], 3), own(q), [(r[0], round(r[1]), round(r[2], 2)) for r in q["found"] if r[1] >= q["bar"] and r[0] != own(q)]) for k, q in D.items() if set(names(q)) - {own(q)}])
        print("missed:", [(k, own(q), [(r[0], round(r[1], 1)) for r in q["found"][:2]]) for k, q in D.items() if q["key"]["value"] == 1 and own(q) not in names(q)])
