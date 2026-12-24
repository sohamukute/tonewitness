"""F23: does a second clip that version 9 named hold the same sound as the clip that was played? The clean files against each other, at the place that the recording pointed to: thousands of nats if they do.
usage: python3 tests/v9_phone_same.py       writes results/v9/v9_phone_same.json"""
import json, sys
sys.path[:0] = ["versions", "tests"]
import fresh, scale, v9, v9_big   # fresh first: one thread for each library
from sdrr8 import stored

if __name__ == "__main__":
    C, out = v9_big.both(), []; num = {n: i for i, (n, *_) in enumerate(C.songs)}
    for (name, n), q in stored(scale.HERE / "results/v9/v9_phone.pkl").items():
        own = "clip " + q["key"]["clip"]; a = int(q["key"]["start"] * v9.SR)
        for other, nats, at, *_ in q["found"]:
            if nats < q["bar"] or other == own: continue
            clean = v9.evidence(v9.phases(C.song(num[own])[a:a + 10 * v9.SR].astype(float)), C.song(num[other]), int(at * v9.SR))[0]; out.append([name, n, own, other, float(nats), float(clean)])
            print(f"recording {name}, piece {n}: {own} was played, {other} was named too with {nats:.0f} nats; the clean files agree with {clean:.0f} nats, limit {q['bar']:.1f}")
    (scale.HERE / "results/v9/v9_phone_same.json").write_text(json.dumps(out))
