"""Spectra to tune v4 on. All clips here were seen before; the reserve stays closed.
real: the 40 clips of the phone recording. same: the same 40 through phone.room, 4 rooms each. sim: 240 other clips, edits as in
F10, through phone.room. clean: the same 240 without the room. hard: the three edits v3 was weak on in F3, no room.
time: cuts, loops, shuffles, stutters and ramps through phone.room.
usage: python3 tests/v4_dev.py          writes data/v4_dev/*.npy and queries.json"""
import json, multiprocessing as mp, random, sys
import numpy as np
import phone_try as T
from phone_try import P, R, key
import bench, fresh, scale

OUT = P.HERE / "data/v4_dev"


def make(z):
    set_, i, clip, cond, v = z
    rng = np.random.default_rng([i, len(set_)])
    if set_ in ("hard", "time"):
        q, _ = fresh.ask(fresh.decode(FILES[clip]), cond, v); q = P.room(q, rng) if set_ == "time" else q
    elif set_ == "same":
        q = P.room(PLAY[i % 40], rng)
    else:
        q, _ = bench.make_query(fresh.decode(FILES[clip]), cond, v, random.Random(f"v4{clip}"))
        q = P.room(q, rng) if set_ == "sim" else bench.mp3(0.9 * q / (np.abs(q).max() + 1e-9), 128)
    return R.cqt(np.asarray(q)[:10 * R.SR]).astype(np.float32)


if __name__ == "__main__":
    P.hush(); OUT.mkdir(exist_ok=True); only = sys.argv[1:]; fresh.SPEECH = fresh.espeak()
    T.small(); names = [n for n in T.small().names if n not in T.own]
    FILES = {f.stem: f for f in scale.clips()}; rng = random.Random(4); rng.shuffle(names)
    edits = [("speed", 1.0)] * 60 + [("speed", rng.choice(bench.MEASURED)) for _ in range(60)] + [("tempo", (0.9, 1.1, 1.2)[i % 3]) for i in range(60)] + [("pitch", (-2, 2, 4)[i % 3]) for i in range(60)]
    x = R.decode(P.PLAY); at = P.find(x, key); PLAY = [x[int(t * R.SR):int((t + 10) * R.SR)] for t in at]
    rec = R.decode(P.HERE / "data/phone/iphone_1.m4a"); at = P.find(rec, key)
    jobs = {"same": [("same", i, key[i % 40]["clip"], key[i % 40]["cond"], key[i % 40]["value"]) for i in range(160)]}
    for s in ("sim", "clean"):
        jobs[s] = [(s, i, n, c, v) for i, (n, (c, v)) in enumerate(zip(names, edits))]
    jobs["hard"] = [("hard", i, n, *fresh.HARD[i % 3]) for i, n in enumerate(names[240:360])]
    jobs["time"] = [("time", i, n, *fresh.TIME[i % 7]) for i, n in enumerate(names[360:479])]
    np.save(OUT / "real.npy", np.array([R.cqt(rec[int(t * R.SR):int((t + 10) * R.SR)]) for t in at], np.float32))
    with mp.get_context("fork").Pool(14) as pool:
        for s, j in jobs.items():
            if only and s not in only: continue
            S = pool.map(make, j, chunksize=2); n = min(a.shape[1] for a in S); np.save(OUT / f"{s}.npy", np.array([a[:, :n] for a in S])); print(s, len(S), n)
    (OUT / "queries.json").write_text(json.dumps({"real": [(k["clip"], k["cond"], k["value"]) for k in key]} | {s: [z[2:] for z in j] for s, j in jobs.items()}))
