"""How much of the phase is left after a loudspeaker, a room and a phone? A description, no test. For the fresh recordings of the learning half that v9 found, at the place it found: how well the
phases of recording and song agree in each band, weighted by the song's loudness: |sum of |S| e^(i difference)| / sum of |S|. 1: the difference is the same all the time. 0: it is random.
usage: python3 tests/v9_left.py [N]     to results/v9/v9_left.npz"""
import sys
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
import v9, v9_bench as B
from sdrr8 import stored

C, D, rng = v9.Collection(B.DIR), stored(B.rows("ask", "new", 10.0)), np.random.default_rng(4); num = {n: i for i, (n, *_) in enumerate(C.songs)}; R = {r["query_id"]: r for r in B.recordings("new")}
right = [q for q in D if D[q]["found"] and D[q]["found"][0][0] in B.own(D[q]["clip"])]; q = right[:int(sys.argv[1]) if len(sys.argv) > 1 else None]; out = {k: [] for k in ("short", "long", "short wrong", "long wrong")}
for name in q:
    U = v9.phases(B.sound(R[name], 10.0)); song, z, at, d = D[name]["found"][0][:4]; y = C.song(num[song]); s = int(at * v9.SR)
    far = [t for t in range(0, len(y) - 10 * v9.SR, v9.SR) if abs(t - s) > 12 * v9.SR]; places = [(s, "")] + ([(int(rng.choice(far)), " wrong")] if far else [])
    for t, kind in places:
        for _, _, _, way in v9.judge(U, y, t):
            if way[1]: continue                                                     # the number that changes
            w, _, u, Y, P = way; out[("short" if w == v9.W else "long") + kind].append(np.sqrt(P) / (np.abs(Y).sum(0) + 1e-9))
np.savez("results/v9/v9_left.npz", q=q, f_short=v9.bins(v9.W)[2], f_long=v9.bins(v9.LONG)[2], **{k.replace(" ", "_"): np.array(v, np.float32) for k, v in out.items()})
E = v9.EDGES
for k, v in out.items():
    f = v9.bins(v9.W if k.startswith("short") else v9.LONG)[2]; v = np.array(v); m = np.stack([v[:, (f >= a) & (f < b)].mean(1) for a, b in zip(E, E[1:])], 1)
    print(f"{k:12} {len(v)} recordings, middle (quarter to three quarters) for each part of the spectrum:", "; ".join(f"{a}-{b} Hz {np.median(c):.2f} ({np.quantile(c, .25):.2f} to {np.quantile(c, .75):.2f})" for a, b, c in zip(E, E[1:], m.T)), f"| all bands {np.median(v.mean(1)):.3f}")
