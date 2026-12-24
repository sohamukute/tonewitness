"""After F29, a look and no test: most of the missed London recordings begin before the clip does (names ending in -0), and version 10 never looks at such places. Here every
clip has eight seconds of silence in front, search and judge are unchanged, and the 213 recordings are asked again among the 200 London clips.
usage: python3 tests/f29_lead.py make | ask I N | show"""
import sys; sys.path[:0] = ["versions", "tests"]
import fresh, pickle, numpy as np
import sdrr, v9, v10, v10_new as N
from sdrr8 import stored
LEAD, DIR, OUT = 8 * v9.SR, N.HERE / "data/f29/lead", lambda i: N.HERE / f"results/f29/f29_lead_{i}.pkl"

def make():
    C = N.collection("small"); DIR.mkdir(exist_ok=True)
    v9.Collection.build(((n, np.r_[np.zeros(LEAD, np.float32), C.song(m) / np.float32(32767)]) for m, (n, *_) in enumerate(C.songs) if n.startswith("london")), DIR); D = v9.Collection(DIR); print(len(D.songs), "clips, limit", round(D.bar, 1))

def ask(i, n):
    C, have = v9.Collection(DIR), stored(OUT(i), trim=True); E = v10.Everywhere(); P = type("P", (), {"places": lambda self, C, xs, leave=None: E.places(C, xs)})()
    with open(OUT(i), "ab") as g:
        for k, own, sound, note in [*N.london()][i::n]:
            if k in have: continue
            (found, step), = v9.ask(C, [sound()], P); pickle.dump((k, {"own": own, "found": [(a, z, s - LEAD / v9.SR, d) for a, z, s, d in found[:20]], "step": step, **note}), g, protocol=5); g.flush()

def show():
    L = {}; [L.update(stored(OUT(i))) for i in range(8) if OUT(i).exists()]; A, S = N.answers("london"), N.same(); hours = N.collection("big").songs[-1][2] / v9.SR; bar = np.log((hours + 8708 * 8) * 256 * 93) + 7; t = lambda f: f[0] if f else (None, -99., 0, 0)
    old = {k: t(A[k]["found"])[0] in S[d["own"]] for k, d in L.items()}; new = {k: t(d["found"])[0] in S[d["own"]] for k, d in L.items()}; z = {k: max([q[1] for q in d["found"] if q[0] in S[d["own"]]], default=-99) for k, d in L.items()}; print(len(L), "asked; limit for 8,708 songs with silence in front", round(bar, 1))
    for g in ("", "classical", "pop"): K = [k for k in L if k.startswith(g)]; w = [L[k]["own"] for k in K]; K and print(g or "all", "right first: F29", f"{np.mean([old[k] for k in K]):.2%}", "now among 200", f"{np.mean([new[k] for k in K]):.2%}", "over the limit of 8,708:", f"{np.mean([z[k] >= bar for k in K]):.2%}", "bounds", [f"{100 * b:.1f}" for b in sdrr.bounds([z[k] >= bar for k in K], w)])
    print("still not over the limit:")
    for k in sorted(L, key=lambda k: z[k]):
        if z[k] < bar: q = [q for q in L[k]["found"] if q[0] in S[L[k]["own"]]][:1]; print("  ", k, "right first" if new[k] else "wrong", [(round(a[1], 1), round(a[2] - L[k]["at"], 2), round(a[3] * 1e6)) for a in q])
    late = np.array([[q for q in L[k]["found"] if q[0] in S[L[k]["own"]]][0][2] - L[k]["at"] for k in L if z[k] >= bar and k.endswith("-0")]); print("start of the '-0' recordings less the clip's:", np.percentile(late, [0, 25, 50, 75, 100]).round(2), "before the clip:", int((late < -.02).sum()), "of", len(late)); print("strangers over the limit:", [(k, q[:3]) for k in L for q in L[k]["found"] if q[1] >= bar and q[0] not in S[L[k]["own"]]])

if __name__ == "__main__": what, *a = sys.argv[1:]; globals()[what](*map(int, a))
