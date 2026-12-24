"""After F30, a look and no test: how much evidence does the judge lose in the Athens recordings because it looks for clock differences of 60 millionths only? The same pieces at the place that was
found, judged with 31 drifts (as frozen) and with 251 from -500 to 500 millionths, for which the limit rises by ln(251 / 31) = 2.1 nats. Every third piece of 10 s, every second one of 2 s.
usage: python3 tests/f30_wide.py        writes results/f30/f30_wide.json"""
import json, sys; sys.path[:0] = ["versions", "tests"]
import fresh, numpy as np, v9, v10_new as N
if __name__ == "__main__":
    A, C, SR = N.answers("athens"), N.collection("small"), v9.SR; num = {s[0]: m for m, s in enumerate(C.songs)}; narrow, wide = v9.DRIFT, np.arange(-500, 501, 4) * 1e-6; more = float(np.log(len(wide) / len(narrow))); turn = {}; sound = {k: f for k, _, f, _ in N.athens()}; R = {}
    for level in ("low", "mid", "high"):
        for s, every in ((10, 3), (2, 2)):
            K = [k for k in sorted(A, key=str) if k[0] == level and k[1] == s][::every]; rows = []
            for k in K:
                d = A[k]; own = [q for q in d["found"] if q[0] == d["own"]]
                if not own: rows.append((-99.0, -99.0, 0.0)); continue
                U, y, at = v9.phases(sound[k]()), C.song(num[d["own"]]), int(round(own[0][2] * SR)); r = []
                for v9.DRIFT in (narrow, wide): v9.turns.cache_clear(); r.append(v9.evidence(U, y, at))
                rows.append((float(r[0][0]), float(r[1][0]), float(r[1][2]) * 1e6))
            a, b, c = np.array(rows).T; R[f"{level} {s}"] = dict(pieces=len(K), middle=[float(np.median(a)), float(np.median(b))], named=[float(np.mean(a >= C.bar)), float(np.mean(b >= C.bar + more))], drift=float(np.median(c[b >= C.bar + more]))); print(level, s, R[f"{level} {s}"], flush=True)
    (N.HERE / "results/f30/f30_wide.json").write_text(json.dumps(R, indent=1))
