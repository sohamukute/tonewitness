"""v9.Collection.votes with a tenth of the memory, bit for bit the same (lean.c). Import it, and v9 and v10 use it; their frozen files stay as they are.
usage: python3 versions/lean.py      compares both on recordings of SD-RR's learning half and on pieces of songs"""
import ctypes, subprocess
from pathlib import Path
import numpy as np
import v9
from v9 import GAIN, J, LOUD, PATCH, SR

HERE = Path(__file__).resolve().parent
sorted_votes = v9.Collection.votes


def library():
    so = HERE / "data" / "lean.so"
    if not so.exists() or so.stat().st_mtime < (HERE / "lean.c").stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "lean.c")], check=True)
    return ctypes.CDLL(str(so))


def votes(self, x):
    """The first half is v9's own, line by line."""
    S = v9.frames(x, self.half, v9.LO, v9.HI)
    m, L = len(S) - 2 * J, np.abs(S)
    if m < 1:
        return np.zeros(self.size, np.float32)
    low = L[:m].copy()
    for j in range(2, 2 * J + 1, 2):
        np.minimum(low, L[j:m + j], out=low)
    least = 1 - min(1 - LOUD[0], max(1 - LOUD[-1], 0.5 * SR / len(x)))
    loud = np.stack([low > q for q in np.quantile(low, LOUD, axis=0)]).sum(0)
    k, t = np.nonzero(((low > np.quantile(low, least, axis=0)) & (loud > 0)).T)
    key = v9.code(S, t, k, 2)
    w = self.worth[key] + np.array(GAIN, np.float32)[loud[t, k] - 1]
    s, n = self.first[key], self.first[key + 1] - self.first[key]
    ok = (n > 0) & (w > 0)
    s, n, w, t, patch = s[ok], n[ok], w[ok], t[ok], (k // PATCH[0] * (m // PATCH[1] + 1) + t // PATCH[1])[ok]
    w = np.minimum(w * 16, 255).astype(np.uint8)
    i = np.lexsort((-w.astype(int), patch))
    last, v, at = np.zeros(self.size, np.uint32), np.zeros(self.size, np.uint32), np.asarray(self.at)
    p = [np.ascontiguousarray(a) for a in (at, s[i].astype(np.int64), n[i].astype(np.int64), t[i].astype(np.int32), w[i], patch[i].astype(np.uint32) + 1)]
    library().votes(*(a.ctypes.data_as(ctypes.c_void_p) for a in p), ctypes.c_int64(len(i)), last.ctypes.data_as(ctypes.c_void_p), v.ctypes.data_as(ctypes.c_void_p))
    v[0] = 0
    return (v / np.float32(16)).astype(np.float32)


v9.Collection.votes = votes


if __name__ == "__main__":
    import sys, time
    sys.path[:0] = ["tests"]
    import v9_bench as B
    C, rng = v9.Collection(B.DIR), np.random.default_rng(0)
    xs = [B.sound(r, s) for r in B.recordings("look")[:6] for s in (10.0, 2.0, 1.0)] + [C.song(int(m))[320000:640000].astype(float) for m in rng.integers(0, 496, 4)] + [rng.normal(size=32000) * 1000]
    assert not votes(C, np.zeros(32000)).any() and not votes(C, np.zeros(9000)).any()              # silence has no keys; v9's own count stops there with an error
    a = b = 0
    for x in xs:
        t0 = time.time(); u = sorted_votes(C, x); t1 = time.time(); v = votes(C, x); a, b = a + t1 - t0, b + time.time() - t1
        assert u.dtype == v.dtype and (u == v).all(), len(x)
    print(len(xs), f"sounds, same votes everywhere; sorting {a:.1f} s, counting {b:.1f} s")
