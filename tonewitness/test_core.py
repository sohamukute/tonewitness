"""The browser's engine (web/core.c) against the tested one (v9.py, v10.py), number by number. v9 and v10 are loaded a second time with the browser's sample
rate, 16,384 Hz instead of 32,000: frames of the same length in seconds, the same bins up to 7,900 Hz, everything else as frozen.
usage: python3 tonewitness/test_core.py"""
import ctypes, subprocess, sys, time, types
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / d) for d in ("versions", "tests")]
import fresh   # one thread for each library
import numpy as np
from scipy import signal

SR = 16384

def native():
    so, c = HERE / "web/core.so", HERE / "web/core.c"
    if not so.exists() or so.stat().st_mtime < c.stat().st_mtime: subprocess.run(["gcc", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True)
    L = ctypes.CDLL(str(so)); L.judge.restype = ctypes.c_double; L.start(); return L

class Core:
    """The same calls that the page makes."""
    def __init__(self):
        self.L = native(); self.song = np.ctypeslib.as_array((ctypes.c_int16 * (126 * SR)).in_dll(self.L, "song")); self.rec = np.ctypeslib.as_array((ctypes.c_float * (10 * SR + 512)).in_dll(self.L, "rec")); self.out = np.ctypeslib.as_array((ctypes.c_double * 16).in_dll(self.L, "out"))
    def hear(self, x): self.rec[:len(x)] = x; self.L.hear(len(x))
    def load(self, y): self.song[:len(y)] = y; self.n = len(y)
    def search(self): self.L.search(self.n); return [(self.out[2 * j], int(self.out[2 * j + 1])) for j in range(3) if self.out[2 * j] >= 0]
    def judge(self, at, laws=1): self.L.judge(self.n, int(at), laws); return tuple(self.out[:3])

def slow(name, **new):
    """v9 or v10 once more, with other constants."""
    text = (HERE.parent / "versions" / f"{name}.py").read_text()
    for a, b in new.items():
        assert text.count(a) == 1, a; text = text.replace(a, b)
    m = types.ModuleType(name + "_16k"); m.__file__ = str(HERE.parent / "versions" / f"{name}.py"); return m, text

def models():
    m9, t9 = slow("v9", **{"SR, W, HOP, FINE = 32000, 1000, 500, 125": "SR, W, HOP, FINE = 16384, 512, 256, 64", "LONG = 4000 ": "LONG = 2048 ", "4800, 13000])": "4800, 7900])", "(13000 * w - 1)": "(7900 * w - 1)"}); exec(compile(t9, "v9_16k", "exec"), m9.__dict__)
    m10, t10 = slow("v10", **{"LONG, EVERY = 5.0, 4 ": "LONG, EVERY = 0.0, 2 "}); old = sys.modules["v9"] if "v9" in sys.modules else None; sys.modules["v9"] = m9
    try: exec(compile(t10, "v10_16k", "exec"), m10.__dict__)
    finally: sys.modules.pop("v9"); sys.modules.update({"v9": old} if old else {})
    return m9, m10

def main():
    import v9, v10, v9_bench as B
    m9, m10 = models(); E, core = m10.Everywhere(), Core(); C, rng = v9.Collection(B.DIR), np.random.default_rng(5); at16 = lambda x: signal.resample_poly(x, 64, 125)
    R = [r for r in B.recordings("look")]; worst, times = [0, 0, 0], [0, 0, 0]; number = {s[0]: i for i, s in enumerate(C.songs)}; shown = 0
    for d in (2.0, 5.0, 10.0):
        for r in [R[int(i)] for i in rng.integers(0, len(R), 4)]:
            x = at16(B.sound(r, d)).astype(np.float32)[:int(d * SR)]; own = next(iter(B.own(r["reference_id"]))); m = number[own]; y = np.rint(at16(C.song(m).astype(float))[:126 * SR]).clip(-32768, 32767).astype(np.int16)
            t0 = time.time(); core.hear(x); core.load(y); mine = core.search(); t1 = time.time()
            U = m9.phases(x.astype(np.float64)); every = 2; q, n = E.recording(x, every); F, e = E.song(y, every); w, starts = E.weights(e, n); T = E.nats(q, F, w, starts, n, every); s = int(T.argmax()) * 256
            assert mine[0][1] == s, (mine, s, T.max()); worst[0] = max(worst[0], abs(mine[0][0] - T.max()) / max(T.max(), 1))
            for place in (s, s + 40 * 256, s // 2):                                                               # the right place and two wrong ones
                for j, (z, at, dr, way) in enumerate(t for t in m9.judge(U, y, place) if not t[3][1]):
                    pass
                tries = [t for t in m9.judge(U, y, place) if not t[3][1]]; first, law = max(t[0] for t in tries), max((m9.law(t[3], t[2]), t[1], t[2]) for t in tries)
                a = core.judge(place, 0); t2 = time.time(); b = core.judge(place, 1); times[2] += time.time() - t2; times[1] += 1
                worst[1] = max(worst[1], abs(a[0] - first) / max(abs(first), 1)); worst[2] = max(worst[2], abs(b[0] - law[0]) / max(abs(law[0]), 1))
                if place == s and b[0] > 11: assert b[1] == law[1] and abs(b[2] - law[2]) < 1e-9, (b, law)
                if place == s: print(f"{d:4.0f} s  search {mine[0][0]:7.1f} = {T.max():7.1f}   first look {a[0]:7.1f} = {first:7.1f}   judge {b[0]:7.1f} = {law[0]:7.1f} at {b[1] / SR:.3f} s")
            times[0] += t1 - t0; shown += 1
    print(f"largest difference: search {worst[0]:.1e}, first look {worst[1]:.1e}, judge {worst[2]:.1e}; search of 126 s {times[0] / shown * 1000:.0f} ms, judge {times[2] / times[1] * 1000:.0f} ms"); assert max(worst) < 0.02

if __name__ == "__main__": main()
