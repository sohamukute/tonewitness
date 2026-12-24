"""F22: v9 as frozen in a collection five times as big: the 496 songs of SD-RR and our 7,989 clips of 30 s. The clips' sound takes 15 GB and may be deleted after the test.
usage: python3 tests/v9_big.py make                data/v9_big: sound and keys of the clips; can be stopped and started again
       python3 tests/v9_big.py ask SET SECONDS N   the first N recordings against both, without the scan; rows to results/v9/v9_askbig_SET_SECONDS.pkl
       python3 tests/v9_big.py show SET SECONDS    next to the answers of the small collection, also without the scan"""
import json, pickle, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import v9_bench as B, scale, sdrr, v4, v8, v9
from sdrr8 import stored

NEW = B.DIR.with_name("v9_big")

class Two:
    """Two sounds one after the other."""
    def __init__(self, a, b): self.a, self.b = a, b
    def __len__(self): return len(self.a) + len(self.b)
    def __getitem__(self, s): n = len(self.a); return np.concatenate([self.a[s.start:s.stop], self.b[max(s.start - n, 0):max(s.stop - n, 0)]])

def make():
    NEW.mkdir(exist_ok=True); have, t0 = stored(NEW / "keys.pkl", trim=True), time.time(); size = sum(r[0] for r in have.values())
    with open(NEW / "songs.i16", "ab") as f, open(NEW / "keys.pkl", "ab") as g:
        f.truncate(size * 2)
        for i, p in enumerate(scale.clips() + v4.reserve()):
            if p.stem in have: continue
            try: y = np.clip(np.round(v8.decode(p) * 32767), -32768, 32767).astype(np.int16)
            except Exception: y = np.zeros(0, np.int16)                         # a file ffmpeg cannot read
            y = np.pad(y, (0, -len(y) % v9.HOP)); f.write(y.tobytes()); f.flush(); pickle.dump((p.stem, (len(y), *(v9.keys(y) if len(y) > v9.SR else (np.zeros(0, np.uint32), np.zeros(0, np.int64))))), g, protocol=5); g.flush()
            if i % 500 == 499: print(i + 1, "clips", f"{time.time() - t0:.0f} s", flush=True)

def both():
    """The two collections as one, with everything else as in v9."""
    C, K = v9.Collection(B.DIR), stored(NEW / "keys.pkl"); n, first = C.songs[-1][2], C.first; ks, ts = [np.repeat(np.arange(len(first) - 1, dtype=np.uint32), np.diff(first))], [C.at]
    for name, (m, k, t) in K.items():
        if m: C.songs.append(["clip " + name, n, n + m]); ks.append(k); ts.append((t + n // v9.HOP).astype(np.uint32)); n += m
    k = np.concatenate(ks); at = np.concatenate(ts)[np.argsort(k, kind="stable")]; first = np.r_[0, np.bincount(k, minlength=len(first) - 1).cumsum()]
    (NEW / "one").mkdir(exist_ok=True); (NEW / "one/songs.json").write_text(json.dumps(C.songs)); np.savez(NEW / "one/keys.npz", at=at, first=first); (NEW / "one/songs.i16").write_bytes(b"\0\0")
    D = v9.Collection(NEW / "one"); D.sound = Two(C.sound, np.memmap(NEW / "songs.i16", np.int16, "r")); assert len(D.sound) == D.songs[-1][2]; return D

if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "make": make()
    elif what == "ask":
        s, out = float(a[1]), B.rows("askbig", a[0], float(a[1])); C, have, t0 = both(), stored(out, trim=True), time.time(); print(len(C.songs), "songs and clips,", round(C.songs[-1][2] / v9.SR / 3600, 1), "h, bar", round(C.bar, 1), flush=True)
        with open(out, "ab") as f:
            for r in B.recordings(a[0])[:int(a[2])]:
                if r["query_id"] in have: continue
                x = B.sound(r, s); t = time.process_time(); (found, step), = v9.ask(C, [x]); pickle.dump((r["query_id"], {"clip": r["reference_id"], "found": found[:20], "step": step, "s": time.process_time() - t, "bar": C.bar}), f, protocol=5); f.flush()
        print(f"{time.time() - t0:.0f} s")
    else:
        s = float(a[1]); small, big = stored(B.rows("ask", a[0], s)), stored(B.rows("askbig", a[0], s)); n = [k for k in big if k in small]; who = [big[k]["clip"] for k in n]; bar = v9.Collection(B.DIR).bar
        for name, F, b in (("496 songs", small, bar), ("with the clips", big, big[n[0]]["bar"])):
            first = [bool(F[k]["found"]) and F[k]["found"][0][0] in B.own(F[k]["clip"]) for k in n]; sure = [bool(F[k]["found"]) and F[k]["found"][0][1] >= b for k in n]; ok = np.logical_and(first, sure)
            print(f"{name}, {s} s, {len(n)} recordings, bar {b:.1f}: right song first {np.mean(first):.2%}, named right {np.mean(ok):.2%} {[f'{v:.2%}' for v in sdrr.bounds(ok, who)]}, {np.mean([F[k]['s'] for k in n]):.2f} s of one core each; named wrong {[(k, *F[k]['found'][0][:3]) for k, f, z in zip(n, first, sure) if z and not f]}")
