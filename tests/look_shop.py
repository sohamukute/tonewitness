"""A look at real shops, no test: a film of the opening day of a Kmart in 1989 against tapes that Kmart sent to its shops, with version 8, because tape machines do not keep their speed.
usage, from the project folder: python3 tests/look_shop.py peaks | ask I N [back] | show"""
import pickle, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh, v8        # fresh first: one thread for each library
import numpy as np

HERE = Path(__file__).resolve().parent.parent; SRC, DIR, SR = HERE / "data/dl_realshop", HERE / "data/look_shop", v8.SR; PIECE, LAP, WINDOW, STEP = 180, 20, 10, 5
def piece(job):
    """3 minutes of a tape, 20 s of them in the next piece too: its peaks, and the peaks of the same sound backwards."""
    f, a = job; r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(PIECE), "-i", str(f), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True); x = np.frombuffer(r.stdout, np.float32)
    return [((back, f"{f.stem} {a}"), v8.peaks(x[::-1] if back else x)) for back in (0, 1)] if len(x) > 20 * SR else []
def seconds(f): return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout)
def film(f=None):
    x = v8.decode(f or next((SRC / "film").glob("acme*"))); return [(a, v8.peaks(x[a * SR:(a + WINDOW) * SR]), float(np.sqrt(np.mean(x[a * SR:(a + WINDOW) * SR] ** 2)))) for a in range(0, len(x) // SR - WINDOW + 1, STEP)]
def peaks():
    DIR.mkdir(exist_ok=True)
    with Pool(3) as p: P = dict(r for t in p.imap_unordered(piece, [(f, a) for f in sorted((SRC / "tapes").glob("*.ogg")) for a in range(0, int(seconds(f)) - LAP, PIECE - LAP)]) for r in t)
    (DIR / "tapes.pkl").write_bytes(pickle.dumps(P, 5)); F = film(); (DIR / "film.pkl").write_bytes(pickle.dumps(F, 5)); print(len(P), "pieces,", len(F), "windows of the film")
def ask(i, n, back=""):
    P, F = (pickle.loads((DIR / f"{w}.pkl").read_bytes()) for w in ("tapes", "film")); C = v8.Catalogue({k[1]: p for k, p in P.items() if k[0] == bool(back)}); out = {}
    for a, q, _ in F[int(i)::int(n)]: r = C.search(q, WINDOW) if q.shape[1] else []; out[a] = (C.name(r, WINDOW), [tuple(g) for g in r[:3]])
    (DIR / f"ask{back}_{i}_{n}.pkl").write_bytes(pickle.dumps((C.places + v8.ABOVE, out), 5)); print("done", i, n, back, sum(r[0] is not None for r in out.values()), "names")
def show():
    for back in ("", "back"):
        A = {}; bar = 0
        for f in DIR.glob(f"ask{back}_[0-9]*.pkl"): bar, r = pickle.loads(f.read_bytes()); A |= r
        named = {a: (r[0], *next(g for g in r[1] if g[0] == r[0])[1:]) for a, r in sorted(A.items()) if r[0]}; row, best = [], []
        for a, (n, z, at, speed, shift) in named.items():                                    # three in a row on one tape whose place moves along with the film
            tape, start = n.rsplit(" ", 1); t = float(start) + at; ok = row and row[-1][1] == tape and a - row[-1][0] == STEP and abs(t - row[-1][2] - STEP * speed) <= .5; row = row + [(a, tape, t, z, speed)] if ok else [(a, tape, t, z, speed)]
            if len(row) == 3: best += row
            elif len(row) > 3: best.append(row[-1])
        print(f"{'tapes backwards' if back else 'tapes'}: {len(A)} windows, limit {bar:.1f} nats, {len(named)} names, {len(best)} of them in rows of three and more; strongest first answer {max((r[1][0][1] for r in A.values() if r[1]), default=0):.1f}")
        for r in best: print("   film {:5.0f} s   {} at {:7.1f} s   {:5.1f} nats   speed {:.4f}".format(*r))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
