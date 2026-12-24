"""A try and no test: what does the product's clock setting do in a real recording whose clock is off? The Athens recording with the noise far away runs about 400 millionths against its songs (tests/f30_clock2.py).
`clock` measures it in three pieces of 10 s; then six other pieces are asked without and with the setting. The pieces were picked by hand before the first run, one in each of nine songs.
usage: python3 tests/product_clock.py      writes results/product/product_clock.json"""
import json, sys, time; sys.path[:0] = ["versions", "tests", "tonewitness"]
import engine as E, numpy as np
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
HERE = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    C, (rate, X) = E.Catalogue(HERE / "data/f33/own"), wavfile.read(HERE / "data/dl_athens/recordings__low_t.wav", mmap=True); cut = lambda a: signal.resample_poly(X[a * rate:(a + 10) * rate].astype(np.float32) / 32768, E.SR // rate, 1); R = {"titles": len(C.facts), "limit": round(C.limit, 1), "measured": [], "asked": {}}
    for a in (60, 700, 1800): t = time.time(); R["measured"].append([a, C.measure(cut(a)), round(time.time() - t, 1)]); print(R["measured"][-1], flush=True)
    for clock in (0, 400): C.clock = clock; R["asked"][clock] = [[a, C.ask(cut(a))] for a in (205, 610, 1005, 1410, 2005, 2420)]; print(clock, [q and q["evidence"] for _, q in R["asked"][clock]], flush=True)
    (HERE / "results/product/product_clock.json").write_text(json.dumps(R))
