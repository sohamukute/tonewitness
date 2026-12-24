"""A look at the product's play log where one title follows another without a pause: hard cuts and cross-fades of 4 s. 16 pieces of 12 s from anywhere inside their titles, through one made-up room, noise as loud as the music.
real: clips of test F31 (used before, so this is a look and no test). same: music made up of the same notes by the same instruments, the hardest case for borders.
usage: python3 tests/product_seams.py FOLDER real|same cut|fade      writes results/product/product_seams_FOLDER_real_cut.json ; show"""
import json, sys; sys.path[:0] = [*([sys.argv[1]] if len(sys.argv) > 2 else []), "versions", "tests", "tonewitness"]
from pathlib import Path
RESULTS = Path(__file__).resolve().parents[1] / "results/product"
def run(folder, music, joint):
    import fresh, numpy as np, engine as E, tempfile
    SR, rng, n, d, f = E.SR, np.random.default_rng([4, music == "real", joint == "cut"]), 16, 12.0, 4.0 if joint == "fade" else 0.0
    if music == "real": C = E.Catalogue("data/f34/dev_titles"); names = [str(x) for x in rng.permutation([s[0] for s in C.C.songs])[:n]]
    else: import demo; tmp = tempfile.TemporaryDirectory(); C = E.Catalogue(tmp.name + "/c"); names = [f"title {i}" for i in range(n)]; C.change([(m, demo.music(30, 900 + i) * .7, {}) for i, m in enumerate(names)])
    x, truth = np.zeros(int((2 * 8 + n * (d - f) + f) * SR)), []; ramp = np.ones(int(d * SR)); k = int(f * SR)
    if k: ramp[:k] = np.sin(np.linspace(0, np.pi / 2, k)); ramp[-k:] = ramp[:k][::-1]
    for i, m in enumerate(names):
        y = C.title(m).astype(float); a = rng.uniform(1, len(y) / SR - d - 1); p = y[int(a * SR):][:len(ramp)]; b = 8 + i * (d - f); x[int(b * SR):int(b * SR) + len(p)] += p / p.std() * ramp; truth.append((m, b, b + d))
    h = rng.normal(size=8000) * np.exp(-np.arange(8000) / 2500); h[0] = 25; x = np.convolve(x, h)[:len(x)]; x = (x / x.std() + rng.normal(size=len(x))) * .1; L = list(C.log(np.array_split(x.astype(np.float32), len(x) // 32000)))
    (RESULTS / f"product_seams_{Path(folder).name}_{music}_{joint}.json").write_text(json.dumps(dict(truth=truth, log=[(p["title"], float(p["start"]), float(p["end"])) for p in L])))
def measure(folder, music, joint):
    import numpy as np
    q = json.loads((RESULTS / f"product_seams_{folder}_{music}_{joint}.json").read_text()); T, L = q["truth"], q["log"]; got = [[p for p in L if p[0] == m and p[2] > b and p[1] < e] for m, b, e in T]
    d = [(g[0][1] - b, g[-1][2] - e) for g, (m, b, e) in zip(got, T) if g]
    if joint == "fade": d = [(min(a, 0) + max(a - 4, 0), max(z, 0) + min(z + 4, 0)) for a, z in d]                 # a title may be said to begin or stop anywhere in the 4 s: only what lies outside counts
    a = np.abs(np.ravel(d)); return dict(plays=len(T), found=sum(bool(g) for g in got), entries=len(L), wrong=sum(all(p[0] != m or p[2] <= b or p[1] >= e for m, b, e in T) for p in L), borders=len(a), middle=float(np.median(a)), half=float(np.mean(a <= .5)), one=float(np.mean(a <= 1)), worst=float(a.max()))
def show():
    for f in sorted(RESULTS.glob("product_seams_*.json")): print(f"{f.stem[14:]:<28}", measure(*f.stem[14:].rsplit("_", 2)))
if __name__ == "__main__": show() if sys.argv[1] == "show" else run(*sys.argv[1:])
