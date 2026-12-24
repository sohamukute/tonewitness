"""A look, no test: 5 s that somebody filmed with a phone in a Kmart in April 2014, asked once. The caption names the song. Catalogue: the eight previews of 30 s that the shop search gives for it; then the 711 songs of SD-RR, where nothing may be found.
usage, from the project folder: python3 tests/look_clip.py"""
import sys
from pathlib import Path
sys.path[:0] = ["tonewitness", "versions", "tests"]
import engine as E, v9
import numpy as np
SRC, DIR = Path("data/dl_realshop/clip"), Path("data/look_shop/clip"); DIR.mkdir(parents=True, exist_ok=True)
C = E.Catalogue(DIR); C.change([(f.stem, lambda f=f: E.decode(f), {}) for f in sorted(SRC.glob("preview_*.m4a"))]) if not C.facts else None
x = E.decode(SRC / "kmart2014.mp4"); u = C.hear(x); print(f"{len(x) / E.SR:.2f} s of sound, limit for these previews {C.limit:.1f} nats")
print("the product says:", C.ask(x, thorough=True)); (found, step), = v9.ask(C.C, [u], C.every); print("best three:", [(n, round(float(z), 1), round(s / E.SR - 8, 2)) for n, z, s, *_ in found[:3]], "step", step)
import v10_new as N, v10
S = N.collection("small"); (found, step), = v9.ask(S, [u]); P = N.Pieces(S); w, = v10.Everywhere().places(P, [u]); late = S.looked(v9.phases(u), [r for r in dict.fromkeys(P.back(*r) for r in w)], 8)
print(f"711 songs, limit {S.bar:.1f}: best of the quick steps", [(n, round(float(z), 1)) for n, z, *_ in found[:2]], "best of the complete search", [(n, round(float(z), 1)) for n, z, *_ in late[:2]])
