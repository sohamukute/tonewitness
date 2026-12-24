"""Which recording did the Kmart of 2014 play? The program named a version released in 2026. Catalogue: that version, the previews of the recording of 2010 (the shop's two entries hold the same sound) and of its two official videos, which are cut from other parts of the song.
usage, from the project folder: python3 tests/look_versions.py"""
import sys
from pathlib import Path
sys.path[:0] = ["tonewitness", "versions", "tests"]
import engine as E, v9
import numpy as np
SRC, DIR = Path("data/dl_realshop"), Path("data/look_shop/versions"); DIR.mkdir(parents=True, exist_ok=True)
F = {"version of 2026": "clip/preview_1.m4a", "recording of 2010": "clip/preview_0.m4a", "video of 2010": "clip2/video_0.m4v", "video of 2011": "clip2/video_1.m4v"}
C = E.Catalogue(DIR); C.change([(n, lambda f=f: E.decode(SRC / f), {}) for n, f in F.items()]) if not C.facts else None; print("limit", round(float(C.limit), 1))
def best(x):
    (found, step), = v9.ask(C.C, [C.hear(x)], C.every); return {n: (round(float(z), 1), round(s / E.SR - 8, 2)) for n, z, s, *_ in reversed(found)}
print("the clip from the Kmart:", best(E.decode(SRC / "clip/kmart2014.mp4")), flush=True)
for n in ("video of 2010", "video of 2011", "version of 2026"):
    x = E.decode(SRC / F[n]); [print(n, "from", a, best(x[a * E.SR:(a + 5) * E.SR]), flush=True) for a in range(0, 25, 5)]
