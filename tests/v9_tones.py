"""Which tones of a song decide how much evidence v9 gets? For every recording of 10 s: the share of the energy of its piece of the song from f Hz up, and the rank correlation of that share with the nats of the
right song. A description of recordings asked before, no test. usage: python3 tests/v9_tones.py SET...     to results/v9/v9_tones.json"""
import json, sys
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
from scipy import signal, stats
import v9, v9_bench as B

C = v9.Collection(B.DIR); num = {n: i for i, (n, *_) in enumerate(C.songs)}; M = json.loads(Path("results/v9/v9_bass.json").read_text()); rows = [r for w in sys.argv[1:] for r in M[w]]; share = {f: [] for f in (150, 300, 600, 1200, 2400, 4800)}
for q, *_ in rows:
    a = int(B.AT[q] * v9.SR); f, P = signal.welch(C.song(num[q[:3]])[a:a + 10 * v9.SR].astype(float), v9.SR, nperseg=4096)
    for lo in share: share[lo].append(P[f >= lo].sum() / P.sum())
nats = [r[3] if r[3] is not None else -99. for r in rows]; out = {lo: round(float(stats.spearmanr(s, nats)[0]), 2) for lo, s in share.items()}
print(len(rows), "recordings, rank correlation with the nats:", out); Path("results/v9/v9_tones.json").write_text(json.dumps({"n": len(rows), "sets": sys.argv[1:]} | out))
