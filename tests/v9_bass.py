"""Which recordings of SD-RR does v9 miss with 10 s? Idea from the learning half (24 Dec, 04:10): the pieces that are nearly all bass, which a laptop cannot play. For every recording of a set: the share of the
energy of its piece of the SONG FILE that lies at 300 Hz and above (Welch, 32 kHz, 16,384 samples), and v9's evidence. The prediction for the closed half was written before it was asked (A20).
usage: python3 tests/v9_bass.py SET...     to results/v9/v9_bass.json"""
import json, sys
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh   # one thread for each library
import numpy as np
from scipy import signal, stats
import v9, v9_bench as B
from sdrr8 import stored

out = Path("results/v9/v9_bass.json"); old = json.loads(out.read_text()) if out.exists() else {}; C = v9.Collection(B.DIR); num = {n: i for i, (n, *_) in enumerate(C.songs)}
for which in sys.argv[1:]:
    D, S, rows = stored(B.rows("ask", which, 10.0)), stored(B.rows("askscan", which, 10.0)), []
    assert D and not any(d["step"] == 0 and q not in S for q, d in D.items()), "not all asked and scanned"
    for q, d in D.items():
        a = int(B.AT[q] * v9.SR); f, P = signal.welch(C.song(num[d["clip"]])[a:a + 10 * v9.SR].astype(float), v9.SR, nperseg=16384); r = v9.merge(d["found"], S.get(q, [])); own = [x for x in r if x[0] in B.own(d["clip"])]
        rows.append((q, float(P[f >= 300].sum() / P.sum()), bool(r) and r[0][0] in B.own(d["clip"]), round(float(own[0][1]), 1) if own else None))
    old[which] = rows; rows = sorted(rows, key=lambda r: r[1]); missed = [i for i, r in enumerate(rows) if not r[2]]; got = [r for r in rows if r[3] is not None]
    print(f"{which}: {len(rows)} recordings, missed {len(missed)}; place in the order of least sound from 300 Hz (1 is least), and that share: {[(rows[i][0], i + 1, f'{rows[i][1]:.2%}') for i in missed]}; rank correlation of share and nats {stats.spearmanr([r[1] for r in got], [r[3] for r in got])[0]:.2f}; the 5% with least hold {np.median([r[3] or 0 for r in rows[:len(rows) // 20]]):.0f} nats in the middle, all {np.median([r[3] or 0 for r in rows]):.0f}")
out.write_text(json.dumps(old))
