"""How loud is the noise in the Athens recordings? A look, no test. Level in the gaps between two songs, where only the noise sounds, against the level of the songs next to them. Writes results/f30/f30_gaps.json."""
import json, sys; sys.path[:0] = ["versions", "tests"]
import f33_log as F, numpy as np
from scipy.io import wavfile

T, out = F.truth(), {}
for level in T:
    r, x = wavfile.read(F.N.ATHENS / f"recordings__{level}_t.wav"); x = x.astype(float) / 32768; x = x if x.ndim == 1 else x.mean(1); power = lambda a, z: float(np.mean(x[int(a * r):int(z * r)] ** 2)); d = []
    for (_, a0, z0, _), (_, a1, z1, _) in zip(T[level][:-1], T[level][1:]):
        if a1 - z0 > 1.5: d.append((power(z0 + .7, a1 - .3), (power(z0 - 40, z0 - 20) + power(a1 + 20, a1 + 40)) / 2))
    both = [10 * np.log10(s / n) for n, s in d]; song = [10 * np.log10(max(s - n, 1e-12) / n) for n, s in d]; out[level] = dict(gaps=len(d), over=round(float(np.median(both)), 1), song=round(float(np.median(song)), 1), least=round(min(both), 1), most=round(max(both), 1))
    print(level, out[level], flush=True)
(F.N.HERE / "results/f30/f30_gaps.json").write_text(json.dumps(out))
