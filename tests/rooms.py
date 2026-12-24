"""Measured rooms and real noise for F31, read straight from the downloaded archives (data/dl_mit, dl_echothief, dl_church, dl_noise). Nothing is unpacked to disk.
mit(): 270 everyday places (Traer and McDermott 2016). echothief(): 115 big and strange places (Warren). church(): St. Jakobus, Ilmenau, 4 sources and 9 microphones. noise(name): one microphone of a DEMAND place, 5 minutes, 16 kHz.
usage: python3 tests/rooms.py      a table of what is there, and a check"""
import io, struct, sys, zipfile, zlib
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile

DATA, SR = Path(__file__).resolve().parent.parent / "data", 32000

def wav(b):
    """Samples of the first channel, -1 to 1, and the rate."""
    r, x = wavfile.read(io.BytesIO(b)); x = x[:, 0] if x.ndim > 1 else x; return x / (2.0 ** 15 if x.dtype == np.int16 else 2.0 ** 31), r                # 24 bit come as the upper part of 32

def zipped(f): z = zipfile.ZipFile(DATA / f); return {n: wav(z.read(n)) for n in sorted(z.namelist()) if n.lower().endswith(".wav") and "__MACOSX" not in n}
def at32(h, n): g = np.gcd(n, SR); return signal.resample_poly(h, SR // g, n // g)
def mit(): return {n.split("/")[-1][:-4]: at32(h, r) for n, (h, r) in zipped("dl_mit/Audio.zip").items()}
def echothief(): return {"/".join(n.split("/")[-2:])[:-4]: at32(h, r) for n, (h, r) in zipped("dl_echothief/EchoThiefImpulseResponseLibrary.zip").items()}
def noise(name, channel=1): z = zipfile.ZipFile(DATA / f"dl_noise/{name}_16k.zip"); return wav(z.read(f"{name}/ch{channel:02}.wav"))

def hdf5(f, want):
    """Arrays of an HDF5 file by name: only what this one file needs (newer headers, links in one block, chunks in an old tree, deflate and shuffle)."""
    b = Path(f).read_bytes(); u = lambda s, a: struct.unpack_from("<" + s, b, a); out = {}
    def messages(a):
        flags = b[a + 5]; p = a + 6 + 16 * bool(flags & 32) + 4 * bool(flags & 16); n = 1 << (flags & 3); size = int.from_bytes(b[p:p + n], "little"); parts = [(p + n, p + n + size)]
        for q, end in parts:
            while q + 4 <= end:
                kind, size, _ = u("BHB", q); q += 4 + 2 * bool(flags & 4)
                if kind == 16: c, m = u("2Q", q); parts.append((c + 4, c + m - 4))
                yield kind, q, size; q += size
    def chunks(a, n):
        assert b[a:a + 4] == b"TREE"; level, used = u("BH", a + 5); p = a + 24
        for _ in range(used):
            size, mask, *at = u(f"2I{n}Q", p); p += 8 + 8 * n; child, = u("Q", p); p += 8
            if level: yield from chunks(child, n)
            else: yield size, at[:-1], child
    for name in want:
        i = b.index(name.encode()); a, = u("Q", i + len(name)); shape = kind = None; filters = []
        for k, q, size in messages(a):
            if k == 1: n = b[q + 1]; shape = u(f"{n}Q", q + 4)
            elif k == 3: kind = {(1, 8): "<f8", (1, 4): "<f4"}[b[q] & 15, u("I", q + 4)[0]]
            elif k == 11:
                p = q + 2 if b[q] == 2 else q + 8
                for _ in range(b[q + 1]): d, = u("H", p); m = u("3H", p + 2) if b[q] == 1 or d >= 256 else (0, *u("2H", p + 2)); p += 8 if b[q] == 1 or d >= 256 else 6; p += m[0] + 4 * m[2]; filters.append(d)
            elif k == 8: assert b[q] == 3 and b[q + 1] == 2, (name, b[q], b[q + 1]); n = b[q + 2]; tree, *part = u(f"Q{n}I", q + 3)
        y = np.zeros(shape, kind); part = part[:-1]
        for size, at, c in chunks(tree, n):
            d = b[c:c + size]
            for x in reversed(filters): d = zlib.decompress(d) if x == 1 else np.frombuffer(d, np.uint8).reshape(int(kind[2]), -1).T.tobytes() if x == 2 else d
            v = np.frombuffer(d[:int(np.prod(part)) * int(kind[2])], kind).reshape(part); to = tuple(slice(o, min(o + s, m)) for o, s, m in zip(at, part, shape)); y[to] = v[tuple(slice(0, t.stop - t.start) for t in to)]
        out[name] = y
    return out

def length(h, sr=SR, f=None):
    """Reverberation time in s from the backward sum of the energy, -5 to -25 dB times three; the noise at the end is cut off where the level stops falling."""
    e = np.asarray(h, float) ** 2; e = e[int(e.argmax()):]; k = sr // 100; b = e[:len(e) // k * k].reshape(-1, k).mean(1); floor = np.median(b[-max(len(b) // 10, 3):]); n = int(np.argmax(b < 3 * floor)) or len(b); s = np.cumsum(e[:n * k][::-1])[::-1]; s = 10 * np.log10(s / s[0] + 1e-15)
    a, z = np.argmax(s < -5), np.argmax(s < -25); return 3 * (z - a) / sr if z > a else np.nan

if __name__ == "__main__":
    M, E = mit(), echothief(); T = lambda d: np.array([length(h) for h in d.values()])
    for n, d in (("MIT", M), ("EchoThief", E)): t = T(d); print(n, len(d), "rooms; reverberation time s: smallest, quartiles, longest", np.round(np.nanquantile(t, (0, .25, .5, .75, 1)), 2), "unknown", int(np.isnan(t).sum()))
    H = hdf5(DATA / "dl_church/ROAM-JIL-Omnidirectional.sofa", ["Data.IR", "Data.SamplingRate", "SourcePosition", "ListenerPosition", "ReceiverPosition"]); print({k: v.shape for k, v in H.items()}); [print(k, np.round(v.squeeze(), 2).tolist()) for k, v in H.items() if k != "Data.IR"]
    r = H["Data.IR"].astype(float); print("church, reverberation time:", np.round([[length(h, int(H["Data.SamplingRate"].ravel()[0])) for h in m] for m in r], 2).tolist(), "peak at ms", (np.abs(r).argmax(-1) / H["Data.SamplingRate"].ravel()[0] * 1000).round().tolist())
    for n in ("PRESTO", "TMETRO", "TCAR", "PCAFETER"): x, sr = noise(n); p = signal.welch(x, sr, nperseg=4096); q = lambda a, z: 10 * np.log10(p[1][(p[0] >= a) & (p[0] < z)].sum()); print(n, len(x) / sr, "s", sr, "Hz; dB under 150, 150 to 1000, 1000 to 4000, 4000 to 8000 Hz:", [round(q(*k), 1) for k in ((0, 150), (150, 1000), (1000, 4000), (4000, 8000))])
