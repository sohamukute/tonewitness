"""Retrace reference implementation.

decode -> constant-Q spectrogram -> peaks -> triplet keys -> index
query  -> hits -> vote over (track, pitch shift, speed, offset)
       -> receipt (the edit) and certificate (an anytime-valid bound)
"""
import math
import subprocess

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

SR = 16000
HOP = 160                          # 10 ms frames
FPS = SR // HOP
B = 36                             # bins per octave: 3 per semitone
FMIN = 110.0
NB = 5 * B                         # 110 Hz to 3.46 kHz
FREQS = FMIN * 2.0 ** (np.arange(NB) / B)
BW = 2 ** (1 / B) - 1              # Gaussian sigma over centre frequency: one bin

PEAK_BINS, PEAK_FRAMES = 9, 11     # local maximum neighbourhood
PROM_DB = 3.0                      # height over the local mean
REF_PER_S, QUERY_PER_S = 20, 25    # peaks kept per 1 s block

DT_MAX = 2.0                       # partners follow the anchor within this, s
F_MAX = 36                         # and stay within an octave of it, bins
FAN = 5                            # partners per anchor: up to 10 triplets
SPAN_MIN = 0.25                    # t_c - t_a, s
QK = 2.0                           # bins per step of a key's frequency difference
NR = 10                            # levels of a key's time ratio
FQ = int(F_MAX // QK)

M_MAX = 30.0                       # edit prior: pitch within 10 semitones
LA_MAX = math.log(1.7)             # and speed within x1/1.7 .. x1.7
CELL = (1.5, 0.02, 0.1)            # vote cell: bins, log speed, s
TOL = (1.0, 0.015, 0.08)           # box around a cell centre

PROPOSE_S, SEG_S = 4.0, 2.0        # certificate: proposal window, segment length
K, EPS, SAFETY = 10, 1e-3, 10.0
MU = 2.0 ** np.arange(-2, 9)       # mixture of alternative means, 0.25 .. 256

_IB, _IC = np.triu_indices(FAN, 1)


def decode(path, sr=SR):
    """Any file FFmpeg reads -> mono float32 at sr."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def cqt(x):
    """Constant-Q spectrogram in dB, shape (NB, frames), 10 ms frames.

    Each bin is a Gaussian band-pass applied to the whole signal's spectrum,
    with width proportional to its centre frequency. Playing the audio a times
    faster then shifts the output up by B*log2(a) bins and divides its times
    by a.
    """
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN or infinity")
    pad = SR // 2
    n = len(x) + 2 * pad
    n += -n % HOP
    X = np.fft.rfft(np.pad(x, (pad, n - pad - len(x))))
    frames, df = n // HOP, SR / n
    S = np.empty((NB, frames))
    for i, f in enumerate(FREQS):
        s = f * BW
        lo, hi = int((f - 4 * s) / df), int((f + 4 * s) / df) + 1
        band = X[lo:hi] * np.exp(-0.5 * ((np.arange(lo, hi) * df - f) / s) ** 2)
        u = -(-(hi - lo) // frames)  # samples per frame needed to hold the band
        S[i] = np.abs(np.fft.ifft(band, frames * u, norm="forward")).reshape(frames, u).mean(1)
    S = S[:, pad // HOP: pad // HOP + len(x) // HOP]
    return 20 * np.log10(S + 1e-12)


def _vertex(a, b, c):
    """Offset of the top of the parabola through (-1, a), (0, b), (1, c)."""
    d = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(d < 0, 0.5 * (a - c) / d, 0.0)
    return np.clip(v, -0.5, 0.5)


def peaks(S, per_s=REF_PER_S):
    """Most prominent local maxima, at most per_s per 1 s block.
    Returns times (s), fractional bins and prominence (dB), sorted by time."""
    if S.shape[1] < 3:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    prom = S - uniform_filter(S, size=(2 * PEAK_BINS + 1, 4 * PEAK_FRAMES + 1))
    top = (S == maximum_filter(S, size=(PEAK_BINS, PEAK_FRAMES))) & (prom > PROM_DB) & (S > S.max() - 60)
    top[[0, -1], :] = False
    top[:, [0, -1]] = False
    k, f = np.nonzero(top)
    block = f // FPS
    o = np.lexsort((-prom[k, f], block))
    k, f, block = k[o], f[o], block[o]
    keep = np.arange(len(block)) - np.searchsorted(block, block) < per_s
    k, f = k[keep], f[keep]
    t = (f + 0.5 + _vertex(S[k, f - 1], S[k, f], S[k, f + 1])) / FPS
    kb = k + _vertex(S[k - 1, f], S[k, f], S[k + 1, f])
    o = np.argsort(t, kind="stable")
    return t[o], kb[o], prom[k, f][o]


def _partners(t, k):
    """Up to FAN later peaks per anchor, within DT_MAX and F_MAX; -1 pads."""
    out = np.full((len(t), FAN), -1)
    ends = np.searchsorted(t, t + DT_MAX, "right")
    for a in range(len(t)):
        nxt = np.arange(a + 1, ends[a])
        nxt = nxt[np.abs(k[nxt] - k[a]) <= F_MAX][:FAN]
        out[a, : len(nxt)] = nxt
    return out


def triplets(t, k):
    """Keys from an anchor and two of its partners: two frequency differences
    and a ratio of time gaps, all unchanged by resampling, time stretch and
    pitch shift. Returns key, anchor time, anchor bin, span (t_c - t_a)."""
    P = _partners(t, k)
    A = np.repeat(np.arange(len(t)), len(_IB))
    b, c = P[:, _IB].ravel(), P[:, _IC].ravel()
    ok = (b >= 0) & (c >= 0)
    A, b, c = A[ok], b[ok], c[ok]
    span = t[c] - t[A]
    ok = (span >= SPAN_MIN) & (t[b] > t[A]) & (t[c] > t[b])
    A, b, c, span = A[ok], b[ok], c[ok], span[ok]
    q1 = np.rint((k[b] - k[A]) / QK).astype(np.int64) + FQ
    q2 = np.rint((k[c] - k[A]) / QK).astype(np.int64) + FQ
    qr = np.minimum(((t[b] - t[A]) / span * NR).astype(np.int64), NR - 1)
    return (q1 * (2 * FQ + 1) + q2) * NR + qr, t[A], k[A], span


def pairs(t, k):
    """Baseline: Wang-style keys (anchor bin, frequency difference, time
    difference). Speed and pitch edits change all three."""
    P = _partners(t, k)
    A = np.repeat(np.arange(len(t)), FAN)
    p = P.ravel()
    A, p = A[p >= 0], p[p >= 0]
    dt = t[p] - t[A]
    qa = np.rint(k[A] / QK).astype(np.int64)
    qd = np.rint((k[p] - k[A]) / QK).astype(np.int64) + FQ
    qt = np.rint(dt / DT_MAX * 63).astype(np.int64)
    return (qa * (2 * FQ + 1) + qd) * 64 + qt, t[A], k[A], dt


def features(x, keyfn=triplets, per_s=REF_PER_S):
    t, k, _ = peaks(cqt(x), per_s)
    return keyfn(t, k)


class Index:
    """Entries sorted by key. invariant=False gives the pair-hash baseline."""

    def __init__(self, invariant=True):
        self.invariant = invariant
        self.keyfn = triplets if invariant else pairs
        self.names, self.dur, self._parts = [], [], []

    def add(self, name, feats, dur):
        key, ta, ka, span = feats
        self._parts.append((key, np.full(len(key), len(self.names), np.int32),
                            ta.astype(np.float32), ka.astype(np.float32), span.astype(np.float32)))
        self.names.append(name)
        self.dur.append(dur)

    def add_audio(self, name, x):
        self.add(name, features(x, self.keyfn), len(x) / SR)

    def build(self):
        cols = [np.concatenate(c) for c in zip(*self._parts)]
        o = np.argsort(cols[0], kind="stable")
        self.key, self.track, self.ta, self.ka, self.span = (c[o] for c in cols)
        self.dur, self._parts = np.asarray(self.dur), []
        return self

    def lookup(self, qkey):
        lo = np.searchsorted(self.key, qkey, "left")
        cnt = np.searchsorted(self.key, qkey, "right") - lo
        qi = np.repeat(np.arange(len(qkey)), cnt)
        ei = np.arange(cnt.sum()) + np.repeat(lo - np.cumsum(cnt) + cnt, cnt)
        return qi, ei


def edit_kind(speed, semitones, tol_st=0.25, tol_speed=0.005):
    moved = abs(speed - 1) > tol_speed
    if not moved and abs(semitones) <= tol_st:
        return "none"
    if moved and abs(semitones - 12 * math.log2(speed)) <= tol_st:
        return "resample"
    if moved and abs(semitones) <= tol_st:
        return "tempo"
    return "pitch" if not moved else "tempo+pitch"


def query(index, x, top=5, certify=True):
    """Identify x. Returns {"candidates": best first, each with a receipt,
    "certificate": the proposals from the first PROPOSE_S seconds with their
    evidence in bits and whether they were certified}."""
    out = {"candidates": [], "certificate": []}
    t, k, _ = peaks(cqt(x), QUERY_PER_S)
    key, tq, kq, sq = index.keyfn(t, k)
    if len(key) == 0:
        return out
    tmid = len(x) / SR / 2
    qi, ei = index.lookup(key)
    if index.invariant:
        m = kq[qi] - index.ka[ei]
        la = np.log(index.span[ei] / sq[qi])
    else:  # the baseline cannot see edits: assume none
        m, la = np.zeros(len(qi)), np.zeros(len(qi))
    c = index.ta[ei] + np.exp(la) * (tmid - tq[qi])  # ref time of the query's midpoint
    ok = (np.abs(m) <= M_MAX) & (np.abs(la) <= LA_MAX)
    hit = tuple(v[ok] for v in (qi, ei, m, la, c))
    out["candidates"] = _vote(index, hit, tq, top)
    if certify and index.invariant:
        out["certificate"] = _certify(index, hit, tq, sq)
    return out


def _vote(index, hit, tq, top):
    qi, ei, m, la, c = hit
    if len(qi) == 0:
        return []
    tr = index.track[ei].astype(np.int64)
    code = ((((tr * 128 + np.rint(m / CELL[0]).astype(np.int64) + 64) * 128
              + np.rint(la / CELL[1]).astype(np.int64) + 64) << 24)
            + np.rint(c / CELL[2]).astype(np.int64) + (1 << 23))
    _, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    best = {}
    for cell in np.argsort(-cnt, kind="stable")[: 4 * top]:
        h = inv == cell
        r = int(tr[h][0])
        m0, la0, c0 = np.median(m[h]), np.median(la[h]), np.median(c[h])
        box = (tr == r) & (np.abs(m - m0) <= TOL[0]) & (np.abs(la - la0) <= TOL[1]) & (np.abs(c - c0) <= TOL[2])
        score = len(np.unique(qi[box]))
        if score > best.get(r, (0,))[0]:
            best[r] = (score, box, m0, la0)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top]
    return [{"track": r, "name": index.names[r], "score": s, "m0": float(m0), "la0": float(la0),
             **_receipt(index, hit, box, tq, la0)} for r, (s, box, m0, la0) in ranked]


def _receipt(index, hit, box, tq, la0):
    qi, ei, m, _, _ = hit
    x = tq[qi[box]].astype(np.float64)
    y = index.ta[ei[box]].astype(np.float64)
    a = math.exp(la0)
    b = float(np.median(y - a * x))
    if np.ptp(x) >= 1.0:  # enough lever arm for a line fit
        a, b = np.polyfit(x, y, 1)
        keep = np.abs(y - (a * x + b)) <= 0.03
        if keep.sum() >= 3 and np.ptp(x[keep]) >= 1.0:
            a, b = np.polyfit(x[keep], y[keep], 1)
    st = float(np.median(m[box])) / 3
    return {"speed": float(a), "semitones": st, "kind": edit_kind(a, st), "ref_start": float(b)}


def _segment(t):
    return np.where(t < PROPOSE_S, 0, 1 + np.floor((t - PROPOSE_S) / SEG_S)).astype(np.int64)


def _log_evalue(count, lam):
    """Log of a mixture of Poisson likelihood ratios over MU (only mu > lam).
    Its mean is at most 1 when the count is a sum of independent Bernoulli
    trials with total mean at most lam."""
    mu = MU[MU > lam]
    if len(mu) == 0:
        return 0.0
    return float(np.logaddexp.reduce(count * np.log(mu / lam) - (mu - lam)) - math.log(len(MU)))


def _certify(index, hit, tq, sq):
    """Propose K (track, edit) candidates on the first PROPOSE_S seconds,
    then test each on later SEG_S segments. Certified once the product of
    e-values reaches K/EPS."""
    qi, ei, m, la, c = hit
    sa, sc = _segment(tq), _segment(tq + sq)
    inside = (sa == sc)[qi]  # the triplet lies within one segment
    seg = sa[qi]
    props = _vote(index, tuple(v[inside & (seg == 0)] for v in hit), tq, K)
    need = math.log(K / EPS)
    tr, tref = index.track[ei], index.ta[ei]
    for p in props:
        p.update(log_e=0.0, max_log_e=0.0, certified_at=None, segments=0)
    for j in range(1, int(seg.max(initial=0)) + 1):
        in_j = inside & (seg == j)
        if not in_j.any():
            continue
        for p in props:
            r = p["track"]
            on = in_j & (tr == r)
            n = int(on.sum())
            if n == 0:
                continue
            shape = (np.abs(m - p["m0"]) <= TOL[0]) & (np.abs(la - p["la0"]) <= TOL[1])
            timed = np.abs(tref - (p["speed"] * tq[qi] + p["ref_start"])) <= TOL[2]
            count = len(np.unique(qi[on & shape & timed]))
            decoy = in_j & (tr != r)
            p_shape = ((decoy & shape).sum() + 1) / (decoy.sum() + 1)
            lam = SAFETY * n * p_shape * 2 * TOL[2] / index.dur[r]
            p["log_e"] += _log_evalue(count, lam)
            p["segments"] += 1
            p["max_log_e"] = max(p["max_log_e"], p["log_e"])
            if p["certified_at"] is None and p["log_e"] >= need:
                p["certified_at"] = PROPOSE_S + j * SEG_S
    for p in props:
        p["bits"] = p.pop("max_log_e") / math.log(2)
        p["bits_now"] = p.pop("log_e") / math.log(2)
        p["bits_needed"] = need / math.log(2)
        p["p_bound"] = min(1.0, K * 2.0 ** -p["bits"])
        p["certified"] = p["certified_at"] is not None
    return props
