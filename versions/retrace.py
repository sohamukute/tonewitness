"""Retrace reference implementation.

decode -> constant-Q spectrogram -> peaks -> triplet keys -> index
query  -> hits -> vote over (track, pitch shift, speed, offset)
       -> receipt (the edit) and certificate (an anytime-valid bound)
"""
import math
import subprocess

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter, uniform_filter1d
from scipy.signal import resample_poly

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
MAG_TOL = 6.0                      # dB: a hit's loudness steps must agree (recording, not composition)

PROPOSE_S, SEG_S = 4.0, 2.0        # certificate: proposal window, segment length
K, SAFETY = 10, 10.0
# v2 rule, picked on FMA dev and frozen before test. A calibrated score, not a proof:
# certified needs both evidence and coverage; strong evidence with low coverage is only a partial match
CERT_BITS, CERT_COVER, PARTIAL_COVER = 20.0, 0.3, 0.1
MU = 2.0 ** np.arange(-2, 9)       # mixture of alternative means, 0.25 .. 256

# v3 rule. Same recording = enough votes on one track, and enough of the query's peaks that sit on
# that track's peaks at the right level, with one line per moment of the query
CAP = 4                            # index entries kept per key and track
VOTES, VOTES_AT = 20, 15000.0      # votes needed with 15,000 s indexed (500 clips), one more per doubling
LINES, SWITCH = 8, 2               # lines tried on the track; covered peaks that each change of line costs
LEVEL_TOL = 1.5                    # dB, after a smooth EQ curve
STRICT, INSIDE = 0.3, 40           # share of peaks needed, and how many must fall inside the reference

# v4 rule: v3's index, asked harder, for queries full of noise, such as a phone in a room
ASK = 10                           # partners per query peak
COMMON = 0.8                       # keys with more entries than this per indexed track (or 400 in all) are skipped: much work, little news
STEP_TOL = 9.0                     # dB: v4's MAG_TOL
TOP = 20                           # tracks to line up with the query
PERIOD, ROUNDS = (0.08, 3.0), 3    # s: repeats at these periods do not count, one period per round. Forty equal ticks are one piece of evidence
FOUND = (10, 0.1)                  # peaks that must sit on the track's peaks: 10, and a tenth of all that count
SAME = 0.2                         # v6: what same_sound() must reach

# v7 rule: v4's bar, reached by a search that knows the usual edits. A key leaves out how high a triplet sits
# and how long it is, since an edit changes both. But each usual edit leaves one number as it was, and that is looked up too
ALONG = {"speed": lambda k, span: k + B * np.log2(span),       # faster or slower: pitch and time move together
         "tempo": lambda k, span: k,                           # only the tempo changes
         "pitch": lambda k, span: B * np.log2(span)}           # only the pitch changes
KINDS = {"as it is": "tempo", "speed": "speed", "tempo": "tempo", "pitch": "pitch"}  # what may have been done, and the line its hits come from
WIDE = 1000.0                      # more than any of those numbers, to sort by key first
BLUR = (0.5, 0.015)                # how far a room moves things: bins in pitch, s in the length of a triplet
EDGE = (0.4, 0.01)                 # a part of a key this near to the next level (bins, s) asks that level too
GRID = {"as it is": (1.0, 0.05), "speed": (0.5, 0.1), "tempo": (0.75, 0.1), "pitch": (0.5, 0.05)}  # vote cells: bins of the edit, s
FIRST = 3                          # tracks to line up for each kind
FEW, COST = 5, 3                   # least votes of a further line on a track; covered peaks that each change of line costs
CROWD = (20, 5)                    # chance level of votes: those of the 20th track for this kind of edit, at least 5
LEAD, BAR, BAR_ANY = 8, 12, 8      # each doubling of the votes over that is worth 8 peaks on top of v4's margin, which must reach 12, or 8 in v4's search
BLOCK = 500                        # v4's search looks at the fullest vote cells of each 500 tracks, as in its own tests, not only of the whole index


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
    Returns times (s), fractional bins and level (dB), sorted by time."""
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
    return t[o], kb[o], S[k, f][o]


def _partners(t, k, fan=FAN):
    """Up to fan later peaks per anchor, within DT_MAX and F_MAX; -1 pads."""
    out = np.full((len(t), fan), -1)
    ends = np.searchsorted(t, t + DT_MAX, "right")
    for a in range(len(t)):
        nxt = np.arange(a + 1, ends[a])
        nxt = nxt[np.abs(k[nxt] - k[a]) <= F_MAX][:fan]
        out[a, : len(nxt)] = nxt
    return out


def triplets(t, k, g, fan=FAN):
    """Keys from an anchor and two of its partners: two frequency differences
    and a ratio of time gaps, all unchanged by resampling, time stretch and
    pitch shift. Returns key, anchor time, anchor bin, span (t_c - t_a) and
    the two level steps g_b - g_a, g_c - g_a in dB, which carry the timbre
    and mix of this recording (checked at query time, not hashed)."""
    A, b, c, span = _threes(t, k, fan)
    q1 = np.rint((k[b] - k[A]) / QK).astype(np.int64) + FQ
    q2 = np.rint((k[c] - k[A]) / QK).astype(np.int64) + FQ
    qr = np.minimum(((t[b] - t[A]) / span * NR).astype(np.int64), NR - 1)
    return (q1 * (2 * FQ + 1) + q2) * NR + qr, t[A], k[A], span, g[b] - g[A], g[c] - g[A]


def _threes(t, k, fan):
    """The peaks a, b, c of each triplet, and its length t_c - t_a."""
    P = _partners(t, k, fan)
    ib, ic = np.triu_indices(fan, 1)
    A = np.repeat(np.arange(len(t)), len(ib))
    b, c = P[:, ib].ravel(), P[:, ic].ravel()
    ok = (b >= 0) & (c >= 0)
    A, b, c = A[ok], b[ok], c[ok]
    span = t[c] - t[A]
    ok = (span >= SPAN_MIN) & (t[b] > t[A]) & (t[c] > t[b])
    return A[ok], b[ok], c[ok], span[ok]


def pairs(t, k, g):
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
    return (qa * (2 * FQ + 1) + qd) * 64 + qt, t[A], k[A], dt, g[p] - g[A], g[p] - g[A]


def features(x, keyfn=triplets, per_s=REF_PER_S):
    return keyfn(*peaks(cqt(x), per_s))


def _capped(feats, cap, seed):
    """At most cap entries per key, picked at random, in the original order."""
    key = feats[0]
    p = np.random.default_rng(seed).permutation(len(key))
    o = p[np.argsort(key[p], kind="stable")]
    k = key[o]
    keep = np.sort(o[np.arange(len(k)) - np.searchsorted(k, k) < cap])
    return tuple(v[keep] for v in feats)


class Index:
    """Entries sorted by key. invariant=False gives the pair-hash baseline.
    cap limits the entries per key and track, so a track that repeats its own
    keys (noise, drones) cannot collect votes. v2 has no cap. v3 uses CAP and
    needs the reference peaks with their levels, which add() takes as peaks."""
    hide = -1                      # a track left out of every search, so that a clip can be asked against all but itself

    def __init__(self, invariant=True, cap=None):
        self.invariant, self.cap = invariant, cap
        self.keyfn = triplets if invariant else pairs
        self.names, self.dur, self.peaks, self._parts, self._sorted = [], [], [], [], {}

    def add(self, name, feats, dur, peaks=None):
        if peaks is None:  # v2: the anchors, by time
            self.peaks.append(np.unique(np.stack([feats[1], feats[2]], 1).astype(np.float32), axis=0))
        else:
            self.peaks.append(np.stack(peaks, 1).astype(np.float32))
        key, *rest = feats if self.cap is None else _capped(feats, self.cap, len(self.names))
        self._parts.append((key, np.full(len(key), len(self.names), np.int32), *(v.astype(np.float32) for v in rest)))
        self.names.append(name)
        self.dur.append(dur)

    def add_audio(self, name, x):
        p = peaks(cqt(x))
        self.add(name, self.keyfn(*p), len(x) / SR, p if self.cap else None)

    def build(self):
        cols = [np.concatenate(c) for c in zip(*self._parts)]
        o = np.argsort(cols[0], kind="stable")
        self.key, self.track, self.ta, self.ka, self.span, self.g1, self.g2 = (c[o] for c in cols)
        self.dur, self._parts = np.asarray(self.dur), []
        return self

    def lookup(self, qkey, common=None):
        lo = np.searchsorted(self.key, qkey, "left")
        cnt = np.searchsorted(self.key, qkey, "right") - lo
        if common is not None:
            cnt[cnt > common * max(len(self.names), 500)] = 0
        qi = np.repeat(np.arange(len(qkey)), cnt)
        ei = np.arange(cnt.sum()) + np.repeat(lo - np.cumsum(cnt) + cnt, cnt)
        if self.hide >= 0:
            keep = self.track[ei] != self.hide
            qi, ei = qi[keep], ei[keep]
        return qi, ei

    def along(self, line):
        """The entries sorted by key and then by the number that this line leaves as it was: both in one number, and the
        order. Made when first asked for."""
        if line not in self._sorted:
            x = self.key * WIDE + ALONG[line](self.ka, self.span)
            o = np.argsort(x, kind="stable").astype(np.int32)
            self._sorted[line] = x[o], o
        return self._sorted[line]


def edit_kind(speed, semitones, tol_st=0.25, tol_speed=0.005):
    moved = abs(speed - 1) > tol_speed
    if not moved and abs(semitones) <= tol_st:
        return "none"
    if moved and abs(semitones - 12 * math.log2(speed)) <= tol_st:
        return "resample"
    if moved and abs(semitones) <= tol_st:
        return "tempo"
    return "pitch" if not moved else "tempo+pitch"


def query(index, x, top=5, certify=True, mag_tol=MAG_TOL):
    """Identify x. Returns {"candidates": best first, each with a receipt,
    "certificate": the proposals from the first PROPOSE_S seconds with their
    evidence in bits and whether they were certified}."""
    out = {"candidates": [], "certificate": []}
    pt, pk, pg = peaks(cqt(x), QUERY_PER_S)
    tq, sq, hit = _hits(index, (pt, pk, pg), len(x) / SR, mag_tol)
    if len(tq) == 0:
        return out
    out["candidates"] = _vote(index, hit, tq, top)
    if certify and index.invariant:
        out["certificate"] = _certify(index, hit, tq, sq)
    for cand in out["candidates"] + out["certificate"]:
        cand["coverage"] = _coverage(index, cand, pt, pk)
    for p in out["certificate"]:
        p["verdict"] = verdict(p["bits"], p["coverage"])
        p["certified"] = p["verdict"] == "certified"
    return out


def _hits(index, p, dur, mag_tol=MAG_TOL, fan=FAN, common=None):
    """Look up every key of the query peaks p. Returns the anchor time and span
    of each key and, per hit: query entry, index entry, pitch shift in bins,
    log speed and the reference time of the query's midpoint."""
    key, tq, kq, sq, g1, g2 = index.keyfn(*p) if fan == FAN else triplets(*p, fan)
    tmid = dur / 2
    qi, ei = index.lookup(key, common)
    if index.invariant and mag_tol is not None:
        ok = (np.abs(g1[qi] - index.g1[ei]) <= mag_tol) & (np.abs(g2[qi] - index.g2[ei]) <= mag_tol)
        qi, ei = qi[ok], ei[ok]
    if index.invariant:
        m = kq[qi] - index.ka[ei]
        la = np.log(index.span[ei] / sq[qi])
    else:  # the baseline cannot see edits: assume none
        m, la = np.zeros(len(qi)), np.zeros(len(qi))
    c = index.ta[ei] + np.exp(la) * (tmid - tq[qi])  # ref time of the query's midpoint
    ok = (np.abs(m) <= M_MAX) & (np.abs(la) <= LA_MAX)
    return tq, sq, tuple(v[ok] for v in (qi, ei, m, la, c))


def identify(index, p, dur):
    """v3 rule. index: built with cap=CAP; p: query peaks from peaks(cqt(x),
    QUERY_PER_S); dur: query length in seconds. Returns the best tracks by
    votes, best first. The first also gets what _line_up() adds and
    verdict   certified: this recording, or a mix made from it. partial: a
              damaged copy, or music that shares parts with it. none."""
    tq, _, hit = _hits(index, p, dur)
    cands = _vote(index, hit, tq, 5)
    if not cands:
        return []
    c = _line_up(index, hit, tq, p, cands[0])
    c.update(verdict="none", votes_needed=VOTES + max(0.0, math.log2(index.dur.sum() / VOTES_AT)))
    if c["score"] >= c["votes_needed"] and c["inside"] >= INSIDE and c["coverage"] >= PARTIAL_COVER:
        c["verdict"] = "certified" if c["strict"] >= STRICT else "partial"
    return cands


def recognise(index, p, dur):
    """v4 rule, same index and arguments as identify(). Votes only pick TOP
    tracks; the order and the verdict come from how many of the query's peaks
    line up with each, repeats left out. Each track gets what _line_up() adds,
    margin    peaks lined up beyond what FOUND asks for,
    verdict   certified: this recording, or a mix made from it; v3 must say so
              too, since each rule stops wrong answers that the other lets
              through. found: the same notes at the same times. That is this
              music, or the same parts played again; the levels do not tell
              which (a phone in a room blurs them). none."""
    sure = [c["track"] for c in identify(index, p, dur)[:1] if c["verdict"] == "certified"]
    tq, _, hit = _hits(index, p, dur, STEP_TOL, ASK, COMMON)
    count = _news(p[0], p[1])
    cands = [_line_up(index, hit, tq, p, c, count) for c in _vote(index, hit, tq, TOP)]
    for c in cands:
        c["margin"] = _margin(c)
        c["verdict"] = "none" if c["margin"] < 0 else "certified" if c["strict"] >= STRICT and c["track"] in sure else "found"
    return sorted(cands, key=lambda c: (c["verdict"] == "certified", c["margin"]), reverse=True)


def find(index, p, dur):
    """v7 rule, same index and arguments as recognise(). Returns the tracks it finds, best first, [] if none, each with what
    search() tells and verdict, as in recognise()."""
    best = {c["track"]: c for c in sorted(search(index, p, dur), key=lambda c: c["margin"]) if c["margin"] >= 0}
    out = list(best.values())                      # each track once, in its best line-up
    sure = [c["track"] for c in identify(index, p, dur)[:1] if c["verdict"] == "certified"] if out else []
    for c in out:
        c["verdict"] = "certified" if c["strict"] >= STRICT and c["track"] in sure else "found"
    return sorted(out, key=lambda c: (c["verdict"] == "certified", c["margin"]), reverse=True)


def search(index, p, dur):
    """For each usual edit (KINDS) the FIRST tracks with most votes, lined up with the query, and the TOP tracks of v4's
    search, which takes any tempo with any pitch. Adds to what _line_up() tells kind, the edit assumed, and margin, at least
    0 for a track that is found, see _joint(). A track may come up more than once."""
    trip, key, who = _keys(p)
    count, middle, out = _news(p[0], p[1]), dur / 2, []
    hits = {line: _hits_along(index, trip, key, who, line) for line in ALONG}
    for kind, line in KINDS.items():
        h = hits[line]
        i, cell, at, _ = _cells(index, h, kind, trip[0], middle)
        track = index.track[h[1]]
        code, votes, _ = _fullest(track[i].astype(np.int64), cell, at, h[0][i])
        most = np.zeros(max(len(index.names), CROWD[0]), int)
        np.maximum.at(most, code >> 25, votes)
        crowd = max(np.partition(most, -CROWD[0])[-CROWD[0]], CROWD[1])
        for r in np.argsort(-most, kind="stable")[:FIRST]:
            if most[r] >= 3:
                own = track == r
                lines = _lines(index, tuple(v[own] for v in h), kind, trip[0], middle)
                c = _cover(index, p, {"track": int(r), "name": index.names[r], "kind": kind, "score": int(most[r])}, lines, count, COST)
                out.append(c | {"margin": _joint(c, crowd)})
    tq, _, hit = _hits(index, p, dur, STEP_TOL, ASK, COMMON)
    return out + _any(index, hit, tq, p, count)


def _any(index, hit, tq, p, count):
    """v4's search with v7's margin."""
    out = [_line_up(index, hit, tq, p, c, count) for c in _vote(index, hit, tq, TOP, BLOCK)]
    crowd = max(out[-1]["score"] if len(out) == TOP else 0, CROWD[1])
    return [c | {"kind": "any", "margin": _joint(c, crowd, BAR_ANY)} for c in out]


def _keys(p):
    """The query's triplets, each key to look up, and whose it is. A part of a key near the edge of its level asks the
    next level as well."""
    t, k, g = p
    a, b, c, span = _threes(t, k, ASK)
    x = np.stack([(k[b] - k[a]) / QK, (k[c] - k[a]) / QK, (t[b] - t[a]) / span * NR - 0.5])
    level = np.rint(x)
    near = 0.5 - np.abs(x - level) < np.stack([np.full(len(a), EDGE[0] / QK)] * 2 + [EDGE[1] / span * NR])
    keys, who = [], []
    for other in np.ndindex(2, 2, 2):
        other = np.array(other)[:, None]
        q = level + other * np.where(x >= level, 1, -1)
        ok = (near | (other == 0)).all(0) & (np.abs(q[:2]) <= FQ).all(0) & (q[2] >= 0) & (q[2] < NR)
        keys.append((((q[0] + FQ) * (2 * FQ + 1) + q[1] + FQ) * NR + q[2])[ok])
        who.append(np.flatnonzero(ok))
    return (t[a], k[a], span, g[b] - g[a], g[c] - g[a]), np.concatenate(keys), np.concatenate(who)


def _spread(lo, n):
    """n[i] whole numbers from lo[i] on, for every i: which i, and the number."""
    i = np.repeat(np.arange(len(n)), n)
    return i, lo[i] + np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)


def _hits_along(index, trip, key, who, line):
    """Entries with the query's keys that also fit along the line: which triplet, which entry, pitch shift and log speed in
    bins, and how far off, in bins, the length of this triplet may be."""
    tq, kq, sq, g1, g2 = trip
    blur = BLUR[0] + B * np.log2(1 + BLUR[1] / sq)
    x, order = index.along(line)
    at, w = key * WIDE + ALONG[line](kq, sq)[who], BLUR[0] if line == "tempo" else blur[who]
    lo = np.searchsorted(x, at - w)
    i, j = _spread(lo, np.searchsorted(x, at + w, "right") - lo)
    qi, ei = who[i], order[j]
    ok = (np.abs(g1[qi] - index.g1[ei]) <= STEP_TOL) & (np.abs(g2[qi] - index.g2[ei]) <= STEP_TOL) & (index.track[ei] != index.hide)
    qi, ei = qi[ok], ei[ok]
    m, e = kq[qi] - index.ka[ei], B * np.log2(index.span[ei] / sq[qi])
    ok = (np.abs(m) <= M_MAX) & (np.abs(e) <= B * LA_MAX / math.log(2))
    return tuple(v[ok] for v in (qi, ei, m, e, blur[qi]))


def _cells(index, h, kind, tq, middle):
    """The cells that each hit votes for: which hit, the edit as a step on the grid, and where in the track the middle of
    the query then lies, in cells. The place is computed with the speed of the cell. The hit's own speed is blurred by the
    room. Last the speed of each cell."""
    qi, ei, m, e, blur = h
    step, width = GRID[kind]
    x, w = {"as it is": (e, blur), "tempo": (e, blur)}.get(kind, (m, BLUR[0]))
    if kind == "as it is":
        i = np.flatnonzero(np.abs(x) <= w)
        cell = np.zeros(len(i), int)
    else:
        lo = np.ceil((x - w) / step).astype(int)
        i, cell = _spread(lo, np.maximum(np.floor((x + w) / step).astype(int) - lo + 1, 0))
    speed = 2.0 ** (cell * step / B) if kind in ("speed", "tempo") else np.ones(len(i))
    return i, cell, (index.ta[ei[i]] + speed * (middle - tq[qi[i]])) / width, speed


def _fullest(track, cell, at, qi):
    """Votes per track, edit and place. Places on two grids half a cell apart, each triplet of the query counts once per
    cell. Returns cell codes, votes and the grid (0 or 1). The code holds 18 bits of track, 7 of edit and 18 of place."""
    out = []
    for g in (0, 1):
        place = np.clip(np.floor(at + g / 2).astype(np.int64) + (1 << 12), 0, (1 << 18) - 1)
        x = np.sort((((track << 7 | (cell + 64)) << 18) | place) << 20 | qi)
        x = x[np.r_[True, x[1:] != x[:-1]][:len(x)]] >> 20
        first = np.flatnonzero(np.r_[True, x[1:] != x[:-1]][:len(x)])
        out.append((x[first], np.diff(np.r_[first, len(x)]), np.full(len(first), g)))
    return tuple(np.concatenate(v) for v in zip(*out))


def _lines(index, h, kind, tq, middle):
    """Up to LINES lines from the hits h on one track, the fullest cell first."""
    lines = []
    while len(lines) < LINES and len(h[0]):
        i, cell, at, speed = _cells(index, h, kind, tq, middle)
        code, votes, grid = _fullest(np.zeros(len(i), np.int64), cell, at, h[0][i])
        if not len(votes) or votes.max() < (FEW if lines else 3):
            break
        b = votes.argmax()
        mine = (cell == (code[b] >> 18) - 64) & (np.floor(at + grid[b] / 2).astype(np.int64) == (code[b] & (1 << 18) - 1) - (1 << 12))
        box = np.unique(i[mine])
        w = {"m0": float(np.median(h[2][box])), **_receipt(index, h, box, tq, math.log(speed[mine][0]))}
        lines.append(w)
        off = (np.abs(h[2] - w["m0"]) > 1) | (np.abs(index.ta[h[1]] - (w["speed"] * tq[h[0]] + w["ref_start"])) > TOL[2])
        off[box] = False
        h = tuple(v[off] for v in h)
    return lines


def _margin(c):
    """Peaks lined up beyond what FOUND asks for."""
    return (c["coverage"] - FOUND[1]) * c["inside"] - FOUND[0] if c["inside"] >= INSIDE else -math.inf


def _joint(c, crowd, bar=BAR):
    """v7's margin. Two things count: the peaks that line up, and how far the track's votes stand out from the crowd, the
    votes of the 20th track. A query that repeats itself gets votes from many tracks. FOUND[0] peaks must line up anyway."""
    return _margin(c) + LEAD * math.log2(c["score"] / crowd) - bar if c["coverage"] * c["inside"] >= FOUND[0] else -math.inf


def _news(t, k):
    """The query peaks that do not repeat the same pitch one period earlier. Each round leaves out one period, the one
    that repeats most of the peaks left. A steady tick fits any other steady tick at some speed and pitch, however
    long it runs."""
    left = np.ones(len(t), bool)
    d = t[:, None] - t
    i, j = np.nonzero((d >= PERIOD[0]) & (d <= PERIOD[1]) & (np.abs(k[:, None] - k) <= 1))
    for _ in range(ROUNDS):
        both = left[i] & left[j]
        if not both.any():
            break
        i, j = i[both], j[both]
        lag = d[i, j]
        n = np.convolve(np.bincount(np.rint(lag * FPS).astype(int)), np.ones(3), "same")
        left[i[np.abs(lag - n.argmax() / FPS) <= 0.02]] = False
    return left


def _line_up(index, hit, tq, p, c, count=True):
    """Lay the query's peaks p over the peaks of track c with up to LINES lines
    from its hits. count: which query peaks count, all by default. Adds to c:
    coverage  share of query peaks that sit on its peaks,
    strict    the same, counting only peaks whose level fits too,
    inside    query peaks that fall within the track,
    pieces    the lines that explain the query: more than one after a cut, a
              loop or a speed ramp."""
    mine = index.track[hit[1]] == c["track"]
    hit = tuple(v[mine] for v in hit)
    lines = []
    while len(lines) < LINES and len(hit[0]) >= 3:
        w = _vote(index, hit, tq, 1)[0]
        qi, ei, m, la, _ = hit
        on = ((np.abs(m - w["m0"]) <= TOL[0]) & (np.abs(la - w["la0"]) <= TOL[1])
              & (np.abs(index.ta[ei] - (w["speed"] * tq[qi] + w["ref_start"])) <= TOL[2]))
        if on.sum() < 3:
            break
        lines.append(w)
        hit = tuple(v[~on] for v in hit)
    return _cover(index, p, c, lines, count, SWITCH)


def _cover(index, p, c, lines, count, cost):
    """The second half of _line_up(). cost: covered peaks that each change of line costs."""
    t, k, g = p
    c.update(coverage=0.0, strict=0.0, inside=0, pieces=[])
    P = index.peaks[c["track"]]
    if not lines:
        return c
    tr = np.array([w["speed"] * t + w["ref_start"] for w in lines])
    ref = np.array([_match(P, x, k - w["m0"]) for x, w in zip(tr, lines)])
    path, at = _path(ref >= 0, cost), np.arange(len(t))
    ref, tr = ref[path, at], tr[path, at]
    on, cuts = ref >= 0, np.flatnonzero(np.diff(path)) + 1
    c["inside"] = int(((tr >= P[0, 0]) & (tr <= P[-1, 0]) & count).sum())
    fits = np.zeros(len(t), bool)
    fits[on] = np.abs(_level_error(k[on], g[on] - P[ref[on], 2])) <= LEVEL_TOL
    for name, n in (("coverage", (on & count).sum()), ("strict", (fits & count).sum())):
        c[name] = float(max(n - cost * len(cuts), 0) / max(c["inside"], 1))
    c["pieces"] = [{"start": float(t[a]), "end": float(t[b - 1]), **{f: lines[path[a]][f] for f in ("speed", "semitones", "ref_start")}}
                   for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)])]
    return c


def _path(on, cost):
    """One line per query peak, in time order: the row of on (lines x peaks)
    that covers most peaks when every change of row costs `cost` of them."""
    n = on.shape[1]
    score, back = np.zeros(len(on)), np.zeros((n, len(on)), int)
    for i in range(n):
        j = score.argmax()
        stay = score >= score[j] - cost
        back[i] = np.where(stay, np.arange(len(on)), j)
        score = np.where(stay, score, score[j] - cost) + on[:, i]
    path, j = np.zeros(n, int), int(score.argmax())
    for i in range(n - 1, -1, -1):
        path[i], j = j, back[i, j]
    return path


def _level_error(k, d):
    """What remains of the level differences d (dB) at bins k after a smooth EQ
    curve: a cubic over log frequency (a line if there are few peaks), fitted
    three times without the outliers of the time before."""
    u, keep, r = k / NB, np.ones(len(d), bool), d
    for _ in range(3):
        if keep.sum() < 8:
            return np.full(len(d), np.inf)
        r = d - np.polyval(np.polyfit(u[keep], d[keep], 3 if keep.sum() >= 40 else 1), u)
        keep = np.abs(r) <= max(3.7 * np.median(np.abs(r)), 1.0)
    return r


def verdict(bits, coverage):
    if bits < CERT_BITS or coverage < PARTIAL_COVER:
        return "none"
    return "certified" if coverage >= CERT_COVER else "partial"


def _match(P, tr, kr, dt=0.02, dk=0.5):
    """For each query peak moved to (tr, kr): the row of P closest in frequency
    among the reference peaks within dt and dk, or -1."""
    out, best = np.full(len(tr), -1), np.full(len(tr), np.inf)
    lo, hi = np.searchsorted(P[:, 0], tr - dt), np.searchsorted(P[:, 0], tr + dt)
    for j in range(int((hi - lo).max(initial=0))):
        i = np.flatnonzero(lo + j < hi)
        d = np.abs(P[lo[i] + j, 1] - kr[i])
        i, d = i[d < best[i]], d[d < best[i]]
        out[i], best[i] = lo[i] + j, d
    out[best > dk] = -1
    return out


def _coverage(index, c, t, k):
    """Share of query peaks that land on a peak of the candidate's recording
    under its edit. Low coverage with high evidence means shared structure
    or heavy damage, not the same recording."""
    P = index.peaks[c["track"]]
    tr = c["speed"] * t + c["ref_start"]
    inside = (tr >= P[0, 0]) & (tr <= P[-1, 0])
    if not inside.any():
        return 0.0
    return float(np.mean(_match(P, tr[inside], k[inside] - c["m0"]) >= 0))


def _vote(index, hit, tq, top, block=None):
    qi, ei, m, la, c = hit
    if len(qi) == 0:
        return []
    tr = index.track[ei].astype(np.int64)
    code = ((((tr * 128 + np.rint(m / CELL[0]).astype(np.int64) + 64) * 128
              + np.rint(la / CELL[1]).astype(np.int64) + 64) << 24)
            + np.rint(c / CELL[2]).astype(np.int64) + (1 << 23))
    order = np.argsort(code, kind="stable")
    sc = code[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    cnt = np.diff(np.r_[starts, len(sc)])
    best = {}
    full = np.argsort(-cnt, kind="stable")
    if block:
        part = (sc[starts[full]] >> 38) // block
        full = full[np.sort(np.concatenate([np.flatnonzero(part == b)[: 4 * top] for b in np.unique(part)]))]
    for cell in full if block else full[: 4 * top]:
        h = order[starts[cell]: starts[cell] + cnt[cell]]
        r = int(tr[h[0]])
        m0, la0, c0 = np.median(m[h]), np.median(la[h]), np.median(c[h])
        lo, hi = np.searchsorted(sc, [r << 38, (r + 1) << 38])  # track is the top field of the code
        blk = np.sort(order[lo:hi])  # this track's hits, in input order
        box = blk[(np.abs(m[blk] - m0) <= TOL[0]) & (np.abs(la[blk] - la0) <= TOL[1]) & (np.abs(c[blk] - c0) <= TOL[2])]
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
    then score each on later SEG_S segments: the running product of e-values,
    in bits. v1 read this as a bound; that failed on real music,
    so it is now only evidence, and query() gives the verdict."""
    qi, ei, m, la, c = hit
    sa, sc = _segment(tq), _segment(tq + sq)
    inside = (sa == sc)[qi]  # the triplet lies within one segment
    seg = sa[qi]
    props = _vote(index, tuple(v[inside & (seg == 0)] for v in hit), tq, K)
    need = CERT_BITS * math.log(2)
    tr, tref = index.track[ei], index.ta[ei]
    for p in props:
        p.update(log_e=0.0, max_log_e=0.0, certified_at=None, segments=0)
    for j in range(1, int(seg.max(initial=0)) + 1):
        sel = np.flatnonzero(inside & (seg == j))  # slice once per segment, not per proposal
        if len(sel) == 0:
            continue
        qj, mj, laj, trj, trefj = qi[sel], m[sel], la[sel], tr[sel], tref[sel]
        tqj = tq[qj]
        for p in props:
            r = p["track"]
            on = trj == r
            n = int(on.sum())
            if n == 0:
                continue
            shape = (np.abs(mj - p["m0"]) <= TOL[0]) & (np.abs(laj - p["la0"]) <= TOL[1])
            timed = np.abs(trefj[on] - (p["speed"] * tqj[on] + p["ref_start"])) <= TOL[2]
            count = len(np.unique(qj[on][shape[on] & timed]))
            p_shape = ((shape & ~on).sum() + 1) / (len(sel) - n + 1)  # decoys: other tracks, same segment
            lam = SAFETY * n * p_shape * 2 * TOL[2] / index.dur[r]
            p["log_e"] += _log_evalue(count, lam)
            p["segments"] += 1
            p["max_log_e"] = max(p["max_log_e"], p["log_e"])
            if p["certified_at"] is None and p["log_e"] >= need:
                p["certified_at"] = PROPOSE_S + j * SEG_S
    for p in props:
        p["bits"] = p.pop("max_log_e") / math.log(2)
        p["bits_now"] = p.pop("log_e") / math.log(2)
        p["bits_needed"] = CERT_BITS
    return props


def same_sound(q, r):
    """Does the query q hold recorded sound of the track r? Audio, mono at SR. SAME or more is a yes, about 0 is chance.

    recognise() knows which notes sound when, and another band may play the same notes. A speaker, a room and a phone
    are one fixed filter: it may turn the phase of a frequency by any angle, but always by the same one. So the query is
    laid over the waveform of the track, and each moment of 128 ms is asked whether the phase between the two is, in
    each frequency, the one found at all moments more than 1 s away. A filter cannot take away one note and leave the
    next, so a frequency in which the query stays 10 dB under its due counts as -1. The answer is a mean cosine over the
    frequencies in which the track is loud at that moment, taken
    - in the weakest quarter of moments, since two songs with like drums agree at the hits, a recording all the time,
    - less the same 50 and 100 ms beside the right place, since steady tones agree anywhere.
    For a track played as it is, faster or slower. Changing only tempo or only pitch scrambles the phases and gives 0,
    and so does a track that recognise() does not find in the query."""
    index = Index(cap=CAP)
    index.add_audio("", r)
    c = recognise(index.build(), peaks(cqt(q), QUERY_PER_S), len(q) / SR)[:1]
    if not c or c[0]["verdict"] == "none":
        return 0.0
    return _locked(q, r, max(c[0]["pieces"], key=lambda w: w["end"] - w["start"]))


def _locked(q, r, w):
    """same_sound() for one line-up w, a piece of recognise(). Only the part where both have sound, at most 60 s of it."""
    a, s = w["ref_start"], w["speed"]                 # track time = a + s * query time
    first = int(max(w["start"], -a / s) * SR)
    last = min(int(min(w["end"], (len(r) / SR - a) / s) * SR), len(q), first + 60 * SR)
    if last - first < 2 * SR:
        return 0.0
    lo = int((a + s * first / SR - 0.5) * SR)
    x = np.zeros(int(s * (last - first)) + SR, np.float32)
    x[max(-lo, 0):][:len(r) - max(lo, 0)] = r[max(lo, 0):][:len(x) - max(-lo, 0)]
    x = resample_poly(x, 8, 1)                        # fine enough to read it at any speed by taking the nearest sample

    def read(at, speed, n):
        """n samples of the track from each time in at, played speed times as fast."""
        i = np.rint((at[:, None] + speed * np.arange(n) / SR - lo / SR) * 8 * SR).astype(int)
        return x[np.clip(i, 0, len(x) - 1)]

    i = np.arange(first, last - SR + 1, SR // 2)      # pieces of 1 s, to find the exact place and speed
    t, cut = i / SR, q[i[:, None] + np.arange(SR)] * np.hanning(SR)

    def delays(speed, reach):
        """How far off the line each piece fits best, by whitened cross-correlation, in s of the query; and how well."""
        n = SR + 2 * reach
        f = np.fft.rfftfreq(n, 1 / SR)
        C = np.fft.rfft(read(a + s * t - speed * reach / SR, speed, n)) * np.conj(np.fft.rfft(cut, n)) * ((f >= 200) & (f <= 5000))
        c = np.abs(np.fft.irfft(C / (np.abs(C) + 1e-6 * np.abs(C).max(1, keepdims=True) + 1e-30), n)[:, :2 * reach + 1])
        return (c.argmax(1) - reach) / SR, c.max(1).mean()

    tried = []
    for speed in s * (1 + np.arange(-3, 4) * 0.001):
        d, height = delays(speed, SR // 20)
        on = _straight(t, d, 0.004)
        tried.append((on.sum(), height, speed, d, on))
    n, _, speed, d, on = max(tried, key=lambda z: z[:2])
    for again in range(3):
        if on.sum() < 3:
            return 0.0
        b, c = np.polyfit(t[on], d[on], 1)
        a, s = a + speed * c, s + speed * b
        if again < 2:
            speed = s
            d = delays(speed, SR // 100)[0]
            on = _straight(t, d, 0.0003)
    # the song may start or stop inside the query: keep the stretch with the most pieces on the line, off ones count against it
    run = np.r_[0, np.cumsum(np.where(on, 1, -1))]
    end = (run - np.minimum.accumulate(run)).argmax()
    start = run[:end + 1].argmin()
    if end - start >= 9:                              # 9 pieces are 5 s; less says little, so then all of it is asked
        first, last = i[start], i[end - 1] + SR

    n, f = 2048, np.fft.rfftfreq(2048, 1 / SR)
    i, band, hann = np.arange(first, last - n, n // 2), (f >= 300) & (f <= 4000), np.hanning(n)
    t, Q = i / SR, np.fft.rfft(q[i[:, None] + np.arange(n)] * hann)[:, band]
    far, turn = (np.abs(t[:, None] - t) > 1).astype(float), 2j * np.pi * t[:, None] * f[band]

    def track(beside):
        return np.fft.rfft(read(a + s * t + beside, s, n) * hann)[:, band]

    # loud: 10 dB over its own floor in that frequency, and not 20 dB under the usual level around that frequency
    X = np.abs(track(0))
    loud = (X >= 3 * np.quantile(X, 0.2, axis=0)) & (X >= 0.1 * np.sqrt(uniform_filter1d((X ** 2).mean(0), 25)))
    cells = np.maximum(loud.sum(1), 0.03 * loud.shape[1])

    def phases(T):
        U = Q * np.conj(T) * loud
        return U / (np.abs(U) + 1e-30)

    def agree(beside):
        T = track(beside)
        U = phases(T) * drift
        S = far @ U
        c = (U * np.conj(S) / (np.abs(S) + 1e-30)).real
        # the level the query should have, by the filter as the other moments show it; a whole moment may be turned down, as music is under speech
        level = np.abs(Q) * loud
        due = np.abs(far @ (U * level * np.abs(T))) / (far @ (np.abs(T) ** 2 * loud) + 1e-30) * np.abs(T) * loud
        down = np.minimum(1, np.sqrt((level ** 2).sum(1) / ((due ** 2).sum(1) + 1e-30)))
        c[loud & (level < 0.3 * down[:, None] * due)] = -1
        return np.quantile(c.sum(1) / cells, 0.25)

    # 10 millionths of speed are half a wave after 10 s at 4 kHz, so the phases themselves have the last word on the speed
    U = phases(track(0))
    drift = max((np.exp(turn * ppm * 1e-6) for ppm in range(-30, 31, 3)), key=lambda z: np.abs((U * z).sum(0)).sum())
    return float(agree(0) - max(0, *(agree(d) for d in (-0.1, -0.05, 0.05, 0.1))))


def _straight(t, y, slope, tol=0.0004):
    """Which points (t, y) lie within tol of the straight line through two of them that has the most, up to that slope."""
    i, j = np.triu_indices(len(t), 1)
    b = (y[j] - y[i]) / (t[j] - t[i])
    ok = np.abs(b) <= slope
    if not ok.any():
        return np.zeros(len(t), bool)
    on = np.abs(y - y[i[ok], None] - b[ok, None] * (t - t[i[ok], None])) <= tol
    return on[on.sum(1).argmax()]
