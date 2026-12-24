"""v7 search, first version. Four lists of candidates per query: tracks that fit as they are, resampled, with only the tempo or only the pitch changed. On
each of these lines one more number of a triplet stays as it is, so every key can be asked, and values near the edge of a key's level ask the next level too.
The first DEEP tracks of each list are lined up as in v4. Tuning data only: recordings 1, A, B and the sets of v4_dev.py, against all 7,990 tracks.
usage: python3 tests/v7_try.py NAME DK DT [sets, default real]      writes results/v7_try_NAME.json"""
import json, multiprocessing as mp, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import phone, scale, v4
from phone_try import P, R

L2, WIDE, TOLS, LISTS, DEEP = 36 / np.log(2), 1000.0, {"speed": 1.5, "tempo": 1.0, "pitch": 1.0}, ("as is", "speed", "tempo", "pitch"), 6
coord = lambda line, k, span: {"speed": k + L2 * np.log(span), "tempo": k, "pitch": L2 * np.log(span)}[line]


def sort(I):
    I.lines = {}
    for line in TOLS:
        x = I.key * WIDE + coord(line, I.ka, I.span) + 200; o = np.argsort(x, kind="stable"); I.lines[line] = (x[o], o.astype(np.int32))
    return I


def asked(p, dk, dt):
    """The query's triplets, and the keys to ask: [key, which triplet]. Each part of a key also asks its next level if the edge is within dk bins or dt s."""
    t, k, g = p; PART = R._partners(t, k, R.ASK); ib, ic = np.triu_indices(R.ASK, 1); A = np.repeat(np.arange(len(t)), len(ib)); b, c = PART[:, ib].ravel(), PART[:, ic].ravel()
    ok = (b >= 0) & (c >= 0); A, b, c = A[ok], b[ok], c[ok]; s = t[c] - t[A]; ok = (s >= R.SPAN_MIN) & (t[b] > t[A]) & (t[c] > t[b]); A, b, c, s = A[ok], b[ok], c[ok], s[ok]
    x = [(k[b] - k[A]) / R.QK, (k[c] - k[A]) / R.QK, (t[b] - t[A]) / s * R.NR - 0.5]; n = [np.rint(v) for v in x]; near = [dk / R.QK, dk / R.QK, dt / s * R.NR]
    n2 = [m + np.where(v >= m, 1, -1) for v, m in zip(x, n)]; close = [0.5 - np.abs(v - m) < d for v, m, d in zip(x, n, near)]; top = [R.FQ, R.FQ, None]; keys, who = [], []
    for alt in range(8):
        use = [alt >> j & 1 for j in range(3)]; ok = np.ones(len(A), bool)
        for j in range(3): ok &= close[j] if use[j] else True
        a1, a2, ar = (np.where(use[j], n2[j], n[j]) for j in range(3)); ok &= (np.abs(a1) <= R.FQ) & (np.abs(a2) <= R.FQ) & (ar >= 0) & (ar < R.NR)
        keys.append((((a1 + R.FQ) * (2 * R.FQ + 1) + a2 + R.FQ) * R.NR + ar)[ok]); who.append(np.flatnonzero(ok))
    return (t[A], k[A], s, g[b] - g[A], g[c] - g[A]), np.concatenate(keys), np.concatenate(who)


def hits(I, trip, key, who, dur, line):
    tq, kq, sq, g1, g2 = trip; xs, o = I.lines[line]; x = key * WIDE + coord(line, kq, sq)[who] + 200; lo = np.searchsorted(xs, x - TOLS[line]); cnt = np.searchsorted(xs, x + TOLS[line], "right") - lo
    qi = np.repeat(who, cnt); ei = o[np.arange(cnt.sum()) + np.repeat(lo - np.cumsum(cnt) + cnt, cnt)]; ok = (np.abs(g1[qi] - I.g1[ei]) <= R.STEP_TOL) & (np.abs(g2[qi] - I.g2[ei]) <= R.STEP_TOL); qi, ei = qi[ok], ei[ok]
    m, la = kq[qi] - I.ka[ei], np.log(I.span[ei] / sq[qi]); ok = (np.abs(m) <= R.M_MAX) & (np.abs(la) <= R.LA_MAX); qi, ei, m, la = qi[ok], ei[ok], m[ok], la[ok]
    return qi, ei, m, la, I.ta[ei] + np.exp(la) * (dur / 2 - tq[qi])


def votes(I, h, line, still=False):
    """Per track the fullest cell of speed (or pitch) by place in the track, over 4 shifted grids; each query triplet counts once. still: only cells around no edit."""
    qi, ei, m, la, c = h; tr = I.track[ei].astype(np.int64); e = la * L2 if line != "pitch" else m; best = np.zeros(len(I.names), int)
    if still: ok = np.abs(e) <= 0.75; tr, e, c, qi = tr[ok], np.zeros(ok.sum()), c[ok], qi[ok]
    if not len(qi): return best
    e = np.floor(e / 0.75).astype(np.int64) + 256; at = np.floor(c / 0.075).astype(np.int64) + 1024
    for de in ((0,) if still else (0, 1)):
        for dc in (0, 1):
            x = np.sort(tr << 38 | ((e + de) >> 1) << 26 | ((at + dc) >> 1).clip(0, 4095) << 14 | qi); x = x[np.r_[True, x[1:] != x[:-1]]] >> 14; first = np.flatnonzero(np.r_[True, x[1:] != x[:-1]]); np.maximum.at(best, x[first] >> 24, np.diff(np.r_[first, len(x)]))
    return best


def one(q):
    I = scale.INDEX; p = q["query"]; own = I.names.index(q["clip"]) if q["clip"] in I.names else -1; t0 = time.process_time(); trip, key, who = asked(p, DK, DT)
    H = {line: hits(I, trip, key, who, q["dur"], line) for line in TOLS}; V = {"as is": votes(I, H["tempo"], "tempo", True)} | {line: votes(I, H[line], line) for line in TOLS}; t1 = time.process_time()
    pick = {r for v in V.values() for r in np.argsort(-v, kind="stable")[:DEEP + 1] if v[r] > 1} | ({own} if own >= 0 else set()); count = R._news(p[0], p[1]); out = []; h = tuple(np.concatenate(c) for c in zip(*H.values())); tr = I.track[h[1]]
    for r in pick:
        mine = tr == r; c = R._line_up(I, tuple(v[mine] for v in h), trip[0], p, {"track": int(r)}, count) if mine.sum() > 2 else dict(coverage=0.0, strict=0.0, inside=0, pieces=[])
        out.append([I.names[r], bool(r == own), [int(V[l][r]) for l in LISTS], round(c["coverage"], 4), round(c["strict"], 4), c["inside"], len(c["pieces"]), [round(c["pieces"][0]["speed"], 4), round(c["pieces"][0]["semitones"], 2)] if c["pieces"] else None])
    return out, t1 - t0, time.process_time() - t1


def real():
    Q = []
    for name, key in (("iphone_1", "key.json"), ("A", "key_2.json"), ("B", "key_2.json")):
        phone.KEY = P.HERE / "data/phone" / key; Q += [dict(set=name, n=n, clip=k["clip"], cond="as it is" if k["cond"] == "speed" and k["value"] == 1 else k["cond"], value=k["value"], query=R.peaks(R.cqt(q), 25), dur=len(q) / R.SR) for n, k, q in phone.clips(P.HERE / f"data/phone/{name}.m4a")]
    return Q


def old(s, step):
    from v4_dev import OUT
    X = np.load(OUT / f"{s}.npy", mmap_mode="r"); return [dict(set=s, n=i, clip=q[0], cond=q[1], value=q[2], query=R.peaks(X[i].astype(float), 25), dur=10.0) for i, q in enumerate(json.loads((OUT / "queries.json").read_text())[s]) if i % step == 0]


def margin(c): return (c[3] - R.FOUND[1]) * c[5] - R.FOUND[0] if c[5] >= R.INSIDE else -99


def judged(row, deep, lists=(0, 1, 2, 3), hide=False):
    """The answer with the first `deep` tracks of each list over the whole index: [name, own?, votes, ...] or None."""
    C = [c for c in row["c"] if not (hide and c[1])]; pick = {}
    for l in lists:
        for c in sorted(C, key=lambda c: -c[2][l])[:deep]: pick[c[0]] = c
    best = max(pick.values(), key=margin, default=None); return best if best and margin(best) >= 0 else None


def show(rows, name):
    for s in dict.fromkeys(r["set"] for r in rows):
        g = [r for r in rows if r["set"] == s]; out = []
        for deep in (1, 3, DEEP):
            a, h = [judged(r, deep) for r in g], [judged(r, deep, hide=True) for r in g]; out.append(f"{sum(bool(x and x[1]) for x in a)} right, {sum(bool(x and not x[1]) for x in a)} other, hidden {sum(bool(x) for x in h)}")
        alone = sum(any(c[1] and margin(c) >= 0 for c in r["c"]) for r in g); print(f"{name} {s:<9} {len(g):>3} queries | first 1 of each list: {out[0]} | 3: {out[1]} | {DEEP}: {out[2]} | own track passes the bar in {alone} | {np.mean([r['s'][0] for r in g]):.1f} + {np.mean([r['s'][1] for r in g]):.1f} s")


if __name__ == "__main__":
    NAME, DK, DT = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); sets = (sys.argv[4] if len(sys.argv) > 4 else "real").split(","); Q = []
    for s in sets: Q += real() if s == "real" else old(*(lambda a: (a[0], int(a[1]) if len(a) > 1 else 1))(s.split(":")))
    parts, secs = [[] for _ in Q], [[0, 0] for _ in Q]; t0 = time.time()
    for store in v4.STORES + [P.HERE / "data/reserve/15.pkl"]:
        scale.INDEX = sort(scale.load(store))
        with mp.get_context("fork").Pool(WORK := 8) as pool:
            for p, t, (o, a, b) in zip(parts, secs, pool.map(one, Q, chunksize=2)): p += o; t[0] += a; t[1] += b
    rows = [{k: v for k, v in q.items() if k != "query"} | {"c": p, "s": s} for q, p, s in zip(Q, parts, secs)]; (P.HERE / f"results/v7_try_{NAME}.json").write_text(json.dumps(rows)); show(rows, NAME); print(f"{time.time() - t0:.0f} s")
