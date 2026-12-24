"""search() of retrace.py for many queries: the votes on the GPU, the line-ups by the module's own functions in worker processes. One pass gives both answers,
with the query's own track in the index and hidden. Needs PyTorch with CUDA. Takes at most three quarters of the card, in memory (with what the desktop uses) and
in time. If the index is too big for that, it is cut into parts by track, and the parts take turns.
usage: python3 tests/v7_gpu.py check    same answers as the module?"""
import ctypes, gc, itertools, multiprocessing as mp, os, pickle, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import v4
from phone_try import P, R

trim, turns = ctypes.CDLL("libc.so.6").malloc_trim, itertools.count(1)


def lay(z):
    """What search() returns for one query, own track hidden and not, from the votes and hits that the card found."""
    if next(turns) % 20 == 0: trim(0)                        # or a worker slowly fills its own copy of every hole in the memory it inherited
    p, dur, own, votes, picks, free = z; I = INDEX; tq = R._keys(p)[0][0]; count, best = R._news(p[0], p[1]), {}; out = []
    for kind, r, h in picks: best[kind, r] = R._cover(I, p, {"track": int(r), "name": I.names[r], "kind": kind, "score": int(votes[kind][r])}, R._lines(I, h, kind, tq, dur / 2), count, R.COST)
    for hide in (True, False):
        c = []
        for kind in R.KINDS:
            most = votes[kind].copy(); most[own if hide and own >= 0 else []] = 0; crowd = int(max(np.partition(most, -R.CROWD[0])[-R.CROWD[0]], R.CROWD[1]))
            for r in np.argsort(-most, kind="stable")[:R.FIRST]:
                if most[r] >= 3: b = best[kind, r]; c.append(b | {"margin": R._joint(b, crowd), "crowd": crowd})
        ok = I.track[free[1]] != (own if hide else -1); a = R._any(I, tuple(v[ok] for v in free), tq, p, count); crowd = max(a[-1]["score"] if len(a) == R.TOP else 0, R.CROWD[1])
        out.append(c + [x | {"crowd": crowd} for x in a])
    return out


class Votes:
    def __init__(self, I, parts):
        """The entries in the order of the tempo line, cut into parts by track, and for each other line its order. All in main memory; load() puts one part on the card."""
        self.n, self.parts, self.at = len(I.names), [], None
        first = np.flatnonzero(np.r_[True, I.key[1:] != I.key[:-1]]); self.common = I.key[first][np.diff(np.r_[first, len(I.key)]) > R.COMMON * max(self.n, 500)]
        lines = {}
        for line in R.ALONG: lines[line] = I.along(line); I._sorted.clear()
        for p in range(parts):
            mine = (I.track >= p * self.n // parts) & (I.track < (p + 1) * self.n // parts); x, o = lines["tempo"]; ok = mine[o]; first = o[ok]; at = np.zeros(len(mine), np.int32); at[first] = np.arange(len(first), dtype=np.int32)
            part = dict(first=first, track=I.track[first].astype(np.int16), x_tempo=x[ok]) | {k: getattr(I, k)[first] for k in ("ta", "ka", "span", "g1", "g2")}
            for line in ("speed", "pitch"): x, o = lines[line]; ok = mine[o]; part |= {f"x_{line}": x[ok], f"o_{line}": at[o[ok]]}
            self.parts.append(part)

    def start(self):
        import torch
        free, size = torch.cuda.mem_get_info(); torch.cuda.set_per_process_memory_fraction((0.75 * size - (size - free) - 5e7) / size); self.t = torch; self.often = torch.from_numpy(self.common).cuda()

    def rest(self):
        """Called every few milliseconds of work: waits long enough to keep the card's load under 75%, the desktop's third of it included."""
        self.t.cuda.synchronize(); time.sleep(2.0 * (time.time() - self.since)); self.since = time.time()

    def load(self, p):
        if p != self.at: self.on = None; self.on = {k: self.t.from_numpy(a).cuda() for k, a in self.parts[p].items() if k != "first"}; self.at = p
        self.since = time.time()

    def slices(self, n, size=1_500_000):
        """Runs of keys with about size entries to look at."""
        t = self.t; at = t.cumsum(n, 0); lo = 0
        for hi in t.unique(t.searchsorted(at, t.arange(size, int(at[-1]) + size, size, device="cuda")).clip(max=len(n) - 1)).tolist() if len(n) else (): yield slice(lo, hi + 1); lo = hi + 1

    def spread(self, lo, n):
        t = self.t; i = t.repeat_interleave(t.arange(len(n), device="cuda"), n); return i, lo[i] + t.arange(len(i), device="cuda") - (t.cumsum(n, 0) - n)[i]

    def fullest(self, track, cell, at, qi):
        """Most votes of any cell, per track: as _fullest() and what search() makes of it. Tracks that never get 3 votes count as 0, they play no part."""
        t = self.t; most = t.zeros(self.n, dtype=t.int64, device="cuda"); at_cell = (track << 7 | (cell + 64)) << 18
        for g in (0, 1):
            code = at_cell | (t.floor(at + g / 2).long() + (1 << 12)).clip(0, (1 << 18) - 1); slot = (code * 0x9E3779B97F4A7C15 >> 40) & (1 << 23) - 1       # most cells hold one chance hit: out with them before the sort
            ok = t.bincount(slot, minlength=1 << 23)[slot] >= 3; x = t.unique_consecutive(t.sort(code[ok] << 20 | qi[ok])[0]) >> 20
            if len(x): code, votes = t.unique_consecutive(x, return_counts=True); most.scatter_reduce_(0, code >> 25, votes, "amax")
        return t.where(most >= 3, most, 0)

    def ask(self, p, dur, own):
        """For the part on the card: votes per kind and track, the hits of the tracks with most votes, and v4's hits."""
        t, d, first = self.t, self.on, self.parts[self.at]["first"]; trip, key, who = R._keys(p); up = lambda a: t.from_numpy(np.asarray(a)).cuda(); tq, kq, sq, g1, g2 = (up(a) for a in trip); blur = up(R.BLUR[0] + R.B * np.log2(1 + R.BLUR[1] / trip[2])); w_, middle, votes, picks = up(who), dur / 2, {}, []
        level = lambda qi, ei: ((g1[qi] - d["g1"][ei]).abs() <= R.STEP_TOL) & ((g2[qi] - d["g2"][ei]).abs() <= R.STEP_TOL); shift = lambda qi, ei: (kq[qi] - d["ka"][ei], R.B * t.log2(d["span"][ei] / sq[qi]))
        for line in R.ALONG:
            x = d["x_" + line]; at = up(key * R.WIDE + R.ALONG[line](trip[1], trip[2])[who]); w = R.BLUR[0] if line == "tempo" else blur[w_]; lo = t.searchsorted(x, at - w); n = t.searchsorted(x, at + w, right=True) - lo; found = []
            for s in self.slices(n):
                i, ei = self.spread(lo[s], n[s]); qi = w_[s][i]; ei = ei if line == "tempo" else d["o_" + line][ei].long(); ok = level(qi, ei); qi, ei = qi[ok], ei[ok]
                m, e = shift(qi, ei); ok = (m.abs() <= R.M_MAX) & (e.abs() <= R.B * R.LA_MAX / np.log(2)); found.append((qi[ok].int(), ei[ok].int())); del i, qi, ei, m, e, ok; self.rest()
            qi, ei = (t.cat(v) for v in zip(*found)) if found else (t.zeros(0, dtype=t.int32, device="cuda"),) * 2; del found; track = d["track"][ei]; parts = 1 + len(qi) // 700_000
            for kind in (k for k, v in R.KINDS.items() if v == line):
                step, width = R.GRID[kind]; v = np.zeros(self.n, int)
                for part in range(parts):                                # votes are per track, so slices of tracks change nothing
                    h = t.nonzero(track % parts == part)[:, 0]; q_, e_ = qi[h].long(), ei[h].long(); y, w = shift(q_, e_)[line == "tempo"], blur[q_] if line == "tempo" else R.BLUR[0]
                    if kind == "as it is": i = t.nonzero(y.abs() <= w)[:, 0]; cell = t.zeros_like(i)
                    else: lo = t.ceil((y - w) / step).long(); i, cell = self.spread(lo, (t.floor((y + w) / step).long() - lo + 1).clip(0))
                    q_, e_ = q_[i], e_[i]; speed = 2.0 ** (cell * step / R.B) if kind in ("speed", "tempo") else 1.0; v = np.maximum(v, self.fullest(d["track"][e_].long(), cell, (d["ta"][e_] + speed * (middle - tq[q_])) / width, q_).cpu().numpy()); del h, i, y, w, cell, speed, q_, e_; self.rest()
                votes[kind] = v
                for r in np.argsort(-v, kind="stable")[:R.FIRST + 1]:
                    if v[r] >= 3: mine = track == int(r); q_, e_ = qi[mine].long(), ei[mine].long(); picks.append((kind, int(r), (q_.cpu().numpy(), first[e_.cpu().numpy()], *(a.cpu().numpy() for a in shift(q_, e_)), blur[q_].cpu().numpy())))
            del track, qi, ei
        # v4's _hits(), but only those on tracks that hold one of the 4 * TOP fullest cells of their block in _vote(), with or without the own track: no other track counts there
        key = up(R.triplets(*p, R.ASK)[0]); x = d["x_tempo"]; lo = t.searchsorted(x, (key - 0.5) * R.WIDE); n = t.searchsorted(x, (key + 0.5) * R.WIDE) - lo; n[t.isin(key, self.often)] = 0; found = []
        for s in self.slices(n):
            i, ei = self.spread(lo[s], n[s]); qi = s.start + i; ok = level(qi, ei); qi, ei = qi[ok], ei[ok]
            m, la = kq[qi] - d["ka"][ei], t.log(d["span"][ei] / sq[qi]); ok = (m.abs() <= R.M_MAX) & (la.abs() <= R.LA_MAX); found.append((qi[ok], ei[ok], m[ok], la[ok])); self.rest()
        none = t.zeros(0, dtype=t.int64, device="cuda"); qi, ei, m, la = (t.cat(v) for v in zip(*found)) if found else (none, none, none / 1, none / 1); c = d["ta"][ei] + t.exp(la) * (middle - tq[qi]); track = d["track"][ei].long()
        code, n = t.unique_consecutive(t.sort((((track * 128 + t.round(m / R.CELL[0]).long() + 64) * 128 + t.round(la / R.CELL[1]).long() + 64) << 24) + t.round(c / R.CELL[2]).long() + (1 << 23))[0], return_counts=True)
        rank = code[t.sort(-n, stable=True)[1]] >> 38; mine = t.isin(track, t.unique(t.cat([x[:4 * R.TOP] for b in range(self.n // R.BLOCK + 1) for r in [rank[rank // R.BLOCK == b]] for x in (r, r[r != own])])))
        qi, ei, m, la, c = (a[mine].cpu().numpy() for a in (qi, ei, m, la, c)); return votes, picks, (qi, first[ei], m, la, c)


def join(p, dur, own, got):
    """The parts' answers to one query as one."""
    votes = {k: sum(g[0][k] for g in got) for k in R.KINDS}; top = {k: set(np.argsort(-v, kind="stable")[:R.FIRST + 1].tolist()) for k, v in votes.items()}
    free = [np.concatenate(v) for v in zip(*(g[2] for g in got))]; o = np.lexsort((free[1], free[0])); return p, dur, own, votes, [x for g in got for x in g[1] if x[1] in top[x[0]]], tuple(v[o] for v in free)


def many(Q, workers=4, index=None, parts=2, batch=40):
    """For each query (query, dur, clip) what search() says with the own track hidden, and with it. One after the other, as they get ready. Prints the pace."""
    global INDEX
    INDEX = index or v4.whole(); at = {n: i for i, n in enumerate(INDEX.names)}; gpu = Votes(INDEX, parts)
    if index is None: INDEX.key = INDEX.ka = INDEX.span = INDEX.g1 = INDEX.g2 = None       # the workers need the rest only
    gc.collect(); gc.freeze(); trim(0)                                       # or the workers' garbage collectors copy all of its memory, page by page
    print(f"  main process {int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e9:.1f} GB", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:       # before CUDA starts: a process that uses it must not fork
        gpu.start(); t0, wait, turn = time.time(), [], list(range(parts))
        for b in range(0, len(Q), batch):
            asked = [(q["query"], q["dur"], at.get(q["clip"], -1)) for q in Q[b:b + batch]]; got = [[] for _ in asked]
            for part in turn:
                gpu.load(part)
                for g, a in zip(got, asked): gpu.since = time.time(); g.append(gpu.ask(*a)); gpu.rest()
            turn.reverse()
            for a, g in zip(asked, got):
                wait.append(pool.apply_async(lay, (join(*a, g),)))
                if len(wait) > 2 * workers: yield wait.pop(0).get()
            if b // batch % 5 == 4: print(f"  {b + len(asked)} of {len(Q)}, {(time.time() - t0) / (b + len(asked)):.2f} s per query", flush=True)
        yield from (w.get() for w in wait); print(f"  {len(Q)} queries, {(time.time() - t0) / max(len(Q), 1):.2f} s each, card memory {gpu.t.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    import v7_try as T
    more = lambda s: pickle.loads((P.HERE / f"data/v7_dev/{s}.pkl").read_bytes())[::20]
    Q = T.old("sim", 60) + T.old("time", 60) + T.old("clean", 120) + more("mix") + more("mixsim") + more("junk"); Q += [Q[0] | {"query": tuple(v[:n] for v in Q[0]["query"])} for n in (0, 1, 3, 4, 8)]; I = v4.whole(v4.STORES[:3]); a = list(many(Q, 4, I, 3)); bad = n = 0
    for q, both in zip(Q, a):
        for hide, x in zip((True, False), both):
            I.hide = I.names.index(q["clip"]) if hide and q["clip"] in I.names else -1; y = R.search(I, q["query"], q["dur"]); n += 1; f = lambda c: [(d["name"], d["kind"], d["score"], round(d["coverage"], 9), round(d["strict"], 9), d["inside"], round(float(d["margin"]), 6)) for d in c]; bad += f(x) != f(y)
            if f(x) != f(y): print([z for z in zip(f(x), f(y)) if z[0] != z[1]][:2])
    print(f"{n} answers, {bad} differ from the module")
