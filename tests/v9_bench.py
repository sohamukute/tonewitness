"""v9 on SD-RR, all 496 songs in the collection (data/v9_dev/songs.i16). SET look = the 75 recordings of learning songs the phase work was done on, all first recordings of their songs;
new = the 518 second and third recordings of the learning songs, which no version was ever asked about; closed = the 711 recordings of the other half, which v8 was asked about once.
usage: python3 tests/v9_bench.py index                      the keys of all songs
       python3 tests/v9_bench.py ask SET SECONDS [N]        places from the keys, judged; the first SECONDS of each recording. Rows to results/v9/v9_SET_SECONDS.pkl, can go on after a stop
       python3 tests/v9_bench.py hide SET SECONDS [N]       the same with the recording's own song left out
       python3 tests/v9_bench.py chance SET SECONDS [N]     control: every phase replaced by chance, loudness kept
       python3 tests/v9_bench.py scan SET SECONDS [hide|chance]    the full scan for those that nothing was sure about
       python3 tests/v9_bench.py rivals SET SECONDS [N]     v8 and the pair hash on the same pieces
       python3 tests/v9_bench.py show SET SECONDS ..."""
import json, pickle, sys, time
import numpy as np
from scipy import signal
sys.path[:0] = ["versions", "tests"]
import fresh, sdrr, v8, v9
from sdrr8 import DEV, stored
from v8_try import TWINS
from v9_audio import FILE as LOOKED
from v9_cache import order

DIR, AT = sdrr.HERE / "data/v9_dev", {r["query_id"]: float(r["reference_begin_seconds"]) for r in sdrr.manifest()} | json.loads((sdrr.HERE / "data/v8_dev/places.json").read_text())      # where learning recordings begin was measured to a few ms
own = lambda c: {c, TWINS.get(c, c)}

def recordings(which):
    seen = {n for n in stored(LOOKED)}; R = order([r for r in sdrr.manifest() if (r["reference_id"] in DEV) == (which != "closed")])
    if which == "closed": return R
    return [r for r in R if r["query_id"] in seen] if which == "look" else [r for r in R if not r["query_id"].endswith("-q1")]

def rows(kind, which, s): return sdrr.HERE / f"results/v9/v9_{kind}_{which}_{s}.pkl"
def sound(r, s, kind="ask"): x = v8.decode(sdrr.HOME / r["query_path"])[:int(s * v9.SR)] * 32767; return scrambled(x, int(r["reference_id"])) if kind == "chance" else x
def scrambled(x, seed):
    """The same loudness in every cell of 1/32 s and 32 Hz, every phase drawn by chance."""
    S = signal.stft(x, nperseg=1000, noverlap=750)[2]; y = signal.istft(np.abs(S) * np.exp(2j * np.pi * np.random.default_rng(seed).random(S.shape)), nperseg=1000, noverlap=750)[1][:len(x)]; return y * np.sqrt(np.mean(x ** 2) / np.mean(y ** 2))

def ask(kind, which, s, N):
    C, out = v9.Collection(DIR), rows(kind, which, s); have, t0 = stored(out, trim=True), time.time()
    with open(out, "ab") as f:
        for r in recordings(which)[:N]:
            if r["query_id"] in have: continue
            x = sound(r, s, kind); t = time.process_time(); (found, step), = v9.ask(C, [x], not_in=[own(r["reference_id"])] if kind == "hide" else None)
            pickle.dump((r["query_id"], {"clip": r["reference_id"], "found": found[:20], "step": step, "s": time.process_time() - t}), f, protocol=5); f.flush()
    print(f"{kind} {which} {s} s: bar {C.bar:.1f}, {time.time() - t0:.0f} s", flush=True)

def scan(kind, which, s):
    C, S, D, out = v9.Collection(DIR), v9.Scan(), stored(rows(kind, which, s)), rows(kind + "scan", which, s); have, t0 = stored(out, trim=True), time.time(); R = [r for r in recordings(which) if r["query_id"] in D and D[r["query_id"]]["step"] == 0 and r["query_id"] not in have]
    number = {n: i for i, (n, *_) in enumerate(C.songs)}
    with open(out, "ab") as f:
        for a in range(0, len(R), 40):
            part = R[a:a + 40]; xs = [sound(r, s, kind) for r in part]
            for r, x, p in zip(part, xs, S.places(C, xs, leave=[{number[c] for c in own(r["reference_id"])} if kind == "hide" else () for r in part])): pickle.dump((r["query_id"], C.looked(v9.phases(x), p, 8)), f, protocol=5)
            f.flush()
    print(f"scan, {kind} {which} {s} s: {len(R)} recordings, {time.time() - t0:.0f} s", flush=True)

def rivals(which, s, N):
    import retrace as R7
    if (which, s) == ("closed", 10):                          # both were asked about these before (F16, F17): their answers are on disk
        P, places = {r["n"]: r["pair"][0] for r in json.loads((sdrr.HERE / "results/sdrr/sdrr_pair_same.json").read_text())}, next(iter(stored(rows("rivals", "new", 10.0)).values()))["places"]
        with open(rows("rivals", which, s), "wb") as f:
            for n, r in stored(sdrr.HERE / "results/sdrr8/sdrr8_same.pkl").items(): pickle.dump((n, {"clip": r["clip"], "found": r["found"][:6], "named": r["own"], "pair": P[n], "places": places}), f, protocol=5)
        return
    songs = {k[1]: v for k, v in stored(sdrr.HERE / "data/v8_dev/peaks.pkl", lambda k: k[0] == "same").items()}; C, I = v8.Catalogue(songs), R7.Index(invariant=False, cap=R7.CAP)
    for r in sdrr.load("same"): I.add(r["clip"], R7.pairs(*r["peaks"]), r["dur"])
    fresh.PAIR, out = I.build(), rows("rivals", which, s); have, t0 = stored(out, trim=True), time.time()
    with open(out, "ab") as f:
        for r in recordings(which)[:N]:
            if r["query_id"] in have: continue
            x = v8.decode(sdrr.HOME / r["query_path"])[:int(s * v8.SR)]; y = R7.decode(sdrr.HOME / r["query_path"])[:int(s * R7.SR)]; found = C.search(v8.peaks(x), s); a = fresh.answer("pair", None, R7.peaks(R7.cqt(y), R7.QUERY_PER_S), s)
            pickle.dump((r["query_id"], {"clip": r["reference_id"], "found": found[:6], "named": C.name(found, s), "pair": I.names[a["track"]] if a["track"] >= 0 else None, "places": C.places}), f, protocol=5); f.flush()
    print(f"rivals {which} {s} s: {time.time() - t0:.0f} s", flush=True)

def same_sound(C, clip, at, song, start, s):
    """Nats of the clean song itself, where the recording was made of it, against the other song where the recording pointed to: thousands if both hold the same sample."""
    number = {n: i for i, (n, *_) in enumerate(C.songs)}; a = int(at * v9.SR); return v9.evidence(v9.phases(C.song(number[clip])[a:a + int(s * v9.SR)].astype(np.float64)), C.song(number[song]), int(start * v9.SR))[0]

def show(which, lengths):
    C = v9.Collection(DIR); bar = C.bar; line = lambda name, hit, who: print(f"  {name:<66} {np.mean(hit):7.2%}  ({sdrr.bounds(hit, who)[0]:.2%} to {sdrr.bounds(hit, who)[1]:.2%})")
    print(f"bar {bar:.1f}. Bounds: one-sided 95%, songs drawn again")
    for s in lengths:
        for kind in ("ask", "hide", "chance"):
            D, S = stored(rows(kind, which, s)), stored(rows(kind + "scan", which, s))
            if not D: continue
            F = {n: v9.merge(d["found"], S.get(n, [])) for n, d in D.items()}; best = [(n, F[n][0] if F[n] else (None, 0, 0, 0)) for n in D]; who = [d["clip"] for d in D.values()]
            right = np.array([b[0] in own(D[n]["clip"]) for n, b in best]); sure = np.array([b[1] >= bar for n, b in best]); step = np.array([d["step"] for d in D.values()])
            wrong = [(n, D[n]["clip"], b[0], round(b[1]), round(same_sound(C, D[n]["clip"], AT[n], b[0], b[2], s))) for (n, b), a, c in zip(best, sure, right) if a and not c]
            print(f"{which}, {s} s, {len(D)} recordings of {len(set(who))} songs, {len(S)} scanned" + {"ask": "", "hide": ", OWN SONG LEFT OUT", "chance": ", EVERY PHASE REPLACED BY CHANCE"}[kind])
            if kind == "ask":
                off = np.array([abs(b[2] - AT[n]) if ok else 99 for (n, b), ok in zip(best, right)])
                line("v9 alone, right song first", right, who); line("v9 alone, and the start within 0.1 s", off < .1, who); line("v9 names it at its own bar", sure & right, who)
                print(f"  middle error of the start {np.median(off[off < 99]) * 1000:.0f} ms; decided by 8 places {np.mean(step == 1):.1%}, by the glance {np.mean(step == 2):.1%}; {np.mean([d['s'] for d in D.values()]):.2f} s of one core each without the scan")
                print("  not first:", [(n, D[n]["clip"], b[0], round(b[1], 1)) for (n, b), ok in zip(best, right) if not ok][:30])
                V = stored(rows("rivals", which, s)); n = [k for k in D if k in V]
                if n:
                    top = lambda r: r[0] if r else (None, 0, 0, 0); w = [D[k]["clip"] for k in n]; ok = lambda a: [a(k)[0] in own(D[k]["clip"]) for k in n]; near = lambda a: [a(k)[0] in own(D[k]["clip"]) and abs(a(k)[2] - AT[k]) < .1 for k in n]
                    A, B = lambda k: top(F[k]), lambda k: top(V[k]["found"]); both = lambda k: A(k) if A(k)[1] >= bar or A(k)[1] - bar + v9.SURE >= B(k)[1] - V[k]["places"] else B(k)
                    print(f"  on the {len(n)} that the others were asked about too:")
                    line("v9, v8's guess where phase is unsure: right song first", ok(both), w); line("the same, and the start within 0.1 s", near(both), w); line("v8, right song first", ok(B), w); line("v8, and the start within 0.1 s", near(B), w); line("v8 names it at its own bar", [V[k]["named"] in own(D[k]["clip"]) for k in n], w)
                    line("our copy of the classic pair hash, right song first", [V[k]["pair"] in own(D[k]["clip"]) for k in n], w); line("difference, v9 with v8 behind it less v8", np.subtract(ok(both), ok(B), dtype=float), w)
            else: print(f"  right song first {right.mean():.1%}; highest under the bar", sorted([round(b[1], 1) for (n, b), a in zip(best, sure) if not a])[-5:])
            print(f"  other songs over the bar: {len(wrong)} recordings, {len({w[1] for w in wrong if w[4] < bar})} songs without the same sample; recording, its song, named, nats, nats of clean song against clean song there:", wrong[:40])

if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "index": t = time.time(); C = v9.Collection.index(DIR); print(len(C.at), "keys", f"{len(C.at) / C.songs[-1][2] * v9.SR:.0f} a second, {time.time() - t:.0f} s")
    elif what in ("ask", "hide", "chance"): ask(what, a[0], float(a[1]), int(a[2]) if len(a) > 2 else None)
    elif what == "scan": scan(a[2] if len(a) > 2 else "ask", a[0], float(a[1]))
    elif what == "rivals": rivals(a[0], float(a[1]), int(a[2]) if len(a) > 2 else None)
    else: show(a[0], [float(s) for s in a[1:]])
