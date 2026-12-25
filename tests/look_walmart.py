"""A look at real shops, no test: films that people made inside Walmart shops, asked against seven hours of the radio programme of these shops.
usage, from the project folder: python3 tests/look_walmart.py make -|back FILE ... | ask -|back NUMBER | show"""
import json, os, subprocess, sys, time
from pathlib import Path
sys.path[:0] = ["tonewitness", "versions", "tests"]
import engine as E
import numpy as np
SRC, DIR, PIECE, LAP = Path("data/dl_realshop"), Path("data/look_shop"), 900, 10
def catalogue(back=""): return E.Catalogue(DIR / ("radio" + back))
def piece(f, a, back):
    x = np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(a), "-t", str(PIECE), "-i", str(f), "-map", "0:a:0", "-ac", "1", "-ar", str(E.SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32); return x[::-1].copy() if back else x
def make(back, *stems):
    back = back.strip("-"); (DIR / ("radio" + back)).mkdir(parents=True, exist_ok=True); C = catalogue(back); long = lambda f: int(1203 if f.stat().st_size < 3e7 else 10805)          # the files do not all say how long they are
    C.change([(f"{s} {a}", lambda f=f, a=a: piece(f, a, back), {}) for s in stems for f in [SRC / f"radio/{s}.mp3"] for a in range(0, long(f) - LAP, PIECE - LAP)]); print(len(C.facts), "titles", round(C.hours, 2), "hours, limit", round(float(C.limit), 1))
def ask(back, me):
    """Several of these share the films: who makes the file `taken` first has the film. The complete search every 20 s, for the control every 60 s."""
    back = back.strip("-")
    while back and len(finds()[0]) < len(json.loads((SRC / "walmart/list.json").read_text())): time.sleep(3)          # the control waits for the last film
    if back and not any(r["found"] for r in finds()[0].values()): return print("nothing was named forwards: no control needed")
    C = catalogue(back); assert len({k.split()[0] for k in C.facts}) == 6; out = DIR / f"walmart{back}_{me}.json"; R = {}; assert not out.exists(); done = finds(back)[0]
    for f in sorted((SRC / "walmart").glob("[0-9]*.flac"), key=lambda f: -f.stat().st_size):
        if f.stem in done: continue
        try: os.close(os.open(DIR / f"taken{back}_{f.stem}", os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        x = E.decode(f); n = max(1, (len(x) - 10 * E.SR) // (5 * E.SR) + 1); r = []
        for a in range(0, 5 * n, 5):
            y = x[a * E.SR:(a + 10) * E.SR]; q = C.ask(y, thorough=a % (60 if back else 20) == 0) if len(y) > E.SR else None
            if q: r.append([a, q["title"], q["at"], q["evidence"], q["ppm"], q["step"], round(float(10 * np.log10(np.divide(*C.level(y, q["title"], q["at"], q["ppm"])))), 1)])
        R[f.stem] = dict(seconds=round(len(x) / E.SR, 1), windows=n, found=r); out.write_text(json.dumps(R)); print(back, f.stem, R[f.stem]["seconds"], "s", len(r), "of", n, "windows named", r[:2], flush=True)
def finds(back=""):
    """All films with what was named in them, and those that count: a second window of the film fits to within 0.1 s, or the film is shorter than 15 s."""
    R = dict(sorted(kv for f in DIR.glob(f"walmart{back}_[0-9]*.json") for kv in json.loads(f.read_text()).items())); place = lambda q: float(q[1].split()[1]) + q[2] - q[0]          # where the radio stood when the film began
    fits = {k: [q for q in r["found"] if r["seconds"] < 15 or any(p is not q and p[1].split()[0] == q[1].split()[0] and abs(place(p) - place(q)) <= .1 for p in r["found"])] for k, r in R.items()}; return R, {k: q for k, q in fits.items() if q}
def show():
    L = json.loads((SRC / "walmart/list.json").read_text()); C = catalogue(); assert C.facts, "the radio is not in the catalogue: run make first"; out = dict(dates=[f["date"] for f in L], hours=round(C.hours, 1))
    for back in ("", "back"):
        R, sure = finds(back); print(f"{'radio backwards' if back else 'radio'}: {len(R)} films, {sum(r['seconds'] for r in R.values()) / 60:.0f} minutes, {sum(r['windows'] for r in R.values())} windows, {sum(len(r['found']) for r in R.values())} names; films with a find: {len(sure)}")
        for k, q in sure.items(): print("  ", k, L[int(k)]["date"], L[int(k)]["title"][:60], "|", len(q), "windows from", q[0][0], "to", q[-1][0], "s |", q[0][1], f"at {q[0][2]:.1f} s | evidence {max(p[3] for p in q):.0f} | loudness {[p[6] for p in q][:6]}")
        for k, r in R.items():
            if k not in sure and r["found"]: print("   alone:", k, r["found"])
        out[back or "radio"] = dict(films=R, sure=sure)
    Path("results/look/look_walmart.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
