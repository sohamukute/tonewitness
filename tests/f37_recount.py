"""F37 and A22 counted a second time, in another way than f37_shop.py does it: plays and entries are painted on a time line of 10 ms.
usage, from the project folder: python3 tests/f37_recount.py [test]"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent; half = sys.argv[1] if len(sys.argv) > 1 else "test"
def station(k, which="new"):
    """For each play: (level, entries that lie on it, share painted, beginning off, end off, loudness read). And the entries that lie on no play of their title."""
    truth, log = json.loads((HERE / f"data/f37/{half}_{k}.json").read_text()), json.loads((HERE / f"results/f37/f37_{which}_{half}_{k}.json").read_text())
    n = int(truth["seconds"] * 100) + 200; stage = np.full(n, -1); at = lambda t: int(round(t * 100)); rows, stray = [], []; mine = {i: [] for i in range(len(truth["plays"]))}
    for i, p in enumerate(truth["plays"]): assert (stage[at(p["start"]):at(p["end"])] == -1).all(); stage[at(p["start"]):at(p["end"])] = i      # two plays never sound at once
    for e in log:
        under = Counter(int(i) for i in stage[max(0, at(e["start"])):at(e["end"])]); own = [(c, i) for i, c in under.items() if i >= 0 and truth["plays"][i]["title"] == e["title"]]
        if own and max(own)[0] > 50 * e["seconds"]: mine[max(own)[1]].append(e)
        else: stray.append((e["title"], e["start"], {i for i in under if i >= 0}))
    for i, p in enumerate(truth["plays"]):
        heard = np.zeros(n, bool)
        for e in mine[i]: heard[max(0, at(e["start"])):at(e["end"])] = True
        E = mine[i]; rows.append((p["level"], len(E), heard[stage == i].mean(), *((min(e["start"] for e in E) - p["start"], max(e["end"] for e in E) - p["end"], E[0].get("level")) if E else (None,) * 3), p["title"]))
    return rows, stray

if __name__ == "__main__":
    A = [station(k) for k in range(6)]; rows = [r for a, _ in A for r in a]; stray = [s for _, b in A for s in b]; up = [r for r in rows if r[0] >= -10]; good = lambda r: r[1] == 1 and r[2] >= .8
    edges = np.abs([v for r in up if r[1] for v in r[3:5]]); low = [abs(r[5] - r[0]) <= 3 for r in rows if r[1] and -15 <= r[0] <= 0]; high = [r[5] >= 0 for r in rows if r[1] and r[0] > 0]
    print(f"(a) {sum(map(good, up))} of {len(up)} = {100 * np.mean([good(r) for r in up]):.2f}%   (b) {len(stray)} {[s[:2] for s in stray]}"); print(f"(c) middle {np.median(edges):.3f} s, within 1 s {100 * np.mean(edges <= 1):.2f}% of {len(edges)}, worst {edges.max():.2f} s   (d) {100 * np.mean(low):.2f}% of {len(low)}, {100 * np.mean(high):.2f}% of {len(high)}")
    print("(e)", sum(len(json.loads((HERE / f"results/f37/f37_new_{half}_{k}.json").read_text())) for k in (6, 7)), "entries")
    for which in ("new", "old"): r, s = station(8, which); print(f"(f) {which}: {sum(good(p) and not any(i in o for _, _, o in s) for i, p in enumerate(r))} of {len(r)}, {len(s)} entries under another name")
    print("by loudness: level (once and 80%, plays, twice, missed)", {l: (sum(good(r) for r in rows if r[0] == l), sum(r[0] == l for r in rows), sum(r[1] > 1 for r in rows if r[0] == l), sum(not r[1] for r in rows if r[0] == l)) for l in (10, 5, 0, -5, -10, -15, -20)})
    call = [station(100 + k) for k in (0, 1)]; C, N = [r for a, _ in call for r in a], [r for a, _ in A[:2] for r in a]; both = [abs(c[5] - n[5]) <= 3 for c, n in zip(C, N) if c[1] and n[1]]; cu = [good(r) for r in C if r[0] >= -10]
    print(f"A22 (a) {sum(cu)} of {len(cu)} = {100 * np.mean(cu):.2f}%   (b) {sum(len(b) for _, b in call)}   (c) {100 * np.mean(both):.2f}% of {len(both)}; all levels {sum(map(good, C))} of {len(C)}, without the path {sum(map(good, N))}")
