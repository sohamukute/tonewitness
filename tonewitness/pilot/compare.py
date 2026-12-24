"""Was the program right in the shop? Compares what a person wrote down with the program's log, and says yes or no by limits that stand here before anybody goes to a shop.

python3 tonewitness/pilot/compare.py sheet.csv plays.jsonl       sheet: title, start, heard (clear, faint or no); start is the time of day, h:mm:ss, by the clock of the computer
python3 tonewitness/pilot/compare.py demo                        a check of this program itself

A play counts as found if the log holds one entry with its title that covers its beginning, give or take NEAR seconds."""
import csv, json, math, sys
from datetime import datetime, timezone

NEAR = 5.0                                 # seconds a person with a watch may be off
CLEAR, WRONG = 0.95, 0                     # at least this share of the plays that a person heard clearly; at most so many entries that nobody heard
ENOUGH = 60                                # clear plays; with fewer the answer is "not enough"


def seconds(t):
    """Seconds since midnight, by the clock of this computer, out of 14:03:20 or 2026-12-24T13:03:20+00:00; a number stays what it is."""
    if isinstance(t, (int, float)): return float(t)
    if "T" in t: t = datetime.fromisoformat(t).astimezone().strftime("%H:%M:%S.%f")
    h, m, s = ("0:0:" + t.strip()).split(":")[-3:]; return int(h) * 3600 + int(m) * 60 + float(s)


def plays(text):
    """The log: a list, or one entry in each line."""
    return [dict(e, start=seconds(e["start"]), end=seconds(e["end"])) for e in (json.loads(text) if text.lstrip().startswith("[") else map(json.loads, filter(str.strip, text.splitlines())))]


def low(k, n):
    """The share that is at least there, with 95% confidence, when k of n were found (Clopper and Pearson)."""
    if not k: return 0.0
    a, z = 0.0, 1.0
    for _ in range(50): p = (a + z) / 2; a, z = (p, z) if sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)) < .05 else (a, p)
    return a


def compare(sheet, log):
    """Every play with the entries that belong to it, and the entries that belong to none."""
    used, rows = set(), []
    for p in sheet:
        hits = [i for i, e in enumerate(log) if e["title"] == p["title"] and i not in used and e["start"] - e.get("begins_at", 0) - NEAR <= p["start"] <= e["end"] + NEAR]; used |= set(hits); rows.append(dict(p, entries=len(hits), level=log[hits[0]].get("level") if hits else None))
    return rows, [e for i, e in enumerate(log) if i not in used]


def verdict(rows, extra):
    out = []
    for how in ("clear", "faint", "no"):
        r = [p for p in rows if p["heard"] == how]; k = sum(p["entries"] == 1 for p in r); v = sorted(p["level"] for p in r if p["level"] is not None)
        if r: out.append(f"heard {how}: {len(r)} plays, {k} logged once ({k / len(r):.1%}; at least {low(k, len(r)):.1%} with 95% confidence), {sum(p['entries'] > 1 for p in r)} more than once, {sum(not p['entries'] for p in r)} not at all" + (f"; loudness in the log {v[len(v) // 2]:.0f} dB in the middle case, {v[0]:.0f} to {v[-1]:.0f}" if v else ""))
    clear = [p for p in rows if p["heard"] == "clear"]; k = sum(p["entries"] == 1 for p in clear); out.append(f"entries that nobody wrote down: {len(extra)}" + "".join(f"\n   {e['title']} at {int(e['start'] // 3600)}:{int(e['start'] // 60 % 60):02}:{int(e['start'] % 60):02}" for e in extra))
    ok = len(extra) <= WRONG and clear and k >= CLEAR * len(clear)
    return out + [f"VERDICT: {'not enough: ' + str(len(clear)) + ' clear plays of ' + str(ENOUGH) if len(clear) < ENOUGH else 'passed' if ok else 'failed'}"]


def demo():
    sheet = [dict(title=f"Spot {i % 3}", start=100.0 * i, heard="clear" if i % 10 else "faint") for i in range(100)]; log = [dict(title=p["title"], start=p["start"] + 1, end=p["start"] + 30, level=3.0 if p["heard"] == "clear" else -9.0) for p in sheet]
    assert "3 dB in the middle" in verdict(*compare(sheet, log))[0] and "-9 dB" in verdict(*compare(sheet, log))[1]
    assert verdict(*compare(sheet, log))[-1] == "VERDICT: passed"
    assert verdict(*compare(sheet, log + [dict(title="Spot 1", start=50.0, end=60.0)]))[-1] == "VERDICT: failed"          # one entry that nobody heard
    assert verdict(*compare(sheet, log[:80]))[-1] == "VERDICT: failed"                                                       # a fifth was missed
    assert verdict(*compare(sheet, log + log[:9]))[-1] == "VERDICT: failed"                                                  # nine were booked twice
    assert verdict(*compare(sheet[:30], log[:30]))[-1].startswith("VERDICT: not enough")
    assert verdict(*compare(sheet, []))[-1] == "VERDICT: failed" and seconds("1:02:03") == seconds(datetime(2026, 12, 24, 1, 2, 3).astimezone().astimezone(timezone.utc).isoformat()) == 3723 and abs(low(90, 90) - .05 ** (1 / 90)) < 1e-6
    print("all good")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]: sys.exit(demo())
    if len(sys.argv) != 3: sys.exit(__doc__)
    sheet = [dict(title=r["title"].strip(), start=seconds(r["start"]), heard=r["heard"].strip().lower()) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")) if r["title"].strip()]; bad = {p["heard"] for p in sheet} - {"clear", "faint", "no"}
    if bad: sys.exit(f"heard must be clear, faint or no, not {', '.join(sorted(bad))}")
    print("\n".join(verdict(*compare(sheet, plays(open(sys.argv[2], encoding="utf-8").read())))))
