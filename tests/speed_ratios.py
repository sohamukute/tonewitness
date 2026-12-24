#!/usr/bin/env python3
"""How fast are real "sped up" and "slowed" releases?

Finds edited tracks in the iTunes catalogue, pairs each with the same
artist's original and takes alpha = original duration / edited duration.
If the edit was a plain resample, pitch moved by 12*log2(alpha) semitones.

Two pairing rules, on the same lookups:
- v1 (21 Dec, speed_ratios.csv): same core title (every bracket dropped, cut
  at " - "), no version tag; alpha from the median length of all matches.
- v2 (22 Dec): v1's matches, then stricter. The speed tag may hold only speed
  words (no remix, extended, ...); the rest of the edit's title must equal the
  original's whole title, credits such as (feat. X) aside; the original may not
  be credited to a speed-edit act (nightcore, sped up, slowed); and all
  matching originals must agree in length within 2%.
Writes speed_ratios_v2.csv next to this file (every v1 pair, with its v2
result or the reason v2 drops it) and prints the figures the brief quotes.
"""
import csv
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://itunes.apple.com/"
TERMS = ["sped up", "sped up version", "super sped up", "slowed", "slowed reverb", "slowed down"]
COUNTRIES = ["US", "GB"]
MAX_ARTISTS = 180  # iTunes allows about 20 calls a minute
TAG = re.compile(
    r"sped|speed|slow|nightcore|reverb|remix|live|instrumental|acoustic|edit|version|ver\.|mix|8d|karaoke|cover|demo",
    re.I,
)
SPEED = re.compile(r"sped|speed|slow|nightcore", re.I)
SPEED_WORDS = {"sped", "speed", "up", "slowed", "slow", "down", "nightcore", "reverb", "version", "ver",
               "super", "ultra", "and", "x"}
GROUP = re.compile(r"\((?:[^()]|\([^()]*\))*\)|\[[^\]]*\]")  # (..), (.. (..) ..) or [..]


def get(path, **params):
    for wait in (3.2, 60):  # 403 when over the rate limit
        time.sleep(wait)
        url = API + path + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r).get("results", [])
        except (OSError, json.JSONDecodeError):
            pass
    return []


def core(title):
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title).split(" - ")[0]
    return re.sub(r"\W+", " ", title.lower()).strip()


def kind_of(title):
    sped = bool(re.search(r"sped|speed", title, re.I))
    slowed = bool(re.search(r"slowed", title, re.I))
    if sped == slowed or re.search(r"sped|speed|slowed", core(title)):
        return None  # both, neither, or the word is part of the song's own title
    return "sped up" if sped else "slowed"


def split_edit(title):
    """v2: the title without its speed tag, and the tag's words that are not about speed."""
    base, extra = title, []
    for g in GROUP.findall(title):
        if SPEED.search(g):
            extra += [w for w in re.findall(r"[^\W_]+", g.lower()) if w not in SPEED_WORDS]
            base = base.replace(g, " ")
    head, sep, tail = base.rpartition(" - ")
    if sep and SPEED.search(tail):
        extra += [w for w in re.findall(r"[^\W_]+", tail.lower()) if w not in SPEED_WORDS]
        base = head
    return base, extra


def norm(title):
    """v2 title key: every word, except credit groups such as (feat. X)."""
    title = re.sub(r"[(\[]\s*(?:feat|ft|with)\b[^)\]]*[)\]]", " ", title, flags=re.I)
    return re.sub(r"[\W_]+", " ", title.lower()).strip()


def v2_pair(t, cands):
    """v2 on top of v1's candidate originals: (originals kept, reason for dropping or "")."""
    base, extra = split_edit(t["trackName"])
    if extra:
        return [], "tag: " + " ".join(sorted(set(extra)))
    cands = [s for s in cands if norm(s["trackName"]) == norm(base)]
    if not cands:
        return [], "title"
    cands = [s for s in cands if not SPEED.search(s.get("artistName", ""))]
    if not cands:
        return [], "edit act"
    med = statistics.median(s["trackTimeMillis"] for s in cands)
    if any(abs(s["trackTimeMillis"] / med - 1) > 0.02 for s in cands):
        return [], "lengths differ"
    if not 0.5 < med / t["trackTimeMillis"] < 2:
        return [], "range"
    return cands, ""


def figures(name, rows):
    """The figures the brief quotes, from rows with kind, alpha and artist. Grids use the
    sped-up releases outside ±2%, where the two grids meet at x1.00: a 5% step within
    ±0.003, a whole semitone within ±0.06 (each 12% by chance)."""
    sp = [r["alpha"] for r in rows if r["kind"] == "sped up"]
    sl = [r["alpha"] for r in rows if r["kind"] == "slowed"]
    every = sp + sl
    q = statistics.quantiles(sp, n=20)
    out = [a for a in sp if abs(a - 1) > 0.02]
    step = [round(abs(a - 0.05 * round(a / 0.05)), 4) <= 0.003 for a in out]  # alphas carry 4 decimals
    semi = [abs(12 * math.log2(a) - round(12 * math.log2(a))) <= 0.06 for a in out]
    pct = lambda n, d: f"{n / d:.0%}"
    print(f"{name}: {len(every)} pairs from {len({r['artist'] for r in rows})} artists, {len(sp)} sped up, {len(sl)} slowed; "
          f"{sum(abs(a - 1) <= 0.02 for a in every)} inside ±2% ({sum(abs(a - 1) > 0.02 for a in every) / len(every):.1%} outside), "
          f"{sum(abs(a - 1) > 0.05 for a in every)} beyond 5%")
    print(f"  sped up: median x{statistics.median(sp):.3f}, half x{q[4]:.3f} to x{q[14]:.3f}, 90% x{q[0]:.3f} to x{q[18]:.3f}; "
          f"faster by over 5% {pct(sum(a > 1.05 for a in sp), len(sp))}, over 10% {pct(sum(a > 1.10 for a in sp), len(sp))}; "
          f"2 semitones or more {pct(sum(abs(12 * math.log2(a)) >= 2 for a in sp), len(sp))}")
    print(f"  grids: {pct(sum(step), len(out))} on a 5% step, {pct(sum(semi), len(out))} on a whole semitone, "
          f"{sum(a and b for a, b in zip(step, semi))} on both ({len(out)} outside ±2%)")
    if sl:
        print(f"  slowed: median x{statistics.median(sl):.3f}, {sum(abs(a - 1) <= 0.02 for a in sl)} inside ±2%")


def main():
    edited = {}
    for term in TERMS:
        for country in COUNTRIES:
            for t in get("search", term=term, entity="song", limit=200, country=country):
                name = t.get("trackName", "")
                if kind_of(name) and t.get("trackTimeMillis", 0) >= 60000:
                    edited.setdefault((t["artistId"], name.lower()), t)
    by_artist = {}
    for t in edited.values():
        by_artist.setdefault(t["artistId"], []).append(t)
    print(f"{len(edited)} edited tracks from {len(by_artist)} artists; looking up {min(len(by_artist), MAX_ARTISTS)}", flush=True)

    rows = []
    for artist_id, tracks in list(by_artist.items())[:MAX_ARTISTS]:
        songs = [s for s in get("lookup", id=artist_id, entity="song", limit=200) if s.get("wrapperType") == "track"]
        for t in tracks:
            cands = [
                s for s in songs
                if s.get("artistId") == artist_id
                and core(s.get("trackName", "")) == core(t["trackName"])
                and not TAG.search(s.get("trackName", ""))
                and s.get("trackTimeMillis", 0) >= 60000
            ]
            if not cands:
                continue
            v1 = statistics.median(s["trackTimeMillis"] for s in cands) / t["trackTimeMillis"]
            if not 0.5 < v1 < 2:
                continue
            keep, drop = v2_pair(t, cands)
            row = {"kind": kind_of(t["trackName"]), "artist": t["artistName"], "edited_title": t["trackName"],
                   "itunes_id": t["trackId"], "edited_s": round(t["trackTimeMillis"] / 1000, 1),
                   "alpha_v1": round(v1, 4), "originals_v1": len(cands), "alpha": "", "drop": drop,
                   "originals": len(keep), "original_id": "", "original_title": "", "original_artist": "",
                   "original_s": "", "original_preview": "", "edited_preview": t.get("previewUrl", "")}
            if keep:
                med = statistics.median(s["trackTimeMillis"] for s in keep)
                o = min(keep, key=lambda s: abs(s["trackTimeMillis"] - med))
                row.update(alpha=round(med / t["trackTimeMillis"], 4), original_id=o["trackId"],
                           original_title=o["trackName"], original_artist=o.get("artistName", ""),
                           original_s=round(med / 1000, 1), original_preview=o.get("previewUrl", ""))
            rows.append(row)
    out = Path(__file__).with_name("speed_ratios_v2.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} paired by v1, {sum(not r['drop'] for r in rows)} kept by v2 -> {out}")
    for reason, n in Counter(r["drop"].split(":")[0] for r in rows if r["drop"]).most_common():
        print(f"  dropped, {reason}: {n}")
    figures("v1 rule", [{**r, "alpha": r["alpha_v1"]} for r in rows])
    figures("v2 rule", [r for r in rows if not r["drop"]])


if __name__ == "__main__":
    main()
