#!/usr/bin/env python3
"""Fetch iTunes 30 s previews for (original, sped-up) pairs from speed_ratios.csv, for C16.

Set fast (default): sped-up rows with alpha >= 1.05 (below that a resample
moves pitch by under 0.85 semitone and is hard to tell from a stretch). Set
near: sped-up rows under 1.05. Set slow: slowed rows. One per artist, seeded.
Set audit: a fresh sample of kept pairs from speed_ratios_v2.csv, whose rows
already name their original, so it needs no lookups.
Finds each original by the same rule as speed_ratios.py and keeps the one
whose length is closest to the original length used there.
Writes OUT/<trackId>.m4a and the set's listing in results/.
Usage: python3 -I data/fetch_previews.py OUT_DIR PAIRS SEED [fast|near|slow|audit]
"""
import csv
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://itunes.apple.com/"
UA = {"User-Agent": "Python-urllib/3"}
TAG = re.compile(
    r"sped|speed|slow|nightcore|reverb|remix|live|instrumental|acoustic|edit|version|ver\.|mix|8d|karaoke|cover|demo"
    r"|stripped|unplugged|reimagined|a ?cappella|orchestral|piano",  # other recordings of the song
    re.I,
)


def get(path, **params):
    for wait in (3.2, 60):  # iTunes allows about 20 calls a minute; 403 when over
        time.sleep(wait)
        req = urllib.request.Request(API + path + "?" + urllib.parse.urlencode(params), headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r).get("results", [])
        except (urllib.error.URLError, json.JSONDecodeError) as e:
            print(f"  {path} failed ({e}), retrying", flush=True)
    return []


def core(title):
    title = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title).split(" - ")[0]
    return re.sub(r"\W+", " ", title.lower()).strip()


def fetch(url, dest):
    if not url.startswith("https://") or "itunes.apple.com/" not in url and "mzstatic.com/" not in url:
        raise ValueError(f"unexpected preview host: {url}")
    for wait in (0, 5, 20, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read(5 << 20)  # a 30 s preview is about 1 MB
            break
        except OSError as e:  # URLError, or a reset in the middle of the read
            print(f"  download failed ({e}), retrying", flush=True)
    else:
        return 0
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return len(data)


SETS = {  # name: (rows of speed_ratios.csv, listing in results/)
    "fast": (lambda r: r["kind"] == "sped up" and float(r["alpha"]) >= 1.05, "c16_pairs.csv"),
    "near": (lambda r: r["kind"] == "sped up" and float(r["alpha"]) < 1.05, "c16_pairs_near.csv"),
    "slow": (lambda r: r["kind"] == "slowed", "c16_pairs_slow.csv"),
    "audit": (None, "c16_pairs_audit.csv"),
}
COLS = ["artist", "original_id", "original_title", "original_s", "original_preview",
        "edited_id", "edited_title", "edited_s", "edited_preview", "alpha_from_lengths"]


def find_pairs(n, seed, keep, skip=()):
    rows = [r for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "tests/speed_ratios.csv")) if keep(r)]
    random.Random(seed).shuffle(rows)
    by_artist = {}
    for r in rows:
        by_artist.setdefault(r["artist"], r)
    cands = [r for r in by_artist.values() if r["itunes_id"] not in skip]  # same order as the first run
    print(f"{len(rows)} rows, {len(cands)} artists", flush=True)

    edited = {}
    for i in range(0, len(cands), 150):
        for t in get("lookup", id=",".join(r["itunes_id"] for r in cands[i:i + 150])):
            edited[str(t.get("trackId"))] = t
    pairs = []
    for r in cands:
        e = edited.get(r["itunes_id"])
        if not e or not e.get("previewUrl"):
            continue
        songs = [s for s in get("lookup", id=e["artistId"], entity="song", limit=200)
                 if s.get("wrapperType") == "track" and s.get("artistId") == e["artistId"]
                 and core(s.get("trackName", "")) == core(e["trackName"])
                 and not TAG.search(s.get("trackName", "")) and s.get("trackTimeMillis", 0) >= 60000
                 and s.get("previewUrl")]
        if not songs:
            continue
        o = min(songs, key=lambda s: abs(s["trackTimeMillis"] / 1000 - float(r["original_s"])))
        pairs.append((r, e, o))
        print(f"  pair {len(pairs)}: {e['artistName']} | {o['trackName']} -> {e['trackName']}", flush=True)
        if len(pairs) == n:
            break
    return [[e["artistName"], o["trackId"], o["trackName"], round(o["trackTimeMillis"] / 1000, 1), o["previewUrl"],
             e["trackId"], e["trackName"], round(e["trackTimeMillis"] / 1000, 1), e["previewUrl"],
             round(o["trackTimeMillis"] / e["trackTimeMillis"], 4)] for r, e, o in pairs]


def main(out, n, seed, which="fast"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep, name = SETS[which]
    listing = Path(__file__).resolve().parents[1] / "results/c16" / name
    if which == "audit" and not listing.exists():
        rows = [r for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "tests/speed_ratios_v2.csv"))
                if not r["drop"] and r["original_preview"] and r["edited_preview"]]
        random.Random(seed).shuffle(rows)
        one = {}
        for r in rows:
            one.setdefault(r["artist"], r)
        with open(listing, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows([r["artist"], r["original_id"], r["original_title"], r["original_s"], r["original_preview"],
                         r["itunes_id"], r["edited_title"], r["edited_s"], r["edited_preview"], r["alpha"]]
                        for r in list(one.values())[:n])
    have = list(csv.DictReader(open(listing))) if listing.exists() else []  # lookups are slow: keep them
    if len(have) < n:  # find only the missing pairs, after the ones already listed
        more = find_pairs(n - len(have), seed, keep, skip={r["edited_id"] for r in have})
        with open(listing, "a" if have else "w", newline="") as f:
            w = csv.writer(f)
            if not have:
                w.writerow(COLS)
            w.writerows(more)
    total = got = 0
    rows = list(csv.DictReader(open(listing)))
    for r in rows:
        for side in ("original", "edited"):
            dest = out / f"{r[side + '_id']}.m4a"
            if not dest.exists():
                size = fetch(r[side + "_preview"], dest)
                total += size
                time.sleep(2)  # the preview servers reset bursts
            got += dest.exists()
    print(f"{len(rows)} pairs, {got} of {2 * len(rows)} previews on disk, {total / 1e6:.1f} MB downloaded now", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5])
