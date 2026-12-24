"""A dress rehearsal of the day in the shop: the commands of tonewitness/pilot/README.md in their order, with three of the simulated shops of F37 in place of the microphone.
It checks the kit and says nothing new about the program, which has heard these shops before.     python3 tests/pilot_rehearsal.py       takes as long as the shops, 29 minutes
python3 tests/pilot_rehearsal.py 4     only four minutes of one shop, without `check`: do the steps fit together?"""
import csv, json, os, shutil, subprocess, sys, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
DIR, SHOPS, P = Path("data/pilot_rehearsal"), (3, 4, 5), [sys.executable, "-W", "ignore", "tonewitness"]
heard = lambda level: "clear" if level >= -5 else "faint" if level >= -15 else "no"           # what a person would have written: half of the sentences are understood at -3 to -5 dB
run = lambda *c: subprocess.run([*map(str, c)], capture_output=True, text=True)
if __name__ == "__main__":
    short = 60 * float(sys.argv[1]) if sys.argv[1:] else None; SHOPS = SHOPS[:1] if short else SHOPS
    shutil.rmtree(DIR, ignore_errors=True); DIR.mkdir(); rng = np.random.default_rng(38); S = []
    for k in SHOPS:
        spots = DIR / f"spots{k}"; shutil.copytree("data/f37/titles_test", spots, copy_function=os.link); (spots / "plays.jsonl").unlink(missing_ok=True); T = json.loads(Path(f"data/f37/test_{k}.json").read_text())
        if short: T["plays"], T["seconds"] = [p for p in T["plays"] if p["start"] < short - 10], short
        loud = next(p for p in T["plays"] if p["level"] >= 5 and p["end"] - p["start"] > 20); wav = f"/dev/shm/try{k}.wav"          # step 5: ten seconds while a spot plays, and what the clocks say
        run("ffmpeg", "-v", "error", "-y", "-ss", loud["start"] + 5, "-t", 10, "-i", f"data/f37/test_{k}.flac", wav); r = run(*P, "-c", spots, "clock", wav); os.remove(wav); print("shop", k, "| clock:", r.stdout.strip().replace("\n", " ")[:200], r.stderr.strip()[-200:], "| in truth", T["ppm"], flush=True); S.append((k, spots, T, r.stdout))
    if not short: r = run(*P, "-c", S[0][1], "check", "--every", 5); print("check:", r.stdout.strip()[-600:], r.stderr.strip()[-200:], flush=True)          # step 3
    runs = []
    for k, spots, T, said in S:
        source = f"data/f37/test_{k}.flac"
        if short: run("ffmpeg", "-v", "error", "-y", "-i", source, "-t", short, DIR / "piece.flac"); source = DIR / "piece.flac"
        n = json.loads(said).get("clock", 0) if said.strip().startswith("{") else 0; more = ["--clock", n] if abs(n) > 20 else []
        q = subprocess.Popen([*map(str, [*P, "-c", spots, *more, "serve", "--port", 8430 + k, "--listen", source])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); line = q.stdout.readline().strip(); runs.append((k, spots, T, q, datetime.now())); print(more, line, flush=True)          # step 6
    time.sleep(max(T["seconds"] for *_, T, _, _ in runs) + (15 if short else 60)); rows, log = [], []
    for j, (k, spots, T, q, t0) in enumerate(runs):
        q.terminate(); print("shop", k, "said:", q.stdout.read().strip()[-300:] or "nothing more", flush=True); late = timedelta(hours=j)          # as if the three were visited one after another
        for p in T["plays"]: rows.append(dict(title=p["title"], start=f"{t0 + late + timedelta(seconds=p['start'] + rng.uniform(-2, 2)):%H:%M:%S}", heard=heard(p["level"])))          # step 7, by a watch that is read to two seconds
        for l in (spots / "plays.jsonl").read_text().splitlines(): e = json.loads(l); log.append(dict(e, **{w: (datetime.fromisoformat(e[w]) + late).isoformat() for w in ("start", "end")}))
    with open(DIR / "sheet.csv", "w", newline="") as f: w = csv.DictWriter(f, ("title", "start", "heard")); w.writeheader(); w.writerows(rows)
    (DIR / "plays.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log)); r = run(sys.executable, "tonewitness/pilot/compare.py", DIR / "sheet.csv", DIR / "plays.jsonl"); print(r.stdout, r.stderr[-300:]); Path("results/pilot/pilot_rehearsal.txt").write_text(r.stdout)          # step 9
