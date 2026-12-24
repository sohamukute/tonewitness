"""After F30 (d), a look and no test: with the right song taken out, two pieces of 10 s got another name. Did that song still sound? For both: which song comes before in the recording, how long it is, where the pieces before it were found, and so where in it the piece at the border should lie if it still plays. usage: python3 tests/f30_hidden.py writes results/f30/f30_hidden.json"""
import json, sys
from pathlib import Path
sys.path[:0] = ["versions", "tests"]
import fresh, v10_new as N
from scipy.io import wavfile

A, out = N.answers("athens"), []
for key, d in N.answers("athens_hide").items():
    for name, nats, at, drift in [f for f in d["found"] if f[1] >= d.get("bar", 28.2)]:
        level, s, m, j = key; r, x = wavfile.read(N.ATHENS / f"recordings__true_songs__{N.PLAYED[m - 1]}.wav", mmap=True); long = len(x) / r
        before = sorted((k[3], f[0]) for k, q in A.items() if k[:3] == (level, s, m - 1) for f in [q["found"]] if f and f[0][0] == "athens " + N.PLAYED[m - 1])
        line = [round(f[2] - 10 * n, 2) for n, f in before][-5:]                       # place in the song less place in its stretch of the recording: the same number for all pieces if the song simply plays on
        full = [f[:3] for f in A.get(key, {"found": []})["found"][:3]]
        out.append(dict(key=key, taken_out="athens " + N.PLAYED[m], named=name, nats=nats, at=at, song_before=N.PLAYED[m - 1], its_length=long, places_less_time_before=line, stretch=10 * len([k for k in A if k[:3] == (level, s, m - 1)]), with_the_song_in=full))
        print(json.dumps(out[-1], indent=1, default=str))
json.dump(out, open("results/f30/f30_hidden.json", "w"), indent=1, default=str)
