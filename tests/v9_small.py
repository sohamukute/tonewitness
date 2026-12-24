"""F21: may the songs be stored small? The judge needs their sound: 230 MB an hour as 16-bit numbers. Here every song goes through Opus and back first, keys and judge see only what is left.
usage: python3 tests/v9_small.py make KBIT          data/v9_opusKBIT: the songs, coded and decoded, and their keys
       python3 tests/v9_small.py ask KBIT SET N     N recordings of 10 s against that collection
       python3 tests/v9_small.py show KBIT SET      next to the answers with the full sound"""
import json, subprocess, sys, time
import numpy as np
sys.path[:0] = ["versions", "tests"]
import v9_bench as B, v9, sdrr
from sdrr8 import stored

def coded(y, kbit):
    """One song through Opus: bytes needed, and the sound that comes back, as long as before."""
    run = lambda *a, input: subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", *a], input=input, stdout=subprocess.PIPE, check=True).stdout; raw = ("-f", "s16le", "-ar", str(v9.SR), "-ac", "1")
    small = run(*raw, "-i", "-", "-c:a", "libopus", "-b:a", f"{kbit}k", "-f", "ogg", "-", input=y.tobytes()); z = np.frombuffer(run("-i", "-", *raw, "-", input=small), np.int16)
    return len(small), np.pad(z[:len(y)], (0, max(0, len(y) - len(z))))

if __name__ == "__main__":
    what, kbit, a = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; new = B.DIR.with_name(f"v9_opus{kbit}")
    if what == "make":
        new.mkdir(exist_ok=True); songs, sound, size, t = json.loads((B.DIR / "songs.json").read_text()), np.memmap(B.DIR / "songs.i16", np.int16, "r"), 0, time.time()
        with open(new / "songs.i16", "wb") as f:
            for _, p, q in songs: n, z = coded(np.asarray(sound[p:q]), kbit); size += n; f.write(z.tobytes())
        (new / "songs.json").write_text(json.dumps(songs)); v9.Collection.index(new); print(f"{size / 1e6 / (songs[-1][2] / v9.SR / 3600):.1f} MB an hour, {time.time() - t:.0f} s")
    elif what == "ask":
        full = B.rows; B.DIR, B.rows = new, lambda kind, which, s: full(f"{kind}_opus{kbit}", which, s); B.ask("ask", a[0], 10.0, int(a[1])); B.scan("ask", a[0], 10.0)
    else:
        C = v9.Collection(new); both = [{n: v9.merge(d["found"], stored(B.rows(f"askscan{k}", a[0], 10.0)).get(n, [])) for n, d in stored(B.rows(f"ask{k}", a[0], 10.0)).items()} for k in ("", f"_opus{kbit}")]
        clip = {r["query_id"]: r["reference_id"] for r in sdrr.manifest()}; n = [k for k in both[1] if k in both[0]]; who = [clip[k] for k in n]
        for name, F in zip(("full sound", f"Opus {kbit} kbit/s"), both):
            first, sure = [bool(F[k]) and F[k][0][0] in B.own(clip[k]) for k in n], [bool(F[k]) and F[k][0][1] >= C.bar for k in n]
            print(f"{name}: right song first {np.mean(first):.2%}, named right {np.mean(np.logical_and(first, sure)):.2%} {[f'{b:.2%}' for b in sdrr.bounds(np.logical_and(first, sure), who)]}, named wrong {[(k, F[k][0][0], round(F[k][0][1])) for k, f, s in zip(n, first, sure) if s and not f]}, middle nats {np.median([F[k][0][1] for k in n]):.0f}")
