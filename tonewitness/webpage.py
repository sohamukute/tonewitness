"""Writes a catalogue as a web page that listens by itself: put the folder on any web space (https), no server program needed. The sound is stored as Opus at 24 kbit/s (test F21: as good as the original), with the overlaps about 20 MB an hour."""
import hashlib, json, shutil, subprocess
from pathlib import Path

FILES = "index.html", "worker.js", "core.wasm", "offline.js"
LONG, LAP = 126, 16                                                                   # seconds of a piece, and what two have in common


def export(C, out):
    out, here = Path(out), Path(__file__).resolve().parent / "web"; (out / "pieces").mkdir(parents=True, exist_ok=True); titles, pieces, size = [], [], 0
    for f in FILES: shutil.copyfile(here / f, out / f)
    for m, name in enumerate(C.number):
        facts, y = C.facts[name], C.title(name); titles.append({"name": name, "seconds": facts["seconds"], "subtitles": facts.get("subtitles", "")})
        for s in range(0, max(1, len(y) // 32000 - LAP), LONG - LAP):
            z = y[s * 32000:(s + LONG) * 32000].tobytes(); f = f"pieces/{hashlib.sha256(z).hexdigest()[:16]}.ogg"          # the name says what is in it: a browser never mixes two catalogues
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "s16le", "-ar", "32000", "-ac", "1", "-i", "-", "-c:a", "libopus", "-b:a", "24k", "-application", "audio", "-map_metadata", "-1", str(out / f)], input=z, check=True)
            pieces.append({"title": m, "start": s, "seconds": len(z) / 64000, "file": f}); size += (out / f).stat().st_size
    (out / "catalogue.json").write_text(json.dumps({"titles": titles, "pieces": pieces, "bytes": size})); return size


# for the parts that do not need the engine
if __name__ == "__main__":
    import sys; from engine import Catalogue; print(export(Catalogue(sys.argv[1]), sys.argv[2]), "bytes")
