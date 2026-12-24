"""Tonewitness: knows your own titles in any recording, says where in the title it is, and keeps silent when it is not sure.

python3 tonewitness [-c FOLDER] [--clock N] COMMAND ...      FOLDER holds the catalogue (default: $TONEWITNESS_CATALOGUE or ./catalogue)
  add FILE... [--name NAME] [--subtitles FILE]    take titles into the catalogue (any format ffmpeg reads)
  titles | remove NAME...                         list them, take some out
  check [--every SECONDS]                         which of your titles could be mixed up with each other
  ask FILE [--thorough]                           which title is it, and where in it
  ask FILE --title NAME --at SECOND               a second opinion: is it this title, about from this second on
  log SOURCE [--as csv|json|labels|cue|srt]       what played when: a file, a stream's address, or mic
  sync MASTER TAKE...                             where in the master each take begins, to a fraction of a millisecond
  speed FILE                                      is it one of the titles, played faster or slower
  clock FILE                                      by how many millionths this recorder's clock is off; then give --clock N before ask, log and serve
  web FOLDER                                      write a web page that listens by itself, without any server program
  serve [--host H] [--port P] [--listen SOURCE] [--webhook URL] [--timecode HOST]     web service, live monitor and page
  mcp                                             tools for an assistant (Model Context Protocol), over standard input and output"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E


def main(argv):
    p = argparse.ArgumentParser(prog="python3 tonewitness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, usage=argparse.SUPPRESS); p.add_argument("-c", "--catalogue", default=os.environ.get("TONEWITNESS_CATALOGUE", "catalogue")); p.add_argument("--clock", type=float, default=0.0); s = p.add_subparsers(dest="do", required=True)
    a = s.add_parser("add"); a.add_argument("files", nargs="+"); a.add_argument("--name"); a.add_argument("--subtitles")
    s.add_parser("titles"); s.add_parser("check").add_argument("--every", type=float, default=30.0); s.add_parser("remove").add_argument("names", nargs="+"); a = s.add_parser("ask"); a.add_argument("file"); a.add_argument("--thorough", action="store_true", default=None); a.add_argument("--title"); a.add_argument("--at", type=float)
    a = s.add_parser("log"); a.add_argument("source"); a.add_argument("--as", dest="form", default="csv", choices=("csv", "json", "labels", "cue", "srt")); a.add_argument("--thorough", action="store_true", default=None)
    a = s.add_parser("sync"); a.add_argument("master"); a.add_argument("takes", nargs="+"); s.add_parser("speed").add_argument("file"); s.add_parser("clock").add_argument("file"); s.add_parser("web").add_argument("folder"); s.add_parser("mcp")
    a = s.add_parser("serve"); a.add_argument("--host", default="127.0.0.1"); a.add_argument("--port", type=int, default=8420); a.add_argument("--listen"); a.add_argument("--webhook"); a.add_argument("--timecode")
    o = p.parse_args(argv)
    if o.do == "sync": print(json.dumps(dict(zip(o.takes, E.line_up(E.decode(o.master), [E.decode(t) for t in o.takes]))), indent=1)); return 0
    if not abs(o.clock) <= 2000: p.error("--clock: millionths, at most 2000 to each side")
    C = E.Catalogue(o.catalogue, o.clock)
    if o.do in ("ask", "log", "speed", "clock", "check", "web") and not C.facts: print(f"the catalogue {o.catalogue} is empty: add titles first", file=sys.stderr); return 1
    if o.do == "add":
        if (o.name or o.subtitles) and len(o.files) > 1: p.error("--name and --subtitles go with one file")
        more = {"subtitles": Path(o.subtitles).read_text(encoding="utf-8-sig")} if o.subtitles else {}; C.change([(o.name or Path(f).stem, lambda f=f: E.decode(f), more) for f in o.files]); print(f"{len(C.facts)} titles, {C.hours:.2f} hours, limit {C.limit:.1f} nats")
    elif o.do == "titles": print("\n".join(f"{v['seconds']:9.1f} s  {n}" for n, v in C.facts.items()) or "empty")
    elif o.do == "remove":
        if gone := [n for n in o.names if n not in C.facts]: print("not in the catalogue:", ", ".join(gone), file=sys.stderr); return 1
        C.change(remove=o.names); print(f"{len(C.facts)} titles left")
    elif o.do == "check": r = C.alike(max(1.0, o.every)) if C.C else []; print("\n".join(json.dumps(p, ensure_ascii=False) for p in r) or "no two titles came over the limit")
    elif o.do == "ask":
        if (o.title is None) != (o.at is None): p.error("--title and --at go together")
        if o.title is not None and o.title not in C.facts: print("not in the catalogue:", o.title, file=sys.stderr); return 1
        x = E.decode(o.file, E.WINDOW); r = C.ask(x, o.thorough) if o.title is None else C.confirm(x, o.title, o.at); print(json.dumps(r) if r else "no title is sure enough"); return 0 if r else 3
    elif o.do == "speed": r = C.changed(E.decode(o.file, E.WINDOW)); print(json.dumps(r) if r else "no title is sure enough"); return 0 if r else 3
    elif o.do == "clock": r = C.measure(E.decode(o.file, E.WINDOW)); print(json.dumps(r) if r else "no title is sure enough: take a recording in which one is clear"); return 0 if r else 3
    elif o.do == "log": print(E.written(list(C.log(E.stream(o.source), o.thorough)), o.form, Path(o.source).name), end="")
    elif o.do == "web": import webpage; print(f"{webpage.export(C, o.folder) / 1e6:.1f} MB of sound in {o.folder}; it needs https, or http://localhost for a try")
    elif o.do == "mcp": import assistant; assistant.run(C)
    elif o.do == "serve": import service; service.run(C, o.host, o.port, o.listen, o.webhook, o.timecode)
    return 0


if __name__ == "__main__":
    try: sys.exit(main(sys.argv[1:]))
    except E.NoSound as e: sys.exit(f"tonewitness: {e}")
    except (FileNotFoundError, UnicodeDecodeError) as e: sys.exit(f"tonewitness: {e}")
    except KeyboardInterrupt: sys.exit(130)
