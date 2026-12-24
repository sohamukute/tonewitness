"""Tools for an assistant (Model Context Protocol over standard input and output, one JSON message a line). The assistant starts it with:
    python3 /path/to/tonewitness -c /path/to/catalogue mcp"""
import json, sys
import engine as E

FILE = {"type": "string", "description": "path of a sound or video file on this computer"}
TOOLS = [
    ("identify", "Which title of the user's own catalogue is in a recording, and at which second of the title it begins. Null when no title is sure enough; that is an answer, not an error.", {"file": FILE}, lambda C, a: C.ask(E.decode(a["file"], E.WINDOW)) or {"title": None}),
    ("play_log", "What played from when to when in a long recording: a list of titles with start and end in seconds. level: dB of the title over everything else (in shops it reads at most about 5; below about -5 few people understand the words). also: other titles that explain the play as well, such as another version of the same spot.", {"file": FILE}, lambda C, a: list(C.log(E.stream(a["file"])))),
    ("line_up", "At which second of a master recording a take begins, right to a fraction of a millisecond, and by how many millionths it must be stretched to fit (ppm).", {"master": FILE, "take": FILE}, lambda C, a: E.line_up(E.decode(a["master"]), [E.decode(a["take"])])[0] or {"at": None}),
    ("changed_speed", "Is a recording one of the titles played faster or slower? Title and exact speed, or null.", {"file": FILE}, lambda C, a: C.changed(E.decode(a["file"], E.WINDOW)) or {"title": None}),
    ("list_titles", "The titles of the catalogue with their length in seconds.", {}, lambda C, a: {n: f["seconds"] for n, f in C.facts.items()}),
    ("add_title", "Take a sound file into the catalogue under a name. An existing title of that name is replaced.", {"file": FILE, "name": {"type": "string"}}, lambda C, a: C.change([(a["name"], E.decode(a["file"]), {})]) or {"titles": len(C.facts)})]


def reply(C, m):
    if m.get("method") == "initialize": return {"protocolVersion": m.get("params", {}).get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "tonewitness", "version": "1.0"}}
    if m.get("method") == "ping": return {}
    if m.get("method") == "tools/list": return {"tools": [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": p, "required": list(p)}} for n, d, p, _ in TOOLS]}
    if m.get("method") == "tools/call":
        t, a = next((t for t in TOOLS if t[0] == m["params"].get("name")), None), m["params"].get("arguments") or {}
        if not t: raise KeyError(m["params"].get("name"))
        try:
            if missing := [k for k in t[2] if not isinstance(a.get(k), str) or not a[k]]: raise ValueError("needed: " + ", ".join(missing))
            return {"content": [{"type": "text", "text": json.dumps(t[3](C, a), ensure_ascii=False)}]}
        except (E.NoSound, ValueError, OSError) as e: return {"content": [{"type": "text", "text": str(e)}], "isError": True}
    raise LookupError(m.get("method"))


def run(C):
    out, sys.stdout = sys.stdout, sys.stderr                                          # nothing else may write between the messages
    for line in sys.stdin:
        if not line.strip(): continue
        m = None
        try:
            m = json.loads(line)
            if not isinstance(m, dict) or "id" not in m: continue                     # a notice wants no answer
            r = {"result": reply(C, m)}
        except json.JSONDecodeError: r = {"error": {"code": -32700, "message": "not JSON"}}
        except LookupError as e: r = {"error": {"code": -32602 if isinstance(e, KeyError) else -32601, "message": f"unknown: {e}"}}
        except Exception as e: r = {"error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
        print(json.dumps({"jsonrpc": "2.0", "id": m.get("id") if isinstance(m, dict) else None, **r}, ensure_ascii=False), file=out, flush=True)
