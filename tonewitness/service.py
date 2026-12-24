"""The web service: the catalogue and its questions over HTTP, a monitor that listens without end, and what it tells others. Only Python's own library.

GET    /api/titles                      the catalogue
PUT    /api/titles/NAME                 body: a sound file                                    takes it in
DELETE /api/titles/NAME
POST   /api/ask[?thorough=1]            body: a sound file                                    {"title", "at", "evidence", "over", "ppm", "step"} or {"title": null}
POST   /api/ask?title=NAME&at=SECOND    the same, as a second opinion: is it this title, about from this second on (another program has proposed it)
POST   /api/log?as=json|csv|labels|cue|srt     body: a long recording                         what played when
GET    /api/plays?as=...                what the monitor has heard so far
GET    /api/now                         what plays now, or null
GET    /api/events                      the same as it happens (server-sent events: start, place, end; "now" is the place at the moment of sending)
GET    /                                this page
If TONEWITNESS_TOKEN is set every /api call needs "Authorization: Bearer TOKEN" (or ?token= for /api/events); without it the service only listens on this computer.
Webhook: every start and end as JSON, signed: X-Tonewitness-Signature: sha256=HMAC(TONEWITNESS_SECRET, body); tried again for a day if nobody answers.
Timecode: Art-Net packets (25 a second) with the place in the title, for lighting desks and players that follow timecode."""
import hashlib, hmac, json, os, queue, signal, socket, struct, sys, threading, time, urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import engine as E

MOST = 512 * 2 ** 20                                                                  # bytes of an upload
FORMS = {"json": "application/json", "csv": "text/csv", "labels": "text/plain", "cue": "text/plain", "srt": "text/plain"}


class Monitor:
    """Listens to a source without end and starts again when it breaks. Plays go to plays.jsonl in the catalogue's folder, a line each, before anybody is told."""
    def __init__(self, C, source, webhook=None, timecode=None):
        self.C, self.source, self.file, self.hears, self.now, self.lock = C, source, C.folder / "plays.jsonl", [], None, threading.Lock()
        self.plays = [json.loads(l) for l in self.file.read_text().splitlines() if l.strip()] if self.file.exists() else []
        if webhook: self.post = queue.Queue(); threading.Thread(target=self.send, args=(webhook,), daemon=True).start()
        else: self.post = None
        self.over, self.ear = False, threading.Thread(target=self.listen, daemon=True)
        if source: self.ear.start()
        if timecode: threading.Thread(target=self.lights, args=(timecode,), daemon=True).start()

    def tell(self, kind, facts):
        when = lambda s: datetime.fromtimestamp(self.zero + s, timezone.utc).isoformat(timespec="milliseconds")
        facts = dict(facts)
        if kind == "place": self.now = dict(facts, clock=self.zero + facts["heard"]); facts["now"] = round(self.now["at"] + time.time() - self.now["clock"], 2)          # the window it was heard in lies 10 s and the computing time back
        if kind == "end": facts = dict(facts, start=when(facts["start"]), end=when(facts["end"])); self.now = None; self.plays.append(facts); self.file.open("a").write(json.dumps(facts, ensure_ascii=False) + "\n")
        if kind == "start": facts["start"] = when(facts["start"])
        if self.post and kind != "place": self.post.put({"event": kind, **facts})
        with self.lock:
            for q in self.hears: q.put((kind, facts))

    def stop(self):
        """The play that still runs is written down before the program ends."""
        self.over = True
        if self.ear.is_alive(): self.ear.join(30)

    def listen(self):
        live = self.source.split(":")[0] == "mic" or "://" in self.source
        while True:
            try:
                for _ in self.C.log(self.clocked(E.stream(self.source, .5, live=not live)), tell=self.tell): pass
                if not live: return                                                   # a file has an end
            except Exception as e: print("monitor:", e, flush=True)
            if self.over: return
            self.now = None; time.sleep(5)

    def clocked(self, blocks):
        """The time of day of the recording's first sample: the least delay counts, and it may drift by 200 millionths, as sound cards do."""
        n, self.zero = 0, 1e18
        told = False
        for b in blocks:
            if self.over: return
            n += len(b) / E.SR; self.zero = min(self.zero + 2e-4 * len(b) / E.SR, time.time() - n); late = time.time() - n - self.zero
            if late > 60 and not told: told = True; print(f"monitor: {late:.0f} s behind the sound. This computer is too slow for so many titles; run it with fewer.", flush=True)
            yield b

    def send(self, address):
        secret = os.environ.get("TONEWITNESS_SECRET", "").encode()
        while True:
            body = json.dumps(self.post.get(), ensure_ascii=False).encode(); head = {"Content-Type": "application/json", "User-Agent": "tonewitness"} | ({"X-Tonewitness-Signature": "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()} if secret else {}); t0, rest = time.time(), 1
            while time.time() - t0 < 86400:
                try: urllib.request.urlopen(urllib.request.Request(address, body, head), timeout=10).close(); break
                except Exception: time.sleep(rest); rest = min(300, rest * 2)

    def lights(self, host):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1); host, _, port = host.partition(":")
        while True:
            if n := self.now:
                f = round((n["at"] + time.time() - n["clock"]) * 25)
                if f >= 0: s.sendto(b"Art-Net\0" + struct.pack("<H", 0x9700) + bytes([0, 14, 0, 0, f % 25, f // 25 % 60, f // 1500 % 60, f // 90000 % 24, 1]), (host, int(port or 6454)))          # type 1: 25 frames a second
            time.sleep(max(.001, .04 - time.time() % .04))


class Answer(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", "Tonewitness", ""
    timeout = 60

    def log_message(self, *a): pass
    def say(self, code, body, kind="application/json", more=()):
        body = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        self.send_response(code); [self.send_header(*h) for h in (("Content-Type", kind + ("; charset=utf-8" if kind.startswith(("text", "application/json")) else "")), ("Content-Length", str(len(body))), ("X-Content-Type-Options", "nosniff"), *more)]; self.end_headers(); self.wfile.write(body)
    def body(self):
        n = self.headers.get("Content-Length", "")
        if not n.isdigit(): raise ValueError("Content-Length is missing")
        if int(n) > MOST: self.close_connection = True; raise OverflowError
        return self.rfile.read(int(n))

    def do(self):
        u = urlsplit(self.path); q, path, C, M = {k: v[0] for k, v in parse_qs(u.query).items()}, u.path, self.server.C, self.server.M
        try:
            if path.startswith("/api/") and self.server.token and not hmac.compare_digest((self.headers.get("Authorization", "")[7:] or q.get("token", "")).encode(), self.server.token.encode()): self.close_connection = True; return self.say(401, {"error": "a token is needed"})
            what = self.command, path
            if what == ("GET", "/"): return self.say(200, (Path(__file__).parent / "web/desk.html").read_bytes(), "text/html")
            if what == ("GET", "/api/titles"): return self.say(200, {"titles": [{"name": n, **{k: v for k, v in f.items() if k != "subtitles"}} for n, f in C.facts.items()], "hours": round(C.hours, 3), "limit": round(C.limit, 1)})
            if path.startswith("/api/titles/") and self.command in ("PUT", "DELETE"):
                name = unquote(path[12:]).strip()
                if not name or len(name) > 300 or not name.isprintable(): return self.say(400, {"error": "a name of 1 to 300 printable characters is needed"})
                if self.command == "DELETE":
                    if name not in C.facts: return self.say(404, {"error": "no such title"})
                    C.change(remove=[name]); return self.say(200, {"titles": len(C.facts)})
                y = E.decode(self.body(), 6 * 3600); C.change([(name, y, {})]); return self.say(201, {"name": name, **C.facts[name]})
            if what == ("POST", "/api/ask"):
                b, t, name = self.body(), time.time(), q.get("title"); at = float(q.get("at", "nan")) if name is not None else 0.0
                if name is not None and name not in C.facts: return self.say(404, {"error": "no such title"})
                if not abs(at) < 1e6: return self.say(400, {"error": "at=SECOND is needed"})
                r = self.server.few(lambda: C.ask(E.decode(b, E.WINDOW), True if q.get("thorough") else None) if name is None else C.confirm(E.decode(b, E.WINDOW), name, at)); return self.say(200, {**(r or {"title": None}), "ms": round(1000 * (time.time() - t))})
            if what == ("POST", "/api/log"): b, form = self.body(), q.get("as", "json"); return self.say(400, {"error": "as=json, csv, labels, cue or srt"}) if form not in FORMS else self.say(200, E.written(self.server.few(lambda: list(C.log([E.decode(b, 24 * 3600)]))), form), FORMS[form])
            if what == ("GET", "/api/plays"): return self.say(200, M.plays) if q.get("as", "json") == "json" else self.say(400, {"error": "json here; csv and the others are for /api/log"})
            if what == ("GET", "/api/now"): n = M.now; return self.say(200, n and {"title": n["title"], "at": round(n["at"] + time.time() - n["clock"], 2), "evidence": n["evidence"]})
            if what == ("GET", "/api/events"): return self.events(M)
            self.say(404, {"error": "no such address"})
        except E.NoSound as e: self.say(422, {"error": str(e)})
        except OverflowError: self.say(413, {"error": f"at most {MOST >> 20} MB"})
        except ValueError as e: self.say(400, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError): self.close_connection = True
    do_GET = do_POST = do_PUT = do_DELETE = do

    def events(self, M):
        q = queue.Queue(1000)
        with M.lock: M.hears.append(q)
        try:
            self.close_connection = True; self.send_response(200); [self.send_header(*h) for h in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-store"))]; self.end_headers()
            while True:
                try: kind, facts = q.get(timeout=15); self.wfile.write(f"event: {kind}\ndata: {json.dumps(facts, ensure_ascii=False)}\n\n".encode())
                except queue.Empty: self.wfile.write(b": still here\n\n")
                self.wfile.flush()
        except OSError: pass
        finally:
            with M.lock: M.hears.remove(q)


class Server(ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 64
    def __init__(self, C, host, port, monitor):
        self.C, self.M, self.token, self.room = C, monitor, os.environ.get("TONEWITNESS_TOKEN", ""), threading.Semaphore(max(1, E.CORES // 2)); super().__init__((host, port), Answer)
    def handle_error(self, request, address):                                            # a caller who hangs up is no fault of the service
        if not isinstance(sys.exc_info()[1], ConnectionError): super().handle_error(request, address)
    def few(self, job):
        """Only so many questions at once: the others wait their turn instead of filling the memory."""
        with self.room: return job()


def run(C, host, port, source=None, webhook=None, timecode=None):
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("TONEWITNESS_TOKEN"): raise SystemExit("tonewitness: set TONEWITNESS_TOKEN first; without it the service only listens on 127.0.0.1")
    M = Monitor(C, source, webhook, timecode); s = Server(C, host, port, M); signal.signal(signal.SIGTERM, signal.default_int_handler); print(f"Tonewitness: {len(C.facts)} titles, http://{host}:{s.server_port}/" + (f", listening to {source}" if source else ""), flush=True)
    try: s.serve_forever()
    except KeyboardInterrupt: M.stop()
