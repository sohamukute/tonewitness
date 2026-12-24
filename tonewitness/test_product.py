"""Breaks the product where a customer or an attacker would: python3 tonewitness/test_product.py. Everything runs on made-up sound (demo.py), on this computer only. Five parts side by side."""
import http.client, json, os, socket, struct, subprocess, sys, tempfile, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); os.environ.update(TONEWITNESS_TOKEN="a token for this test", TONEWITNESS_SECRET="a secret for this test")
import engine as E, demo, service, assistant, webpage
import numpy as np
from scipy.io import wavfile
SR, done = E.SR, []

def check(name, ok, note=""): done.append(ok); print(("ok    " if ok else "WRONG ") + name + (f"   {note}" if note else ""), flush=True)
def wav(x): f = tempfile.NamedTemporaryFile(suffix=".wav"); wavfile.write(f.name, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16)); return Path(f.name).read_bytes()
def heard(y, a, d, noise, rng): x = y[int(a * SR):int((a + d) * SR)]; h = rng.normal(size=6400) * np.exp(-np.arange(6400) / 1500); h[0] = 30; x = np.convolve(x, h)[:len(x)]; return (x / x.std() + noise * rng.normal(size=len(x))) * .1

def main(part):
    rng = np.random.default_rng(8); d = tempfile.TemporaryDirectory(); T = {f"title {i}": demo.music(60 + 15 * i, 300 + i) * .7 for i in range(4)}; T['=1+1 "quoted", ../../etc/passwd <b>'] = demo.music(70, 310) * .7; odd = list(T)[4]
    C = E.Catalogue(d.name + "/c"); check("an empty catalogue answers nothing", C.ask(T["title 0"]) is None and list(C.log([T["title 0"]])) == [])
    C.change([(n, y, {"subtitles": "WEBVTT\n\n00:01.000 --> 00:02.000\nHello"} if n == "title 1" else {}) for n, y in T.items()])
    y = T["title 2"]; x = np.r_[np.zeros(9 * SR), heard(T["title 0"], 0, 60, .5, rng), rng.normal(size=12 * SR) * .1, heard(y, 30, 40, .5, rng), heard(T["title 3"], 10, 25, .5, rng)].astype(np.float32)
    globals()[part](C, T, x, y, odd, d, rng); return done.count(False)

def engine(C, T, x, y, odd, d, rng):
    log = x; again = E.Catalogue(d.name + "/c"); check("the catalogue is the same after a restart", again.facts == C.facts and (again.C.at == C.C.at).all())
    r = C.ask(np.r_[np.zeros(3 * SR), heard(T["title 1"], 0, 7, .3, rng)] + 1e-3 * rng.normal(size=10 * SR)); check("a question that begins 3 s before the title", bool(r) and r["title"] == "title 1" and abs(r["at"] + 3) < .02, str(r and (r["at"], r["evidence"])))
    for n, z in T.items(): r = C.ask(heard(z, 21.5, 10, .7, rng)); check(f"named: {n[:24]}", bool(r) and r["title"] == n and abs(r["at"] - 21.5) < .02, str(r and (r["at"], r["evidence"])))
    z = heard(y, 21.5, 4, .5, rng); q = [C.confirm(z, n, a) for n, a in (("title 2", 21.3), ("title 1", 21.3), ("title 2", 50.0))]; check("a second opinion: yes for the right title and place only, with a limit of 14.4 nats", bool(q[0]) and abs(q[0]["at"] - 21.5) < .02 and abs(q[0]["evidence"] - q[0]["over"] - 14.4) < .11 and q[1] is None and q[2] is None, str(q[0]))
    x = demo.music(30, 999); check("a title that is not in it is not named", C.ask(x[5 * SR:15 * SR]) is None)
    for name, x in (("silence", np.zeros(10 * SR)), ("one click", np.eye(1, 10 * SR, 5000)[0]), ("a constant", np.ones(10 * SR)), ("a steady tone", np.sin(np.arange(10 * SR) * .2)), ("noise", rng.normal(size=10 * SR)), ("a tenth of a second", rng.normal(size=3200)), ("nothing", np.zeros(0)), ("not a number", np.full(10 * SR, np.nan))): check("not named: " + name, C.ask(np.nan_to_num(x)) is None)
    x = log; L = list(C.log(np.array_split(x, 77))); want = [("title 0", 9, 69), ("title 2", 81, 121), ("title 3", 121, 146)]
    check("a play log: titles", [p["title"] for p in L] == [w[0] for w in want], str([(p["title"], p["start"], p["end"], p["begins_at"]) for p in L])); check("a play log: times within 0.5 s", len(L) == 3 and all(abs(p["start"] - a) < .5 and abs(p["end"] - z) < .5 for p, (_, a, z) in zip(L, want)))
    csv = E.written([dict(L[0], title=odd)], "csv"); check("a title cannot become a formula in a spreadsheet", "\n'=1+1" in csv.replace('"', "").replace("\r", ""), ""); check("the other forms", all(E.written(L, f) for f in ("json", "labels", "cue", "srt")) and E.written(L, "labels").count("\t") == 6)
    f = np.interp(np.arange(20 * SR) * (1 + 35e-6) + 12.345 * SR, np.arange(len(y)), y); a = E.line_up(y, [heard(y, 12.345, 20, 1, rng), rng.normal(size=20 * SR), heard(f, 0, 20, 1, rng)]); check("a take is lined up to 0.1 ms, a foreign one is not", bool(a[0]) and abs(a[0]["at"] - 12.345) < 1e-4 and a[1] is None, str(a[0])); check("the clock of a take", bool(a[2]) and abs(a[2]["at"] - 12.345) < 5e-4 and abs(a[2]["ppm"] - 35) < 5, str(a[2]))
    v = 1.0594; z = np.interp(np.arange(10 * SR) * v + 15 * SR, np.arange(len(y)), y); r = C.changed(z); check("a semitone faster: title and speed", bool(r) and r["title"] == "title 2" and abs(r["speed"] - v) < 1e-3, str(r))


def service_(C, T, x, y, odd, d, rng):
    got, sent, visits = [], [], []; live = wav(np.r_[heard(T["title 1"], 20, 32, .4, rng), np.zeros(4 * SR)])
    class Hook(BaseHTTPRequestHandler):
        def do_GET(self):                                                         # a radio station: each piece leaves when it would be on air, and only once
            visits.append(self.path); self.send_response(404 if sent else 200); self.send_header("Content-Type", "audio/wav"); self.end_headers()
            if not sent:
                sent.append(time.time())
                for i in range(0, len(live), SR // 5): self.wfile.write(live[i:i + SR // 5]); time.sleep(max(0, sent[0] + (i + SR // 5) / 2 / SR - time.time()))
        def do_POST(self):
            b = self.rfile.read(int(self.headers["Content-Length"])); got.append((self.headers.get("X-Tonewitness-Signature"), b)); self.send_response(500 if len(got) == 1 else 200); self.end_headers()          # the first try fails
        def log_message(self, *a): pass
    hook = ThreadingHTTPServer(("127.0.0.1", 0), Hook); threading.Thread(target=hook.serve_forever, daemon=True).start(); udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); udp.bind(("127.0.0.1", 0)); lights = []
    def listen():
        while True: b = udp.recvfrom(100)[0]; lights.append((time.time(), b))
    threading.Thread(target=listen, daemon=True).start(); began = time.time()
    M = service.Monitor(C, f"http://127.0.0.1:{hook.server_port}/station", f"http://127.0.0.1:{hook.server_port}/", f"127.0.0.1:{udp.getsockname()[1]}"); s = service.Server(C, "127.0.0.1", 0, M); threading.Thread(target=s.serve_forever, daemon=True).start()
    def call(method, path, body=None, token="a token for this test", head=()):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=300); c.request(method, path, body, {**({"Authorization": "Bearer " + token} if token else {}), **dict(head)}); r = c.getresponse(); b = r.read(); return r.status, json.loads(b) if r.headers["Content-Type"].startswith("application/json") else b.decode()
    check("no token, no answer", call("GET", "/api/titles", token="")[0] == 401 and call("GET", "/api/titles", token="wrong")[0] == 401); check("the page itself", "<title>Tonewitness: desk" in call("GET", "/", token="")[1])
    c, r = call("POST", "/api/ask", wav(heard(T["title 3"], 40, 10, .5, rng))); check("a question over HTTP", c == 200 and r["title"] == "title 3" and abs(r["at"] - 40) < .02, str(r)); c, r = call("POST", "/api/ask", wav(rng.normal(size=10 * SR) * .1)); check("an unknown sound over HTTP", c == 200 and r["title"] is None)
    b = wav(heard(T["title 3"], 40, 10, .5, rng)); v = [call("POST", "/api/ask?" + k, b) for k in ("title=title%203&at=40.1", "title=title%201&at=40.1", "title=none&at=1", "title=title%203&at=nan", "title=title%203")]; check("a second opinion over HTTP", v[0][0] == 200 and v[0][1]["title"] == "title 3" and abs(v[0][1]["at"] - 40) < .02 and v[1][1]["title"] is None and [r[0] for r in v[2:]] == [404, 400, 400], str([r[0] for r in v]))
    check("junk instead of sound", call("POST", "/api/ask", rng.bytes(100000))[0] == 422 and call("POST", "/api/ask", b"")[0] == 422); check("no such address, no such title", call("GET", "/api/x")[0] == 404 and call("DELETE", "/api/titles/nobody")[0] == 404 and call("GET", "/../engine.py")[0] == 404)
    secret = Path(d.name, "secret.wav"); secret.write_bytes(wav(T["title 0"][:20 * SR])); trick = [f"#EXTM3U\n#EXT-X-TARGETDURATION:20\n#EXTINF:20,\n{secret}\n#EXT-X-ENDLIST\n", f"ffconcat version 1.0\nfile '{secret}'\n", f"#EXTM3U\n#EXTINF:20,\nhttp://127.0.0.1:{hook.server_port}/x\n#EXT-X-ENDLIST\n"]; check("a playlist cannot make the service open other files or addresses", all(call("POST", "/api/ask", t.encode())[0] == 422 for t in trick) and "/x" not in visits)
    big = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=20); big.putrequest("POST", "/api/ask"); big.putheader("Authorization", "Bearer a token for this test"); big.putheader("Content-Length", str(10 ** 12)); big.endheaders(); check("a terabyte is refused before it is sent", big.getresponse().status == 413)
    name = "%2e%2e%2f%2e%2e%2fevil%3Cscript%3E"; c, r = call("PUT", "/api/titles/" + name, wav(T["title 0"][:30 * SR])); check("a name with ../ is only a name", c == 201 and r["name"] == "../../evil<script>" and not Path(d.name).parent.joinpath("evil<script>").exists() and sorted(p.name for p in C.folder.iterdir() if p.is_file()) in (["facts.json", "keys.npz", "songs.i16", "songs.json"], ["facts.json", "keys.npz", "plays.jsonl", "songs.i16", "songs.json"])); check("and can be taken out", call("DELETE", "/api/titles/" + name)[0] == 200 and "../../evil<script>" not in C.facts); check("a name with a line break is refused", call("PUT", "/api/titles/a%0Ab", b"x")[0] == 400)
    out = []; threads = [threading.Thread(target=lambda i=i: out.append(call("POST", "/api/ask", wav(heard(T[f"title {i % 4}"], 15, 10, .5, np.random.default_rng(i))))[1]["title"] == f"title {i % 4}")) for i in range(12)]; [t.start() for t in threads]; [t.join() for t in threads]; check("twelve callers at once", out.count(True) == 12, f"{out.count(True)} of 12")
    c, r = call("POST", "/api/log?as=csv", wav(x[:75 * SR])); check("a play log over HTTP as CSV", c == 200 and "title 0" in r and r.count("\n") == 2)

    # ---- monitor, webhook, timecode
    while not M.plays and time.time() - began < 300: time.sleep(.5)
    time.sleep(3); check("the monitor's play", len(M.plays) == 1 and M.plays[0]["title"] == "title 1" and abs(M.plays[0]["seconds"] - 32) < 3, str(M.plays)); check("the play is on disk", [json.loads(l) for l in M.file.read_text().splitlines()] == M.plays)
    place = lambda b: b[17] * 3600 + b[16] * 60 + b[15] + b[14] / 25; true = [M.plays[0]["begins_at"] + t - datetime.fromisoformat(M.plays[0]["start"]).timestamp() for t, _ in lights]; off = [place(b) - q for (_, b), q in zip(lights, true)]; late = [20 + t - sent[0] - place(b) for t, b in lights]
    check("Art-Net timecode: 25 packets a second, right by the log and by the station's clock", len(lights) > 100 and all(b[:8] == b"Art-Net\0" and struct.unpack("<H", b[8:10])[0] == 0x9700 and len(b) == 19 and b[18] == 1 for _, b in lights) and np.median(np.abs(off)) < .1 and np.max(np.abs(off)) < .5 and -.1 < np.median(late) < .5, f"{len(lights)} packets, off by the log {np.median(off):+.3f} s in the middle, {np.max(np.abs(off)):.3f} at most, behind the station {np.median(late):+.3f} s")
    import hashlib, hmac; check("webhook: signed, and tried again after a failure", [json.loads(b)["event"] for _, b in got] == ["start", "start", "end"] and all(q == "sha256=" + hmac.new(b"a secret for this test", b, hashlib.sha256).hexdigest() for q, b in got), str([json.loads(b)["event"] for _, b in got])); s.shutdown()


def others(C, T, x, y, odd, d, rng):
    p = subprocess.Popen([sys.executable, "-W", "ignore", str(HERE), "-c", d.name + "/c", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); Path(d.name, "q.wav").write_bytes(wav(heard(T["title 2"], 33, 10, .5, rng))); say = lambda m: (p.stdin.write((m if isinstance(m, str) else json.dumps({"jsonrpc": "2.0", **m})) + "\n"), p.stdin.flush()); answer = lambda: json.loads(p.stdout.readline())
    say({"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}); say({"method": "notifications/initialized"}); say({"id": 2, "method": "tools/list"}); a1, a2 = answer(), answer(); check("assistant: greeting and tools", a1["result"]["serverInfo"]["name"] == "tonewitness" and a2["id"] == 2 and len(a2["result"]["tools"]) == 6)
    say({"id": 3, "method": "tools/call", "params": {"name": "identify", "arguments": {"file": d.name + "/q.wav"}}}); r = json.loads(answer()["result"]["content"][0]["text"]); check("assistant: a title", r["title"] == "title 2" and abs(r["at"] - 33) < .02); say("{broken"); say({"id": 4, "method": "tools/call", "params": {"name": "identify", "arguments": {"file": "/nowhere"}}}); say({"id": 5, "method": "tools/call", "params": {"name": "rm"}}); say({"id": 6, "method": "nothing"}); a = [answer() for _ in range(4)]; check("assistant: broken input does not stop it", a[0]["error"]["code"] == -32700 and a[1]["result"]["isError"] and a[2]["error"]["code"] == -32602 and a[3]["error"]["code"] == -32601); p.stdin.close(); check("assistant: ends with its input", p.wait(20) == 0)
    n = webpage.export(C, d.name + "/site"); J = json.loads(Path(d.name, "site/catalogue.json").read_text()); check("the page's catalogue", len(J["titles"]) == 5 and all(Path(d.name, "site", q["file"]).exists() for q in J["pieces"]) and J["titles"][1]["subtitles"].startswith("WEBVTT"), f"{n / 1e6:.1f} MB")
    Path(d.name, "s.wav").write_bytes(wav(np.r_[np.zeros(3 * SR), heard(T["title 2"], 10, 40, .5, rng)])); f = Path(d.name, "c/plays.jsonl"); q = subprocess.Popen([sys.executable, "-W", "ignore", str(HERE), "-c", d.name + "/c", "serve", "--port", "0", "--listen", d.name + "/s.wav"], stdout=subprocess.PIPE, text=True); q.stdout.readline(); time.sleep(25); q.terminate(); q.wait(40)
    L = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []; check("stopped in the middle of a title: the play is written down all the same", len(L) == 1 and L[0]["title"] == "title 2" and 5 < L[0]["seconds"] < 26, str(L))

def repaired(C, T, x, y, odd, d, rng):
    """What tests F32 to F34 had shown, and what was changed after them."""
    import v9; y = np.r_[T["title 2"], T["title 3"]] * 20000; one, two = (np.bincount(k[1] * v9.HOP // SR) for k in (v9.keys(y), E.keys(y, 20 * SR))); check("keys made in pieces: as many in every second, also at the seams", len(one) == len(two) and np.abs(one - two).max() <= 4, f"{one.sum()} and {two.sum()}, at most {np.abs(one - two).max() if len(one) == len(two) else '?'} apart in a second")
    for n, z in T.items(): r = C.ask(heard(z, 21.5, 10, .7, rng), True, True); check(f"the log's short way: {n[:24]}", bool(r) and r["title"] == n and abs(r["at"] - 21.5) < .02, str(r and (r["at"], r["evidence"], r["step"])))
    check("the log's short way: a title that is not in it", C.ask(demo.music(30, 999)[5 * SR:15 * SR], True, True) is None)
    t = np.arange(90 * SR) / SR; z = np.interp((3 + t * (1 + 350e-6) + .01 * (t // 30)) * SR, np.arange(len(T["title 3"])), T["title 3"]); x = np.r_[np.zeros(9 * SR), heard(z, 0, 90, 1, rng), rng.normal(size=12 * SR) * .1].astype(np.float32)
    m = C.measure(heard(z, 2, 10, .03, rng)); check("the clock of a recorder is measured", bool(m) and abs(m["clock"] - 350) < 10, str(m)); C.clock = 350
    L = list(C.log(np.array_split(x, 40))); C.clock = 0; check("a known clock 350 millionths off that jumps by 10 ms, noise as loud as the music: one play, right to 0.3 s", [p["title"] for p in L] == ["title 3"] and abs(L[0]["start"] - 9) < .3 and abs(L[0]["end"] - 99) < .3, str([(p["title"], p["start"], p["end"]) for p in L]))
    A = E.Catalogue(d.name + "/alike"); w = {n: demo.music(40, 500 + i) * .7 for i, n in enumerate("abc")}; w["b with 12 s of a"] = np.r_[demo.music(20, 600) * .7, w["a"][15 * SR:27 * SR], demo.music(15, 601) * .7]; A.change([(n, z, {}) for n, z in w.items()]); r = A.alike(5.0)
    check("titles that share a passage are found, and only they", len(r) == 1 and {r[0]["title"], r[0]["other"]} == {"a", "b with 12 s of a"} and abs(abs(r[0]["at"] - r[0]["there"]) - 5) < .1, str(r))
    loop = np.tile(demo.music(4, 700), 10) * .6; loop += demo.music(41, 701)[:len(loop)] * .1; A.change([("a loop", loop, {})]); x = np.r_[np.zeros(int(8.5 * SR)), heard(loop, 0, 40, .3, rng), rng.normal(size=12 * SR) * .03].astype(np.float32)
    L = list(A.log(np.array_split(x, 40))); check("a title made of one loop, of which the first window hears 1.5 s: one play at the right place", len(L) == 1 and L[0]["title"] == "a loop" and abs(L[0]["start"] - 8.5) < .1 and abs(L[0]["end"] - 8.5 - len(loop) / SR) < .1, str([(p["title"], p["start"], p["end"], p["begins_at"]) for p in L]))

def versions(C, T, x, y, odd, d, rng):
    """What test F37 added: versions of one spot, two copies of it, and how loud it was."""
    w, o = demo.music(30, 800) * .7, demo.music(30, 801) * .7; V = {"whole": w, "short": np.r_[w[:10 * SR], w[25 * SR:]], "other end": np.r_[w[:25 * SR], o[:5 * SR]]}; A = E.Catalogue(d.name + "/spots"); A.change([(n, z, {}) for n, z in V.items()]); x, want, a = [np.zeros(9 * SR)], [], 9.0
    for n in ("short", "whole", "other end", "whole"): z = V[n][:20 * SR] if len(want) == 3 else V[n]; x += [heard(z, 0, 30, .5, rng), rng.normal(size=12 * SR) * .03]; want.append((n, a, a + len(z) / SR)); a += len(z) / SR + 12
    L = list(A.log(np.array_split(np.concatenate(x).astype(np.float32), 50))); check("three versions of one spot: each play once, under its own name", [p["title"] for p in L[:3]] == [w[0] for w in want[:3]] and len(L) == 4 and not any(p["also"] for p in L[:3]) and all(abs(p["start"] - a) < .5 and abs(p["end"] - z) < .5 for p, (_, a, z) in zip(L, want)), str([(p["title"], p["start"], p["end"], p["also"]) for p in L]))
    check("cut off before the versions differ: both names are given", {L[-1]["title"], *L[-1]["also"]} == {"whole", "other end"}, str(L[-1]["also"]))
    from scipy import signal; f, p = signal.welch(np.eye(1, 2048, 1024)[0], SR, nperseg=2048); f = np.maximum(f, 1); ear = (f ** 4 / ((f ** 2 + 424.36) * np.sqrt((f ** 2 + 11599.29) * (f ** 2 + 544496.41)) * (f ** 2 + 148693636))) ** 2; loud = lambda x: 10 * np.log10((ear * signal.welch(x, SR, nperseg=2048)[1]).sum())
    fine = signal.resample_poly(w, 8, 1)                    # straight lines between the samples themselves would cost half of the evidence
    for db, ppm in ((-10, 45), (-5, -45), (0, 45), (0, 0)): s, n = heard(np.interp(np.arange(30 * SR) * (1 + ppm * 1e-6) * 8, np.arange(len(fine)), fine), 0, 30, 0, rng), signal.lfilter([1], [1, -.9], rng.normal(size=54 * SR)); n *= 10 ** ((loud(s) - loud(n) - db) / 20); n[12 * SR:42 * SR] += s; L = list(A.log(np.array_split((n * .1).astype(np.float32), 50))); check(f"how loud over everything else: {db} dB, clock {ppm} millionths off", len(L) == 1 and abs(L[0]["level"] - db) < 2, str([p["level"] for p in L]))

if __name__ == "__main__":
    if len(sys.argv) > 1: sys.exit(main(sys.argv[1]) > 0)
    P = [subprocess.Popen([sys.executable, "-W", "ignore", __file__, p], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for p in ("engine", "service_", "others", "repaired", "versions")]; out = "".join(p.communicate()[0] for p in P)
    print(out + f"{sum(l[:6] == 'ok    ' for l in out.splitlines())} right, {sum(l[:6] == 'WRONG ' for l in out.splitlines())} wrong" + (", A PART STOPPED" if "Traceback" in out else "")); sys.exit(any(p.returncode for p in P))
