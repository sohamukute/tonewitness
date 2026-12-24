"""Fetch the nine sets for the next test (approved on 24 Dec 2026): phone recordings from London and Athens with their songs, measured rooms, real noise. Only sound files are taken, each set into
its own folder data/dl_*, and each file is compared with its published checksum (GitHub: the git hash; Zenodo: MD5; the two room archives have none, so size and SHA-256 are noted).
usage: python3 -I data/fetch_more.py        goes on where it stopped"""
import hashlib, json, pathlib, re, subprocess, urllib.parse, urllib.request

DATA = pathlib.Path(__file__).resolve().parent
GIT = {"dl_london": ("marikaitiprim/AudioFingerprinting-MusicInformatics", "af64bff271da221954570e6e5534bb0ffafb76b7"), "dl_athens": ("magcil/deep-audio-fingerprinting-benchmark", "e2521454d499e449823b97e51a30cb2d14846aa5")}
ZENODO = {"dl_noise": (1227121, ["PRESTO_16k.zip", "TMETRO_16k.zip", "TCAR_16k.zip", "PCAFETER_16k.zip"]), "dl_church": (19496982, ["ROAM-JIL-Omnidirectional.sofa"])}
OTHER = [("dl_mit", "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip", 11660005), ("dl_echothief", "https://www.echothief.com/wp-content/uploads/2024/07/EchoThiefImpulseResponseLibrary.zip", 29344334)]
read = lambda url: json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=60))

def wanted():
    """url, folder, file, size, kind of checksum, checksum"""
    for folder, (repo, commit) in GIT.items():
        for f in read(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1")["tree"]:
            if f["type"] == "blob" and f["path"].endswith(".wav"): yield f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(f['path'])}", folder, re.sub(r"[^A-Za-z0-9._-]+", "_", f["path"].replace("/", "__")), f["size"], "git", f["sha"]
    for folder, (record, names) in ZENODO.items():
        have = {f["key"]: f for f in read(f"https://zenodo.org/api/records/{record}")["files"]}
        for n in names: yield have[n]["links"]["self"], folder, n, have[n]["size"], "md5", have[n]["checksum"].removeprefix("md5:")
    for folder, url, size in OTHER: yield url, folder, url.rsplit("/", 1)[1], size, None, None

def right(p, size, kind, check):
    if not p.exists() or p.stat().st_size != size: return False
    b = p.read_bytes(); return kind is None or check == (hashlib.sha1(b"blob %d\0" % size + b) if kind == "git" else hashlib.md5(b)).hexdigest()

if __name__ == "__main__":
    files = list(wanted()); print(len(files), "files", round(sum(f[3] for f in files) / 1e6, 1), "MB", flush=True); need = [f for f in files if not right(DATA / f[1] / f[2], *f[3:])]
    if need:
        config = "\n".join(f'url = "{u}"\noutput = "{DATA / d / n}"' for u, d, n, *_ in need)
        subprocess.run(["curl", "--config", "-", "--parallel", "--parallel-max", "8", "--create-dirs", "--location", "--fail", "--silent", "--show-error", "--retry", "3"], input=config, text=True)
    bad = [f"{d}/{n}" for _, d, n, *c in files if not right(DATA / d / n, *c)]; print("wrong or missing:", bad or "none")
    for _, d, n, size, kind, _ in files:
        if kind is None: print(d, n, size, hashlib.sha256((DATA / d / n).read_bytes()).hexdigest())
