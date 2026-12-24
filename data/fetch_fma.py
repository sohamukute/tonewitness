#!/usr/bin/env python3
"""Fetch chosen FMA clips (Creative Commons, 30 s) without downloading a whole zip.

The zip directory is read over HTTP range requests, then only the chosen
members are fetched. Each member's CRC is checked.

Usage: python3 -I data/fetch_fma.py OUT_DIR COUNT [SEED]    a seeded random subset of fma_small
       python3 -I data/fetch_fma.py OUT_DIR IDS.txt         these track ids, one per line, from fma_large
"""
import bz2
import io
import random
import re
import struct
import sys
import threading
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
LARGE = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"
UA = {"User-Agent": "Python-urllib/3"}
THREADS = 8


class HTTPRange(io.RawIOBase):
    """Read-only, seekable view of a remote file. Every read is one Range request."""

    def __init__(self, url, size=None):
        if size is None:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
                size = int(r.headers["Content-Length"])
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos, 16 << 20)
        if n <= 0:
            return 0
        rng = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=UA | rng), timeout=120) as r:
            if r.status != 206:  # a 200 here would start the whole 7.2 GB download
                raise OSError(f"server ignored the Range header (HTTP {r.status})")
            data = r.read(n)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(url=URL):
    return zipfile.ZipFile(io.BufferedReader(HTTPRange(url), 1 << 20))


def member(url, size, info):
    """One small file of a remote zip in one request."""
    if info.file_size > 5 << 20:
        raise ValueError(f"{info.filename}: {info.file_size} bytes is no 30 s clip")
    f = HTTPRange(url, size)
    f.seek(info.header_offset)
    raw = bytearray(min(30 + len(info.filename) + 256 + info.compress_size, f.size - f.pos))
    if f.readinto(raw) != len(raw) or raw[:4] != b"PK\3\4":
        raise OSError(f"{info.filename}: short or misplaced")
    start = 30 + sum(struct.unpack("<HH", raw[26:30]))  # the local name and extra field come first
    data = bytes(raw[start:start + info.compress_size])
    if info.compress_type != zipfile.ZIP_STORED:
        unpack = {zipfile.ZIP_DEFLATED: lambda: zlib.decompressobj(-15), zipfile.ZIP_BZIP2: bz2.BZ2Decompressor}[info.compress_type]()
        data = unpack.decompress(data, info.file_size)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise zipfile.BadZipFile(f"{info.filename}: bad CRC")
    return data


def fetch(out, ids):
    """Named clips from fma_large. The directory of the 93 GiB zip (about 10 MB) is read once."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [i for i in Path(ids).read_text().split() if re.fullmatch(r"\d{6}", i) and not (out / f"{i}.mp3").exists()]
    size = HTTPRange(LARGE).size
    info = open_zip(LARGE).NameToInfo
    want = [info[f"fma_large/{i[:3]}/{i}.mp3"] for i in ids]
    print(f"{len(want)} clips, {sum(w.compress_size for w in want) / 1e6:.0f} MB", flush=True)

    def one(w):
        tmp = out / (Path(w.filename).stem + ".part")
        tmp.write_bytes(member(LARGE, size, w))
        tmp.rename(tmp.with_suffix(".mp3"))

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, want))
    print(f"{len(want)} fetched into {out}")


def main(out, count, seed=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(n for n in open_zip().namelist() if re.fullmatch(r"fma_small/\d{3}/\d{6}\.mp3", n))
    pick = random.Random(seed).sample(names, count)
    (out / "picked.txt").write_text("\n".join(pick) + "\n")
    done, lock = [0], threading.Lock()

    def worker(part):
        z = open_zip()
        for name in part:
            dst = out / Path(name).name
            if not dst.exists():
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(z.read(name))  # raises BadZipFile on a CRC mismatch
                tmp.rename(dst)
            with lock:
                done[0] += 1
                if done[0] % 50 == 0 or done[0] == count:
                    print(f"{done[0]}/{count}", flush=True)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(worker, [pick[i::THREADS] for i in range(THREADS)]))
    print(f"{len(names)} clips in the archive; {count} fetched into {out}")


if __name__ == "__main__":
    if sys.argv[2].isdigit():
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        fetch(sys.argv[1], sys.argv[2])
