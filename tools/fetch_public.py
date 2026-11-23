"""Parallel range downloader for slow public mirrors (EMPIAR/FTP-over-HTTP).

A single connection to ftp.ebi.ac.uk gave ~170 KB/s here, which turns one 700 MB
tomogram into an hour. The server supports byte ranges, so the file is fetched as N
chunks in parallel and concatenated afterwards.

    python tools/fetch_public.py URL -o out.mrc -n 8
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def head_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch_chunk(url: str, start: int, end: int, path: Path, retries: int = 5) -> int:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            path.write_bytes(data)
            return len(data)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("-o", "--out", required=True, type=Path)
    parser.add_argument("-n", "--connections", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=16)
    args = parser.parse_args(argv)

    size = head_size(args.url)
    print(f"{args.url}\n  size {size/1e6:.1f} MB, {args.connections} connections")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    chunk = args.chunk_mb * 1024 * 1024
    ranges = [(start, min(start + chunk - 1, size - 1)) for start in range(0, size, chunk)]
    parts = [args.out.with_suffix(args.out.suffix + f".part{i}") for i in range(len(ranges))]

    done = 0
    lock = threading.Lock()
    started = time.time()

    def work(index: int) -> None:
        nonlocal done
        start, end = ranges[index]
        got = fetch_chunk(args.url, start, end, parts[index])
        with lock:
            done += got
            elapsed = max(time.time() - started, 1e-6)
            print(f"\r  {done/1e6:7.1f} / {size/1e6:.1f} MB  "
                  f"({done/1e6/elapsed:5.2f} MB/s)", end="", flush=True)

    with ThreadPoolExecutor(max_workers=args.connections) as pool:
        list(pool.map(work, range(len(ranges))))
    print()

    with args.out.open("wb") as handle:
        for part in parts:
            handle.write(part.read_bytes())
            part.unlink()
    print(f"wrote {args.out} ({args.out.stat().st_size/1e6:.1f} MB) in {time.time()-started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
