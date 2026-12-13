from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path


def fetch_range(url: str, fd: int, start: int, end: int, retries: int = 8) -> int:
    expected = end - start + 1
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "RunScope-dataset-downloader/1.0",
                    "Accept-Encoding": "identity",
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(f"expected HTTP 206, got {response.status}")
                data = response.read()
            if len(data) != expected:
                raise RuntimeError(f"range {start}-{end}: expected {expected}, got {len(data)}")
            written = os.pwrite(fd, data, start)
            if written != expected:
                raise RuntimeError(f"range {start}-{end}: wrote {written}/{expected}")
            return expected
        except Exception as exc:
            if attempt + 1 >= retries:
                raise
            time.sleep(min(30, 2 ** attempt))
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mib", type=int, default=8)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = args.output.stat().st_size if args.output.exists() else 0
    if existing > args.size:
        raise SystemExit(f"existing file is larger than expected: {existing} > {args.size}")
    if existing == args.size:
        print(f"already complete by size: {args.output}")
        return

    fd = os.open(args.output, os.O_RDWR | os.O_CREAT)
    try:
        os.ftruncate(fd, args.size)
        chunk = args.chunk_mib * 1024 * 1024
        ranges = [(start, min(args.size - 1, start + chunk - 1)) for start in range(existing, args.size, chunk)]
        total_remaining = args.size - existing
        completed = 0
        lock = threading.Lock()
        started = time.monotonic()

        def run(item: tuple[int, int]) -> int:
            nonlocal completed
            amount = fetch_range(args.url, fd, item[0], item[1])
            with lock:
                completed += amount
                elapsed = max(0.001, time.monotonic() - started)
                pct = completed / total_remaining * 100
                speed = completed / elapsed / 1024 / 1024
                remaining = (total_remaining - completed) / max(1, completed / elapsed)
                print(f"{pct:6.2f}%  {speed:6.2f} MiB/s  ETA {remaining / 60:5.1f} min", flush=True)
            return amount

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run, item) for item in ranges]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"complete: {args.output} ({args.size} bytes)")


if __name__ == "__main__":
    main()
