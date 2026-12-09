"""Local server lifecycle and process measurements shared by the #945 reproductions."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "mercator": "mercator_4k_zstd_p3.tif",
    "geo4326": "geo4326_4k_deflate_p3.tif",
    "sat_rgb": "satellite_utm10n_rgb_zstd_p3.tif",
    "utm_lzw": "utm10n_2k_lzw_p3.tif",
    "albers": "albers5070_2k_zstd_p3.tif",
}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser(description, concurrency):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--binary", type=Path, default=ROOT / "target/release/cogzilla-server",
                   help="server built with cargo build --release -p cogzilla-server")
    p.add_argument("--fixtures", type=Path, default=ROOT / "benches/fixtures",
                   help="local COGs from benches/generate_fixtures.py")
    p.add_argument("--concurrency", type=positive, default=concurrency)
    p.add_argument("--dry-run", action="store_true", help="print workload without starting the server")
    return p


@contextmanager
def server(args, names, cache_mb, tile_mb):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(args.binary.resolve()), "--bind", f"127.0.0.1:{port}", "--cache-mb", str(cache_mb)]
    for name in names:
        path = (args.fixtures / DATASETS[name]).resolve(strict=True)
        cmd.extend(["--dataset", f"{name}={path}"])
    env = dict(os.environ, COGZILLA_GPU_POLICY="never", COGZILLA_TILE_CACHE_MB=str(tile_mb),
               MIMALLOC_SHOW_STATS="1", COGZILLA_AIMD_MIN_LIMIT="4096", COGZILLA_AIMD_MAX_LIMIT="4096")
    child = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.monotonic() + 20
        while child.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as response:
                    response.read()
                break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError(f"benchmark server failed to start (exit {child.poll()})")
        yield port, child.pid
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def memory(pid):
    result = dict.fromkeys(("rss_bytes", "peak_rss_bytes", "anonymous_pss_bytes"))
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        try:
            rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
            result["rss_bytes"] = int(rss) * 1024
        except (OSError, subprocess.CalledProcessError):
            pass
        return result
    for path, keys in [(status, {"VmRSS:": "rss_bytes", "VmHWM:": "peak_rss_bytes"}),
                       (status.with_name("smaps_rollup"), {"Pss_Anon:": "anonymous_pss_bytes"})]:
        try:
            for line in path.read_text().splitlines():
                fields = line.split()
                if fields and fields[0] in keys:
                    result[keys[fields[0]]] = int(fields[1]) * 1024
        except (FileNotFoundError, PermissionError):
            continue
    return result


def emit(**data):
    print(json.dumps(data, sort_keys=True), flush=True)
