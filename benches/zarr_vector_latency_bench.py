#!/usr/bin/env python3
"""Cold-request latency of a two-variable `/zarr` vector-field tile against a slow origin.

Serves a generated Zarr v3 `(u, v)` store over HTTP with a fixed delay per request, then asks
each given `cogzilla-server` binary for the same tile through a fresh URL prefix every time, so
no metadata or chunk is cached. Pass several binaries to compare builds in one run.

    uv run --no-project --python 3.12 --with "zarr>=3,<4" --with numpy \\
        benches/zarr_vector_latency_bench.py --server BASE_BIN --server HEAD_BIN
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BytesCodec


def write_store(path: Path) -> None:
    """0.25° global `u`/`v` (720 × 1440, 180² chunks) with `x`/`y` coordinates and EPSG:4326."""
    root = zarr.open_group(path, mode="w", zarr_format=3, attributes={"crs": "EPSG:4326"})
    y = 89.875 - 0.25 * np.arange(720)
    x = -179.875 + 0.25 * np.arange(1440)
    for name, values in (("y", y), ("x", x)):
        arr = root.create_array(name, shape=values.shape, chunks=values.shape, dtype="float64",
                                serializer=BytesCodec(endian="little"), compressors=None, dimension_names=[name])
        arr[:] = values
    lat, lon = np.meshgrid(np.radians(y), np.radians(x), indexing="ij")
    fields = {"u": 15 * np.cos(lat) * np.sin(3 * lon), "v": 8 * np.sin(2 * lat) * np.cos(lon)}
    for name, values in fields.items():
        arr = root.create_array(name, shape=values.shape, chunks=(180, 180), dtype="float32",
                                serializer=BytesCodec(endian="little"), compressors=None,
                                dimension_names=["y", "x"], fill_value=float("nan"))
        arr[:] = values.astype("float32")
    zarr.consolidate_metadata(path)


def slow_origin(root: Path, delay_s: float) -> ThreadingHTTPServer:
    """Serve `root` under any `/<prefix>/` path, sleeping `delay_s` before every response."""

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def translate_path(self, path: str) -> str:
            return super().translate_path("/" + path.lstrip("/").partition("/")[2])

        def send_head(self):
            time.sleep(delay_s)
            return super().send_head()

        def log_message(self, *args) -> None:
            pass

    class Server(ThreadingHTTPServer):
        # The default backlog of 5 drops concurrent connects (each costing a 1 s SYN retry).
        request_queue_size = 1024

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        if r.status != 200:
            raise RuntimeError(f"{url}: HTTP {r.status}")
        return r.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", action="append", required=True, help="cogzilla-server binary (repeatable)")
    ap.add_argument("--delay-ms", type=float, default=20.0, help="origin delay per request")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=2, help="alternating passes over the servers")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="zarr-uv-"))
    try:
        write_store(tmp / "uv.zarr")
        origin = slow_origin(tmp, args.delay_ms / 1000)
        origin_url = f"http://127.0.0.1:{origin.server_address[1]}"
        times: dict[tuple[str, str], list[float]] = {}
        prefix = 0
        for rnd in range(args.rounds):
            order = args.server if rnd % 2 == 0 else args.server[::-1]
            for binary in order:
                port = 18700 + args.server.index(binary)
                proc = subprocess.Popen([binary, "--bind", f"127.0.0.1:{port}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    for _ in range(100):
                        try:
                            get(f"http://127.0.0.1:{port}/healthz")
                            break
                        except OSError:
                            time.sleep(0.1)
                    for alg in ("wind_barbs", "vorticity"):
                        for i in range(args.iters + 1):
                            prefix += 1
                            url = (f"http://127.0.0.1:{port}/zarr/tiles/WebMercatorQuad/3/2/2.png"
                                   f"?url={origin_url}/p{prefix}/uv.zarr&variables=u,v&algorithm={alg}")
                            t0 = time.perf_counter()
                            get(url)
                            if i:  # the first request also warms the server process
                                times.setdefault((binary, alg), []).append((time.perf_counter() - t0) * 1e3)
                finally:
                    proc.terminate()
                    proc.wait()
        print(f"origin delay {args.delay_ms:g} ms/request, cold tile (fresh store URL each request)")
        for (binary, alg), ms in times.items():
            print(f"{binary:70s} {alg:12s} median {statistics.median(ms):7.1f} ms  mean {statistics.mean(ms):7.1f} ms  n={len(ms)}")
        origin.shutdown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
