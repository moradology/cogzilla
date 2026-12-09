#!/usr/bin/env python3
"""Reproduce the #1653 allocator soak: steady tiles, a large mixed burst, then idle RSS."""

from concurrent.futures import ThreadPoolExecutor
import time
from urllib.request import urlopen

from soak_common import DATASETS, emit, memory, parser, server


def workload():
    steady, burst = [], []
    for dx in range(-1, 3):
        for dy in range(-1, 3):
            x, y = 1310 + dx, 3166 + dy
            for name in ("mercator", "geo4326", "sat_rgb"):
                style = "" if name == "sat_rgb" else "?colormap_name=viridis&rescale=0,1000"
                steady.append(f"/tiles/{name}/13/{x}/{y}.png{style}")
            for name, scale, resampler in [
                ("mercator", 2, "lanczos"), ("sat_rgb", 2, "lanczos"),
                ("geo4326", 2, "cubic"), ("mercator", 4, "bilinear"),
                ("sat_rgb", 4, "bilinear"), ("utm_lzw", 2, "bilinear"),
                ("albers", 2, "bilinear"),
            ]:
                tile = f"12/{654+dx}/{1582+dy}" if name == "albers" else f"13/{x}/{y}"
                style = "" if name == "sat_rgb" else "&rescale=0,1000&colormap_name=" + (
                    "terrain" if name == "geo4326" else "viridis")
                burst.append(f"/tiles/{name}/{tile}@{scale}x.png?resampling={resampler}{style}")
    return [("steady_256", steady * 12), ("mixed_512_1024", burst * 6), ("return_256", steady * 10)]


def main():
    args = parser(__doc__, 32).parse_args()
    phases = workload()
    if args.dry_run:
        emit(phases=[(label, len(paths)) for label, paths in phases], concurrency=args.concurrency,
             cache_mib=64, idle_seconds=5)
        return
    with server(args, DATASETS, 64, 32) as (port, pid):
        def fetch(path):
            with urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as response:
                if not response.read().startswith(b"\x89PNG"):
                    raise ValueError(f"invalid PNG for {path}")

        emit(phase="startup", **memory(pid))
        with ThreadPoolExecutor(args.concurrency) as pool:
            for label, paths in phases:
                start = time.monotonic()
                for _ in pool.map(fetch, paths):
                    pass
                emit(phase=label, requests=len(paths), requests_per_second=len(paths)/(time.monotonic()-start),
                     **memory(pid))
        time.sleep(5)
        emit(phase="idle_5s", **memory(pid))


if __name__ == "__main__":
    main()
