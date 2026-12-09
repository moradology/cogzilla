#!/usr/bin/env python3
"""Reproduce #1578 by sweeping encoded tile-cache cardinality under a 70/30 hot/churn mix."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from itertools import count
import random
import time
from urllib.request import urlopen

from soak_common import emit, memory, parser, positive, server

# Cache MiB and distinct churn keys from a02_eviction_cardinality_cliff.py.
CELLS = [(16, 4000), (128, 25000), (384, 65000)]


def counters(port):
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        rows = response.read().decode().splitlines()
    return {key: float(value) for row in rows if row.startswith("cogzilla_tile_cache_")
            for key, value in [row.split()]}


def hot_url(i):
    return (f"/tiles/mercator/13/{1308+i%8}/{3164+i//8%8}.png"
            f"?colormap_name=viridis&rescale=0,{1000+i//64}")


def cold_url(i):
    return f"/tiles/mercator/13/1310/3166.png?colormap_name=viridis&rescale=0,{2000+i}"


def fetch(conn, path):
    conn.request("GET", path)
    response = conn.getresponse()
    data = response.read()
    if response.status != 200 or not data.startswith(b"\x89PNG"):
        raise RuntimeError(f"GET {path} returned {response.status}, {data[:120]!r}")


def load(port, concurrency, seconds, cardinality, prefill=False, cold_counter=None):
    next_hot = count()
    next_cold = cold_counter if cold_counter is not None else count()
    start = time.monotonic()
    end = start + seconds
    seen_cold = set()

    def worker(index):
        rng = random.Random(1578 + index)
        latencies = ([], [])
        local_cold = set()
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            while time.monotonic() < end:
                churn = prefill or rng.random() >= 0.7
                if churn:
                    key_id = next(next_cold) % cardinality
                    local_cold.add(key_id)
                    path = cold_url(key_id)
                else:
                    path = hot_url(next(next_hot) % 256)
                t0 = time.monotonic_ns()
                fetch(conn, path)
                latencies[churn].append((time.monotonic_ns() - t0) / 1e6)
        finally:
            conn.close()
        return latencies, local_cold

    samples = [[], []]
    with ThreadPoolExecutor(concurrency) as pool:
        for pair, local_cold in pool.map(worker, range(concurrency)):
            seen_cold.update(local_cold)
            for dst, src in zip(samples, pair):
                dst.extend(src)
    elapsed = time.monotonic() - start
    summary = {"observed_distinct_churn_keys": len(seen_cold)}
    for kind, times in zip(("hot", "churn"), samples):
        if times:
            times.sort()
            summary[kind] = dict(requests=len(times), requests_per_second=len(times)/elapsed,
                                 **{label: times[int((len(times)-1)*q)] for label, q in
                                    [("p50_ms", .5), ("p99_ms", .99), ("p999_ms", .999)]})
    return summary


def main():
    p = parser(__doc__, 256)
    p.add_argument("--seconds", type=positive, default=20, help="measurement time per cell")
    p.add_argument("--prefill-seconds", type=positive, default=8)
    args = p.parse_args()
    if args.dry_run:
        emit(cells=CELLS, hot_keys=256, hot_fraction=.7, seconds=args.seconds,
             prefill_seconds=args.prefill_seconds, concurrency=args.concurrency)
        return
    for cache_mb, cardinality in CELLS:
        with server(args, ["mercator"], 128, cache_mb) as (port, pid):
            conn = HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                for i in range(256):
                    fetch(conn, hot_url(i))
            finally:
                conn.close()
            cold_counter = count()
            prefill = load(
                port, min(128, args.concurrency), args.prefill_seconds, cardinality, True, cold_counter
            )
            before = counters(port)
            result = load(port, args.concurrency, args.seconds, cardinality, False, cold_counter)
            after = counters(port)
            emit(
                cache_mib=cache_mb,
                target_distinct_churn_keys=cardinality,
                observed_distinct_churn_keys=result["observed_distinct_churn_keys"],
                prefill=prefill,
                **result,
                cache_hits=after["cogzilla_tile_cache_hits_total"] - before["cogzilla_tile_cache_hits_total"],
                cache_misses=after["cogzilla_tile_cache_misses_total"] - before["cogzilla_tile_cache_misses_total"],
                tile_cache_bytes=after["cogzilla_tile_cache_bytes"],
                **memory(pid),
            )


if __name__ == "__main__":
    main()
