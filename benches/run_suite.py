#!/usr/bin/env python3
"""Run selected benchmark sections. Budgets limit starting new work, excluding compilation."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench_schema import read, records

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("cog", "zarr", "mosaic", "stats", "reproj", "cache", "gpu", "kernels", "wasm")
WASM = Path("examples/wasm-demo/pkg/cogzilla_wasm_bg.wasm")
# Rough section costs in seconds for planning. Fixture generation and builds are separate.
CASES = [
    ("cog", "Cold header parse", 1), ("cog", "Codec and predictor decode", 5),
    ("cog", "Native Mercator tiles", 10), ("cog", "EPSG:4326 reprojection", 5),
    ("cog", "Projected RGB and NDVI", 10), ("cog", "Sparse coastline", 5),
    ("cog", "Concurrent HTTP pan", 5), ("cog", "Remote range RTT", 5),
    ("cog", "Landsat RGB", 5), ("cog", "OPERA SAR", 5),
    ("cog", "Multi-zoom pyramid", 10), ("cog", "Reader fast paths", 5),
    ("cog", "Warm HTTP routes", 5), ("cog", "Direct CogReader render", 5),
    ("zarr", "Chunks and sharded reads", 5), ("mosaic", "Catalog and mosaic routes", 20),
    ("stats", "Statistics, points and zonal routes", 10), ("reproj", "Coordinate plans and render", 10),
    ("cache", "Block eviction and mixed load", 30), ("gpu", "GPU and CPU kernels", 10),
    ("kernels", "Sky-view factor horizon kernel", 10),
]


def wasm_records(binary, repo=ROOT):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo):
        commit += "-dirty"
    common = dict(schema_version=1, benchmark_id="wasm-simd128", group="wasm", deterministic=True,
                  commit=commit,
                  machine=platform.node(), build_flags="simd128 profile=" + os.getenv("WASM_PROFILE", "wasm-release"))
    if not binary.is_file():
        return [dict(common, skipped=True, skip_reason=f"missing {binary}")]
    report = subprocess.check_output([sys.executable, ROOT / "benches/wasm/inspect_wasm.py",
                                      binary, "--no-external-tools", "--json", "-"])
    sizes = json.loads(report)["sizes"]
    return [dict(common, metric=m, value=sizes[m], unit="bytes") for m in ("raw_bytes", "gzip_bytes")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=(*GROUPS, "all"), action="append")
    p.add_argument("--max-seconds", type=int)
    p.add_argument("--deterministic-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path("benches/results/suite.json"))
    p.add_argument("--list", action="store_true")
    p.add_argument("--dump-parity", type=Path, help="Also write cogmark's GDAL parity tiles")
    p.add_argument("--wasm", type=Path, help="Built simd128 package binary (defaults to the demo or npm package)")
    args = p.parse_args()
    groups = set(GROUPS if not args.group or "all" in args.group else args.group)
    if args.deterministic_only:
        groups.intersection_update(("wasm", "zarr", "cache"))
    if args.max_seconds is not None and args.max_seconds < 0:
        p.error("--max-seconds must be non-negative")
    if args.list:
        for i, (group, label, seconds) in enumerate(CASES, 1):
            if group in groups:
                print(f"BM-{i:02}  {group:8} ~{seconds:2}s  {label}")
        if "wasm" in groups:
            print("wasm-simd128  wasm  ~5s  Raw and gzip package size")
        return
    rows = []
    budget = args.max_seconds
    if "wasm" in groups and budget != 0:
        start = time.monotonic()
        binary = args.wasm or ROOT / WASM
        packaged = ROOT / "packages/cogzilla-wasm/pkg/cogzilla_wasm_bg.wasm"
        if args.wasm is None and not binary.is_file() and packaged.is_file():
            binary = packaged
        rows.extend(wasm_records(binary))
        if budget is not None:
            budget = max(0, budget - int(time.monotonic() - start))
    groups.discard("wasm")
    if groups and budget != 0:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "metrics.json"
            cmd = ["cargo", "run", "--locked", "--release", "-p", "cogmark", "--",
                   "--schema-json", output, "--results-dir", args.output.resolve().parent if args.dump_parity else tmp]
            for group in sorted(groups):
                cmd.extend(["--group", group])
            if budget is not None:
                cmd.extend(["--max-seconds", str(budget)])
            if args.deterministic_only:
                cmd.append("--deterministic-only")
            if args.dump_parity:
                cmd.extend(["--dump-parity", args.dump_parity.resolve()])
            subprocess.run(cmd, check=True, cwd=ROOT)
            rows.extend(records(read(output)))
    doc = dict(schema_version=1, records=rows)
    records(doc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
