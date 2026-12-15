#!/usr/bin/env python3
"""
Join COGMark's cogzilla results with the GDAL / TiTiler baseline and print a
Markdown comparison table, optionally enforcing a regression threshold.

    python benches/compare_results.py [results_dir] [--baseline-cogzilla PATH] [--fail-regression-pct PCT]

Reads `cogzilla_results.json` (written by `cargo run -p cogmark`) and
`gdal_results.json` (written by `gdal_oracle.py`). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def fmt_us(us: float) -> str:
    if us >= 1000:
        return f"{us / 1000:.2f} ms"
    return f"{us:.1f} µs"


def regression_pct(current: dict, reference: dict) -> tuple[float, str] | None:
    """Return (regression_percent, detail) where positive means current is slower than reference."""
    c_qps = current.get("extra", {}).get("qps")
    r_qps = reference.get("extra", {}).get("qps")
    if c_qps is not None and r_qps is not None and r_qps > 0:
        pct = ((r_qps - c_qps) / r_qps) * 100.0
        return pct, f"{c_qps:,.0f} vs {r_qps:,.0f} tiles/s"
    c_us = current.get("median_us")
    r_us = reference.get("median_us")
    if c_us is not None and r_us is not None and r_us > 0:
        pct = ((c_us - r_us) / r_us) * 100.0
        return pct, f"{fmt_us(c_us)} vs {fmt_us(r_us)}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare COGMark cogzilla results against GDAL/TiTiler or a prior cogzilla baseline."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).parent / "results",
        help="Directory containing cogzilla_results.json and gdal_results.json.",
    )
    parser.add_argument(
        "--baseline-cogzilla",
        type=Path,
        default=None,
        help="Optional prior cogzilla_results.json to check for regressions against.",
    )
    parser.add_argument(
        "--fail-regression-pct",
        type=float,
        default=None,
        help=(
            "Exit non-zero if any benchmark regresses by more than this percentage "
            "relative to --baseline-cogzilla (or gdal_results.json when no baseline is given)."
        ),
    )
    args = parser.parse_args(argv)

    if args.fail_regression_pct is not None and args.fail_regression_pct < 0:
        print("Error: --fail-regression-pct must be >= 0", file=sys.stderr)
        return 2

    results = args.results_dir
    cogzilla = {r["id"]: r for r in json.loads((results / "cogzilla_results.json").read_text())}
    oracle = json.loads((results / "gdal_results.json").read_text())
    baseline = {r["id"]: r for r in oracle.get("gdal", [])}

    print("| ID | Workload | cogzilla | GDAL / TiTiler | Speedup |")
    print("| :--- | :--- | ---: | ---: | ---: |")
    for bid, c in cogzilla.items():
        b = baseline.get(bid)
        name = c.get("name", "")
        c_qps = c.get("extra", {}).get("qps")
        if b is None:
            print(f"| `{bid}` | {name} | {fmt_us(c['median_us'])} | — | — |")
        elif c_qps and b.get("extra", {}).get("qps"):
            b_qps = b["extra"]["qps"]
            print(f"| `{bid}` | {name} | {c_qps:,.0f} tiles/s | {b_qps:,.0f} tiles/s | {c_qps / b_qps:.1f}× |")
        else:
            speedup = b["median_us"] / c["median_us"]
            print(f"| `{bid}` | {name} | {fmt_us(c['median_us'])} | {fmt_us(b['median_us'])} | {speedup:.1f}× |")

    parity = oracle.get("parity") or {}
    if parity:
        print("\n**Pixel parity vs. GDAL**\n")
        print("```json")
        print(json.dumps(parity, indent=2))
        print("```")

    if args.fail_regression_pct is not None:
        if args.baseline_cogzilla is not None:
            ref_map = {r["id"]: r for r in json.loads(args.baseline_cogzilla.read_text())}
            ref_label = str(args.baseline_cogzilla)
        else:
            ref_map = baseline
            ref_label = "GDAL / TiTiler baseline"

        compared = 0
        regressions: list[str] = []
        for bid, c in cogzilla.items():
            ref = ref_map.get(bid)
            if ref is None:
                continue
            res = regression_pct(c, ref)
            if res is None:
                continue
            compared += 1
            pct, detail = res
            if pct > args.fail_regression_pct:
                regressions.append(
                    f"{bid}: +{pct:.1f}% regression ({detail}, threshold {args.fail_regression_pct:.1f}%)"
                )

        if compared == 0 and args.fail_regression_pct > 0:
            print(
                f"\nRegression gate FAILED against {ref_label}: 0 comparable cases found",
                file=sys.stderr,
            )
            return 1

        if regressions:
            print(
                f"\nRegression gate FAILED against {ref_label} ({len(regressions)} regression(s)):",
                file=sys.stderr,
            )
            for item in regressions:
                print(f"  - {item}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
