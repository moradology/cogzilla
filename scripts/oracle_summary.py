#!/usr/bin/env python3
"""Lightweight zero-dependency oracle summary & adversarial boundary constants.

Provides:
- Standardized adversarial raster dimensions (`ADVERSARIAL_DIMENSIONS`,
  `ADVERSARIAL_SHAPES`) and numeric edge cases (`ADVERSARIAL_FLOATS`) for
  differential oracles and metamorphic tests (moradology/cogzilla#3038).
- Machine-readable JSON summary builder/validator (`OracleSummary`,
  `write_oracle_summary`, `validate_oracle_summary`) that hard-fails when
  `cases_executed <= 0` or required provenance fields are missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Boundary raster dimensions covering SIMD lane widths (4/8/16/32), tile
# boundaries (64/256/512), off-by-one tails, and degenerate strips.
ADVERSARIAL_DIMENSIONS: tuple[int, ...] = (
    1,
    2,
    3,
    7,
    8,
    15,
    16,
    17,
    24,
    31,
    32,
    33,
    63,
    64,
    65,
    255,
    256,
    257,
    258,
    511,
    512,
    513,
)

# Includes degenerate 1xN and Nx1 strip shapes alongside small prime/power-of-2 shapes.
ADVERSARIAL_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 7),
    (7, 1),
    (1, 17),
    (17, 1),
    (1, 65),
    (65, 1),
    (1, 257),
    (257, 1),
    (3, 7),
    (7, 3),
    (15, 17),
    (31, 33),
    (63, 65),
    (255, 257),
)

# Adversarial IEEE-754 floating-point values: signed zeros, NaN, ±Inf,
# subnormals, f32 exact-integer boundary (2^24 ± 1), and f64 exact-integer
# boundary (2^53 ± 1).
ADVERSARIAL_FLOATS: tuple[float, ...] = (
    0.0,
    -0.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    math.nextafter(0.0, 1.0),
    math.nextafter(0.0, -1.0),
    sys.float_info.min * 0.5,
    -sys.float_info.min * 0.5,
    float((1 << 24) - 1),
    float(1 << 24),
    float((1 << 24) + 1),
    -float((1 << 24) + 1),
    float((1 << 53) - 1),
    float(1 << 53),
    float((1 << 53) + 1),
    -float((1 << 53) + 1),
)


def compute_fixture_digest(paths: Iterable[Path]) -> str:
    """Compute a deterministic SHA-256 digest over one or more fixture files."""
    h = hashlib.sha256()
    sorted_paths = sorted(Path(p) for p in paths)
    if not sorted_paths:
        raise ValueError("compute_fixture_digest requires at least one path")
    for p in sorted_paths:
        if not p.is_file():
            raise FileNotFoundError(f"missing oracle fixture: {p}")
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        h.update(b"\0")
    return f"sha256:{h.hexdigest()}"


@dataclass(frozen=True)
class OracleSummary:
    oracle: str
    reference_version: str
    backend: str
    cases_executed: int
    cases_skipped: int
    mismatches: int
    fixture_digest: str | None = None
    reference_kinds: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.fixture_digest is None:
            payload.pop("fixture_digest")
        if not self.reference_kinds:
            payload.pop("reference_kinds")
        return payload


def validate_oracle_summary(
    summary: OracleSummary | dict[str, Any],
    *,
    allow_mismatches: bool = False,
) -> None:
    """Validate an oracle summary and reject vacuous or incomplete runs."""
    data = summary.to_dict() if isinstance(summary, OracleSummary) else summary
    for key in ("oracle", "reference_version", "backend"):
        val = data.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"oracle summary field '{key}' must be a non-empty string")
    for key in ("cases_executed", "cases_skipped", "mismatches"):
        val = data.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"oracle summary field '{key}' must be a non-negative integer")
    if data["cases_executed"] == 0:
        raise ValueError(
            f"vacuous oracle run for '{data['oracle']}': cases_executed == 0"
        )
    if not allow_mismatches and data["mismatches"] > 0:
        raise ValueError(
            f"oracle '{data['oracle']}' recorded {data['mismatches']} mismatch(es)"
        )


def write_oracle_summary(
    path: Path,
    summary: OracleSummary,
    *,
    extra: dict[str, Any] | None = None,
    allow_mismatches: bool = False,
) -> dict[str, Any]:
    """Validate and write an oracle summary JSON document to `path`."""
    validate_oracle_summary(summary, allow_mismatches=allow_mismatches)
    payload = summary.to_dict()
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Emit or validate a non-vacuous oracle summary JSON document."
    )
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--reference-version", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--cases-executed", type=int, required=True)
    ap.add_argument("--cases-skipped", type=int, default=0)
    ap.add_argument("--mismatches", type=int, default=0)
    ap.add_argument("--fixture-digest", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    summary = OracleSummary(
        oracle=args.oracle,
        reference_version=args.reference_version,
        backend=args.backend,
        cases_executed=args.cases_executed,
        cases_skipped=args.cases_skipped,
        mismatches=args.mismatches,
        fixture_digest=args.fixture_digest,
    )
    try:
        validate_oracle_summary(summary, allow_mismatches=False)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        write_oracle_summary(args.out, summary)
    else:
        print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
