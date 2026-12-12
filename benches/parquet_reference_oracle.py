#!/usr/bin/env python3
"""Independent Parquet & GeoParquet reference oracle for Cogzilla (#1021).

Validates:
1. `parqour` schema, native values, wide 64-bit integers (> 2^53),
   null validity, encodings, and compression codecs against PyArrow-generated
   Parquet files (and optionally an Apache `parquet-testing` corpus checkout).
2. `cogzilla-catalog`'s `GeoparquetCatalog` pruning, null-predicate safety,
   exact scene-ID selection, and datetime ordering against a 3-row-group
   PyArrow-generated GeoParquet fixture whose expected results are computed
   via DuckDB SQL (with a clean SQL-equivalent Python fallback when `duckdb`
   is not installed).

Usage:
    python3 benches/parquet_reference_oracle.py
    python3 benches/parquet_reference_oracle.py --parquet-testing-dir /path/to/parquet-testing
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Curated valid files from apache/parquet-testing/data exercising supported
# encodings, compression codecs, nulls, and wide integers.
APACHE_PARQUET_TESTING_ALLOWLIST = (
    "alltypes_plain.parquet",
    "alltypes_plain.snappy.parquet",
    "alltypes_dictionary.parquet",
    "datapage_v2.snappy.parquet",
    "delta_binary_packed.parquet",
    "delta_byte_array.parquet",
    "delta_length_byte_array.parquet",
    "rle_boolean_encoding.parquet",
    "nonnullable.impala.parquet",
    "nullable.impala.parquet",
    "int32_with_null_pages.parquet",
)


def wkb_polygon_from_bbox(xmin: float, ymin: float, xmax: float, ymax: float) -> bytes:
    """Encode an axis-aligned WGS84 rectangle as little-endian WKB Polygon."""
    ring = [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
        (xmin, ymin),
    ]
    parts = [struct.pack("<BIII", 1, 3, 1, len(ring))]
    for x, y in ring:
        parts.append(struct.pack("<dd", x, y))
    return b"".join(parts)


def canonicalize_value(value: Any, *, float_tol: float = 0.0) -> Any:
    """Normalize a Python/PyArrow/Rust-JSON value for deterministic comparison."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "NaN"}
        if math.isinf(value):
            return {"__float__": "Inf" if value > 0 else "-Inf"}
        return value
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_hex__": bytes(value).hex()}
    if isinstance(value, dt.datetime):
        # Parquet timestamps decode as raw INT64 in parqour; represent
        # microsecond/millisecond integer epochs according to caller conversion.
        return int(round(value.timestamp() * 1_000_000))
    if isinstance(value, dict):
        if "__float__" in value or "__bytes_hex__" in value:
            return value
    return value


def values_equal(expected: Any, actual: Any, *, float_tol: float = 0.0) -> bool:
    """Compare two canonicalized Parquet values with strict numeric type matching.

    - `None` matches only `None`.
    - `bool` matches only `bool`.
    - `int` matches only `int` (never `float`, so `2**53 + 1` vs `float(2**53)` fails).
    - `float` matches only `float`, using exact equality by default (`float_tol == 0.0`).
    """
    e = canonicalize_value(expected)
    a = canonicalize_value(actual)
    if e is None or a is None:
        return e is None and a is None
    if isinstance(e, bool) or isinstance(a, bool):
        return type(e) is bool and type(a) is bool and e == a
    if isinstance(e, int) or isinstance(a, int):
        return type(e) is int and type(a) is int and e == a
    if isinstance(e, float) and isinstance(a, float):
        if float_tol == 0.0:
            return e == a
        return math.isclose(e, a, rel_tol=float_tol, abs_tol=float_tol)
    return e == a


def compare_parquet_dumps(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    float_tol: float = 0.0,
) -> list[str]:
    """Compare reference (PyArrow) dump against `parqour` dump.

    Returns a list of human-readable mismatch descriptions (empty = exact parity).
    """
    errors: list[str] = []
    if expected["num_rows"] != actual["num_rows"]:
        errors.append(
            f"num_rows mismatch: expected={expected['num_rows']} actual={actual['num_rows']}"
        )
    if expected["num_row_groups"] != actual["num_row_groups"]:
        errors.append(
            f"num_row_groups mismatch: expected={expected['num_row_groups']} "
            f"actual={actual['num_row_groups']}"
        )

    exp_cols = {c["name"]: c for c in expected["columns"]}
    act_cols = {c["name"]: c for c in actual["columns"]}
    if not exp_cols:
        errors.append("no supported columns were compared (expected at least 1)")

    exp_skipped = {c["name"] for c in expected.get("skipped_columns", [])}
    act_skipped = {c["name"] for c in actual.get("skipped_columns", [])}
    if exp_skipped != act_skipped:
        errors.append(
            f"skipped_columns mismatch: expected={sorted(exp_skipped)} actual={sorted(act_skipped)}"
        )

    missing = sorted(set(exp_cols) - set(act_cols))
    extra = sorted(set(act_cols) - set(exp_cols))
    if missing:
        errors.append(f"missing columns in parqour: {missing}")
    if extra:
        errors.append(f"unexpected extra columns in parqour: {extra}")

    for name in sorted(set(exp_cols) & set(act_cols)):
        ec = exp_cols[name]
        ac = act_cols[name]
        if ec.get("physical_type") and ac.get("physical_type"):
            if ec["physical_type"] != ac["physical_type"]:
                errors.append(
                    f"column {name!r} physical_type mismatch: "
                    f"expected={ec['physical_type']} actual={ac['physical_type']}"
                )
        ev = ec["values"]
        av = ac["values"]
        if len(ev) != len(av):
            errors.append(
                f"column {name!r} length mismatch: expected={len(ev)} actual={len(av)}"
            )
            continue
        for idx, (x, y) in enumerate(zip(ev, av)):
            if not values_equal(x, y, float_tol=float_tol):
                errors.append(
                    f"column {name!r} row {idx} mismatch: expected={x!r} actual={y!r}"
                )
                break
    return errors


def canonical_geoparquet_rows() -> list[list[dict[str, Any]]]:
    """Canonical 3-row-group STAC-GeoParquet dataset covering #1187 / #1188.

    - RG 0: far-away scenes in 2023 (outside query bbox [-4, -4, 4, 4])
    - RG 1: scenes inside query bbox with NULL `eo:cloud_cover`, NULL `datetime`,
      NULL `platform`, and a high-cloud Landsat scene
    - RG 2 (last row group): matching Sentinel-2 scenes with valid bbox,
      2024 timestamps, and cloud cover <= 20.0
    """
    return [
        # Row Group 0 (pruned by bbox [-4, -4, 4, 4] and by 2024 datetime)
        [
            {
                "id": "rg0_far_jan",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": 50.0, "ymin": 20.0, "xmax": 60.0, "ymax": 30.0},
                "datetime_iso": "2023-01-15T12:00:00Z",
                "eo:cloud_cover": 3.0,
                "platform": "sentinel-2a",
                "red_href": "https://cdn.example/oracle/rg0_far_jan_red.tif",
            },
            {
                "id": "rg0_far_feb",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": 55.0, "ymin": 22.0, "xmax": 65.0, "ymax": 32.0},
                "datetime_iso": "2023-02-15T12:00:00Z",
                "eo:cloud_cover": 8.0,
                "platform": "sentinel-2b",
                "red_href": "https://cdn.example/oracle/rg0_far_feb_red.tif",
            },
        ],
        # Row Group 1 (inside bbox, contains NULL predicates & high cloud)
        [
            {
                "id": "rg1_null_cloud",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": "2024-06-10T12:00:00Z",
                "eo:cloud_cover": None,
                "platform": "sentinel-2a",
                "red_href": "https://cdn.example/oracle/rg1_null_cloud_red.tif",
            },
            {
                "id": "rg1_null_datetime",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": None,
                "eo:cloud_cover": 5.0,
                "platform": None,
                "red_href": "https://cdn.example/oracle/rg1_null_datetime_red.tif",
            },
            {
                "id": "rg1_high_cloud",
                "collection": "landsat-c2-l2",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": "2024-05-01T12:00:00Z",
                "eo:cloud_cover": 85.0,
                "platform": "landsat-9",
                "red_href": "https://cdn.example/oracle/rg1_high_cloud_red.tif",
            },
        ],
        # Row Group 2 (last row group: matches!)
        [
            {
                "id": "rg2_match_mid",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": "2024-07-01T12:00:00Z",
                "eo:cloud_cover": 12.5,
                "platform": "sentinel-2b",
                "red_href": "https://cdn.example/oracle/rg2_match_mid_red.tif",
            },
            {
                "id": "rg2_match_newest",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": "2024-10-15T12:00:00Z",
                "eo:cloud_cover": 4.0,
                "platform": "sentinel-2a",
                "red_href": "https://cdn.example/oracle/rg2_match_newest_red.tif",
            },
            {
                "id": "rg2_match_exact_cloud",
                "collection": "sentinel-2-l2a",
                "bbox": {"xmin": -10.0, "ymin": -10.0, "xmax": 10.0, "ymax": 10.0},
                "datetime_iso": "2024-09-01T12:00:00Z",
                "eo:cloud_cover": 20.0,
                "platform": "sentinel-2a",
                "red_href": "https://cdn.example/oracle/rg2_match_exact_cloud_red.tif",
            },
        ],
    ]


def pair_parquet_dumps(
    parquet_files: list[Path],
    rust_dumps: list[dict[str, Any]],
) -> list[tuple[Path, dict[str, Any]]]:
    """Strictly pair requested Parquet files with Rust dumps (no truncating zip)."""
    if len(parquet_files) != len(rust_dumps):
        raise AssertionError(
            f"parquet dump count mismatch: expected={len(parquet_files)} actual={len(rust_dumps)}"
        )
    paired: list[tuple[Path, dict[str, Any]]] = []
    for expected_path, dump in zip(parquet_files, rust_dumps):
        actual_path = dump.get("path")
        if actual_path is None or Path(actual_path) != expected_path:
            raise AssertionError(
                f"parquet dump path mismatch: expected={expected_path} actual={actual_path!r}"
            )
        paired.append((expected_path, dump))
    return paired


def pair_geoparquet_results(
    queries: list[dict[str, Any]],
    rust_results: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Strictly pair GeoParquet query specs with Rust results (no truncating zip)."""
    if len(queries) != len(rust_results):
        raise AssertionError(
            f"geoparquet result count mismatch: expected={len(queries)} actual={len(rust_results)}"
        )
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for query, result in zip(queries, rust_results):
        if result.get("name") != query["name"]:
            raise AssertionError(
                f"geoparquet result name mismatch: expected={query['name']!r} actual={result.get('name')!r}"
            )
        paired.append((query, result))
    return paired


def default_geoparquet_queries() -> list[dict[str, Any]]:
    """Query matrix exercising bbox, datetime, null-predicate pruning, CQL2, and ordering.

    Note on spatial pruning vs PyArrow statistics: PyArrow does not emit Thrift
    `Statistics.nan_count` for float64 `bbox` columns, so `parqour`
    conservatively withholds spatial RG pruning per PARQUET-2249 (preventing false
    drops of rows with NaN bbox components), while still pruning RG 0 via INT64
    `datetime` statistics and pruning RG 0 + RG 2 via `null_count == 0` on `IS NULL`.
    """
    return [
        {
            "name": "bbox_sorted",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": True,
            "sql_where": "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0",
            "expect_rg_pruned": [],
            "expect_rg_touched": [1, 2],
        },
        {
            "name": "bbox_unsorted",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": False,
            "sql_where": "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0",
            "expect_rg_pruned": [],
            "expect_rg_touched": [1, 2],
        },
        {
            "name": "cloud_lt_20_null_safe",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": True,
            "filter": '"eo:cloud_cover" < 20',
            "sql_where": (
                "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0 "
                'AND "eo:cloud_cover" < 20.0'
            ),
            "expect_rg_pruned": [],
            "expect_rg_touched": [2],
        },
        {
            "name": "cloud_lte_20_and_datetime",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": True,
            "datetime": "2024-06-01T00:00:00Z/2024-12-31T23:59:59Z",
            "filter": '"eo:cloud_cover" <= 20',
            "sql_where": (
                "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0 "
                "AND datetime >= TIMESTAMPTZ '2024-06-01T00:00:00Z' "
                "AND datetime <= TIMESTAMPTZ '2024-12-31T23:59:59Z' "
                'AND "eo:cloud_cover" <= 20.0'
            ),
            "expect_rg_pruned": [0],
            "expect_rg_touched": [1, 2],
        },
        {
            "name": "cloud_is_null",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": True,
            "filter": '"eo:cloud_cover" IS NULL',
            "sql_where": (
                "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0 "
                'AND "eo:cloud_cover" IS NULL'
            ),
            "expect_rg_pruned": [0, 2],
            "expect_rg_touched": [1],
        },
        {
            "name": "platform_sentinel_2a_limit_2",
            "bbox_wgs84": [-4.0, -4.0, 4.0, 4.0],
            "sort_by_datetime": True,
            "datetime": "2024-06-01T00:00:00Z/2024-12-31T23:59:59Z",
            "filter": "platform = 'sentinel-2a'",
            "limit": 2,
            "sql_where": (
                "bbox.xmax >= -4.0 AND bbox.xmin <= 4.0 AND bbox.ymax >= -4.0 AND bbox.ymin <= 4.0 "
                "AND datetime >= TIMESTAMPTZ '2024-06-01T00:00:00Z' "
                "AND datetime <= TIMESTAMPTZ '2024-12-31T23:59:59Z' "
                "AND platform = 'sentinel-2a'"
            ),
            "expect_rg_pruned": [0],
            "expect_rg_touched": [1, 2],
        },
    ]


def _parse_iso_utc(ts: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def evaluate_geoparquet_query_python(
    row_groups: list[list[dict[str, Any]]],
    query: dict[str, Any],
) -> list[str]:
    """SQL-equivalent pure-Python reference evaluator (used as fallback when DuckDB is absent)."""
    q_xmin, q_ymin, q_xmax, q_ymax = query["bbox_wgs84"]
    dt_range = query.get("datetime")
    dt_start = dt_end = None
    if dt_range:
        lo, hi = dt_range.split("/", 1)
        dt_start = _parse_iso_utc(lo)
        dt_end = _parse_iso_utc(hi)

    filt = query.get("filter")
    matched: list[tuple[int, dict[str, Any]]] = []
    row_idx = 0
    for rg in row_groups:
        for row in rg:
            b = row["bbox"]
            if b["xmax"] < q_xmin or b["xmin"] > q_xmax or b["ymax"] < q_ymin or b["ymin"] > q_ymax:
                row_idx += 1
                continue
            if dt_start is not None and dt_end is not None:
                raw_dt = row["datetime_iso"]
                if raw_dt is None:
                    row_idx += 1
                    continue
                t = _parse_iso_utc(raw_dt)
                if not (dt_start <= t <= dt_end):
                    row_idx += 1
                    continue
            if filt == '"eo:cloud_cover" < 20':
                cc = row["eo:cloud_cover"]
                if cc is None or not (cc < 20.0):
                    row_idx += 1
                    continue
            elif filt == '"eo:cloud_cover" <= 20':
                cc = row["eo:cloud_cover"]
                if cc is None or not (cc <= 20.0):
                    row_idx += 1
                    continue
            elif filt == '"eo:cloud_cover" IS NULL':
                if row["eo:cloud_cover"] is not None:
                    row_idx += 1
                    continue
            elif filt == "platform = 'sentinel-2a'":
                if row["platform"] != "sentinel-2a":
                    row_idx += 1
                    continue
            elif filt is not None:
                raise ValueError(f"unsupported fallback filter: {filt}")

            matched.append((row_idx, row))
            row_idx += 1

    if query.get("sort_by_datetime", True):
        # Newest-first, NULLS LAST, preserving file order on ties.
        matched.sort(
            key=lambda item: (
                item[1]["datetime_iso"] is None,
                -(_parse_iso_utc(item[1]["datetime_iso"]).timestamp())
                if item[1]["datetime_iso"] is not None
                else 0.0,
                item[0],
            )
        )

    ids = [row["id"] for _, row in matched]
    limit = query.get("limit")
    if limit is not None:
        ids = ids[:limit]
    return ids


def evaluate_geoparquet_query_duckdb(
    parquet_path: Path,
    query: dict[str, Any],
) -> list[str]:
    """Compute exact expected scene IDs via DuckDB SQL over the full GeoParquet file."""
    import duckdb  # type: ignore[import-not-found]

    escaped = str(parquet_path).replace("'", "''")
    order_clause = (
        "ORDER BY datetime DESC NULLS LAST, row_num ASC"
        if query.get("sort_by_datetime", True)
        else "ORDER BY row_num ASC"
    )
    limit_clause = f" LIMIT {int(query['limit'])}" if query.get("limit") is not None else ""
    sql = (
        "WITH numbered AS ("
        f"  SELECT *, row_number() OVER () AS row_num FROM read_parquet('{escaped}')"
        ") "
        f"SELECT id FROM numbered WHERE {query['sql_where']} {order_clause}{limit_clause}"
    )
    rows = duckdb.sql(sql).fetchall()
    return [r[0] for r in rows]


def build_pyarrow_parquet_fixtures(out_dir: Path) -> list[Path]:
    """Generate PyArrow Parquet fixtures covering types, wide ints, nulls, encodings, codecs."""
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    paths: list[Path] = []

    # 1. Wide integers (> 2^53), signed/unsigned, floats (incl. NaN/Inf), strings, binary,
    #    booleans, and interleaved + all-null row groups.
    schema = pa.schema(
        [
            pa.field("b", pa.bool_(), nullable=True),
            pa.field("i32", pa.int32(), nullable=True),
            pa.field("u32", pa.uint32(), nullable=True),
            pa.field("i64", pa.int64(), nullable=True),
            pa.field("u64", pa.uint64(), nullable=True),
            pa.field("f32", pa.float32(), nullable=True),
            pa.field("f64", pa.float64(), nullable=True),
            pa.field("s", pa.string(), nullable=True),
            pa.field("bin", pa.binary(), nullable=True),
        ]
    )
    rg0 = pa.table(
        {
            "b": pa.array([True, None, False, True], type=pa.bool_()),
            "i32": pa.array([-2147483648, None, 0, 2147483647], type=pa.int32()),
            "u32": pa.array([0, 42, None, 4294967295], type=pa.uint32()),
            "i64": pa.array(
                [-(1 << 63), 9007199254740993, None, (1 << 63) - 1],
                type=pa.int64(),
            ),
            "u64": pa.array(
                [0, 9007199254740993, (1 << 63) + 123, (1 << 64) - 1],
                type=pa.uint64(),
            ),
            "f32": pa.array([-1.5, float("nan"), None, 3.25], type=pa.float32()),
            "f64": pa.array(
                [float("-inf"), 1e18 + 0.25, float("inf"), None],
                type=pa.float64(),
            ),
            "s": pa.array(["alpha", None, "", "sentinel-2a"], type=pa.string()),
            "bin": pa.array([b"\x00\x01\xff", None, b"", b"PAR1"], type=pa.binary()),
        },
        schema=schema,
    )
    rg1_all_null = pa.table(
        {
            "b": pa.array([None, None], type=pa.bool_()),
            "i32": pa.array([None, None], type=pa.int32()),
            "u32": pa.array([None, None], type=pa.uint32()),
            "i64": pa.array([None, None], type=pa.int64()),
            "u64": pa.array([None, None], type=pa.uint64()),
            "f32": pa.array([None, None], type=pa.float32()),
            "f64": pa.array([None, None], type=pa.float64()),
            "s": pa.array([None, None], type=pa.string()),
            "bin": pa.array([None, None], type=pa.binary()),
        },
        schema=schema,
    )

    wide_path = out_dir / "pyarrow_wide_ints_and_nulls.parquet"
    with pq.ParquetWriter(wide_path, schema, compression="snappy") as writer:
        writer.write_table(rg0)
        writer.write_table(rg1_all_null)
    paths.append(wide_path)

    # 2. Compression & encoding matrix (PLAIN, RLE_DICTIONARY, DataPageV2, codecs).
    enc_table = pa.table(
        {
            "k": pa.array(["a", "b", "a", "c", None, "a", "b", "c"], type=pa.string()),
            "v_i64": pa.array(
                [10, 20, 30, 40, None, 9007199254740995, -9007199254740995, 0],
                type=pa.int64(),
            ),
            "flag": pa.array([True, False, True, True, False, None, False, True], type=pa.bool_()),
        }
    )
    for codec, page_ver, use_dict in [
        ("none", "1.0", False),
        ("snappy", "1.0", True),
        ("gzip", "1.0", True),
        ("zstd", "2.0", True),
        ("brotli", "2.0", False),
    ]:
        p = out_dir / f"pyarrow_{codec}_v{page_ver.replace('.', '')}_dict{int(use_dict)}.parquet"
        pq.write_table(
            enc_table,
            p,
            compression=codec,
            use_dictionary=use_dict,
            data_page_version=page_ver,
        )
        paths.append(p)

    return paths


def build_pyarrow_geoparquet_3rg_fixture(out_path: Path) -> Path:
    """Build a 3-row-group STAC-GeoParquet 1.1.0 fixture using PyArrow."""
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    bbox_type = pa.struct(
        [
            pa.field("xmin", pa.float64(), nullable=False),
            pa.field("ymin", pa.float64(), nullable=False),
            pa.field("xmax", pa.float64(), nullable=False),
            pa.field("ymax", pa.float64(), nullable=False),
        ]
    )
    assets_type = pa.struct(
        [
            pa.field(
                "red",
                pa.struct([pa.field("href", pa.string(), nullable=False)]),
                nullable=False,
            )
        ]
    )
    geo_meta = json.dumps(
        {
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": {
                        "id": {"authority": "OGC", "code": "CRS84"},
                        "name": "WGS 84 (CRS84)",
                    },
                    "bbox": [-10.0, -10.0, 65.0, 32.0],
                }
            },
        }
    )
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("collection", pa.string(), nullable=False),
            pa.field("geometry", pa.binary(), nullable=False),
            pa.field("bbox", bbox_type, nullable=False),
            pa.field("datetime", pa.timestamp("ms", tz="UTC"), nullable=True),
            pa.field("eo:cloud_cover", pa.float64(), nullable=True),
            pa.field("platform", pa.string(), nullable=True),
            pa.field("assets", assets_type, nullable=False),
            # Unprojected 80 KiB uncompressed padding column per row group so each RG exceeds
            # SPECULATIVE_FOOTER_BYTES (64 KiB) and real ranged I/O pruning is exercised.
            pa.field("pad_blob", pa.binary(), nullable=False),
        ],
        metadata={b"geo": geo_meta.encode("utf-8")},
    )

    row_groups = canonical_geoparquet_rows()
    with pq.ParquetWriter(
        out_path,
        schema,
        compression="none",
        use_dictionary=False,
        write_statistics=True,
    ) as writer:
        for rg_idx, rg in enumerate(row_groups):
            # Give the first row in each RG an 80 KiB payload so each RG spans > 80 KiB on disk.
            pad_blobs = [
                bytes([0xA0 + rg_idx]) * (80 * 1024 if i == 0 else 16)
                for i in range(len(rg))
            ]
            tbl = pa.table(
                {
                    "id": pa.array([r["id"] for r in rg], type=pa.string()),
                    "collection": pa.array([r["collection"] for r in rg], type=pa.string()),
                    "geometry": pa.array(
                        [
                            wkb_polygon_from_bbox(
                                r["bbox"]["xmin"],
                                r["bbox"]["ymin"],
                                r["bbox"]["xmax"],
                                r["bbox"]["ymax"],
                            )
                            for r in rg
                        ],
                        type=pa.binary(),
                    ),
                    "bbox": pa.array([r["bbox"] for r in rg], type=bbox_type),
                    "datetime": pa.array(
                        [
                            _parse_iso_utc(r["datetime_iso"]) if r["datetime_iso"] else None
                            for r in rg
                        ],
                        type=pa.timestamp("ms", tz="UTC"),
                    ),
                    "eo:cloud_cover": pa.array(
                        [r["eo:cloud_cover"] for r in rg], type=pa.float64()
                    ),
                    "platform": pa.array([r["platform"] for r in rg], type=pa.string()),
                    "assets": pa.array(
                        [{"red": {"href": r["red_href"]}} for r in rg],
                        type=assets_type,
                    ),
                    "pad_blob": pa.array(pad_blobs, type=pa.binary()),
                },
                schema=schema,
            )
            writer.write_table(tbl)
    return out_path


def dump_with_pyarrow(parquet_path: Path) -> dict[str, Any]:
    """Read a Parquet file with PyArrow and emit the same normalized JSON schema as Rust."""
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(parquet_path)
    table = pf.read()
    meta = pf.metadata
    schema = meta.schema

    # Map top-level scalar columns (skipping repeated/list columns and unsupported INT96,
    # matching parquet_oracle_dump).
    columns = []
    skipped_columns = []
    for col_idx in range(len(schema)):
        col_schema = schema.column(col_idx)
        if col_schema.max_repetition_level > 0:
            continue
        path = col_schema.path
        if col_schema.physical_type == "INT96":
            skipped_columns.append(
                {
                    "name": path,
                    "physical_type": col_schema.physical_type,
                    "reason": "INT96 is excluded from the flat comparison",
                }
            )
            continue
        if "." in path:
            # Nested struct leaf; extract via dotted field walk.
            parts = path.split(".")
            arr = table[parts[0]].combine_chunks()
            for part in parts[1:]:
                arr = arr.field(part)
        else:
            arr = table[path].combine_chunks()

        # Convert Arrow timestamp/date values to raw physical int64/int32 so they
        # match parqour's raw physical integer representation.
        if pa.types.is_timestamp(arr.type):
            arr = arr.cast(pa.int64())
        elif pa.types.is_date32(arr.type):
            arr = arr.cast(pa.int32())
        elif pa.types.is_time32(arr.type):
            arr = arr.cast(pa.int32())
        elif pa.types.is_time64(arr.type):
            arr = arr.cast(pa.int64())

        raw_vals = arr.to_pylist()
        norm_vals = [canonicalize_value(v) for v in raw_vals]
        columns.append(
            {
                "name": path,
                "physical_type": col_schema.physical_type,
                "values": norm_vals,
            }
        )

    return {
        "path": str(parquet_path),
        "num_rows": meta.num_rows,
        "num_row_groups": meta.num_row_groups,
        "columns": columns,
        "skipped_columns": skipped_columns,
    }


def run_rust_parquet_dump(parquet_paths: list[Path]) -> list[dict[str, Any]]:
    """Invoke `parqour`'s `parquet_oracle_dump` example on one or more files.

    The example ships with the external `parqour` repo, so it is run from a checkout of it
    (`PARQOUR_DIR`, default: a sibling `../parqour` directory).
    """
    parqour_dir = Path(
        os.environ.get("PARQOUR_DIR", REPO_ROOT.parent / "parqour")
    )
    # v2 omits file names. Run one input per invocation to preserve path identity.
    dumps = []
    for path in parquet_paths:
        proc = subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--locked",
                "--example",
                "parquet_oracle_dump",
                "--",
                "--mode",
                "v2",
                str(path.resolve()),
            ],
            cwd=parqour_dir,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        dumps.append(flatten_parqour_dump(path, json.loads(proc.stdout)))
    return dumps


def _physical_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if "bytes_hex" in value:
        return bytes.fromhex(value["bytes_hex"])
    for key, fmt, size in (("f32_bits", "<f", 4), ("f64_bits", "<d", 8)):
        if key in value:
            return struct.unpack(fmt, value[key].to_bytes(size, "little"))[0]
    raise ValueError(f"unexpected Parqour physical value {value!r}")


def flatten_parqour_dump(path: Path, dump: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct flat nullable columns from Parqour v2 dense row-group leaves."""
    if dump.get("schema_version") != 2 or dump.get("ok") is False:
        raise ValueError(f"{path}: {dump.get('error', 'expected a v2 dump')}")
    groups = dump["row_groups"]
    if (
        len(groups) != dump["num_row_groups"]
        or sum(g["num_rows"] for g in groups) != dump["num_rows"]
    ):
        raise ValueError(f"{path}: inconsistent row group counts")
    for i, group in enumerate(groups):
        if group["rg_index"] != i or len(group["leaves"]) != len(dump["leaves"]):
            raise ValueError(f"{path}: inconsistent row group {i}")
    columns, skipped = [], []
    for index, leaf in enumerate(dump["leaves"]):
        if leaf["max_rep_level"]:
            continue
        name = ".".join(leaf["path"])
        physical = leaf["physical_type"]
        if physical == "INT96":
            skipped.append({"name": name, "physical_type": physical})
            continue
        values = []
        for group in groups:
            data = group["leaves"][index]
            if data["path"] != leaf["path"] or data["leaf_index"] != index:
                raise ValueError(f"{path}: unexpected leaf for {name}")
            if not data["ok"]:
                raise ValueError(f"{path}: {name}: {data['error']}")
            levels, dense = data["def_levels"], data["values"]
            present = leaf["max_def_level"]
            if (
                len(levels) != group["num_rows"]
                or any(d < 0 or d > present for d in levels)
                or levels.count(present) != len(dense)
            ):
                raise ValueError(f"{path}: inconsistent definition levels for {name}")
            items = iter(dense)
            values.extend(
                _physical_value(next(items)) if d == present else None for d in levels
            )
        columns.append({"name": name, "physical_type": physical, "values": values})
    return {
        "path": str(path),
        "num_rows": dump["num_rows"],
        "num_row_groups": len(groups),
        "columns": columns,
        "skipped_columns": skipped,
    }


def run_rust_geoparquet_queries(
    parquet_path: Path,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Invoke `cogzilla-catalog`'s `geoparquet_oracle_query` example."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(queries, tmp)
        query_file = Path(tmp.name)
    try:
        cmd = [
            "cargo",
            "run",
            "--quiet",
            "--locked",
            "-p",
            "cogzilla-catalog",
            "--example",
            "geoparquet_oracle_query",
            "--",
            str(parquet_path),
            str(query_file),
        ]
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        query_file.unlink(missing_ok=True)


def detect_git_revision(directory: Path) -> str | None:
    """Return the git HEAD SHA of `directory` if it is inside a git checkout."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def run_oracle(parquet_testing_dir: Path | None = None) -> dict[str, Any]:
    """Run the full PyArrow + DuckDB + Cogzilla reference oracle."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to run the live Parquet reference oracle "
            "(try `uv run --with pyarrow --with duckdb python3 benches/parquet_reference_oracle.py`)"
        ) from exc

    has_duckdb = True
    try:
        import duckdb  # noqa: F401
    except ImportError:
        has_duckdb = False

    report: dict[str, Any] = {
        "parquet_files_checked": [],
        "parquet_testing_revision": None,
        "geoparquet_oracle_engine": "duckdb" if has_duckdb else "python_sql_fallback",
        "geoparquet_queries_checked": [],
    }

    with tempfile.TemporaryDirectory(prefix="parqour_oracle_") as tmp:
        tmp_dir = Path(tmp)

        # 1. PyArrow-generated Parquet fixtures
        parquet_files = build_pyarrow_parquet_fixtures(tmp_dir)

        # Optional Apache parquet-testing corpus files
        if parquet_testing_dir is not None:
            data_dir = (
                parquet_testing_dir / "data"
                if (parquet_testing_dir / "data").is_dir()
                else parquet_testing_dir
            )
            report["parquet_testing_revision"] = detect_git_revision(parquet_testing_dir)
            for fname in APACHE_PARQUET_TESTING_ALLOWLIST:
                candidate = data_dir / fname
                if candidate.is_file():
                    parquet_files.append(candidate)

        rust_dumps = run_rust_parquet_dump(parquet_files)
        for path, rust_dump in pair_parquet_dumps(parquet_files, rust_dumps):
            pa_dump = dump_with_pyarrow(path)
            mismatches = compare_parquet_dumps(pa_dump, rust_dump)
            if mismatches:
                raise AssertionError(
                    f"Parquet oracle mismatch for {path.name}:\n  " + "\n  ".join(mismatches)
                )
            report["parquet_files_checked"].append(
                {
                    "file": path.name,
                    "num_rows": pa_dump["num_rows"],
                    "num_row_groups": pa_dump["num_row_groups"],
                    "num_columns": len(pa_dump["columns"]),
                    "skipped_columns": [c["name"] for c in pa_dump["skipped_columns"]],
                }
            )

        # 2. 3-row-group PyArrow GeoParquet fixture + DuckDB SQL oracle
        geoparquet_path = build_pyarrow_geoparquet_3rg_fixture(
            tmp_dir / "stac_3rg_oracle.parquet"
        )
        queries = default_geoparquet_queries()
        rust_geo = run_rust_geoparquet_queries(geoparquet_path, queries)
        assert rust_geo["num_row_groups"] == 3, f"expected 3 row groups, got {rust_geo}"

        row_groups = canonical_geoparquet_rows()
        for q, got in pair_geoparquet_results(queries, rust_geo["results"]):
            expected_ids = (
                evaluate_geoparquet_query_duckdb(geoparquet_path, q)
                if has_duckdb
                else evaluate_geoparquet_query_python(row_groups, q)
            )
            # Cross-check DuckDB against Python fallback too!
            if has_duckdb:
                py_ids = evaluate_geoparquet_query_python(row_groups, q)
                if expected_ids != py_ids:
                    raise AssertionError(
                        f"Internal oracle divergence on {q['name']}: "
                        f"duckdb={expected_ids} vs python={py_ids}"
                    )

            actual_ids = got["ids"]
            if actual_ids != expected_ids:
                raise AssertionError(
                    f"GeoParquet oracle mismatch on {q['name']}: "
                    f"expected={expected_ids} actual={actual_ids}"
                )
            touched = got["touched_row_groups"]
            for pruned_rg in q.get("expect_rg_pruned", []):
                if pruned_rg in touched:
                    raise AssertionError(
                        f"GeoParquet pruning regression on {q['name']}: "
                        f"RG {pruned_rg} was read (touched={touched})"
                    )
            for req_rg in q.get("expect_rg_touched", []):
                if req_rg not in touched:
                    raise AssertionError(
                        f"GeoParquet positive-control failure on {q['name']}: "
                        f"expected RG {req_rg} to be read, but touched={touched}"
                    )
            report["geoparquet_queries_checked"].append(
                {
                    "name": q["name"],
                    "ids": actual_ids,
                    "touched_row_groups": touched,
                }
            )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet-testing-dir",
        type=Path,
        default=None,
        help="Optional path to a local checkout of https://github.com/apache/parquet-testing",
    )
    args = parser.parse_args(argv)
    report = run_oracle(parquet_testing_dir=args.parquet_testing_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
