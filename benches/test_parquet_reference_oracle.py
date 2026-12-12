#!/usr/bin/env python3
"""Unit and integration tests for `benches/parquet_reference_oracle.py` (#1021)."""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parquet_reference_oracle as oracle  # noqa: E402

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


class ParquetOracleComparisonTests(unittest.TestCase):
    def test_parqour_v2_preserves_null_slots_bits_and_group_order(self) -> None:
        leaf = {
            "leaf_index": 0,
            "path": ["x"],
            "max_rep_level": 0,
            "max_def_level": 1,
            "physical_type": "DOUBLE",
        }
        data = {
            **leaf,
            "ok": True,
            "def_levels": [0, 1],
            "values": [{"f64_bits": 1 << 63}],
        }
        groups = [
            {"rg_index": 0, "num_rows": 2, "leaves": [data]},
            {
                "rg_index": 1,
                "num_rows": 1,
                "leaves": [{**data, "def_levels": [1], "values": [{"f64_bits": 0}]}],
            },
        ]
        dump = {
            "schema_version": 2,
            "num_rows": 3,
            "num_row_groups": 2,
            "leaves": [leaf],
            "row_groups": groups,
        }
        result = oracle.flatten_parqour_dump(Path("test.parquet"), dump)
        values = result["columns"][0]["values"]
        self.assertEqual(values, [None, -0.0, 0.0])
        self.assertEqual(math.copysign(1, values[1]), -1)
        data["values"] = []
        with self.assertRaisesRegex(ValueError, "definition levels"):
            oracle.flatten_parqour_dump(Path("test.parquet"), dump)
        data.update(ok=False, error="decode failed")
        with self.assertRaisesRegex(ValueError, "decode failed"):
            oracle.flatten_parqour_dump(Path("test.parquet"), dump)

    def test_wide_integers_above_2_pow_53_compared_exact(self) -> None:
        a = 9_007_199_254_740_992  # 2^53
        b = 9_007_199_254_740_993  # 2^53 + 1 (identical in f64!)
        self.assertTrue(oracle.values_equal(a, a))
        self.assertFalse(oracle.values_equal(a, b))
        # Negative control: int vs float must NEVER match (prevents f64 rounding masking wide ints).
        self.assertFalse(oracle.values_equal(b, float(a)))
        self.assertFalse(oracle.values_equal(1, 1.0))
        self.assertTrue(oracle.values_equal((1 << 64) - 1, (1 << 64) - 1))
        self.assertFalse(oracle.values_equal((1 << 64) - 1, (1 << 64) - 2))

    def test_strict_pairing_rejects_count_and_name_mismatches(self) -> None:
        p1, p2 = Path("/tmp/a.parquet"), Path("/tmp/b.parquet")
        with self.assertRaises(AssertionError):
            oracle.pair_parquet_dumps([p1, p2], [{"path": str(p1)}])
        with self.assertRaises(AssertionError):
            oracle.pair_parquet_dumps([p1], [{"path": str(p2)}])
        self.assertEqual(
            len(oracle.pair_parquet_dumps([p1], [{"path": str(p1)}])),
            1,
        )

        q1, q2 = {"name": "q1"}, {"name": "q2"}
        with self.assertRaises(AssertionError):
            oracle.pair_geoparquet_results([q1, q2], [{"name": "q1"}])
        with self.assertRaises(AssertionError):
            oracle.pair_geoparquet_results([q1], [{"name": "q2"}])
        self.assertEqual(
            len(oracle.pair_geoparquet_results([q1], [{"name": "q1"}])),
            1,
        )

    def test_compare_parquet_dumps_requires_supported_columns_and_matches_skipped(self) -> None:
        empty_cols = {
            "num_rows": 2,
            "num_row_groups": 1,
            "columns": [],
            "skipped_columns": [{"name": "ts_int96", "physical_type": "INT96"}],
        }
        errs = oracle.compare_parquet_dumps(empty_cols, empty_cols)
        self.assertTrue(any("no supported columns" in e for e in errs))

        with_skipped = {
            "num_rows": 2,
            "num_row_groups": 1,
            "columns": [{"name": "id", "physical_type": "INT32", "values": [1, 2]}],
            "skipped_columns": [{"name": "ts_int96", "physical_type": "INT96"}],
        }
        self.assertEqual(oracle.compare_parquet_dumps(with_skipped, with_skipped), [])
        mismatched_skipped = {**with_skipped, "skipped_columns": []}
        errs_skip = oracle.compare_parquet_dumps(with_skipped, mismatched_skipped)
        self.assertTrue(any("skipped_columns mismatch" in e for e in errs_skip))

    def test_nan_inf_null_and_bytes_canonicalization(self) -> None:
        self.assertTrue(oracle.values_equal(float("nan"), {"__float__": "NaN"}))
        self.assertTrue(oracle.values_equal(float("inf"), {"__float__": "Inf"}))
        self.assertTrue(oracle.values_equal(float("-inf"), {"__float__": "-Inf"}))
        self.assertFalse(oracle.values_equal(float("inf"), float("-inf")))
        self.assertTrue(oracle.values_equal(None, None))
        self.assertFalse(oracle.values_equal(None, 0))
        self.assertFalse(oracle.values_equal(True, 1))
        self.assertTrue(oracle.values_equal(b"\x00\xff", {"__bytes_hex__": "00ff"}))
        self.assertFalse(oracle.values_equal(b"\x00\xff", {"__bytes_hex__": "00fe"}))

    def test_compare_parquet_dumps_detects_value_null_and_schema_mismatches(self) -> None:
        ref = {
            "num_rows": 3,
            "num_row_groups": 1,
            "columns": [
                {"name": "id", "physical_type": "INT64", "values": [1, None, 9007199254740993]},
                {"name": "score", "physical_type": "DOUBLE", "values": [1.5, {"__float__": "NaN"}, 2.5]},
            ],
        }
        self.assertEqual(oracle.compare_parquet_dumps(ref, ref), [])

        wrong_val = {
            **ref,
            "columns": [
                {"name": "id", "physical_type": "INT64", "values": [1, None, 9007199254740992]},
                ref["columns"][1],
            ],
        }
        errs = oracle.compare_parquet_dumps(ref, wrong_val)
        self.assertEqual(len(errs), 1)
        self.assertIn("row 2 mismatch", errs[0])

        wrong_null = {
            **ref,
            "columns": [
                {"name": "id", "physical_type": "INT64", "values": [1, 0, 9007199254740993]},
                ref["columns"][1],
            ],
        }
        errs_null = oracle.compare_parquet_dumps(ref, wrong_null)
        self.assertEqual(len(errs_null), 1)
        self.assertIn("row 1 mismatch", errs_null[0])

    def test_wkb_polygon_encoding_header_and_ring(self) -> None:
        wkb = oracle.wkb_polygon_from_bbox(-10.0, -5.0, 10.0, 5.0)
        byte_order, geom_type, num_rings, num_pts = struct.unpack("<BIII", wkb[:13])
        self.assertEqual((byte_order, geom_type, num_rings, num_pts), (1, 3, 1, 5))
        self.assertEqual(len(wkb), 13 + 5 * 16)

    def test_geoparquet_python_reference_null_safety_and_ordering(self) -> None:
        rgs = oracle.canonical_geoparquet_rows()
        self.assertEqual(len(rgs), 3)
        by_name = {q["name"]: q for q in oracle.default_geoparquet_queries()}

        # Sorted bbox query skips RG 0 and places NULL datetime last.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["bbox_sorted"]),
            [
                "rg2_match_newest",
                "rg2_match_exact_cloud",
                "rg2_match_mid",
                "rg1_null_cloud",
                "rg1_high_cloud",
                "rg1_null_datetime",
            ],
        )
        # Unsorted preserves file order across RG 1 -> RG 2.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["bbox_unsorted"]),
            [
                "rg1_null_cloud",
                "rg1_null_datetime",
                "rg1_high_cloud",
                "rg2_match_mid",
                "rg2_match_newest",
                "rg2_match_exact_cloud",
            ],
        )
        # NULL cloud_cover must NOT match `< 20`; RG 2 matches + RG 1 null-datetime (cloud=5.0) match.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["cloud_lt_20_null_safe"]),
            ["rg2_match_newest", "rg2_match_mid", "rg1_null_datetime"],
        )
        # Datetime + cloud_cover <= 20 excludes NULL datetime & NULL cloud_cover, includes exact 20.0.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["cloud_lte_20_and_datetime"]),
            ["rg2_match_newest", "rg2_match_exact_cloud", "rg2_match_mid"],
        )
        # IS NULL selects only rg1_null_cloud.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["cloud_is_null"]),
            ["rg1_null_cloud"],
        )
        # Limit 2 with platform='sentinel-2a' + 2024 datetime returns top 2 newest from RG 2.
        self.assertEqual(
            oracle.evaluate_geoparquet_query_python(rgs, by_name["platform_sentinel_2a_limit_2"]),
            ["rg2_match_newest", "rg2_match_exact_cloud"],
        )

    @unittest.skipUnless(HAS_PYARROW and HAS_DUCKDB, "requires pyarrow and duckdb")
    def test_duckdb_matches_python_reference_on_pyarrow_3rg_fixture(self) -> None:
        rgs = oracle.canonical_geoparquet_rows()
        with tempfile.TemporaryDirectory(prefix="cogzilla_test_duckdb_") as tmp:
            path = oracle.build_pyarrow_geoparquet_3rg_fixture(Path(tmp) / "fixture.parquet")
            for q in oracle.default_geoparquet_queries():
                with self.subTest(query=q["name"]):
                    duck_ids = oracle.evaluate_geoparquet_query_duckdb(path, q)
                    py_ids = oracle.evaluate_geoparquet_query_python(rgs, q)
                    self.assertEqual(duck_ids, py_ids)


if __name__ == "__main__":
    unittest.main()
