#!/usr/bin/env python3
"""Unit tests for scripts/oracle_summary.py and scripts/run_nonvacuous_tests.sh."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import oracle_summary as osum  # noqa: E402


class OracleSummaryTests(unittest.TestCase):
    def test_adversarial_constants_cover_required_edges(self):
        for dim in (1, 2, 3, 7, 8, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 255, 256, 257, 258, 511, 512, 513):
            self.assertIn(dim, osum.ADVERSARIAL_DIMENSIONS)
        self.assertTrue(any(w == 1 and h > 1 for w, h in osum.ADVERSARIAL_SHAPES))
        self.assertTrue(any(h == 1 and w > 1 for w, h in osum.ADVERSARIAL_SHAPES))
        self.assertTrue(any(math.isnan(v) for v in osum.ADVERSARIAL_FLOATS))
        self.assertTrue(any(math.isinf(v) and v > 0 for v in osum.ADVERSARIAL_FLOATS))
        self.assertTrue(any(math.isinf(v) and v < 0 for v in osum.ADVERSARIAL_FLOATS))
        self.assertTrue(any(v == 0.0 and math.copysign(1.0, v) < 0 for v in osum.ADVERSARIAL_FLOATS))
        self.assertIn(float((1 << 24) + 1), osum.ADVERSARIAL_FLOATS)
        self.assertIn(float((1 << 53) - 1), osum.ADVERSARIAL_FLOATS)

    def test_rejects_vacuous_zero_cases_executed(self):
        s = osum.OracleSummary(
            oracle="gdal_resampler",
            reference_version="gdal=3.10.0",
            backend="cpu",
            cases_executed=0,
            cases_skipped=5,
            mismatches=0,
        )
        with self.assertRaises(ValueError):
            osum.validate_oracle_summary(s)

    def test_rejects_mismatches_unless_allowed(self):
        s = osum.OracleSummary(
            oracle="gdal_resampler",
            reference_version="gdal=3.10.0",
            backend="cpu",
            cases_executed=10,
            cases_skipped=0,
            mismatches=2,
        )
        with self.assertRaises(ValueError):
            osum.validate_oracle_summary(s)
        osum.validate_oracle_summary(s, allow_mismatches=True)

    def test_write_summary_and_fixture_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fx = tmp_path / "sample.bin"
            fx.write_bytes(b"cogzilla-fixture")
            digest = osum.compute_fixture_digest([fx])
            self.assertTrue(digest.startswith("sha256:"))

            out = tmp_path / "summary.json"
            s = osum.OracleSummary(
                oracle="test_oracle",
                reference_version="ref=1.0",
                backend="cpu",
                cases_executed=4,
                cases_skipped=0,
                mismatches=0,
                fixture_digest=digest,
                reference_kinds={"gdal_warp": 3, "analytical_r7_quantile": 1},
            )
            osum.write_oracle_summary(out, s, extra={"total": 4})
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["oracle"], "test_oracle")
            self.assertEqual(loaded["cases_executed"], 4)
            self.assertEqual(loaded["fixture_digest"], digest)
            self.assertEqual(loaded["total"], 4)

    def test_cli_fails_on_zero_cases(self):
        rc = osum.main(
            [
                "--oracle",
                "demo",
                "--reference-version",
                "1.0",
                "--backend",
                "cpu",
                "--cases-executed",
                "0",
            ]
        )
        self.assertNotEqual(rc, 0)


class NonVacuousTestRunnerTests(unittest.TestCase):
    SCRIPT = SCRIPTS_DIR / "run_nonvacuous_tests.sh"

    def test_fails_when_zero_tests_passed(self):
        proc = subprocess.run(
            [
                "bash",
                str(self.SCRIPT),
                "python3",
                "-c",
                "print('running 0 tests\\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("0 tests passed", proc.stderr)

    def test_passes_when_at_least_one_test_passed_with_ansi(self):
        proc = subprocess.run(
            [
                "bash",
                str(self.SCRIPT),
                "python3",
                "-c",
                "print('test result: \\x1b[32mok\\x1b[0m. 3 passed; 0 failed; 0 ignored')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        # Note: ANSI around `ok` still strips to `test result: ok. 3 passed;`
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("3 test(s) passed", proc.stdout)

    def test_propagates_nonzero_command_exit(self):
        proc = subprocess.run(
            [
                "bash",
                str(self.SCRIPT),
                "python3",
                "-c",
                "import sys; print('test result: ok. 1 passed; 0 failed'); sys.exit(42)",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 42)


if __name__ == "__main__":
    unittest.main()
