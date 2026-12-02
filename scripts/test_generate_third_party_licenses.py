#!/usr/bin/env python3
"""Unit tests for scripts/generate_third_party_licenses.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import generate_third_party_licenses as gen


class TestGenerateThirdPartyLicenses(unittest.TestCase):
    def test_server_bundle_includes_vendored_native_crates_and_ijg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "THIRD-PARTY-LICENSES.txt"
            rc = gen.main(["--package", "cogzilla-server", "--output", str(out)])
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")

            for crate in (
                "mozjpeg-sys",
                "libwebp-sys",
                "zstd-sys",
                "libdeflate-sys",
                "libmimalloc-sys",
                "ring",
            ):
                self.assertIn(f"\n{crate} ", text, f"Missing crate section for {crate}")

            self.assertIn("Independent JPEG Group", text)
            self.assertIn("libdeflate/COPYING", text)
            self.assertIn("vendor/COPYING", text)
            self.assertIn("LICENSE-BoringSSL", text)

    def test_wasm_bundle_excludes_native_sys_crates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "THIRD-PARTY-LICENSES.txt"
            rc = gen.main(
                [
                    "--package",
                    "cogzilla-wasm",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--output",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")
            self.assertIn("wasm-bindgen", text)
            self.assertNotIn("\nmozjpeg-sys ", text)
            self.assertNotIn("\nlibmimalloc-sys ", text)


if __name__ == "__main__":
    unittest.main()
