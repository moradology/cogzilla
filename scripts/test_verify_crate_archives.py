"""Regression tests for normalized manifests in published crate archives."""

import unittest
from unittest.mock import patch

from scripts.verify_crate_archives import check_normalized_manifest


class NormalizedManifestTest(unittest.TestCase):
    def test_multiline_strings_cannot_supply_version(self):
        for opening, closing in (
            ('description = """', '"""'),
            ("description = '''", "'''"),
            ('"description" = """', '"""'),
            ('authors = ["""', '"""]'),
            (r'description = """abc""\n"', '"""'),
        ):
            manifest = f"""[package]
version = "0.15.0"
{opening}
version = "0.16.0"
{closing}
license = "MIT"
readme = "README.md"
"""
            expected = ['missing or incorrect [package].version, expected "0.16.0"']
            with self.subTest(opening=opening):
                self.assertEqual(check_normalized_manifest("demo", "0.16.0", manifest), expected)
                with patch("scripts.verify_crate_archives.tomllib", None):
                    self.assertEqual(check_normalized_manifest("demo", "0.16.0", manifest), expected)

    def test_other_tables_cannot_supply_package_fields(self):
        manifest = """
[package]
name = "demo"
version = "0.15.0"
license = "Apache-2.0"
# readme = "README.md"

[package.metadata.docs]
license = "MIT"
readme = "README.md"

[dependencies.other]
version = "0.16.0"
"""
        errors = check_normalized_manifest("demo", "0.16.0", manifest)
        self.assertEqual(len(errors), 3)
        for key in ("version", "license", "readme"):
            self.assertTrue(any(f"[package].{key}" in error for error in errors))

    def test_valid_package_and_path_dependency(self):
        manifest = """
[package]
name = "demo"
version = "0.16.0"
license = "MIT"
readme = "README.md"

[lib]
path = "src/lib.rs"
"""
        self.assertEqual(check_normalized_manifest("demo", "0.16.0", manifest), [])
        manifest += '\n[dependencies.other]\npath = "../other"\n'
        errors = check_normalized_manifest("demo", "0.16.0", manifest)
        self.assertEqual(len(errors), 1)
        self.assertIn("unnormalized path dependency", errors[0])
