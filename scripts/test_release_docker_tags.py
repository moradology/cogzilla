#!/usr/bin/env python3
"""Unit tests for scripts/release_docker_tags.py."""

from __future__ import annotations

import unittest

from scripts.release_docker_tags import compute_floating_tags, parse_stable_semver


class ParseStableSemverTest(unittest.TestCase):
    def test_valid_stable_tags(self) -> None:
        self.assertEqual(parse_stable_semver("v0.0.0"), (0, 0, 0))
        self.assertEqual(parse_stable_semver("v0.12.1"), (0, 12, 1))
        self.assertEqual(parse_stable_semver("v1.10.23"), (1, 10, 23))
        self.assertEqual(parse_stable_semver("  v0.14.0\n"), (0, 14, 0))

    def test_rejects_prerelease_and_non_semver(self) -> None:
        for tag in (
            "v0.15.0-rc.1",
            "v0.15.0-alpha.0",
            "v0.15.0+build.1",
            "v0.15",
            "0.15.0",
            "v01.2.3",
            "v0.02.3",
            "v0.2.03",
            "release-0.14.0",
            "",
        ):
            with self.subTest(tag=tag):
                self.assertIsNone(parse_stable_semver(tag))


class ComputeFloatingTagsTest(unittest.TestCase):
    def test_lower_patch_does_not_overwrite_minor_or_latest(self) -> None:
        tags = ["v0.10.0", "v0.10.1", "v0.12.0", "v0.12.1"]
        self.assertEqual(compute_floating_tags("v0.12.0", tags), (False, False))
        self.assertEqual(compute_floating_tags("v0.10.0", tags), (False, False))

    def test_highest_patch_of_highest_minor_updates_both(self) -> None:
        tags = ["v0.10.0", "v0.10.1", "v0.12.0", "v0.12.1"]
        self.assertEqual(compute_floating_tags("v0.12.1", tags), (True, True))

    def test_backport_updates_minor_but_not_latest(self) -> None:
        tags = ["v0.13.0", "v0.13.1", "v0.14.0"]
        self.assertEqual(compute_floating_tags("v0.13.1", tags), (True, False))

    def test_prerelease_never_steals_floating_tags(self) -> None:
        tags = ["v0.14.0", "v0.15.0-rc.1"]
        self.assertEqual(compute_floating_tags("v0.15.0-rc.1", tags), (False, False))
        # Prerelease also does not block the highest stable release.
        self.assertEqual(compute_floating_tags("v0.14.0", tags), (True, True))

    def test_numeric_semver_comparison_not_lexicographic(self) -> None:
        tags = ["v0.9.9", "v0.10.0"]
        self.assertEqual(compute_floating_tags("v0.10.0", tags), (True, True))
        self.assertEqual(compute_floating_tags("v0.9.9", tags), (True, False))

        patch_tags = ["v0.12.2", "v0.12.10"]
        self.assertEqual(compute_floating_tags("v0.12.10", patch_tags), (True, True))
        self.assertEqual(compute_floating_tags("v0.12.2", patch_tags), (False, False))

    def test_major_version_precedence(self) -> None:
        tags = ["v0.14.0", "v1.0.0"]
        self.assertEqual(compute_floating_tags("v1.0.0", tags), (True, True))
        self.assertEqual(compute_floating_tags("v0.14.0", tags), (True, False))

    def test_single_tag_not_yet_in_list(self) -> None:
        self.assertEqual(compute_floating_tags("v0.1.0", []), (True, True))


if __name__ == "__main__":
    unittest.main()
