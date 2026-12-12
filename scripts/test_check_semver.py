#!/usr/bin/env python3
"""Unit tests for scripts/check_semver.py."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import subprocess
import unittest

from scripts.check_semver import (
    DEFAULT_BASELINE_REV,
    PINNED_CARGO_SEMVER_CHECKS_VERSION,
    REPO_ROOT,
    SemverError,
    build_semver_commands,
    main,
    resolve_packages,
    run_semver_checks,
)


class BuildSemverCommandsTest(unittest.TestCase):
    def test_default_matrix_uses_pinned_baseline_rev_and_exact_feature_configs(self) -> None:
        commands = build_semver_commands()
        self.assertEqual(len(commands), 6)

        expected = [
            (
                "cogzilla-tiler",
                "default",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-tiler",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--default-features",
                ),
            ),
            (
                "cogzilla-tiler",
                "slim",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-tiler",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--only-explicit-features",
                ),
            ),
            (
                "cogzilla-tiler",
                "slim-native-io",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-tiler",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--only-explicit-features",
                    "--features",
                    "native-io",
                ),
            ),
            (
                "cogzilla-api",
                "default",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-api",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--default-features",
                ),
            ),
            (
                "cogzilla-api",
                "slim",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-api",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--only-explicit-features",
                ),
            ),
            (
                "cogzilla-api",
                "slim-tower",
                (
                    "cargo",
                    "semver-checks",
                    "check-release",
                    "--package",
                    "cogzilla-api",
                    "--baseline-rev",
                    DEFAULT_BASELINE_REV,
                    "--only-explicit-features",
                    "--features",
                    "tower",
                ),
            ),
        ]
        self.assertEqual(
            [(c.crate, c.profile, c.argv) for c in commands],
            expected,
        )

    def test_baseline_version_mode(self) -> None:
        commands = build_semver_commands(
            packages=["cogzilla-api"],
            baseline_version="0.14.0",
        )
        self.assertEqual(len(commands), 3)
        for cmd in commands:
            self.assertIn("--baseline-version", cmd.argv)
            idx = cmd.argv.index("--baseline-version")
            self.assertEqual(cmd.argv[idx + 1], "0.14.0")
            self.assertNotIn("--baseline-rev", cmd.argv)

    def test_custom_baseline_rev_manifest_and_release_type(self) -> None:
        commands = build_semver_commands(
            packages=["cogzilla-tiler"],
            profiles=["slim-native-io"],
            baseline_rev="v0.14.0",
            release_type="minor",
            manifest_path=Path("/workspace/Cargo.toml"),
        )
        self.assertEqual(len(commands), 1)
        self.assertEqual(
            commands[0].argv,
            (
                "cargo",
                "semver-checks",
                "check-release",
                "--package",
                "cogzilla-tiler",
                "--manifest-path",
                "/workspace/Cargo.toml",
                "--baseline-rev",
                "v0.14.0",
                "--only-explicit-features",
                "--features",
                "native-io",
                "--release-type",
                "minor",
            ),
        )

    def test_rejects_both_baseline_rev_and_version(self) -> None:
        with self.assertRaisesRegex(SemverError, "Cannot specify both"):
            build_semver_commands(
                baseline_rev="origin/main",
                baseline_version="0.14.0",
            )

    def test_rejects_empty_baselines(self) -> None:
        with self.assertRaisesRegex(SemverError, "--baseline-rev cannot be empty"):
            build_semver_commands(baseline_rev="   ")
        with self.assertRaisesRegex(SemverError, "--baseline-version cannot be empty"):
            build_semver_commands(baseline_version="")

    def test_rejects_invalid_release_type(self) -> None:
        with self.assertRaisesRegex(SemverError, "Invalid --release-type"):
            build_semver_commands(release_type="pre")

    def test_resolve_packages_strict_vs_filter(self) -> None:
        self.assertEqual(
            resolve_packages(["cogzilla-api,cogzilla-tiler"]),
            ("cogzilla-tiler", "cogzilla-api"),
        )
        with self.assertRaisesRegex(SemverError, "Unsupported crate"):
            resolve_packages(["cogzilla-raster"])

        self.assertEqual(
            resolve_packages(["cogzilla-raster,cogzilla-api"], ignore_unknown=True),
            ("cogzilla-api",),
        )
        self.assertEqual(
            resolve_packages(["cogzilla-raster,cogzilla-tiff"], ignore_unknown=True),
            (),
        )

    def test_unknown_profile_rejected(self) -> None:
        with self.assertRaisesRegex(SemverError, "Unknown feature profile"):
            build_semver_commands(
                packages=["cogzilla-tiler"],
                profiles=["slim-tower"],
            )


class RunSemverChecksTest(unittest.TestCase):
    def test_dry_run_does_not_invoke_runner(self) -> None:
        commands = build_semver_commands(baseline_rev="origin/main")
        invoked: list[list[str]] = []

        def fail_if_called(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            invoked.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            executed = run_semver_checks(
                commands, dry_run=True, runner=fail_if_called
            )

        self.assertEqual(invoked, [])
        self.assertEqual(len(executed), 6)
        output = buf.getvalue()
        self.assertIn("[dry-run] cogzilla-tiler (default:", output)
        self.assertIn("--only-explicit-features --features native-io", output)
        self.assertIn("--only-explicit-features --features tower", output)

    def test_runner_executes_all_commands_in_order(self) -> None:
        commands = build_semver_commands(
            packages=["cogzilla-tiler"], baseline_version="0.14.0"
        )
        recorded: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            recorded.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            executed = run_semver_checks(commands, runner=fake_runner)

        self.assertEqual(len(executed), 3)
        self.assertEqual(recorded, [list(c.argv) for c in commands])
        self.assertIn("OK: all 3 semver check(s) passed.", buf.getvalue())

    def test_runner_propagates_nonzero_exit_as_semver_error(self) -> None:
        commands = build_semver_commands(packages=["cogzilla-api"])

        def failing_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            rc = 1 if "--features" in cmd else 0
            return subprocess.CompletedProcess(cmd, rc)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaisesRegex(
                SemverError,
                r"cargo-semver-checks failed for cogzilla-api \(profile='slim-tower', exit 1\)",
            ):
                run_semver_checks(commands, runner=failing_runner)

    def test_cli_dry_run_and_filter_packages_skip(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--baseline-version", "0.14.0", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("Dry run complete: 6 semver check command(s) planned.", buf.getvalue())

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = main(["--filter-packages", "cogzilla-raster,cogzilla-tiff", "--dry-run"])
        self.assertEqual(rc2, 0)
        self.assertIn("No semver-checked crates selected; skipping.", buf2.getvalue())

    def test_standalone_wave_is_semver_noop_while_tiler_and_api_still_checked(self) -> None:
        standalone = (
            "cogzilla-lz4,cogzilla-raster,cogzilla-rt,cogzilla-codec,cogzilla-proj,"
            "cogzilla-kernel,cogzilla-parquet,cogzilla-pmtiles,cogzilla-tiff,"
            "cogzilla-tms,cogzilla-zarr"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--filter-packages", standalone, "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("No semver-checked crates selected; skipping.", buf.getvalue())

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = main(["--filter-packages", f"{standalone},cogzilla-tiler", "--dry-run"])
        self.assertEqual(rc2, 0)
        self.assertIn("Dry run complete: 3 semver check command(s) planned.", buf2.getvalue())

        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            rc3 = main(["--filter-packages", f"{standalone},cogzilla-api", "--dry-run"])
        self.assertEqual(rc3, 0)
        self.assertIn("Dry run complete: 3 semver check command(s) planned.", buf3.getvalue())

    def test_workflow_pins_matching_cargo_semver_checks_version(self) -> None:
        workflow = (REPO_ROOT / ".github" / "workflows" / "publish-crates.yml").read_text(
            encoding="utf-8"
        )
        expected_pin = f"cargo-semver-checks@{PINNED_CARGO_SEMVER_CHECKS_VERSION}"
        self.assertIn(
            expected_pin,
            workflow,
            f"Expected {expected_pin!r} in .github/workflows/publish-crates.yml",
        )


if __name__ == "__main__":
    unittest.main()
