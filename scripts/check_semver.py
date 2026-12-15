#!/usr/bin/env python3
"""Run pinned `cargo-semver-checks` across `cogzilla-tiler` and `cogzilla-api`.

Zero external dependencies (Python 3 standard library only).

Checks both the advertised default feature sets and slim (`--no-default-features`
equivalents via `--only-explicit-features`) configurations for:

  - `cogzilla-tiler`:
      * `default`:        `--default-features`
      * `slim`:           `--only-explicit-features`
      * `slim-native-io`: `--only-explicit-features --features native-io`
  - `cogzilla-api`:
      * `default`:        `--default-features`
      * `slim`:           `--only-explicit-features`
      * `slim-tower`:     `--only-explicit-features --features tower`

Note on feature flags:
    `cargo-semver-checks` defaults to an all-non-unstable feature heuristic when
    no feature flags are passed, and uses `--default-features` /
    `--only-explicit-features` (rather than Cargo's `--no-default-features`) to
    select exact feature sets reproducibly.

Baseline modes:
    - `--baseline-rev <git-rev>`: compare against a pinned Git revision or tag
      (default: `DEFAULT_BASELINE_REV`, used before the first crates.io publish).
    - `--baseline-version <ver>`: compare against a published crates.io version
      (used after `cogzilla-tiler` and `cogzilla-api` are live on crates.io).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

# Keep in sync with `taiki-e/install-action@v2` in `.github/workflows/publish-crates.yml`.
# Building the pinned tool requires Rust >= 1.93. CI pins Rust 1.100.1 for rustdoc JSON compatibility.
PINNED_CARGO_SEMVER_CHECKS_VERSION = "0.51.0"

# Initial pre-crates.io baseline with the agreed public surface for
# `cogzilla-tiler` and `cogzilla-api` (PR #1471 + PR #1474, Part of #1197).
DEFAULT_BASELINE_REV = "feef734794c672b5fa6ae466be2f755593930126"

VALID_RELEASE_TYPES: tuple[str, ...] = ("major", "minor", "patch")


class SemverError(RuntimeError):
    """Raised when semver check configuration or execution fails."""


@dataclass(frozen=True)
class FeatureProfile:
    """A single feature configuration checked for a crate."""

    name: str
    description: str
    default_features: bool
    features: tuple[str, ...] = ()

    def to_cli_args(self) -> list[str]:
        """Return the exact `cargo-semver-checks` feature flags for this profile."""
        if self.default_features:
            args = ["--default-features"]
        else:
            args = ["--only-explicit-features"]
        if self.features:
            args.extend(["--features", ",".join(self.features)])
        return args


@dataclass(frozen=True)
class SemverCheckCommand:
    """A concrete `cargo semver-checks` invocation."""

    crate: str
    profile: str
    description: str
    argv: tuple[str, ...]

    def format_shell(self) -> str:
        return " ".join(shlex.quote(arg) for arg in self.argv)


SEMVER_CHECK_MATRIX: dict[str, tuple[FeatureProfile, ...]] = {
    "cogzilla-tiler": (
        FeatureProfile(
            name="default",
            description=(
                "default features (native, zarr, pmtiles, stac, mosaic, zones, zonal, "
                "parquet, vector, expr-vm, writer, jxl-encode)"
            ),
            default_features=True,
        ),
        FeatureProfile(
            name="slim",
            description="slim --no-default-features (pure-Rust COG core)",
            default_features=False,
        ),
        FeatureProfile(
            name="slim-native-io",
            description="slim --no-default-features --features native-io",
            default_features=False,
            features=("native-io",),
        ),
    ),
    "cogzilla-api": (
        FeatureProfile(
            name="default",
            description="default features (gpu, pgstac, avif-encode, jxl-encode)",
            default_features=True,
        ),
        FeatureProfile(
            name="slim",
            description="slim --no-default-features (CPU-only HTTP core)",
            default_features=False,
        ),
        FeatureProfile(
            name="slim-tower",
            description="slim --no-default-features --features tower",
            default_features=False,
            features=("tower",),
        ),
    ),
}

DEFAULT_PACKAGES: tuple[str, ...] = tuple(SEMVER_CHECK_MATRIX.keys())


def _split_csv_items(raw_items: Sequence[str]) -> list[str]:
    result: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                result.append(stripped)
    return result


def resolve_packages(
    raw_packages: Sequence[str] | None = None,
    *,
    ignore_unknown: bool = False,
) -> tuple[str, ...]:
    """Resolve and validate the ordered list of crates to semver-check.

    When ``ignore_unknown`` is True, crates not in ``SEMVER_CHECK_MATRIX`` are
    dropped instead of raising ``SemverError`` (useful when filtering by a
    broader release subset such as ``RELEASE_PACKAGES``).
    """
    if raw_packages is None:
        return DEFAULT_PACKAGES

    requested = _split_csv_items(raw_packages)
    if not requested:
        return DEFAULT_PACKAGES

    unknown = sorted(set(requested) - set(SEMVER_CHECK_MATRIX))
    if unknown and not ignore_unknown:
        supported = ", ".join(DEFAULT_PACKAGES)
        raise SemverError(
            f"Unsupported crate(s) for semver checks: {', '.join(unknown)} "
            f"(supported: {supported})."
        )

    requested_set = set(requested)
    return tuple(crate for crate in DEFAULT_PACKAGES if crate in requested_set)


def build_semver_commands(
    *,
    packages: Sequence[str] | None = None,
    profiles: Sequence[str] | None = None,
    baseline_rev: str | None = None,
    baseline_version: str | None = None,
    release_type: str | None = None,
    manifest_path: Path | str | None = None,
    ignore_unknown_packages: bool = False,
) -> list[SemverCheckCommand]:
    """Build the ordered list of `cargo semver-checks` commands to run."""
    rev = baseline_rev.strip() if baseline_rev is not None else None
    ver = baseline_version.strip() if baseline_version is not None else None

    if rev is not None and ver is not None:
        raise SemverError(
            "Cannot specify both --baseline-rev and --baseline-version; choose one."
        )
    if rev is not None and not rev:
        raise SemverError("--baseline-rev cannot be empty.")
    if ver is not None and not ver:
        raise SemverError("--baseline-version cannot be empty.")

    if rev is None and ver is None:
        rev = DEFAULT_BASELINE_REV

    if release_type is not None and release_type not in VALID_RELEASE_TYPES:
        raise SemverError(
            f"Invalid --release-type {release_type!r}: "
            f"expected one of {', '.join(VALID_RELEASE_TYPES)}."
        )

    selected_crates = resolve_packages(
        packages, ignore_unknown=ignore_unknown_packages
    )
    if not selected_crates:
        return []

    selected_profiles: set[str] | None = None
    if profiles is not None:
        parsed_profiles = _split_csv_items(profiles)
        if parsed_profiles:
            all_profile_names = {
                profile.name
                for crate in selected_crates
                for profile in SEMVER_CHECK_MATRIX[crate]
            }
            unknown_profiles = sorted(set(parsed_profiles) - all_profile_names)
            if unknown_profiles:
                raise SemverError(
                    f"Unknown feature profile(s): {', '.join(unknown_profiles)} "
                    f"(available for selected crates: {', '.join(sorted(all_profile_names))})."
                )
            selected_profiles = set(parsed_profiles)

    commands: list[SemverCheckCommand] = []
    for crate in selected_crates:
        for profile in SEMVER_CHECK_MATRIX[crate]:
            if selected_profiles is not None and profile.name not in selected_profiles:
                continue

            argv: list[str] = [
                "cargo",
                "semver-checks",
                "check-release",
                "--package",
                crate,
            ]
            if manifest_path is not None:
                argv.extend(["--manifest-path", str(manifest_path)])
            if rev is not None:
                argv.extend(["--baseline-rev", rev])
            elif ver is not None:
                argv.extend(["--baseline-version", ver])

            argv.extend(profile.to_cli_args())

            if release_type is not None:
                argv.extend(["--release-type", release_type])

            commands.append(
                SemverCheckCommand(
                    crate=crate,
                    profile=profile.name,
                    description=profile.description,
                    argv=tuple(argv),
                )
            )

    return commands


def run_semver_checks(
    commands: Sequence[SemverCheckCommand],
    *,
    dry_run: bool = False,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
    cwd: Path | None = None,
) -> list[SemverCheckCommand]:
    """Execute (or print in `--dry-run` mode) all semver check commands."""
    if not commands:
        print("No semver-checked crates selected; skipping.")
        return []

    work_dir = cwd or REPO_ROOT
    exec_fn = runner or (
        lambda cmd: subprocess.run(cmd, cwd=work_dir, text=True)
    )

    executed: list[SemverCheckCommand] = []
    total = len(commands)
    for idx, check in enumerate(commands, start=1):
        prefix = "[dry-run] " if dry_run else ""
        print(
            f"[{idx}/{total}] {prefix}{check.crate} ({check.profile}: {check.description})\n"
            f"  $ {check.format_shell()}",
            flush=True,
        )
        if dry_run:
            executed.append(check)
            continue

        proc = exec_fn(list(check.argv))
        if proc.returncode != 0:
            raise SemverError(
                f"cargo-semver-checks failed for {check.crate} "
                f"(profile={check.profile!r}, exit {proc.returncode})."
            )
        executed.append(check)

    if dry_run:
        print(f"Dry run complete: {total} semver check command(s) planned.")
    else:
        print(f"OK: all {total} semver check(s) passed.")
    return executed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run pinned cargo-semver-checks for cogzilla-tiler and cogzilla-api "
            "across default and slim feature configurations."
        )
    )
    baseline_group = parser.add_mutually_exclusive_group()
    baseline_group.add_argument(
        "--baseline-rev",
        help=(
            "Git revision or tag to compare against "
            f"(default: {DEFAULT_BASELINE_REV})."
        ),
    )
    baseline_group.add_argument(
        "--baseline-version",
        help="Published crates.io version to compare against (e.g. 0.15.0).",
    )
    parser.add_argument(
        "-p",
        "--packages",
        action="append",
        help=(
            "Comma-separated or repeated subset of semver-checked crates "
            f"(default: {','.join(DEFAULT_PACKAGES)})."
        ),
    )
    parser.add_argument(
        "--filter-packages",
        action="append",
        help=(
            "Like --packages, but silently ignores crates outside the "
            "semver-checked set (for release subset workflows)."
        ),
    )
    parser.add_argument(
        "--profiles",
        action="append",
        help=(
            "Optional comma-separated feature profile filter "
            "(e.g. default,slim,slim-native-io,slim-tower)."
        ),
    )
    parser.add_argument(
        "--release-type",
        choices=VALID_RELEASE_TYPES,
        help="Optional release type override passed to cargo-semver-checks.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        help="Optional path to workspace Cargo.toml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned cargo-semver-checks commands without executing them.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.packages and args.filter_packages:
        parser.error("Cannot combine --packages and --filter-packages.")

    packages = args.filter_packages if args.filter_packages is not None else args.packages
    ignore_unknown = args.filter_packages is not None

    try:
        commands = build_semver_commands(
            packages=packages,
            profiles=args.profiles,
            baseline_rev=args.baseline_rev,
            baseline_version=args.baseline_version,
            release_type=args.release_type,
            manifest_path=args.manifest_path,
            ignore_unknown_packages=ignore_unknown,
        )
        run_semver_checks(commands, dry_run=args.dry_run)
    except SemverError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
