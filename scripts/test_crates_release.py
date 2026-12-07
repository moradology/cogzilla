#!/usr/bin/env python3
"""Unit tests for scripts/crates_release.py."""

from __future__ import annotations

import subprocess
import unittest
from typing import Any

from scripts.crates_release import (
    PublishReport,
    RateLimitError,
    ReleaseError,
    _parse_packages_arg,
    check_crates_io_version,
    check_sparse_index_version,
    classify_registry_states,
    execute_publish,
    parse_cargo_version,
    parse_release_tag,
    read_workspace_package_version,
    run_verify,
    sparse_index_path,
    validate_and_plan,
    wait_for_index_visibility,
)


def _pkg(
    name: str,
    version: str = "0.14.0",
    *,
    publish: list[str] | None = None,
    deps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"path+file:///ws/{name}#{version}",
        "name": name,
        "version": version,
        "publish": publish,
        "dependencies": deps or [],
    }


def _dep(
    name: str,
    req: str = "^0.14.0",
    *,
    kind: str | None = None,
    optional: bool = False,
    target: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "req": req,
        "kind": kind,
        "optional": optional,
        "target": target,
    }


def _metadata(
    packages: list[dict[str, Any]],
    allowlist: list[str],
    excluded: list[str],
    *,
    waves: dict[str, list[str]] | None = None,
    default_wave: str | None = None,
) -> dict[str, Any]:
    publish_meta: dict[str, Any] = {
        "allowlist": allowlist,
        "excluded": excluded,
    }
    if waves is not None:
        publish_meta["waves"] = waves
    if default_wave is not None:
        publish_meta["default_wave"] = default_wave
    return {
        "workspace_members": [p["id"] for p in packages],
        "packages": packages,
        "metadata": {"publish": publish_meta},
    }


class ParsingHelpersTest(unittest.TestCase):
    def test_parse_release_tag_valid(self) -> None:
        self.assertEqual(parse_release_tag("v0.14.0"), "0.14.0")
        self.assertEqual(parse_release_tag("v1.2.3"), "1.2.3")
        self.assertEqual(parse_release_tag("v0.15.0-rc.1"), "0.15.0-rc.1")
        self.assertEqual(parse_release_tag("  v0.14.0\n"), "0.14.0")

    def test_parse_release_tag_invalid(self) -> None:
        for bad in ("0.14.0", "v01.2.3", "v0.14", "v0.14.0+build.1", "release-1", ""):
            with self.subTest(tag=bad):
                with self.assertRaises(ReleaseError):
                    parse_release_tag(bad)

    def test_parse_cargo_version(self) -> None:
        self.assertEqual(
            parse_cargo_version("cargo 1.95.0 (f2d3ce0bd 2026-03-21)"),
            (1, 95, 0),
        )
        self.assertEqual(
            parse_cargo_version("cargo 1.90.0-nightly (abc 2025-09-01)"),
            (1, 90, 0),
        )
        with self.assertRaises(ReleaseError):
            parse_cargo_version("rustc 1.90.0")

    def test_read_workspace_package_version(self) -> None:
        toml_text = """
[workspace]
members = ["crates/a"]

[workspace.package]
# comment
version = "0.14.0" # inline comment
edition = "2024"

[workspace.dependencies]
a = { version = "0.14.0", path = "crates/a" }
"""
        self.assertEqual(read_workspace_package_version(toml_text), "0.14.0")

    def test_read_workspace_package_version_missing(self) -> None:
        with self.assertRaises(ReleaseError):
            read_workspace_package_version("[workspace]\nmembers = []\n")

    def test_sparse_index_path(self) -> None:
        self.assertEqual(sparse_index_path("a"), "1/a")
        self.assertEqual(sparse_index_path("ab"), "2/ab")
        self.assertEqual(sparse_index_path("abc"), "3/a/abc")
        self.assertEqual(sparse_index_path("cogzilla-raster"), "co/gz/cogzilla-raster")
        self.assertEqual(sparse_index_path("CogZilla-LZ4"), "co/gz/cogzilla-lz4")


class ValidateAndPlanTest(unittest.TestCase):
    def test_topological_order_all_dependency_kinds(self) -> None:
        # Graph:
        #   leaf-a, leaf-b (layer 1)
        #   mid-opt depends on leaf-a (optional, target-specific) (layer 2)
        #   mid-build depends on leaf-b (build) (layer 2)
        #   top-dev depends on mid-opt (versioned dev) and mid-build (normal) (layer 3)
        #   leaf-a has an unversioned path-only dev-dep on top-dev (req="*") which
        #   Cargo strips on publish and MUST NOT create a cycle.
        pkgs = [
            _pkg("leaf-b"),
            _pkg("leaf-a", deps=[_dep("top-dev", req="*", kind="dev")]),
            _pkg(
                "mid-opt",
                publish=["crates-io"],
                deps=[
                    _dep(
                        "leaf-a",
                        optional=True,
                        target='cfg(not(target_arch = "wasm32"))',
                    )
                ],
            ),
            _pkg("mid-build", deps=[_dep("leaf-b", kind="build")]),
            _pkg(
                "top-dev",
                deps=[
                    _dep("mid-opt", kind="dev", req="=0.14.0"),
                    _dep("mid-build"),
                ],
            ),
            _pkg("internal-tool", publish=[], deps=[_dep("top-dev")]),
        ]
        meta = _metadata(
            pkgs,
            allowlist=["top-dev", "mid-build", "mid-opt", "leaf-b", "leaf-a"],
            excluded=["internal-tool"],
        )
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")
        self.assertEqual(plan.version, "0.14.0")
        self.assertEqual(
            plan.layers,
            (
                ("leaf-a", "leaf-b"),
                ("mid-build", "mid-opt"),
                ("top-dev",),
            ),
        )
        self.assertEqual(
            plan.ordered_crates,
            ("leaf-a", "leaf-b", "mid-build", "mid-opt", "top-dev"),
        )

    def test_rejects_tag_version_mismatch(self) -> None:
        meta = _metadata([_pkg("a")], allowlist=["a"], excluded=[])
        with self.assertRaisesRegex(ReleaseError, "Release tag 'v0.15.0'"):
            validate_and_plan(meta, "0.14.0", tag="v0.15.0")

    def test_rejects_internal_dep_version_mismatch(self) -> None:
        pkgs = [
            _pkg("a"),
            _pkg("b", deps=[_dep("a", req="^0.13.0", optional=True)]),
        ]
        meta = _metadata(pkgs, allowlist=["a", "b"], excluded=[])
        with self.assertRaisesRegex(ReleaseError, r"version req '\^0.13.0'"):
            validate_and_plan(meta, "0.14.0", tag="v0.14.0")

    def test_rejects_allowlisted_crate_with_publish_false(self) -> None:
        meta = _metadata([_pkg("a", publish=[])], allowlist=["a"], excluded=[])
        with self.assertRaisesRegex(ReleaseError, "disallows publishing to crates.io"):
            validate_and_plan(meta, "0.14.0", tag="v0.14.0")

    def test_rejects_excluded_crate_without_publish_false(self) -> None:
        pkgs = [_pkg("a"), _pkg("b", publish=None)]
        meta = _metadata(pkgs, allowlist=["a"], excluded=["b"])
        with self.assertRaisesRegex(ReleaseError, "must set `publish = false`"):
            validate_and_plan(meta, "0.14.0", tag="v0.14.0")

    def test_rejects_allowlisted_dep_on_excluded_crate(self) -> None:
        pkgs = [
            _pkg("a", deps=[_dep("priv")]),
            _pkg("priv", publish=[]),
        ]
        meta = _metadata(pkgs, allowlist=["a"], excluded=["priv"])
        with self.assertRaisesRegex(ReleaseError, "excluded crate 'priv'"):
            validate_and_plan(meta, "0.14.0", tag="v0.14.0")

    def test_detects_dependency_cycle(self) -> None:
        pkgs = [
            _pkg("a", deps=[_dep("b")]),
            _pkg("b", deps=[_dep("a", kind="dev")]),
        ]
        meta = _metadata(pkgs, allowlist=["a", "b"], excluded=[])
        with self.assertRaisesRegex(ReleaseError, "Dependency cycle detected"):
            validate_and_plan(meta, "0.14.0", tag="v0.14.0")

    def test_wave_and_packages_filtering(self) -> None:
        pkgs = [
            _pkg("a"),
            _pkg("b", deps=[_dep("a")]),
            _pkg("c", deps=[_dep("b")]),
        ]
        meta = _metadata(
            pkgs,
            allowlist=["a", "b", "c"],
            excluded=[],
            waves={"core": ["b", "a"]},
        )
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0", wave="core")
        self.assertEqual(plan.ordered_crates, ("a", "b"))

        plan2 = validate_and_plan(
            meta, "0.14.0", tag="v0.14.0", selected_packages=["c", "a"]
        )
        self.assertEqual(plan2.ordered_crates, ("a", "c"))

    def test_default_wave_applied_and_overridden(self) -> None:
        pkgs = [_pkg("a"), _pkg("b", deps=[_dep("a")]), _pkg("c", deps=[_dep("b")])]
        meta = _metadata(
            pkgs,
            allowlist=["a", "b", "c"],
            excluded=[],
            waves={"core": ["a", "b"]},
            default_wave="core",
        )
        self.assertEqual(validate_and_plan(meta, "0.14.0").ordered_crates, ("a", "b"))
        self.assertEqual(
            validate_and_plan(meta, "0.14.0", selected_packages=["c"]).ordered_crates,
            ("c",),
        )

    def test_rejects_empty_or_whitespace_packages(self) -> None:
        meta = _metadata([_pkg("a")], allowlist=["a"], excluded=[])
        for bad in ("", " , ", ","):
            with self.subTest(raw=bad):
                with self.assertRaisesRegex(ReleaseError, "at least one crate name"):
                    _parse_packages_arg(bad)
        with self.assertRaisesRegex(ReleaseError, "at least one crate name"):
            validate_and_plan(meta, "0.14.0", selected_packages=["   "])

    def test_rejects_wave_missing_internal_dependency(self) -> None:
        pkgs = [_pkg("a"), _pkg("b", deps=[_dep("a")])]
        meta = _metadata(
            pkgs,
            allowlist=["a", "b"],
            excluded=[],
            waves={"incomplete": ["b"]},
        )
        with self.assertRaisesRegex(ReleaseError, r"missing internal dependencies: b -> a"):
            validate_and_plan(meta, "0.14.0", wave="incomplete")

    def test_summary_omits_resume_command_when_no_pending(self) -> None:
        report = PublishReport(tag="v0.14.0", version="0.14.0", error="late error")
        self.assertNotIn("Resume command:", report.format_summary())


class RegistryAndResumablePublishTest(unittest.TestCase):
    def test_check_crates_io_version_responses(self) -> None:
        self.assertTrue(
            check_crates_io_version(
                "cogzilla-raster",
                "0.14.0",
                http_get=lambda _u: (200, '{"version":{"num":"0.14.0"}}', {}),
            )
        )
        self.assertFalse(
            check_crates_io_version(
                "cogzilla-raster",
                "0.14.0",
                http_get=lambda _u: (404, '{"errors":[]}', {}),
            )
        )
        with self.assertRaises(RateLimitError) as ctx:
            check_crates_io_version(
                "cogzilla-raster",
                "0.14.0",
                http_get=lambda _u: (429, "slow down", {"retry-after": "45"}),
            )
        self.assertEqual(ctx.exception.retry_after, 45.0)

    def test_check_sparse_index_version(self) -> None:
        ndjson = '{"name":"cogzilla-raster","vers":"0.13.0"}\n{"name":"cogzilla-raster","vers":"0.14.0"}\n'
        self.assertTrue(
            check_sparse_index_version(
                "cogzilla-raster",
                "0.14.0",
                http_get=lambda _u: (200, ndjson, {}),
            )
        )
        self.assertFalse(
            check_sparse_index_version(
                "cogzilla-raster",
                "0.15.0",
                http_get=lambda _u: (200, ndjson, {}),
            )
        )
        self.assertFalse(
            check_sparse_index_version(
                "cogzilla-raster",
                "0.14.0",
                http_get=lambda _u: (404, "", {}),
            )
        )

    def test_classify_registry_states(self) -> None:
        live = {"a", "b"}
        skipped, pending = classify_registry_states(
            ["a", "b", "c", "d"],
            "0.14.0",
            is_published_fn=lambda c, _v: c in live,
        )
        self.assertEqual(skipped, ["a", "b"])
        self.assertEqual(pending, ["c", "d"])

    def test_wait_for_index_visibility_polls_then_succeeds(self) -> None:
        calls = {"n": 0}
        now = {"t": 0.0}

        def check(_c: str, _v: str) -> bool:
            calls["n"] += 1
            return calls["n"] >= 3

        def fake_sleep(secs: float) -> None:
            now["t"] += secs

        wait_for_index_visibility(
            "a",
            "0.14.0",
            timeout=30.0,
            poll_interval=5.0,
            index_check_fn=check,
            sleep_fn=fake_sleep,
            monotonic_fn=lambda: now["t"],
        )
        self.assertEqual(calls["n"], 3)
        self.assertEqual(now["t"], 10.0)

    def test_wait_for_index_visibility_timeout(self) -> None:
        now = {"t": 0.0}

        def fake_sleep(secs: float) -> None:
            now["t"] += secs

        with self.assertRaisesRegex(ReleaseError, "Timed out"):
            wait_for_index_visibility(
                "a",
                "0.14.0",
                timeout=10.0,
                poll_interval=4.0,
                index_check_fn=lambda _c, _v: False,
                sleep_fn=fake_sleep,
                monotonic_fn=lambda: now["t"],
            )

    def test_execute_publish_resumes_partial_release(self) -> None:
        pkgs = [
            _pkg("a"),
            _pkg("b", deps=[_dep("a")]),
            _pkg("c", deps=[_dep("b")]),
        ]
        meta = _metadata(pkgs, allowlist=["a", "b", "c"], excluded=[])
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")

        published_order: list[str] = []
        waited_order: list[str] = []

        report = execute_publish(
            plan,
            tag="v0.14.0",
            is_published_fn=lambda c, _v: c == "a",
            publish_crate_fn=lambda c: published_order.append(c),
            wait_index_fn=lambda c, _v: waited_order.append(c),
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.skipped, ["a"])
        self.assertEqual(report.published, ["b", "c"])
        self.assertEqual(report.pending, [])
        self.assertEqual(published_order, ["b", "c"])
        # 'b' has pending dependent 'c', so we wait for 'b'; 'c' is last so no wait needed.
        self.assertEqual(waited_order, ["b"])

    def test_execute_publish_reports_rate_limit_cleanly(self) -> None:
        pkgs = [
            _pkg("a"),
            _pkg("b", deps=[_dep("a")]),
            _pkg("c", deps=[_dep("b")]),
        ]
        meta = _metadata(pkgs, allowlist=["a", "b", "c"], excluded=[])
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")

        def fake_publish(crate: str) -> None:
            if crate == "b":
                raise RateLimitError("HTTP 429 from crates.io", retry_after=120.0)

        report = execute_publish(
            plan,
            tag="v0.14.0",
            is_published_fn=lambda _c, _v: False,
            publish_crate_fn=fake_publish,
            wait_index_fn=lambda _c, _v: None,
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.skipped, [])
        self.assertEqual(report.published, ["a"])
        self.assertEqual(report.failed, "b")
        self.assertEqual(report.pending, ["b", "c"])
        self.assertEqual(report.retry_after, 120.0)
        summary = report.format_summary()
        self.assertIn("Resume command:", summary)
        self.assertIn("--tag v0.14.0 --packages b,c", summary)


class RunVerifyTest(unittest.TestCase):
    def test_auto_mode_uses_multi_package_publish_dry_run_on_cargo_190(self) -> None:
        meta = _metadata(
            [_pkg("a"), _pkg("b", deps=[_dep("a")])],
            allowlist=["a", "b"],
            excluded=[],
        )
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")
        recorded: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            recorded.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        run_verify(plan, mode="auto", cargo_version=(1, 90, 0), runner=fake_runner)
        self.assertEqual(
            recorded,
            [["cargo", "publish", "--dry-run", "--locked", "-p", "a", "-p", "b"]],
        )

    def test_auto_mode_falls_back_to_package_below_190(self) -> None:
        meta = _metadata(
            [_pkg("a"), _pkg("b", deps=[_dep("a")])],
            allowlist=["a", "b"],
            excluded=[],
        )
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")
        recorded: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            recorded.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        run_verify(plan, mode="auto", cargo_version=(1, 88, 0), runner=fake_runner)
        self.assertEqual(
            recorded,
            [
                ["cargo", "package", "--locked", "--no-verify", "-p", "a"],
                ["cargo", "package", "--locked", "--no-verify", "-p", "b"],
            ],
        )

    def test_publish_dry_run_mode_rejects_old_cargo(self) -> None:
        meta = _metadata([_pkg("a")], allowlist=["a"], excluded=[])
        plan = validate_and_plan(meta, "0.14.0", tag="v0.14.0")
        with self.assertRaisesRegex(ReleaseError, "requires Cargo >= 1.90.0"):
            run_verify(plan, mode="publish-dry-run", cargo_version=(1, 88, 0))


if __name__ == "__main__":
    unittest.main()
