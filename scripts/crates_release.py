#!/usr/bin/env python3
"""Dependency-ordered crates.io verification and resumable publishing tool.

Derives the publish order directly from ``cargo metadata --no-deps`` using the
explicit ``[workspace.metadata.publish]`` allowlist in root ``Cargo.toml``,
verifies tag/version/internal-dependency coherence, runs credential-free
packaging or multi-package ``cargo publish --dry-run`` checks, and executes
resumable, index-aware publishing to crates.io.

Subcommands:
    check    Validate allowlist, publish flags, tag/version coherence, and
             topological publish order.
    verify   Run ``check`` plus credential-free packaging / publish dry-run.
    publish  Inspect crates.io state, skip already-published crates, upload
             pending crates in topological order, and wait for sparse-index
             visibility between dependent crates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import heapq
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Sequence
import urllib.error
import urllib.request

MIN_MULTI_PACKAGE_CARGO_VERSION = (1, 90, 0)
CRATES_IO_API_BASE = "https://crates.io/api/v1/crates"
SPARSE_INDEX_BASE = "https://index.crates.io"
USER_AGENT = "cogzilla-crates-release/1.0 (+https://github.com/moradology/cogzilla)"

SEMVER_TAG_RE = re.compile(
    r"^v(?P<version>(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?)$"
)
CARGO_VERSION_RE = re.compile(r"^cargo\s+(\d+)\.(\d+)\.(\d+)")
SECTION_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
VERSION_ASSIGN_RE = re.compile(r'^\s*version\s*=\s*"([^"]+)"\s*(?:#.*)?$')


class ReleaseError(RuntimeError):
    """Raised when release validation, packaging, or publishing fails."""


class RateLimitError(ReleaseError):
    """Raised when crates.io returns HTTP 429 or a rate-limit response."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class PublishPlan:
    """Validated dependency-ordered release plan."""

    version: str
    ordered_crates: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]
    edges: dict[str, tuple[str, ...]]
    allowlist: tuple[str, ...]
    excluded: tuple[str, ...]
    tag: str | None = None


@dataclass
class PublishReport:
    """Structured outcome of a publish (or dry-run) invocation."""

    tag: str
    version: str
    skipped: list[str] = field(default_factory=list)
    published: list[str] = field(default_factory=list)
    failed: str | None = None
    pending: list[str] = field(default_factory=list)
    error: str | None = None
    retry_after: float | None = None

    @property
    def ok(self) -> bool:
        return self.failed is None and self.error is None and not self.pending

    def format_summary(self) -> str:
        lines = [
            f"=== crates.io release summary ({self.tag}, version {self.version}) ===",
            f"  Skipped (already live): {len(self.skipped)}"
            + (f" [{', '.join(self.skipped)}]" if self.skipped else ""),
            f"  Published (this run):   {len(self.published)}"
            + (f" [{', '.join(self.published)}]" if self.published else ""),
            f"  Failed:                 {self.failed or 'none'}",
            f"  Pending (remaining):    {len(self.pending)}"
            + (f" [{', '.join(self.pending)}]" if self.pending else ""),
        ]
        if self.error:
            lines.append(f"  Error:                  {self.error}")
        if self.retry_after is not None:
            lines.append(
                f"  Retry-After hint:       {self.retry_after:.0f}s"
            )
        if not self.ok and self.pending:
            lines.append(
                "  Resume command:         "
                f"python3 scripts/crates_release.py publish --tag {self.tag} "
                f"--packages {','.join(self.pending)}"
            )
        return "\n".join(lines)


def parse_release_tag(tag: str) -> str:
    """Validate ``vX.Y.Z`` (or ``vX.Y.Z-pre.N``) and return ``X.Y.Z...``."""
    stripped = tag.strip()
    match = SEMVER_TAG_RE.match(stripped)
    if not match:
        raise ReleaseError(
            f"Invalid release tag {tag!r}: expected semver tag like 'v0.16.0' "
            "or 'v0.16.0-rc.1'."
        )
    return match.group("version")


def parse_cargo_version(version_output: str) -> tuple[int, int, int]:
    """Parse ``cargo --version`` output into ``(major, minor, patch)``."""
    match = CARGO_VERSION_RE.match(version_output.strip())
    if not match:
        raise ReleaseError(
            f"Could not parse Cargo version from {version_output!r}."
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def read_workspace_package_version(cargo_toml_text: str) -> str:
    """Extract ``[workspace.package].version`` from root ``Cargo.toml``."""
    in_section = False
    for line in cargo_toml_text.splitlines():
        header = SECTION_HEADER_RE.match(line)
        if header:
            in_section = header.group(1).strip() == "workspace.package"
            continue
        if in_section:
            assign = VERSION_ASSIGN_RE.match(line)
            if assign:
                return assign.group(1)
    raise ReleaseError(
        "Could not find `version = \"...\"` under `[workspace.package]` in Cargo.toml."
    )


def sparse_index_path(crate_name: str) -> str:
    """Return the Cargo sparse index relative path for ``crate_name``."""
    lower = crate_name.lower()
    length = len(lower)
    if length == 0:
        raise ReleaseError("Crate name cannot be empty.")
    if length == 1:
        return f"1/{lower}"
    if length == 2:
        return f"2/{lower}"
    if length == 3:
        return f"3/{lower[0]}/{lower}"
    return f"{lower[:2]}/{lower[2:4]}/{lower}"


def is_publishable_to_crates_io(publish_field: Any) -> bool:
    """Return True if ``package.publish`` allows publishing to crates.io."""
    if publish_field is None:
        return True
    if isinstance(publish_field, list):
        return "crates-io" in publish_field
    return False


def is_publish_disabled(publish_field: Any) -> bool:
    """Return True if ``package.publish`` is explicitly disabled (``publish = false``)."""
    return isinstance(publish_field, list) and len(publish_field) == 0


def is_registry_dependency(dep: dict[str, Any]) -> bool:
    """Return True if a dependency must resolve from crates.io when published.

    Covers normal (``kind is None``), build (``kind == "build"``), optional,
    target-specific, and versioned dev-dependencies (``kind == "dev"`` with a
    non-wildcard version requirement). Unversioned path-only dev-dependencies
    (``req == "*"``) are stripped by Cargo during packaging.
    """
    kind = dep.get("kind")
    if kind in (None, "build"):
        return True
    if kind == "dev":
        req = str(dep.get("req", "*")).strip()
        return req != "*"
    return False


def version_req_matches(req: str, expected_version: str) -> bool:
    """Return True if Cargo's normalized dependency ``req`` matches ``expected_version``."""
    normalized = req.strip()
    return normalized in (
        expected_version,
        f"^{expected_version}",
        f"={expected_version}",
    )


def _find_cycle(nodes: Iterable[str], deps: dict[str, set[str]]) -> list[str]:
    """Find a concrete cycle in ``deps`` (node -> dependencies) for error reporting."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(deps.get(node, ())):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                return stack[idx:] + [dep]
            if dep_state == 0:
                cycle = dfs(dep)
                if cycle is not None:
                    return cycle
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(nodes):
        if state.get(node, 0) == 0:
            cycle = dfs(node)
            if cycle is not None:
                return cycle
    return []


def topological_sort_crates(
    crates: Sequence[str],
    deps_by_crate: dict[str, set[str]],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Return ``(ordered_crates, layers)`` in deterministic topological order.

    ``deps_by_crate[a]`` is the set of crates that ``a`` depends on (and that
    must therefore be published *before* ``a``). Ties are broken
    lexicographically for full determinism.
    """
    crate_set = set(crates)
    in_degree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {c: [] for c in crate_set}

    for crate in crate_set:
        internal_deps = deps_by_crate.get(crate, set()) & crate_set
        internal_deps.discard(crate)
        in_degree[crate] = len(internal_deps)
        for dep in internal_deps:
            dependents[dep].append(crate)

    # Layer-by-layer Kahn's algorithm (lexicographically sorted within each layer).
    layers: list[tuple[str, ...]] = []
    remaining = dict(in_degree)
    ready = sorted(c for c, deg in remaining.items() if deg == 0)
    ordered: list[str] = []

    while ready:
        layer = tuple(ready)
        layers.append(layer)
        next_ready_heap: list[str] = []
        for crate in layer:
            ordered.append(crate)
            for dependent in dependents[crate]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    heapq.heappush(next_ready_heap, dependent)
        ready = sorted(next_ready_heap)

    if len(ordered) != len(crate_set):
        unresolved = crate_set - set(ordered)
        cycle = _find_cycle(unresolved, {c: deps_by_crate.get(c, set()) & unresolved for c in unresolved})
        cycle_desc = " -> ".join(cycle) if cycle else ", ".join(sorted(unresolved))
        raise ReleaseError(
            f"Dependency cycle detected among publishable crates: {cycle_desc}"
        )

    return tuple(ordered), tuple(layers)


def validate_and_plan(
    metadata: dict[str, Any],
    workspace_version: str,
    *,
    tag: str | None = None,
    selected_packages: Sequence[str] | None = None,
    wave: str | None = None,
) -> PublishPlan:
    """Validate workspace metadata, versions, and build the topological publish plan."""
    errors: list[str] = []

    if tag is not None:
        expected_version = parse_release_tag(tag)
        if workspace_version != expected_version:
            errors.append(
                f"Release tag {tag!r} expects version {expected_version!r}, "
                f"but [workspace.package].version is {workspace_version!r}."
            )
    else:
        expected_version = workspace_version

    ws_meta = metadata.get("metadata") or {}
    publish_meta = ws_meta.get("publish")
    if not isinstance(publish_meta, dict):
        raise ReleaseError(
            "Root Cargo.toml is missing `[workspace.metadata.publish]`."
        )

    raw_allowlist = publish_meta.get("allowlist")
    raw_excluded = publish_meta.get("excluded", [])
    if not isinstance(raw_allowlist, list) or not raw_allowlist:
        raise ReleaseError(
            "`[workspace.metadata.publish].allowlist` must be a non-empty list."
        )
    if not isinstance(raw_excluded, list):
        raise ReleaseError(
            "`[workspace.metadata.publish].excluded` must be a list."
        )

    allowlist = [str(c) for c in raw_allowlist]
    excluded = [str(c) for c in raw_excluded]

    if len(set(allowlist)) != len(allowlist):
        errors.append("Duplicate entries found in [workspace.metadata.publish].allowlist.")
    if len(set(excluded)) != len(excluded):
        errors.append("Duplicate entries found in [workspace.metadata.publish].excluded.")

    allow_set = set(allowlist)
    excl_set = set(excluded)
    overlap = sorted(allow_set & excl_set)
    if overlap:
        errors.append(
            f"Crates listed in both allowlist and excluded: {', '.join(overlap)}"
        )

    member_ids = set(metadata.get("workspace_members", []))
    packages_by_name: dict[str, dict[str, Any]] = {}
    for pkg in metadata.get("packages", []):
        if pkg.get("id") in member_ids:
            packages_by_name[pkg["name"]] = pkg

    member_names = set(packages_by_name.keys())
    unknown_allow = sorted(allow_set - member_names)
    unknown_excl = sorted(excl_set - member_names)
    unclassified = sorted(member_names - (allow_set | excl_set))

    if unknown_allow:
        errors.append(
            f"Allowlisted crates not found in workspace members: {', '.join(unknown_allow)}"
        )
    if unknown_excl:
        errors.append(
            f"Excluded crates not found in workspace members: {', '.join(unknown_excl)}"
        )
    if unclassified:
        errors.append(
            "Workspace members missing from [workspace.metadata.publish] "
            f"(neither allowlist nor excluded): {', '.join(unclassified)}"
        )

    # Validate publish flags and crate versions.
    for name in sorted(allow_set & member_names):
        pkg = packages_by_name[name]
        if not is_publishable_to_crates_io(pkg.get("publish")):
            errors.append(
                f"Allowlisted crate {name!r} has publish={pkg.get('publish')!r}, "
                "which disallows publishing to crates.io."
            )
        if pkg.get("version") != expected_version:
            errors.append(
                f"Allowlisted crate {name!r} has version {pkg.get('version')!r}, "
                f"expected {expected_version!r}."
            )

    for name in sorted(excl_set & member_names):
        pkg = packages_by_name[name]
        if not is_publish_disabled(pkg.get("publish")):
            errors.append(
                f"Non-allowlisted workspace member {name!r} must set `publish = false` "
                f"(found publish={pkg.get('publish')!r})."
            )

    # Inspect internal registry dependencies across all allowlisted crates.
    deps_by_crate: dict[str, set[str]] = {c: set() for c in allow_set & member_names}
    for name in sorted(allow_set & member_names):
        pkg = packages_by_name[name]
        for dep in pkg.get("dependencies", []):
            dep_name = dep.get("name")
            if dep_name not in member_names:
                continue
            if not is_registry_dependency(dep):
                continue

            kind_label = dep.get("kind") or "normal"
            target_label = f" (target={dep['target']})" if dep.get("target") else ""
            opt_label = " [optional]" if dep.get("optional") else ""

            if dep_name in excl_set:
                errors.append(
                    f"Allowlisted crate {name!r} has a {kind_label}{opt_label}"
                    f"{target_label} registry dependency on excluded crate {dep_name!r}."
                )
                continue

            req = str(dep.get("req", ""))
            if not version_req_matches(req, expected_version):
                errors.append(
                    f"Allowlisted crate {name!r} depends on {dep_name!r} "
                    f"({kind_label}{opt_label}{target_label}) with version req "
                    f"{req!r}, expected '^{expected_version}' (or '={expected_version}')."
                )
            if dep_name != name:
                deps_by_crate[name].add(dep_name)

    if errors:
        bullet_list = "\n".join(f"  - {err}" for err in errors)
        raise ReleaseError(f"Release validation failed:\n{bullet_list}")

    ordered, layers = topological_sort_crates(sorted(allow_set), deps_by_crate)

    # Optional wave / package subset filtering (falls back to default_wave when set).
    if wave is None and selected_packages is None:
        default_wave = publish_meta.get("default_wave")
        if default_wave is not None:
            if not isinstance(default_wave, str) or not default_wave.strip():
                raise ReleaseError(
                    "`[workspace.metadata.publish].default_wave` must be a non-empty string."
                )
            wave = default_wave

    target_set: set[str] | None = None
    if wave is not None:
        waves_map = publish_meta.get("waves")
        if not isinstance(waves_map, dict) or wave not in waves_map:
            available = (
                ", ".join(sorted(waves_map.keys()))
                if isinstance(waves_map, dict) and waves_map
                else "none defined"
            )
            raise ReleaseError(
                f"Unknown publish wave {wave!r} (available: {available})."
            )
        wave_crates = [str(c) for c in waves_map[wave]]
        unknown_wave = sorted(set(wave_crates) - allow_set)
        if unknown_wave:
            raise ReleaseError(
                f"Wave {wave!r} includes non-allowlisted crates: {', '.join(unknown_wave)}"
            )
        wave_set = set(wave_crates)
        missing_deps = [
            f"{crate} -> {', '.join(sorted(deps_by_crate[crate] - wave_set))}"
            for crate in sorted(wave_set)
            if deps_by_crate[crate] - wave_set
        ]
        if missing_deps:
            raise ReleaseError(
                f"Wave {wave!r} is missing internal dependencies: {'; '.join(missing_deps)}"
            )
        target_set = wave_set

    if selected_packages is not None:
        requested = [p.strip() for p in selected_packages if p.strip()]
        if not requested:
            raise ReleaseError("--packages must contain at least one crate name.")
        unknown_req = sorted(set(requested) - allow_set)
        if unknown_req:
            raise ReleaseError(
                f"Requested packages not in publish allowlist: {', '.join(unknown_req)}"
            )
        target_set = set(requested) if target_set is None else (target_set & set(requested))

    if target_set is not None:
        ordered = tuple(c for c in ordered if c in target_set)
        if not ordered:
            raise ReleaseError("No crates selected after applying wave/package filters.")
        filtered_layers: list[tuple[str, ...]] = []
        for layer in layers:
            sub = tuple(c for c in layer if c in target_set)
            if sub:
                filtered_layers.append(sub)
        layers = tuple(filtered_layers)

    edges = {c: tuple(sorted(deps_by_crate[c])) for c in ordered}
    return PublishPlan(
        version=expected_version,
        ordered_crates=ordered,
        layers=layers,
        edges=edges,
        allowlist=tuple(allowlist),
        excluded=tuple(excluded),
        tag=tag,
    )


def _http_get(
    url: str,
    *,
    timeout: float = 15.0,
    user_agent: str = USER_AGENT,
) -> tuple[int, str, dict[str, str]]:
    """Perform an HTTP GET and return ``(status, body, lowercase_headers)``."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json, text/plain;q=0.9",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp.read().decode("utf-8", errors="replace"), headers
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return exc.code, body, headers
    except urllib.error.URLError as exc:
        raise ReleaseError(f"Network error fetching {url}: {exc.reason}") from exc


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def check_crates_io_version(
    crate: str,
    version: str,
    *,
    api_base: str = CRATES_IO_API_BASE,
    http_get: Callable[[str], tuple[int, str, dict[str, str]]] | None = None,
) -> bool:
    """Return True if ``crate`` at ``version`` already exists on crates.io."""
    getter = http_get or _http_get
    url = f"{api_base.rstrip('/')}/{crate}/{version}"
    status, body, headers = getter(url)
    if status == 200:
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return True
        ver_obj = payload.get("version")
        if isinstance(ver_obj, dict) and ver_obj.get("num"):
            return str(ver_obj["num"]) == version
        return True
    if status == 404:
        return False
    if status == 429:
        retry_after = _parse_retry_after(headers)
        raise RateLimitError(
            f"crates.io rate-limited version lookup for {crate} {version} (HTTP 429).",
            retry_after=retry_after,
        )
    raise ReleaseError(
        f"Unexpected HTTP {status} from crates.io API for {crate} {version}: {body[:200]}"
    )


def check_sparse_index_version(
    crate: str,
    version: str,
    *,
    index_base: str = SPARSE_INDEX_BASE,
    http_get: Callable[[str], tuple[int, str, dict[str, str]]] | None = None,
) -> bool:
    """Return True if ``crate`` at ``version`` is visible in the crates.io sparse index."""
    getter = http_get or _http_get
    url = f"{index_base.rstrip('/')}/{sparse_index_path(crate)}"
    status, body, headers = getter(url)
    if status == 404:
        return False
    if status == 429:
        retry_after = _parse_retry_after(headers)
        raise RateLimitError(
            f"crates.io sparse index rate-limited lookup for {crate} (HTTP 429).",
            retry_after=retry_after,
        )
    if status != 200:
        raise ReleaseError(
            f"Unexpected HTTP {status} from crates.io sparse index for {crate}: {body[:200]}"
        )
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("vers") == version:
            return True
    return False


def classify_registry_states(
    crates: Sequence[str],
    version: str,
    *,
    is_published_fn: Callable[[str, str], bool] = check_crates_io_version,
) -> tuple[list[str], list[str]]:
    """Split ``crates`` into ``(already_published, pending)`` preserving order."""
    already_published: list[str] = []
    pending: list[str] = []
    for crate in crates:
        if is_published_fn(crate, version):
            already_published.append(crate)
        else:
            pending.append(crate)
    return already_published, pending


def wait_for_index_visibility(
    crate: str,
    version: str,
    *,
    timeout: float = 300.0,
    poll_interval: float = 5.0,
    index_check_fn: Callable[[str, str], bool] = check_sparse_index_version,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> None:
    """Poll the crates.io sparse index until ``crate`` ``version`` is visible."""
    deadline = monotonic_fn() + timeout
    attempt = 0
    while True:
        attempt += 1
        if index_check_fn(crate, version):
            return
        remaining = deadline - monotonic_fn()
        if remaining <= 0:
            raise ReleaseError(
                f"Timed out after {timeout:.0f}s waiting for {crate} {version} "
                "to appear in the crates.io sparse index."
            )
        sleep_fn(min(poll_interval, remaining))


def load_cargo_metadata(manifest_path: Path) -> dict[str, Any]:
    """Run ``cargo metadata --no-deps --format-version 1`` and return parsed JSON."""
    cmd = [
        "cargo",
        "metadata",
        "--no-deps",
        "--format-version",
        "1",
        "--manifest-path",
        str(manifest_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ReleaseError(
            f"`{' '.join(cmd)}` failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )
    return json.loads(result.stdout)


def detect_cargo_version() -> tuple[int, int, int]:
    """Return the installed Cargo version as ``(major, minor, patch)``."""
    result = subprocess.run(["cargo", "--version"], capture_output=True, text=True)
    if result.returncode != 0:
        raise ReleaseError(f"`cargo --version` failed: {result.stderr.strip()}")
    return parse_cargo_version(result.stdout)


def run_verify(
    plan: PublishPlan,
    *,
    mode: str = "auto",
    no_verify: bool = False,
    allow_dirty: bool = False,
    cargo_version: tuple[int, int, int] | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> None:
    """Run credential-free package or multi-package publish dry-run verification."""
    exec_fn = runner or (lambda cmd: subprocess.run(cmd, text=True))
    detected = cargo_version or detect_cargo_version()

    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = (
            "publish-dry-run"
            if detected >= MIN_MULTI_PACKAGE_CARGO_VERSION
            else "package"
        )

    if effective_mode == "publish-dry-run":
        if detected < MIN_MULTI_PACKAGE_CARGO_VERSION:
            raise ReleaseError(
                f"Multi-package `cargo publish --dry-run` requires Cargo >= "
                f"{'.'.join(map(str, MIN_MULTI_PACKAGE_CARGO_VERSION))}, "
                f"but found Cargo {'.'.join(map(str, detected))}."
            )
        cmd = ["cargo", "publish", "--dry-run", "--locked"]
        if no_verify:
            cmd.append("--no-verify")
        if allow_dirty:
            cmd.append("--allow-dirty")
        for crate in plan.ordered_crates:
            cmd.extend(["-p", crate])
        print(f"Running: {' '.join(cmd)}")
        proc = exec_fn(cmd)
        if proc.returncode != 0:
            raise ReleaseError(
                f"Multi-package publish dry-run failed (exit {proc.returncode})."
            )
        return

    if effective_mode == "package":
        for crate in plan.ordered_crates:
            cmd = ["cargo", "package", "--locked", "--no-verify", "-p", crate]
            if allow_dirty:
                cmd.append("--allow-dirty")
            print(f"Running: {' '.join(cmd)}")
            proc = exec_fn(cmd)
            if proc.returncode != 0:
                raise ReleaseError(
                    f"`cargo package` failed for {crate} (exit {proc.returncode})."
                )
        return

    raise ReleaseError(f"Unknown verify mode: {mode!r}")


def _default_publish_crate(
    crate: str,
    *,
    allow_dirty: bool = False,
    no_verify: bool = False,
) -> None:
    """Upload a single crate via ``cargo publish --locked -p <crate>``."""
    cmd = ["cargo", "publish", "--locked", "-p", crate]
    if no_verify:
        cmd.append("--no-verify")
    if allow_dirty:
        cmd.append("--allow-dirty")
    print(f"Publishing {crate}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        combined = f"{proc.stdout}\n{proc.stderr}"
        if "429" in combined or "Too Many Requests" in combined or "rate limit" in combined.lower():
            raise RateLimitError(
                f"crates.io rate-limited `cargo publish -p {crate}` (exit {proc.returncode})."
            )
        raise ReleaseError(
            f"`cargo publish --locked -p {crate}` failed with exit code {proc.returncode}."
        )


def execute_publish(
    plan: PublishPlan,
    *,
    tag: str,
    is_published_fn: Callable[[str, str], bool] = check_crates_io_version,
    publish_crate_fn: Callable[[str], None] = _default_publish_crate,
    wait_index_fn: Callable[[str, str], None] = wait_for_index_visibility,
    sleep_fn: Callable[[float], None] = time.sleep,
    inter_crate_delay: float = 0.0,
) -> PublishReport:
    """Execute a resumable, dependency-ordered crates.io publish run."""
    report = PublishReport(tag=tag, version=plan.version)

    try:
        already_published, pending = classify_registry_states(
            plan.ordered_crates,
            plan.version,
            is_published_fn=is_published_fn,
        )
    except RateLimitError as exc:
        report.error = str(exc)
        report.retry_after = exc.retry_after
        report.pending = list(plan.ordered_crates)
        return report
    except ReleaseError as exc:
        report.error = str(exc)
        report.pending = list(plan.ordered_crates)
        return report

    report.skipped.extend(already_published)
    report.pending = list(pending)

    # Reverse adjacency so we know whether any remaining pending crate depends on a crate.
    dependents_map: dict[str, set[str]] = {c: set() for c in plan.ordered_crates}
    for crate, deps in plan.edges.items():
        for dep in deps:
            if dep in dependents_map:
                dependents_map[dep].add(crate)

    if already_published:
        print(
            f"Skipping {len(already_published)} crate(s) already live at {plan.version}: "
            f"{', '.join(already_published)}"
        )
    if not pending:
        print(f"All {len(plan.ordered_crates)} crate(s) are already published at {plan.version}.")
        return report

    print(
        f"Publishing {len(pending)} pending crate(s) in topological order: "
        f"{', '.join(pending)}"
    )

    for idx, crate in enumerate(list(pending)):
        try:
            publish_crate_fn(crate)
        except KeyboardInterrupt:
            report.failed = crate
            report.error = "Interrupted by user (SIGINT)."
            return report
        except RateLimitError as exc:
            report.failed = crate
            report.error = str(exc)
            report.retry_after = exc.retry_after
            return report
        except ReleaseError as exc:
            report.failed = crate
            report.error = str(exc)
            return report

        report.pending.remove(crate)
        report.published.append(crate)

        remaining_set = set(report.pending)
        has_pending_dependents = bool(dependents_map.get(crate, set()) & remaining_set)
        if has_pending_dependents:
            print(
                f"Waiting for {crate} {plan.version} to appear in the crates.io sparse index..."
            )
            try:
                wait_index_fn(crate, plan.version)
            except KeyboardInterrupt:
                report.error = (
                    f"Interrupted while waiting for {crate} {plan.version} in sparse index."
                )
                return report
            except RateLimitError as exc:
                report.error = str(exc)
                report.retry_after = exc.retry_after
                return report
            except ReleaseError as exc:
                report.error = str(exc)
                return report

        if inter_crate_delay > 0 and idx + 1 < len(pending):
            sleep_fn(inter_crate_delay)

    return report


def print_plan(plan: PublishPlan) -> None:
    """Print the validated topological publish plan and layer breakdown."""
    tag_note = f" (tag {plan.tag})" if plan.tag else ""
    print(
        f"OK: {len(plan.ordered_crates)} allowlisted crate(s) validated for "
        f"version {plan.version}{tag_note}."
    )
    print(f"Excluded ({len(plan.excluded)}): {', '.join(plan.excluded)}")
    print("Topological publish order by layer:")
    for layer_idx, layer in enumerate(plan.layers, start=1):
        print(f"  Layer {layer_idx}: {', '.join(layer)}")


def _parse_packages_arg(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    packages = [part.strip() for part in raw.split(",") if part.strip()]
    if not packages:
        raise ReleaseError("--packages must contain at least one crate name.")
    return packages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crates_release.py",
        description="Dependency-ordered crates.io verification and resumable publishing.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("Cargo.toml"),
        help="Path to the workspace root Cargo.toml (default: Cargo.toml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_selection(p: argparse.ArgumentParser, *, tag_required: bool = False) -> None:
        p.add_argument(
            "--tag",
            required=tag_required,
            help="Explicit release tag (e.g. v0.16.0) to verify against workspace versions.",
        )
        p.add_argument(
            "--wave",
            default=None,
            help="Optional wave name from [workspace.metadata.publish.waves].",
        )
        p.add_argument(
            "--packages",
            default=None,
            help="Optional comma-separated subset of allowlisted crates.",
        )

    p_check = sub.add_parser("check", help="Validate allowlist, versions, and publish order.")
    add_common_selection(p_check)
    p_check.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit the validated publish plan as JSON.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Run check plus credential-free packaging / multi-package publish dry-run.",
    )
    add_common_selection(p_verify)
    p_verify.add_argument(
        "--mode",
        choices=("auto", "publish-dry-run", "package"),
        default="auto",
        help=(
            "Verification strategy (auto uses multi-package publish dry-run with Cargo >= "
            + ".".join(map(str, MIN_MULTI_PACKAGE_CARGO_VERSION))
            + ", per-crate packaging otherwise)."
        ),
    )
    p_verify.add_argument(
        "--no-verify",
        action="store_true",
        help="Pass --no-verify to cargo publish --dry-run (skip compiling packaged tarballs).",
    )
    p_verify.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Pass --allow-dirty to cargo package / publish --dry-run.",
    )

    p_publish = sub.add_parser(
        "publish",
        help="Resumably publish pending allowlisted crates in topological order.",
    )
    add_common_selection(p_publish, tag_required=True)
    p_publish.add_argument(
        "--dry-run",
        action="store_true",
        help="Run credential-free verification and registry state inspection without uploading.",
    )
    p_publish.add_argument(
        "--no-registry-check",
        action="store_true",
        help="Skip crates.io API lookup during --dry-run (for offline checks).",
    )
    p_publish.add_argument(
        "--verify-mode",
        choices=("auto", "publish-dry-run", "package"),
        default="auto",
        help="Verification strategy when --dry-run is set (default: auto).",
    )
    p_publish.add_argument(
        "--index-timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for each published crate to appear in the sparse index (default: 300).",
    )
    p_publish.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between sparse index polls (default: 5).",
    )
    p_publish.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional extra delay in seconds between crate uploads (default: 0).",
    )
    p_publish.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Pass --allow-dirty to cargo publish.",
    )
    p_publish.add_argument(
        "--no-verify",
        action="store_true",
        help="Pass --no-verify to cargo publish.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        manifest_path: Path = args.manifest_path.resolve()
        cargo_toml_text = manifest_path.read_text(encoding="utf-8")
        workspace_version = read_workspace_package_version(cargo_toml_text)
        metadata = load_cargo_metadata(manifest_path)

        plan = validate_and_plan(
            metadata,
            workspace_version,
            tag=args.tag,
            selected_packages=_parse_packages_arg(args.packages),
            wave=args.wave,
        )

        if args.command == "check":
            if args.emit_json:
                print(
                    json.dumps(
                        {
                            "tag": plan.tag,
                            "version": plan.version,
                            "ordered_crates": list(plan.ordered_crates),
                            "layers": [list(layer) for layer in plan.layers],
                            "edges": {k: list(v) for k, v in plan.edges.items()},
                            "excluded": list(plan.excluded),
                        },
                        indent=2,
                    )
                )
            else:
                print_plan(plan)
            return 0

        if args.command == "verify":
            print_plan(plan)
            run_verify(
                plan,
                mode=args.mode,
                no_verify=args.no_verify,
                allow_dirty=args.allow_dirty,
            )
            print("OK: Credential-free packaging verification succeeded.")
            return 0

        if args.command == "publish":
            print_plan(plan)
            if args.dry_run:
                run_verify(
                    plan,
                    mode=args.verify_mode,
                    no_verify=args.no_verify,
                    allow_dirty=args.allow_dirty,
                )
                if not args.no_registry_check:
                    already_live, pending = classify_registry_states(
                        plan.ordered_crates, plan.version
                    )
                    print(
                        f"Registry state for {plan.version}: "
                        f"{len(already_live)} already live, {len(pending)} pending."
                    )
                    if already_live:
                        print(f"  Already live: {', '.join(already_live)}")
                    if pending:
                        print(f"  Pending:      {', '.join(pending)}")
                print("OK: Dry run complete; no crates were uploaded.")
                return 0

            if not os.environ.get("CARGO_REGISTRY_TOKEN"):
                raise ReleaseError(
                    "CARGO_REGISTRY_TOKEN is not set. Authenticate via "
                    "rust-lang/crates-io-auth-action (OIDC) or export "
                    "CARGO_REGISTRY_TOKEN before running `publish`."
                )

            report = execute_publish(
                plan,
                tag=args.tag,
                publish_crate_fn=lambda crate: _default_publish_crate(
                    crate,
                    allow_dirty=args.allow_dirty,
                    no_verify=args.no_verify,
                ),
                wait_index_fn=lambda crate, ver: wait_for_index_visibility(
                    crate,
                    ver,
                    timeout=args.index_timeout,
                    poll_interval=args.poll_interval,
                ),
                inter_crate_delay=args.delay,
            )
            print(report.format_summary())
            return 0 if report.ok else 1

        raise ReleaseError(f"Unhandled command: {args.command}")
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
