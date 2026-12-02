#!/usr/bin/env python3
"""
Generate THIRD-PARTY-LICENSES.txt from `cargo metadata --locked`.

Resolves the dependency graph for one or more workspace packages (or the full
workspace if no `--package` is given), locates every third-party crate's
license, copyright, notice, and patent files (including vendored native library
notices inside `-sys` crates), and writes a single self-contained plain-text
attribution bundle suitable for shipping in binary releases, container images,
Python wheels, and WebAssembly packages.

Uses only Python 3 standard library + `cargo metadata`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

# Filename prefixes/exact names (case-insensitive) treated as license/notice files.
TOP_LEVEL_NAMES = (
    "LICENSE",
    "LICENCE",
    "COPYING",
    "COPYRIGHT",
    "NOTICE",
    "UNLICENSE",
    "PATENTS",
    "README.IJG",
)

# Subdirectory names that commonly hold vendored C/assembly library notices.
VENDOR_DIR_NAMES = {
    "vendor",
    "third_party",
    "third-party",
    "c_src",
    "libdeflate",
    "zstd",
    "src",
}

NESTED_EXACT_NAMES = {
    "LICENSE",
    "LICENSE.TXT",
    "LICENSE.MD",
    "LICENSE-APACHE",
    "LICENSE-MIT",
    "LICENSE-BSD",
    "LICENCE",
    "COPYING",
    "COPYING.TXT",
    "COPYRIGHT",
    "NOTICE",
    "NOTICE.TXT",
    "PATENTS",
    "README.IJG",
}

SKIP_DIRS = {".git", "target", "tests", "test", "benches", "examples", "docs", "doc"}


def is_top_level_license_file(path: Path) -> bool:
    name = path.name.upper()
    if name.endswith((".RS", ".C", ".H", ".PY", ".SH", ".JSON", ".TOML", ".LOCK")):
        return False
    return any(name == prefix or name.startswith(prefix + ".") or name.startswith(prefix + "-") or name.startswith(prefix + "_") for prefix in TOP_LEVEL_NAMES)


def is_nested_license_file(path: Path) -> bool:
    name = path.name.upper()
    if name.endswith((".RS", ".C", ".H", ".PY", ".SH", ".JSON", ".TOML", ".LOCK")):
        return False
    return name in NESTED_EXACT_NAMES


def collect_license_files(crate_root: Path) -> list[tuple[str, str]]:
    """Return sorted (relative_path, text) pairs for license/notice files in crate_root."""
    found: list[Path] = []

    if not crate_root.is_dir():
        return []

    for child in sorted(crate_root.iterdir()):
        if child.is_file() and is_top_level_license_file(child):
            found.append(child)

    # Walk vendored subdirectories for embedded native library license files
    # (e.g. libdeflate/COPYING, vendor/COPYING, vendor/PATENTS, c_src/mimalloc/*/LICENSE,
    # zstd/COPYING, third_party/fiat/LICENSE, src/polyfill/once_cell/LICENSE-*).
    for child in sorted(crate_root.iterdir()):
        if not child.is_dir() or child.name.lower() not in VENDOR_DIR_NAMES:
            continue
        stack = [child]
        while stack:
            cur = stack.pop()
            for entry in sorted(cur.iterdir()):
                if entry.is_dir():
                    if entry.name.lower() not in SKIP_DIRS:
                        stack.append(entry)
                elif entry.is_file() and is_nested_license_file(entry):
                    found.append(entry)

    # Sort deterministically and deduplicate identical file contents within a crate.
    found.sort(key=lambda p: str(p.relative_to(crate_root)))
    seen_hashes: set[str] = set()
    results: list[tuple[str, str]] = []
    for path in found:
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            results.append((str(path.relative_to(crate_root)), text))
    return results


def resolve_third_party_packages(
    metadata: dict,
    packages: list[str],
    include_dev: bool = False,
) -> list[dict]:
    ws_members = set(metadata["workspace_members"])
    pkg_by_id = {p["id"]: p for p in metadata["packages"]}
    resolve = metadata.get("resolve") or {}
    nodes_by_id = {n["id"]: n for n in resolve.get("nodes", [])}

    if packages:
        roots = []
        name_to_ids: dict[str, list[str]] = {}
        for mid in ws_members:
            p = pkg_by_id[mid]
            name_to_ids.setdefault(p["name"], []).append(mid)
        for name in packages:
            if name not in name_to_ids:
                raise SystemExit(f"Workspace package not found: {name}")
            roots.extend(name_to_ids[name])
    else:
        roots = sorted(ws_members)

    visited: set[str] = set()
    queue: deque[str] = deque(roots)
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        node = nodes_by_id.get(cur)
        if not node:
            continue
        deps = node.get("deps")
        if deps is not None:
            for dep in deps:
                dep_kinds = dep.get("dep_kinds") or []
                if not include_dev and dep_kinds:
                    # Keep normal (kind is None) and build dependencies; skip dev-only.
                    if all(dk.get("kind") == "dev" for dk in dep_kinds):
                        continue
                dep_id = dep["pkg"]
                if dep_id not in visited:
                    queue.append(dep_id)
        else:
            for dep_id in node.get("dependencies", []):
                if dep_id not in visited:
                    queue.append(dep_id)

    third_party = [
        pkg_by_id[pid]
        for pid in visited
        if pid not in ws_members and pid in pkg_by_id
    ]
    third_party.sort(key=lambda p: (p["name"], p["version"]))
    return third_party


def run_cargo_metadata(
    manifest_path: str | None,
    target: str | None,
    features: str | None,
    no_default_features: bool,
) -> dict:
    cmd = ["cargo", "metadata", "--locked", "--format-version", "1"]
    if manifest_path:
        cmd.extend(["--manifest-path", manifest_path])
    if target:
        cmd.extend(["--filter-platform", target])
    if no_default_features:
        cmd.append("--no-default-features")
    if features:
        cmd.extend(["--features", features])
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def render_bundle(
    third_party: list[dict],
    packages: list[str],
    target: str | None,
) -> str:
    lines: list[str] = [
        "THIRD-PARTY SOFTWARE LICENSES AND NOTICES",
        "=========================================",
        "",
        "This file lists the third-party Rust crates and vendored native libraries",
        "included in this Cogzilla distribution, together with their license and",
        "copyright notices extracted from Cargo.lock and the crate sources.",
        "",
        f"Scope: {', '.join(packages) if packages else 'workspace'}",
    ]
    if target:
        lines.append(f"Target: {target}")
    lines.append(f"Third-party crates: {len(third_party)}")
    lines.append("")
    lines.append("Summary")
    lines.append("-------")
    for pkg in third_party:
        lic = pkg.get("license") or pkg.get("license_file") or "UNKNOWN"
        lines.append(f"  - {pkg['name']} {pkg['version']} ({lic})")
    lines.append("")

    for pkg in third_party:
        name = pkg["name"]
        version = pkg["version"]
        lic = pkg.get("license") or pkg.get("license_file") or "UNKNOWN"
        repo = pkg.get("repository") or pkg.get("homepage") or ""
        crate_root = Path(pkg["manifest_path"]).parent

        lines.append("=" * 79)
        lines.append(f"{name} {version}")
        lines.append(f"License: {lic}")
        if repo:
            lines.append(f"Source:  {repo}")
        lines.append("=" * 79)
        lines.append("")

        files = collect_license_files(crate_root)
        if not files:
            lines.append(f"(No standalone license file packaged in crate; declared SPDX: {lic})")
            lines.append("")
        else:
            for rel, text in files:
                lines.append(f"--- {rel} ---")
                lines.append(text)
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate THIRD-PARTY-LICENSES.txt from cargo metadata --locked."
    )
    parser.add_argument(
        "-p",
        "--package",
        action="append",
        default=[],
        help="Workspace package name to resolve dependencies for (repeatable; defaults to all workspace members).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output file path (e.g. THIRD-PARTY-LICENSES.txt).",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Optional Rust target triple passed to `cargo metadata --filter-platform`.",
    )
    parser.add_argument(
        "--manifest-path",
        default=None,
        help="Optional path to Cargo.toml.",
    )
    parser.add_argument(
        "--no-default-features",
        action="store_true",
        help="Pass --no-default-features to cargo metadata.",
    )
    parser.add_argument(
        "--features",
        default=None,
        help="Optional comma-separated features passed to cargo metadata.",
    )
    args = parser.parse_args(argv)

    metadata = run_cargo_metadata(
        manifest_path=args.manifest_path,
        target=args.target,
        features=args.features,
        no_default_features=args.no_default_features,
    )
    third_party = resolve_third_party_packages(metadata, args.package)
    content = render_bundle(third_party, args.package, args.target)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path} ({len(third_party)} third-party crates, {len(content):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
