#!/usr/bin/env python3
"""Rehearse docs.rs rustdoc builds for every publishable workspace crate (issue #1177).

Zero external dependencies (Python 3 standard library + `cargo metadata`).

Reads `[workspace.metadata.publish].allowlist` from the root manifest and each
crate's `[package.metadata.docs.rs]` table via `cargo metadata`, then invokes
`cargo doc -p <crate> --no-deps --locked` with the exact feature flags and
`rustdoc-args` that docs.rs uses, promoting all rustdoc warnings to errors.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_cargo_metadata() -> dict[str, Any]:
    out = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        cwd=REPO_ROOT,
        text=True,
    )
    return json.loads(out)


def build_doc_command(pkg: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    name = pkg["name"]
    meta = pkg.get("metadata") or {}
    docs_rs = (meta.get("docs") or {}).get("rs") or {}

    cmd = ["cargo", "doc", "-p", name, "--no-deps", "--locked"]
    if docs_rs.get("all-features"):
        cmd.append("--all-features")
    else:
        if docs_rs.get("no-default-features"):
            cmd.append("--no-default-features")
        features = docs_rs.get("features") or []
        if features:
            cmd.extend(["--features", ",".join(features)])

    rustdoc_args = ["-D", "warnings"]
    for arg in docs_rs.get("rustdoc-args") or []:
        rustdoc_args.append(str(arg))

    env = os.environ.copy()
    existing = env.get("RUSTDOCFLAGS", "").strip()
    combined = " ".join(([existing] if existing else []) + rustdoc_args)
    env["RUSTDOCFLAGS"] = combined
    return cmd, env


def main() -> int:
    meta = load_cargo_metadata()
    ws_meta = meta.get("metadata") or {}
    allowlist: list[str] = (ws_meta.get("publish") or {}).get("allowlist") or []
    if not allowlist:
        sys.stderr.write("error: [workspace.metadata.publish].allowlist is empty\n")
        return 1

    pkgs = {pkg["name"]: pkg for pkg in meta["packages"]}
    missing = [name for name in allowlist if name not in pkgs]
    if missing:
        sys.stderr.write(f"error: allowlisted crates missing from workspace: {missing}\n")
        return 1

    for idx, name in enumerate(allowlist, start=1):
        cmd, env = build_doc_command(pkgs[name])
        print(
            f"[{idx}/{len(allowlist)}] {name}: RUSTDOCFLAGS={env['RUSTDOCFLAGS']!r} {' '.join(cmd)}",
            flush=True,
        )
        res = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
        if res.returncode != 0:
            sys.stderr.write(f"error: docs.rs rehearsal failed for {name}\n")
            return res.returncode

    print(f"OK: docs.rs rehearsal passed for all {len(allowlist)} publishable crates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
