#!/usr/bin/env python3
"""Enforce workspace crate dependency boundaries and architectural ratchets (issue #1013).

Zero external dependencies (Python 3 standard library + Cargo).

Checks performed against `scripts/crate_boundaries.json`:
1. Allowed workspace dependency edges:
   - Compares workspace-internal normal dependencies from
     `cargo metadata --no-deps --format-version 1` against `allowed_edges`.
   - Adding any edge not in `allowed_edges` fails CI (exit 1).
   - Removing an edge is always allowed and encouraged; unused entries in
     `allowed_edges` emit a friendly suggestion to tighten the config.
2. Architectural boundary ratchets (counts may only stay equal or decrease):
   - `cogstore_in_non_io_signatures` (#1011): non-test `pub` / `pub(...)`
     function signatures outside `cogzilla-io` mentioning `CogStore`.
   - `url_vocab_in_lib_signatures` (#995): non-test function signatures in
     library crates (`tiler`, `tms`, `pgstac`, `zonal`, `catalog`, `zarr`)
     mentioning `host: &str`, `raw_query`, `segs: &[&str]`, or `forwarded_prefix`.
   - `frontend_direct_lower_crate_deps` (#1013): direct workspace-internal
     normal dependencies in frontend manifests (`cogzilla-server`,
     `cogzilla-lambda`, `cogzilla-py`, `cogzilla-wasm`, `cogzilla-ml`) other
     than `cogzilla-tiler` and `cogzilla-pgstac`.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG_PATH = pathlib.Path(__file__).resolve().parent / "crate_boundaries.json"

LIB_CRATES_FOR_URL_VOCAB = (
    "cogzilla-tiler",
    "cogzilla-tms",
    "cogzilla-pgstac",
    "cogzilla-zonal",
    "cogzilla-catalog",
    "cogzilla-zarr",
)
URL_VOCAB_PATTERNS = (
    "host: &str",
    "raw_query",
    "segs: &[&str]",
    "forwarded_prefix",
)

FRONTEND_CRATES = (
    "cogzilla-api",
    "cogzilla-server",
    "cogzilla-lambda",
    "cogzilla-py",
    "cogzilla-wasm",
    "cogzilla-ml",
)
ALLOWED_FRONTEND_DEPS = frozenset({"cogzilla-api", "cogzilla-tiler", "cogzilla-pgstac"})
# `cogzilla-ml` is a standalone CLI that writes GeoParquet/GeoTIFF directly (L1 format writers).
FRONTEND_EXTRA_DEPS = {"cogzilla-ml": frozenset({"cogzilla-tiff"})}

FN_HEAD_RE = re.compile(
    r"(?m)^[ \t]*(?P<vis>pub(?:\s*\([^)]*\))?\s+)?"
    r'(?:(?:default|const|async|unsafe|extern(?:\s+"[^"]*")?)\s+)*'
    r"fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
CFG_TEST_MOD_RE = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
)
COGSTORE_WORD_RE = re.compile(r"\bCogStore\b")


def load_cargo_metadata() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=REPO_ROOT,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(f"error: `cargo metadata` failed:\n{exc.stderr}\n")
        sys.exit(2)
    return json.loads(out)


def strip_comments_and_literals(src: str) -> str:
    """Replace Rust comments and string/char literals with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        # Line comment
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        # Nested block comment
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        # Raw/byte string literals: r"...", r#"..."#, br#"..."#, b"..."
        elif c in ("r", "b") and i + 1 < n:
            j = i + 1
            if c == "b" and j < n and src[j] == "r":
                j += 1
            if (c == "r" or (c == "b" and j > i + 1)) and j < n and src[j] in ('"', "#"):
                hashes = 0
                while j < n and src[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and src[j] == '"':
                    end_seq = '"' + "#" * hashes
                    k = src.find(end_seq, j + 1)
                    k = n if k == -1 else k + len(end_seq)
                    for ch in src[i:k]:
                        out.append("\n" if ch == "\n" else " ")
                    i = k
                    continue
            if c == "b" and src[i + 1] == '"':
                out.append("  ")
                i += 2
                while i < n:
                    if src[i] == "\\" and i + 1 < n:
                        out.append("  ")
                        i += 2
                    elif src[i] == '"':
                        out.append(" ")
                        i += 1
                        break
                    else:
                        out.append("\n" if src[i] == "\n" else " ")
                        i += 1
                continue
            out.append(c)
            i += 1
        # Normal string literal
        elif c == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                elif src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        # Char literal (distinguished from lifetime tokens like `'a`)
        elif c == "'":
            if i + 2 < n and src[i + 1] == "\\":
                k = i + 2
                if k < n:
                    k += 1
                while k < n and src[k] != "'" and src[k] != "\n" and (k - i) < 12:
                    k += 1
                if k < n and src[k] == "'":
                    out.append(" " * (k + 1 - i))
                    i = k + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                out.append("   ")
                i += 3
                continue
            out.append(c)
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def strip_cfg_test(cleaned: str) -> str:
    """Blank out `#[cfg(test)]` items while preserving line numbers."""
    res = list(cleaned)
    n = len(cleaned)
    for m in CFG_TEST_RE.finditer(cleaned):
        start = m.start()
        j = m.end()
        while j < n:
            if cleaned[j].isspace():
                j += 1
            elif cleaned[j] == "#":
                br = cleaned.find("[", j)
                if br == -1:
                    break
                depth = 1
                j = br + 1
                while j < n and depth > 0:
                    if cleaned[j] == "[":
                        depth += 1
                    elif cleaned[j] == "]":
                        depth -= 1
                    j += 1
            else:
                break
        while j < n and cleaned[j] not in "{;":
            j += 1
        if j < n and cleaned[j] == ";":
            end = j + 1
        elif j < n and cleaned[j] == "{":
            depth = 1
            j += 1
            while j < n and depth > 0:
                if cleaned[j] == "{":
                    depth += 1
                elif cleaned[j] == "}":
                    depth -= 1
                j += 1
            end = j
        else:
            end = j
        for k in range(start, end):
            if res[k] != "\n":
                res[k] = " "
    return "".join(res)


def find_cfg_test_module_paths(crates_dir: pathlib.Path) -> set[pathlib.Path]:
    """Discover external files/directories loaded via `#[cfg(test)] mod foo;`."""
    excluded: set[pathlib.Path] = set()
    for rs_file in crates_dir.rglob("*.rs"):
        try:
            text = rs_file.read_text(encoding="utf-8")
        except OSError:
            continue
        for m in CFG_TEST_MOD_RE.finditer(text):
            mod_name = m.group(1)
            base_dir = rs_file.parent
            if rs_file.stem not in ("lib", "main", "mod"):
                base_dir = base_dir / rs_file.stem
            cand_file = base_dir / f"{mod_name}.rs"
            cand_dir = base_dir / mod_name
            if cand_file.exists():
                excluded.add(cand_file.resolve())
            if cand_dir.is_dir():
                excluded.add(cand_dir.resolve())
    return excluded


def iter_non_test_rs_files(
    root: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    if not root.exists():
        return files
    for p in sorted(root.rglob("*.rs")):
        rel = p.relative_to(REPO_ROOT)
        if any(part in ("tests", "benches", "examples") for part in rel.parts):
            continue
        if p.name == "tests.rs" or p.name.endswith("_tests.rs") or p.name.startswith("test_"):
            continue
        resolved = p.resolve()
        if resolved in excluded_paths or any(
            parent in excluded_paths for parent in resolved.parents
        ):
            continue
        files.append(p)
    return files


def extract_fn_signatures(cleaned: str) -> list[tuple[int, bool, str, str]]:
    """Return `(line_no, is_pub, fn_name, signature_text)` for each `fn` header."""
    n = len(cleaned)
    sigs: list[tuple[int, bool, str, str]] = []
    for m in FN_HEAD_RE.finditer(cleaned):
        start = m.start()
        i = m.end()
        paren = 0
        bracket = 0
        while i < n:
            ch = cleaned[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif paren == 0 and bracket == 0 and ch in ("{", ";"):
                break
            i += 1
        sig = cleaned[start:i]
        line = cleaned.count("\n", 0, start) + 1
        is_pub = bool(m.group("vis"))
        sigs.append((line, is_pub, m.group("name"), sig))
    return sigs


def check_allowed_edges(
    meta: dict[str, Any], allowed_edges: dict[str, list[str]]
) -> tuple[bool, list[str]]:
    ws_names = {pkg["name"] for pkg in meta["packages"]}
    actual_edges: dict[str, set[str]] = {}
    for pkg in meta["packages"]:
        name = pkg["name"]
        deps = {
            d["name"]
            for d in pkg["dependencies"]
            if d["name"] in ws_names and d["kind"] is None
        }
        actual_edges[name] = deps

    disallowed: list[tuple[str, str]] = []
    unused_allowed: list[tuple[str, str]] = []

    for crate in sorted(actual_edges):
        allowed_set = set(allowed_edges.get(crate, []))
        for dep in sorted(actual_edges[crate] - allowed_set):
            disallowed.append((crate, dep))

    for crate in sorted(allowed_edges):
        actual_set = actual_edges.get(crate, set())
        for dep in sorted(set(allowed_edges[crate]) - actual_set):
            unused_allowed.append((crate, dep))

    notes: list[str] = []
    if disallowed:
        print("FAIL: Disallowed workspace dependency edge(s) detected:")
        for crate, dep in disallowed:
            print(f"  + {crate} -> {dep}")
        print(
            "  If this edge is intentional, add it to `allowed_edges` in "
            "scripts/crate_boundaries.json so it is reviewed explicitly."
        )
        return False, notes

    total_edges = sum(len(v) for v in actual_edges.values())
    print(f"OK: Workspace dependency edges ({total_edges} edges, all allowed)")
    if unused_allowed:
        notes.append(
            "Unused edge(s) in `allowed_edges` (consider tightening scripts/crate_boundaries.json):"
        )
        for crate, dep in unused_allowed:
            notes.append(f"  - {crate} -> {dep}")
    return True, notes


def measure_cogstore_in_non_io_signatures(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[str]:
    hits: list[str] = []
    for p in iter_non_test_rs_files(crates_dir, excluded_paths):
        rel = p.relative_to(REPO_ROOT)
        if "cogzilla-io" in rel.parts:
            continue
        cleaned = strip_cfg_test(strip_comments_and_literals(p.read_text(encoding="utf-8")))
        for line, is_pub, name, sig in extract_fn_signatures(cleaned):
            if is_pub and COGSTORE_WORD_RE.search(sig):
                hits.append(f"{rel.as_posix()}:{line}: fn {name}")
    return hits


def measure_url_vocab_in_lib_signatures(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[str]:
    hits: list[str] = []
    for crate in LIB_CRATES_FOR_URL_VOCAB:
        src_dir = crates_dir / crate / "src"
        for p in iter_non_test_rs_files(src_dir, excluded_paths):
            rel = p.relative_to(REPO_ROOT)
            cleaned = strip_cfg_test(
                strip_comments_and_literals(p.read_text(encoding="utf-8"))
            )
            for line, _is_pub, name, sig in extract_fn_signatures(cleaned):
                matched = [pat for pat in URL_VOCAB_PATTERNS if pat in sig]
                if matched:
                    hits.append(
                        f"{rel.as_posix()}:{line}: fn {name} ({', '.join(matched)})"
                    )
    return hits


def measure_frontend_direct_lower_crate_deps(meta: dict[str, Any]) -> list[str]:
    ws_names = {pkg["name"] for pkg in meta["packages"]}
    hits: list[str] = []
    for pkg in sorted(meta["packages"], key=lambda x: x["name"]):
        name = pkg["name"]
        if name not in FRONTEND_CRATES:
            continue
        deps = sorted(
            {
                d["name"]
                for d in pkg["dependencies"]
                if d["name"] in ws_names and d["kind"] is None
            }
        )
        for dep in deps:
            if dep not in ALLOWED_FRONTEND_DEPS | FRONTEND_EXTRA_DEPS.get(name, frozenset()):
                hits.append(f"{name} -> {dep}")
    return hits


LEGACY_CALLER_PATTERNS: dict[str, re.Pattern[str]] = {
    "try_wrap_geotiff_fmt_with_nodata": re.compile(
        r"\btry_wrap_geotiff_fmt_with_nodata\s*\("
    ),
    "ExecutionReceipt::from_render_path": re.compile(
        r"\bExecutionReceipt\s*::\s*from_render_path\s*\("
    ),
    "may_be_f32_array": re.compile(r"\bmay_be_f32_array\s*\("),
    "coalescer.submit": re.compile(
        r"(?:\bcoalescer\s*\.\s*submit|\bGpuCoalescer\s*::\s*submit)\s*\("
    ),
}

ENCLOSING_FN_DECL_RE = re.compile(
    r"(?:^|[;{}\]\n])\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
USE_STMT_RE = re.compile(r"(^|[;{}\n])(\s*(?:pub(?:\([^)]*\))?\s+)?use\b[^;]*;)")


def _build_fn_spans(cleaned: str) -> list[tuple[int, int, str]]:
    """Return `(body_start, body_end, fn_name)` spans for every `fn` body in `cleaned`."""
    spans: list[tuple[int, int, str]] = []
    n = len(cleaned)
    for m in ENCLOSING_FN_DECL_RE.finditer(cleaned):
        fn_name = m.group(1)
        # Scan forward from the fn name to the opening `{` of its body (skip `;` trait decls).
        i = m.end()
        paren_depth = 0
        angle_depth = 0
        body_open = -1
        while i < n:
            ch = cleaned[i]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "<":
                angle_depth += 1
            elif ch == ">":
                angle_depth = max(0, angle_depth - 1)
            elif ch == ";" and paren_depth == 0:
                break
            elif ch == "{" and paren_depth == 0:
                body_open = i
                break
            i += 1
        if body_open < 0:
            continue
        depth = 0
        j = body_open
        while j < n:
            if cleaned[j] == "{":
                depth += 1
            elif cleaned[j] == "}":
                depth -= 1
                if depth == 0:
                    spans.append((body_open, j + 1, fn_name))
                    break
            j += 1
    return spans


def _enclosing_fn_at(spans: list[tuple[int, int, str]], pos: int) -> str:
    """Return the innermost `fn` containing byte offset `pos`, or `<module>`."""
    best_name = "<module>"
    best_len = 1 << 60
    for start, end, name in spans:
        if start <= pos < end and (end - start) < best_len:
            best_len = end - start
            best_name = name
    return best_name


def measure_legacy_callers(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> dict[str, list[str]]:
    """Return sorted unique `rel/path.rs::enclosing_fn` callers for each tracked legacy op.

    Heuristic multiline matcher over comment/literal/cfg-test-stripped source: catches
    rustfmt-wrapped method chains, one-line fn bodies, nested fns, and UFCS calls.
    """
    found: dict[str, set[str]] = {k: set() for k in LEGACY_CALLER_PATTERNS}
    for p in sorted(iter_non_test_rs_files(crates_dir, excluded_paths)):
        rel = p.relative_to(REPO_ROOT).as_posix()
        cleaned = strip_cfg_test(
            strip_comments_and_literals(p.read_text(encoding="utf-8"))
        )
        # Blank out `use ...;` statements while preserving delimiters and offsets.
        scrubbed = USE_STMT_RE.sub(
            lambda m: m.group(1) + " " * len(m.group(2)), cleaned
        )
        spans = _build_fn_spans(scrubbed)
        for op_name, pat in LEGACY_CALLER_PATTERNS.items():
            for m in pat.finditer(scrubbed):
                # Skip `fn <op>(` definitions (the identifier is preceded by `fn `).
                prefix = scrubbed[max(0, m.start() - 16) : m.start()]
                if re.search(r"\bfn\s+$", prefix):
                    continue
                enclosing = _enclosing_fn_at(spans, m.start())
                found[op_name].add(f"{rel}::{enclosing}")
    return {k: sorted(v) for k, v in found.items()}


def check_legacy_caller_allowlists(
    allowlists: dict[str, list[str]], measured: dict[str, list[str]]
) -> bool:
    ok = True
    for op_name in sorted(LEGACY_CALLER_PATTERNS):
        if op_name not in allowlists:
            sys.stderr.write(
                f"error: legacy_caller_allowlists entry `{op_name}` missing from {CONFIG_PATH}\n"
            )
            ok = False
            continue
        allowed = sorted(allowlists[op_name])
        actual = measured[op_name]
        allowed_set = set(allowed)
        actual_set = set(actual)
        unexpected = sorted(actual_set - allowed_set)
        stale = sorted(allowed_set - actual_set)
        if unexpected:
            ok = False
            print(
                f"FAIL: Legacy caller ratchet `{op_name}` gained {len(unexpected)} unapproved caller(s):"
            )
            for item in unexpected:
                print(f"  + {item}")
        if stale:
            ok = False
            print(
                f"FAIL: Legacy caller ratchet `{op_name}` has {len(stale)} stale allowlist entry(s) (remove them from scripts/crate_boundaries.json):"
            )
            for item in stale:
                print(f"  - {item}")
        if not unexpected and not stale:
            print(f"OK: Legacy caller ratchet `{op_name}`: {len(actual)} allowlisted caller(s)")
    return ok


def check_ratchet(
    name: str, limit: int, hits: list[str], notes: list[str]
) -> bool:
    count = len(hits)
    if count > limit:
        print(f"FAIL: Ratchet `{name}` increased: {count} > {limit} (+{count - limit})")
        for item in hits:
            print(f"  {item}")
        return False
    print(f"OK: Ratchet `{name}`: {count} / {limit}")
    if count < limit:
        notes.append(
            f"Ratchet `{name}` dropped from {limit} to {count} (-{limit - count}); "
            "consider lowering it in scripts/crate_boundaries.json!"
        )
    return True


def check_projection_boundary() -> bool:
    """Include transitive and target-specific dependencies, excluding dev tools."""
    tree = subprocess.check_output(
        [
            "cargo", "tree", "--locked", "--target", "all", "--all-features",
            "--edges", "normal", "--prefix", "none",
            "-p", "cogzilla-raster", "-p", "cogzilla-codec", "-p", "cogzilla-tiff",
        ],
        cwd=REPO_ROOT,
        text=True,
    )
    if any(line.startswith("pure-proj ") for line in tree.splitlines()):
        sys.stderr.write(
            "error: raster, codec and TIFF must stay independent of pure-proj. "
            "Use pure-proj-core or pure-proj-sensor for spatial vocabulary.\n"
        )
        return False
    return True


def main() -> int:
    if not CONFIG_PATH.exists():
        sys.stderr.write(f"error: missing config file {CONFIG_PATH}\n")
        return 2

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    allowed_edges: dict[str, list[str]] = config["allowed_edges"]
    ratchets: dict[str, int] = config["ratchets"]
    legacy_caller_allowlists: dict[str, list[str]] = config.get(
        "legacy_caller_allowlists", {}
    )
    frozen_cogstore_signatures: list[str] = config.get("frozen_cogstore_signatures", [])

    meta = load_cargo_metadata()
    crates_dir = REPO_ROOT / "crates"
    excluded_paths = find_cfg_test_module_paths(crates_dir)

    ok = check_projection_boundary()
    notes: list[str] = []

    edges_ok, edge_notes = check_allowed_edges(meta, allowed_edges)
    ok = ok and edges_ok
    notes.extend(edge_notes)

    measurements = {
        "cogstore_in_non_io_signatures": measure_cogstore_in_non_io_signatures(
            crates_dir, excluded_paths
        ),
        "url_vocab_in_lib_signatures": measure_url_vocab_in_lib_signatures(
            crates_dir, excluded_paths
        ),
        "frontend_direct_lower_crate_deps": measure_frontend_direct_lower_crate_deps(
            meta
        ),
    }

    for ratchet_name, hits in measurements.items():
        if ratchet_name not in ratchets:
            sys.stderr.write(
                f"error: ratchet `{ratchet_name}` missing from {CONFIG_PATH}\n"
            )
            return 2
        if not check_ratchet(ratchet_name, ratchets[ratchet_name], hits, notes):
            ok = False

    if frozen_cogstore_signatures:
        actual_ids = sorted(
            f"{h.split(':', 1)[0]}::{h.rsplit('fn ', 1)[1]}"
            for h in measurements["cogstore_in_non_io_signatures"]
        )
        allowed_ids = sorted(frozen_cogstore_signatures)
        unexpected = sorted(set(actual_ids) - set(allowed_ids))
        stale = sorted(set(allowed_ids) - set(actual_ids))
        if unexpected or stale:
            print("FAIL: Frozen `CogStore` signature allowlist mismatch:")
            for u in unexpected:
                print(f"  + unexpected: {u}")
            for s in stale:
                print(f"  - stale: {s}")
            ok = False
        else:
            print(
                f"OK: Frozen `CogStore` signatures: {len(actual_ids)} named integration point(s)"
            )

    legacy_callers = measure_legacy_callers(crates_dir, excluded_paths)
    if not check_legacy_caller_allowlists(legacy_caller_allowlists, legacy_callers):
        ok = False

    if notes:
        print("\nNotes:")
        for note in notes:
            print(f"  {note}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
