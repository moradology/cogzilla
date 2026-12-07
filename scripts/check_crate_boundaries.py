#!/usr/bin/env python3
"""Enforce workspace crate dependency boundaries and architectural ratchets (issue #1013).

Zero external dependencies (Python 3 standard library + `cargo metadata`).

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
TILER_DEPS_REF_RE = re.compile(r"\bcogzilla_tiler::deps::([a-z0-9_]+)\b")
TILER_DEPS_GROUP_RE = re.compile(r"\bcogzilla_tiler::deps::\{([^}]*)\}")
CALLBACK_STRUCT_RE = re.compile(r"(?m)\bpub\s+struct\s+([A-Za-z0-9_]*Callbacks)\s*<")
JSON_VALUE_RE = re.compile(r"\b(?:serde_json::Value|JsonValue)\b")
JSON_VALUE_IMPORT_RE = re.compile(
    r"\buse\s+serde_json::(?:Value\b(?!\s+as\b)|\{[^}]*\bValue\b(?!\s+as\b)[^}]*\})"
)
BARE_JSON_VALUE_RE = re.compile(r"(?<![:\w])Value\b")
HANDLE_STRUCTS = (
    ("CogStore", "cogzilla-io"),
    ("TilerContext", "cogzilla-tiler"),
    ("RasterBuffer", "cogzilla-tiler"),
)
# Symbols legitimately re-exported by a mid-layer crate from `cogzilla_rt`
# and then re-exported at `cogzilla_tiler` root (mapped to exact expected origin path).
TRANSITIVE_RT_REEXPORTS: dict[str, str] = {
    "ErrorKind": "crate::error::ErrorKind",
    "MaybeSend": "cogzilla_io::MaybeSend",
}
# Symbols legitimately re-exported by a mid-layer crate from `cogzilla_raster` and
# then re-exported at `cogzilla_tiler` root (mapped to exact expected origin path).
TRANSITIVE_RASTER_REEXPORTS: dict[str, str] = {
    "Affine2D": "cogzilla_raster::Affine2D",
    "Crs": "cogzilla_proj::Crs",
    "DemAlgorithm": "cogzilla_kernel::DemAlgorithm",
    "LonSpan": "cogzilla_proj::LonSpan",
    "PansharpenParams": "cogzilla_kernel::PansharpenParams",
    "RpcCoeffs": "cogzilla_tiff::RpcCoeffs",
    "TileCoord": "cogzilla_proj::TileCoord",
    "WEB_MERCATOR_MAX_LAT": "cogzilla_proj::WEB_MERCATOR_MAX_LAT",
}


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
            if dep not in ALLOWED_FRONTEND_DEPS:
                hits.append(f"{name} -> {dep}")
    return hits


def measure_tiler_deps_refs_by_crate(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> dict[str, list[str]]:
    by_sub: dict[str, list[str]] = {}
    for fe in FRONTEND_CRATES:
        src_dir = crates_dir / fe / "src"
        for p in iter_non_test_rs_files(src_dir, excluded_paths):
            rel = p.relative_to(REPO_ROOT).as_posix()
            cleaned = strip_cfg_test(
                strip_comments_and_literals(p.read_text(encoding="utf-8"))
            )
            for m in TILER_DEPS_REF_RE.finditer(cleaned):
                sub = m.group(1)
                line = cleaned.count("\n", 0, m.start()) + 1
                by_sub.setdefault(sub, []).append(f"{rel}:{line}: deps::{sub}")
            for m in TILER_DEPS_GROUP_RE.finditer(cleaned):
                line = cleaned.count("\n", 0, m.start()) + 1
                for item in _split_top_level(m.group(1)):
                    sub_m = re.match(r"([a-z0-9_]+)\b", item.strip())
                    if sub_m:
                        sub = sub_m.group(1)
                        by_sub.setdefault(sub, []).append(f"{rel}:{line}: deps::{sub}")
    return by_sub


def _balanced_angle_body(text: str, start: int) -> str | None:
    """Return the text after an opening `<` (at `start - 1`) up to its matching `>`.

    `->` arrows (e.g. `F: Fn() -> T`) do not close the list.
    """
    depth = 1
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "<":
            depth += 1
        elif ch == ">" and text[i - 1] != "-":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def _split_top_level(body: str) -> list[str]:
    """Split on commas that are not nested inside `<>`, `()`, `[]`, or `{}` (ignoring `->`)."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for i, ch in enumerate(body):
        if ch in "<([{" :
            depth += 1
        elif ch in ")]}" or (ch == ">" and body[i - 1:i] != "-"):
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p for p in parts if p.strip()]


def measure_callback_generic_params(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[str]:
    hits: list[str] = []
    src_dir = crates_dir / "cogzilla-tiler" / "src"
    for p in iter_non_test_rs_files(src_dir, excluded_paths):
        rel = p.relative_to(REPO_ROOT).as_posix()
        cleaned = strip_cfg_test(
            strip_comments_and_literals(p.read_text(encoding="utf-8"))
        )
        for m in CALLBACK_STRUCT_RE.finditer(cleaned):
            struct_name = m.group(1)
            line = cleaned.count("\n", 0, m.start()) + 1
            generics = _balanced_angle_body(cleaned, m.end())
            if generics is None:
                continue
            for param in _split_top_level(generics):
                param = param.strip()
                if param and not param.startswith("'"):
                    hits.append(f"{rel}:{line}: {struct_name}<{param}>")
    return hits


def measure_pub_fields_on_handles(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[str]:
    hits: list[str] = []
    for struct_name, crate_name in HANDLE_STRUCTS:
        pat = re.compile(rf"(?m)\bpub\s+struct\s+{struct_name}\b[^{{]*\{{")
        src_dir = crates_dir / crate_name / "src"
        for p in iter_non_test_rs_files(src_dir, excluded_paths):
            rel = p.relative_to(REPO_ROOT).as_posix()
            cleaned = strip_comments_and_literals(p.read_text(encoding="utf-8"))
            m = pat.search(cleaned)
            if not m:
                continue
            depth = 1
            i = m.end()
            while i < len(cleaned) and depth > 0:
                if cleaned[i] == "{":
                    depth += 1
                elif cleaned[i] == "}":
                    depth -= 1
                i += 1
            body = cleaned[m.end() : i - 1]
            skip_next = False
            for raw_line in body.splitlines():
                stripped = raw_line.strip()
                if CFG_TEST_RE.search(stripped):
                    skip_next = True
                    continue
                if skip_next:
                    if stripped and not stripped.startswith("#["):
                        skip_next = False
                    continue
                fm = re.match(r"pub\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:", stripped)
                if fm:
                    hits.append(f"{rel}: {struct_name}.{fm.group(1)}")
    return hits


def _flatten_use_tree(tree: str, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten a `use` tree (including nested `{a::{B, C}, D}` groups) to `(exported_name, path)`.

    `self` and glob (`*`) entries and `as _` re-exports contribute no named export.
    """
    tree = tree.strip()
    if not tree:
        return []
    brace = tree.find("{")
    if brace == -1:
        if tree == "self" or tree.endswith("*"):
            return []
        path, _, alias = tree.partition(" as ")
        name = (alias or path).strip().split("::")[-1].strip()
        if not name or name == "_":
            return []
        full = f"{prefix}::{path.strip()}" if prefix else path.strip()
        return [(name, full)]
    head = tree[:brace].strip().rstrip(":")
    depth = 0
    close = len(tree)
    for i in range(brace, len(tree)):
        if tree[i] == "{":
            depth += 1
        elif tree[i] == "}":
            depth -= 1
            if depth == 0:
                close = i
                break
    new_prefix = "::".join(x for x in (prefix, head) if x)
    out: list[tuple[str, str]] = []
    for item in _split_top_level(tree[brace + 1 : close]):
        out.extend(_flatten_use_tree(item, new_prefix))
    return out


def _root_exports(lib_rs: pathlib.Path) -> dict[str, str]:
    txt = strip_cfg_test(strip_comments_and_literals(lib_rs.read_text(encoding="utf-8")))
    out: dict[str, str] = {}

    def top_level(pos: int) -> bool:
        return txt.count("{", 0, pos) == txt.count("}", 0, pos)

    for m in re.finditer(r"(?ms)^[ \t]*pub\s+use\s+([^;]+);", txt):
        if not top_level(m.start()):
            continue
        for name, path in _flatten_use_tree(m.group(1)):
            out[name] = path
    for m in re.finditer(
        r"(?m)^[ \t]*pub\s+(?:struct|enum|trait|fn|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)",
        txt,
    ):
        if top_level(m.start()):
            out[m.group(1)] = f"local::{m.group(1)}"
    return out


def measure_root_export_name_collisions(crates_dir: pathlib.Path) -> list[str]:
    raster_exp = _root_exports(crates_dir / "cogzilla-raster" / "src" / "lib.rs")
    rt_exp = _root_exports(crates_dir / "cogzilla-rt" / "src" / "lib.rs")
    tiler_exp = _root_exports(crates_dir / "cogzilla-tiler" / "src" / "lib.rs")
    hits: list[str] = []
    for name in sorted(set(raster_exp) & set(tiler_exp)):
        src = tiler_exp[name]
        if "cogzilla_raster" in src or TRANSITIVE_RASTER_REEXPORTS.get(name) == src:
            continue
        hits.append(f"{name}: raster({raster_exp[name]}) vs tiler({src})")
    for name in sorted(set(rt_exp) & set(tiler_exp)):
        src = tiler_exp[name]
        if "cogzilla_rt" in src or TRANSITIVE_RT_REEXPORTS.get(name) == src:
            continue
        hits.append(f"{name}: rt({rt_exp[name]}) vs tiler({src})")
    return hits


def measure_json_value_in_tiler_sigs(
    crates_dir: pathlib.Path, excluded_paths: set[pathlib.Path]
) -> list[str]:
    hits: list[str] = []
    src_dir = crates_dir / "cogzilla-tiler" / "src"
    for p in iter_non_test_rs_files(src_dir, excluded_paths):
        rel = p.relative_to(REPO_ROOT).as_posix()
        cleaned = strip_cfg_test(
            strip_comments_and_literals(p.read_text(encoding="utf-8"))
        )
        bare_value = bool(JSON_VALUE_IMPORT_RE.search(cleaned))
        for line, is_pub, name, sig in extract_fn_signatures(cleaned):
            if is_pub and (
                JSON_VALUE_RE.search(sig) or (bare_value and BARE_JSON_VALUE_RE.search(sig))
            ):
                hits.append(f"{rel}:{line}: fn {name}")
    return hits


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


def main() -> int:
    if not CONFIG_PATH.exists():
        sys.stderr.write(f"error: missing config file {CONFIG_PATH}\n")
        return 2

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    allowed_edges: dict[str, list[str]] = config["allowed_edges"]
    ratchets: dict[str, int] = config["ratchets"]

    meta = load_cargo_metadata()
    crates_dir = REPO_ROOT / "crates"
    excluded_paths = find_cfg_test_module_paths(crates_dir)

    ok = True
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
        "callback_generic_params": measure_callback_generic_params(
            crates_dir, excluded_paths
        ),
        "pub_fields_on_handles": measure_pub_fields_on_handles(
            crates_dir, excluded_paths
        ),
        "root_export_name_collisions": measure_root_export_name_collisions(crates_dir),
        "json_value_in_tiler_sigs": measure_json_value_in_tiler_sigs(
            crates_dir, excluded_paths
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

    deps_limits: dict[str, int] = config.get("tiler_deps_refs_by_crate", {})
    deps_actual = measure_tiler_deps_refs_by_crate(crates_dir, excluded_paths)
    for sub in sorted(set(deps_limits) | set(deps_actual)):
        limit = deps_limits.get(sub, 0)
        hits = deps_actual.get(sub, [])
        if not check_ratchet(f"tiler_deps_refs[{sub}]", limit, hits, notes):
            ok = False

    if notes:
        print("\nNotes:")
        for note in notes:
            print(f"  {note}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
