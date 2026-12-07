#!/usr/bin/env python3
"""Validate and query Cogzilla's engineering docs.

Usage:
  python3 scripts/check_wiki.py                  # validate docs/engineering/ (and AGENTS.md if present)
  python3 scripts/check_wiki.py check            # same as above
  python3 scripts/check_wiki.py for <path> ...   # list invariants/runbooks covering <path>
  python3 scripts/check_wiki.py list             # print a generated index of all pages
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python < 3.11 (e.g. macOS CLT Python 3.9)
    tomllib = None

ALLOWED_KINDS = frozenset({"index", "crate", "invariant", "runbook"})
ALLOWED_KEYS = frozenset({"title", "kind", "paths", "enforced_by", "crates"})
DIR_KIND_MAP = {
    "crates": "crate",
    "invariants": "invariant",
    "runbooks": "runbook",
}
SOFT_MAX_LINES = 300

LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})")


@dataclass(frozen=True)
class WikiPage:
    rel_path: str
    title: str
    kind: str
    paths: tuple[str, ...]
    enforced_by: tuple[str, ...]
    crates: tuple[str, ...]
    line_count: int


def parse_frontmatter(text: str) -> tuple[dict[str, object], str, list[str]]:
    """Parse a minimal YAML frontmatter block (scalars and string lists).

    Returns (metadata, body, errors).
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text, ["missing YAML frontmatter opening '---' on line 1"]

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text, ["unterminated YAML frontmatter (missing closing '---')"]

    meta: dict[str, object] = {}
    errors: list[str] = []
    current_list_key: str | None = None

    for line_no, raw in enumerate(lines[1:end_idx], start=2):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("- "):
            if current_list_key is None:
                errors.append(f"line {line_no}: list item without preceding key")
                continue
            item = _unquote(stripped[2:].strip())
            cast_list = meta[current_list_key]
            assert isinstance(cast_list, list)
            cast_list.append(item)
            continue

        if ":" not in raw:
            errors.append(f"line {line_no}: expected 'key: value', got {raw!r}")
            current_list_key = None
            continue

        key_part, val_part = raw.split(":", 1)
        key = key_part.strip()
        val = val_part.strip()

        if not key:
            errors.append(f"line {line_no}: empty frontmatter key")
            current_list_key = None
            continue

        if key in meta:
            errors.append(f"line {line_no}: duplicate frontmatter key {key!r}")
            current_list_key = None
            continue

        if val == "":
            meta[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                meta[key] = []
            else:
                meta[key] = [_unquote(part.strip()) for part in inner.split(",")]
            current_list_key = None
        else:
            meta[key] = _unquote(val)
            current_list_key = None

    body = "\n".join(lines[end_idx + 1 :])
    return meta, body, errors


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def strip_code_from_markdown(text: str) -> str:
    """Replace fenced code blocks and inline code spans with spaces, preserving line numbers."""
    out_lines: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0

    for line in text.splitlines():
        m = FENCE_RE.match(line)
        if in_fence_char is None:
            if m:
                fence = m.group(2)
                in_fence_char = fence[0]
                in_fence_len = len(fence)
                out_lines.append("")
                continue
            out_lines.append(_strip_inline_code(line))
        else:
            if m and m.group(2)[0] == in_fence_char and len(m.group(2)) >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
            out_lines.append("")

    return "\n".join(out_lines)


def _strip_inline_code(line: str) -> str:
    result: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            tick_end = i
            while tick_end < n and line[tick_end] == "`":
                tick_end += 1
            tick_len = tick_end - i
            close = line.find("`" * tick_len, tick_end)
            if close != -1:
                result.append(" " * (close + tick_len - i))
                i = close + tick_len
                continue
        result.append(line[i])
        i += 1
    return "".join(result)


def extract_relative_links(text: str) -> list[tuple[int, str]]:
    """Return (1-based line_no, raw_target) for non-external Markdown links."""
    cleaned = strip_code_from_markdown(text)
    links: list[tuple[int, str]] = []
    for line_no, line in enumerate(cleaned.splitlines(), start=1):
        for match in LINK_RE.finditer(line):
            target = match.group(3)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            links.append((line_no, target))
    return links


def _extract_toml_workspace_members(text: str) -> list[str]:
    in_workspace = False
    collecting = False
    members: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_workspace = line == "[workspace]"
            collecting = False
            continue
        if not in_workspace:
            continue
        if not collecting and re.match(r"^members\s*=", line):
            collecting = True
            line = line.split("=", 1)[1].strip()
        if collecting:
            members.extend(re.findall(r'"([^"]+)"', line))
            if "]" in line:
                collecting = False
    return members


def _extract_toml_package_name(text: str) -> str | None:
    in_package = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_package = line == "[package]"
            continue
        if in_package:
            m = re.match(r'^name\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    return None


def workspace_crate_names(repo_root: Path) -> set[str]:
    """Read workspace package names from Cargo.toml members."""
    root_toml = repo_root / "Cargo.toml"
    if not root_toml.is_file():
        return set()
    if tomllib is not None:
        with root_toml.open("rb") as f:
            data = tomllib.load(f)
        members = data.get("workspace", {}).get("members", [])
    else:
        members = _extract_toml_workspace_members(root_toml.read_text(encoding="utf-8"))

    names: set[str] = set()
    for member in members:
        for member_dir in repo_root.glob(member):
            manifest = member_dir / "Cargo.toml"
            if not manifest.is_file():
                continue
            if tomllib is not None:
                with manifest.open("rb") as mf:
                    mdata = tomllib.load(mf)
                pkg_name = mdata.get("package", {}).get("name")
            else:
                pkg_name = _extract_toml_package_name(manifest.read_text(encoding="utf-8"))
            if isinstance(pkg_name, str):
                names.add(pkg_name)
    return names


def _is_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in ("*", "?", "["))


def path_pattern_exists(repo_root: Path, pattern: str) -> bool:
    if not pattern or pattern.startswith("/") or ".." in Path(pattern).parts:
        return False
    if _is_glob(pattern):
        return any(repo_root.glob(pattern))
    return (repo_root / pattern).exists()


def path_matches_pattern(target_rel: str, pattern: str) -> bool:
    """Return True if repo-relative target_rel is covered by a page's path pattern."""
    norm_target = target_rel.strip("./")
    norm_pat = pattern.strip("./").rstrip("/")
    if not norm_pat:
        return False
    if _is_glob(norm_pat):
        return fnmatch.fnmatch(norm_target, norm_pat)
    return norm_target == norm_pat or norm_target.startswith(norm_pat + "/")


def validate_enforced_by(repo_root: Path, entry: str) -> str | None:
    """Return an error string if an enforced_by entry is invalid, else None."""
    if entry == "unenforced":
        return None
    if "::" in entry:
        file_part, symbol = entry.split("::", 1)
        if not file_part or not symbol:
            return f"malformed enforced_by entry {entry!r} (expected 'path::symbol')"
    else:
        file_part, symbol = entry, None

    if file_part.startswith("/") or ".." in Path(file_part).parts:
        return f"enforced_by path must be repo-relative: {entry!r}"

    target = repo_root / file_part
    if not target.exists():
        return f"enforced_by target does not exist: {file_part!r}"

    if symbol is not None:
        if not target.is_file():
            return f"enforced_by symbol target must be a file: {file_part!r}"
        content = target.read_text(encoding="utf-8", errors="replace")
        if symbol not in content:
            return f"enforced_by symbol {symbol!r} not found in {file_part!r}"

    return None


def validate_links_in_file(repo_root: Path, md_file: Path) -> list[str]:
    errors: list[str] = []
    rel = md_file.relative_to(repo_root).as_posix()
    text = md_file.read_text(encoding="utf-8")
    resolved_root = repo_root.resolve()

    for line_no, raw_target in extract_relative_links(text):
        path_only = raw_target.split("#", 1)[0]
        if not path_only:
            continue
        candidate = (md_file.parent / path_only).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError:
            errors.append(f"{rel}:{line_no}: link escapes repository root: {raw_target!r}")
            continue
        if not candidate.exists():
            errors.append(f"{rel}:{line_no}: broken relative link: {raw_target!r}")

    return errors


def load_and_validate_repo(
    repo_root: Path,
) -> tuple[list[WikiPage], list[str], list[str]]:
    """Validate AGENTS.md and docs/engineering/**/*.md.

    Returns (pages, errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []
    pages: list[WikiPage] = []

    agents_md = repo_root / "AGENTS.md"
    if agents_md.is_file():
        errors.extend(validate_links_in_file(repo_root, agents_md))

    eng_dir = repo_root / "docs" / "engineering"
    if not eng_dir.is_dir():
        errors.append("docs/engineering: missing engineering docs directory")
        return pages, errors, warnings

    valid_crates = workspace_crate_names(repo_root)
    md_files = sorted(eng_dir.rglob("*.md"))
    if not md_files:
        errors.append("docs/engineering: no markdown pages found")
        return pages, errors, warnings

    for md_file in md_files:
        rel = md_file.relative_to(repo_root).as_posix()
        text = md_file.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        if line_count > SOFT_MAX_LINES:
            warnings.append(
                f"{rel}: {line_count} lines exceeds soft budget ({SOFT_MAX_LINES}); consider keeping pages focused"
            )

        meta, _body, fm_errors = parse_frontmatter(text)
        for err in fm_errors:
            errors.append(f"{rel}: frontmatter: {err}")

        unknown_keys = sorted(set(meta.keys()) - ALLOWED_KEYS)
        if unknown_keys:
            errors.append(f"{rel}: unknown frontmatter keys: {', '.join(unknown_keys)}")

        title = meta.get("title")
        if not isinstance(title, str) or not title.strip():
            errors.append(f"{rel}: frontmatter 'title' must be a non-empty string")
            title = ""

        kind = meta.get("kind")
        if not isinstance(kind, str) or kind not in ALLOWED_KINDS:
            errors.append(
                f"{rel}: frontmatter 'kind' must be one of {sorted(ALLOWED_KINDS)}, got {kind!r}"
            )
            kind = ""

        # Enforce directory/kind agreement when under invariants/ or runbooks/.
        sub_parts = md_file.relative_to(eng_dir).parts
        if len(sub_parts) >= 2 and sub_parts[0] in DIR_KIND_MAP:
            expected_kind = DIR_KIND_MAP[sub_parts[0]]
            if kind and kind != expected_kind:
                errors.append(
                    f"{rel}: file under {sub_parts[0]}/ must have kind '{expected_kind}', got '{kind}'"
                )

        paths_val = meta.get("paths")
        paths: list[str] = []
        if not isinstance(paths_val, list) or not paths_val:
            errors.append(f"{rel}: frontmatter 'paths' must be a non-empty list")
        else:
            for p in paths_val:
                if not isinstance(p, str) or not p.strip():
                    errors.append(f"{rel}: frontmatter 'paths' contains empty entry")
                elif not path_pattern_exists(repo_root, p):
                    errors.append(f"{rel}: frontmatter path does not exist: {p!r}")
                else:
                    paths.append(p)

        enforced_val = meta.get("enforced_by")
        enforced_by: list[str] = []
        if kind == "invariant":
            if not isinstance(enforced_val, list) or not enforced_val:
                errors.append(
                    f"{rel}: invariant pages must declare a non-empty 'enforced_by' list (or ['unenforced'])"
                )
            else:
                for entry in enforced_val:
                    if not isinstance(entry, str) or not entry.strip():
                        errors.append(f"{rel}: frontmatter 'enforced_by' contains empty entry")
                        continue
                    err = validate_enforced_by(repo_root, entry)
                    if err:
                        errors.append(f"{rel}: {err}")
                    else:
                        enforced_by.append(entry)
        elif enforced_val is not None:
            if not isinstance(enforced_val, list):
                errors.append(f"{rel}: frontmatter 'enforced_by' must be a list")
            else:
                for entry in enforced_val:
                    if not isinstance(entry, str) or not entry.strip():
                        errors.append(f"{rel}: frontmatter 'enforced_by' contains empty entry")
                        continue
                    err = validate_enforced_by(repo_root, entry)
                    if err:
                        errors.append(f"{rel}: {err}")
                    else:
                        enforced_by.append(entry)

        crates_val = meta.get("crates")
        crates: list[str] = []
        if crates_val is not None:
            if not isinstance(crates_val, list):
                errors.append(f"{rel}: frontmatter 'crates' must be a list")
            else:
                for crate in crates_val:
                    if not isinstance(crate, str) or not crate.strip():
                        errors.append(f"{rel}: frontmatter 'crates' contains empty entry")
                    elif valid_crates and crate not in valid_crates:
                        errors.append(f"{rel}: unknown workspace crate {crate!r}")
                    else:
                        crates.append(crate)

        errors.extend(validate_links_in_file(repo_root, md_file))

        pages.append(
            WikiPage(
                rel_path=rel,
                title=title,
                kind=kind,
                paths=tuple(paths),
                enforced_by=tuple(enforced_by),
                crates=tuple(crates),
                line_count=line_count,
            )
        )

    return pages, errors, warnings


def lookup_pages_for_paths(
    pages: Iterable[WikiPage], query_paths: Iterable[str]
) -> list[WikiPage]:
    matched: list[WikiPage] = []
    seen: set[str] = set()
    queries = [q.strip("./") for q in query_paths if q.strip()]
    for page in pages:
        if page.rel_path in seen:
            continue
        if any(
            path_matches_pattern(q, pat)
            for q in queries
            for pat in page.paths
        ):
            seen.add(page.rel_path)
            matched.append(page)
    kind_priority = {"invariant": 0, "crate": 1, "runbook": 2, "index": 3}
    matched.sort(key=lambda p: (kind_priority.get(p.kind, 99), p.rel_path))
    return matched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and query Cogzilla's AGENTS.md and docs/engineering/ notes."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("check", help="Validate AGENTS.md and docs/engineering/ (default)")
    sub.add_parser("list", help="Print a generated index of all engineering pages")
    p_for = sub.add_parser("for", help="List pages covering one or more repo paths")
    p_for.add_argument("paths", nargs="+", help="Repo-relative file or directory paths")

    args = parser.parse_args(argv)
    cmd = args.command or "check"
    repo_root = args.repo_root.resolve()

    pages, errors, warnings = load_and_validate_repo(repo_root)

    if cmd == "check":
        for warn in warnings:
            print(f"warning: {warn}", file=sys.stderr)
        if errors:
            for err in errors:
                print(f"error: {err}", file=sys.stderr)
            print(
                f"check_wiki: FAILED ({len(errors)} error(s) across {len(pages)} page(s))",
                file=sys.stderr,
            )
            return 1
        print(f"check_wiki: OK ({len(pages)} engineering page(s) validated)")
        return 0

    if cmd == "list":
        by_kind: dict[str, list[WikiPage]] = {}
        for page in pages:
            by_kind.setdefault(page.kind or "unknown", []).append(page)
        kind_order = {"index": 0, "crate": 1, "invariant": 2, "runbook": 3}
        for kind in sorted(by_kind, key=lambda k: (kind_order.get(k, 99), k)):
            heading = "index" if kind == "index" else f"{kind}s"
            print(f"## {heading}")
            for page in by_kind[kind]:
                print(f"- [{page.title}]({page.rel_path})")
        return 0

    if cmd == "for":
        matched = lookup_pages_for_paths(pages, args.paths)
        if not matched:
            print("No engineering notes match the given path(s).")
            return 0
        for page in matched:
            enforced = f" | enforced_by: {', '.join(page.enforced_by)}" if page.enforced_by else ""
            print(f"[{page.kind}] {page.rel_path} — {page.title}{enforced}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
