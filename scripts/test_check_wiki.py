#!/usr/bin/env python3
"""Unit tests for scripts/check_wiki.py."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_wiki  # noqa: E402


def _scaffold_repo(root: Path) -> None:
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/*"]\n',
        encoding="utf-8",
    )
    (root / "crates" / "cogzilla-io" / "src").mkdir(parents=True)
    (root / "crates" / "cogzilla-io" / "Cargo.toml").write_text(
        '[package]\nname = "cogzilla-io"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (root / "crates" / "cogzilla-io" / "src" / "lib.rs").write_text(
        "pub fn test_eof_coalescing() {}\n",
        encoding="utf-8",
    )
    (root / "docs" / "engineering" / "invariants").mkdir(parents=True)
    (root / "docs" / "engineering" / "runbooks").mkdir(parents=True)
    (root / "AGENTS.md").write_text(
        "# Agents\n\nSee [EOF invariant](docs/engineering/invariants/eof.md).\n",
        encoding="utf-8",
    )
    (root / "docs" / "engineering" / "invariants" / "eof.md").write_text(
        "---\n"
        "title: EOF-aware coalescing\n"
        "kind: invariant\n"
        "crates: [cogzilla-io]\n"
        "paths:\n"
        "  - crates/cogzilla-io/src/lib.rs\n"
        "  - crates/cogzilla-io/src/*.rs\n"
        "enforced_by:\n"
        "  - crates/cogzilla-io/src/lib.rs::test_eof_coalescing\n"
        "---\n"
        "\n"
        "# EOF-aware coalescing\n\n"
        "See [lib.rs](../../../crates/cogzilla-io/src/lib.rs).\n",
        encoding="utf-8",
    )
    (root / "docs" / "engineering" / "runbooks" / "testing.md").write_text(
        "---\n"
        "title: Local testing\n"
        "kind: runbook\n"
        "paths:\n"
        "  - crates/cogzilla-io\n"
        "---\n"
        "\n"
        "# Local testing\n\n"
        "Run `cargo test`.\n",
        encoding="utf-8",
    )


class TestCheckWiki(unittest.TestCase):
    def test_valid_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            pages, errors, warnings = check_wiki.load_and_validate_repo(root)
            self.assertEqual(errors, [])
            self.assertEqual(warnings, [])
            self.assertEqual(len(pages), 2)

    def test_valid_repo_passes_without_agents_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            (root / "AGENTS.md").unlink()
            pages, errors, warnings = check_wiki.load_and_validate_repo(root)
            self.assertEqual(errors, [])
            self.assertEqual(warnings, [])
            self.assertEqual(len(pages), 2)

    def test_crate_and_index_kinds_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            (root / "docs" / "engineering" / "crates").mkdir(parents=True)
            (root / "docs" / "engineering" / "crates.md").write_text(
                "---\n"
                "title: Workspace crates\n"
                "kind: index\n"
                "paths: [Cargo.toml]\n"
                "---\n\nSee [cogzilla-io](crates/cogzilla-io.md).\n",
                encoding="utf-8",
            )
            (root / "docs" / "engineering" / "crates" / "cogzilla-io.md").write_text(
                "---\n"
                "title: cogzilla-io\n"
                "kind: crate\n"
                "crates: [cogzilla-io]\n"
                "paths: [crates/cogzilla-io]\n"
                "---\n\nInternal map.\n",
                encoding="utf-8",
            )
            pages, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertEqual(errors, [])
            self.assertEqual(len(pages), 4)

    def test_ignores_links_in_fences_and_inline_code(self) -> None:
        md = (
            "Normal [real](a.md) and `[fake](nope.md)` and ``[fake2](nope2.md)``.\n"
            "```markdown\n"
            "[fenced](missing.md)\n"
            "```\n"
            "~~~text\n"
            "[tilde](missing2.md)\n"
            "~~~\n"
            "External [web](https://example.com) and [anchor](#heading).\n"
        )
        links = check_wiki.extract_relative_links(md)
        self.assertEqual(links, [(1, "a.md")])

    def test_broken_link_in_agents_md_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            (root / "AGENTS.md").write_text(
                "# Agents\n\n[broken](docs/does-not-exist.md)\n",
                encoding="utf-8",
            )
            _, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertTrue(any("broken relative link" in e for e in errors), errors)

    def test_missing_enforced_by_symbol_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            page = root / "docs" / "engineering" / "invariants" / "eof.md"
            page.write_text(
                page.read_text(encoding="utf-8").replace(
                    "test_eof_coalescing", "renamed_or_deleted_test"
                ),
                encoding="utf-8",
            )
            _, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertTrue(any("not found in" in e for e in errors), errors)

    def test_unenforced_is_accepted_on_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            page = root / "docs" / "engineering" / "invariants" / "eof.md"
            page.write_text(
                page.read_text(encoding="utf-8").replace(
                    "crates/cogzilla-io/src/lib.rs::test_eof_coalescing",
                    "unenforced",
                ),
                encoding="utf-8",
            )
            _, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertEqual(errors, [])

    def test_unknown_frontmatter_key_and_crate_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            page = root / "docs" / "engineering" / "runbooks" / "testing.md"
            page.write_text(
                "---\n"
                "title: Local testing\n"
                "kind: runbook\n"
                "crates: [not-a-real-crate]\n"
                "paths: [crates/cogzilla-io]\n"
                "bogus: oops\n"
                "---\n\nBody.\n",
                encoding="utf-8",
            )
            _, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertTrue(any("unknown frontmatter keys" in e for e in errors), errors)
            self.assertTrue(any("unknown workspace crate" in e for e in errors), errors)

    def test_directory_kind_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            page = root / "docs" / "engineering" / "runbooks" / "testing.md"
            page.write_text(
                "---\n"
                "title: Misplaced\n"
                "kind: invariant\n"
                "paths: [crates/cogzilla-io]\n"
                "enforced_by: [unenforced]\n"
                "---\n\nBody.\n",
                encoding="utf-8",
            )
            _, errors, _ = check_wiki.load_and_validate_repo(root)
            self.assertTrue(any("must have kind 'runbook'" in e for e in errors), errors)

    def test_for_lookup_matches_file_dir_and_glob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = check_wiki.main(
                    ["--repo-root", str(root), "for", "crates/cogzilla-io/src/lib.rs"]
                )
            self.assertEqual(rc, 0)
            out = stdout.getvalue()
            self.assertIn("docs/engineering/invariants/eof.md", out)
            self.assertIn("docs/engineering/runbooks/testing.md", out)
            self.assertLess(
                out.index("docs/engineering/invariants/eof.md"),
                out.index("docs/engineering/runbooks/testing.md"),
            )

    def test_long_page_warns_but_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _scaffold_repo(root)
            page = root / "docs" / "engineering" / "runbooks" / "testing.md"
            page.write_text(
                page.read_text(encoding="utf-8") + ("line\n" * 310),
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = check_wiki.main(["--repo-root", str(root), "check"])
            self.assertEqual(rc, 0)
            self.assertIn("exceeds soft budget", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
