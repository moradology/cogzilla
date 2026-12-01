#!/usr/bin/env python3
"""Decide whether a release tag should update floating Docker tags.

Given a release tag (e.g. ``v0.14.1``) and the repository's ``v*`` git tags,
emits two GitHub Actions step outputs:

- ``is_highest_minor``: ``true`` iff the tag is a stable ``vMAJOR.MINOR.PATCH``
  release and has the highest patch version among all stable ``v*`` tags
  sharing the same ``MAJOR.MINOR``.
- ``is_highest_overall``: ``true`` iff the tag is a stable
  ``vMAJOR.MINOR.PATCH`` release and is the highest among all stable ``v*``
  tags in the repository.

Prerelease tags (e.g. ``v0.15.0-rc.1``) and non-semver tags never qualify for
floating tags and are ignored when ranking stable releases.
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Iterable

STABLE_SEMVER_RE = re.compile(r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def parse_stable_semver(tag: str) -> tuple[int, int, int] | None:
    """Return ``(major, minor, patch)`` for a stable ``vMAJOR.MINOR.PATCH`` tag."""
    match = STABLE_SEMVER_RE.match(tag.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def compute_floating_tags(
    current_tag: str, all_tags: Iterable[str]
) -> tuple[bool, bool]:
    """Return ``(is_highest_minor, is_highest_overall)`` for ``current_tag``."""
    current = parse_stable_semver(current_tag)
    if current is None:
        return (False, False)

    stable = [
        ver for tag in all_tags if (ver := parse_stable_semver(tag)) is not None
    ]
    stable.append(current)

    same_minor = [ver for ver in stable if ver[:2] == current[:2]]
    is_highest_minor = current == max(same_minor)
    is_highest_overall = current == max(stable)
    return (is_highest_minor, is_highest_overall)


def list_git_tags() -> list[str]:
    """List all ``v*`` tags in the current git repository."""
    result = subprocess.run(
        ["git", "tag", "--list", "v*"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not args[0].strip():
        print(
            "usage: release_docker_tags.py <release-tag>",
            file=sys.stderr,
        )
        return 2

    is_highest_minor, is_highest_overall = compute_floating_tags(
        args[0], list_git_tags()
    )
    print(f"is_highest_minor={'true' if is_highest_minor else 'false'}")
    print(f"is_highest_overall={'true' if is_highest_overall else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
