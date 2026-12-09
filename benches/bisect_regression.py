#!/usr/bin/env python3
"""Localize nightly failures on the last day's first-parent history against a fixed ratchet."""

import argparse
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from bench_schema import key, read, records
from check_ratchet import compare, validate
from run_suite import WASM, wasm_records


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def first_bad(commits, probe):
    """Require reproducible endpoints before attributing the transition."""
    if len(commits) < 2 or probe(commits[0]) or not probe(commits[-1]):
        return None
    good, bad = 0, len(commits) - 1
    while bad - good > 1:
        mid = (good + bad) // 2
        if probe(commits[mid]):
            bad = mid
        else:
            good = mid
    return commits[bad]


def measure_revision(tree, sha, section, group, deterministic):
    """Build the revision being tested and collect its smallest runnable section."""
    git("checkout", "--detach", sha, cwd=tree)
    env = dict(os.environ, CARGO_TARGET_DIR=str(Path("target").resolve()))
    if group == "wasm":
        subprocess.run(["bash", "scripts/build-wasm.sh", "simd128"], cwd=tree, env=env,
                       stdout=sys.stderr, check=True)
        rows = wasm_records(tree / WASM, repo=tree)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "result.json"
            cmd = ["cargo", "run", "--locked", "--release", "-p", "cogmark", "--",
                   "--only", section, "--schema-json", result, "--results-dir", tmp,
                   "--fixtures", str(Path("benches/fixtures").resolve())]
            if deterministic:
                cmd.append("--deterministic-only")
            subprocess.run(cmd, cwd=tree, env=env, stdout=sys.stderr, check=True)
            rows = records(read(result))
    return {key(r): r for r in rows if not r.get("skipped")}


def locate(tree, commits, name, entry, measure):
    section = "-".join(entry["benchmark_id"].split("-")[:2])

    def probe(sha):
        rows = measure(tree, sha, section, entry["group"], entry["deterministic"])
        if name not in rows:
            raise ValueError(f"{sha} has no measurement for {name}")
        failures, _ = compare([rows[name]], {name: entry})
        return bool(failures)

    return first_bad(commits, probe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--ratchet", default="benches/ratchet.json")
    args = p.parse_args()
    entries = validate(read(args.ratchet))["entries"]
    failures, _ = compare(records(read(args.results)), entries, complete=True)
    base = git("rev-list", "-1", "--first-parent", "--before=24 hours ago", "HEAD")
    commits = [base, *git("rev-list", "--reverse", "--first-parent", f"{base}..HEAD").splitlines()] if base else []
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "checkout"
        git("worktree", "add", "--detach", str(tree), "HEAD")
        # A single section can emit several failing metrics.
        measure = lru_cache(maxsize=None)(measure_revision)
        try:
            for name, message in failures.items():
                print(message)
                try:
                    culprit = locate(tree, commits, name, entries[name], measure)
                    if culprit:
                        print("First failing first-parent commit:", git("show", "-s", "--format=%H %s", culprit))
                    else:
                        print("Unresolved: no verified passing-to-failing interval in the last day.")
                except (ValueError, subprocess.CalledProcessError, OSError) as exc:
                    print(f"Unresolved: revision could not be measured ({exc}).")
        finally:
            git("worktree", "remove", "--force", str(tree))


if __name__ == "__main__":
    main()
