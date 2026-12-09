"""Fast checks for the benchmark gate, workflow entry points and published report."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_schema as schema
import bisect_regression
import check_ratchet as ratchet
import render_benchmarks_md as report
import run_suite

ROW = dict(schema_version=1, benchmark_id="BM-control", metric="count", group="cache",
           value=100, unit="lookups", deterministic=True, machine="host", commit="abc", build_flags="release")
ENTRY = {k: ROW[k] for k in ("benchmark_id", "group", "metric", "value", "unit", "deterministic")}
ENTRY.update(tolerance_pct=5, direction="lower_is_better")
NAME = schema.key(ENTRY)
BASE = dict(schema_version=1, entries={NAME: ENTRY}, waivers=[])


class RatchetTests(unittest.TestCase):
    def compare(self, measured, **changes):
        return ratchet.compare([dict(ROW, value=measured)], {NAME: dict(ENTRY, **changes)})

    def test_improvement_recommends_tighten(self):
        errors, notes = self.compare(94)
        self.assertFalse(errors)
        self.assertIn("tighten", notes[0])

    def test_regression_and_exact_boundaries(self):
        self.assertIn(NAME, self.compare(106)[0])
        for value in (95, 100, 105):
            self.assertEqual(self.compare(value), ({}, []))
        self.assertIn(NAME, ratchet.compare([dict(ROW, value=1)], {NAME: dict(ENTRY, value=0)})[0])

    def test_higher_is_better(self):
        self.assertIn(NAME, self.compare(94, direction="higher_is_better")[0])
        errors, notes = self.compare(106, direction="higher_is_better")
        self.assertFalse(errors)
        self.assertIn("tighten", notes[0])

    def test_inclusive_decimal_boundaries(self):
        for direction, outside in [("lower_is_better", 1.100001), ("higher_is_better", 0.899999)]:
            entry = dict(value=1.0, tolerance_pct=10, direction=direction)
            with self.subTest(direction=direction):
                for boundary in (0.9, 1.1, 1.1 + 1e-14, 0.9 - 1e-14):
                    self.assertEqual(self.compare(boundary, **entry), ({}, []))
                self.assertIn(NAME, self.compare(outside, **entry)[0])

    def test_require_groups_checks_only_selected_metrics(self):
        timing = dict(ENTRY, metric="median_us", deterministic=False)
        wasm = dict(ENTRY, group="wasm", metric="raw_bytes")
        entries = {schema.key(e): e for e in (ENTRY, timing, wasm)}
        with tempfile.TemporaryDirectory() as tmp:
            base, results = Path(tmp) / "base", Path(tmp) / "results"
            base.write_text(json.dumps(dict(BASE, entries=entries)))
            results.write_text(json.dumps([ROW]))
            cmd = [sys.executable, HERE / "check_ratchet.py", "--results", results, "--ratchet", base,
                   "--require-groups"]
            for groups, flags, missing in [
                ("cache,zarr", [], [timing]),
                ("cache,zarr", ["--deterministic-only"], []),
                ("all", ["--deterministic-only"], [wasm]),
            ]:
                with self.subTest(groups=groups, flags=flags):
                    run = subprocess.run(cmd + [groups, *flags], capture_output=True, text=True)
                    self.assertEqual(run.returncode, int(bool(missing)))
                    self.assertEqual(run.stderr.splitlines(),
                                     [f"missing required measurement {schema.key(e)}" for e in missing])

    def test_skips_partial_groups_and_full_gate(self):
        skip = {k: v for k, v in ROW.items() if k not in ("metric", "value", "unit")}
        rows = schema.records([dict(skip, skipped=True, skip_reason="no adapter")])
        errors, notes = ratchet.compare(rows, BASE["entries"])
        self.assertFalse(errors)
        self.assertIn("no adapter", notes[0])
        self.assertIn(NAME, ratchet.compare([], BASE["entries"], complete=True)[0])

    def test_waiver_for_each_loss_and_no_history_recycling(self):
        for field, old, new in [("value", 100, 101), ("tolerance_pct", 5, 6), ("removed", 100, None)]:
            with self.subTest(field=field):
                head = deepcopy(BASE)
                if field == "removed":
                    del head["entries"][NAME]
                else:
                    head["entries"][NAME][field] = new
                self.assertTrue(ratchet.check_diff(BASE, head))
                waiver = dict(benchmark_id=ROW["benchmark_id"], metric=ROW["metric"],
                              old_value=old, new_value=new, reason="correctness repair", pr=123)
                head["waivers"] = [dict(waiver, old_value=old-1)]
                self.assertTrue(ratchet.check_diff(BASE, head))
                head["waivers"] = [waiver]
                self.assertEqual(ratchet.check_diff(BASE, ratchet.validate(head)), [])
                self.assertTrue(ratchet.check_diff(dict(BASE, waivers=[waiver]), head))
                with self.assertRaisesRegex(ValueError, "append-only"):
                    ratchet.check_diff(dict(BASE, waivers=[waiver]), BASE)

    def test_new_entries_improvements_and_direction(self):
        for direction, better, worse in [("lower_is_better", 99, 101), ("higher_is_better", 101, 99)]:
            base = deepcopy(BASE)
            base["entries"][NAME]["direction"] = direction
            head = deepcopy(base)
            new = dict(ENTRY, metric="another")
            head["entries"][schema.key(new)] = new
            head["entries"][NAME].update(value=better, tolerance_pct=1)
            self.assertFalse(ratchet.check_diff(base, head))
            head["entries"][NAME]["value"] = worse
            self.assertTrue(ratchet.check_diff(base, head))

    def test_metadata_and_schema_errors(self):
        for field, bad in [("value", float("nan")), ("tolerance_pct", -1), ("direction", "lower"),
                           ("deterministic", "true"), ("benchmark_id", "wrong")]:
            head = deepcopy(BASE)
            head["entries"][NAME][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                ratchet.validate(head)
        with self.assertRaisesRegex(ValueError, "metadata"):
            ratchet.compare([dict(ROW, unit="ms")], BASE["entries"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            schema.records([ROW, ROW])
        with self.assertRaisesRegex(ValueError, "version"):
            schema.records(dict(schema_version=2, records=[]))

    def test_baseline_files(self):
        doc = ratchet.validate(schema.read(HERE / "ratchet.json"))
        self.assertTrue(doc["entries"])
        self.assertEqual(len(schema.records(schema.read(report.SEED))), 24)

    def test_cli_status_and_waiver_is_not_a_suppression(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / name for name in ("base", "head", "results")]
            base, head, results = files
            changed = deepcopy(BASE)
            changed["entries"][NAME]["value"] = 103
            changed["waivers"].append(dict(benchmark_id="BM-control", metric="count", old_value=100,
                                           new_value=103, reason="precision", pr=4))
            for path, doc in zip(files, (BASE, changed, [dict(ROW, value=120)])):
                path.write_text(json.dumps(doc))
            cmd = [sys.executable, HERE / "check_ratchet.py"]
            subprocess.run(cmd + ["--check-diff", "--base-ratchet", base, "--head-ratchet", head],
                           check=True, capture_output=True)
            run = subprocess.run(cmd + ["--results", results, "--ratchet", head], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("regression", run.stderr)


class ReportAndRunnerTests(unittest.TestCase):
    def test_spread_controls_provenance_and_stale_check(self):
        rows = [dict(ROW, metric=m, value=v, unit=u, deterministic=False)
                for m, v, u in [("median_us", 4, "us"), ("p25_us", 3, "us"), ("p75_us", 6, "us"),
                                ("sample_count", 10, "samples")]]
        with tempfile.TemporaryDirectory() as tmp:
            src, md = Path(tmp) / "results", Path(tmp) / "report.md"
            src.write_text(json.dumps(rows))
            cmd = [sys.executable, HERE / "render_benchmarks_md.py", src, "--output", md]
            subprocess.run(cmd, check=True)
            rendered = md.read_text()
            self.assertIn("BM-control | median_us | 4 | us | 3 | 6 | 10", rendered)
            for value in ("host", "abc", "release"):
                self.assertIn(value, rendered)
            subprocess.run(cmd + ["--check"], check=True)
            md.write_text(rendered.replace("median_us", "stale"))
            self.assertEqual(subprocess.run(cmd + ["--check"], capture_output=True).returncode, 1)
            self.assertIn("stale", md.read_text())

    def test_wasm_binary_missing_and_zero_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary, output = Path(tmp) / "tiny.wasm", Path(tmp) / "result"
            cmd = [sys.executable, HERE / "run_suite.py", "--group", "wasm", "--wasm", binary, "--output", output]
            subprocess.run(cmd, check=True)
            self.assertTrue(schema.records(schema.read(output))[0]["skipped"])
            binary.write_bytes(b"\0asm\x01\0\0\0")
            subprocess.run(cmd + ["--deterministic-only"], check=True)
            sizes = {r["metric"]: r["value"] for r in schema.records(schema.read(output))}
            self.assertEqual(sizes, dict(raw_bytes=8, gzip_bytes=28))
            subprocess.run(cmd + ["--max-seconds", "0"], check=True)
            self.assertEqual(schema.records(schema.read(output)), [])

    def test_cogmark_forwarding_and_output(self):
        calls = []
        def run(cmd, **kwargs):
            calls.append(cmd)
            Path(cmd[cmd.index("--schema-json") + 1]).write_text(json.dumps([ROW]))

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result"
            flags = ["--group", "zarr", "--group", "cache", "--deterministic-only", "--max-seconds", "9"]
            with patch.object(sys, "argv", ["runner", "--output", str(output), *flags]), patch.object(subprocess, "run", run):
                run_suite.main()
            self.assertEqual(schema.records(schema.read(output)), [ROW])
        cmd, = calls
        self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == "--group"], ["cache", "zarr"])
        self.assertEqual(cmd[cmd.index("--max-seconds")+1], "9")
        self.assertIn("--deterministic-only", cmd)

    def test_catalog_and_bisection(self):
        with patch.object(sys, "argv", ["runner", "--list", "--group", "all"]), redirect_stdout(StringIO()) as out:
            run_suite.main()
        for group in run_suite.GROUPS:
            self.assertIn(group, out.getvalue())
        history = list(range(10))
        self.assertEqual(bisect_regression.first_bad(history, lambda n: n >= 4), 4)
        for predicate in [lambda _: True, lambda _: False]:
            self.assertIsNone(bisect_regression.first_bad(history, predicate))


class WorkflowHelperTests(unittest.TestCase):
    def test_bisect_attributes_a_dropped_metric(self):
        def measure(tree, sha, section, group, deterministic):
            return {NAME: ROW} if sha < 2 else {}

        self.assertEqual(bisect_regression.locate(None, range(5), NAME, ENTRY, measure), 2)

    def test_bisect_attributes_a_measured_size_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            def git(*args, env=None):
                return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()

            git("init", "-q")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Benchmark test")
            scripts = repo / "scripts"
            scripts.mkdir()
            (scripts / "build-wasm.sh").write_text(
                'mkdir -p examples/wasm-demo/pkg\ncp input.wasm examples/wasm-demo/pkg/cogzilla_wasm_bg.wasm\n')
            binary = repo / "input.wasm"
            binary.write_bytes(b"\0asm\x01\0\0\0")
            git("add", ".")
            old = dict(os.environ, GIT_AUTHOR_DATE="2020-01-01T00:00:00Z", GIT_COMMITTER_DATE="2020-01-01T00:00:00Z")
            git("commit", "-qm", "baseline", env=old)
            binary.write_bytes(binary.read_bytes() + b"\0\x02\x01x")
            git("commit", "-qam", "larger package (#123)")
            culprit = git("rev-parse", "HEAD")
            git("commit", "--allow-empty", "-qm", "later merge")
            row = dict(ROW, benchmark_id="wasm-simd128", metric="raw_bytes", group="wasm",
                       unit="bytes", value=binary.stat().st_size)
            entry = dict(ENTRY, benchmark_id=row["benchmark_id"], metric=row["metric"],
                         group="wasm", unit="bytes", value=8, tolerance_pct=0)
            (repo / "ratchet.json").write_text(json.dumps(dict(BASE, entries={schema.key(entry): entry})))
            (repo / "results.json").write_text(json.dumps([row]))
            run = subprocess.run([sys.executable, HERE / "bisect_regression.py", "--results", "results.json",
                                  "--ratchet", "ratchet.json"], cwd=repo, text=True, capture_output=True, check=True)
            self.assertIn(f"{culprit} larger package (#123)", run.stdout)
            self.assertEqual(git("show", "-s", "--format=%s", "HEAD"), "later merge")
            self.assertEqual(git("worktree", "list").count("\n"), 0)

    def test_release_requires_a_full_passing_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            gh = Path(tmp) / "gh"
            gh.write_text('#!/bin/sh\ncase "$*" in *"/jobs"*) echo "$JOB_ID";; *) echo 42;; esac\n')
            gh.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], GITHUB_REPOSITORY="owner/repo")
            for job, expected in [("123", 0), ("", 1)]:
                run = subprocess.run(["bash", HERE / "check_release_bench.sh"], env=dict(env, JOB_ID=job),
                                     capture_output=True)
                self.assertEqual(run.returncode, expected)


if __name__ == "__main__":
    unittest.main()
