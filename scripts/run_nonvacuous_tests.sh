#!/usr/bin/env bash
# Execute a test command (typically a filtered `cargo test` invocation) and
# fail if either the command exits non-zero OR zero tests actually passed.
#
# Prevents silent vacuous passes when a test filter goes stale or a target
# compiles zero matching test cases (e.g. moradology/cogzilla#3038).
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "::error::run_nonvacuous_tests.sh requires a command to execute" >&2
  exit 2
fi

log="$(mktemp)"
cleanup() {
  rm -f "$log"
}
trap cleanup EXIT

status=0
"$@" 2>&1 | tee "$log" || status=$?
if [[ $status -ne 0 ]]; then
  exit "$status"
fi

# Strip ANSI escape codes and sum all `test result: ok. N passed;` totals.
# Works for standard libtest output and wasm-bindgen-test-runner output.
total_passed="$(
  python3 - "$log" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
matches = re.findall(r"test result: ok\.\s+(\d+)\s+passed;", clean)
print(sum(int(m) for m in matches))
PY
)"

if [[ -z "$total_passed" || "$total_passed" -le 0 ]]; then
  echo "::error::Expected at least one passing test, but 0 tests passed for: $*" >&2
  exit 1
fi

echo "Non-vacuous test gate passed: ${total_passed} test(s) passed for: $*"
