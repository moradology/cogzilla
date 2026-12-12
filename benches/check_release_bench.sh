#!/usr/bin/env bash
# A selected/partial or skipped PR run cannot authorize publication.
set -euo pipefail
sha=$(git rev-parse HEAD)
api="repos/$GITHUB_REPOSITORY/actions"
runs=$(gh api --paginate "$api/workflows/bench.yml/runs?branch=main&head_sha=$sha&status=success&per_page=100" \
  --jq '.workflow_runs[] | select(.event == "schedule" or .event == "workflow_dispatch") | .id')
for run in $runs; do
  passed=$(gh api "$api/runs/$run/jobs" --jq '.jobs[] | select(.name == "Full benchmark suite" and .conclusion == "success") | .id')
  if [[ -n "$passed" ]]; then
    echo "Full benchmark suite passed for $sha in run $run"
    exit 0
  fi
done
echo "::error::Run the full COGMark workflow on main for $sha before tagging the release."
exit 1
