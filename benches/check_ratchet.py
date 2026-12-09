#!/usr/bin/env python3
"""Check a benchmark run or review a proposed baseline change."""

import argparse
import math
import sys

from run_suite import GROUPS
from bench_schema import key, number, read, records, require, strings, version


def validate(doc):
    version(doc)
    require(isinstance(doc.get("entries"), dict), "expected entries object")
    for name, entry in doc["entries"].items():
        strings(entry, "benchmark_id", "metric", "unit", "group")
        require(key(entry) == name, f"mismatched key {name}")
        require(entry.get("direction") in ("lower_is_better", "higher_is_better"), f"{name}: direction")
        require(number(entry.get("value")), f"{name}: value")
        require(number(entry.get("tolerance_pct")) and entry["tolerance_pct"] >= 0, f"{name}: tolerance")
        require(type(entry.get("deterministic")) is bool, f"{name}: deterministic")
    require(isinstance(doc.get("waivers"), list), "expected waivers array")
    for w in doc["waivers"]:
        strings(w, "benchmark_id", "metric", "reason")
        require(number(w.get("old_value")), "invalid waiver old_value")
        require("new_value" in w and (w["new_value"] is None or number(w["new_value"])), "invalid waiver new_value")
        require(type(w.get("pr")) is int and w["pr"] > 0, "expected positive waiver PR number")
    return doc


def loss(entry, value):
    delta = value - entry["value"]
    return delta if entry["direction"] == "lower_is_better" else -delta


def compare(rows, entries, complete=False, require_groups=(), deterministic_only=False):
    failures, notes, seen = {}, [], set()
    for row in rows:
        if row.get("skipped"):
            notes.append(f"skipped {row['benchmark_id']}: {row['skip_reason']}")
            continue
        name = key(row)
        if name not in entries:
            continue
        seen.add(name)
        entry = entries[name]
        require(all(row[k] == entry[k] for k in ("group", "unit", "deterministic")), f"{name}: metadata changed")
        value = row["value"]
        margin = abs(entry["value"]) * entry["tolerance_pct"] / 100
        detail = f"{name}: {entry['value']} -> {row['value']} {entry['unit']}"
        lower, upper = entry["value"] - margin, entry["value"] + margin
        below = value < lower and not math.isclose(value, lower, rel_tol=1e-12, abs_tol=1e-12)
        above = value > upper and not math.isclose(value, upper, rel_tol=1e-12, abs_tol=1e-12)
        lower_is_better = entry["direction"] == "lower_is_better"
        if (above and lower_is_better) or (below and not lower_is_better):
            failures[name] = f"regression {detail}"
        elif below or above:
            notes.append(f"tighten {detail}")
    for name in sorted(entries.keys() - seen):
        entry = entries[name]
        selected = entry["group"] in require_groups or "all" in require_groups
        if complete or (selected and (entry["deterministic"] or not deterministic_only)):
            failures[name] = f"missing required measurement {name}"
    return failures, notes


def check_diff(base, head):
    history = base["waivers"]
    require(head["waivers"][:len(history)] == history, "waiver history must be append-only")
    fresh = head["waivers"][len(history):]
    errors = []
    for name, old in base["entries"].items():
        new = head["entries"].get(name)
        changes = []
        if new is None:
            changes.append(("removed", old["value"], None))
        else:
            require(all(old[k] == new[k] for k in ("direction", "group", "unit", "deterministic")),
                    f"{name}: incompatible metric definition")
            if loss(old, new["value"]) > 0:
                changes.append(("value", old["value"], new["value"]))
            if new["tolerance_pct"] > old["tolerance_pct"]:
                changes.append(("tolerance_pct", old["tolerance_pct"], new["tolerance_pct"]))
        for field, before, after in changes:
            for i, waiver in enumerate(fresh):
                if (key(waiver), waiver["old_value"], waiver["new_value"]) == (name, before, after):
                    fresh.pop(i)
                    break
            else:
                errors.append(f"{name}: {field} {before} -> {after} requires a waiver")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--results")
    mode.add_argument("--check-diff", action="store_true")
    p.add_argument("--ratchet", default="benches/ratchet.json")
    p.add_argument("--base-ratchet")
    p.add_argument("--head-ratchet")
    p.add_argument("--require-complete", action="store_true", help="Require every committed metric on a full run")
    p.add_argument("--require-groups", help="Require metrics from these comma-separated groups (or all)")
    p.add_argument("--deterministic-only", action="store_true", help="Only require deterministic metrics in selected groups")
    args = p.parse_args()
    if args.check_diff:
        if not args.base_ratchet or not args.head_ratchet:
            p.error("--check-diff requires --base-ratchet and --head-ratchet")
        errors = check_diff(validate(read(args.base_ratchet)), validate(read(args.head_ratchet)))
    else:
        groups = {group.strip() for group in args.require_groups.split(",")} if args.require_groups is not None else set()
        unknown = groups.difference(GROUPS, {"all"})
        if unknown:
            p.error(f"unknown required groups: {sorted(unknown)}")
        failures, notes = compare(records(read(args.results)), validate(read(args.ratchet))["entries"],
                                  args.require_complete, groups, args.deterministic_only)
        for note in notes:
            print(note)
        errors = failures.values()
    for message in errors:
        print(message, file=sys.stderr)
    if not errors:
        print("Ratchet passed")
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        sys.exit(f"Invalid ratchet input: {exc}")
