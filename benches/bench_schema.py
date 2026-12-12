"""Shared validation for cogmark and suite schema v1 files."""

import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"duplicate JSON key {key}")
            obj[key] = value
        return obj

    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def strings(row, *fields):
    for field in fields:
        require(isinstance(row.get(field), str) and row[field].strip(), f"invalid {field} in {row}")


def version(obj):
    require(isinstance(obj, dict) and type(obj.get("schema_version")) is int
            and obj["schema_version"] == 1, "expected schema_version 1")


def key(row):
    return f"{row['benchmark_id']}::{row['metric']}"


def records(doc):
    if isinstance(doc, dict):
        version(doc)
        doc = doc.get("records")
    require(isinstance(doc, list), "expected results array")
    seen = set()
    for row in doc:
        version(row)
        strings(row, "benchmark_id", "group", "commit", "machine", "build_flags")
        require(type(row.get("deterministic")) is bool, "missing deterministic flag")
        require(type(row.get("skipped", False)) is bool, "invalid skipped flag")
        if row.get("skipped"):
            strings(row, "skip_reason")
            continue
        strings(row, "metric", "unit")
        require(number(row.get("value")), f"invalid value for {key(row)}")
        require(key(row) not in seen, f"duplicate measurement {key(row)}")
        seen.add(key(row))
    return doc
