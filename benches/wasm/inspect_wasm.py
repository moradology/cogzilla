#!/usr/bin/env python3
"""Zero-dependency WebAssembly binary & instruction inspector for cogzilla-wasm.

Parses WASM binary sections, memory limits, host imports, exports, custom sections,
and decodes the `code` section instruction stream to count:
  - `simd128` (`0xFD`) instructions (loads/stores, shuffles, float/int ops, relaxed-simd)
  - `call_indirect` (`0x11`) and direct `call` (`0x10`)
  - `memory.grow` (`0x40`) and bulk-memory ops (`0xFC` 8..11)
  - `unreachable` (`0x00`) traps (bounds checks / panics)
  - scalar `f32`/`f64` and `i64` operations
  - top largest function bodies (with names when a `name` custom section is present)

Supports `--json`, `--compare <baseline.json>`, and CI budget gates (`--max-raw-bytes`,
`--max-gzip-bytes`, `--max-call-indirect`, `--max-unreachable`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

WASM_MAGIC = b"\x00asm"
WASM_VERSION = b"\x01\x00\x00\x00"

SECTION_NAMES = {
    0: "custom",
    1: "type",
    2: "import",
    3: "function",
    4: "table",
    5: "memory",
    6: "global",
    7: "export",
    8: "start",
    9: "element",
    10: "code",
    11: "data",
    12: "datacount",
}

IMPORT_KINDS = {
    0: "func",
    1: "table",
    2: "memory",
    3: "global",
    4: "tag",
}


def read_uleb128(buf: memoryview | bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError(f"malformed uleb128 at offset {pos}")


def read_sleb128(buf: memoryview | bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if b & 0x40:
                val |= -(1 << shift)
            return val, pos
        if shift > 70:
            raise ValueError(f"malformed sleb128 at offset {pos}")


def read_name(buf: memoryview | bytes, pos: int) -> tuple[str, int]:
    n, pos = read_uleb128(buf, pos)
    s = bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


def skip_limits(buf: memoryview | bytes, pos: int) -> tuple[dict[str, Any], int]:
    flags = buf[pos]
    pos += 1
    initial, pos = read_uleb128(buf, pos)
    maximum = None
    if flags & 0x01:
        maximum, pos = read_uleb128(buf, pos)
    shared = bool(flags & 0x02)
    memory64 = bool(flags & 0x04)
    return {
        "initial": initial,
        "maximum": maximum,
        "shared": shared,
        "memory64": memory64,
    }, pos


def parse_imports(buf: memoryview) -> list[dict[str, str]]:
    pos = 0
    count, pos = read_uleb128(buf, pos)
    imports: list[dict[str, str]] = []
    for _ in range(count):
        mod, pos = read_name(buf, pos)
        field, pos = read_name(buf, pos)
        kind_byte = buf[pos]
        pos += 1
        kind = IMPORT_KINDS.get(kind_byte, f"unknown({kind_byte})")
        if kind_byte == 0:  # func: typeidx
            _, pos = read_uleb128(buf, pos)
        elif kind_byte == 1:  # table: reftype + limits
            pos += 1
            _, pos = skip_limits(buf, pos)
        elif kind_byte == 2:  # memory: limits
            _, pos = skip_limits(buf, pos)
        elif kind_byte == 3:  # global: valtype + mut
            pos += 2
        elif kind_byte == 4:  # tag: attr + typeidx
            pos += 1
            _, pos = read_uleb128(buf, pos)
        else:
            break
        imports.append({"module": mod, "field": field, "kind": kind})
    return imports


def parse_memories(buf: memoryview) -> list[dict[str, Any]]:
    pos = 0
    count, pos = read_uleb128(buf, pos)
    mems: list[dict[str, Any]] = []
    for _ in range(count):
        lim, pos = skip_limits(buf, pos)
        lim["initial_bytes"] = lim["initial"] * 65536
        if lim["maximum"] is not None:
            lim["maximum_bytes"] = lim["maximum"] * 65536
        mems.append(lim)
    return mems


def parse_exports(buf: memoryview) -> list[dict[str, Any]]:
    pos = 0
    count, pos = read_uleb128(buf, pos)
    exports: list[dict[str, Any]] = []
    for _ in range(count):
        name, pos = read_name(buf, pos)
        kind_byte = buf[pos]
        pos += 1
        idx, pos = read_uleb128(buf, pos)
        exports.append(
            {"name": name, "kind": IMPORT_KINDS.get(kind_byte, str(kind_byte)), "index": idx}
        )
    return exports


def parse_name_section(buf: memoryview) -> dict[int, str]:
    """Extract function index -> name mapping from the `name` custom section."""
    pos = 0
    end = len(buf)
    func_names: dict[int, str] = {}
    while pos < end:
        sub_id = buf[pos]
        pos += 1
        sub_len, pos = read_uleb128(buf, pos)
        sub_end = pos + sub_len
        if sub_id == 1:  # function names subsection
            count, p = read_uleb128(buf, pos)
            for _ in range(count):
                if p >= sub_end:
                    break
                fidx, p = read_uleb128(buf, p)
                fname, p = read_name(buf, p)
                func_names[fidx] = fname
        pos = sub_end
    return func_names


def _skip_memarg(buf: memoryview, pos: int) -> int:
    align, pos = read_uleb128(buf, pos)
    if align & 0x40:  # multi-memory memidx
        _, pos = read_uleb128(buf, pos)
    _, pos = read_uleb128(buf, pos)  # offset
    return pos


def _classify_simd128(sub_op: int) -> str:
    if sub_op <= 11 or (84 <= sub_op <= 93):
        return "v128_load_store"
    if sub_op in (13, 14) or (21 <= sub_op <= 34):
        return "v128_swizzle_shuffle_lane"
    if 0x100 <= sub_op <= 0x114:
        return "v128_relaxed_simd"
    if (
        (65 <= sub_op <= 76)
        or (103 <= sub_op <= 106)
        or (224 <= sub_op <= 255)
    ):
        return "v128_float_arith"
    return "v128_int_or_bit_arith"


def decode_function_body(buf: memoryview, stats: dict[str, int]) -> None:
    """Walk a single WASM function body, skipping immediates accurately and counting opcodes."""
    pos = 0
    end = len(buf)

    # Skip locals declarations.
    local_decl_count, pos = read_uleb128(buf, pos)
    for _ in range(local_decl_count):
        _, pos = read_uleb128(buf, pos)  # count
        pos += 1  # valtype (MVP/SIMD/ref single-byte; 0x63/0x64 typed refs carry heaptype)

    while pos < end:
        op = buf[pos]
        pos += 1
        stats["total_instructions"] += 1

        if op == 0x00:  # unreachable
            stats["unreachable"] += 1
        elif op in (0x01, 0x05, 0x0B, 0x0F, 0x1A, 0x1B):
            # nop, else, end, return, drop, select
            pass
        elif op in (0x02, 0x03, 0x04):  # block, loop, if -> blocktype (s33 or single byte)
            if pos < end and buf[pos] in (0x40, 0x7F, 0x7E, 0x7D, 0x7C, 0x7B, 0x70, 0x6F):
                pos += 1
            else:
                _, pos = read_sleb128(buf, pos)
        elif op in (0x0C, 0x0D):  # br, br_if
            _, pos = read_uleb128(buf, pos)
        elif op == 0x0E:  # br_table
            n, pos = read_uleb128(buf, pos)
            for _ in range(n + 1):
                _, pos = read_uleb128(buf, pos)
        elif op == 0x10:  # call
            stats["call"] += 1
            _, pos = read_uleb128(buf, pos)
        elif op == 0x11:  # call_indirect
            stats["call_indirect"] += 1
            _, pos = read_uleb128(buf, pos)  # typeidx
            _, pos = read_uleb128(buf, pos)  # tableidx
        elif op in (0x12, 0x13):  # return_call, return_call_indirect
            if op == 0x13:
                stats["call_indirect"] += 1
                _, pos = read_uleb128(buf, pos)
            else:
                stats["call"] += 1
            _, pos = read_uleb128(buf, pos)
        elif op == 0x1C:  # typed select
            n, pos = read_uleb128(buf, pos)
            pos += n
        elif op in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26):
            # local.get/set/tee, global.get/set, table.get/set
            _, pos = read_uleb128(buf, pos)
        elif 0x28 <= op <= 0x3E:  # memory load/store
            if op in (0x29, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x37, 0x3C, 0x3D, 0x3E):
                stats["i64_ops"] += 1
            pos = _skip_memarg(buf, pos)
        elif op == 0x3F:  # memory.size
            _, pos = read_uleb128(buf, pos)
        elif op == 0x40:  # memory.grow
            stats["memory_grow"] += 1
            _, pos = read_uleb128(buf, pos)
        elif op == 0x41:  # i32.const
            _, pos = read_sleb128(buf, pos)
        elif op == 0x42:  # i64.const
            stats["i64_ops"] += 1
            _, pos = read_sleb128(buf, pos)
        elif op == 0x43:  # f32.const
            pos += 4
        elif op == 0x44:  # f64.const
            pos += 8
        elif 0x50 <= op <= 0x5A or 0x79 <= op <= 0x8A:
            stats["i64_ops"] += 1
        elif 0x8B <= op <= 0x9E:
            stats["scalar_f32_ops"] += 1
        elif 0x9F <= op <= 0xB2:
            stats["scalar_f64_ops"] += 1
        elif op == 0xD0:  # ref.null
            _, pos = read_sleb128(buf, pos)
        elif op == 0xD2:  # ref.func
            _, pos = read_uleb128(buf, pos)
        elif op == 0xFC:  # saturating trunc / bulk memory / table ops
            sub, pos = read_uleb128(buf, pos)
            if sub == 8:  # memory.init
                stats["memory_bulk_ops"] += 1
                _, pos = read_uleb128(buf, pos)
                _, pos = read_uleb128(buf, pos)
            elif sub == 9:  # data.drop
                stats["memory_bulk_ops"] += 1
                _, pos = read_uleb128(buf, pos)
            elif sub == 10:  # memory.copy
                stats["memory_bulk_ops"] += 1
                _, pos = read_uleb128(buf, pos)
                _, pos = read_uleb128(buf, pos)
            elif sub == 11:  # memory.fill
                stats["memory_bulk_ops"] += 1
                _, pos = read_uleb128(buf, pos)
            elif sub in (12, 14):  # table.init, table.copy
                _, pos = read_uleb128(buf, pos)
                _, pos = read_uleb128(buf, pos)
            elif sub in (13, 15, 16, 17):  # elem.drop, table.grow/size/fill
                _, pos = read_uleb128(buf, pos)
        elif op == 0xFD:  # WASM SIMD128 & Relaxed SIMD
            sub, pos = read_uleb128(buf, pos)
            stats["simd128_ops"] += 1
            cat = _classify_simd128(sub)
            stats[cat] += 1
            if sub <= 11 or sub in (92, 93):  # v128.load* / v128.store / load32_zero / load64_zero
                pos = _skip_memarg(buf, pos)
            elif sub in (12, 13):  # v128.const / i8x16.shuffle -> 16 immediate bytes
                pos += 16
            elif 21 <= sub <= 34:  # extract_lane / replace_lane -> 1 lane byte
                pos += 1
            elif 84 <= sub <= 91:  # v128.load*_lane / store*_lane -> memarg + 1 lane byte
                pos = _skip_memarg(buf, pos)
                pos += 1
        elif op == 0xFE:  # Threads / atomics
            sub, pos = read_uleb128(buf, pos)
            stats["atomic_ops"] += 1
            if sub == 0x03:  # atomic.fence
                pos += 1
            else:
                pos = _skip_memarg(buf, pos)
        # All remaining single-byte numeric / conversion opcodes have no immediates.


def inspect_wasm(path: Path, run_external_tools: bool = True) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != WASM_MAGIC or raw[4:8] != WASM_VERSION:
        raise ValueError(f"{path} is not a valid WASM v1 binary")

    mv = memoryview(raw)
    pos = 8
    sections: list[dict[str, Any]] = []
    section_totals: dict[str, int] = {}
    imports: list[dict[str, str]] = []
    exports: list[dict[str, Any]] = []
    memories: list[dict[str, Any]] = []
    func_names: dict[int, str] = {}
    code_payload: memoryview | None = None
    num_imported_funcs = 0
    num_defined_funcs = 0
    num_types = 0
    num_data_segments = 0

    while pos < len(mv):
        sec_id = mv[pos]
        pos += 1
        sec_size, pos = read_uleb128(mv, pos)
        payload = mv[pos : pos + sec_size]
        pos += sec_size

        sec_name = SECTION_NAMES.get(sec_id, f"unknown_{sec_id}")
        entry: dict[str, Any] = {"id": sec_id, "name": sec_name, "bytes": sec_size}

        if sec_id == 0:
            cname, name_end = read_name(payload, 0)
            entry["custom_name"] = cname
            if cname == "name":
                func_names = parse_name_section(payload[name_end:])
        elif sec_id == 1:
            num_types, _ = read_uleb128(payload, 0)
        elif sec_id == 2:
            imports = parse_imports(payload)
            num_imported_funcs = sum(1 for imp in imports if imp["kind"] == "func")
        elif sec_id == 3:
            num_defined_funcs, _ = read_uleb128(payload, 0)
        elif sec_id == 5:
            memories = parse_memories(payload)
        elif sec_id == 7:
            exports = parse_exports(payload)
        elif sec_id == 10:
            code_payload = payload
        elif sec_id == 11:
            num_data_segments, _ = read_uleb128(payload, 0)

        sections.append(entry)
        section_totals[sec_name] = section_totals.get(sec_name, 0) + sec_size

    instr_stats = {
        "total_instructions": 0,
        "simd128_ops": 0,
        "v128_load_store": 0,
        "v128_swizzle_shuffle_lane": 0,
        "v128_float_arith": 0,
        "v128_int_or_bit_arith": 0,
        "v128_relaxed_simd": 0,
        "call": 0,
        "call_indirect": 0,
        "memory_grow": 0,
        "memory_bulk_ops": 0,
        "unreachable": 0,
        "scalar_f32_ops": 0,
        "scalar_f64_ops": 0,
        "i64_ops": 0,
        "atomic_ops": 0,
    }
    largest_funcs: list[dict[str, Any]] = []
    if code_payload is not None:
        cpos = 0
        body_count, cpos = read_uleb128(code_payload, cpos)
        func_sizes: list[tuple[int, int]] = []
        for idx in range(body_count):
            body_len, cpos = read_uleb128(code_payload, cpos)
            body = code_payload[cpos : cpos + body_len]
            cpos += body_len
            func_sizes.append((body_len, num_imported_funcs + idx))
            decode_function_body(body, instr_stats)
        func_sizes.sort(reverse=True)
        for sz, fidx in func_sizes[:10]:
            largest_funcs.append(
                {
                    "index": fidx,
                    "name": func_names.get(fidx, f"func[{fidx}]"),
                    "bytes": sz,
                }
            )

    gz_bytes = len(gzip.compress(raw, compresslevel=9, mtime=0))
    sha256_hex = hashlib.sha256(raw).hexdigest()
    br_bytes = None
    sibling_br = Path(f"{path}.br")
    try:
        if sibling_br.is_file() and sibling_br.stat().st_mtime >= path.stat().st_mtime:
            br_bytes = sibling_br.stat().st_size
    except OSError:
        pass
    if br_bytes is None:
        try:
            import brotli  # type: ignore[import-not-found]

            br_bytes = len(brotli.compress(raw, quality=11))
        except Exception:
            if shutil.which("brotli"):
                try:
                    proc = subprocess.run(
                        ["brotli", "-q", "11", "-c"],
                        input=raw,
                        capture_output=True,
                        check=False,
                        timeout=60,
                    )
                    if proc.returncode == 0:
                        br_bytes = len(proc.stdout)
                except Exception:
                    pass

    imports_by_module: dict[str, int] = {}
    for imp in imports:
        imports_by_module[imp["module"]] = imports_by_module.get(imp["module"], 0) + 1

    external: dict[str, Any] = {}
    if run_external_tools and shutil.which("twiggy"):
        try:
            proc = subprocess.run(
                ["twiggy", "top", "-n", "12", str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                external["twiggy_top"] = proc.stdout.strip()
        except Exception:
            pass

    return {
        "file": str(path),
        "sha256": sha256_hex,
        "sizes": {
            "raw_bytes": len(raw),
            "gzip_bytes": gz_bytes,
            "brotli_bytes": br_bytes,
            "code_bytes": section_totals.get("code", 0),
            "data_bytes": section_totals.get("data", 0),
            "custom_bytes": section_totals.get("custom", 0),
            "export_bytes": section_totals.get("export", 0),
        },
        "counts": {
            "types": num_types,
            "imports": len(imports),
            "imported_funcs": num_imported_funcs,
            "defined_funcs": num_defined_funcs,
            "exports": len(exports),
            "data_segments": num_data_segments,
        },
        "memories": memories,
        "imports_by_module": imports_by_module,
        "sections": sections,
        "instructions": instr_stats,
        "largest_functions": largest_funcs,
        "external": external,
    }


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n:,} ({n / (1024 * 1024):.2f} MiB)"
    if n >= 1024:
        return f"{n:,} ({n / 1024:.1f} KiB)"
    return f"{n:,} B"


def fmt_delta(cur: int, base: int) -> str:
    diff = cur - base
    pct = (100.0 * diff / base) if base else 0.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:,} ({sign}{pct:.2f}%)"


def print_report(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> None:
    sz = report["sizes"]
    cnt = report["counts"]
    ins = report["instructions"]
    bsz = baseline["sizes"] if baseline else None
    bins = baseline["instructions"] if baseline else None

    print(f"WASM Inspection: {report['file']}")
    print("  Sizes:")
    for key, label in [
        ("raw_bytes", "Raw .wasm"),
        ("gzip_bytes", "Gzip -9"),
        ("code_bytes", "Code section"),
        ("data_bytes", "Data section"),
        ("custom_bytes", "Custom sections"),
    ]:
        delta = f"  [Δ {fmt_delta(sz[key], bsz[key])}]" if bsz and key in bsz else ""
        print(f"    {label:16s}: {fmt_bytes(sz[key])}{delta}")
    if sz["brotli_bytes"] is not None:
        br_delta = (
            f"  [Δ {fmt_delta(sz['brotli_bytes'], bsz['brotli_bytes'])}]"
            if bsz and bsz.get("brotli_bytes") is not None
            else ""
        )
        vs_gz = (
            f"  ({100.0 * (sz['brotli_bytes'] - sz['gzip_bytes']) / sz['gzip_bytes']:+.1f}% vs gzip)"
            if sz["gzip_bytes"]
            else ""
        )
        print(f"    {'Brotli -11':16s}: {fmt_bytes(sz['brotli_bytes'])}{vs_gz}{br_delta}")

    print("  Structure:")
    print(
        f"    functions={cnt['defined_funcs']:,} (imported={cnt['imported_funcs']:,}), "
        f"types={cnt['types']:,}, exports={cnt['exports']:,}, data_segments={cnt['data_segments']:,}"
    )
    if report["memories"]:
        for idx, m in enumerate(report["memories"]):
            print(
                f"    memory[{idx}]: initial={m['initial']} pages ({fmt_bytes(m['initial_bytes'])}), "
                f"max={m['maximum']}, shared={m['shared']}"
            )
    if report["imports_by_module"]:
        mods = ", ".join(f"{k}={v}" for k, v in sorted(report["imports_by_module"].items()))
        print(f"    imports ({cnt['imports']}): {mods}")

    print("  Static Instruction Sites:")
    for key, label in [
        ("total_instructions", "Total ops"),
        ("simd128_ops", "SIMD128 (0xFD)"),
        ("v128_load_store", "  v128 load/store"),
        ("v128_swizzle_shuffle_lane", "  v128 shuffle/lane"),
        ("v128_float_arith", "  v128 float arith"),
        ("v128_int_or_bit_arith", "  v128 int/bit arith"),
        ("v128_relaxed_simd", "  relaxed-simd"),
        ("scalar_f32_ops", "Scalar f32 ops"),
        ("scalar_f64_ops", "Scalar f64 ops"),
        ("i64_ops", "i64 ops"),
        ("call", "call (direct)"),
        ("call_indirect", "call_indirect"),
        ("unreachable", "unreachable (traps)"),
        ("memory_grow", "memory.grow"),
        ("memory_bulk_ops", "bulk memory ops"),
    ]:
        delta = f"  [Δ {fmt_delta(ins[key], bins[key])}]" if bins and key in bins else ""
        print(f"    {label:20s}: {ins[key]:>10,}{delta}")

    if report["largest_functions"]:
        print("  Top Largest Functions:")
        for fn in report["largest_functions"][:5]:
            print(f"    {fn['bytes']:>8,} B  {fn['name']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a compiled .wasm binary.")
    parser.add_argument("wasm", type=Path, help="Path to .wasm file")
    parser.add_argument("--json", nargs="?", const="-", help="Write JSON report to path (or '-' for stdout)")
    parser.add_argument("--compare", type=Path, help="Compare against a baseline JSON report")
    parser.add_argument("--max-raw-bytes", type=int, help="Fail if raw .wasm exceeds this byte budget")
    parser.add_argument("--max-gzip-bytes", type=int, help="Fail if gzipped .wasm exceeds this byte budget")
    parser.add_argument("--max-call-indirect", type=int, help="Fail if call_indirect count exceeds limit")
    parser.add_argument("--max-unreachable", type=int, help="Fail if unreachable trap count exceeds limit")
    parser.add_argument("--no-external-tools", action="store_true", help="Skip calling twiggy/etc.")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable report")
    args = parser.parse_args(argv)

    report = inspect_wasm(args.wasm, run_external_tools=not args.no_external_tools)
    baseline = json.loads(args.compare.read_text()) if args.compare else None

    if args.json == "-":
        print(json.dumps(report, indent=2))
    else:
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        if not args.quiet:
            print_report(report, baseline)

    failures: list[str] = []
    if args.max_raw_bytes is not None and report["sizes"]["raw_bytes"] > args.max_raw_bytes:
        failures.append(
            f"raw_bytes {report['sizes']['raw_bytes']:,} > budget {args.max_raw_bytes:,}"
        )
    if args.max_gzip_bytes is not None and report["sizes"]["gzip_bytes"] > args.max_gzip_bytes:
        failures.append(
            f"gzip_bytes {report['sizes']['gzip_bytes']:,} > budget {args.max_gzip_bytes:,}"
        )
    if (
        args.max_call_indirect is not None
        and report["instructions"]["call_indirect"] > args.max_call_indirect
    ):
        failures.append(
            f"call_indirect {report['instructions']['call_indirect']:,} > budget {args.max_call_indirect:,}"
        )
    if (
        args.max_unreachable is not None
        and report["instructions"]["unreachable"] > args.max_unreachable
    ):
        failures.append(
            f"unreachable {report['instructions']['unreachable']:,} > budget {args.max_unreachable:,}"
        )

    if failures:
        for msg in failures:
            print(f"BUDGET FAILED: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
