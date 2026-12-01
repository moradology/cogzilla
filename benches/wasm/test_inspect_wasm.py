#!/usr/bin/env python3
"""Unit tests for benches/wasm/inspect_wasm.py using minimal valid WASM binaries."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_wasm  # noqa: E402


def encode_uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + encode_uleb128(len(payload)) + payload


def build_test_wasm() -> bytes:
    """Build a tiny, valid WASM v1 module containing known imports, memory, SIMD128, traps, etc."""
    # Type section: 1 func type () -> ()
    type_sec = section(1, bytes([1, 0x60, 0x00, 0x00]))

    # Import section: 1 func import env.log of type 0
    imp_payload = (
        bytes([1])
        + encode_uleb128(3) + b"env"
        + encode_uleb128(3) + b"log"
        + bytes([0x00, 0x00])
    )
    import_sec = section(2, imp_payload)

    # Function section: 1 defined function of type 0
    func_sec = section(3, bytes([1, 0]))

    # Memory section: 1 memory, initial=2 pages, max=16 pages
    mem_sec = section(5, bytes([1, 0x01, 2, 16]))

    # Export section: export func 1 as "run"
    exp_payload = bytes([1]) + encode_uleb128(3) + b"run" + bytes([0x00, 1])
    export_sec = section(7, exp_payload)

    # Code section: 1 function body with known opcodes:
    # - 0 locals
    # - call 0 (direct)
    # - call_indirect type=0 table=0
    # - i32.const 1; memory.grow 0; drop
    # - f32.const 1.0; f32.const 2.0; f32.add; drop
    # - v128.const (16 bytes); v128.const (16 bytes); f32x4.add (0xFD 0xE4 0x01); drop
    # - v128.load32_zero align=2 offset=0 (0xFD 92 2 0); drop
    # - unreachable
    # - end
    body = bytearray()
    body.append(0x00)  # 0 local decls
    body += bytes([0x10, 0x00])  # call 0
    body += bytes([0x11, 0x00, 0x00])  # call_indirect 0 0
    body += bytes([0x41, 0x01, 0x40, 0x00, 0x1A])  # i32.const 1; memory.grow 0; drop
    body += bytes([0x43, 0, 0, 0x80, 0x3F])  # f32.const 1.0
    body += bytes([0x43, 0, 0, 0x00, 0x40])  # f32.const 2.0
    body += bytes([0x92, 0x1A])  # f32.add; drop
    body += bytes([0xFD, 12]) + bytes(16)  # v128.const
    body += bytes([0xFD, 12]) + bytes(16)  # v128.const
    body += bytes([0xFD]) + encode_uleb128(228) + bytes([0x1A])  # f32x4.add; drop
    body += bytes([0xFD]) + encode_uleb128(92) + bytes([0x02, 0x00, 0x1A])  # v128.load32_zero; drop
    body += bytes([0x00, 0x0B])  # unreachable; end

    code_payload = bytes([1]) + encode_uleb128(len(body)) + bytes(body)
    code_sec = section(10, code_payload)

    # Data section: 1 passive segment of 8 bytes
    data_sec = section(11, bytes([1, 1, 8]) + b"cogzilla")

    # Custom "name" section naming func 1 as "hot_kernel"
    sub1 = bytes([1, 1]) + encode_uleb128(10) + b"hot_kernel"
    name_payload = encode_uleb128(4) + b"name" + bytes([1]) + encode_uleb128(len(sub1)) + sub1
    name_sec = section(0, name_payload)

    return (
        inspect_wasm.WASM_MAGIC
        + inspect_wasm.WASM_VERSION
        + type_sec
        + import_sec
        + func_sec
        + mem_sec
        + export_sec
        + code_sec
        + data_sec
        + name_sec
    )


class InspectWasmTests(unittest.TestCase):
    def test_parses_sections_and_opcodes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.wasm"
            p.write_bytes(build_test_wasm())
            rep = inspect_wasm.inspect_wasm(p, run_external_tools=False)

            self.assertEqual(rep["counts"]["types"], 1)
            self.assertEqual(rep["counts"]["imports"], 1)
            self.assertEqual(rep["counts"]["imported_funcs"], 1)
            self.assertEqual(rep["counts"]["defined_funcs"], 1)
            self.assertEqual(rep["counts"]["exports"], 1)
            self.assertEqual(rep["counts"]["data_segments"], 1)
            self.assertEqual(rep["imports_by_module"], {"env": 1})

            self.assertEqual(len(rep["memories"]), 1)
            self.assertEqual(rep["memories"][0]["initial"], 2)
            self.assertEqual(rep["memories"][0]["maximum"], 16)
            self.assertEqual(rep["memories"][0]["initial_bytes"], 2 * 65536)

            ins = rep["instructions"]
            self.assertEqual(ins["call"], 1)
            self.assertEqual(ins["call_indirect"], 1)
            self.assertEqual(ins["memory_grow"], 1)
            self.assertEqual(ins["unreachable"], 1)
            self.assertEqual(ins["scalar_f32_ops"], 1)
            self.assertEqual(ins["simd128_ops"], 4)
            self.assertEqual(ins["v128_float_arith"], 1)
            self.assertEqual(ins["v128_load_store"], 1)

            self.assertEqual(rep["largest_functions"][0]["name"], "hot_kernel")
            self.assertGreater(rep["sizes"]["raw_bytes"], 0)
            self.assertGreater(rep["sizes"]["gzip_bytes"], 0)

    def test_cli_json_compare_and_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.wasm"
            p.write_bytes(build_test_wasm())
            out_json = Path(td) / "report.json"

            rc = inspect_wasm.main(
                [str(p), "--json", str(out_json), "--no-external-tools", "--quiet"]
            )
            self.assertEqual(rc, 0)
            loaded = json.loads(out_json.read_text())
            self.assertEqual(loaded["instructions"]["simd128_ops"], 4)

            # Budget pass
            rc_ok = inspect_wasm.main(
                [
                    str(p),
                    "--compare",
                    str(out_json),
                    "--max-raw-bytes",
                    str(loaded["sizes"]["raw_bytes"]),
                    "--max-call-indirect",
                    "1",
                    "--no-external-tools",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_ok, 0)

            # Budget fail
            rc_fail = inspect_wasm.main(
                [
                    str(p),
                    "--max-raw-bytes",
                    "10",
                    "--no-external-tools",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
