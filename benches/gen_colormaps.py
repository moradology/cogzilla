#!/usr/bin/env python3
"""
Generate (or verify) cogzilla's embedded colormap table `colormaps_all.bin`.

Extracts all 211 RGBA8 (256 x 4 bytes each) colormaps from `rio-tiler`
(`rio_tiler.colormap.cmap`) sorted alphabetically by lowercase name to match
`COLORMAP_CATALOG_NAMES` in `crates/cogzilla-kernel/src/colormap_catalog.rs`.

Provenance & Licensing:
  Source package: rio-tiler 9.4.14 (BSD-3-Clause)
  Upstream sources bundled by rio-tiler include Matplotlib (PSF/Matplotlib),
  cmocean (MIT), ColorBrewer (Apache-2.0), and rio-tiler custom colormaps
  (BSD-3-Clause, e.g. `cfastie`, `rplumbo`, `schwarzwald`). See `NOTICE`.

Usage:
  benches/.venv/bin/python benches/gen_colormaps.py
  benches/.venv/bin/python benches/gen_colormaps.py --verify
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "crates/cogzilla-kernel/src/colormaps_all.bin"
CATALOG_RS = ROOT / "crates/cogzilla-kernel/src/colormap_catalog.rs"
SOURCE_RIO_TILER_VERSION = "9.4.14"


def parse_catalog_names(catalog_rs: Path) -> list[str]:
    text = catalog_rs.read_text(encoding="utf-8")
    m = re.search(
        r"pub const COLORMAP_CATALOG_NAMES:\s*&\[&str;\s*\d+\]\s*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if not m:
        raise RuntimeError(f"Could not find COLORMAP_CATALOG_NAMES in {catalog_rs}")
    return re.findall(r'"([^"]+)"', m.group(1))


def build_blob() -> tuple[bytes, list[str], str]:
    import rio_tiler
    from rio_tiler.colormap import cmap

    version = getattr(rio_tiler, "__version__", "unknown")
    names = sorted(cmap.list())
    buf = bytearray(len(names) * 256 * 4)
    for idx, name in enumerate(names):
        table = cmap.get(name)
        base = idx * 256 * 4
        for entry in range(256):
            rgba = table[entry]
            offset = base + entry * 4
            buf[offset : offset + 4] = bytes(rgba[:4])
    return bytes(buf), names, version


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify colormaps_all.bin from rio-tiler.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that existing colormaps_all.bin matches rio-tiler byte-for-byte without writing.",
    )
    args = parser.parse_args()

    blob, names, version = build_blob()
    if version != SOURCE_RIO_TILER_VERSION:
        print(
            f"WARNING: installed rio-tiler is {version}, expected {SOURCE_RIO_TILER_VERSION}",
            file=sys.stderr,
        )

    catalog_names = parse_catalog_names(CATALOG_RS)
    if names != catalog_names:
        raise SystemExit(
            f"Colormap name list mismatch: rio-tiler has {len(names)} entries, "
            f"colormap_catalog.rs has {len(catalog_names)} entries."
        )

    if args.verify:
        existing = OUT_BIN.read_bytes()
        if existing != blob:
            raise SystemExit(
                f"MISMATCH: {OUT_BIN} ({len(existing)} bytes) differs from rio-tiler {version} ({len(blob)} bytes)"
            )
        print(f"OK: {OUT_BIN} matches rio-tiler {version} ({len(names)} colormaps, {len(blob)} bytes)")
        return 0

    OUT_BIN.write_bytes(blob)
    print(f"Wrote {OUT_BIN} from rio-tiler {version} ({len(names)} colormaps, {len(blob)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
