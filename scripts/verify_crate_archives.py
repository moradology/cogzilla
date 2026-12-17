#!/usr/bin/env python3
"""Verify publishable crate archives outside the Cogzilla checkout (issue #1176).

Zero external dependencies (Python 3.9+ standard library + `cargo`).

Phases:
1. Package all `[workspace.metadata.publish].allowlist` crates via multi-package
   `cargo package --offline --no-verify`.
2. Audit every `.crate` archive:
   - compressed size < 10 MiB (crates.io limit),
   - `Cargo.toml`, `README.md`, `LICENSE`, and `NOTICE` present,
   - `LICENSE` and `NOTICE` match the repository root byte-for-byte,
   - normalized `Cargo.toml` contains no unnormalized `path =` dependencies,
   - repo-only benchmark-fixture tests are excluded from published tarballs.
3. Unpack all `.crate` archives into a temporary directory outside the checkout.
4. Build and run a scratch downstream Cargo project with `[patch.crates-io]`
   pointing at the unpacked archives, exercising representative public APIs and
   bundled assets (PROJ EPSG table, morecantile TMS table, colormap catalog).
5. Run self-contained unit/integration tests (`CI=true`) and check shipped
   examples directly from the unpacked archives outside the checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Iterator

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9 and 3.10
    tomllib = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CRATES_IO_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB compressed limit

# Repo-only integration tests that require generated `../../benches/fixtures`.
# They remain active in workspace CI (`cargo test --workspace`), but must not
# ship inside published `.crate` tarballs.
EXCLUDED_REPO_TESTS: dict[str, tuple[str, ...]] = {
    "cogzilla-tiff": ("tests/codec_parity.rs",),
    "cogzilla-io": ("tests/concurrency_stress.rs", "tests/nodata_view.rs"),
    "cogzilla-zarr": ("tests/fixtures_smoke.rs",),
}

# Crates whose full unit + integration test suites are run from unpacked
# archives outside the checkout with `CI=true`.
UNPACKED_FULL_TEST_CRATES: tuple[str, ...] = (
    "cogzilla-rt",
    "cogzilla-raster",
    "cogzilla-codec",
    "cogzilla-proj",
    "cogzilla-tms",
    "cogzilla-kernel",
    "cogzilla-pmtiles",
    "cogzilla-tiff",
    "cogzilla-io",
    "cogzilla-zarr",
)

# Crates whose shipped examples are compiled from unpacked archives.
UNPACKED_EXAMPLE_CRATES: tuple[str, ...] = (
    "cogzilla-gpu",
    "cogzilla-tiler",
    "cogzilla-api",
)

# Matches `path = "..."` inside dependency declarations (ignoring comments).
PATH_DEP_RE = re.compile(r'(?m)^\s*[^#\n]*\bpath\s*=\s*"')

# Capture triple quotes only outside comments and single-line strings.
TOML_TOKEN = re.compile(r"""#.*|("{3}|'{3})|"(?:\\.|[^"\\])*"|'[^']*'""")


def load_cargo_metadata() -> dict[str, Any]:
    out = subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        cwd=REPO_ROOT,
        text=True,
    )
    return json.loads(out)


def manifest_lines(text: str) -> Iterator[tuple[int, str]]:
    """Skip multiline string contents while retaining line numbers and assignment keys."""
    delimiter = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        pos = 0
        while True:
            if delimiter is None:
                start = next((m for m in TOML_TOKEN.finditer(line, pos) if m[1]), None)
                if pos == 0:
                    # Keep the opening quote so the path dependency check still sees it.
                    yield lineno, line[:start.start() + 1] if start else line
                if not start:
                    break
                delimiter = start[1]
                pos = start.end()
            # Mask escapes without joining quotes on either side of them.
            value = re.sub(r"\\.", "  ", line[pos:]) if delimiter == '"""' else line[pos:]
            end = value.find(delimiter)
            if end < 0:
                break
            pos += end + len(delimiter)
            delimiter = None


def check_normalized_manifest(crate: str, version: str, manifest_text: str) -> list[str]:
    errors: list[str] = []
    if tomllib is not None:
        try:
            package = tomllib.loads(manifest_text).get("package", {})
        except tomllib.TOMLDecodeError as exc:
            return [f"invalid Cargo.toml: {exc}"]
    else:
        # Cargo emits these fields as single-line strings in normalized archives.
        package = {}
        in_package = False
        for _, line in manifest_lines(manifest_text):
            if line.lstrip().startswith("["):
                in_package = line.split("#", 1)[0].strip() == "[package]"
            elif in_package:
                field = re.fullmatch(r"""\s*(\w+)\s*=\s*(["'])(.*?)\2\s*(?:#.*)?""", line)
                if field:
                    package[field[1]] = field[3]
    for key, expected in (("version", version), ("license", "MIT"), ("readme", "README.md")):
        if not isinstance(package, dict) or package.get(key) != expected:
            errors.append(f'missing or incorrect [package].{key}, expected "{expected}"')

    # Check dependency sections for any leftover `path = "..."` entries.
    in_dep_section = False
    for lineno, raw_line in manifest_lines(manifest_text):
        line = raw_line.split("#", 1)[0].strip()
        if line.startswith("["):
            in_dep_section = (
                "dependencies" in line
                or "dev-dependencies" in line
                or "build-dependencies" in line
            )
            continue
        if in_dep_section and PATH_DEP_RE.search(line):
            errors.append(f"unnormalized path dependency at Cargo.toml:{lineno}: {line}")
    return errors


def audit_archives(
    allowlist: list[str],
    version: str,
    package_dir: pathlib.Path,
) -> list[pathlib.Path]:
    root_license = (REPO_ROOT / "LICENSE").read_bytes()
    root_notice = (REPO_ROOT / "NOTICE").read_bytes()

    archive_paths: list[pathlib.Path] = []
    failures: list[str] = []

    print("\nArchive audit:")
    print(f"  {'Crate':<20} {'Compressed':>10} {'Unpacked':>10} {'Files':>6}  Largest file")
    print(f"  {'-' * 20} {'-' * 10} {'-' * 10} {'-' * 6}  {'-' * 36}")

    for crate in allowlist:
        archive = package_dir / f"{crate}-{version}.crate"
        if not archive.is_file():
            failures.append(f"{crate}: missing archive {archive}")
            continue
        archive_paths.append(archive)

        gz_size = archive.stat().st_size
        if gz_size >= CRATES_IO_MAX_BYTES:
            failures.append(
                f"{crate}: compressed size {gz_size} exceeds 10 MiB crates.io limit"
            )

        prefix = f"{crate}-{version}/"
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            rel_map: dict[str, tarfile.TarInfo] = {}
            for m in members:
                if not m.name.startswith(prefix):
                    failures.append(f"{crate}: unexpected archive member path {m.name}")
                    continue
                rel_map[m.name[len(prefix) :]] = m

            unpacked_size = sum(m.size for m in members)
            biggest = max(members, key=lambda m: m.size)
            biggest_rel = biggest.name[len(prefix) :]
            print(
                f"  {crate:<20} {gz_size / 1024:>8.1f} K {unpacked_size / 1024:>8.1f} K"
                f" {len(members):>6}  {biggest_rel} ({biggest.size / 1024:.1f} K)"
            )

            for req in ("Cargo.toml", "README.md", "LICENSE", "NOTICE"):
                if req not in rel_map:
                    failures.append(f"{crate}: missing required file {req}")

            if "LICENSE" in rel_map:
                data = tf.extractfile(rel_map["LICENSE"])
                assert data is not None
                if data.read() != root_license:
                    failures.append(f"{crate}: packaged LICENSE differs from repo root LICENSE")

            if "NOTICE" in rel_map:
                data = tf.extractfile(rel_map["NOTICE"])
                assert data is not None
                if data.read() != root_notice:
                    failures.append(f"{crate}: packaged NOTICE differs from repo root NOTICE")

            if "Cargo.toml" in rel_map:
                data = tf.extractfile(rel_map["Cargo.toml"])
                assert data is not None
                manifest_text = data.read().decode("utf-8")
                for err in check_normalized_manifest(crate, version, manifest_text):
                    failures.append(f"{crate}: {err}")

            for forbidden in EXCLUDED_REPO_TESTS.get(crate, ()):
                if forbidden in rel_map:
                    failures.append(
                        f"{crate}: repo-only fixture test {forbidden} should be excluded"
                    )

    if failures:
        sys.stderr.write("\nArchive audit FAILED:\n")
        for f in failures:
            sys.stderr.write(f"  - {f}\n")
        raise SystemExit(1)

    print(f"OK: all {len(allowlist)} crate archives passed size, manifest, LICENSE/NOTICE, and file audits.")
    return archive_paths


def unpack_archives(archive_paths: list[pathlib.Path], dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for archive in archive_paths:
        with tarfile.open(archive, "r:gz") as tf:
            # Safe extraction (prevent path traversal).
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_dir.resolve())):
                    raise RuntimeError(f"unsafe tar path {member.name} in {archive}")
            tf.extractall(dest_dir)


def patch_crates_io_block(allowlist: list[str], version: str, unpacked_dir: pathlib.Path) -> str:
    lines = ["[patch.crates-io]"]
    for crate in allowlist:
        crate_dir = (unpacked_dir / f"{crate}-{version}").as_posix()
        lines.append(f'{crate} = {{ path = "{crate_dir}" }}')
    return "\n".join(lines) + "\n"


def run_downstream_smoke(
    allowlist: list[str],
    version: str,
    unpacked_dir: pathlib.Path,
    downstream_dir: pathlib.Path,
    env: dict[str, str],
) -> None:
    downstream_dir.mkdir(parents=True, exist_ok=True)
    (downstream_dir / "src").mkdir(parents=True, exist_ok=True)

    downstream_crates = [
        "cogzilla-raster",
        "cogzilla-codec",
        "cogzilla-proj",
        "cogzilla-tms",
        "cogzilla-kernel",
        "cogzilla-tiff",
        "cogzilla-zarr",
        "cogzilla-pmtiles",
    ]
    deps_block = "\n".join(f'{c} = "{version}"' for c in downstream_crates)
    cargo_toml = f"""[package]
name = "cogzilla-downstream-smoke"
version = "0.1.0"
edition = "2024"

[dependencies]
{deps_block}

{patch_crates_io_block(allowlist, version, unpacked_dir)}"""
    (downstream_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")

    main_rs = r"""use cogzilla_codec::{compress_zlib, decode_tile};
use cogzilla_kernel::colormap_catalog::{catalog_lut, lookup_catalog_index};
use cogzilla_pmtiles::{tile_id_to_zxy, zxy_to_tile_id};
use cogzilla_proj::{CrsModel, lookup_epsg};
use cogzilla_raster::{Affine2D, Bounds, SampleType};
use cogzilla_tiff::geotiff::encode_geotiff_rgba;
use cogzilla_tiff::parse_cog;
use cogzilla_tms::{lookup_tms_or_err, tile_origin_span};
use cogzilla_zarr::ZarrVersion;

fn main() {
    // 1. cogzilla-raster: core geometry & affine types
    let bounds = Bounds::new(-122.5, 37.5, -122.0, 38.0);
    assert!(bounds.width() > 0.0 && bounds.height() > 0.0);
    let affine = Affine2D::from_gdal([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]);
    let (x, y) = affine.forward(1.0, 2.0);
    assert_eq!((x, y), (500_010.0, 4_199_980.0));
    assert_eq!(SampleType::Uint8.bytes_per_sample(), 1);

    // 2. cogzilla-codec: zlib compression smoke
    let compressed = compress_zlib(b"cogzilla-codec-smoke-payload").expect("zlib compress");
    assert!(!compressed.is_empty());

    // 3. cogzilla-proj: embedded PROJ-derived EPSG table + CRS transform
    let utm = lookup_epsg(32610).expect("EPSG:32610 present in bundled table");
    assert_eq!(utm.code, 32610);
    let model = CrsModel::from_epsg(32610).expect("CrsModel::from_epsg(32610)");
    let (lon, lat) = model.to_lonlat_deg_raw(551_000.0, 4_180_000.0);
    assert!((-123.0..=-122.0).contains(&lon) && (37.0..=38.5).contains(&lat));

    // 4. cogzilla-tms: embedded morecantile-derived OGC TileMatrixSet 2.0 table
    let tms = lookup_tms_or_err("WebMercatorQuad").expect("WebMercatorQuad TMS");
    let (ox, oy, span_x, span_y) =
        tile_origin_span(&tms.matrices[0], 0, 0).expect("zoom 0 tile span");
    assert!(span_x > 0.0 && span_y > 0.0 && ox < 0.0 && oy > 0.0);

    // 5. cogzilla-kernel: embedded colormaps_all.bin catalog
    let idx = lookup_catalog_index("viridis").expect("viridis colormap in bundled catalog");
    let lut = catalog_lut(idx);
    assert_eq!(lut.rgb.len(), 256);

    // 6. cogzilla-tiff: encode GeoTIFF RGBA and round-trip parse_cog + decode_tile
    let rgba = [100u8, 150, 200, 255].repeat(16 * 16);
    let tif = encode_geotiff_rgba(16, 16, &rgba, [-122.5, 37.5, -122.0, 38.0], 4326, false);
    let cog = parse_cog(&tif).expect("parse_cog round-trip");
    let ifd = cog.full_res();
    assert_eq!((ifd.width, ifd.height), (16, 16));
    assert!(ifd.samples_per_pixel >= 3);
    let (off, len) = ifd.tile_byte_range(0, 0, 0).expect("first block");
    let decoded = decode_tile(&tif[off as usize..(off as usize + len as usize)], &ifd.layout, cog.nodata)
        .expect("decode_tile");
    assert!(!decoded.bands.is_empty());

    // 7. cogzilla-zarr: core version enum
    assert_ne!(ZarrVersion::V2, ZarrVersion::V3);

    // 8. cogzilla-pmtiles: Hilbert tile ID round-trip
    let tid = zxy_to_tile_id(10, 163, 395).expect("zxy_to_tile_id");
    assert_eq!(tile_id_to_zxy(tid).expect("tile_id_to_zxy"), (10, 163, 395));

    println!("downstream smoke passed: all 8 core crates verified from unpacked .crate archives");
}
"""
    (downstream_dir / "src" / "main.rs").write_text(main_rs, encoding="utf-8")

    print("\nBuilding and running scratch downstream project outside checkout...", flush=True)
    res = subprocess.run(
        ["cargo", "run", "--offline"],
        cwd=downstream_dir,
        env=env,
    )
    if res.returncode != 0:
        sys.stderr.write("error: scratch downstream project failed\n")
        raise SystemExit(res.returncode)


def run_unpacked_tests_and_examples(
    allowlist: list[str],
    version: str,
    unpacked_dir: pathlib.Path,
    env: dict[str, str],
) -> None:
    members = ",\n".join(f'    "{c}-{version}"' for c in allowlist)
    ws_toml = (
        f"[workspace]\nresolver = \"2\"\nmembers = [\n{members},\n]\n\n"
        + patch_crates_io_block(allowlist, version, unpacked_dir)
    )
    (unpacked_dir / "Cargo.toml").write_text(ws_toml, encoding="utf-8")

    test_env = env.copy()
    test_env["CI"] = "true"
    test_env.pop("COGZILLA_ALLOW_MISSING_FIXTURES", None)

    cmd = ["cargo", "test", "--offline"]
    for crate in UNPACKED_FULL_TEST_CRATES:
        cmd.extend(["-p", crate])
    print(
        f"\nRunning unpacked crate tests with CI=true ({len(UNPACKED_FULL_TEST_CRATES)} crates)...",
        flush=True,
    )
    res = subprocess.run(cmd, cwd=unpacked_dir, env=test_env)
    if res.returncode != 0:
        sys.stderr.write("error: unpacked crate test suite failed\n")
        raise SystemExit(res.returncode)

    # Also verify cogzilla-api unit tests (specifically env-var workspace scan) outside checkout.
    print("\nRunning unpacked cogzilla-api --lib tests with CI=true...", flush=True)
    res = subprocess.run(
        ["cargo", "test", "--offline", "--lib", "-p", "cogzilla-api"],
        cwd=unpacked_dir,
        env=test_env,
    )
    if res.returncode != 0:
        sys.stderr.write("error: unpacked cogzilla-api --lib tests failed\n")
        raise SystemExit(res.returncode)

    # Verify shipped examples compile from unpacked archives.
    ex_cmd = ["cargo", "check", "--offline", "--examples"]
    for crate in UNPACKED_EXAMPLE_CRATES:
        ex_cmd.extend(["-p", crate])
    print(
        f"\nChecking shipped examples from unpacked archives ({', '.join(UNPACKED_EXAMPLE_CRATES)})...",
        flush=True,
    )
    res = subprocess.run(ex_cmd, cwd=unpacked_dir, env=env)
    if res.returncode != 0:
        sys.stderr.write("error: unpacked example compilation check failed\n")
        raise SystemExit(res.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify publishable Cogzilla crate archives outside the repository checkout."
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Pass --allow-dirty to `cargo package` (for local uncommitted changes).",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip unpacked crate unit/integration tests (still audits archives and runs downstream smoke).",
    )
    args = parser.parse_args()

    meta = load_cargo_metadata()
    ws_meta = meta.get("metadata") or {}
    allowlist: list[str] = (ws_meta.get("publish") or {}).get("allowlist") or []
    if not allowlist:
        sys.stderr.write("error: [workspace.metadata.publish].allowlist is empty\n")
        return 1

    pkgs = {pkg["name"]: pkg for pkg in meta["packages"]}
    missing = [c for c in allowlist if c not in pkgs]
    if missing:
        sys.stderr.write(f"error: allowlisted crates missing from workspace: {missing}\n")
        return 1

    version: str = pkgs[allowlist[0]]["version"]
    target_dir = pathlib.Path(meta["target_directory"])
    package_dir = target_dir / "package"

    env = os.environ.copy()
    pkg_cmd = ["cargo", "package", "--offline", "--no-verify"]
    if args.allow_dirty:
        pkg_cmd.append("--allow-dirty")
    for crate in allowlist:
        pkg_cmd.extend(["-p", crate])

    print(f"Packaging {len(allowlist)} publishable crates (v{version})...", flush=True)
    res = subprocess.run(pkg_cmd, cwd=REPO_ROOT, env=env)
    if res.returncode != 0:
        sys.stderr.write("error: cargo package failed\n")
        return res.returncode

    archive_paths = audit_archives(allowlist, version, package_dir)

    with tempfile.TemporaryDirectory(prefix="cogzilla_archive_verify_") as tmp:
        tmp_path = pathlib.Path(tmp).resolve()
        unpacked_dir = tmp_path / "unpacked"
        unpack_archives(archive_paths, unpacked_dir)

        run_downstream_smoke(
            allowlist=allowlist,
            version=version,
            unpacked_dir=unpacked_dir,
            downstream_dir=tmp_path / "downstream",
            env=env,
        )

        if not args.skip_tests:
            run_unpacked_tests_and_examples(
                allowlist=allowlist,
                version=version,
                unpacked_dir=unpacked_dir,
                env=env,
            )

    print("\nALL CRATE ARCHIVE VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
