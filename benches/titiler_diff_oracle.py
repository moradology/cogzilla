#!/usr/bin/env python3
"""
Live HTTP Differential Oracle: TiTiler 2.4 vs. cogzilla-server.

Spins up BOTH `cogzilla-server` (--release) and stock `TiTiler` (uvicorn) on loopback,
sends identical HTTP requests across the family-parameterised `/cog/*`, `/stac/*`,
`/mosaicjson/*` (plus optional `/searches/*` and `/zarr/*`), `/algorithms/*`,
`/colorMaps/*`, and `/tileMatrixSets/*` API surface, asserts status codes, headers,
JSON schema/numerical parity, XML well-formedness, GeoTIFF/NPY structure, and
visual PNG/JPEG/WebP mask agreement & PSNR, and reports warm latency speedups.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import httpx
import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_lib import (
    _is_finite_number,
    check_stats_coverage,
    compare_geotiffs,
    compare_images,
    compare_npy,
    compare_wmts_xml,
    require_nonzero_cases,
    time_request,
    wait_ready,
    write_cog,
)


ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "benches" / "fixtures"
RESULTS = ROOT / "benches" / "results"
COGZILLA_BIN = ROOT / "target" / "release" / "cogzilla-server"

PORT_CW = 18801
PORT_TT = 18802

# Family registry (#450): every route family cogzilla serves, its prefix, whether it runs
# by default, and any optional reference dependency required on the TiTiler side.
FAMILIES: dict[str, dict[str, object]] = {
    "cog":        {"prefix": "/cog",        "default": True,  "needs": None},
    "stac":       {"prefix": "/stac",       "default": True,  "needs": None},
    "mosaicjson": {"prefix": "/mosaicjson", "default": True,  "needs": "titiler.mosaic"},
    "searches":   {"prefix": "/searches",   "default": False, "needs": "titiler.pgstac"},
    "zarr":       {"prefix": "/zarr",       "default": False, "needs": "titiler.xarray"},
}


def _json_default(obj: object) -> object:
    """Convert NumPy scalar values to native Python scalars for JSON serialization."""
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def serialize_summary(summary: list[dict[str, object]]) -> str:
    """Serialize oracle case summary records to JSON, normalizing any NumPy scalars."""
    return json.dumps(summary, indent=2, default=_json_default)


def tile_to_quadkey(z: int, x: int, y: int) -> str:
    """Convert XYZ WebMercator tile coordinates to a Bing quadkey string."""
    digits = []
    for i in range(z, 0, -1):
        mask = 1 << (i - 1)
        d = 0
        if x & mask:
            d += 1
        if y & mask:
            d += 2
        digits.append(str(d))
    return "".join(digits)


def ensure_mosaicjson_fixture(sat_path: str) -> str:
    """Write a local MosaicJSON 0.0.2 fixture pointing at `sat_path` covering tile 12/652/1583."""
    out = FIXTURES / "satellite_mosaic.json"
    # Include the 3x3 neighbourhood around 12/652/1583 so bbox/point/stats queries cover it too.
    tiles = {
        tile_to_quadkey(12, x, y): [sat_path]
        for x in range(651, 654)
        for y in range(1582, 1585)
    }
    doc = {
        "mosaicjson": "0.0.2",
        "name": "cogzilla_oracle_satellite",
        "version": "1.0.0",
        "minzoom": 10,
        "maxzoom": 14,
        "quadkey_zoom": 12,
        "bounds": [-123.0, 37.5, -122.3, 38.0],
        "center": [-122.65, 37.75, 12],
        "tiles": tiles,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    return str(out.resolve())


def build_shared_mosaicjson_cases(
    mosaic_url: str,
    poly_feature: dict,
    hs_params: str,
) -> list[tuple[str, str, str, dict | None, str]]:
    """Family-parameterised shared differential cases for `/mosaicjson/*` (#450)."""
    p = "/mosaicjson"
    q_url = quote(mosaic_url, safe="")
    return [
        (f"GET {p}/WebMercatorQuad/tilejson.json", "GET", f"{p}/WebMercatorQuad/tilejson.json?url={q_url}", None, "json_tj"),
        # TiTiler 2.4.1 MosaicTilerFactory does not mount /mosaicjson/{tms}/WMTSCapabilities.xml
        # (matching adversarial_diff_oracle.py); verify cogzilla emits valid 200 WMTS XML.
        (f"GET {p}/WebMercatorQuad/WMTSCapabilities.xml", "GET", f"{p}/WebMercatorQuad/WMTSCapabilities.xml?url={q_url}", None, "wmts_xml_cw_only"),
        (f"GET {p}/tiles/WebMercatorQuad/12/652/1583.png (RGB)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.png?tilesize=512", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&tilesize=512&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.jpg (JPEG)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.jpg?url={q_url}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.webp (WebP)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.webp?url={q_url}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.png (colormap viridis)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&bidx=1&rescale=0,0.35&colormap_name=viridis", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.png (expression NDVI)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&expression=(b2-b1)/(b2%2Bb1)&rescale=-1,1&colormap_name=rdylgn", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.png (algorithm=hillshade)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&bidx=1&algorithm=hillshade&algorithm_params={hs_params}", None, "png_loose"),
        (f"GET {p}/tiles/.../12/652/1583.png (nodata=0)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.png?url={q_url}&bidx=1&rescale=0,0.35&nodata=0", None, "png"),
        (f"GET {p}/tiles/.../12/652/1583.npy (NPY)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.npy?url={q_url}&bidx=1&bidx=2&bidx=3", None, "npy"),
        (f"GET {p}/tiles/.../12/652/1583.tif (GeoTIFF)", "GET", f"{p}/tiles/WebMercatorQuad/12/652/1583.tif?url={q_url}&bidx=1&bidx=2&bidx=3", None, "geotiff"),
        (f"GET {p}/point/-122.65,37.75", "GET", f"{p}/point/-122.65,37.75?url={q_url}", None, "json_mosaic_point"),
        (f"POST {p}/statistics (polygon)", "POST", f"{p}/statistics?url={q_url}&bidx=1", poly_feature, "json_post_stats"),
    ]


def build_shared_zarr_cases(zarr_url: str, variable: str = "data") -> list[tuple[str, str, str, dict | None, str]]:
    """Family-parameterised shared differential cases for `/zarr/*` when `titiler.xarray` is mounted."""
    p = "/zarr"
    q = f"url={quote(zarr_url, safe='')}&variable={quote(variable, safe='')}"
    return [
        (f"GET {p}/info", "GET", f"{p}/info?{q}", None, "json_info"),
        (f"GET {p}/WebMercatorQuad/tilejson.json", "GET", f"{p}/WebMercatorQuad/tilejson.json?{q}", None, "json_tj"),
        (f"GET {p}/tiles/WebMercatorQuad/0/0/0.png (rescale+viridis)", "GET", f"{p}/tiles/WebMercatorQuad/0/0/0.png?{q}&rescale=0,255&colormap_name=viridis", None, "png"),
        (f"GET {p}/tiles/WebMercatorQuad/0/0/0.jpg (JPEG)", "GET", f"{p}/tiles/WebMercatorQuad/0/0/0.jpg?{q}&rescale=0,255", None, "png"),
        (f"GET {p}/tiles/WebMercatorQuad/0/0/0.npy (NPY)", "GET", f"{p}/tiles/WebMercatorQuad/0/0/0.npy?{q}", None, "npy"),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live HTTP differential oracle: TiTiler 2.4 vs cogzilla-server")
    default_fams = ",".join(k for k, v in FAMILIES.items() if v["default"])
    parser.add_argument(
        "--families",
        default=None,
        help=f"Comma-separated route families to test (available: {','.join(FAMILIES)}; default: {default_fams})",
    )
    parser.add_argument(
        "--list-families",
        action="store_true",
        help="Print the route family coverage registry and exit",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not invoke `cargo build --release -p cogzilla-server` when the binary is absent",
    )
    parser.add_argument(
        "--zarr-url",
        default="",
        help="Zarr store path/URL for `--families zarr` (defaults to benches/fixtures/zarr/v2_2d.zarr when present)",
    )
    parser.add_argument(
        "--json-out",
        default=str(RESULTS / "titiler_diff_oracle.json"),
        help="Path to write JSON summary report",
    )
    return parser.parse_args(argv)


def ensure_dtype_fixtures() -> dict[str, tuple[str, str]]:
    """Generate 1024x1024 DEFLATE COG fixtures for ALL 8 standard GDAL numeric dtypes."""
    out_dir = FIXTURES / "dtypes"
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.linspace(0.0, 4.0 * np.pi, 1024, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 4.0 * np.pi, 1024, dtype=np.float64)[None, :]
    norm = 0.5 + 0.45 * np.sin(x * 0.9) * np.cos(y * 0.7)  # [0.05, 0.95]
    transform = from_bounds(-13650000.0, 4500000.0, -13550000.0, 4600000.0, 1024, 1024)
    crs = CRS.from_epsg(3857)

    specs = [
        ("uint8", (norm * 240 + 5).astype(np.uint8), 2, "0,255"),
        ("int8", (norm * 200 - 100).astype(np.int8), 2, "-100,100"),
        ("uint16", (norm * 50000 + 1000).astype(np.uint16), 2, "0,60000"),
        ("int16", (norm * 20000 - 10000).astype(np.int16), 2, "-10000,10000"),
        ("uint32", (norm * 100000 + 500).astype(np.uint32), 2, "0,110000"),
        ("int32", (norm * 100000 - 50000).astype(np.int32), 2, "-50000,50000"),
        ("float32", (norm * 1000.0).astype(np.float32), 3, "0,1000"),
        ("float64", (norm * 1000.0).astype(np.float64), 3, "0,1000"),
    ]
    paths = {}
    for dtype_name, arr, pred, rescale in specs:
        p = out_dir / f"dtype_{dtype_name}.tif"
        write_cog(
            p,
            arr,
            crs,
            transform=transform,
            dtype=dtype_name,
            compress="DEFLATE",
            predictor=pred,
            blocksize=512,
            overwrite=False,
        )
        paths[dtype_name] = (str(p.resolve()), rescale)
    return paths


def check_error_status(kind: str, cw_status: int, tt_status: int) -> tuple[bool, str]:
    """Evaluate an error-status parity case (`status_exact`, `status_exact:CODE`, `status_in:C1,C2`, `status_4xx`)."""
    if kind == "status_exact":
        ok = cw_status == tt_status
        expected_note = ""
    elif kind.startswith("status_exact:"):
        expected = int(kind.split(":", 1)[1])
        ok = cw_status == expected and tt_status == expected
        expected_note = f" (expected {expected})"
    elif kind.startswith("status_in:"):
        allowed = {int(c) for c in kind.split(":", 1)[1].split(",") if c.strip()}
        ok = cw_status in allowed and tt_status in allowed
        expected_note = f" (allowed {sorted(allowed)})"
    elif kind == "status_4xx":
        ok = 400 <= cw_status < 500 and 400 <= tt_status < 500
        expected_note = " (expected 4xx)"
    else:
        raise ValueError(f"Unknown error status kind: {kind!r}")
    return ok, f"status cw={cw_status} vs tt={tt_status}{expected_note}"


def resolve_families(families_arg: str | None) -> set[str]:
    """Validate requested route families and verify required TiTiler reference packages."""
    default_fams = ",".join(k for k, v in FAMILIES.items() if v["default"])
    explicit_request = families_arg is not None
    raw_families = families_arg if explicit_request else default_fams
    requested_families = [f.strip() for f in raw_families.split(",") if f.strip()]
    if not requested_families:
        raise SystemExit("No route families requested (--families was empty)")
    unknown = [f for f in requested_families if f not in FAMILIES]
    if unknown:
        raise SystemExit(f"Unknown route family(ies): {unknown} (valid: {list(FAMILIES)})")
    if "searches" in requested_families:
        raise SystemExit(
            "Family 'searches' requires PostgreSQL/pgSTAC; run benches/pgstac_diff_oracle.py instead"
        )

    active_families: set[str] = set()
    for fam in requested_families:
        needs = FAMILIES[fam]["needs"]
        if needs and importlib.util.find_spec(str(needs)) is None:
            if explicit_request:
                raise SystemExit(
                    f"Requested family '{fam}' requires reference package '{needs}', which is not installed"
                )
            print(f"[oracle] skipping family '{fam}': optional reference package '{needs}' is not installed")
            continue
        active_families.add(fam)
    if not active_families:
        raise SystemExit("No active route families left to test after dependency checks")
    return active_families


def _finite_err(a: object, b: object) -> float | None:
    """Return `abs(float(a) - float(b))` if both are finite numbers, else `None`."""
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return None
    return abs(fa - fb)


def _geometry_coverage_truth(path: str, feature: dict | None, stats: dict, label: str) -> str | None:
    """Check geometry statistics coverage against the source file instead of TiTiler.

    cogzilla reports `count`, `masked_pixels` and `valid_percent` relative to the polygon (exact
    coverage, titiler-divergences.md 1.1); TiTiler relative to the polygon's bounding window, and
    with `max_size` the two servers count on different grids. What the file settles: a polygon
    inside the raster whose bounding box holds no masked source pixel is 100% valid.
    """
    import rasterio
    from rasterio.warp import transform_geom

    for band, b in stats.items():
        if not isinstance(b, dict) or "valid_percent" not in b:
            continue
        vp, masked = b.get("valid_percent"), b.get("masked_pixels")
        if not (_is_finite_number(vp) and 0.0 <= float(vp) <= 100.0):
            return f"{label}{band}.valid_percent out of range: {vp}"
        if masked is not None and not (_is_finite_number(masked) and float(masked) >= 0.0):
            return f"{label}{band}.masked_pixels negative or non-finite: {masked}"
    if not feature:
        return None
    geom = feature.get("geometry", feature)
    kinds = {g.get("type") for g in (geom.get("geometries") or [geom])}
    if not kinds <= {"Polygon", "MultiPolygon"}:
        return None
    parsed = urlparse(path)
    query = parse_qs(parsed.query)
    url = (query.get("url") or [None])[0]
    # Only a single local raster has a file to check against (not STAC items or mosaics).
    if not parsed.path.startswith("/cog/") or not url or "://" in url:
        return None
    try:
        ds = rasterio.open(url)
    except rasterio.errors.RasterioIOError:
        return None
    with ds:
        coord_crs = (query.get("coord_crs") or ["EPSG:4326"])[0]
        xs, ys = [], []

        def walk(coords: object) -> None:
            if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], (int, float)):
                xs.append(float(coords[0]))
                ys.append(float(coords[1]))
            elif isinstance(coords, (list, tuple)):
                for c in coords:
                    walk(c)

        projected = transform_geom(coord_crs, ds.crs, geom)
        for part in projected.get("geometries") or [projected]:
            walk(part["coordinates"])
        left, bottom, right, top = ds.bounds
        if not xs or not (min(xs) >= left and min(ys) >= bottom and max(xs) <= right and max(ys) <= top):
            return None
        from rasterio.windows import from_bounds as window_from_bounds

        window = window_from_bounds(min(xs), min(ys), max(xs), max(ys), ds.transform).round_offsets().round_lengths()
        if not (ds.dataset_mask(window=window) > 0).all():
            return None  # some source pixel near the polygon is nodata: no exact expectation
    for band, b in stats.items():
        if not isinstance(b, dict) or "valid_percent" not in b:
            continue
        vp, masked = float(b["valid_percent"]), float(b.get("masked_pixels") or 0.0)
        if abs(vp - 100.0) > 1e-6 or masked > 1e-6 * max(1.0, float(b.get("count") or 0.0)):
            return f"{label}{band} inside an all-valid raster: valid_percent={vp} masked_pixels={masked}"
    return None


def _request_feature(response: object) -> dict | None:
    """The GeoJSON body a POST case sent, read back from the httpx response."""
    try:
        body = response.request.content
        return json.loads(body) if body else None
    except Exception:  # noqa: BLE001 - no body means no geometry to check
        return None


def _compare_band_stats(
    j_cw: dict,
    j_tt: dict,
    *,
    rel_tol: float,
    prefix: str = "",
    coverage_vs_reference: bool = True,
) -> tuple[bool, str]:
    """Compare b1 mean/std and, unless disabled, the coverage fields against the reference."""
    b1_cw, b1_tt = j_cw["b1"], j_tt["b1"]
    m_err = _finite_err(b1_cw.get("mean"), b1_tt.get("mean"))
    s_err = _finite_err(b1_cw.get("std"), b1_tt.get("std"))
    if m_err is None or s_err is None:
        return False, f"{prefix}b1 non-finite mean/std cw=({b1_cw.get('mean')},{b1_cw.get('std')}) tt=({b1_tt.get('mean')},{b1_tt.get('std')})"
    scale = max(1.0, abs(float(b1_tt["mean"])))
    ok = (m_err / scale) < rel_tol and (s_err / scale) < rel_tol
    parity = f"{prefix}b1.mean_err={m_err:.5f} b1.std_err={s_err:.5f}"
    if not coverage_vs_reference:
        return ok, parity
    for band in sorted(set(j_cw) & set(j_tt)):
        if isinstance(j_cw[band], dict) and isinstance(j_tt[band], dict):
            cov_diff = check_stats_coverage(j_cw[band], j_tt[band], f"{prefix}{band}")
            if cov_diff is not None:
                return False, f"{parity} ({cov_diff})"
    return ok, parity


def evaluate_response(kind: str, path: str, r_cw: object, r_tt: object) -> tuple[bool, str]:
    """Compare two HTTP 200 responses according to case `kind`; unknown kinds always fail."""
    if kind == "png":
        return compare_images(r_cw.content, r_tt.content)
    if kind == "png_mask":
        return compare_images(r_cw.content, r_tt.content, min_mask_pct=99.0, min_psnr=0.0)
    if kind == "png_loose":
        return compare_images(r_cw.content, r_tt.content, min_mask_pct=98.0, min_psnr=15.0)
    if kind == "geotiff_warped":
        # Reprojected reads: cogzilla reads the finest overview at or above the output
        # resolution, GDAL's warper the next coarser one (titiler-divergences.md, overview
        # choice), so nearest-neighbour samples come from different source pixels.
        return compare_geotiffs(
            r_cw.content,
            r_tt.content,
            compare_pixels=True,
            smooth=True,
            masked="return_mask=false" not in path.lower(),
        )
    if kind == "geotiff":
        return compare_geotiffs(
            r_cw.content,
            r_tt.content,
            compare_pixels=True,
            masked="return_mask=false" not in path.lower(),
        )
    if kind == "npy":
        return compare_npy(
            r_cw.content,
            r_tt.content,
            check_values=True,
            masked="return_mask=false" not in path.lower(),
        )
    if kind == "wmts_xml":
        return compare_wmts_xml(r_cw.content, r_tt.content)
    if kind == "json_bounds":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        errs = [_finite_err(a, b) for a, b in zip(j_cw["bounds"], j_tt["bounds"])]
        if len(j_cw["bounds"]) != len(j_tt["bounds"]) or not errs or any(e is None for e in errs):
            return False, f"invalid/non-finite bounds cw={j_cw['bounds']} vs tt={j_tt['bounds']}"
        b_err = max(errs)
        scale = max(1.0, abs(float(j_tt["bounds"][2]) - float(j_tt["bounds"][0])))
        return (b_err / scale) < 1e-3, f"bounds_err={b_err:.5f} rel={b_err / scale:.5f}"
    if kind == "json_info":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        errs = [_finite_err(a, b) for a, b in zip(j_cw["bounds"], j_tt["bounds"])]
        if len(j_cw["bounds"]) != len(j_tt["bounds"]) or not errs or any(e is None for e in errs):
            return False, f"invalid/non-finite bounds cw={j_cw['bounds']} vs tt={j_tt['bounds']}"
        b_err = max(errs)
        ok = j_cw["dtype"] == j_tt["dtype"] and j_cw["count"] == j_tt["count"] and b_err < 1e-3
        return ok, f"dtype={j_cw['dtype']}=={j_tt['dtype']} count={j_cw['count']}=={j_tt['count']} bounds_err={b_err:.5f} deg"
    if kind == "json_geojson":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = j_cw["type"] == j_tt["type"] and j_cw["geometry"]["type"] == j_tt["geometry"]["type"]
        return ok, f"type={j_cw['type']}=={j_tt['type']} geom={j_cw['geometry']['type']}=={j_tt['geometry']['type']}"
    if kind == "json_tj":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        errs = [_finite_err(a, b) for a, b in zip(j_cw["bounds"], j_tt["bounds"])]
        if len(j_cw["bounds"]) != len(j_tt["bounds"]) or not errs or any(e is None for e in errs):
            return False, f"invalid/non-finite bounds cw={j_cw['bounds']} vs tt={j_tt['bounds']}"
        b_err = max(errs)
        ok = j_cw["tilejson"] == j_tt["tilejson"] and b_err < 1e-3
        return ok, f"tilejson={j_cw['tilejson']}=={j_tt['tilejson']} zoom=({j_cw['minzoom']},{j_cw['maxzoom']}) vs ({j_tt['minzoom']},{j_tt['maxzoom']}) bounds_err={b_err:.5f}"
    if kind == "json_point":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        if len(j_cw["values"]) != len(j_tt["values"]) or not j_cw["values"]:
            return False, f"values len cw={len(j_cw['values'])} vs tt={len(j_tt['values'])}"
        errs = [_finite_err(a, b) for a, b in zip(j_cw["values"], j_tt["values"])]
        if any(e is None for e in errs):
            return False, f"non-finite point values cw={j_cw['values']} vs tt={j_tt['values']}"
        v_err = max(errs)
        return v_err < 1e-4, f"max_val_err={v_err:.7f} bands={j_cw['band_names']}"
    if kind == "json_mosaic_point":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        a_cw, a_tt = j_cw.get("assets", []), j_tt.get("assets", [])
        if not a_cw or not a_tt:
            return False, f"empty assets cw={len(a_cw)} tt={len(a_tt)}"
        v_cw, v_tt = a_cw[0]["values"], a_tt[0]["values"]
        if len(a_cw) != len(a_tt) or len(v_cw) != len(v_tt):
            return False, f"assets={len(a_cw)} vs {len(a_tt)} values={len(v_cw)} vs {len(v_tt)}"
        errs = [_finite_err(a, b) for a, b in zip(v_cw, v_tt)]
        if any(e is None for e in errs):
            return False, f"non-finite mosaic point values cw={v_cw} vs tt={v_tt}"
        v_err = max(errs, default=0.0)
        return v_err < 1e-4, f"assets={len(a_cw)}=={len(a_tt)} max_val_err={v_err:.7f}"
    if kind == "json_stats":
        return _compare_band_stats(r_cw.json(), r_tt.json(), rel_tol=1e-2)
    if kind == "json_stats_ext":
        j_cw, j_tt = r_cw.json()["b1"], r_tt.json()["b1"]
        p10_err = _finite_err(j_cw.get("percentile_10"), j_tt.get("percentile_10"))
        p90_err = _finite_err(j_cw.get("percentile_90"), j_tt.get("percentile_90"))
        if p10_err is None or p90_err is None:
            return False, f"non-finite percentiles cw={j_cw} vs tt={j_tt}"
        bins_ok = len(j_cw["histogram"][0]) == len(j_tt["histogram"][0]) == 10
        ok = bins_ok and p10_err < 0.05 and p90_err < 0.05
        parity = f"p10_err={p10_err:.4f} p90_err={p90_err:.4f} bins={len(j_cw['histogram'][0])}"
        cov_diff = check_stats_coverage(j_cw, j_tt, "b1")
        if cov_diff is not None:
            return False, f"{parity} ({cov_diff})"
        return ok, parity
    if kind == "json_stats_hist":
        j_cw, j_tt = r_cw.json()["b1"], r_tt.json()["b1"]
        edges_cw, edges_tt = j_cw["histogram"][1], j_tt["histogram"][1]
        counts_cw, counts_tt = j_cw["histogram"][0], j_tt["histogram"][0]
        edge_errs = [_finite_err(a, b) for a, b in zip(edges_cw, edges_tt)]
        ok = (
            len(edges_cw) == len(edges_tt)
            and all(e is not None and e < 1e-6 for e in edge_errs)
            and counts_cw == counts_tt
        )
        return ok, f"edges={edges_cw} counts cw={counts_cw} vs tt={counts_tt}"
    if kind == "json_stats_keys":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = set(j_cw.keys()) == set(j_tt.keys())
        return ok, f"keys cw={sorted(j_cw.keys())} vs tt={sorted(j_tt.keys())}"
    if kind == "json_stats_cat":
        h_cw, h_tt = r_cw.json()["b1"]["histogram"], r_tt.json()["b1"]["histogram"]
        ok = len(h_cw) == 2 and len(h_tt) == 2 and h_cw[1] == h_tt[1] and len(h_cw[0]) == len(h_tt[0])
        max_cnt_diff = max((abs(a - b) for a, b in zip(h_cw[0], h_tt[0])), default=0) if ok else -1
        ok = ok and max_cnt_diff <= 2
        return ok, f"cats={len(h_cw[1])}=={len(h_tt[1])} max_cnt_diff={max_cnt_diff}"
    if kind == "json_post_stats":
        j_cw = r_cw.json()["properties"]["statistics"]
        j_tt = r_tt.json()["properties"]["statistics"]
        ok, note = _compare_band_stats(j_cw, j_tt, rel_tol=2e-2, prefix="poly ", coverage_vs_reference=False)
        truth = _geometry_coverage_truth(path, _request_feature(r_cw), j_cw, "poly ")
        return (False, f"{note} ({truth})") if truth else (ok, note)
    if kind == "json_post_stats_fc":
        f_cw = r_cw.json()["features"]
        f_tt = r_tt.json()["features"]
        if len(f_cw) != len(f_tt) or len(f_cw) != 2:
            return False, f"features cw={len(f_cw)} vs tt={len(f_tt)}"
        errs = []
        for idx, (a, b) in enumerate(zip(f_cw, f_tt)):
            sc = a["properties"]["statistics"]
            st = b["properties"]["statistics"]
            e = _finite_err(sc["b1"].get("mean"), st["b1"].get("mean"))
            if e is None:
                return False, f"feature[{idx}] non-finite mean"
            errs.append(e)
            sent = _request_feature(r_cw)
            feats = sent.get("features") if isinstance(sent, dict) else None
            truth = _geometry_coverage_truth(
                path, feats[idx] if feats and idx < len(feats) else None, sc, f"features[{idx}]."
            )
            if truth is not None:
                return False, f"features={len(f_cw)} ({truth})"
        m_err = max(errs)
        return m_err < 0.02, f"features={len(f_cw)} max_mean_err={m_err:.5f}"
    if kind == "json_algs":
        a_cw = set(r_cw.json().keys())
        a_tt = set(r_tt.json().keys())
        ok = a_tt.issubset(a_cw)
        return ok, f"cw={len(a_cw)} tt={len(a_tt)} missing={sorted(a_tt - a_cw)}"
    if kind == "json_alg_one":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = "title" in j_cw and "title" in j_tt
        return ok, f"title cw={j_cw.get('title')!r} tt={j_tt.get('title')!r}"
    if kind == "json_alg_schema":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = (
            j_cw.get("title") == j_tt.get("title")
            and j_cw.get("inputs") == j_tt.get("inputs")
            and j_cw.get("outputs") == j_tt.get("outputs")
            and set(j_cw.get("parameters", {}).keys()) == set(j_tt.get("parameters", {}).keys())
        )
        return ok, f"title={j_cw.get('title')!r} out={j_cw.get('outputs')} params={sorted(j_cw.get('parameters', {}).keys())}"
    if kind == "json_cmaps":
        j_cw = {c["id"] for c in r_cw.json()["colormaps"]}
        j_tt = {c["id"] for c in r_tt.json()["colormaps"]}
        overlap = len(j_cw & j_tt)
        ok = overlap == len(j_tt)
        return ok, f"cogzilla={len(j_cw)} titiler={len(j_tt)} overlap={overlap}/{len(j_cw)}"
    if kind == "json_cmap_lut":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        exact = sum(1 for k in j_cw if j_cw[k] == j_tt.get(k))
        return exact == 256, f"exact_entries={exact}/256"
    if kind == "json_tms_list":
        ids_cw = {t["id"] for t in r_cw.json()["tileMatrixSets"]}
        ids_tt = {t["id"] for t in r_tt.json()["tileMatrixSets"]}
        ok = ids_cw.issubset(ids_tt)
        return ok, f"count={len(ids_cw)} subset_of_tt={ok}"
    if kind == "json_tms_one":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = j_cw["id"] == j_tt["id"] and len(j_cw["tileMatrices"]) == len(j_tt["tileMatrices"])
        return ok, f"id={j_cw['id']}=={j_tt['id']} matrices={len(j_cw['tileMatrices'])}=={len(j_tt['tileMatrices'])}"
    if kind == "json_stac_assets":
        j_cw, j_tt = set(r_cw.json()), set(r_tt.json())
        ok = j_cw == j_tt
        return ok, f"assets={sorted(j_cw)} exact_match={ok}"
    if kind == "auto_ct":
        ct_cw = r_cw.headers.get("content-type", "").split(";")[0].strip().lower()
        ct_tt = r_tt.headers.get("content-type", "").split(";")[0].strip().lower()
        ok = ct_cw == ct_tt and ct_cw in ("image/jpeg", "image/png")
        return ok, f"content-type cw={ct_cw} vs tt={ct_tt}"
    if kind == "json_stac_info":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        ok = sorted(j_cw.keys()) == sorted(j_tt.keys())
        return ok, f"keys={sorted(j_cw.keys())}=={sorted(j_tt.keys())}"
    if kind == "json_stac_asset_stats":
        j_cw, j_tt = r_cw.json(), r_tt.json()
        m_err = _finite_err(j_cw["red"]["b1"].get("mean"), j_tt["red"]["b1"].get("mean"))
        if m_err is None:
            return False, "non-finite red.b1.mean"
        ok = sorted(j_cw.keys()) == sorted(j_tt.keys()) and m_err < 5.0
        parity = f"keys={sorted(j_cw.keys())}=={sorted(j_tt.keys())} red.b1.mean_err={m_err:.2f}"
        cov_diff = check_stats_coverage(j_cw["red"]["b1"], j_tt["red"]["b1"], "red.b1")
        if cov_diff is not None:
            return False, f"{parity} ({cov_diff})"
        return ok, parity
    if kind == "geo_headers":
        crs_cw, crs_tt = r_cw.headers.get("content-crs"), r_tt.headers.get("content-crs")
        bb_cw, bb_tt = r_cw.headers.get("content-bbox"), r_tt.headers.get("content-bbox")
        crs_ok = bool(crs_cw) and crs_cw == crs_tt
        bb_ok = False
        max_rel = 1.0
        if bb_cw and bb_tt:
            v_cw = [float(x) for x in bb_cw.split(",")]
            v_tt = [float(x) for x in bb_tt.split(",")]
            if len(v_cw) == 4 and len(v_tt) == 4 and all(
                math.isfinite(a) and math.isfinite(b) for a, b in zip(v_cw, v_tt)
            ):
                max_rel = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(v_cw, v_tt))
                bb_ok = max_rel < 1e-4
        ok = crs_ok and bb_ok
        return ok, f"crs={crs_cw} vs {crs_tt} bbox_rel_err={max_rel:.2e}"
    if kind in ("gray_png", "gray_png_l", "gray_jpg"):
        im_cw = Image.open(io.BytesIO(r_cw.content))
        im_tt = Image.open(io.BytesIO(r_tt.content))
        if kind == "gray_png":
            ok = im_cw.mode in ("L", "LA") and im_tt.mode in ("L", "LA")
        else:
            ok = im_cw.mode == "L" and im_tt.mode == "L"
        return ok, f"mode cw={im_cw.mode} vs tt={im_tt.mode}"
    return False, f"FAIL unknown kind {kind!r}"


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.list_families:
        print(f"{'family':12s} | {'prefix':12s} | {'default':7s} | {'reference_pkg'}")
        print("-" * 60)
        for name, spec in FAMILIES.items():
            needs = spec["needs"] or "titiler.core"
            avail = importlib.util.find_spec(str(needs)) is not None
            print(f"{name:12s} | {str(spec['prefix']):12s} | {str(spec['default']):7s} | {needs} (installed={avail})")
        return

    active_families = resolve_families(args.families)

    RESULTS.mkdir(parents=True, exist_ok=True)
    if not COGZILLA_BIN.exists():
        if args.skip_build:
            raise SystemExit(f"cogzilla-server binary not found at {COGZILLA_BIN} (--skip-build set)")
        print("Building cogzilla-server --release...")
        subprocess.run(["cargo", "build", "--release", "-p", "cogzilla-server"], cwd=ROOT, check=True)

    app_lines = [
        "from fastapi import FastAPI",
        "from rio_tiler.errors import PointOutsideBounds",
        "from rio_tiler.io import STACReader",
        "from titiler.core.errors import DEFAULT_STATUS_CODES, add_exception_handlers",
        "from titiler.core.factory import (",
        "    TilerFactory, MultiBaseTilerFactory, ColorMapFactory, TMSFactory, AlgorithmFactory",
        ")",
    ]
    if "mosaicjson" in active_families:
        app_lines.append("from cogeo_mosaic.backends import MosaicBackend")
        app_lines.append("from titiler.mosaic.errors import MOSAIC_STATUS_CODES")
        app_lines.append("from titiler.mosaic.factory import MosaicTilerFactory")
    if "zarr" in active_families:
        app_lines.append("from titiler.xarray.factory import TilerFactory as XarrayTilerFactory")
    status_expr = (
        "{**DEFAULT_STATUS_CODES, **MOSAIC_STATUS_CODES, PointOutsideBounds: 404}"
        if "mosaicjson" in active_families
        else "{**DEFAULT_STATUS_CODES, PointOutsideBounds: 404}"
    )
    app_lines += [
        "app = FastAPI()",
        f"add_exception_handlers(app, {status_expr})",
        "cog = TilerFactory(router_prefix='/cog', add_ogc_maps=True)",
        "stac = MultiBaseTilerFactory(reader=STACReader, router_prefix='/stac', add_ogc_maps=True)",
        "cmaps = ColorMapFactory()",
        "tms = TMSFactory()",
        "algs = AlgorithmFactory()",
        "app.include_router(cog.router, prefix='/cog')",
        "app.include_router(stac.router, prefix='/stac')",
        "app.include_router(cmaps.router)",
        "app.include_router(tms.router)",
        "app.include_router(algs.router)",
    ]
    if "mosaicjson" in active_families:
        app_lines += [
            "mosaic = MosaicTilerFactory(backend=MosaicBackend, router_prefix='/mosaicjson', add_ogc_maps=True, add_statistics=True)",
            "app.include_router(mosaic.router, prefix='/mosaicjson')",
        ]
    if "zarr" in active_families:
        app_lines += [
            "zarr_tiler = XarrayTilerFactory(router_prefix='/zarr')",
            "app.include_router(zarr_tiler.router, prefix='/zarr')",
        ]

    tt_app = RESULTS / "_titiler_oracle_app.py"
    tt_app.write_text("\n".join(app_lines) + "\n")

    cw_proc = subprocess.Popen(
        [str(COGZILLA_BIN), "--bind", f"127.0.0.1:{PORT_CW}", "--cache-mb", "512"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tt_env = os.environ.copy()
    tt_env.update({
        "GDAL_CACHEMAX": "512",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "VSI_CACHE": "TRUE",
    })
    tt_stderr_path = RESULTS / "_titiler_oracle_stderr.log"
    tt_stderr_file = open(tt_stderr_path, "wb")
    tt_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "_titiler_oracle_app:app",
            "--app-dir",
            str(RESULTS),
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT_TT),
            "--workers",
            "1",
            "--log-level",
            "error",
        ],
        env=tt_env,
        stdout=subprocess.DEVNULL,
        stderr=tt_stderr_file,
    )

    try:
        wait_ready(f"http://127.0.0.1:{PORT_CW}/healthz")
        try:
            wait_ready(f"http://127.0.0.1:{PORT_TT}/openapi.json")
        except Exception:
            tt_stderr_file.flush()
            if tt_stderr_path.exists():
                sys.stderr.write(
                    "\n--- TiTiler reference server stderr ---\n"
                    + tt_stderr_path.read_text(errors="replace")
                    + "\n--- end TiTiler stderr ---\n"
                )
            raise

        sat = str((FIXTURES / "satellite_utm10n_rgb_zstd_p3.tif").resolve())
        merc = str((FIXTURES / "mercator_4k_zstd_p3.tif").resolve())
        stac_item = str((FIXTURES / "landsat_c2_stac.json").resolve())
        cw_base = f"http://127.0.0.1:{PORT_CW}"
        tt_base = f"http://127.0.0.1:{PORT_TT}"

        poly_feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-122.80, 37.60],
                    [-122.50, 37.60],
                    [-122.50, 37.90],
                    [-122.80, 37.90],
                    [-122.80, 37.60],
                ]],
            },
            "properties": {},
        }
        tri_feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-122.78, 37.62],
                    [-122.52, 37.62],
                    [-122.78, 37.88],
                    [-122.78, 37.62],
                ]],
            },
            "properties": {},
        }
        gc_overlap = {
            "type": "Feature",
            "geometry": {
                "type": "GeometryCollection",
                "geometries": [
                    {
                        "type": "Polygon",
                        "coordinates": [[
                            [-122.78, 37.62], [-122.60, 37.62],
                            [-122.60, 37.80], [-122.78, 37.80], [-122.78, 37.62],
                        ]],
                    },
                    {
                        "type": "Polygon",
                        "coordinates": [[
                            [-122.70, 37.70], [-122.52, 37.70],
                            [-122.52, 37.88], [-122.70, 37.88], [-122.70, 37.70],
                        ]],
                    },
                ],
            },
            "properties": {},
        }
        fc_two = {
            "type": "FeatureCollection",
            "features": [poly_feature, tri_feature],
        }
        hole_feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [-122.80, 37.60], [-122.50, 37.60],
                        [-122.50, 37.90], [-122.80, 37.90], [-122.80, 37.60],
                    ],
                    [
                        [-122.725, 37.675], [-122.575, 37.675],
                        [-122.575, 37.825], [-122.725, 37.825], [-122.725, 37.675],
                    ],
                ],
            },
            "properties": {},
        }
        discrete_cmap = quote(json.dumps({"0": [0, 0, 0, 0], "100": [255, 0, 0, 255], "200": [0, 255, 0, 255]}))
        interval_cmap = quote(json.dumps([[[0, 200], [0, 0, 255, 255]], [[200, 600], [0, 255, 0, 255]], [[600, 1200], [255, 0, 0, 255]]]))
        hs_params = quote(json.dumps({"buffer": 0}))
        dtype_paths = ensure_dtype_fixtures()
        u8_path = dtype_paths["uint8"][0]

        cases = [
            # --- /cog metadata & discovery ---
            ("GET /cog/info", "GET", f"/cog/info?url={sat}", None, "json_info"),
            ("GET /cog/info.geojson", "GET", f"/cog/info.geojson?url={sat}", None, "json_geojson"),
            ("GET /cog/WebMercatorQuad/tilejson.json", "GET", f"/cog/WebMercatorQuad/tilejson.json?url={sat}", None, "json_tj"),
            ("GET /cog/WorldCRS84Quad/tilejson.json", "GET", f"/cog/WorldCRS84Quad/tilejson.json?url={sat}", None, "json_tj"),
            ("GET /cog/WebMercatorQuad/tilejson.json (zooms+scale)", "GET", f"/cog/WebMercatorQuad/tilejson.json?url={sat}&minzoom=10&maxzoom=14&tile_scale=2", None, "json_tj"),

            # --- /cog/tiles formats, scales, TMS, resampling, expressions, algorithms ---
            ("GET /cog/tiles/WebMercatorQuad/12/652/1583.png (Sat RGB)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/.../12/652/1583.png?tilesize=512", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&tilesize=512&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/.../12/652/1583.jpg (JPEG output)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.jpg?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/.../12/652/1583.webp (WebP output)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.webp?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/.../12/652/1583.tif (GeoTIFF output)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.tif?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "geotiff"),
            ("GET /cog/tiles/.../12/657/1582.tif (f32 + mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.tif?url={merc}", None, "geotiff"),
            ("GET /cog/tiles/.../12/657/1582.tif (f32 no mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.tif?url={merc}&return_mask=false", None, "geotiff"),
            ("GET /cog/tiles/.../12/652/1583.tif (2-band + mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.tif?url={sat}&bidx=1&bidx=2", None, "geotiff"),
            ("GET /cog/tiles/.../12/652/1583.npy (2-band + mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.npy?url={sat}&bidx=1&bidx=2", None, "npy"),
            ("GET /cog/tiles/.../12/652/1583.npy (NPY + mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.npy?url={sat}&bidx=1", None, "npy"),
            ("GET /cog/tiles/.../12/652/1583.npy (NPY no mask)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.npy?url={sat}&bidx=1&return_mask=false", None, "npy"),
            ("GET /cog/tiles/...?buffer=8 (Buffered 272px)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&buffer=8", None, "png"),
            ("GET /cog/tiles/...?padding=2", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&padding=2", None, "png"),
            ("GET /cog/tiles/...?return_mask=false (Opaque RGB)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&return_mask=false", None, "png"),
            ("GET /cog/tiles/...?color_formula=Gamma RGB 1.5", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&color_formula=Gamma%20RGB%201.5", None, "png"),
            ("GET /cog/tiles/...?color_formula=Sigmoidal RGB 15 0.35", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&color_formula=Sigmoidal%20RGB%2015%200.35", None, "png"),
            ("GET /cog/tiles/...?bidx=1+viridis+Gamma R 1.5", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&rescale=0,0.35&colormap_name=viridis&color_formula=Gamma%20R%201.5&reproject=bilinear", None, "png"),
            ("GET /cog/preview/...?bidx=1+viridis+Gamma R 1.5", "GET", f"/cog/preview/64x64.png?url={sat}&bidx=1&rescale=0,0.35&colormap_name=viridis&color_formula=Gamma%20R%201.5", None, "png"),
            ("GET /cog/tiles/WorldCRS84Quad/10/325/297.png (CRS84)", "GET", f"/cog/tiles/WorldCRS84Quad/10/325/297.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "png"),
            ("GET /cog/tiles/...?expression=(b1-b2)/(b1+b2)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&expression=(b1-b2)/(b1%2Bb2)&rescale=-0.5,0.5&colormap_name=viridis&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?expression=b3;b2;b1 (3-band expr)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&expression=b3;b2;b1&rescale=0,0.35", None, "png"),
            ("GET /cog/tiles/WebMercatorQuad/12/657/1582.png (Mercator)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&rescale=0,1000&colormap_name=viridis&resampling=bilinear", None, "png"),
            ("GET /cog/tiles/...?resampling=nearest (Mercator)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&rescale=0,1000&colormap_name=viridis&resampling=nearest", None, "png"),
            ("GET /cog/tiles/...?resampling=cubic (Mercator)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&rescale=0,1000&colormap_name=viridis&resampling=cubic", None, "png"),
            ("GET /cog/tiles/...?resampling=lanczos (Mercator)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&rescale=0,1000&colormap_name=viridis&resampling=lanczos", None, "png"),
            ("GET /cog/tiles/...?resampling=average (Mercator)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&rescale=0,1000&colormap_name=viridis&resampling=average", None, "png"),
            ("GET /cog/tiles/...?colormap=interval JSON", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&colormap={interval_cmap}", None, "png"),
            ("GET /cog/tiles/...?colormap=discrete JSON (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={u8_path}&colormap={discrete_cmap}", None, "png"),
            ("GET /cog/tiles/...?expression=sin(b1/100)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&expression=sin(b1/100)&rescale=-1,1&colormap_name=viridis", None, "png"),
            ("GET /cog/tiles/...?algorithm=hillshade (buffer=0)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&algorithm=hillshade&algorithm_params={hs_params}", None, "png_mask"),
            ("GET /cog/tiles/...?algorithm=hillshade&buffer=3", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&algorithm=hillshade&buffer=3", None, "png_mask"),
            ("GET /cog/tiles/...?algorithm=normalizedIndex", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&algorithm=normalizedIndex&rescale=-1,1&colormap_name=viridis&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=terrarium", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&algorithm=terrarium", None, "png"),
            ("GET /cog/tiles/...?expression=b1*2&algorithm=terrarium", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&expression=b1*2&algorithm=terrarium", None, "png"),
            ("GET /cog/tiles/...?expression=b1*3&algorithm=hillshade&buffer=3", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&expression=b1*3&algorithm=hillshade&buffer=3", None, "png_mask"),
            ("GET /cog/tiles/...?algorithm=terrainrgb", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&algorithm=terrainrgb", None, "png"),
            ("GET /cog/tiles/...?algorithm=ceil (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={u8_path}&algorithm=ceil&rescale=0,255", None, "png"),
            ("GET /cog/tiles/...?algorithm=floor (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={u8_path}&algorithm=floor&rescale=0,255", None, "png"),
            ("GET /cog/tiles/...?algorithm=cast (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={u8_path}&algorithm=cast", None, "png"),
            ("GET /cog/tiles/...?algorithm=contours", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={merc}&algorithm=contours", None, "png"),
            ("GET /cog/tiles/...?algorithm=bitonal (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={u8_path}&algorithm=bitonal", None, "png"),
            ("GET /cog/tiles/...?algorithm=grayscale (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=grayscale&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=mean (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=mean&rescale=0,0.35&reproject=bilinear", None, "png"),
            # An algorithm over band math: the expression first, then the algorithm over its outputs.
            ("GET /cog/tiles/...npy?expression=b1/3&algorithm=ceil (uint8)", "GET", f"/cog/tiles/WebMercatorQuad/12/657/1582.npy?url={u8_path}&expression=b1/3&algorithm=ceil", None, "npy"),
            ("GET /cog/statistics?expression=b1*2;b1&algorithm=floor (uint8)", "GET", f"/cog/statistics?url={u8_path}&expression=b1*2;b1&algorithm=floor", None, "json_stats"),
            ("GET /cog/statistics?expression=b1/2;b2&algorithm=max", "GET", f"/cog/statistics?url={sat}&expression=b1/2;b2&algorithm=max&max_size=256", None, "json_stats"),
            ("GET /cog/tiles/...?algorithm=median (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=median&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=min (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=min&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=max (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=max&rescale=0,0.35&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=sum (3-band)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=sum&rescale=0,1.0&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=std (3-band ddof=1)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=std&rescale=0,0.15&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/...?algorithm=var (3-band ddof=1)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&algorithm=var&rescale=0,0.02&reproject=bilinear", None, "png"),
            ("GET /cog/tiles/... (extension-less auto format)", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "auto_ct"),

            # --- /cog point, statistics, preview, bbox, feature, map ---
            ("GET /cog/point/-122.65,37.773", "GET", f"/cog/point/-122.65,37.773?url={sat}", None, "json_point"),
            ("GET /cog/point (coord_crs=EPSG:3857)", "GET", f"/cog/point/-13653336.0,4547451.0?url={sat}&coord_crs=EPSG:3857", None, "json_point"),
            ("GET /cog/point (coord_crs=epsg:900913)", "GET", f"/cog/point/-13653336.0,4547451.0?url={sat}&coord_crs=epsg:900913", None, "json_point"),
            ("GET /cog/point?bidx=3&bidx=1", "GET", f"/cog/point/-122.65,37.773?url={sat}&bidx=3&bidx=1", None, "json_point"),
            ("GET /cog/point?expression=(b1-b2)/(b1+b2)", "GET", f"/cog/point/-122.65,37.773?url={sat}&expression=(b1-b2)/(b1%2Bb2)", None, "json_point"),
            ("GET /cog/point?expression=where(b1>b2,1,0)", "GET", f"/cog/point/-122.65,37.773?url={sat}&expression=where(b1>b2,1,0)", None, "json_point"),
            ("GET /cog/statistics?max_size=512", "GET", f"/cog/statistics?url={sat}&max_size=512", None, "json_stats"),
            ("GET /cog/statistics?p=10&p=90&histogram_bins=10", "GET", f"/cog/statistics?url={sat}&max_size=256&p=10&p=90&histogram_bins=10", None, "json_stats_ext"),
            ("GET /cog/statistics?histogram_bins=0,50,100,150,256", "GET", f"/cog/statistics?url={u8_path}&histogram_bins=0,50,100,150,256", None, "json_stats_hist"),
            ("POST /cog/statistics?width=64&height=64", "POST", f"/cog/statistics?url={sat}&width=64&height=64", poly_feature, "json_post_stats"),
            ("POST /cog/statistics (LineString)", "POST", f"/cog/statistics?url={sat}", {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-122.75, 37.65], [-122.55, 37.85]]
                },
                "properties": {}
            }, "json_post_stats"),
            ("POST /cog/statistics (Point)", "POST", f"/cog/statistics?url={sat}", {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [-122.65, 37.773]
                },
                "properties": {}
            }, "json_post_stats"),
            ("GET /cog/statistics?bidx=3&bidx=1", "GET", f"/cog/statistics?url={sat}&max_size=256&bidx=3&bidx=1", None, "json_stats_keys"),
            ("GET /cog/statistics?categorical=true (uint8)", "GET", f"/cog/statistics?url={u8_path}&max_size=64&categorical=true", None, "json_stats_cat"),
            ("GET /cog/statistics?categorical=true&c=10&c=20", "GET", f"/cog/statistics?url={u8_path}&max_size=64&categorical=true&c=10&c=20", None, "json_stats_cat"),
            ("GET /cog/statistics?expression=(b1-b2)/(b1+b2)", "GET", f"/cog/statistics?url={sat}&max_size=128&expression=(b1-b2)/(b1%2Bb2)", None, "json_stats"),
            ("GET /cog/statistics?algorithm=normalizedIndex", "GET", f"/cog/statistics?url={sat}&max_size=128&bidx=1&bidx=2&algorithm=normalizedIndex", None, "json_stats"),
            ("GET /cog/statistics?algorithm=hillshade", "GET", f"/cog/statistics?url={merc}&max_size=64&algorithm=hillshade", None, "json_stats_keys"),
            ("GET /cog/statistics?algorithm=contours", "GET", f"/cog/statistics?url={merc}&max_size=64&algorithm=contours", None, "json_stats_keys"),
            ("GET /cog/statistics?algorithm=terrarium", "GET", f"/cog/statistics?url={merc}&max_size=64&algorithm=terrarium", None, "json_stats_keys"),
            ("GET /cog/statistics?width=64&height=64", "GET", f"/cog/statistics?url={sat}&width=64&height=64", None, "json_stats"),
            ("POST /cog/statistics (GeoJSON Polygon clip)", "POST", f"/cog/statistics?url={sat}&max_size=512", poly_feature, "json_post_stats"),
            ("POST /cog/statistics (Triangle clip)", "POST", f"/cog/statistics?url={sat}&max_size=256", tri_feature, "json_post_stats"),
            ("POST /cog/statistics (GeometryCollection overlap)", "POST", f"/cog/statistics?url={sat}&max_size=256", gc_overlap, "json_post_stats"),
            ("POST /cog/statistics (FeatureCollection)", "POST", f"/cog/statistics?url={sat}&max_size=256", fc_two, "json_post_stats_fc"),
            ("GET /cog/preview/256x256.png", "GET", f"/cog/preview/256x256.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "png"),
            ("GET /cog/preview/256x256.tif", "GET", f"/cog/preview/256x256.tif?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "geotiff"),
            ("GET /cog/preview?max_size=128", "GET", f"/cog/preview.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&max_size=128", None, "png"),
            ("GET /cog/preview (extension-less auto format)", "GET", f"/cog/preview?url={u8_path}", None, "auto_ct"),
            ("GET /cog/preview.png?dst_crs=EPSG:4326 (aspect)", "GET", f"/cog/preview.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&dst_crs=EPSG:4326&max_size=256", None, "png"),
            ("GET /cog/bbox/.../256x256.png", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/256x256.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "png"),
            ("GET /cog/bbox/.../256x256.tif", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/256x256.tif?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "geotiff_warped"),
            ("GET /cog/bbox (coord_crs+dst_crs=EPSG:3857)", "GET", f"/cog/bbox/-13670000,4525000,-13635000,4565000/256x256.png?url={sat}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "png"),
            ("POST /cog/feature/256x256.png (Polygon)", "POST", f"/cog/feature/256x256.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", poly_feature, "png"),
            ("POST /cog/feature/256x256.png (Triangle)", "POST", f"/cog/feature/256x256.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", tri_feature, "png"),
            ("POST /cog/feature/256x256.png (GeomColl overlap)", "POST", f"/cog/feature/256x256.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", gc_overlap, "png"),
            ("GET /cog/map (OGC API Maps)", "GET", f"/cog/map?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&width=128&height=128", None, "png"),

            # --- Error status parity ---
            # Exact-code cases enforce both servers return the exact expected status.
            # `status_in:...` cases tolerate documented cogzilla-vs-FastAPI 4xx splits
            # (e.g. cogzilla BadRequest 400 vs FastAPI validation 422, or 404 vs 422 enum)
            # while still rejecting unrelated 4xx codes like 405/413.
            ("ERR /cog/tiles OOB -> 404", "GET", f"/cog/tiles/WebMercatorQuad/12/0/0.png?url={sat}", None, "status_exact:404"),
            ("ERR /cog/point OOB -> 404", "GET", f"/cog/point/0,0?url={sat}", None, "status_exact:404"),
            # cogzilla returns 400 (BadRequest) for missing ?url=, FastAPI/TiTiler returns 422.
            ("ERR /cog/info missing url -> 400/422", "GET", "/cog/info", None, "status_in:400,422"),
            ("ERR /cog/point bare coord_crs=3857 -> 422", "GET", f"/cog/point/0,0?url={sat}&coord_crs=3857", None, "status_exact:422"),
            ("ERR /cog/point ESRI:3857 -> 422", "GET", f"/cog/point/0,0?url={sat}&coord_crs=ESRI:3857", None, "status_exact:422"),
            ("ERR /stac/info missing assets -> 400/422", "GET", f"/stac/info?url={stac_item}", None, "status_in:400,422"),
            ("ERR /colorMaps/nonexistent -> 404/422", "GET", "/colorMaps/nonexistent_cmap_xyz", None, "status_in:404,422"),
            ("ERR /algorithms/nonexistent -> 404/422", "GET", "/algorithms/nonexistent_alg_xyz", None, "status_in:404,422"),
            # Intentionally open 4xx: colormap on multi-band RGB is rejected by both servers with a 4xx.
            ("ERR /cog/tiles 3-band RGB + colormap_name -> 4xx", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&bidx=2&bidx=3&colormap_name=viridis", None, "status_4xx"),
        ]

        # ALL 8 GDAL numeric data types
        for dt_name, (dt_path, dt_rescale) in dtype_paths.items():
            cases.append((
                f"DTYPE [{dt_name:7s}] /cog/tiles/WebMercatorQuad/12/657/1582.png",
                "GET",
                f"/cog/tiles/WebMercatorQuad/12/657/1582.png?url={dt_path}&rescale={dt_rescale}&colormap_name=viridis&resampling=bilinear",
                None,
                "png",
            ))

        # /algorithms, /colorMaps, /tileMatrixSets, and /stac/*
        cases.extend([
            ("GET /algorithms", "GET", "/algorithms", None, "json_algs"),
            ("GET /algorithms/hillshade", "GET", "/algorithms/hillshade", None, "json_alg_one"),
            ("GET /algorithms/terrarium", "GET", "/algorithms/terrarium", None, "json_alg_one"),
            ("GET /algorithms/contours", "GET", "/algorithms/contours", None, "json_alg_schema"),
            ("GET /algorithms/bitonal", "GET", "/algorithms/bitonal", None, "json_alg_schema"),
            ("GET /algorithms/grayscale", "GET", "/algorithms/grayscale", None, "json_alg_schema"),
            ("GET /algorithms/std", "GET", "/algorithms/std", None, "json_alg_schema"),
            ("GET /algorithms/var", "GET", "/algorithms/var", None, "json_alg_schema"),
            ("GET /algorithms/normalizedIndex", "GET", "/algorithms/normalizedIndex", None, "json_alg_schema"),
            ("GET /colorMaps", "GET", "/colorMaps", None, "json_cmaps"),
            ("GET /colorMaps/viridis (256-entry exact LUT)", "GET", "/colorMaps/viridis", None, "json_cmap_lut"),
            ("GET /colorMaps/viridis?f=png", "GET", "/colorMaps/viridis?f=png", None, "png"),
            ("GET /colorMaps/viridis?f=png&width=128&height=16", "GET", "/colorMaps/viridis?f=png&width=128&height=16", None, "png"),
            ("GET /colorMaps/viridis?f=png&w=16&h=128&vertical", "GET", "/colorMaps/viridis?f=png&width=16&height=128&orientation=vertical", None, "png"),
            ("GET /tileMatrixSets", "GET", "/tileMatrixSets", None, "json_tms_list"),
            ("GET /tileMatrixSets/WebMercatorQuad", "GET", "/tileMatrixSets/WebMercatorQuad", None, "json_tms_one"),
            ("GET /stac/assets", "GET", f"/stac/assets?url={stac_item}", None, "json_stac_assets"),
            ("GET /stac/info?assets=red&assets=green", "GET", f"/stac/info?url={stac_item}&assets=red&assets=green", None, "json_stac_info"),
            ("GET /stac/info.geojson?assets=red", "GET", f"/stac/info.geojson?url={stac_item}&assets=red", None, "json_geojson"),
            ("GET /stac/tiles/.../12/652/1583.png (RGB 3-asset)", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000&reproject=bilinear", None, "png"),
            ("GET /stac/tiles/.../12/652/1583.png?tilesize=512", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_item}&tilesize=512&assets=red&assets=green&assets=blue&rescale=7000,20000&reproject=bilinear", None, "png"),
            ("GET /stac/tiles/.../12/652/1583.tif (STAC GeoTIFF)", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.tif?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000", None, "geotiff"),
            ("GET /stac/tiles/...?expression=(b1-b2)/(b1+b2)", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_item}&assets=red&assets=green&expression=(b1-b2)/(b1%2Bb2)&rescale=-0.5,0.5&colormap_name=rdylgn&reproject=bilinear", None, "png"),
            ("GET /stac/WebMercatorQuad/tilejson.json", "GET", f"/stac/WebMercatorQuad/tilejson.json?url={stac_item}&assets=red&assets=green&assets=blue", None, "json_tj"),
            ("GET /stac/point/-122.65,37.773 (3-asset)", "GET", f"/stac/point/-122.65,37.773?url={stac_item}&assets=red&assets=green&assets=blue", None, "json_point"),
            ("GET /stac/point?asset_as_band=true", "GET", f"/stac/point/-122.65,37.773?url={stac_item}&assets=red&assets=green&asset_as_band=true", None, "json_point"),
            ("GET /stac/asset_statistics?assets=red&assets=green", "GET", f"/stac/asset_statistics?url={stac_item}&assets=red&assets=green&max_size=256", None, "json_stac_asset_stats"),
            ("GET /stac/statistics?assets=red&assets=green", "GET", f"/stac/statistics?url={stac_item}&assets=red&assets=green&max_size=256", None, "json_stats"),
            ("GET /stac/statistics?expression=(b1-b2)/(b1+b2)", "GET", f"/stac/statistics?url={stac_item}&assets=red&assets=green&max_size=128&expression=(b1-b2)/(b1%2Bb2)", None, "json_stats"),
            ("GET /stac/statistics?algorithm=normalizedIndex", "GET", f"/stac/statistics?url={stac_item}&assets=red&assets=green&max_size=128&algorithm=normalizedIndex", None, "json_stats"),
            ("POST /cog/feature (coord_crs=EPSG:3857)", "POST", f"/cog/feature/64x64.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&coord_crs=EPSG:3857", {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-13670000.0, 4523000.0],
                        [-13636000.0, 4523000.0],
                        [-13636000.0, 4565000.0],
                        [-13670000.0, 4565000.0],
                        [-13670000.0, 4523000.0],
                    ]]
                },
                "properties": {}
            }, "png"),
            ("POST /cog/statistics (coord_crs=EPSG:3857)", "POST", f"/cog/statistics?url={sat}&max_size=256&coord_crs=EPSG:3857", {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-13670000.0, 4523000.0],
                        [-13636000.0, 4523000.0],
                        [-13636000.0, 4565000.0],
                        [-13670000.0, 4565000.0],
                        [-13670000.0, 4523000.0],
                    ]]
                },
                "properties": {}
            }, "json_post_stats"),
            ("POST /stac/statistics (Polygon)", "POST", f"/stac/statistics?url={stac_item}&assets=red&assets=green&max_size=256", poly_feature, "json_post_stats"),
            ("GET /stac/preview/256x256.png (3-asset RGB)", "GET", f"/stac/preview/256x256.png?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000", None, "png"),
            ("GET /stac/bbox/.../256x256.png (3-asset RGB)", "GET", f"/stac/bbox/-122.8,37.6,-122.5,37.9/256x256.png?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000", None, "png"),
            ("POST /stac/feature/256x256.png (Triangle)", "POST", f"/stac/feature/256x256.png?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000", tri_feature, "png"),
            ("GET /stac/map (OGC API Maps)", "GET", f"/stac/map?url={stac_item}&assets=red&assets=green&assets=blue&rescale=7000,20000&width=128&height=128", None, "png"),

            # --- Content-Bbox / Content-Crs header parity & 1-band greyscale PNG/JPEG mode ---
            ("HDR /cog/tiles WebMercatorQuad", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&rescale=0,0.35", None, "geo_headers"),
            ("HDR /cog/tiles WorldCRS84Quad", "GET", f"/cog/tiles/WorldCRS84Quad/10/325/297.png?url={sat}&bidx=1&rescale=0,0.35", None, "geo_headers"),
            ("HDR /cog/preview native CRS", "GET", f"/cog/preview/64x64.png?url={sat}&bidx=1&rescale=0,0.35", None, "geo_headers"),
            ("HDR /cog/bbox default 4326", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/64x64.png?url={sat}&bidx=1&rescale=0,0.35", None, "geo_headers"),
            ("HDR /cog/bbox dst_crs=EPSG:3857", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/64x64.png?url={sat}&dst_crs=EPSG:3857&bidx=1&rescale=0,0.35", None, "geo_headers"),
            ("HDR POST /cog/feature", "POST", f"/cog/feature/64x64.png?url={sat}&bidx=1&rescale=0,0.35", poly_feature, "geo_headers"),
            ("HDR /stac/tiles WebMercatorQuad", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_item}&assets=red&rescale=7000,20000", None, "geo_headers"),
            ("HDR /stac/preview native CRS", "GET", f"/stac/preview/64x64.png?url={stac_item}&assets=red&rescale=7000,20000", None, "geo_headers"),
            ("MODE 1-band /cog/tiles PNG -> L/LA", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat}&bidx=1&rescale=0,0.35", None, "gray_png"),
            ("MODE 1-band /cog/preview PNG -> L/LA", "GET", f"/cog/preview/64x64.png?url={sat}&bidx=1&rescale=0,0.35", None, "gray_png"),
            ("MODE 1-band /cog/preview return_mask=false -> L", "GET", f"/cog/preview/64x64.png?url={sat}&bidx=1&rescale=0,0.35&return_mask=false", None, "gray_png_l"),
            ("MODE 1-band /cog/tiles JPEG -> L", "GET", f"/cog/tiles/WebMercatorQuad/12/652/1583.jpg?url={sat}&bidx=1&rescale=0,0.35", None, "gray_jpg"),
            ("MODE 1-band /cog/preview JPEG -> L", "GET", f"/cog/preview/64x64.jpg?url={sat}&bidx=1&rescale=0,0.35", None, "gray_jpg"),
            # --- Sweep #4 parity regressions (P1, P2, P3, P4, P5b) ---
            ("STAC [2-asset .npy (3,256,256)]", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.npy?url={stac_item}&assets=red&assets=green", None, "npy"),
            ("STAC [per-asset expr tile .npy]", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.npy?url={stac_item}&assets=red|expression=b1*2", None, "npy"),
            ("STAC [per-asset expr /point]", "GET", f"/stac/point/-122.65,37.773?url={stac_item}&assets=red|expression=b1*2", None, "json_point"),
            ("POST /cog/statistics (Triangle valid_percent)", "POST", f"/cog/statistics?url={sat}&max_size=256", tri_feature, "json_post_stats"),
            # --- Sweep #1 parity regressions (A4, A6, B4, B6) ---
            ("OGC /cog/map default native CRS + aspect", "GET", f"/cog/map?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&width=128", None, "png"),
            ("OGC /cog/map bbox + width=128 aspect", "GET", f"/cog/map?url={sat}&bbox=-122.8,37.6,-122.5,37.9&bidx=1&bidx=2&bidx=3&rescale=0,0.35&width=128", None, "png"),
            ("OGC /cog/map crs=[EPSG:3857] safe CURIE", "GET", f"/cog/map?url={sat}&crs=[EPSG:3857]&bidx=1&bidx=2&bidx=3&rescale=0,0.35&width=128&height=128", None, "png"),
            ("STAC [1-band styled .tif gray+alpha]", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.tif?url={stac_item}&assets=red&rescale=7000,20000", None, "geotiff"),
            ("STAC [bbox/{w}x{h} ignores max_size]", "GET", f"/stac/bbox/-122.8,37.6,-122.5,37.9/64x64.png?url={stac_item}&assets=red&rescale=7000,20000&max_size=32", None, "png"),
            # --- Sweep #5 parity regressions (M3, M6) ---
            ("OGC /cog/map bbox-crs=EPSG:32610 native dims", "GET", f"/cog/map?url={sat}&bbox=540000,4170000,550000,4190000&bbox-crs=EPSG:32610&bidx=1&bidx=2&bidx=3&rescale=0,0.35", None, "png"),
            ("GET /cog/point?expression=b1;b2*2", "GET", f"/cog/point/-122.65,37.773?url={sat}&expression=b1;b2*2", None, "json_point"),
            # --- Oracle Completeness & Audit #102 regressions ---
            ("POST /cog/feature/64x64.png (Polygon with hole)", "POST", f"/cog/feature/64x64.png?url={sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35", hole_feature, "png"),
            ("POST /cog/statistics (Polygon with hole)", "POST", f"/cog/statistics?url={sat}&max_size=256", hole_feature, "json_post_stats"),
            ("GET /cog/bbox (2-band expr .npy)", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/64x64.npy?url={sat}&expression={quote('b1+b2;b2-b3')}", None, "npy"),
            ("GET /cog/bbox (2-band expr .tif)", "GET", f"/cog/bbox/-122.8,37.6,-122.5,37.9/64x64.tif?url={sat}&expression={quote('b1+b2;b2-b3')}", None, "geotiff"),
            ("GET /cog/tiles (float64 .npy return_mask=false)", "GET", f"/cog/tiles/WebMercatorQuad/10/163/396.npy?url={dtype_paths['float64'][0]}&return_mask=false", None, "npy"),
            ("STAC [2-asset per-asset expr .npy]", "GET", f"/stac/tiles/WebMercatorQuad/12/652/1583.npy?url={stac_item}&assets=red|expression=b1*2&assets=green|expression=b1*3", None, "npy"),
        ])

        # Filter built-in /cog and /stac cases when the caller requests a specific subset.
        if "cog" not in active_families:
            cases = [c for c in cases if not c[2].startswith("/cog/")]
        if "stac" not in active_families:
            cases = [c for c in cases if not c[2].startswith("/stac/")]
        if "mosaicjson" in active_families:
            mosaic_url = ensure_mosaicjson_fixture(sat)
            cases.extend(build_shared_mosaicjson_cases(mosaic_url, poly_feature, hs_params))
        if "zarr" in active_families:
            zarr_target = args.zarr_url or str((FIXTURES / "zarr" / "geotiff_twin.zarr").resolve())
            if not (Path(zarr_target).exists() or zarr_target.startswith(("http://", "https://", "s3://", "gs://"))):
                raise SystemExit(
                    f"Zarr fixture not found at {zarr_target}; run benches/generate_zarr_fixtures.py or pass --zarr-url"
                )
            cases.extend(build_shared_zarr_cases(zarr_target))

        nonzero_ok, nonzero_msg = require_nonzero_cases(
            len(cases), f"--families {args.families!r}" if args.families else ""
        )
        if not nonzero_ok:
            raise SystemExit(f"ERROR: {nonzero_msg}")

        print(f"\n=== Live HTTP Differential Oracle: cogzilla vs. TiTiler ({len(cases)} checks; families: {', '.join(sorted(active_families))}) ===")
        print(f"{'St':4s} | {'Endpoint':54s} | {'cogzilla':>9s} | {'TiTiler':>9s} | {'Speedup':>8s} | Parity vs TiTiler")
        print("-" * 145)

        summary = []
        failures = []
        with httpx.Client(timeout=30.0) as client:
            for label, method, path, body, kind in cases:
                if kind == "status_4xx" or kind == "status_exact" or kind.startswith(("status_exact:", "status_in:")):
                    r_cw = client.request(method, cw_base + path, json=body)
                    r_tt = client.request(method, tt_base + path, json=body)
                    ms_cw, ms_tt, speedup = 0.0, 0.0, 0.0
                    ok, parity = check_error_status(kind, r_cw.status_code, r_tt.status_code)
                elif kind == "wmts_xml_cw_only":
                    r_cw, ms_cw = time_request(client, method, cw_base + path, body, iters=5)
                    ms_tt, speedup = 0.0, 0.0
                    body_txt = r_cw.text
                    ok = r_cw.status_code == 200 and "<Capabilities" in body_txt and "<TileMatrixSet>" in body_txt
                    parity = f"cogzilla-only WMTS status={r_cw.status_code} len={len(r_cw.content)}"
                else:
                    transport_err = None
                    try:
                        r_cw, ms_cw = time_request(client, method, cw_base + path, body, iters=5)
                        r_tt, ms_tt = time_request(client, method, tt_base + path, body, iters=5)
                    except Exception as exc:
                        transport_err = f"transport error: {type(exc).__name__}: {exc}"
                        r_cw = r_tt = None
                        ms_cw, ms_tt = 0.0, 0.0
                    speedup = (ms_tt / ms_cw) if ms_cw > 0 else 0.0
                    if transport_err is not None:
                        ok = False
                        parity = transport_err
                    elif r_cw.status_code != 200 or r_tt.status_code != 200:
                        ok = False
                        parity = f"HTTP status cw={r_cw.status_code} ({r_cw.text[:80]!r}) vs tt={r_tt.status_code} ({r_tt.text[:80]!r})"
                    else:
                        ok, parity = evaluate_response(kind, path, r_cw, r_tt)

                ok = bool(ok)
                tag = "PASS" if ok else "FAIL"
                if not ok:
                    failures.append((label, parity))
                print(f"{tag:4s} | {label:54s} | {ms_cw:6.2f} ms | {ms_tt:6.2f} ms | {speedup:7.1f}x | {parity}")
                summary.append({
                    "endpoint": label,
                    "ok": ok,
                    "cogzilla_ms": float(ms_cw),
                    "titiler_ms": float(ms_tt),
                    "speedup": float(speedup),
                    "parity": str(parity),
                })

        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(serialize_summary(summary))
        passed = len(cases) - len(failures)
        print(f"\nOracle summary: {passed}/{len(cases)} passed, {len(failures)} failed")
        if failures:
            print("Failures:")
            for lbl, msg in failures:
                print(f"  - {lbl}: {msg}")
            sys.exit(1)
    finally:
        for proc in (cw_proc, tt_proc):
            proc.terminate()
        for proc in (cw_proc, tt_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
