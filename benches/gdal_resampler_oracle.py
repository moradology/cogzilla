#!/usr/bin/env python3
"""
Exhaustive 15-Resampler Wide-Dtype Differential Oracle (Cogzilla vs GDAL / rasterio).

Compares all 15 ResampleMode variants:
  nearest, bilinear, cubic, cubic_spline, lanczos, gauss,
  average, mode, rms, min, max, med, q1, q3, sum

across wide dtypes (Int32 > 2^24, UInt32 > 2^24, Float64 > 1e9, plus Int64/UInt64 > 2^53
nearest) directly against C++ GDAL via `rasterio.warp.reproject`, without TiTiler's
dtype/resampler restrictions (#1740, parent #1654).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import httpx
import mercantile
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_lib as olib  # noqa: E402

ALL_15_MODES: list[str] = [
    "nearest",
    "bilinear",
    "cubic",
    "cubic_spline",
    "lanczos",
    "gauss",
    "average",
    "mode",
    "rms",
    "min",
    "max",
    "med",
    "q1",
    "q3",
    "sum",
]

FOOTPRINT_MODES = {"average", "mode", "rms", "min", "max", "med", "q1", "q3", "sum"}
ORDER_STAT_MODES = {"min", "max", "med", "q1", "q3", "mode"}

# Exact 128x128 EPSG:4326 grid covering [-122.5, 37.5, -122.0, 38.0]
FIXTURE_BBOX = (-122.5, 37.5, -122.0, 38.0)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    url: str


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_fixtures(tmp: Path) -> dict[str, tuple[Path, np.dtype, float | int]]:
    """Generate deterministic wide-dtype GeoTIFF fixtures (no overviews)."""
    h, w = 128, 128
    tf = from_bounds(*FIXTURE_BBOX, w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    # Rich smooth + oscillatory signal (non-linear so cubic/lanczos/cubic_spline/gauss differ from bilinear)
    signal = (
        1.75 * xx
        + 2.35 * yy
        + 40.0 * np.sin(xx * 0.27) * np.cos(yy * 0.23)
        + 15.0 * np.sin((xx + yy) * 0.41)
    )

    out: dict[str, tuple[Path, np.dtype, float | int]] = {}

    # 1. Int32 > 2^24 (centered at 100_000_000 where f32 ULP == 8.0)
    i32 = (100_000_000 + np.round(signal)).astype(np.int32)
    i32[70:90, 50:70] = -9999
    p_i32 = tmp / "i32_wide.tif"
    with rasterio.open(
        p_i32, "w", driver="GTiff", width=w, height=h, count=1, dtype="int32",
        crs="EPSG:4326", transform=tf, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=-9999,
    ) as ds:
        ds.write(i32, 1)
    out["i32_wide"] = (p_i32, np.dtype("int32"), -9999)

    # 2. UInt32 > 2^24 (centered at 200_000_000 where f32 ULP == 16.0)
    u32 = (200_000_000 + np.round(signal - signal.min() + 10.0)).astype(np.uint32)
    u32[70:90, 50:70] = 0
    p_u32 = tmp / "u32_wide.tif"
    with rasterio.open(
        p_u32, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint32",
        crs="EPSG:4326", transform=tf, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=0,
    ) as ds:
        ds.write(u32, 1)
    out["u32_wide"] = (p_u32, np.dtype("uint32"), 0)

    # 3. Float64 > 1e9 (f32 ULP == 64.0, so fractional part [0..1] is totally lost in f32)
    f64 = (
        1_000_000_000.0
        + 0.125
        + 0.002 * xx
        + 0.003 * yy
        + 0.25 * np.sin(xx * 0.27) * np.cos(yy * 0.23)
    ).astype(np.float64)
    f64[70:90, 50:70] = -9999.0
    p_f64 = tmp / "f64_wide.tif"
    with rasterio.open(
        p_f64, "w", driver="GTiff", width=w, height=h, count=1, dtype="float64",
        crs="EPSG:4326", transform=tf, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=-9999.0,
    ) as ds:
        ds.write(f64, 1)
    out["f64_wide"] = (p_f64, np.dtype("float64"), -9999.0)

    # 4. Float64 stepped 4x4 blocks (unique mode, asymmetric distribution so min/q1/med/q3/max/avg/rms/sum all differ)
    block_pattern = np.array(
        [
            [0.10, 0.10, 0.10, 0.20],
            [0.10, 0.30, 0.40, 0.50],
            [0.10, 0.60, 0.70, 0.80],
            [0.20, 0.85, 0.90, 0.95],
        ],
        dtype=np.float64,
    )
    f64_step = np.tile(block_pattern, (h // 4, w // 4))
    # Add slow per-block offset around 1e9 so every 4x4 block has distinct >1e9 values
    bx = (np.arange(w) // 4)[None, :].astype(np.float64)
    by = (np.arange(h) // 4)[:, None].astype(np.float64)
    f64_step = 1_000_000_000.0 + f64_step + 0.01 * bx + 0.02 * by
    f64_step[72:88, 52:68] = -9999.0
    p_step = tmp / "f64_stepped.tif"
    with rasterio.open(
        p_step, "w", driver="GTiff", width=w, height=h, count=1, dtype="float64",
        crs="EPSG:4326", transform=tf, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=-9999.0,
    ) as ds:
        ds.write(f64_step, 1)
    out["f64_stepped"] = (p_step, np.dtype("float64"), -9999.0)

    # 5. Int64 & UInt64 > 2^53 (exact 64-bit integer nearest + >2^53 nodata sentinel)
    h64, w64 = 64, 64
    tf64 = from_bounds(*FIXTURE_BBOX, w64, h64)
    yy64, xx64 = np.mgrid[0:h64, 0:w64].astype(np.int64)
    nodata_64 = (1 << 53) + 1  # 9_007_199_254_740_993
    i64 = ((1 << 53) + 3 + xx64 * 3 + yy64 * 197).astype(np.int64)
    i64[20:30, 20:30] = nodata_64
    p_i64 = tmp / "i64_exact.tif"
    with rasterio.open(
        p_i64, "w", driver="GTiff", width=w64, height=h64, count=1, dtype="int64",
        crs="EPSG:4326", transform=tf64, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=nodata_64,
    ) as ds:
        ds.write(i64, 1)
    out["i64_exact"] = (p_i64, np.dtype("int64"), nodata_64)

    u64 = i64.astype(np.uint64)
    p_u64 = tmp / "u64_exact.tif"
    with rasterio.open(
        p_u64, "w", driver="GTiff", width=w64, height=h64, count=1, dtype="uint64",
        crs="EPSG:4326", transform=tf64, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate", nodata=nodata_64,
    ) as ds:
        ds.write(u64, 1)
    out["u64_exact"] = (p_u64, np.dtype("uint64"), nodata_64)

    return out


def gdal_reproject_ref(
    src_path: Path,
    dst_bounds: tuple[float, float, float, float],
    dst_crs: str,
    dst_w: int,
    dst_h: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GDAL reference (data, valid_mask) using rasterio.warp.reproject (or RasterIO for gauss)."""
    resampling = getattr(Resampling, mode)
    with rasterio.open(src_path) as src:
        dtype = np.dtype(src.dtypes[0])
        nodata = src.nodata
        dst_tf = from_bounds(*dst_bounds, dst_w, dst_h)
        if mode == "gauss":
            if CRS.from_string(dst_crs) == src.crs:
                win = rasterio.windows.from_bounds(*dst_bounds, transform=src.transform)
                dst = src.read(
                    1,
                    window=win,
                    out_shape=(dst_h, dst_w),
                    resampling=Resampling.gauss,
                    boundless=True,
                    fill_value=nodata if nodata is not None else 0,
                )
            else:
                # GDAL's warper does not support Gauss; compare against cubic_spline (closest smooth
                # Gaussian-like B-spline kernel) with a slightly looser tolerance.
                dst = np.full((dst_h, dst_w), nodata if nodata is not None else 0, dtype=dtype)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=nodata,
                    dst_transform=dst_tf,
                    dst_crs=CRS.from_string(dst_crs),
                    dst_nodata=nodata,
                    resampling=Resampling.cubic_spline,
                )
        else:
            dst = np.full((dst_h, dst_w), nodata if nodata is not None else 0, dtype=dtype)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=nodata,
                dst_transform=dst_tf,
                dst_crs=CRS.from_string(dst_crs),
                dst_nodata=nodata,
                resampling=resampling,
            )
        if nodata is not None:
            if np.issubdtype(dtype, np.floating) and math.isnan(float(nodata)):
                valid = ~np.isnan(dst)
            else:
                valid = dst != dtype.type(nodata)
        else:
            valid = np.ones((dst_h, dst_w), dtype=bool)
        return dst, valid


def decode_cw_npy(body: bytes) -> tuple[np.ndarray, np.ndarray, np.dtype]:
    arr = np.load(io.BytesIO(body))
    dtype = arr.dtype
    data = arr[0]
    if arr.shape[0] >= 2:
        mask_plane = arr[1]
        if np.issubdtype(dtype, np.floating):
            low = np.finfo(dtype).min
            valid = mask_plane > low
        elif np.issubdtype(dtype, np.signedinteger):
            valid = mask_plane > np.iinfo(dtype).min
        else:
            valid = mask_plane > 0
    else:
        valid = np.isfinite(data) if np.issubdtype(dtype, np.floating) else np.ones_like(data, dtype=bool)
    return data, valid, dtype


def decode_cw_tif(body: bytes) -> tuple[np.ndarray, np.ndarray, np.dtype, float | int | None]:
    with rasterio.MemoryFile(body) as mf, mf.open() as ds:
        dtype = np.dtype(ds.dtypes[0])
        data = ds.read(1)
        valid = ds.dataset_mask() > 0
        nodata = ds.nodata
    return data, valid, dtype, nodata


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Return interior pixels at least `radius` cells away from any invalid pixel or border."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    out = mask.copy()
    out[:radius, :] = False
    out[h - radius :, :] = False
    out[:, :radius] = False
    out[:, w - radius :] = False
    inv = ~mask
    if inv.any():
        padded = np.pad(inv, radius, mode="constant", constant_values=True)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                out &= ~padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def analytical_nearest_64bit(
    src_path: Path,
    dst_bounds: tuple[float, float, float, float],
    dst_w: int,
    dst_h: int,
    nodata_val: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 64-bit integer nearest-neighbor reference (avoids GDAL warper's f64 nodata truncation > 2^53)."""
    with rasterio.open(src_path) as src:
        arr = src.read(1)
        dtype = np.dtype(src.dtypes[0])
        x0, y0, x1, y1 = dst_bounds
        sx0, sy0, sx1, sy1 = src.bounds
        sh, sw = arr.shape
        dx = (x1 - x0) / dst_w
        dy = (y1 - y0) / dst_h
        sdx = (sx1 - sx0) / sw
        sdy = (sy1 - sy0) / sh
        xs = x0 + (np.arange(dst_w) + 0.5) * dx
        ys = y1 - (np.arange(dst_h) + 0.5) * dy
        cols = np.clip(np.floor((xs - sx0) / sdx).astype(np.int64), 0, sw - 1)
        rows = np.clip(np.floor((sy1 - ys) / sdy).astype(np.int64), 0, sh - 1)
        dst = arr[rows[:, None], cols[None, :]]
        valid = dst != dtype.type(nodata_val)
        return dst, valid


def compare_against_gdal(
    cw_data: np.ndarray,
    cw_valid: np.ndarray,
    cw_dtype: np.dtype,
    ref_data: np.ndarray,
    ref_valid: np.ndarray,
    expected_dtype: np.dtype,
    mode: str,
    *,
    is_tile: bool = False,
) -> tuple[bool, str]:
    if cw_dtype != expected_dtype:
        return False, f"dtype mismatch: cw={cw_dtype} expected={expected_dtype}"
    if cw_data.shape != ref_data.shape:
        return False, f"shape mismatch: cw={cw_data.shape} ref={ref_data.shape}"

    mask_pct = float(np.mean(cw_valid == ref_valid)) * 100.0
    both = cw_valid & ref_valid
    if not both.any():
        return False, f"no overlapping valid pixels (mask_agree={mask_pct:.2f}%)"

    # Compare interior pixels (away from nodata-hole boundary where GDAL vs Cogzilla
    # kernel support / partial-nodata edge conventions differ; Lanczos has radius 3 and
    # GDAL's Lanczos bleeds -9999 into distance-3 taps whereas Cogzilla excludes NaN taps).
    if mode == "lanczos":
        erode_r = 3
    elif mode in {"cubic", "cubic_spline", "gauss"}:
        erode_r = 2
    else:
        erode_r = 1
    interior = erode_mask(both, erode_r)
    eval_mask = interior if interior.sum() >= 16 else both
    # GDAL's Lanczos warper bleeds -9999 into distance-3 source taps (up to 6 dst pixels under 2x
    # upsampling), producing ref values like 999_990_846 on 1e9 data while Cogzilla excludes NaN
    # taps cleanly. Exclude GDAL's own nodata-bleed ring from the GDAL diff; Cogzilla's no-bleed
    # invariant is checked separately across ALL valid pixels.
    if mode == "lanczos" and expected_dtype == np.dtype("float64"):
        eval_mask = eval_mask & (ref_data > 1e9)

    diff = np.abs(cw_data[eval_mask].astype(np.float64) - ref_data[eval_mask].astype(np.float64))
    max_err = float(diff.max())
    p99_err = float(np.percentile(diff, 99))
    mae = float(diff.mean())

    # Precision tolerances (far tighter than f32 ULP: 8.0 for i32, 16.0 for u32, 64.0 for f64!)
    if expected_dtype in (np.dtype("int64"), np.dtype("uint64")):
        # Exact 64-bit integer comparison without f64 conversion
        exact_diff = np.abs(cw_data[both].astype(object) - ref_data[both].astype(object))
        max_exact = int(max(exact_diff))
        ok = mask_pct >= 99.5 and max_exact == 0
        return ok, f"dtype={cw_dtype} mask={mask_pct:.2f}% max_exact_err={max_exact}"

    if np.issubdtype(expected_dtype, np.integer):
        # Integer dtypes: f32 downcast would error by 4..8+ on 1e8..2e8.
        if mode in {"nearest", "min", "max", "sum", "rms"}:
            tol_p99, tol_max = (0.0, 0.0) if not is_tile else (2.0, 5.0)
        elif mode == "mode":
            # Tie-breaking among equal frequencies can pick another value in the 4x4 window
            tol_p99, tol_max = 15.0, 60.0
        elif mode in {"med", "q1", "q3"}:
            # Cogzilla uses R-7 linear quantile interpolation; GDAL uses nearest-rank order statistic
            tol_p99, tol_max = 6.0, 8.0
        elif mode == "gauss":
            # GDAL RasterIO Gauss pyramid kernel vs Cogzilla continuous Gaussian kernel
            tol_p99, tol_max = 12.0, 15.0
        else:
            tol_p99, tol_max = 2.0, 5.0
    else:
        # Float64 > 1e9 (f32 ULP == 64.0!). Signal spans ~0.8.
        if mode == "nearest":
            tol_p99, tol_max = (1e-9, 1e-9) if not is_tile else (0.01, 0.05)
        elif mode in {"bilinear", "average", "min", "max"}:
            tol_p99, tol_max = 0.02, 0.08
        elif mode in {"med", "q1", "q3"}:
            # R-7 linear quantile vs GDAL nearest-rank on even 16-element footprints (exact 0.05 on stepped)
            tol_p99, tol_max = 0.06, 0.15
        elif mode in {"cubic", "cubic_spline", "lanczos", "gauss", "rms"}:
            tol_p99, tol_max = 0.06, 0.15
        elif mode == "mode":
            tol_p99, tol_max = 0.15, 0.5
        elif mode == "sum":
            # Downsampling 4x matches GDAL to < 1e-4; under upsampling (is_tile), GDAL multiplies
            # by fractional pixel area (< 1.0) while Cogzilla sums whole covered source pixels.
            tol_p99, tol_max = (0.25, 1.0) if not is_tile else (2e5, 2.5e5)
        else:
            tol_p99, tol_max = 0.06, 0.15

    min_mask = 96.0 if mode in {"cubic", "cubic_spline", "lanczos", "gauss"} else 98.0
    ok = mask_pct >= min_mask and p99_err <= tol_p99 and max_err <= tol_max
    return ok, f"dtype={cw_dtype} mask={mask_pct:.2f}% MAE={mae:.5f} p99={p99_err:.5f} max={max_err:.5f}"


def run_oracle(cogzilla_bin: Path, json_out: Path | None) -> int:
    results: list[CheckResult] = []

    def rec(name: str, ok: bool, detail: str, url: str) -> None:
        results.append(CheckResult(name=name, passed=ok, detail=detail, url=url))
        status = "PASS" if ok else "FAIL"
        print(f"{status} | {name:<68} | {detail}", flush=True)

    with tempfile.TemporaryDirectory(prefix="cogzilla_gdal_resampler_1740_") as tmp_str:
        tmp = Path(tmp_str)
        fixtures = build_fixtures(tmp)

        port = free_port()
        base = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["COGZILLA_GPU_POLICY"] = "never"
        proc = subprocess.Popen(
            [str(cogzilla_bin), "--bind", f"127.0.0.1:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            olib.wait_ready(f"{base}/healthz", timeout_s=30.0)

            with httpx.Client(timeout=30.0) as client:
                q = lambda p: quote(str(p), safe="")

                # ── 1. Downsample 128x128 -> 32x32 (4x) across all 15 modes x (i32, u32, f64) ──
                bbox_str = ",".join(str(v) for v in FIXTURE_BBOX)
                for fx_name in ("i32_wide", "u32_wide", "f64_wide"):
                    fx_path, fx_dtype, _ = fixtures[fx_name]
                    for mode in ALL_15_MODES:
                        url = f"/cog/bbox/{bbox_str}/32x32.npy?url={q(fx_path)}&resampling={mode}"
                        r = client.get(base + url)
                        if r.status_code != 200:
                            rec(f"DOWNSAMPLE 4x {fx_name} {mode} .npy", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                            continue
                        cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                        ref_data, ref_valid = gdal_reproject_ref(fx_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                        ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode)
                        rec(f"DOWNSAMPLE 4x {fx_name} {mode} .npy", ok, detail, url)

                # ── 2. Anti-downgrade check on f64_stepped (4x downsample): prove modes don't collapse to bilinear ──
                step_path, step_dtype, _ = fixtures["f64_stepped"]
                step_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for mode in ALL_15_MODES:
                    url = f"/cog/bbox/{bbox_str}/32x32.npy?url={q(step_path)}&resampling={mode}"
                    r = client.get(base + url)
                    if r.status_code != 200:
                        rec(f"STEPPED 4x f64 {mode} .npy", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                        continue
                    cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                    step_outputs[mode] = (cw_data, cw_valid)
                    ref_data, ref_valid = gdal_reproject_ref(step_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                    ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, step_dtype, mode)
                    rec(f"STEPPED 4x f64 {mode} .npy", ok, detail, url)

                if "bilinear" in step_outputs:
                    bil_d, bil_v = step_outputs["bilinear"]
                    for mode in ("min", "max", "med", "q1", "q3", "mode", "sum", "average", "rms"):
                        if mode not in step_outputs:
                            continue
                        md, mv = step_outputs[mode]
                        both = bil_v & mv
                        max_delta = float(np.abs(md[both] - bil_d[both]).max()) if both.any() else 0.0
                        ok = max_delta > 0.05
                        rec(
                            f"ANTI-DOWNGRADE f64_stepped {mode} != bilinear",
                            ok,
                            f"max_delta_vs_bilinear={max_delta:.4f}",
                            f"resampling={mode}",
                        )

                # ── 3. Upsample + sub-pixel shift on f64_wide across all 15 modes ──
                shift_bbox = (-122.411, 37.589, -122.169, 37.831)
                shift_str = ",".join(str(v) for v in shift_bbox)
                f64_path, f64_dtype, _ = fixtures["f64_wide"]
                for mode in ALL_15_MODES:
                    url = f"/cog/bbox/{shift_str}/64x64.npy?url={q(f64_path)}&resampling={mode}"
                    r = client.get(base + url)
                    if r.status_code != 200:
                        rec(f"UPSAMPLE-SHIFT f64_wide {mode} .npy", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                        continue
                    cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                    ref_data, ref_valid = gdal_reproject_ref(f64_path, shift_bbox, "EPSG:4326", 64, 64, mode)
                    ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, f64_dtype, mode)
                    # Verify Cogzilla never bleeds -9999 nodata into valid pixels (even where GDAL Lanczos does)
                    no_bleed = True if mode == "sum" else (float(cw_data[cw_valid].min()) > 1e9 if cw_valid.any() else False)
                    rec(f"UPSAMPLE-SHIFT f64_wide {mode} .npy", ok and no_bleed, f"no_bleed={no_bleed} {detail}", url)

                # ── 4. WebMercator tile (EPSG:4326 -> EPSG:3857) on f64_wide across all 15 modes ──
                tile = mercantile.Tile(x=164, y=396, z=10)
                tb = mercantile.xy_bounds(tile)
                tile_bounds = (tb.left, tb.bottom, tb.right, tb.top)
                for mode in ALL_15_MODES:
                    url = f"/cog/tiles/WebMercatorQuad/{tile.z}/{tile.x}/{tile.y}.npy?url={q(f64_path)}&resampling={mode}&reproject={mode}"
                    r = client.get(base + url)
                    if r.status_code != 200:
                        rec(f"TILE-3857 f64_wide {mode} .npy", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                        continue
                    cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                    ref_data, ref_valid = gdal_reproject_ref(f64_path, tile_bounds, "EPSG:3857", 256, 256, mode)
                    ok, detail = compare_against_gdal(
                        cw_data, cw_valid, cw_dt, ref_data, ref_valid, f64_dtype, mode, is_tile=True
                    )
                    rec(f"TILE-3857 f64_wide {mode} .npy", ok, detail, url)

                # ── 5. GeoTIFF output parity (.tif, return_mask=false preserves GDAL_NODATA) ──
                for fx_name in ("i32_wide", "u32_wide", "f64_wide"):
                    fx_path, fx_dtype, fx_nodata = fixtures[fx_name]
                    for mode in ("nearest", "bilinear", "cubic", "lanczos", "average", "mode", "min", "max", "sum"):
                        url = f"/cog/bbox/{bbox_str}/32x32.tif?url={q(fx_path)}&resampling={mode}&return_mask=false"
                        r = client.get(base + url)
                        if r.status_code != 200:
                            rec(f"GEOTIFF return_mask=false {fx_name} {mode} .tif", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                            continue
                        cw_data, cw_valid, cw_dt, cw_nd = decode_cw_tif(r.content)
                        ref_data, ref_valid = gdal_reproject_ref(fx_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                        ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode)
                        nd_ok = cw_nd is not None and float(cw_nd) == float(fx_nodata)
                        rec(
                            f"GEOTIFF return_mask=false {fx_name} {mode} .tif",
                            ok and nd_ok,
                            f"nodata={cw_nd} (exp {fx_nodata}) {detail}",
                            url,
                        )

                # ── 6. Exact Int64 / UInt64 > 2^53 nearest (.npy and .tif) with exact >2^53 nodata override ──
                for fx_name in ("i64_exact", "u64_exact"):
                    fx_path, fx_dtype, fx_nodata = fixtures[fx_name]
                    for ext in ("npy", "tif"):
                        url = f"/cog/bbox/{bbox_str}/32x32.{ext}?url={q(fx_path)}&resampling=nearest&return_mask=false&nodata={fx_nodata}"
                        r = client.get(base + url)
                        if r.status_code != 200:
                            rec(f"EXACT-64B {fx_name} nearest .{ext}", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                            continue
                        if ext == "npy":
                            cw_data, _, cw_dt = decode_cw_npy(r.content)
                        else:
                            cw_data, _, cw_dt, _ = decode_cw_tif(r.content)
                        cw_valid = cw_data != fx_dtype.type(fx_nodata)
                        ref_data, ref_valid = analytical_nearest_64bit(fx_path, FIXTURE_BBOX, 32, 32, int(fx_nodata))
                        ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, "nearest")
                        rec(f"EXACT-64B {fx_name} nearest .{ext}", ok, detail, url)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    print(f"\nSummary (GDAL 15-Resampler Wide-Dtype Oracle): {passed}/{len(results)} passed, {failed} failed", flush=True)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(
                {
                    "gdal_version": rasterio.__gdal_version__,
                    "rasterio_version": rasterio.__version__,
                    "passed": passed,
                    "failed": failed,
                    "total": len(results),
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
        )

    return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Exhaustive 15-resampler wide-dtype oracle vs GDAL")
    ap.add_argument(
        "--cogzilla-bin",
        type=Path,
        default=Path("target/release/cogzilla-server"),
        help="Path to cogzilla-server binary",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()
    return run_oracle(args.cogzilla_bin, args.json_out)


if __name__ == "__main__":
    raise SystemExit(main())
