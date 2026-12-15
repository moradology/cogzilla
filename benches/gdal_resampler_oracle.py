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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import oracle_lib as olib  # noqa: E402
import oracle_summary as osum  # noqa: E402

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
    reference_kind: str = "gdal_warp"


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
    alt_nodata_64 = (1 << 53) + 3  # 9_007_199_254_740_995 (placed at a 8x8 block hit by 64->32 nearest)
    i64 = ((1 << 53) + 5 + xx64 * 3 + yy64 * 197).astype(np.int64)
    i64[20:30, 20:30] = nodata_64
    i64[10:18, 10:18] = alt_nodata_64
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

    # 6. Int64 & UInt64 > 2^53 with NO GDAL_NODATA tag (for override & no-nodata parity checks)
    i64_no_nd = ((1 << 53) + 5 + xx64 * 3 + yy64 * 197).astype(np.int64)
    i64_no_nd[10:18, 10:18] = alt_nodata_64
    p_i64_no_nd = tmp / "i64_no_nodata.tif"
    with rasterio.open(
        p_i64_no_nd, "w", driver="GTiff", width=w64, height=h64, count=1, dtype="int64",
        crs="EPSG:4326", transform=tf64, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate",
    ) as ds:
        ds.write(i64_no_nd, 1)
    out["i64_no_nodata"] = (p_i64_no_nd, np.dtype("int64"), 0)

    u64_no_nd = i64_no_nd.astype(np.uint64)
    p_u64_no_nd = tmp / "u64_no_nodata.tif"
    with rasterio.open(
        p_u64_no_nd, "w", driver="GTiff", width=w64, height=h64, count=1, dtype="uint64",
        crs="EPSG:4326", transform=tf64, tiled=True, blockxsize=64, blockysize=64,
        compress="deflate",
    ) as ds:
        ds.write(u64_no_nd, 1)
    out["u64_no_nodata"] = (p_u64_no_nd, np.dtype("uint64"), 0)

    # 7. Signed negative Float64 fixture (verifies 1-pixel RMS(-3.0) == +3.0 matching GDAL)
    f64_neg = np.full((32, 32), -3.0, dtype=np.float64)
    f64_neg[8:16, 8:16] = -9999.0
    p_f64_neg = tmp / "f64_signed_rms.tif"
    with rasterio.open(
        p_f64_neg, "w", driver="GTiff", width=32, height=32, count=1, dtype="float64",
        crs="EPSG:4326", transform=from_bounds(*FIXTURE_BBOX, 32, 32),
        tiled=True, blockxsize=32, blockysize=32, compress="deflate", nodata=-9999.0,
    ) as ds:
        ds.write(f64_neg, 1)
    out["f64_signed_rms"] = (p_f64_neg, np.dtype("float64"), -9999.0)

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
    nodata_val: int | None,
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
        if nodata_val is not None:
            valid = dst != dtype.type(nodata_val)
        else:
            valid = np.ones((dst_h, dst_w), dtype=bool)
        return dst, valid


def analytical_4x_ref(src_path: Path, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 reference for 4x block downsampling (128x128 -> 32x32) where GDAL and
    Cogzilla use distinct kernel definitions (R-7 linear quantiles for med/q1/q3, continuous 3x3
    Gaussian for gauss), allowing sub-f32-ULP tolerances."""
    with rasterio.open(src_path) as src:
        arr = src.read(1)
        dtype = np.dtype(src.dtypes[0])
        nodata = src.nodata
        sh, sw = arr.shape
        dh, dw = sh // 4, sw // 4
        if nodata is not None:
            valid_src = arr != dtype.type(nodata)
        else:
            valid_src = np.ones_like(arr, dtype=bool)
        f64 = arr.astype(np.float64)
        out = np.zeros((dh, dw), dtype=np.float64)
        valid_out = np.zeros((dh, dw), dtype=bool)

        if mode in {"med", "q1", "q3"}:
            q = {"q1": 0.25, "med": 0.5, "q3": 0.75}[mode]
            for r in range(dh):
                for c in range(dw):
                    blk = f64[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
                    msk = valid_src[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
                    vals = blk[msk]
                    if vals.size > 0:
                        out[r, c] = float(np.quantile(vals, q, method="linear"))
                        valid_out[r, c] = True
        elif mode == "gauss":
            for r in range(dh):
                v = (r + 0.5) * 4.0 - 0.5
                cy = int(math.floor(v + 0.5))
                for c in range(dw):
                    u = (c + 0.5) * 4.0 - 0.5
                    cx = int(math.floor(u + 0.5))
                    wsum = 0.0
                    wtot = 0.0
                    acc = 0.0
                    for dy in (-1, 0, 1):
                        ry = cy + dy
                        if ry < 0 or ry >= sh:
                            continue
                        yd = ry - v
                        for dx in (-1, 0, 1):
                            rx = cx + dx
                            if rx < 0 or rx >= sw:
                                continue
                            xd = rx - u
                            w = math.exp(-(8.0 / 9.0) * (xd * xd + yd * yd))
                            wtot += w
                            if valid_src[ry, rx]:
                                acc += f64[ry, rx] * w
                                wsum += w
                    if wsum >= 0.5 * wtot and wsum > 1e-12:
                        out[r, c] = acc / wsum
                        valid_out[r, c] = True
        else:
            raise ValueError(f"unsupported analytical_4x_ref mode: {mode}")

        if np.issubdtype(dtype, np.integer):
            out = np.rint(out).astype(dtype)
        else:
            out = out.astype(dtype)
        return out, valid_out


def compare_4x_mode_against_footprint(
    src_path: Path,
    cw_data: np.ndarray,
    cw_valid: np.ndarray,
    cw_dtype: np.dtype,
    expected_dtype: np.dtype,
) -> tuple[bool, str]:
    """Verify 4x mode downsampling selects an exact maximum-frequency value from each 4x4 block.

    Tie-breaking among equal frequencies can pick any value in the modal set, whereas an f32
    downcast rounds wide values off the source grid and fails membership immediately with 0 tol.
    """
    if cw_dtype != expected_dtype:
        return False, f"dtype mismatch: cw={cw_dtype} expected={expected_dtype}"
    with rasterio.open(src_path) as src:
        arr = src.read(1)
        dtype = np.dtype(src.dtypes[0])
        nodata = src.nodata
        sh, sw = arr.shape
        dh, dw = sh // 4, sw // 4
        if cw_data.shape != (dh, dw):
            return False, f"shape mismatch: cw={cw_data.shape} expected={(dh, dw)}"
        valid_src = (arr != dtype.type(nodata)) if nodata is not None else np.ones_like(arr, dtype=bool)
        ref_valid = np.zeros((dh, dw), dtype=bool)
        modal_sets: list[list[set]] = [[set() for _ in range(dw)] for _ in range(dh)]
        for r in range(dh):
            for c in range(dw):
                blk = arr[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
                msk = valid_src[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
                vals = blk[msk]
                if vals.size > 0:
                    ref_valid[r, c] = True
                    uniq, counts = np.unique(vals, return_counts=True)
                    max_c = int(counts.max())
                    modal_sets[r][c] = set(uniq[counts == max_c].tolist())

    mask_pct = float(np.mean(cw_valid == ref_valid)) * 100.0
    both = cw_valid & ref_valid
    interior = erode_mask(both, 1)
    eval_mask = interior if interior.sum() >= 16 else both
    if not eval_mask.any():
        return False, f"no pixels to evaluate (mask_agree={mask_pct:.2f}%)"

    mismatches = 0
    evaluated = 0
    for r, c in np.argwhere(eval_mask):
        evaluated += 1
        if cw_data[r, c].item() not in modal_sets[int(r)][int(c)]:
            mismatches += 1
    ok = mask_pct >= 98.0 and mismatches == 0
    return ok, f"dtype={cw_dtype} mask={mask_pct:.2f}% modal_mismatches={mismatches}/{evaluated}"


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
    analytical_ref: bool = False,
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
        # Valid f64_wide pixels are >= 1e9 - 0.125; GDAL Lanczos nodata bleed drops by ~5e3..1e4.
        eval_mask = eval_mask & (ref_data > 1e9 - 1000.0)

    if not eval_mask.any():
        return False, f"no pixels to evaluate (mask_agree={mask_pct:.2f}%)"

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
        # Integer dtypes: f32 downcast would error by 4..8+ on 1e8..2e8 (f32 ULP=8 for i32, 16 for u32).
        # Every tolerance below is strictly smaller than f32 rounding error (ULP/2 = 4.0).
        if mode in {"nearest", "min", "max", "sum", "rms"}:
            tol_p99, tol_max = (0.0, 0.0) if not is_tile else (2.0, 3.5)
        elif analytical_ref and mode in {"med", "q1", "q3", "gauss"}:
            # Exact f64 R-7 quantile / 3x3 Gaussian reference: only ±1 tie-rounding possible.
            tol_p99, tol_max = 1.0, 1.0
        else:
            tol_p99, tol_max = 2.0, 3.5
    else:
        # Float64 > 1e9 (f32 ULP == 64.0!). Signal spans ~0.8.
        if mode == "nearest":
            tol_p99, tol_max = (1e-9, 1e-9) if not is_tile else (0.01, 0.05)
        elif analytical_ref and mode in {"med", "q1", "q3", "gauss"}:
            tol_p99, tol_max = 1e-6, 1e-6
        elif mode in {"bilinear", "average", "min", "max"}:
            tol_p99, tol_max = 0.02, 0.08
        elif mode in {"med", "q1", "q3"}:
            # R-7 linear quantile vs GDAL nearest-rank on sub-pixel / warped footprints
            tol_p99, tol_max = 0.06, 0.15
        elif mode in {"cubic", "cubic_spline", "lanczos", "gauss", "rms"}:
            tol_p99, tol_max = 0.06, 0.15
        elif mode == "mode":
            tol_p99, tol_max = 0.15, 0.5
        elif mode == "sum":
            if is_tile:
                # Under EPSG:4326 -> EPSG:3857 tile upsampling, GDAL and Cogzilla both scale by
                # fractional source-pixel coverage (~0.098 * 1e9 = ~9.8e7, vs ~1e9 for bilinear),
                # with a tiny (<0.3%) WebMercator Jacobian area-factor difference. Verify tight
                # relative agreement against GDAL sum (anti-downgrade vs bilinear checked in caller).
                ref_vals = np.abs(ref_data[eval_mask].astype(np.float64))
                rel = diff / np.maximum(ref_vals, 1.0)
                rel_p99 = float(np.percentile(rel, 99))
                rel_max = float(rel.max())
                ok = mask_pct >= 98.0 and rel_p99 <= 2.5e-3 and rel_max <= 3.0e-3
                return (
                    ok,
                    f"dtype={cw_dtype} mask={mask_pct:.2f}% rel_p99={rel_p99:.5f} rel_max={rel_max:.5f} MAE={mae:.2f}",
                )
            tol_p99, tol_max = 0.25, 1.0
        else:
            tol_p99, tol_max = 0.06, 0.15

    min_mask = 96.0 if mode in {"cubic", "cubic_spline", "lanczos", "gauss"} else 98.0
    # Also enforce nodata-hole recall so a fake all-valid mask cannot pass when holes are small (<2%).
    ref_holes = ~ref_valid
    hole_recall = (
        float(np.mean(~cw_valid[ref_holes])) * 100.0 if int(ref_holes.sum()) >= 4 else 100.0
    )
    # Separable convolution kernels in GDAL dilate a 4x4 nodata hole by 1 px on the border (25 px)
    # whereas Cogzilla normalizes valid weights on the border (16 interior px -> 64.0% recall).
    # A fake all-valid mask scores 0.0%, so 55% still rejects broken masking while allowing the
    # 1-px GDAL boundary convention.
    min_hole_recall = (
        55.0 if mode in {"bilinear", "cubic", "cubic_spline", "lanczos", "gauss"} else 85.0
    )
    ok = (
        mask_pct >= min_mask
        and hole_recall >= min_hole_recall
        and p99_err <= tol_p99
        and max_err <= tol_max
    )
    return (
        ok,
        f"dtype={cw_dtype} mask={mask_pct:.2f}% hole_recall={hole_recall:.1f}% MAE={mae:.5f} p99={p99_err:.5f} max={max_err:.5f}",
    )


def run_oracle(cogzilla_bin: Path, json_out: Path | None) -> int:
    results: list[CheckResult] = []

    def rec(
        name: str,
        ok: bool,
        detail: str,
        url: str,
        *,
        reference_kind: str = "gdal_warp",
    ) -> None:
        results.append(
            CheckResult(
                name=name,
                passed=ok,
                detail=detail,
                url=url,
                reference_kind=reference_kind,
            )
        )
        status = "PASS" if ok else "FAIL"
        print(f"{status} | {name:<68} | [{reference_kind}] {detail}", flush=True)

    with tempfile.TemporaryDirectory(prefix="cogzilla_gdal_resampler_1740_") as tmp_str:
        tmp = Path(tmp_str)
        fixtures = build_fixtures(tmp)
        fixture_digest = osum.compute_fixture_digest(p for p, _, _ in fixtures.values())

        port = free_port()
        base = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["COGZILLA_GPU_POLICY"] = "never"
        proc = subprocess.Popen(
            [str(cogzilla_bin), "--bind", f"127.0.0.1:{port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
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
                        if mode == "mode":
                            ref_kind = "analytical_footprint_mode"
                            ok, detail = compare_4x_mode_against_footprint(fx_path, cw_data, cw_valid, cw_dt, fx_dtype)
                        elif mode in {"med", "q1", "q3"}:
                            ref_kind = "analytical_r7_quantile"
                            ref_data, ref_valid = analytical_4x_ref(fx_path, mode)
                            ok, detail = compare_against_gdal(
                                cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode, analytical_ref=True
                            )
                        elif mode == "gauss":
                            ref_kind = "analytical_gaussian_3x3"
                            ref_data, ref_valid = analytical_4x_ref(fx_path, mode)
                            ok, detail = compare_against_gdal(
                                cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode, analytical_ref=True
                            )
                        else:
                            ref_kind = "gdal_warp"
                            ref_data, ref_valid = gdal_reproject_ref(fx_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                            ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode)
                        rec(
                            f"DOWNSAMPLE 4x {fx_name} {mode} ({ref_kind}) .npy",
                            ok,
                            detail,
                            url,
                            reference_kind=ref_kind,
                        )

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
                    if mode == "mode":
                        ref_kind = "analytical_footprint_mode"
                        ok, detail = compare_4x_mode_against_footprint(step_path, cw_data, cw_valid, cw_dt, step_dtype)
                    elif mode in {"med", "q1", "q3"}:
                        ref_kind = "analytical_r7_quantile"
                        ref_data, ref_valid = analytical_4x_ref(step_path, mode)
                        ok, detail = compare_against_gdal(
                            cw_data, cw_valid, cw_dt, ref_data, ref_valid, step_dtype, mode, analytical_ref=True
                        )
                    elif mode == "gauss":
                        ref_kind = "analytical_gaussian_3x3"
                        ref_data, ref_valid = analytical_4x_ref(step_path, mode)
                        ok, detail = compare_against_gdal(
                            cw_data, cw_valid, cw_dt, ref_data, ref_valid, step_dtype, mode, analytical_ref=True
                        )
                    else:
                        ref_kind = "gdal_warp"
                        ref_data, ref_valid = gdal_reproject_ref(step_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                        ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, step_dtype, mode)
                    rec(
                        f"STEPPED 4x f64 {mode} ({ref_kind}) .npy",
                        ok,
                        detail,
                        url,
                        reference_kind=ref_kind,
                    )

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
                            reference_kind="anti_downgrade",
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
                    no_bleed = True if mode == "sum" else (float(cw_data[cw_valid].min()) > 9.9e8 if cw_valid.any() else False)
                    rec(
                        f"UPSAMPLE-SHIFT f64_wide {mode} (gdal_warp) .npy",
                        ok and no_bleed,
                        f"no_bleed={no_bleed} {detail}",
                        url,
                        reference_kind="gdal_warp",
                    )

                # ── 4. WebMercator tile (EPSG:4326 -> EPSG:3857) on f64_wide across all 15 modes ──
                tile = mercantile.Tile(x=164, y=396, z=10)
                tb = mercantile.xy_bounds(tile)
                tile_bounds = (tb.left, tb.bottom, tb.right, tb.top)
                tile_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for mode in ALL_15_MODES:
                    url = f"/cog/tiles/WebMercatorQuad/{tile.z}/{tile.x}/{tile.y}.npy?url={q(f64_path)}&resampling={mode}&reproject={mode}"
                    label = (
                        f"TILE-3857 f64_wide {mode} (vs GDAL cubic_spline proxy) .npy"
                        if mode == "gauss"
                        else f"TILE-3857 f64_wide {mode} .npy"
                    )
                    r = client.get(base + url)
                    if r.status_code != 200:
                        rec(label, False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                        continue
                    cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                    tile_outputs[mode] = (cw_data, cw_valid)
                    ref_data, ref_valid = gdal_reproject_ref(f64_path, tile_bounds, "EPSG:3857", 256, 256, mode)
                    ok, detail = compare_against_gdal(
                        cw_data, cw_valid, cw_dt, ref_data, ref_valid, f64_dtype, mode, is_tile=True
                    )
                    tile_ref_kind = "gdal_cubic_spline_proxy" if mode == "gauss" else "gdal_warp"
                    rec(label, ok, detail, url, reference_kind=tile_ref_kind)

                if "sum" in tile_outputs and "bilinear" in tile_outputs:
                    sum_d, sum_v = tile_outputs["sum"]
                    bil_d, bil_v = tile_outputs["bilinear"]
                    both = sum_v & bil_v
                    med_delta = float(np.median(np.abs(sum_d[both] - bil_d[both]))) if both.any() else 0.0
                    ok = med_delta > 5e8
                    rec(
                        "ANTI-DOWNGRADE TILE-3857 f64_wide sum != bilinear",
                        ok,
                        f"median_delta_vs_bilinear={med_delta:.1f}",
                        "resampling=sum",
                        reference_kind="anti_downgrade",
                    )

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
                        if mode == "mode":
                            tif_ref_kind = "analytical_footprint_mode"
                            ok, detail = compare_4x_mode_against_footprint(fx_path, cw_data, cw_valid, cw_dt, fx_dtype)
                        else:
                            tif_ref_kind = "gdal_warp"
                            ref_data, ref_valid = gdal_reproject_ref(fx_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, mode)
                            ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, mode)
                        nd_ok = cw_nd is not None and float(cw_nd) == float(fx_nodata)
                        rec(
                            f"GEOTIFF return_mask=false {fx_name} {mode} .tif",
                            ok and nd_ok,
                            f"nodata={cw_nd} (exp {fx_nodata}) {detail}",
                            url,
                            reference_kind=tif_ref_kind,
                        )

                # ── 6. Exact Int64 / UInt64 > 2^53 nearest (.npy and .tif) ──
                # Cover: (a) matching >2^53 nodata, (b) overriding with a DIFFERENT >2^53 nodata,
                # and (c) files with NO GDAL_NODATA tag (with and without an override).
                alt_nodata_64 = (1 << 53) + 3  # value present at pixel (0, 0) in i64/u64 fixtures
                for fx_name in ("i64_exact", "u64_exact"):
                    fx_path, fx_dtype, fx_nodata = fixtures[fx_name]
                    for case_label, nd_param in (
                        ("match_nodata", int(fx_nodata)),
                        ("override_nodata", alt_nodata_64),
                    ):
                        for ext in ("npy", "tif"):
                            url = f"/cog/bbox/{bbox_str}/32x32.{ext}?url={q(fx_path)}&resampling=nearest&return_mask=false&nodata={nd_param}"
                            label = f"EXACT-64B {fx_name} {case_label} nearest .{ext}"
                            r = client.get(base + url)
                            if r.status_code != 200:
                                rec(label, False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                                continue
                            if ext == "npy":
                                cw_data, _, cw_dt = decode_cw_npy(r.content)
                            else:
                                cw_data, _, cw_dt, _ = decode_cw_tif(r.content)
                            cw_valid = cw_data != fx_dtype.type(nd_param)
                            ref_data, ref_valid = analytical_nearest_64bit(fx_path, FIXTURE_BBOX, 32, 32, nd_param)
                            # Require non-empty hole so override assertions are never vacuous!
                            has_holes = int((~ref_valid).sum()) >= 4 and int((~cw_valid).sum()) >= 4
                            fill_ok = has_holes and bool((cw_data[~ref_valid] == fx_dtype.type(nd_param)).all())
                            ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, "nearest")
                            rec(
                                label,
                                ok and fill_ok,
                                f"holes={int((~cw_valid).sum())} fill_ok={fill_ok} {detail}",
                                url,
                                reference_kind="analytical_nearest_64bit",
                            )

                for fx_name in ("i64_no_nodata", "u64_no_nodata"):
                    fx_path, fx_dtype, _ = fixtures[fx_name]
                    for case_label, nd_param in (
                        ("no_nodata", None),
                        ("override_nodata", alt_nodata_64),
                    ):
                        nd_qs = f"&nodata={nd_param}" if nd_param is not None else ""
                        for ext in ("npy", "tif"):
                            url = f"/cog/bbox/{bbox_str}/32x32.{ext}?url={q(fx_path)}&resampling=nearest&return_mask=false{nd_qs}"
                            label = f"EXACT-64B {fx_name} {case_label} nearest .{ext}"
                            r = client.get(base + url)
                            if r.status_code != 200:
                                rec(label, False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                                continue
                            if ext == "npy":
                                cw_data, _, cw_dt = decode_cw_npy(r.content)
                            else:
                                cw_data, _, cw_dt, _ = decode_cw_tif(r.content)
                            cw_valid = (
                                (cw_data != fx_dtype.type(nd_param))
                                if nd_param is not None
                                else np.ones_like(cw_data, dtype=bool)
                            )
                            ref_data, ref_valid = analytical_nearest_64bit(fx_path, FIXTURE_BBOX, 32, 32, nd_param)
                            if nd_param is not None:
                                fill_ok = (
                                    int((~ref_valid).sum()) >= 4
                                    and int((~cw_valid).sum()) >= 4
                                    and bool((cw_data[~ref_valid] == fx_dtype.type(nd_param)).all())
                                )
                            else:
                                fill_ok = True
                            ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, fx_dtype, "nearest")
                            rec(
                                label,
                                ok and fill_ok,
                                f"holes={int((~cw_valid).sum())} fill_ok={fill_ok} {detail}",
                                url,
                                reference_kind="analytical_nearest_64bit",
                            )

                # ── 7. Single-pixel RMS(-3.0) == +3.0 (matching GDAL, catches signed 1-pixel shortcut) ──
                neg_path, neg_dt, _ = fixtures["f64_signed_rms"]
                url = f"/cog/bbox/{bbox_str}/32x32.npy?url={q(neg_path)}&resampling=rms"
                r = client.get(base + url)
                if r.status_code != 200:
                    rec("SIGNED-RMS f64_signed_rms 1:1 rms .npy", False, f"HTTP {r.status_code}: {r.text[:80]}", url)
                else:
                    cw_data, cw_valid, cw_dt = decode_cw_npy(r.content)
                    ref_data, ref_valid = gdal_reproject_ref(neg_path, FIXTURE_BBOX, "EPSG:4326", 32, 32, "rms")
                    ok, detail = compare_against_gdal(cw_data, cw_valid, cw_dt, ref_data, ref_valid, neg_dt, "rms")
                    pos_ok = bool(cw_valid.any() and (cw_data[cw_valid] > 0.0).all())
                    rec("SIGNED-RMS f64_signed_rms 1:1 rms .npy", ok and pos_ok, f"all_pos={pos_ok} {detail}", url)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    ref_counts: dict[str, int] = {}
    for r in results:
        ref_counts[r.reference_kind] = ref_counts.get(r.reference_kind, 0) + 1
    summary = osum.OracleSummary(
        oracle="gdal_resampler_oracle",
        reference_version=f"gdal={rasterio.__gdal_version__},rasterio={rasterio.__version__}",
        backend="cpu",
        cases_executed=len(results),
        cases_skipped=0,
        mismatches=failed,
        fixture_digest=fixture_digest,
        reference_kinds=ref_counts,
    )
    try:
        osum.validate_oracle_summary(summary, allow_mismatches=True)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"\nSummary (GDAL 15-Resampler Wide-Dtype Oracle): {passed}/{len(results)} passed, {failed} failed", flush=True)

    if json_out is not None:
        osum.write_oracle_summary(
            json_out,
            summary,
            extra={
                "gdal_version": rasterio.__gdal_version__,
                "rasterio_version": rasterio.__version__,
                "passed": passed,
                "failed": failed,
                "total": len(results),
                "results": [asdict(r) for r in results],
            },
            allow_mismatches=True,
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
