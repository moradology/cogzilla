#!/usr/bin/env python3
"""Shared differential-oracle comparison library for cogzilla (#505).

Provides one set of response-comparison and server-readiness primitives used across
`titiler_diff_oracle.py`, `pgstac_diff_oracle.py`, `zarr_parity_oracle.py`, and
`parity_gauntlet.py`, so parity verdicts and tolerances are defined once and shared
across all route families (`/cog`, `/stac`, `/mosaicjson`, `/searches`, `/zarr`).
"""

from __future__ import annotations

import io
import json
import math
import os
import socket
import time
import urllib.error
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import quote

Diff = tuple[bool, str]

DEFAULT_VOLATILE_KEYS: frozenset[str] = frozenset({"lastused", "usecount"})


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral socket on `host` and return an available TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def pick_distinct_ports(
    n: int = 2,
    host: str = "127.0.0.1",
    *,
    overrides: Sequence[int | None] | None = None,
) -> tuple[int, ...]:
    """Return `n` distinct TCP ports, honoring non-None `overrides` and picking free ports for the rest.

    Raises `ValueError` if two explicit overrides collide or if any override is outside 1..65535.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    ov_list: list[int | None] = list(overrides) if overrides is not None else [None] * n
    if len(ov_list) != n:
        raise ValueError(f"Expected {n} port overrides, got {len(ov_list)}")
    used: set[int] = set()
    for p in ov_list:
        if p is not None:
            if not (1 <= p <= 65535):
                raise ValueError(f"Port override out of range (1..65535): {p}")
            if p in used:
                raise ValueError(f"Duplicate explicit port override: {p}")
            used.add(p)
    result: list[int] = []
    for p in ov_list:
        if p is not None:
            result.append(p)
            continue
        for _ in range(64):
            cand = pick_free_port(host)
            if cand not in used:
                used.add(cand)
                result.append(cand)
                break
        else:
            raise RuntimeError(f"Could not find {n} distinct free ports on {host}")
    return tuple(result)


def parse_prometheus_metric(metrics_text: str, metric_name: str) -> float | None:
    """Extract a scalar Prometheus metric value by exact name (ignoring comments and label suffixes)."""
    for line in metrics_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].split("{", 1)[0]
        if key == metric_name:
            try:
                val = float(parts[1])
            except ValueError:
                return None
            return val if math.isfinite(val) else None
    return None


def verify_gpu_dispatches(gpu_base: str, *, client: Any = None, min_dispatches: int = 1) -> Diff:
    """Query `/metrics` on `gpu_base` and require `cogzilla_gpu_dispatches_total >= min_dispatches`."""
    url = f"{gpu_base.rstrip('/')}/metrics"
    try:
        if client is None:
            status, body_bytes, _ = http_request(url, timeout=5.0)
            text = body_bytes.decode("utf-8", errors="replace")
        else:
            r = client.get(url, timeout=5.0)
            status = r.status_code
            text = r.text
    except Exception as exc:  # noqa: BLE001
        return False, f"failed to query GPU /metrics at {url}: {exc}"
    if status != 200:
        return False, f"GPU /metrics returned HTTP {status}"
    val = parse_prometheus_metric(text, "cogzilla_gpu_dispatches_total")
    if val is None:
        return False, "GPU /metrics missing cogzilla_gpu_dispatches_total (GPU backend did not initialize)"
    if val < min_dispatches:
        return (
            False,
            f"GPU server executed {int(val)} GPU dispatches (expected >= {min_dispatches}; silent CPU fallback?)",
        )
    return True, f"GPU server executed {int(val)} GPU dispatches"


def dsn_from_env(environ: Mapping[str, str] | None = None) -> str:
    """Build a PostgreSQL DSN from `DATABASE_URL` or `PG*` / `PGSTAC_PORT` environment variables."""
    env = os.environ if environ is None else environ
    if env.get("DATABASE_URL"):
        return env["DATABASE_URL"]
    # User and password are escaped so a "/" or "@" in either does not break the URL.
    user = quote(env.get("PGUSER", "username"), safe="")
    password = quote(env.get("PGPASSWORD", "password"), safe="")
    host = env.get("PGHOST", "127.0.0.1")
    port = env.get("PGPORT", env.get("PGSTAC_PORT", "5439"))
    db = env.get("PGDATABASE", "postgis")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def parse_zooms(spec: str) -> list[int]:
    """Parse a comma-separated zoom spec with inclusive ranges (e.g. `'5-7,10'`)."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    """Convert WGS84 `(lon, lat)` to WebMercatorQuad `(x, y)` tile indices at zoom `z`."""
    if z < 0:
        raise ValueError(f"zoom must be non-negative, got {z}")
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 1 << z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def sample_tiles(
    bbox: Sequence[float],
    z: int,
    n: int,
    rng: Any,
    *,
    inset: float = 0.15,
) -> list[Any]:
    """Sample up to `n` WebMercator tiles at zoom `z` inside `bbox` (shrunk by `inset` on each side)."""
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 coordinates [w, s, e, n], got {len(bbox)}")
    if not (0.0 <= inset < 0.5):
        raise ValueError(f"inset must be in [0.0, 0.5), got {inset}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    import mercantile

    w, s, e, nn = bbox
    dx, dy = (e - w) * inset, (nn - s) * inset
    tiles = list(mercantile.tiles(w + dx, s + dy, e - dx, nn - dy, [z]))
    rng.shuffle(tiles)
    return tiles[:n]


def http_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    *,
    timeout: float = 30.0,
    headers: Mapping[str, str] | None = None,
    raise_for_status: bool = False,
) -> tuple[int, bytes, dict[str, str]]:
    """Send an HTTP request via stdlib `urllib.request`; return `(status, body_bytes, headers)`."""
    req_headers: dict[str, str] = dict(headers) if headers is not None else {}
    if body is not None and not any(k.lower() == "content-type" for k in req_headers):
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        if raise_for_status:
            raise
        return e.code, e.read(), dict(e.headers.items())


def wait_ready(
    url: str,
    timeout_s: float = 15.0,
    *,
    poll_s: float = 0.1,
    req_timeout_s: float = 1.0,
    client: Any = None,
    proc: Any = None,
) -> None:
    """Poll `url` until it returns HTTP 200 or `timeout_s` elapses.

    When `proc` (a `subprocess.Popen`-like handle) is provided, exits immediately with
    `RuntimeError` if the child process terminates before becoming ready.
    """
    if client is None:
        import httpx

        getter = httpx.get
    else:
        getter = client.get

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"Server process exited prematurely with code {proc.returncode} while waiting for {url}"
            )
        ready = False
        try:
            r = getter(url, timeout=req_timeout_s)
            ready = r.status_code == 200
        except Exception:
            pass
        if ready:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"Server process exited prematurely with code {proc.returncode} while waiting for {url}"
                )
            return
        time.sleep(poll_s)
    raise RuntimeError(f"Server at {url} did not become ready in {timeout_s}s")


def time_request(client: Any, method: str, url: str, json_body: Any = None, iters: int = 5):
    """Run one warm-up request plus `iters` timed requests; return `(last_response, median_ms)`."""
    r = client.request(method, url, json=json_body)
    if r.status_code != 200:
        return r, 0.0
    samples: list[float] = []
    last = r
    for _ in range(iters):
        t0 = time.perf_counter()
        last = client.request(method, url, json=json_body)
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return last, samples[len(samples) // 2]


class ImageMetrics(NamedTuple):
    """Structured RGBA comparison metrics between two decoded raster images."""

    shape: tuple[int, ...]
    mask_pct: float
    valid_pct_a: float
    valid_pct_b: float
    has_overlap: bool
    mae: float
    psnr: float
    amae: float
    apsnr: float


def measure_images(a: bytes, b: bytes) -> tuple[ImageMetrics | None, str | None]:
    """Decode two encoded raster images (PNG/JPEG/WebP) as RGBA and compute mask, MAE, and PSNR metrics."""
    import numpy as np
    from PIL import Image

    try:
        im_a = np.array(Image.open(io.BytesIO(a)).convert("RGBA"), dtype=np.float32)
        im_b = np.array(Image.open(io.BytesIO(b)).convert("RGBA"), dtype=np.float32)
    except Exception as e:  # noqa: BLE001 - an undecodable image is a failed check
        return None, f"undecodable image: {e}"
    if im_a.shape != im_b.shape:
        return None, f"SHAPE DIFF cw={im_a.shape} vs tt={im_b.shape}"
    ma = im_a[:, :, 3] > 0
    mb = im_b[:, :, 3] > 0
    mask_pct = float(np.mean(ma == mb)) * 100.0
    valid_pct_a = float(np.mean(ma)) * 100.0
    valid_pct_b = float(np.mean(mb)) * 100.0
    both = ma & mb
    has_overlap = bool(np.any(both))
    if has_overlap:
        diff = im_a[:, :, :3][both] - im_b[:, :, :3][both]
        mae = float(np.mean(np.abs(diff)))
        mse = float(np.mean(diff * diff))
        psnr = 99.0 if mse < 1e-9 else 20.0 * math.log10(255.0 / math.sqrt(mse))
        adiff = im_a[:, :, 3][both] - im_b[:, :, 3][both]
        amae = float(np.mean(np.abs(adiff)))
        amse = float(np.mean(adiff * adiff))
        apsnr = 99.0 if amse < 1e-9 else 20.0 * math.log10(255.0 / math.sqrt(amse))
    else:
        mae, psnr, amae, apsnr = 0.0, 99.0, 0.0, 99.0
    return (
        ImageMetrics(
            shape=tuple(int(d) for d in im_a.shape),
            mask_pct=mask_pct,
            valid_pct_a=valid_pct_a,
            valid_pct_b=valid_pct_b,
            has_overlap=has_overlap,
            mae=mae,
            psnr=psnr,
            amae=amae,
            apsnr=apsnr,
        ),
        None,
    )


def compare_images(
    a: bytes,
    b: bytes,
    *,
    min_mask_pct: float = 99.0,
    min_psnr: float = 25.0,
) -> Diff:
    """Compare two encoded raster images (PNG/JPEG/WebP) by shape, alpha mask agreement, MAE, and PSNR."""
    m, err = measure_images(a, b)
    if err is not None or m is None:
        return False, err or "undecodable image"
    if not m.has_overlap and (m.valid_pct_a > 0.0 or m.valid_pct_b > 0.0):
        return (
            False,
            f"shape={m.shape[:2]} mask={m.mask_pct:.2f}% NO OVERLAP (valid a={m.valid_pct_a:.2f}% b={m.valid_pct_b:.2f}%)",
        )
    ok = bool(m.mask_pct >= min_mask_pct and m.psnr >= min_psnr and m.apsnr >= min_psnr)
    alpha_note = f" aMAE={m.amae:.2f} aPSNR={m.apsnr:.1f}dB" if m.amae > 0.0 else ""
    return ok, f"shape={m.shape[:2]} mask={m.mask_pct:.2f}% MAE={m.mae:.2f} PSNR={m.psnr:.1f}dB{alpha_note}"


def write_cog(
    path: Path | str,
    data: Any,
    crs: Any,
    *,
    transform: Any = None,
    bounds: tuple[float, float, float, float] | None = None,
    dtype: str | None = None,
    compress: str | None = "DEFLATE",
    predictor: int | None = None,
    blocksize: int = 256,
    interleave: str = "PIXEL",
    nodata: Any = None,
    overviews: Sequence[int] | None = None,
    bigtiff: bool | str | None = None,
    sparse_ok: bool = False,
    scales: tuple[float, ...] | None = None,
    offsets: tuple[float, ...] | None = None,
    photometric: str | None = None,
    overwrite: bool = True,
    always_copy: bool = False,
    tag_overviews: bool = False,
) -> Path:
    """Write a tiled GeoTIFF / COG fixture via rasterio with optional overviews and IFD layout copy."""
    if (transform is None) == (bounds is None):
        raise ValueError("Provide exactly one of `transform` or `bounds`")
    if data.ndim == 2:
        data = data[None, :, :]
    elif data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {data.shape}")

    out_path = Path(path)
    if not overwrite and out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import rasterio
    import rasterio.shutil as rio_shutil
    from rasterio.enums import Resampling as RioResampling
    from rasterio.transform import from_bounds

    count, height, width = data.shape
    if transform is None and bounds is not None:
        transform = from_bounds(*bounds, width, height)

    comp = compress.upper() if compress else "NONE"
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": dtype or str(data.dtype),
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": blocksize,
        "blockysize": blocksize,
        "interleave": interleave,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    if comp != "NONE":
        profile["compress"] = comp
        if predictor is not None and predictor > 1:
            profile["predictor"] = predictor
    if photometric:
        profile["photometric"] = photometric
    if bigtiff is True:
        profile["BIGTIFF"] = "YES"
    elif isinstance(bigtiff, str):
        profile["BIGTIFF"] = bigtiff
    if sparse_ok:
        profile["SPARSE_OK"] = "TRUE"

    tmp_path = out_path.with_suffix(".tmp.tif")
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(data)
        if scales is not None:
            dst.scales = scales
        if offsets is not None:
            dst.offsets = offsets
        if overviews:
            dst.build_overviews(list(overviews), RioResampling.average)
            if tag_overviews:
                dst.update_tags(ns="rio_overview", resampling="average")

    if overviews or always_copy:
        copy_opts: dict[str, Any] = {
            "driver": "GTiff",
            "tiled": True,
            "blockxsize": blocksize,
            "blockysize": blocksize,
            "interleave": interleave,
            "copy_src_overviews": True,
        }
        if comp != "NONE":
            copy_opts["compress"] = comp
            if predictor is not None and predictor > 1:
                copy_opts["predictor"] = predictor
        if photometric:
            copy_opts["photometric"] = photometric
        if bigtiff is True:
            copy_opts["BIGTIFF"] = "YES"
        elif isinstance(bigtiff, str):
            copy_opts["BIGTIFF"] = bigtiff
        if sparse_ok:
            copy_opts["SPARSE_OK"] = "TRUE"
        if out_path.exists():
            out_path.unlink()
        rio_shutil.copy(tmp_path, out_path, **copy_opts)
        tmp_path.unlink()
    else:
        tmp_path.replace(out_path)
    return out_path


def ensure_dtype_fixtures(out_dir: Path | str) -> dict[str, tuple[str, str]]:
    """Generate 1024x1024 DEFLATE COG fixtures for ALL 8 standard GDAL numeric dtypes.

    Existing files are preserved (`overwrite=False`), so callers can safely invoke this
    before reading `dtypes/dtype_*.tif` without depending on another script having run first.
    """
    import numpy as np
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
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
    paths: dict[str, tuple[str, str]] = {}
    for dtype_name, arr, pred, rescale in specs:
        p = out_path / f"dtype_{dtype_name}.tif"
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


def _compare_data_bands(
    data_a: Any,
    data_b: Any,
    ma: Any,
    mb: Any,
    *,
    shape_label: tuple[int, ...],
    tops: bool = True,
    smooth: bool = False,
    rtol: float = 0.01,
    atol: float = 1e-9,
    min_mask_pct: float = 99.0,
    min_same_pct: float = 95.0,
    smooth_max_pct: float = 5.0,
) -> Diff:
    """Compare data bands on valid pixels (`ma & mb`), keeping integer dtypes native.

    Default tolerances (`rtol=0.01`, `min_same_pct=95.0`, `min_mask_pct=99.0`) accommodate
    sub-pixel footprint-edge and overview-selection differences against GDAL while rejecting
    broad numeric drift. Callers checking exact/native outputs may pass stricter values
    (e.g. `rtol=1e-5`, `min_same_pct=100.0`, `min_mask_pct=100.0`).
    With `smooth`, integer bands pass when their mean absolute difference is at most
    `smooth_max_pct` percent (default 5.0%) of the reference mean.
    """
    import numpy as np

    mask = float((ma == mb).mean()) * 100.0
    both = ma & mb
    if not both.any():
        return bool(mask >= min_mask_pct and tops), f"{data_a.dtype} {shape_label}, mask {mask:.2f}%"
    if data_a.shape[0] == 0:
        return False, f"{data_a.dtype} {shape_label}, no data bands to compare"
    if data_a.dtype.kind == "f":
        va, vb = data_a[:, both].astype(np.float64), data_b[:, both].astype(np.float64)
        # Band by band, pixel by pixel: opposite-sign errors cannot cancel out across bands
        # or within a band, and non-finite (NaN / +inf / -inf) masks must match first.
        worst_same = 100.0
        worst_off = 0.0
        for i in range(va.shape[0]):
            ba, bb = va[i], vb[i]
            fin_a, fin_b = np.isfinite(ba), np.isfinite(bb)
            if not (
                np.array_equal(fin_a, fin_b)
                and np.array_equal(np.isnan(ba), np.isnan(bb))
                and np.array_equal(np.isposinf(ba), np.isposinf(bb))
                and np.array_equal(np.isneginf(ba), np.isneginf(bb))
            ):
                return (
                    False,
                    f"{data_a.dtype} {shape_label}, mask {mask:.2f}%, band {i} non-finite mismatch",
                )
            fa, fb = ba[fin_a], bb[fin_b]
            if fa.size == 0:
                continue
            # Halve before subtracting so FLT_MAX / DBL_MAX sentinels never overflow.
            hfa, hfb = fa / 2.0, fb / 2.0
            abs_half_diff = np.abs(hfa - hfb)
            if smooth:
                denom = float(np.mean(np.abs(hfb))) + max(atol / 2.0, 1e-12)
                off = float(np.mean(abs_half_diff)) / denom * 100.0
                if off > worst_off:
                    worst_off = off
            else:
                tol_half = (atol / 2.0) + rtol * np.maximum(np.abs(hfa), np.abs(hfb))
                band_same = float(np.mean(abs_half_diff <= tol_half)) * 100.0
                if band_same < worst_same:
                    worst_same = band_same
        if smooth:
            return (
                bool(mask >= min_mask_pct and tops and worst_off <= smooth_max_pct),
                f"{data_a.dtype} {shape_label}, mask {mask:.2f}%, paired-pixel MAE {worst_off:.2f}% in the worst band",
            )
        return (
            bool(mask >= min_mask_pct and tops and worst_same >= min_same_pct),
            f"{data_a.dtype} {shape_label}, mask {mask:.2f}%, {worst_same:.1f}% of pixels within tol in the worst band",
        )
    # Compare integer and other non-float dtypes natively without float64 conversion,
    # preserving exact int64/uint64 bit precision above 2**53.
    va, vb = data_a[:, both], data_b[:, both]
    # Band by band: one wrong band is not hidden by the others.
    same = min(float((va[i] == vb[i]).mean()) * 100.0 for i in range(va.shape[0]))
    if smooth:
        def _band_rel_diff(x: Any, y: Any) -> float:
            hi = np.maximum(x, y)
            lo = np.minimum(x, y)
            with np.errstate(over="ignore", under="ignore"):
                if x.dtype.kind == "i":
                    abs_diff = (hi.astype(np.uint64) - lo.astype(np.uint64)).astype(np.float64)
                else:
                    abs_diff = (hi - lo).astype(np.float64)
            denom = float(np.abs(y.astype(np.float64)).mean()) + 1e-9
            return float(abs_diff.mean()) / denom

        off = max(_band_rel_diff(va[i], vb[i]) for i in range(va.shape[0])) * 100.0
        return (
            bool(mask >= min_mask_pct and tops and off <= smooth_max_pct),
            f"{data_a.dtype} {shape_label}, mask {mask:.2f}%, values {off:.1f}% apart in the worst band",
        )
    return (
        bool(mask >= min_mask_pct and tops and same >= min_same_pct),
        f"{data_a.dtype} {shape_label}, mask {mask:.2f}%, {same:.1f}% of values equal in the worst band",
    )


def _unmasked_valid(arr: Any) -> Any:
    """Valid pixels of a mask-less raster array: any non-zero band, and every band finite."""
    import numpy as np

    valid = (arr != 0).any(axis=0)
    if arr.dtype.kind == "f":
        valid &= np.isfinite(arr).all(axis=0)
    return valid


def _off_edge(disagree: Any, both_invalid: Any) -> int:
    """Count `disagree` pixels with no 8-neighbour in `both_invalid`."""
    import numpy as np

    near = np.zeros_like(both_invalid)
    padded = np.pad(both_invalid, 1)
    h, w = both_invalid.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            near |= padded[dy : dy + h, dx : dx + w]
    return int((disagree & ~near).sum())


def _alpha_folded(g: Any) -> tuple[Any, Any] | None:
    """Split a trailing alpha band GDAL does not honour as a mask into (data bands, validity).

    GDAL uses an `alpha` band as the dataset mask only on Byte and UInt16 rasters; on other
    dtypes `dataset_mask()` reports every pixel valid and the alpha is just another band.
    TiTiler writes such bands; cogzilla writes an internal mask IFD instead (#1404).
    """
    import numpy as np

    if len(g.colorinterp) < 2 or g.colorinterp[-1] != "alpha" or g.data.dtype in (np.uint8, np.uint16):
        return None
    low = np.finfo(g.data.dtype).min if g.data.dtype.kind == "f" else np.iinfo(g.data.dtype).min
    return g.data[:-1], g.data[-1] > low


def compare_arrays(
    a_bytes: bytes,
    b_bytes: bytes,
    *,
    smooth: bool = False,
    masked: bool = True,
    rtol: float = 0.01,
    atol: float = 1e-9,
    min_mask_pct: float = 99.0,
    min_same_pct: float = 95.0,
    smooth_max_pct: float = 5.0,
) -> Diff:
    """Compare two `.npy` raster arrays: dtype, shape, mask band agreement, and numeric tolerance.

    When `masked=False` (`return_mask=false`), a pixel counts as valid where any band of the
    reference array is non-zero. Integer dtypes (including `int64`/`uint64`) are compared
    natively without casting to `float64`.
    """
    import numpy as np

    try:
        a, b = np.load(io.BytesIO(a_bytes)), np.load(io.BytesIO(b_bytes))
    except Exception as e:  # noqa: BLE001 - an unreadable array is a failed check
        return False, f"unreadable array: {e}"
    if a.dtype != b.dtype or a.shape != b.shape:
        return False, f"{a.dtype} {a.shape} vs {b.dtype} {b.shape}"
    if not masked:
        # Without a mask band each side marks "no data" with its own fill: TiTiler (GDAL's warp
        # init) writes 0, cogzilla writes NaN on float arrays. Judge each side by its own fill
        # so a NaN-filled edge pixel is not compared as a value (titiler-divergences.md).
        ma, mb = _unmasked_valid(a), _unmasked_valid(b)
        # The fills may disagree only along the footprint edge (pixel-centre vs GDAL rounding):
        # a pixel valid on one side only must touch a pixel that is invalid on both.
        stray = _off_edge(ma ^ mb, ~ma & ~mb)
        if stray:
            return False, f"{a.dtype} {a.shape}, {stray} pixels valid on one side only away from the footprint edge"
        top = np.iinfo(a.dtype).max if a.dtype.kind in "ui" else 1
        a = np.concatenate([a, np.where(ma, a.dtype.type(top), a.dtype.type(0))[None]])
        b = np.concatenate([b, np.where(mb, b.dtype.type(top), b.dtype.type(0))[None]])
    else:
        # Signed int and float `.npy` mask bands use dtype min for masked and dtype max for valid
        # (unsigned ints use 0 for masked and 255 / 65535 for valid).
        low = np.finfo(a.dtype).min if a.dtype.kind == "f" else np.iinfo(a.dtype).min
        ma, mb = a[-1] > low, b[-1] > low
    tops = bool(set(np.unique(a[-1][ma]).tolist()) == set(np.unique(b[-1][mb]).tolist()))
    return _compare_data_bands(
        a[:-1],
        b[:-1],
        ma,
        mb,
        shape_label=a.shape,
        tops=tops,
        smooth=smooth,
        rtol=rtol,
        atol=atol,
        min_mask_pct=min_mask_pct,
        min_same_pct=min_same_pct,
        smooth_max_pct=smooth_max_pct,
    )


def compare_npy(
    a_bytes: bytes,
    b_bytes: bytes,
    *,
    check_values: bool = True,
    smooth: bool = False,
    masked: bool = True,
    rtol: float = 0.01,
    atol: float = 1e-9,
    min_mask_pct: float = 99.0,
    min_same_pct: float = 95.0,
    smooth_max_pct: float = 5.0,
) -> Diff:
    """Compare two `.npy` payloads (full pixel/mask check by default, or shape-only when `check_values=False`)."""
    if check_values:
        return compare_arrays(
            a_bytes,
            b_bytes,
            smooth=smooth,
            masked=masked,
            rtol=rtol,
            atol=atol,
            min_mask_pct=min_mask_pct,
            min_same_pct=min_same_pct,
            smooth_max_pct=smooth_max_pct,
        )
    import numpy as np

    try:
        a_cw = np.load(io.BytesIO(a_bytes))
        a_tt = np.load(io.BytesIO(b_bytes))
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable array: {e}"
    if a_cw.shape != a_tt.shape:
        return False, f"shape cw={a_cw.shape} vs tt={a_tt.shape}"
    return True, f"cw={a_cw.shape}:{a_cw.dtype} tt={a_tt.shape}:{a_tt.dtype}"


class DecodedGeoTiff(NamedTuple):
    """Decoded GeoTIFF bands, GDAL validity masks, color interpretation, and metadata summary."""

    data: Any
    dataset_mask: Any
    band_masks: Any
    colorinterp: tuple[str, ...]
    said: str


def decode_geotiff(body: bytes) -> DecodedGeoTiff:
    """Decode a GeoTIFF into native data bands, GDAL validity masks, colorinterp, and summary."""
    from rasterio.io import MemoryFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with MemoryFile(body) as memory, memory.open() as ds:
            ci = tuple(c.name for c in ds.colorinterp)
            said = (
                f"{ds.dtypes[0]} x{ds.count} {list(ci)} "
                f"epsg {ds.crs.to_epsg() if ds.crs else None} {[round(v, 3 if abs(v) > 1000 else 6) for v in ds.bounds]}"
            )
            return DecodedGeoTiff(
                data=ds.read(),
                dataset_mask=ds.dataset_mask(),
                band_masks=ds.read_masks(),
                colorinterp=ci,
                said=said,
            )


def geotiff_array(body: bytes) -> tuple[bytes, str]:
    """Decode a GeoTIFF into a `.npy` buffer and a summary of its dtype, bands, colorinterp, EPSG, and bounds."""
    import numpy as np

    decoded = decode_geotiff(body)
    out = io.BytesIO()
    np.save(out, decoded.data)
    return out.getvalue(), decoded.said


def read_with_validity_band(ds: Any) -> Any:
    """Read a GeoTIFF's bands with its validity as a trailing band, however it is stored.

    A trailing `alpha` band is returned as is (TiTiler, and cogzilla's uint8/uint16 outputs).
    A per-dataset GDAL mask without an alpha band (cogzilla's internal mask IFD on signed,
    wide and float outputs, #1404) is appended as a band of 0 (invalid) and a positive value in
    the data type (255, or 127 for int8), so checks that read validity from the last band as
    `> 0` see both servers the same way.
    """
    import numpy as np

    data = ds.read()
    if ds.colorinterp and ds.colorinterp[-1].name == "alpha":
        return data
    flags = {f.name for f in ds.mask_flag_enums[0]}
    if "per_dataset" not in flags or "alpha" in flags:
        return data
    valid = ds.dataset_mask() > 0
    on = min(255, int(np.iinfo(data.dtype).max)) if np.issubdtype(data.dtype, np.integer) else 255
    return np.concatenate([data, np.where(valid, on, 0).astype(data.dtype)[None]])


def compare_geotiffs(
    a_bytes: bytes,
    b_bytes: bytes,
    *,
    compare_pixels: bool = True,
    smooth: bool = False,
    masked: bool = True,
    bounds_rel_tol: float = 1e-3,
    rtol: float = 0.01,
    atol: float = 1e-9,
    min_mask_pct: float = 99.0,
    min_same_pct: float = 95.0,
    smooth_max_pct: float = 5.0,
) -> Diff:
    """Compare two GeoTIFFs.

    When `compare_pixels=True` (default), verifies exact metadata summary (dtype, band count,
    colorinterp, EPSG, rounded bounds), GDAL validity masks (`dataset_mask()` and `read_masks()`),
    and native pixel agreement.
    When `compare_pixels=False`, verifies dimensions, EPSG, and bounds within `bounds_rel_tol`.
    """
    if compare_pixels:
        import numpy as np

        try:
            ga, gb = decode_geotiff(a_bytes), decode_geotiff(b_bytes)
        except Exception as e:  # noqa: BLE001 - an unreadable GeoTIFF is a failed check
            return False, f"unreadable GeoTIFF: {e}"
        fa, fb = _alpha_folded(ga), _alpha_folded(gb)
        if (fa is None) != (fb is None):
            # One side carries validity as a dtype alpha band GDAL ignores, the other as a
            # GDAL mask: compare data bands, georeferencing and the two validity masks.
            da, va = fa if fa is not None else (ga.data, ga.dataset_mask > 0)
            db, vb = fb if fb is not None else (gb.data, gb.dataset_mask > 0)
            where_a, where_b = ga.said.split("epsg", 1)[-1], gb.said.split("epsg", 1)[-1]
            if da.dtype != db.dtype or da.shape != db.shape or where_a != where_b:
                return False, f"{ga.said} vs {gb.said}"
            # Per band as well: a folded alpha applies to every data band; the GDAL side's
            # read_masks() may differ by band (nodata per band) even when dataset_mask() is full.
            bands_a = np.broadcast_to(va, da.shape) if fa is not None else (ga.band_masks[: da.shape[0]] > 0)
            bands_b = np.broadcast_to(vb, db.shape) if fb is not None else (gb.band_masks[: db.shape[0]] > 0)
            for i in range(da.shape[0]):
                band_pct = float(np.mean(bands_a[i] == bands_b[i])) * 100.0
                if band_pct < min_mask_pct:
                    return False, f"GeoTIFF, band {i} validity mask mismatch: {band_pct:.2f}%"
            ok, note = _compare_data_bands(
                da,
                db,
                va,
                vb,
                shape_label=da.shape,
                smooth=smooth,
                rtol=rtol,
                atol=atol,
                min_mask_pct=min_mask_pct,
                min_same_pct=min_same_pct,
                smooth_max_pct=smooth_max_pct,
            )
            return bool(ok), f"GeoTIFF, {note}, GDAL mask vs dtype alpha band"
        if ga.said != gb.said:
            return False, f"{ga.said} vs {gb.said}"
        if ga.data.dtype != gb.data.dtype or ga.data.shape != gb.data.shape:
            return False, f"GeoTIFF, {ga.data.dtype} {ga.data.shape} vs {gb.data.dtype} {gb.data.shape}"

        # Always inspect actual GDAL validity masks (internal mask IFDs, nodata masks, alpha masks).
        dmask_a = ga.dataset_mask > 0
        dmask_b = gb.dataset_mask > 0
        dmask_pct = float(np.mean(dmask_a == dmask_b)) * 100.0
        rmask_pct = float(np.mean((ga.band_masks > 0) == (gb.band_masks > 0))) * 100.0
        if dmask_pct < min_mask_pct or rmask_pct < min_mask_pct:
            return (
                False,
                f"GeoTIFF, validity mask mismatch: dataset_mask={dmask_pct:.2f}% band_masks={rmask_pct:.2f}%",
            )

        has_alpha = bool(ga.colorinterp) and ga.colorinterp[-1] == "alpha" and ga.data.shape[0] >= 2
        if masked and has_alpha:
            # Trailing alpha band encodes per-pixel mask (including float32 alpha bands where
            # GDAL dataset_mask() reports all-valid).
            low = np.finfo(ga.data.dtype).min if ga.data.dtype.kind == "f" else np.iinfo(ga.data.dtype).min
            ma, mb = (ga.data[-1] > low) & dmask_a, (gb.data[-1] > low) & dmask_b
            tops = bool(set(np.unique(ga.data[-1][ma]).tolist()) == set(np.unique(gb.data[-1][mb]).tolist()))
            ok, note = _compare_data_bands(
                ga.data[:-1],
                gb.data[:-1],
                ma,
                mb,
                shape_label=ga.data.shape,
                tops=tops,
                smooth=smooth,
                rtol=rtol,
                atol=atol,
                smooth_max_pct=smooth_max_pct,
                min_mask_pct=min_mask_pct,
                min_same_pct=min_same_pct,
            )
            return bool(ok), f"GeoTIFF, {note}"

        # All bands in `ga.data` are data bands; validity comes from GDAL's dataset_mask().
        if not masked and bool(dmask_a.all()) and bool(dmask_b.all()):
            there = (gb.data != 0).any(axis=0)
            ma, mb = there, there
        else:
            ma, mb = dmask_a, dmask_b
        ok, note = _compare_data_bands(
            ga.data,
            gb.data,
            ma,
            mb,
            shape_label=ga.data.shape,
            tops=True,
            smooth=smooth,
            rtol=rtol,
            atol=atol,
            smooth_max_pct=smooth_max_pct,
            min_mask_pct=min_mask_pct,
            min_same_pct=min_same_pct,
        )
        return bool(ok), f"GeoTIFF, {note}"

    from rasterio.io import MemoryFile

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with MemoryFile(a_bytes) as ma, ma.open() as da, MemoryFile(b_bytes) as mb, mb.open() as db:
                if (da.height, da.width) != (db.height, db.width):
                    return False, f"shape cw={(da.height, da.width)} vs tt={(db.height, db.width)}"
                a_epsg = da.crs.to_epsg() if da.crs else None
                b_epsg = db.crs.to_epsg() if db.crs else None
                if a_epsg != b_epsg:
                    return False, f"epsg cw={a_epsg} vs tt={b_epsg}"
                if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(da.bounds, db.bounds)):
                    return False, f"non-finite bounds cw={tuple(da.bounds)} vs tt={tuple(db.bounds)}"
                b_err = max(abs(x - y) for x, y in zip(da.bounds, db.bounds))
                scale = max(1.0, abs(db.bounds.right - db.bounds.left))
                if b_err / scale > bounds_rel_tol:
                    return False, f"bounds_err={b_err:.4f} (rel={b_err / scale:.4f})"
                return (
                    True,
                    f"shape={(da.height, da.width)} epsg={a_epsg} bands={da.count}/{db.count} dtype={da.dtypes[0]}/{db.dtypes[0]}",
                )
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable GeoTIFF: {e}"


def normalize_json(
    value: Any,
    base: str = "",
    *,
    ignore: set[str] | frozenset[str] = DEFAULT_VOLATILE_KEYS,
) -> Any:
    """Recursively drop `ignore` keys and replace server-specific `base` URLs with `{base}`."""
    if isinstance(value, dict):
        return {k: normalize_json(v, base, ignore=ignore) for k, v in value.items() if k not in ignore}
    if isinstance(value, list):
        return [normalize_json(v, base, ignore=ignore) for v in value]
    if isinstance(value, str) and base:
        return value.replace(base, "{base}")
    return value


def first_json_diff(a: Any, b: Any, path: str = "$", *, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> str | None:
    """Return a human-readable path to the first structural/value difference, or `None` if equal."""
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool)
    ):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                return f"{path}.{k}: missing in cogzilla"
            if k not in b:
                return f"{path}.{k}: only in cogzilla"
            d = first_json_diff(a[k], b[k], f"{path}.{k}", rel_tol=rel_tol, abs_tol=abs_tol)
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} vs {len(b)} entries"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_json_diff(x, y, f"{path}[{i}]", rel_tol=rel_tol, abs_tol=abs_tol)
            if d:
                return d
        return None
    if isinstance(a, float) or isinstance(b, float):
        return None if math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol) else f"{path}: {a} vs {b}"
    return None if a == b else f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}"


def compare_json(
    a: Any,
    b: Any,
    *,
    base_a: str = "",
    base_b: str = "",
    ignore: set[str] | frozenset[str] = DEFAULT_VOLATILE_KEYS,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-9,
) -> Diff:
    """Normalize and structurally compare two JSON objects (or JSON-encoded bytes/strings)."""
    try:
        obj_a = json.loads(a) if isinstance(a, (bytes, bytearray, str)) else a
        obj_b = json.loads(b) if isinstance(b, (bytes, bytearray, str)) else b
    except ValueError as e:
        return False, f"not JSON: {e}"
    na = normalize_json(obj_a, base_a, ignore=ignore)
    nb = normalize_json(obj_b, base_b, ignore=ignore)
    diff = first_json_diff(na, nb, rel_tol=rel_tol, abs_tol=abs_tol)
    return diff is None, diff or "JSON bodies equal"


def wmts_view(text: str, base: str, *, tms_id: str = "WebMercatorQuad") -> dict[str, Any]:
    """Parse a WMTS capabilities XML into plain lists, keeping only `tms_id` layers/matrices."""
    wm = "{http://www.opengis.net/wmts/1.0}"
    ows = "{http://www.opengis.net/ows/1.1}"

    def plain(el: ET.Element):
        attrs = {k: v.replace(base, "{base}") for k, v in sorted(el.attrib.items())}
        txt: Any = (el.text or "").strip().replace(base, "{base}")
        if el.tag.endswith("Corner"):
            txt = [float(v) for v in txt.split()]
        return [el.tag, attrs, txt, [plain(c) for c in el]]

    root = ET.fromstring(text)
    contents = root.find(f"{wm}Contents")
    layers = [
        layer
        for layer in contents.findall(f"{wm}Layer")
        if layer.find(f"{wm}TileMatrixSetLink/{wm}TileMatrixSet").text == tms_id
    ]
    matrix_sets = [
        tms
        for tms in contents.findall(f"{wm}TileMatrixSet")
        if tms.find(f"{ows}Identifier").text == tms_id
    ]
    rest = [plain(c) for c in root if c.tag != f"{wm}Contents"]
    return {
        "root": [root.tag, dict(sorted(root.attrib.items()))],
        "outside_contents": rest,
        "layers": [plain(layer) for layer in layers],
        "tile_matrix_sets": [plain(tms) for tms in matrix_sets],
    }


def compare_wmts_xml(
    a: bytes | str,
    b: bytes | str,
    *,
    base_a: str | None = None,
    base_b: str | None = None,
    tms_id: str = "WebMercatorQuad",
) -> Diff:
    """Compare two WMTS Capabilities XML documents.

    When `base_a` and `base_b` are provided, performs a deep structural diff of the `tms_id`
    layers and tile matrix sets (stripping server-specific base URLs). Otherwise verifies that
    the advertised `TileMatrixSetLink` list matches and reports matrix counts.
    """
    if base_a is not None and base_b is not None:
        text_a = a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else a
        text_b = b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else b
        va, vb = wmts_view(text_a, base_a, tms_id=tms_id), wmts_view(text_b, base_b, tms_id=tms_id)
        diff = first_json_diff(va, vb)
        return diff is None, diff or f"{len(va['layers'])} layer(s), {tms_id} parts equal"

    rcw = ET.fromstring(a)
    rtt = ET.fromstring(b)
    ns = {"wmts": "http://www.opengis.net/wmts/1.0", "ows": "http://www.opengis.net/ows/1.1"}
    cw_tms = [e.text for e in rcw.findall(".//wmts:TileMatrixSetLink/wmts:TileMatrixSet", ns)]
    tt_tms = [e.text for e in rtt.findall(".//wmts:TileMatrixSetLink/wmts:TileMatrixSet", ns)]
    if cw_tms != tt_tms:
        return False, f"TMS link cw={cw_tms} vs tt={tt_tms}"
    cw_mats = len(rcw.findall(".//wmts:TileMatrix", ns))
    tt_mats = len(rtt.findall(".//wmts:TileMatrix", ns))
    return True, f"tms={cw_tms} matrices=cw:{cw_mats}/tt:{tt_mats}"


def same_place(resp_a: Any, resp_b: Any, *, bbox_rel_tol: float = 1e-6) -> Diff:
    """Verify `Content-Crs` is equal and `Content-Bbox` agrees within `bbox_rel_tol`."""
    crs_a, crs_b = resp_a.headers.get("content-crs"), resp_b.headers.get("content-crs")
    if crs_a != crs_b:
        return False, f"content-crs {crs_a} vs {crs_b}"
    box_a, box_b = resp_a.headers.get("content-bbox"), resp_b.headers.get("content-bbox")
    if (box_a is None) != (box_b is None):
        return False, f"content-bbox {box_a} vs {box_b}"
    if box_a is None:
        return True, "neither placed"
    va, vb = [float(v) for v in box_a.split(",")], [float(v) for v in box_b.split(",")]
    if (
        len(va) != 4
        or len(vb) != 4
        or not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(va, vb))
        or any(abs(x - y) > bbox_rel_tol * max(1.0, abs(y)) for x, y in zip(va, vb))
    ):
        return False, f"content-bbox {box_a} vs {box_b}"
    return True, f"{crs_a.rsplit('/', 1)[-1]} {box_a}"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_finite_number(v: Any) -> bool:
    return _is_number(v) and math.isfinite(float(v))


def require_nonzero_cases(count: int, filter_desc: str = "") -> Diff:
    """Refuse to treat a zero-case run (e.g. a typo in `--only` or `--families`) as a pass."""
    if count <= 0:
        note = f" for {filter_desc}" if filter_desc else ""
        return False, f"0 checks matched{note}; refusing to pass an empty run."
    return True, f"{count} checks matched"


def geometry_stats_coverage(path: str, feature: Any, a: Mapping[str, Any], b: Mapping[str, Any], label: str) -> str | None:
    """Coverage fields of geometry statistics against the reference, where they share a meaning.

    `count`, `valid_pixels` and `valid_percent` are geometry-relative on both servers;
    `masked_pixels` is window-relative in TiTiler (pixels of the bounding window outside the
    geometry count as masked) and geometry-relative in cogzilla, so it is not compared
    (titiler-divergences.md 1.1). For lines `count` is a clipped length in cogzilla. With a
    projected `coord_crs`, TiTiler reads and counts on a grid in that CRS and cogzilla on the
    raster's own grid, so only `valid_percent` is comparable.
    """
    from urllib.parse import parse_qs, urlparse

    geom = (feature or {}).get("geometry", feature) if isinstance(feature, Mapping) else None
    kinds = {g.get("type") for g in ((geom or {}).get("geometries") or [geom or {}])}
    coord_crs = (parse_qs(urlparse(path).query).get("coord_crs") or ["EPSG:4326"])[0].upper()
    compare: tuple[str, ...] = ("count", "valid_pixels")
    if coord_crs not in ("EPSG:4326", "OGC:CRS84", "CRS84"):
        compare = ()
    elif kinds & {"LineString", "MultiLineString"}:
        compare = ("valid_pixels",)
    return check_stats_coverage(a, b, label, compare=compare)


def geometry_stats_checks(
    path: str, feature: Any, stats: Mapping[str, Any], reference: Mapping[str, Any], label: str
) -> str | None:
    """`geometry_stats_coverage` for every band on both sides, then `geometry_coverage_truth`."""
    for band in sorted(set(stats) & set(reference)):
        a, b = stats[band], reference[band]
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            diff = geometry_stats_coverage(path, feature, a, b, f"{label}{band}")
            if diff is not None:
                return diff
    return geometry_coverage_truth(path, feature if isinstance(feature, dict) else None, dict(stats), label)


def geometry_coverage_truth(path: str, feature: dict | None, stats: dict, label: str) -> str | None:
    """Check geometry statistics coverage against the source file, beside the reference.

    Range and sign checks always; and where the file settles it, an exact expectation: a
    polygon inside the raster whose bounding box holds no invalid source pixel (per-band GDAL
    mask, any alpha band, NaN) must be 100% valid with nothing masked. This also covers
    `masked_pixels`, which `geometry_stats_coverage` cannot compare with TiTiler.
    """
    from urllib.parse import parse_qs, urlparse

    import numpy as np
    import rasterio
    from rasterio.warp import transform_geom

    for band, b in stats.items():
        if not isinstance(b, dict) or "valid_percent" not in b:
            continue
        vp = b.get("valid_percent")
        if not (_is_finite_number(vp) and 0.0 <= float(vp) <= 100.0):
            return f"{label}{band}.valid_percent out of range: {vp}"
        for key in ("count", "valid_pixels", "masked_pixels"):
            if key not in b:
                return f"{label}{band}.{key} missing"
            v = b[key]
            if not (_is_finite_number(v) and float(v) >= 0.0):
                return f"{label}{band}.{key} not a finite non-negative number: {v!r}"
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

        # Only where validity is unambiguous: a numeric nodata sentinel can differ from the
        # stored value after packing (NBITS=16 stores -9999 as -10000, which GDAL then calls
        # valid), so those sources have no exact expectation here.
        if ds.nodata is not None and not math.isnan(ds.nodata):
            return None
        # Every source pixel the polygon touches: offsets rounded down, far edges up.
        win = window_from_bounds(min(xs), min(ys), max(xs), max(ys), ds.transform)
        c0, r0 = math.floor(win.col_off), math.floor(win.row_off)
        c1, r1 = math.ceil(win.col_off + win.width), math.ceil(win.row_off + win.height)
        from rasterio.windows import Window

        window = Window(c0, r0, max(c1 - c0, 1), max(r1 - r0, 1))
        data = ds.read(window=window)
        # Per band, not dataset_mask(): that ORs band masks, so a pixel masked in one band
        # but valid in another would look valid. Requiring every band valid is conservative.
        valid = (ds.read_masks(window=window) > 0).all(axis=0)
        alpha = [i for i, c in enumerate(ds.colorinterp) if c.name == "alpha"]
        for i in alpha:  # GDAL ignores an alpha band that is not last on 2/4-band rasters
            valid &= data[i] > 0
        if data.dtype.kind == "f":
            valid &= np.isfinite(np.delete(data, alpha, axis=0)).all(axis=0)
        if not valid.all():
            return None  # some source pixel near the polygon is invalid: no exact expectation
    for band, b in stats.items():
        if not isinstance(b, dict) or "valid_percent" not in b:
            continue
        vp, masked = float(b["valid_percent"]), float(b.get("masked_pixels") or 0.0)
        if abs(vp - 100.0) > 1e-6 or masked > 1e-6 * max(1.0, float(b.get("count") or 0.0)):
            return f"{label}{band} inside an all-valid raster: valid_percent={vp} masked_pixels={masked}"
    return None


def check_stats_coverage(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    path: str = "$",
    *,
    valid_percent_tol: float = 1.0,
    count_rel_tol: float = 0.03,
    compare: tuple[str, ...] = ("count", "valid_pixels", "masked_pixels"),
) -> str | None:
    """Compare `valid_percent` and the `compare` pixel counts when present.

    Every count field must be present on both sides or neither, and finite and non-negative on
    the left (cogzilla) side, whether or not it is compared with the reference.
    """
    if ("valid_percent" in a) != ("valid_percent" in b):
        return f"{path}.valid_percent: missing on one side"
    if "valid_percent" in a and "valid_percent" in b:
        va, vb = a["valid_percent"], b["valid_percent"]
        if not (va is None and vb is None):
            if not (_is_finite_number(va) and _is_finite_number(vb)) or abs(float(va) - float(vb)) > valid_percent_tol:
                return f"{path}.valid_percent: {va} vs {vb}"
    for key in ("count", "valid_pixels", "masked_pixels"):
        if (key in a) != (key in b):
            return f"{path}.{key}: missing on one side"
        if key in a and a[key] is not None and not (_is_finite_number(a[key]) and float(a[key]) >= 0.0):
            return f"{path}.{key}: not a finite non-negative number: {a[key]!r}"
        if key in compare and key in a and key in b:
            va, vb = a[key], b[key]
            if va is None and vb is None:
                continue
            if not (_is_finite_number(va) and _is_finite_number(vb)) or abs(float(va) - float(vb)) > max(
                2.0, count_rel_tol * abs(float(vb))
            ):
                return f"{path}.{key}: {va} vs {vb}"
    return None


def _histogram_diff(
    ha: Any,
    hb: Any,
    path: str,
    *,
    edge_rel_tol: float = 0.02,
    sum_rel_tol: float = 0.03,
    l1_tol: float = 0.05,
) -> str | None:
    """Compare `[counts, edges]` histogram pairs (2% edge rel tol, 3%/2-unit sum tol, L1 <= 0.05)."""
    if ha is None and hb is None:
        return None
    if not (isinstance(ha, list) and isinstance(hb, list) and len(ha) == 2 and len(hb) == 2):
        return f"{path}: malformed histogram ({ha!r} vs {hb!r})"
    ca_h, ea_h = ha
    cb_h, eb_h = hb
    if not (isinstance(ca_h, list) and isinstance(ea_h, list) and isinstance(cb_h, list) and isinstance(eb_h, list)):
        return f"{path}: malformed histogram bins ({ha!r} vs {hb!r})"
    if len(ca_h) != len(cb_h) or len(ea_h) != len(eb_h):
        return f"{path}: length mismatch cw=({len(ca_h)},{len(ea_h)}) vs tt=({len(cb_h)},{len(eb_h)})"
    if eb_h:
        if not (all(_is_finite_number(x) for x in ea_h) and all(_is_finite_number(y) for y in eb_h)):
            return f"{path}: non-numeric or non-finite edges"
        edge_err = max(abs(float(x) - float(y)) for x, y in zip(ea_h, eb_h))
        edge_scale = max(1.0, max(abs(float(y)) for y in eb_h))
        if edge_err / edge_scale > edge_rel_tol:
            return f"{path}: edges err={edge_err:.4g} (scale={edge_scale:.4g})"
    if not (all(_is_finite_number(x) for x in ca_h) and all(_is_finite_number(y) for y in cb_h)):
        return f"{path}: non-numeric or non-finite counts"
    sa_h = sum(float(x) for x in ca_h)
    sb_h = sum(float(y) for y in cb_h)
    if sb_h > 0.0:
        if sa_h <= 0.0:
            return f"{path}: sum cw={sa_h:.1f} vs tt={sb_h:.1f}"
        if abs(sa_h - sb_h) > max(2.0, sum_rel_tol * sb_h):
            return f"{path}: sum cw={sa_h:.1f} vs tt={sb_h:.1f}"
        l1 = sum(abs(float(x) / sa_h - float(y) / sb_h) for x, y in zip(ca_h, cb_h))
        if l1 > l1_tol:
            return f"{path}: counts L1={l1:.3f} > {l1_tol}"
    elif sa_h > 0.0:
        return f"{path}: sum cw={sa_h:.1f} vs tt=0"
    return None


def stats_diff(
    a: Any,
    b: Any,
    path: str = "$",
    *,
    rel_tol: float = 0.02,
    abs_tol: float = 1.0,
    valid_percent_tol: float = 1.0,
    count_rel_tol: float = 0.03,
    hist_edge_rel_tol: float = 0.02,
    hist_l1_tol: float = 0.05,
) -> str | None:
    """Compare statistics JSON structurally and numerically.

    Checks `valid_percent` within `valid_percent_tol` percentage points (default 1.0),
    `count`/`valid_pixels`/`masked_pixels` within `count_rel_tol` (default 3%) or 2 units,
    `histogram` edges/sum/normalized L1 (<= `hist_l1_tol`, default 0.05), and other summary
    numbers within `rel_tol` (default 2%) of reference or `abs_tol` (default 1.0 unit).
    """
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a) != set(b):
            return f"{path}: keys differ: {sorted(set(a) ^ set(b)) if isinstance(a, dict) else type(a).__name__}"
        cov = check_stats_coverage(
            a,
            b,
            path,
            valid_percent_tol=valid_percent_tol,
            count_rel_tol=count_rel_tol,
        )
        if cov:
            return cov
        for k in b:
            if k in ("majority", "minority", "unique", "sum", "valid_percent", "count", "valid_pixels", "masked_pixels"):
                continue
            va, vb = a[k], b[k]
            if k == "histogram":
                d = _histogram_diff(
                    va,
                    vb,
                    f"{path}.{k}",
                    edge_rel_tol=hist_edge_rel_tol,
                    sum_rel_tol=count_rel_tol,
                    l1_tol=hist_l1_tol,
                )
                if d:
                    return d
                continue
            d = stats_diff(
                va,
                vb,
                f"{path}.{k}",
                rel_tol=rel_tol,
                abs_tol=abs_tol,
                valid_percent_tol=valid_percent_tol,
                count_rel_tol=count_rel_tol,
                hist_edge_rel_tol=hist_edge_rel_tol,
                hist_l1_tol=hist_l1_tol,
            )
            if d:
                return d
        return None
    if _is_number(b):
        if not _is_number(a):
            return f"{path}: {a} vs {b}"
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return None if fa == fb else f"{path}: {a} vs {b}"
        if abs(fa - fb) > max(abs_tol, rel_tol * abs(fb)):
            return f"{path}: {a} vs {b}"
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def zonal_diff(a: Any, b: Any, path: str = "$", key: str = "") -> str | None:
    """Compare exact zonal statistics JSON (1e-6 rel tol for mean/count/sum/std, 1e-9 for other numbers)."""
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a) != set(b):
            return f"{path}: keys differ: {sorted(set(a) ^ set(b)) if isinstance(a, dict) else type(a).__name__}"
        for k in b:
            d = zonal_diff(a[k], b[k], f"{path}.{k}", k)
            if d:
                return d
        return None
    if isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            return f"{path}: lists differ"
        for i, (x, y) in enumerate(zip(a, b)):
            d = zonal_diff(x, y, f"{path}[{i}]", key)
            if d:
                return d
        return None
    if _is_number(b):
        tol = 1e-6 if key in ("mean", "count", "sum", "std") else 1e-9
        if not _is_number(a):
            return f"{path}: {a!r} vs {b!r}"
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return None if fa == fb else f"{path}: {a!r} vs {b!r}"
        if abs(fa - fb) > tol * max(1.0, abs(fb)):
            return f"{path}: {a!r} vs {b!r}"
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def compare_response(content_type: str, a: bytes, b: bytes, **kw: Any) -> Diff:
    """Dispatch response comparison by `content_type` (and payload magic bytes)."""
    ct = (content_type or "").split(";")[0].strip().lower()
    if a[:6] == b"\x93NUMPY" or b[:6] == b"\x93NUMPY" or ct == "application/x-binary":
        return compare_arrays(
            a,
            b,
            smooth=kw.get("smooth", False),
            masked=kw.get("masked", True),
            rtol=kw.get("rtol", 0.01),
            atol=kw.get("atol", 1e-9),
            min_mask_pct=kw.get("min_mask_pct", 99.0),
            min_same_pct=kw.get("min_same_pct", 95.0),
            smooth_max_pct=kw.get("smooth_max_pct", 5.0),
        )
    tiff_magic = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    if a[:4] in tiff_magic or b[:4] in tiff_magic or "tiff" in ct:
        return compare_geotiffs(
            a,
            b,
            compare_pixels=kw.get("compare_pixels", True),
            smooth=kw.get("smooth", False),
            masked=kw.get("masked", True),
            bounds_rel_tol=kw.get("bounds_rel_tol", 1e-3),
            rtol=kw.get("rtol", 0.01),
            atol=kw.get("atol", 1e-9),
            min_mask_pct=kw.get("min_mask_pct", 99.0),
            min_same_pct=kw.get("min_same_pct", 95.0),
            smooth_max_pct=kw.get("smooth_max_pct", 5.0),
        )
    if ct.startswith("image/"):
        ok, note = compare_images(
            a,
            b,
            min_mask_pct=kw.get("min_mask_pct", 99.0),
            min_psnr=kw.get("min_psnr", 25.0),
        )
        return bool(ok), f"{ct}, {note}"
    if ct in ("application/xml", "text/xml") or ct.endswith("+xml"):
        return compare_wmts_xml(
            a,
            b,
            base_a=kw.get("base_a"),
            base_b=kw.get("base_b"),
            tms_id=kw.get("tms_id", "WebMercatorQuad"),
        )
    if ct == "application/json" or ct.endswith("+json"):
        return compare_json(
            a,
            b,
            base_a=kw.get("base_a", ""),
            base_b=kw.get("base_b", ""),
            ignore=kw.get("ignore", DEFAULT_VOLATILE_KEYS),
        )
    if a == b:
        return True, f"bytes identical ({len(a)} B)"
    return False, f"bytes differ ({len(a)} B vs {len(b)} B)"
