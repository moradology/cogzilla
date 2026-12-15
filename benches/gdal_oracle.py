#!/usr/bin/env python3
"""
GDAL / rio-tiler / TiTiler benchmark harness and pixel-accuracy parity oracle for COGMark.
Runs the exact same BM-01..BM-08 workloads against C++ libgdal (via rasterio/rio-tiler)
and TiTiler HTTP (uvicorn), plus validates cogzilla pixel accuracy against GDAL.
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import io
import json
import os
import socketserver
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
RESULTS = Path(__file__).parent / "results"
PARITY_DIR = RESULTS / "parity"

PARITY_MIN_MASK_AGREE_PCT = 99.0
PARITY_MAX_P99_REL = 0.05
PARITY_MIN_CORR = 0.99


def summarize_us(samples_s: list[float]) -> tuple[float, float]:
    us = sorted(s * 1e6 for s in samples_s)
    med = us[len(us) // 2]
    p99 = us[min(len(us) - 1, int(len(us) * 0.99))]
    return med, p99


def _read_gdal_reference(kind: str, spec: tuple, xyz: tuple[int, int, int], fixtures_dir: Path):
    """Compute the GDAL / rio-tiler f32 reference array (C, 256, 256) with NaN for masked pixels."""
    import numpy as np
    from rio_tiler.io import Reader as RioReader

    x, y, z = xyz
    if kind == "single":
        cog_name, bands = spec
        with RioReader(str(fixtures_dir / cog_name)) as src:
            img = src.tile(
                x, y, z, indexes=bands, resampling_method="bilinear", reproject_method="bilinear"
            )
            gd = img.data.astype(np.float32)
            return np.where(img.mask[None, :, :] == 0, np.nan, gd)

    if kind == "ndvi":
        cog_name, bands = spec
        with RioReader(str(fixtures_dir / cog_name)) as src:
            # Read all bands and slice rather than passing a 2-band subset to
            # WarpedVRT, avoiding rio-tiler's partial-band VRT resampling path.
            img = src.tile(
                x, y, z, resampling_method="bilinear", reproject_method="bilinear"
            )
            gd = img.data[[b - 1 for b in bands]].astype(np.float32)
            gd = np.where(img.mask[None, :, :] == 0, np.nan, gd)
        a, b = gd[0], gd[1]
        denom = a + b
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = np.where(np.abs(denom) < 1e-12, np.nan, (a - b) / denom).astype(np.float32)
        return ndvi[None, :, :]

    if kind == "multi_rgb":
        planes = []
        for cog_name in spec:
            with RioReader(str(fixtures_dir / cog_name)) as src:
                img = src.tile(
                    x, y, z, indexes=[1], resampling_method="bilinear", reproject_method="bilinear"
                )
                plane = img.data[0].astype(np.float32)
                plane = np.where(img.mask == 0, np.nan, plane)
                planes.append(plane)
        return np.stack(planes, axis=0)

    if kind == "sar_rgb":
        vv_name, vh_name = spec
        with RioReader(str(fixtures_dir / vv_name)) as rvv, RioReader(str(fixtures_dir / vh_name)) as rvh:
            a1 = rvv.tile(
                x, y, z, indexes=[1], resampling_method="bilinear", reproject_method="bilinear"
            )
            a2 = rvh.tile(
                x, y, z, indexes=[1], resampling_method="bilinear", reproject_method="bilinear"
            )
            vv = np.where(a1.mask == 0, np.nan, a1.data[0].astype(np.float32))
            vh = np.where(a2.mask == 0, np.nan, a2.data[0].astype(np.float32))
        with np.errstate(divide="ignore", invalid="ignore"):
            vv_db = np.where(vv > 0.0, 10.0 * np.log10(vv), np.nan).astype(np.float32)
            vh_db = np.where(vh > 0.0, 10.0 * np.log10(vh), np.nan).astype(np.float32)
            diff_db = (vv_db - vh_db).astype(np.float32)
        return np.stack([vv_db, vh_db, diff_db], axis=0)

    raise ValueError(f"Unknown parity check kind: {kind}")


def verify_parity(
    parity_dir: Path = PARITY_DIR,
    fixtures_dir: Path = FIXTURES,
) -> tuple[dict, list[str]]:
    """Compare all cogzilla parity dumps against rio-tiler/GDAL WarpedVRT pixel-by-pixel."""
    print("\n=== GDAL Parity Gate ===")
    checks: list[tuple[str, str, tuple, tuple[int, int, int], int]] = [
        ("mercator_z12_f32.bin", "single", ("mercator_4k_zstd_p3.tif", [1]), (657, 1582, 12), 1),
        ("geo4326_z12_f32.bin", "single", ("geo4326_4k_deflate_p3.tif", [1]), (657, 1583, 12), 1),
        ("sat_utm10n_rgb_z12_f32.bin", "single", ("satellite_utm10n_rgb_zstd_p3.tif", [1, 2, 3]), (652, 1583, 12), 3),
        ("sat_utm10n_ndvi_z12_f32.bin", "ndvi", ("satellite_utm10n_rgb_zstd_p3.tif", [1, 2]), (652, 1583, 12), 1),
        ("albers5070_z12_f32.bin", "single", ("albers5070_2k_zstd_p3.tif", [1]), (662, 1595, 12), 1),
    ]
    if (fixtures_dir / "landsat_c2_B4.tif").exists():
        lsat_files = ("landsat_c2_B4.tif", "landsat_c2_B3.tif", "landsat_c2_B2.tif")
        checks.extend([
            ("landsat_c2_rgb_z12_f32.bin", "multi_rgb", lsat_files, (652, 1583, 12), 3),
            ("opera_sar_rgb_z12_f32.bin", "sar_rgb", ("opera_rtc_s1_VV.tif", "opera_rtc_s1_VH.tif"), (652, 1583, 12), 3),
            ("landsat_c2_z8_f32.bin", "multi_rgb", lsat_files, (40, 98, 8), 3),
            ("landsat_c2_z10_f32.bin", "multi_rgb", lsat_files, (163, 395, 10), 3),
            ("landsat_c2_z14_f32.bin", "multi_rgb", lsat_files, (2608, 6332, 14), 3),
        ])

    report: dict = {}
    failures: list[str] = []

    for dump_name, kind, spec, xyz, n_bands in checks:
        dump_path = parity_dir / dump_name
        if not dump_path.exists():
            msg = f"{dump_name}: missing parity dump ({dump_path})"
            print(f"  [FAIL] {msg}")
            report[dump_name] = {"passed": False, "error": "missing"}
            failures.append(msg)
            continue

        import numpy as np

        expected_bytes = n_bands * 256 * 256 * 4
        actual_bytes = dump_path.stat().st_size
        if actual_bytes != expected_bytes:
            msg = f"{dump_name}: expected {expected_bytes} bytes, got {actual_bytes}"
            print(f"  [FAIL] {msg}")
            report[dump_name] = {"passed": False, "error": msg}
            failures.append(msg)
            continue

        cw = np.fromfile(dump_path, dtype="<f4").reshape(n_bands, 256, 256)
        gd_masked = _read_gdal_reference(kind, spec, xyz, fixtures_dir)

        # Compare interior pixels (excluding 2px border where GDAL edge-clamp vs NaN can differ slightly)
        cw_in = cw[:, 2:-2, 2:-2]
        gd_in = gd_masked[:, 2:-2, 2:-2]
        both_valid = np.isfinite(cw_in) & np.isfinite(gd_in)
        mask_agree = float(np.mean(np.isfinite(cw_in) == np.isfinite(gd_in))) * 100.0
        if np.any(both_valid):
            cw_vals = cw_in[both_valid].ravel()
            gd_vals = gd_in[both_valid].ravel()
            diff = np.abs(cw_vals - gd_vals)
            scale = np.maximum(np.abs(gd_vals), 1.0)
            max_abs = float(np.max(diff))
            mean_abs = float(np.mean(diff))
            p99_rel = float(np.percentile(diff / scale, 99))
            if float(np.std(cw_vals)) > 0.0 and float(np.std(gd_vals)) > 0.0:
                corr = float(np.corrcoef(cw_vals, gd_vals)[0, 1])
            else:
                corr = 1.0 if max_abs < 1e-5 else 0.0
        else:
            max_abs = mean_abs = p99_rel = 0.0
            corr = 1.0

        item_failures: list[str] = []
        if mask_agree < PARITY_MIN_MASK_AGREE_PCT:
            item_failures.append(f"mask_agree={mask_agree:.2f}% < {PARITY_MIN_MASK_AGREE_PCT:.2f}%")
        if p99_rel > PARITY_MAX_P99_REL:
            item_failures.append(f"p99_rel={p99_rel:.6f} > {PARITY_MAX_P99_REL:.6f}")
        if np.isfinite(corr) and corr < PARITY_MIN_CORR:
            item_failures.append(f"corr={corr:.7f} < {PARITY_MIN_CORR:.4f}")

        passed = len(item_failures) == 0
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [{tag}] {dump_name:28s}: mask_agree={mask_agree:6.2f}%  mean_abs={mean_abs:.5f}  "
            f"p99_rel={p99_rel:.6f}  corr={corr:.7f}"
        )
        entry = {
            "passed": passed,
            "mask_agree_pct": mask_agree,
            "mean_abs": mean_abs,
            "max_abs": max_abs,
            "p99_rel": p99_rel,
            "corr": corr,
        }
        if item_failures:
            entry["failures"] = item_failures
            failures.append(f"{dump_name}: " + "; ".join(item_failures))
        report[dump_name] = entry

    # Verify PNG decodability with Pillow
    png_path = parity_dir / "mercator_z12.png"
    if not png_path.exists():
        msg = f"mercator_z12.png: missing parity dump ({png_path})"
        print(f"  [FAIL] {msg}")
        report["mercator_png_valid"] = {"passed": False, "error": "missing"}
        failures.append(msg)
    else:
        import numpy as np
        from PIL import Image

        try:
            im = Image.open(png_path)
            arr = np.array(im)
            if arr.shape[:2] != (256, 256):
                msg = f"mercator_z12.png: unexpected shape {arr.shape}, expected (256, 256, ...)"
                print(f"  [FAIL] {msg}")
                report["mercator_png_valid"] = {"passed": False, "mode": im.mode, "shape": list(arr.shape), "error": msg}
                failures.append(msg)
            else:
                print(f"  [PASS] mercator_z12.png decoded cleanly via PIL: mode={im.mode}, shape={arr.shape}")
                report["mercator_png_valid"] = {"passed": True, "mode": im.mode, "shape": list(arr.shape)}
        except Exception as exc:
            msg = f"mercator_z12.png: failed to decode PNG ({exc})"
            print(f"  [FAIL] {msg}")
            report["mercator_png_valid"] = {"passed": False, "error": str(exc)}
            failures.append(msg)

    return report, failures


def run_gdal_benchmarks() -> list[dict]:
    import httpx
    import numpy as np
    import rasterio
    from rio_tiler.colormap import cmap as rio_cmap
    from rio_tiler.io import Reader as RioReader

    print("\n=== COGMark Benchmark Suite (GDAL / rio-tiler / TiTiler) ===")
    results = []

    # ------------------------------------------------------------------------
    # BM-01: ColdHeader (rasterio.open -> GDALOpenEx)
    # ------------------------------------------------------------------------
    p_merc = str(FIXTURES / "mercator_4k_zstd_p3.tif")
    for _ in range(5):
        with rasterio.open(p_merc) as s:
            _ = (s.crs, s.transform, s.overviews(1))
    samples = []
    for _ in range(100):
        t0 = time.perf_counter()
        with rasterio.open(p_merc) as s:
            _ = (s.crs, s.transform, s.overviews(1))
        samples.append(time.perf_counter() - t0)
    med, p99 = summarize_us(samples)
    print(f"BM-01 ColdHeader (GDALOpenEx): median={med:.1f} us  p99={p99:.1f} us")
    results.append({"id": "BM-01", "name": "ColdHeader", "median_us": med, "p99_us": p99})

    # ------------------------------------------------------------------------
    # BM-02: UnshufflePred3 (single 512x512 block read via GDAL with GDAL_CACHEMAX=0)
    # ------------------------------------------------------------------------
    codecs = [
        ("NONE_P1", "codec_none_p1.tif"),
        ("DEFLATE_P1", "codec_deflate_p1.tif"),
        ("DEFLATE_P2", "codec_deflate_p2.tif"),
        ("DEFLATE_P3", "codec_deflate_p3.tif"),
        ("ZSTD_P1", "codec_zstd_p1.tif"),
        ("ZSTD_P3", "codec_zstd_p3.tif"),
        ("LZW_P1", "codec_lzw_p1.tif"),
        ("LZW_P3", "codec_lzw_p3.tif"),
    ]
    win0 = rasterio.windows.Window(0, 0, 512, 512)
    win1 = rasterio.windows.Window(512, 0, 512, 512)
    with rasterio.Env(GDAL_CACHEMAX=0):
        for label, fname in codecs:
            with rasterio.open(str(FIXTURES / fname)) as src:
                for i in range(4):
                    _ = src.read(1, window=win0 if (i & 1) == 0 else win1)
                samples = []
                for i in range(60):
                    w = win0 if (i & 1) == 0 else win1
                    t0 = time.perf_counter()
                    _ = src.read(1, window=w)
                    samples.append(time.perf_counter() - t0)
            med, p99 = summarize_us(samples)
            gb_s = (1048576.0 / (med * 1e-6)) / 1e9
            print(f"BM-02 UnshufflePred3 [{label:10s}] (GDAL): median={med:7.1f} us  ({gb_s:.2f} GB/s)")
            results.append({"id": f"BM-02-{label}", "name": f"UnshufflePred3 ({label})", "median_us": med, "p99_us": p99})

    # ------------------------------------------------------------------------
    # BM-03: NativeMercator (rio-tiler + GDAL -> PNG / WebP / RawF32)
    # ------------------------------------------------------------------------
    cm_viridis = rio_cmap.get("viridis")
    for label, img_fmt, extra_kw in [
        ("PNG", "PNG", {}),
        ("WebP_Lossy82", "WEBP", {"quality": 82}),
        ("RawF32", None, {}),
    ]:
        # Cold (GDAL_CACHEMAX=0)
        with rasterio.Env(GDAL_CACHEMAX=0):
            with RioReader(p_merc) as src:
                for _ in range(3):
                    im = src.tile(657, 1582, 12, resampling_method="bilinear")
                    if img_fmt:
                        im.rescale(in_range=((0, 1000),))
                        _ = im.render(img_format=img_fmt, colormap=cm_viridis, **extra_kw)
                    else:
                        _ = im.data.tobytes()
                samples = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    im = src.tile(657, 1582, 12, resampling_method="bilinear")
                    if img_fmt:
                        im.rescale(in_range=((0, 1000),))
                        _ = im.render(img_format=img_fmt, colormap=cm_viridis, **extra_kw)
                    else:
                        _ = im.data.tobytes()
                    samples.append(time.perf_counter() - t0)
        med_c, p99_c = summarize_us(samples)

        # Warm (GDAL_CACHEMAX=512MB)
        with rasterio.Env(GDAL_CACHEMAX=512):
            with RioReader(p_merc) as src:
                for _ in range(5):
                    im = src.tile(657, 1582, 12, resampling_method="bilinear")
                    if img_fmt:
                        im.rescale(in_range=((0, 1000),))
                        _ = im.render(img_format=img_fmt, colormap=cm_viridis, **extra_kw)
                    else:
                        _ = im.data.tobytes()
                samples = []
                for _ in range(60):
                    t0 = time.perf_counter()
                    im = src.tile(657, 1582, 12, resampling_method="bilinear")
                    if img_fmt:
                        im.rescale(in_range=((0, 1000),))
                        _ = im.render(img_format=img_fmt, colormap=cm_viridis, **extra_kw)
                    else:
                        _ = im.data.tobytes()
                    samples.append(time.perf_counter() - t0)
        med_w, p99_w = summarize_us(samples)
        print(f"BM-03 NativeMercator [{label:13s}] (GDAL): cold={med_c:7.1f} us  warm={med_w:7.1f} us")
        results.append({"id": f"BM-03-{label}-cold", "median_us": med_c, "p99_us": p99_c})
        results.append({"id": f"BM-03-{label}-warm", "median_us": med_w, "p99_us": p99_w})

    # ------------------------------------------------------------------------
    # BM-04: Reproj4326 (EPSG:4326 DEFLATE+Pred3 -> PNG)
    # ------------------------------------------------------------------------
    p_4326 = str(FIXTURES / "geo4326_4k_deflate_p3.tif")
    for mode, cache_mb, iters in [("cold", 0, 25), ("warm", 512, 50)]:
        with rasterio.Env(GDAL_CACHEMAX=cache_mb):
            with RioReader(p_4326) as src:
                for _ in range(3):
                    im = src.tile(657, 1583, 12, resampling_method="bilinear")
                    im.rescale(in_range=((0, 1000),))
                    _ = im.render(img_format="PNG", colormap=cm_viridis)
                samples = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    im = src.tile(657, 1583, 12, resampling_method="bilinear")
                    im.rescale(in_range=((0, 1000),))
                    _ = im.render(img_format="PNG", colormap=cm_viridis)
                    samples.append(time.perf_counter() - t0)
        med, p99 = summarize_us(samples)
        print(f"BM-04 Reproj4326 [PNG] (GDAL {mode}): {med:7.1f} us")
        results.append({"id": f"BM-04-{mode}", "median_us": med, "p99_us": p99})

    # ------------------------------------------------------------------------
    # BM-05: ReprojProjected (Satellite 3-band UTM10N RGB, UTM LZW, Albers 5070)
    # ------------------------------------------------------------------------
    proj_cases = [
        ("BM-05a-SatRGB-PNG", "satellite_utm10n_rgb_zstd_p3.tif", (652, 1583, 12), [1, 2, 3], ((0, 0.35), (0, 0.35), (0, 0.35)), None),
        ("BM-05b-UTM-LZW", "utm10n_2k_lzw_p3.tif", (652, 1583, 12), [1], ((0, 0.35),), cm_viridis),
        ("BM-05c-Albers", "albers5070_2k_zstd_p3.tif", (662, 1595, 12), [1], ((0, 1000),), cm_viridis),
    ]
    for cid, fname, (x, y, z), bidx, rsc, cm in proj_cases:
        fpath = str(FIXTURES / fname)
        for mode, cache_mb, iters in [("cold", 0, 20), ("warm", 512, 40)]:
            with rasterio.Env(GDAL_CACHEMAX=cache_mb):
                with RioReader(fpath) as src:
                    for _ in range(3):
                        im = src.tile(x, y, z, indexes=bidx, resampling_method="bilinear")
                        im.rescale(in_range=rsc)
                        _ = im.render(img_format="PNG", colormap=cm)
                    samples = []
                    for _ in range(iters):
                        t0 = time.perf_counter()
                        im = src.tile(x, y, z, indexes=bidx, resampling_method="bilinear")
                        im.rescale(in_range=rsc)
                        _ = im.render(img_format="PNG", colormap=cm)
                        samples.append(time.perf_counter() - t0)
            med, p99 = summarize_us(samples)
            print(f"{cid:20s} (GDAL {mode}): {med:7.1f} us")
            results.append({"id": f"{cid}-{mode}", "median_us": med, "p99_us": p99})

    # ------------------------------------------------------------------------
    # BM-06: SparseCoastline (32 mixed tiles)
    # ------------------------------------------------------------------------
    p_coast = str(FIXTURES / "coastal_sparse_4k_zstd_p3.tif")
    tiles_32 = [(x, y, 12) for y in range(1581, 1585) for x in range(654, 662)]
    with rasterio.Env(GDAL_CACHEMAX=512):
        with RioReader(p_coast) as src:
            for x, y, z in tiles_32:
                im = src.tile(x, y, z, resampling_method="bilinear")
                im.rescale(in_range=((0, 1000),))
                _ = im.render(img_format="PNG", colormap=cm_viridis)
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                for x, y, z in tiles_32:
                    im = src.tile(x, y, z, resampling_method="bilinear")
                    im.rescale(in_range=((0, 1000),))
                    _ = im.render(img_format="PNG", colormap=cm_viridis)
                samples.append((time.perf_counter() - t0) / 32.0)
    med, p99 = summarize_us(samples)
    print(f"BM-06 SparseCoastline (GDAL avg/tile): {med:7.1f} us")
    results.append({"id": "BM-06", "median_us": med, "p99_us": p99})

    # ------------------------------------------------------------------------
    # BM-07: PanBurst32 HTTP (TiTiler + uvicorn on loopback; 10 workers unless
    # COGMARK_TITILER_WORKERS is set, e.g. to the core count of a smaller host)
    # ------------------------------------------------------------------------
    titiler_app_path = RESULTS / "_titiler_app.py"
    titiler_app_path.write_text(
        "from fastapi import FastAPI\n"
        "from titiler.core.factory import TilerFactory\n"
        "app = FastAPI()\n"
        "cog = TilerFactory()\n"
        "app.include_router(cog.router)\n"
    )
    port = 18765
    env = os.environ.copy()
    env.update({
        "GDAL_CACHEMAX": "200",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": "536870912",
    })
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "_titiler_app:app",
            "--app-dir",
            str(RESULTS),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            os.environ.get("COGMARK_TITILER_WORKERS", "10"),
            "--log-level",
            "error",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for TiTiler to come up
        for _ in range(50):
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/openapi.json", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        async def run_http_burst(urls: list[str], rounds: int):
            limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
            async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
                # Warmup / cold burst
                t0 = time.perf_counter()
                resps = await asyncio.gather(*(client.get(u) for u in urls))
                assert all(r.status_code == 200 for r in resps), [r.status_code for r in resps[:3]]
                cold_ms = (time.perf_counter() - t0) * 1e3

                t1 = time.perf_counter()
                for _ in range(rounds):
                    resps = await asyncio.gather(*(client.get(u) for u in urls))
                    assert all(r.status_code == 200 for r in resps)
                elapsed_s = time.perf_counter() - t1
                qps = (rounds * len(urls)) / elapsed_s
                warm_ms = (elapsed_s * 1e3) / rounds
                return cold_ms, warm_ms, qps

        urls_merc = [
            f"http://127.0.0.1:{port}/tiles/WebMercatorQuad/12/{x}/{y}.png?url={p_merc}&rescale=0,1000&colormap_name=viridis&resampling=bilinear"
            for y in range(1581, 1585)
            for x in range(654, 662)
        ]
        cold_ms, warm_ms, qps = asyncio.run(run_http_burst(urls_merc, rounds=6))
        print(f"BM-07 PanBurst32 HTTP [TiTiler Mercator PNG]: cold_32={cold_ms:.1f} ms  warm_32={warm_ms:.1f} ms  ({qps:.1f} tiles/sec)")
        results.append({
            "id": "BM-07-HTTP-Mercator",
            "median_us": warm_ms * 1000.0,
            "extra": {"cold_32_ms": cold_ms, "warm_32_ms": warm_ms, "qps": qps},
        })

        p_sat = str(FIXTURES / "satellite_utm10n_rgb_zstd_p3.tif")
        urls_sat = [
            f"http://127.0.0.1:{port}/tiles/WebMercatorQuad/13/{x}/{y}.png?url={p_sat}&bidx=1&bidx=2&bidx=3&rescale=0,0.35&resampling=bilinear"
            for y in range(3164, 3168)
            for x in range(1301, 1309)
        ]
        sc_ms, sw_ms, sqps = asyncio.run(run_http_burst(urls_sat, rounds=4))
        print(f"BM-07 PanBurst32 HTTP [TiTiler Sat RGB PNG]:  cold_32={sc_ms:.1f} ms  warm_32={sw_ms:.1f} ms  ({sqps:.1f} tiles/sec)")
        results.append({
            "id": "BM-07-HTTP-SatRGB",
            "median_us": sw_ms * 1000.0,
            "extra": {"cold_32_ms": sc_ms, "warm_32_ms": sw_ms, "qps": sqps},
        })
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # ------------------------------------------------------------------------
    # BM-08: RemoteRangeRTT (GDAL /vsicurl/ against 20ms-RTT local Range server)
    # ------------------------------------------------------------------------
    file_bytes = Path(p_merc).read_bytes()
    stats_box = {"reqs": 0, "bytes": 0}

    class DelayedRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            stats_box["reqs"] += 1
            time.sleep(0.020)
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(file_bytes)))
            self.end_headers()

        def do_GET(self):
            stats_box["reqs"] += 1
            time.sleep(0.020)
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, b = rng[6:].split("-")
                s = int(a)
                e = min(int(b), len(file_bytes) - 1) if b else len(file_bytes) - 1
                chunk = file_bytes[s : e + 1]
                stats_box["bytes"] += len(chunk)
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(file_bytes)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                stats_box["bytes"] += len(file_bytes)
                self.send_response(200)
                self.send_header("Content-Length", str(len(file_bytes)))
                self.end_headers()
                self.wfile.write(file_bytes)

    class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), DelayedRangeHandler)
    srv_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv_port}/mercator.tif"
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
            VSI_CACHE="FALSE",
        ):
            t0 = time.perf_counter()
            with RioReader(url) as src:
                open_ms = (time.perf_counter() - t0) * 1e3
                open_reqs = stats_box["reqs"]
                t1 = time.perf_counter()
                im = src.tile(657, 1582, 12, resampling_method="bilinear")
                im.rescale(in_range=((0, 1000),))
                _ = im.render(img_format="PNG", colormap=cm_viridis)
                cold_tile_ms = (time.perf_counter() - t1) * 1e3
        total_reqs = stats_box["reqs"]
        total_bytes = stats_box["bytes"]
        print(
            f"BM-08 RemoteRangeRTT (GDAL /vsicurl/, 20ms RTT): open={open_ms:.1f}ms ({open_reqs} RTT)  "
            f"cold_tile={cold_tile_ms:.1f}ms ({total_reqs - open_reqs} tile RTTs, total_reqs={total_reqs}, {total_bytes/1024:.1f} KB)"
        )
        results.append({
            "id": "BM-08",
            "median_us": (open_ms + cold_tile_ms) * 1000.0,
            "extra": {
                "open_ms": open_ms,
                "open_reqs": open_reqs,
                "cold_tile_ms": cold_tile_ms,
                "tile_reqs": total_reqs - open_reqs,
                "total_reqs": total_reqs,
                "total_bytes": total_bytes,
            },
        })
    finally:
        srv.shutdown()

    # ------------------------------------------------------------------------
    # BM-09: Landsat C2 3-File uint16 RGB (warm), BM-10: OPERA RTC-S1 SAR-RGB (warm),
    # BM-11: Multi-Zoom Pyramid (z=5, 8, 10, 12, 14, 16)
    # ------------------------------------------------------------------------
    from rio_tiler.utils import render as rio_render
    if (FIXTURES / "landsat_c2_B4.tif").exists():
        with rasterio.Env(GDAL_CACHEMAX=512):
            with (
                RioReader(str(FIXTURES / "landsat_c2_B4.tif")) as r4,
                RioReader(str(FIXTURES / "landsat_c2_B3.tif")) as r3,
                RioReader(str(FIXTURES / "landsat_c2_B2.tif")) as r2,
            ):
                for _ in range(3):
                    a4 = r4.tile(652, 1583, 12, resampling_method="bilinear")
                    a3 = r3.tile(652, 1583, 12, resampling_method="bilinear")
                    a2 = r2.tile(652, 1583, 12, resampling_method="bilinear")
                    arr = np.stack([a4.data[0], a3.data[0], a2.data[0]], axis=0).astype(np.float32)
                    u8 = np.clip((arr - 7500.0) * (255.0 / 15000.0), 0, 255).astype(np.uint8)
                    _ = rio_render(u8, mask=a4.mask, img_format="PNG")
                samples = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    a4 = r4.tile(652, 1583, 12, resampling_method="bilinear")
                    a3 = r3.tile(652, 1583, 12, resampling_method="bilinear")
                    a2 = r2.tile(652, 1583, 12, resampling_method="bilinear")
                    arr = np.stack([a4.data[0], a3.data[0], a2.data[0]], axis=0).astype(np.float32)
                    u8 = np.clip((arr - 7500.0) * (255.0 / 15000.0), 0, 255).astype(np.uint8)
                    _ = rio_render(u8, mask=a4.mask, img_format="PNG")
                    samples.append(time.perf_counter() - t0)
                med, p99 = summarize_us(samples)
                print(f"BM-09 Landsat C2 3-File uint16 RGB (GDAL warm): median={med:7.1f} us")
                results.append({"id": "BM-09-LandsatC2-warm", "median_us": med, "p99_us": p99})

                for z, x, y in [(5, 5, 12), (8, 40, 98), (10, 163, 395), (12, 652, 1583), (14, 2608, 6332), (16, 10432, 25328)]:
                    samples = []
                    for _ in range(10):
                        t0 = time.perf_counter()
                        a4 = r4.tile(x, y, z, resampling_method="bilinear")
                        a3 = r3.tile(x, y, z, resampling_method="bilinear")
                        a2 = r2.tile(x, y, z, resampling_method="bilinear")
                        arr = np.stack([a4.data[0], a3.data[0], a2.data[0]], axis=0).astype(np.float32)
                        u8 = np.clip((arr - 7500.0) * (255.0 / 15000.0), 0, 255).astype(np.uint8)
                        _ = rio_render(u8, mask=a4.mask, img_format="PNG")
                        samples.append(time.perf_counter() - t0)
                    mz, pz = summarize_us(samples)
                    print(f"BM-11 MultiZoom Landsat C2 z={z:2d} (GDAL warm): median={mz:7.1f} us")
                    results.append({"id": f"BM-11-z{z}", "median_us": mz, "p99_us": pz})

            with (
                RioReader(str(FIXTURES / "opera_rtc_s1_VV.tif")) as rvv,
                RioReader(str(FIXTURES / "opera_rtc_s1_VH.tif")) as rvh,
            ):
                samples = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    a1 = rvv.tile(652, 1583, 12, resampling_method="bilinear")
                    a2 = rvh.tile(652, 1583, 12, resampling_method="bilinear")
                    vv = a1.data[0].astype(np.float32)
                    vh = a2.data[0].astype(np.float32)
                    vv_db = 10.0 * np.log10(np.maximum(vv, 1e-10))
                    vh_db = 10.0 * np.log10(np.maximum(vh, 1e-10))
                    r = np.clip((vv_db + 20.0) * (255.0 / 20.0), 0, 255).astype(np.uint8)
                    g = np.clip((vh_db + 25.0) * (255.0 / 20.0), 0, 255).astype(np.uint8)
                    b = np.clip((vv_db - vh_db) * (255.0 / 15.0), 0, 255).astype(np.uint8)
                    _ = rio_render(np.stack([r, g, b], axis=0), mask=a1.mask, img_format="PNG")
                    samples.append(time.perf_counter() - t0)
                med, p99 = summarize_us(samples)
                print(f"BM-10 OPERA RTC-S1 Dual-Pol SAR-RGB (GDAL warm): median={med:7.1f} us")
                results.append({"id": "BM-10-OperaSAR-RGB-warm", "median_us": med, "p99_us": p99})

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GDAL / rio-tiler / TiTiler benchmark harness and pixel-accuracy parity gate."
    )
    parser.add_argument(
        "--parity-only",
        action="store_true",
        help="Run only the pixel parity gate and exit without running GDAL/TiTiler benchmarks.",
    )
    parser.add_argument(
        "--parity-dir",
        type=Path,
        default=PARITY_DIR,
        help="Directory containing cogmark parity dumps (default: benches/results/parity).",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=FIXTURES,
        help="Directory containing benchmark COG fixtures (default: benches/fixtures).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS,
        help="Directory to write gdal_results.json (default: benches/results).",
    )
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    parity, parity_failures = verify_parity(
        parity_dir=args.parity_dir,
        fixtures_dir=args.fixtures_dir,
    )
    if parity_failures:
        print(f"\nParity gate FAILED ({len(parity_failures)} failure(s)):", file=sys.stderr)
        for failure in parity_failures:
            print(f"  - {failure}", file=sys.stderr)
        out = {"parity": parity, "parity_failures": parity_failures, "gdal": []}
        (args.results_dir / "gdal_results.json").write_text(json.dumps(out, indent=2))
        return 1

    if args.parity_only:
        print("\nParity gate PASSED.")
        return 0

    gdal_results = run_gdal_benchmarks()
    out = {"parity": parity, "parity_failures": [], "gdal": gdal_results}
    (args.results_dir / "gdal_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved GDAL results to {args.results_dir / 'gdal_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
