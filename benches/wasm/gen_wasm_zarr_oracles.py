#!/usr/bin/env python3
"""
Generate Zarr v2 / v3 / sharded / CF-scaled / nodata / custom-colormap stores & ground-truth oracles
for `benches/wasm/e2e_wasm_zarr_chrome_oracle.mjs`.

Requires `zarr`, `xarray`, `rasterio`, `morecantile`, `rio-tiler`, `numcodecs`, `numpy`
(available in `benches/.venv`).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import zarr
import xarray as xr
import morecantile
import rasterio
from rasterio.warp import reproject, Resampling
from rio_tiler.colormap import cmap as rio_cmap
from numcodecs import GZip


SENTINEL_NAME = ".cogzilla-zarr-oracle-dir"

ZARR_CUSTOM_INTERVAL_CMAP = [
    [[0, 25], [255, 0, 0, 255]],
    [[25, 50], [0, 255, 0, 255]],
    [[50, 75], [0, 0, 255, 255]],
    [[75, 101], [255, 255, 0, 255]],
]


def cmap_rgba(arr, lo=0.0, hi=100.0):
    cm = rio_cmap.get("viridis")
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    idx = np.round(np.nan_to_num(norm, nan=0.0) * 255.0).astype(np.uint8)
    lut = np.zeros((256, 4), dtype=np.uint8)
    for k, v in cm.items():
        lut[int(k)] = v if len(v) == 4 else (*v, 255)
    rgba = lut[idx]
    rgba[:, :, 3] = np.where(np.isfinite(arr), 255, 0)
    return rgba


def interval_cmap_rgba(arr, intervals):
    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    valid = np.isfinite(arr)
    for (lo, hi), color in intervals:
        hit = valid & (arr >= lo) & (arr < hi)
        rgba[hit] = np.array(color, dtype=np.uint8)
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/cogzilla-wasm-zarr-oracles")
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    sentinel = out / SENTINEL_NAME
    if out.exists():
        if not out.is_dir():
            print(f"ERROR: --out-dir {out} exists and is not a directory", file=sys.stderr)
            sys.exit(1)
        has_entries = any(out.iterdir())
        if has_entries and not sentinel.is_file():
            print(
                f"ERROR: refusing to delete non-empty directory {out} without sentinel {SENTINEL_NAME}",
                file=sys.stderr,
            )
            sys.exit(1)
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("cogzilla-wasm-zarr-oracle-dir\n")

    wm = morecantile.tms.get("WebMercatorQuad")
    h, w = 256, 256
    lon_min, lon_max, lat_min, lat_max = -124.0, -120.0, 36.0, 40.0
    dx, dy = (lon_max - lon_min) / w, (lat_max - lat_min) / h
    lons = np.linspace(lon_min + dx / 2, lon_max - dx / 2, w, dtype=np.float64)
    lats_desc = np.linspace(lat_max - dy / 2, lat_min + dy / 2, h, dtype=np.float64)
    lats_asc = np.linspace(lat_min + dy / 2, lat_max - dy / 2, h, dtype=np.float64)
    yy, xx = np.meshgrid(np.linspace(0, 1, h, dtype=np.float32), np.linspace(0, 1, w, dtype=np.float32), indexing="ij")

    tile = wm.tile(-122.0, 38.0, 7)
    tb = wm.xy_bounds(tile)
    dst_tf = rasterio.transform.from_bounds(tb.left, tb.bottom, tb.right, tb.top, 256, 256)
    src_tf = rasterio.transform.from_bounds(lon_min, lat_min, lon_max, lat_max, w, h)

    def warp_float(arr_north_up):
        dst = np.full((256, 256), np.nan, dtype=np.float32)
        reproject(
            arr_north_up.astype(np.float32), dst,
            src_transform=src_tf, src_crs="EPSG:4326",
            dst_transform=dst_tf, dst_crs="EPSG:3857",
            resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan,
        )
        return dst

    def warp_oracle(arr_north_up, lo=0.0, hi=100.0):
        return cmap_rgba(warp_float(arr_north_up), lo, hi)

    cases = []

    # 1. Zarr v2 sparse 404 + CF time latest
    p1 = out / "v2_sparse.zarr"
    g1 = zarr.open_group(str(p1), mode="w", zarr_format=2)
    g1.create_array("time", data=np.array([0, 1, 2], dtype=np.int64), chunks=(3,)).attrs.update({"_ARRAY_DIMENSIONS": ["time"], "units": "days since 2026-01-01"})
    g1.create_array("latitude", data=lats_desc, chunks=(h,)).attrs.update({"_ARRAY_DIMENSIONS": ["latitude"], "units": "degrees_north"})
    g1.create_array("longitude", data=lons, chunks=(w,)).attrs.update({"_ARRAY_DIMENSIONS": ["longitude"], "units": "degrees_east"})
    d1 = np.stack([10.0 + 20.0 * xx, 40.0 + 20.0 * xx, 65.0 + 25.0 * xx + 10.0 * yy], axis=0).astype(np.float32)
    g1.create_array("temp", data=d1, chunks=(1, 128, 128), fill_value=-9999.0).attrs["_ARRAY_DIMENSIONS"] = ["time", "latitude", "longitude"]
    zarr.consolidate_metadata(str(p1))
    (p1 / "temp" / "2.1.1").unlink()
    d1_sp = d1[2].copy()
    d1_sp[128:, 128:] = np.nan
    (out / "v2_sparse.rgba").write_bytes(warp_oracle(d1_sp).tobytes())
    cases.append({
        "name": "v2_sparse_404_latest",
        "store": "v2_sparse.zarr",
        "variable": "temp",
        "opts": {"variable": "temp", "sel": ["time=latest"], "rescale": [0, 100], "colormap": "viridis", "reproject": "nearest"},
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_sparse.rgba",
        "chunk503": "v2_sparse.zarr/temp/2.0.0",
    })

    # 2. Zarr v2 ascending latitude (south -> north)
    p2 = out / "v2_asc_lat.zarr"
    g2 = zarr.open_group(str(p2), mode="w", zarr_format=2)
    g2.create_array("latitude", data=lats_asc, chunks=(h,)).attrs.update({"_ARRAY_DIMENSIONS": ["latitude"], "units": "degrees_north"})
    g2.create_array("longitude", data=lons, chunks=(w,)).attrs.update({"_ARRAY_DIMENSIONS": ["longitude"], "units": "degrees_east"})
    d2 = (10.0 + 80.0 * yy + 5.0 * xx).astype(np.float32)
    g2.create_array("temp", data=d2, chunks=(128, 128), fill_value=-9999.0).attrs["_ARRAY_DIMENSIONS"] = ["latitude", "longitude"]
    zarr.consolidate_metadata(str(p2))
    (out / "v2_asc_lat.rgba").write_bytes(warp_oracle(np.flipud(d2)).tobytes())
    cases.append({
        "name": "v2_ascending_lat",
        "store": "v2_asc_lat.zarr",
        "variable": "temp",
        "opts": {"variable": "temp", "sel": [], "rescale": [0, 100], "colormap": "viridis", "reproject": "nearest"},
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_asc_lat.rgba",
    })

    # 3. Zarr v2 CF-packed int16 (scale_factor + add_offset + gzip + _FillValue region) vs xarray
    p3 = out / "v2_cf_scaled.zarr"
    g3 = zarr.open_group(str(p3), mode="w", zarr_format=2)
    g3.create_array("latitude", data=lats_desc, chunks=(h,)).attrs.update({"_ARRAY_DIMENSIONS": ["latitude"], "units": "degrees_north"})
    g3.create_array("longitude", data=lons, chunks=(w,)).attrs.update({"_ARRAY_DIMENSIONS": ["longitude"], "units": "degrees_east"})
    raw_i16 = np.round(500.0 + 3000.0 * xx + 500.0 * yy).astype(np.int16)
    # Place a _FillValue block inside the rendered tile footprint to verify alpha masking under unscale=True & False.
    raw_i16[112:160, 112:160] = -32767
    v3 = g3.create_array("t2m", data=raw_i16, chunks=(128, 128), fill_value=-32767, compressors=GZip(level=1))
    v3.attrs.update({"_ARRAY_DIMENSIONS": ["latitude", "longitude"], "scale_factor": 0.01, "add_offset": 273.15, "_FillValue": -32767})
    zarr.consolidate_metadata(str(p3))
    phys = xr.open_zarr(str(p3), consolidated=True)["t2m"].values.astype(np.float32)
    cf_scaled_rgba = warp_oracle(phys, 275.0, 315.0)
    assert np.any(cf_scaled_rgba[:, :, 3] == 0) and np.any(cf_scaled_rgba[:, :, 3] == 255), \
        "v2_cf_scaled oracle must contain both _FillValue transparent and opaque pixels"
    (out / "v2_cf_scaled.rgba").write_bytes(cf_scaled_rgba.tobytes())
    cases.append({
        "name": "v2_cf_scaled_gzip_unscale",
        "store": "v2_cf_scaled.zarr",
        "variable": "t2m",
        "opts": {"variable": "t2m", "sel": [], "unscale": True, "rescale": [275, 315], "colormap": "viridis", "reproject": "nearest"},
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_cf_scaled.rgba",
    })

    # 3b. Negative control: same store with unscale: False (raw packed values in [500, 4000], _FillValue still masked)
    raw_f32 = raw_i16.astype(np.float32)
    raw_f32[raw_i16 == -32767] = np.nan
    cf_raw_rgba = warp_oracle(raw_f32, 500.0, 4000.0)
    (out / "v2_cf_unscale_false.rgba").write_bytes(cf_raw_rgba.tobytes())
    cases.append({
        "name": "v2_cf_scaled_gzip_unscale_false_control",
        "store": "v2_cf_scaled.zarr",
        "variable": "t2m",
        "opts": {"variable": "t2m", "sel": [], "unscale": False, "rescale": [500, 4000], "colormap": "viridis", "reproject": "nearest"},
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_cf_unscale_false.rgba",
    })

    # 4. Zarr v3 sharded (EPSG:3857, int64 > 2^53)
    p4 = out / "v3_sharded.zarr"
    g4 = zarr.open_group(str(p4), mode="w", zarr_format=3)
    t8 = wm.tile(-122.0, 38.0, 8)
    tb8 = wm.xy_bounds(t8)
    dx8, dy8 = (tb8.right - tb8.left) / w, (tb8.top - tb8.bottom) / h
    base_ns = 1 << 53
    g4.create_array("time", data=np.array([base_ns, base_ns + 1], dtype=np.int64), chunks=(2,), dimension_names=["time"])
    g4.create_array("y", data=np.linspace(tb8.top - dy8 / 2, tb8.bottom + dy8 / 2, h), chunks=(h,), dimension_names=["y"]).attrs["standard_name"] = "projection_y_coordinate"
    g4.create_array("x", data=np.linspace(tb8.left + dx8 / 2, tb8.right - dx8 / 2, w), chunks=(w,), dimension_names=["x"]).attrs["standard_name"] = "projection_x_coordinate"
    sr = g4.create_array("spatial_ref", data=np.array(0, dtype=np.int32), chunks=())
    sr.attrs["crs_wkt"] = 'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","3857"]]'
    sr.attrs["spatial_ref"] = sr.attrs["crs_wkt"]
    d4 = np.stack([10.0 + 30.0 * xx, 60.0 + 30.0 * yy], axis=0).astype(np.float32)
    v4 = g4.create_array("var", data=d4, shards=(1, 256, 256), chunks=(1, 64, 64), dimension_names=["time", "y", "x"], fill_value=np.nan)
    v4.attrs["grid_mapping"] = "spatial_ref"
    zarr.consolidate_metadata(str(p4))
    (out / "v3_sharded.rgba").write_bytes(cmap_rgba(d4[1], 0.0, 100.0).tobytes())
    cases.append({
        "name": "v3_sharded_int64_gt_2pow53",
        "store": "v3_sharded.zarr",
        "variable": "var",
        "opts": {"variable": "var", "sel": ["time=latest"], "rescale": [0, 100], "colormap": "viridis", "reproject": "nearest"},
        "z": t8.z, "x": t8.x, "y": t8.y,
        "oracle": "v3_sharded.rgba",
    })

    # 5. Zarr nodata override (value -777.0 not declared as fill_value, masked via opts.nodata)
    p5 = out / "v2_nodata_override.zarr"
    g5 = zarr.open_group(str(p5), mode="w", zarr_format=2)
    g5.create_array("latitude", data=lats_desc, chunks=(h,)).attrs.update({"_ARRAY_DIMENSIONS": ["latitude"], "units": "degrees_north"})
    g5.create_array("longitude", data=lons, chunks=(w,)).attrs.update({"_ARRAY_DIMENSIONS": ["longitude"], "units": "degrees_east"})
    d5 = (15.0 + 70.0 * xx + 10.0 * yy).astype(np.float32)
    d5[104:164, 104:164] = -777.0
    g5.create_array("temp", data=d5, chunks=(128, 128), fill_value=np.nan).attrs["_ARRAY_DIMENSIONS"] = ["latitude", "longitude"]
    zarr.consolidate_metadata(str(p5))
    d5_masked = d5.copy()
    d5_masked[d5_masked == -777.0] = np.nan
    nodata_rgba = warp_oracle(d5_masked, 0.0, 100.0)
    assert np.any(nodata_rgba[:, :, 3] == 0) and np.any(nodata_rgba[:, :, 3] == 255), \
        "v2_nodata_override oracle must contain both masked and opaque pixels"
    (out / "v2_nodata_override.rgba").write_bytes(nodata_rgba.tobytes())
    cases.append({
        "name": "v2_nodata_override",
        "store": "v2_nodata_override.zarr",
        "variable": "temp",
        "opts": {"variable": "temp", "sel": [], "nodata": -777.0, "rescale": [0, 100], "colormap": "viridis", "reproject": "nearest"},
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_nodata_override.rgba",
    })

    # 6. Zarr custom_colormap JSON (interval colormap) on v2_asc_lat.zarr
    custom_cmap_rgba = interval_cmap_rgba(warp_float(np.flipud(d2)), ZARR_CUSTOM_INTERVAL_CMAP)
    (out / "v2_custom_colormap.rgba").write_bytes(custom_cmap_rgba.tobytes())
    cases.append({
        "name": "v2_custom_colormap_json",
        "store": "v2_asc_lat.zarr",
        "variable": "temp",
        "opts": {
            "variable": "temp",
            "sel": [],
            "custom_colormap": json.dumps(ZARR_CUSTOM_INTERVAL_CMAP),
            "reproject": "nearest",
        },
        "z": tile.z, "x": tile.x, "y": tile.y,
        "oracle": "v2_custom_colormap.rgba",
        "exact": True,
    })

    (out / "manifest.json").write_text(json.dumps(cases, indent=2))
    print(f"Generated {len(cases)} Zarr E2E oracles -> {out}")


if __name__ == "__main__":
    main()
