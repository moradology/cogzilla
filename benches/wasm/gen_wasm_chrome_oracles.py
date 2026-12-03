#!/usr/bin/env python3
"""
Generate GDAL / PROJ / rio-tiler ground-truth oracles for `benches/wasm/e2e_wasm_chrome_oracle.mjs`.

Requires `rasterio`, `rio-tiler`, `morecantile`, and `numpy` (available in `benches/.venv`).

Usage:
    benches/.venv/bin/python benches/wasm/gen_wasm_chrome_oracles.py \
        --fixtures-dir benches/fixtures \
        --out-dir /tmp/cogzilla-wasm-chrome-oracles
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np
from rio_tiler.io import Reader
from rio_tiler.colormap import cmap as rio_cmap


def lonlat_to_tile(lon: float, lat: float, z: int):
    lat = max(-85.05112878, min(85.05112878, lat))
    lon = max(-179.999999, min(179.999999, lon))
    n = 2 ** z
    x = max(0, min(n - 1, int(math.floor((lon + 180.0) / 360.0 * n))))
    lat_rad = math.radians(lat)
    y = max(0, min(n - 1, int(math.floor((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n))))
    return x, y


def pick_tiles(meta):
    minx, miny, maxx, maxy = meta["bounds"]
    minz = max(0, int(meta["minzoom"]))
    maxz = max(minz, int(meta["maxzoom"]))
    z = min(maxz, max(minz, minz + 1))
    clamped_miny = max(-84.5, min(84.5, miny))
    clamped_maxy = max(-84.5, min(84.5, maxy))
    cx = (minx + maxx) / 2.0
    cy = (clamped_miny + clamped_maxy) / 2.0
    if cx > 180.0:
        cx -= 360.0
    ix, iy = lonlat_to_tile(cx, cy, z)
    ex, ey = lonlat_to_tile(minx if minx <= 180.0 else minx - 360.0, clamped_miny, z)
    tiles = [{"role": "interior", "z": z, "x": ix, "y": iy}]
    if (ex, ey) != (ix, iy):
        tiles.append({"role": "edge", "z": z, "x": ex, "y": ey})
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-dir", default="benches/fixtures")
    ap.add_argument("--out-dir", default="/tmp/cogzilla-wasm-chrome-oracles")
    args = ap.parse_args()

    fixtures_dir = Path(args.fixtures_dir).resolve()
    corpus_dir = fixtures_dir / "parity_corpus"
    extra_dir = fixtures_dir / "oracle_extra"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(corpus_dir.glob("*.tif")) + [
        extra_dir / name
        for name in ["palette_u8.tif", "mosaic_high_f32.tif", "landsat_c2_B3_2x.tif"]
        if (extra_dir / name).exists()
    ]

    viridis = rio_cmap.get("viridis")
    manifest = []

    for path in files:
        key = f"{path.parent.name}/{path.name}"
        slug = key.replace("/", "__").replace(".tif", "")
        entry = {"key": key, "slug": slug, "path": str(path), "tiles": []}
        with Reader(str(path)) as src:
            ds = src.dataset
            wgs84_bounds = src.get_geographic_bounds("epsg:4326")
            try:
                has_colormap = bool(ds.colormap(1))
            except ValueError:
                has_colormap = False

            meta = {
                "bounds": [float(v) for v in wgs84_bounds],
                "minzoom": int(src.minzoom),
                "maxzoom": int(src.maxzoom),
                "band_count": int(ds.count),
                "dtype": str(ds.dtypes[0]),
                "width": int(ds.width),
                "height": int(ds.height),
                "crs": str(ds.crs) if ds.crs else None,
            }
            entry["meta"] = meta

            for t in pick_tiles(meta):
                z, x, y = t["z"], t["x"], t["y"]
                for resamp in ("nearest", "bilinear"):
                    img = src.tile(x, y, z, tilesize=256, resampling_method=resamp)
                    data, mask = img.data, img.mask
                    if has_colormap and ds.count == 1:
                        arr, m = img.apply_colormap(ds.colormap(1))
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(arr, (1, 2, 0))
                        rgba[:, :, 3] = m
                        wasm_opts = {"reproject": resamp}
                    elif ds.count >= 3 and ds.dtypes[0] == "uint8":
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(data[:3].astype(np.uint8), (1, 2, 0))
                        rgba[:, :, 3] = (
                            data[3].astype(np.uint8)
                            if ds.count >= 4 and data.shape[0] >= 4 and str(ds.colorinterp[3].name).lower() == "alpha"
                            else mask.astype(np.uint8)
                        )
                        wasm_opts = {"reproject": resamp}
                    elif ds.count >= 3:
                        valid = data[0][mask > 0]
                        lo = round(float(np.nanpercentile(valid, 2)), 2) if valid.size else 0.0
                        hi = round(float(np.nanpercentile(valid, 98)), 2) if valid.size else 255.0
                        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                            lo, hi = 0.0, 255.0
                        img_c = src.tile(x, y, z, tilesize=256, resampling_method=resamp)
                        img_c.rescale(in_range=((lo, hi),), out_range=((0, 255),))
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(img_c.data[:3].astype(np.uint8), (1, 2, 0))
                        rgba[:, :, 3] = img_c.mask.astype(np.uint8)
                        wasm_opts = {"reproject": resamp, "rescale": [lo, hi], "bands": [1, 2, 3]}
                    else:
                        valid = data[0][mask > 0]
                        valid = valid[np.isfinite(valid)]
                        lo = round(float(np.percentile(valid, 2)), 2) if valid.size else 0.0
                        hi = round(float(np.percentile(valid, 98)), 2) if valid.size else 1000.0
                        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                            lo, hi = 0.0, 1000.0
                        img_c = src.tile(x, y, z, tilesize=256, resampling_method=resamp)
                        img_c.rescale(in_range=((lo, hi),), out_range=((0, 255),))
                        arr, m = img_c.apply_colormap(viridis)
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(arr, (1, 2, 0))
                        rgba[:, :, 3] = m
                        wasm_opts = {"reproject": resamp, "rescale": [lo, hi], "colormap": "viridis"}

                    rgba_file = f"{slug}__{t['role']}__{resamp}.rgba"
                    (out_dir / rgba_file).write_bytes(rgba.tobytes())
                    entry["tiles"].append({
                        "role": t["role"],
                        "z": z,
                        "x": x,
                        "y": y,
                        "resamp": resamp,
                        "wasm_opts": wasm_opts,
                        "rgba_file": rgba_file,
                    })
        manifest.append(entry)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(manifest)} COG oracles ({sum(len(e['tiles']) for e in manifest)} tiles) -> {out_dir}")


if __name__ == "__main__":
    main()
