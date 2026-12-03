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
import sys
from pathlib import Path
import numpy as np
from rio_tiler.io import Reader
from rio_tiler.colormap import cmap as rio_cmap


REQUIRED_FIXTURES = (
    ("oracle_extra", "palette_u8.tif"),
    ("parity_corpus", "meta_landsat_scale_offset.tif"),
    ("parity_corpus", "layout_4band_rgbn_u16.tif"),
    ("parity_corpus", "dtype_uint8.tif"),
    ("parity_corpus", "layout_rgb_pixel_u8.tif"),
)

CUSTOM_INTERVAL_CMAP = [
    [[0, 100], [255, 0, 0, 255]],
    [[100, 150], [0, 255, 0, 255]],
    [[150, 200], [0, 0, 255, 255]],
    [[200, 256], [255, 255, 0, 255]],
]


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


def apply_interval_colormap(band: np.ndarray, mask: np.ndarray, intervals) -> np.ndarray:
    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    valid = (mask > 0) & np.isfinite(band)
    for (lo, hi), color in intervals:
        hit = valid & (band >= lo) & (band < hi)
        rgba[hit] = np.array(color, dtype=np.uint8)
    return rgba


def apply_gamma_rgb(rgba: np.ndarray, gamma: float) -> np.ndarray:
    out = rgba.copy()
    # Match rio-tiler / cogzilla-kernel `scale_dtype` truncation: `(x ** (1/gamma) * 255) as u8`.
    lut = (((np.arange(256, dtype=np.float64) / 255.0) ** (1.0 / gamma)) * 255.0).clip(0, 255).astype(np.uint8)
    out[:, :, 0] = lut[out[:, :, 0]]
    out[:, :, 1] = lut[out[:, :, 1]]
    out[:, :, 2] = lut[out[:, :, 2]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-dir", default="benches/fixtures")
    ap.add_argument("--out-dir", default="/tmp/cogzilla-wasm-chrome-oracles")
    args = ap.parse_args()

    fixtures_dir = Path(args.fixtures_dir).resolve()
    corpus_dir = fixtures_dir / "parity_corpus"
    extra_dir = fixtures_dir / "oracle_extra"

    corpus_files = sorted(corpus_dir.glob("*.tif")) if corpus_dir.is_dir() else []
    if not corpus_files:
        print(f"ERROR: parity_corpus is empty or missing under {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    missing_required = [
        f"{sub}/{name}"
        for sub, name in REQUIRED_FIXTURES
        if not (fixtures_dir / sub / name).is_file()
    ]
    if missing_required:
        print(f"ERROR: missing required fixtures under {fixtures_dir}: {', '.join(missing_required)}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_names = ["palette_u8.tif", "mosaic_high_f32.tif", "landsat_c2_B3_2x.tif"]
    files = corpus_files + [
        extra_dir / name
        for name in extra_names
        if (extra_dir / name).is_file()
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
            picked_tiles = pick_tiles(meta)

            # Embedded-palette COGs test WASM's default options (auto-Nearest embedded palette).
            resamps = ("nearest",) if (has_colormap and ds.count == 1) else ("nearest", "bilinear")

            for t in picked_tiles:
                z, x, y = t["z"], t["x"], t["y"]
                for resamp in resamps:
                    img = src.tile(
                        x, y, z,
                        tilesize=256,
                        resampling_method=resamp,
                        reproject_method=resamp,
                    )
                    data, mask = img.data, img.mask
                    exact = False
                    if has_colormap and ds.count == 1:
                        arr, m = img.apply_colormap(ds.colormap(1))
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(arr, (1, 2, 0))
                        rgba[:, :, 3] = m
                        # Empty options object verifies auto-Nearest embedded palette default.
                        wasm_opts = {}
                        exact = (t["role"] == "interior")
                    elif ds.count >= 3 and ds.dtypes[0] == "uint8":
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(data[:3].astype(np.uint8), (1, 2, 0))
                        rgba[:, :, 3] = (
                            data[3].astype(np.uint8)
                            if ds.count >= 4 and data.shape[0] >= 4 and str(ds.colorinterp[3].name).lower() == "alpha"
                            else mask.astype(np.uint8)
                        )
                        wasm_opts = {"reproject": resamp}
                        comp = str(ds.compression.name).lower() if ds.compression else ""
                        exact = (resamp == "nearest" and t["role"] == "interior" and comp != "jpeg")
                    elif ds.count >= 3:
                        valid = data[0][mask > 0]
                        lo = round(float(np.nanpercentile(valid, 2)), 2) if valid.size else 0.0
                        hi = round(float(np.nanpercentile(valid, 98)), 2) if valid.size else 255.0
                        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                            lo, hi = 0.0, 255.0
                        img.rescale(in_range=((lo, hi),), out_range=((0, 255),))
                        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                        rgba[:, :, :3] = np.transpose(img.data[:3].astype(np.uint8), (1, 2, 0))
                        rgba[:, :, 3] = img.mask.astype(np.uint8)
                        wasm_opts = {"reproject": resamp, "rescale": [lo, hi], "bands": [1, 2, 3]}
                    else:
                        valid = data[0][mask > 0]
                        valid = valid[np.isfinite(valid)]
                        lo = round(float(np.percentile(valid, 2)), 2) if valid.size else 0.0
                        hi = round(float(np.percentile(valid, 98)), 2) if valid.size else 1000.0
                        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                            lo, hi = 0.0, 1000.0
                        img.rescale(in_range=((lo, hi),), out_range=((0, 255),))
                        arr, m = img.apply_colormap(viridis)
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
                        "exact": exact,
                    })

            # Feature oracle cases on the interior tile of specific fixtures
            interior = picked_tiles[0]
            iz, ix, iy = interior["z"], interior["x"], interior["y"]

            # Feature 1: COG unscale: true on meta_landsat_scale_offset.tif
            if path.name == "meta_landsat_scale_offset.tif":
                img_u = src.tile(
                    ix, iy, iz,
                    tilesize=256,
                    resampling_method="nearest",
                    reproject_method="nearest",
                    unscale=True,
                )
                vu = img_u.data[0][img_u.mask > 0]
                vu = vu[np.isfinite(vu)]
                lo = round(float(np.percentile(vu, 2)), 4)
                hi = round(float(np.percentile(vu, 98)), 4)
                img_u.rescale(in_range=((lo, hi),), out_range=((0, 255),))
                arr, m = img_u.apply_colormap(viridis)
                rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                rgba[:, :, :3] = np.transpose(arr, (1, 2, 0))
                rgba[:, :, 3] = m
                rgba_file = f"{slug}__feature_unscale.rgba"
                (out_dir / rgba_file).write_bytes(rgba.tobytes())
                entry["tiles"].append({
                    "role": "feature_unscale",
                    "z": iz,
                    "x": ix,
                    "y": iy,
                    "resamp": "nearest",
                    "wasm_opts": {"reproject": "nearest", "unscale": True, "rescale": [lo, hi], "colormap": "viridis"},
                    "rgba_file": rgba_file,
                    "exact": False,
                })

            # Feature 2 & 4: nodata override + custom_colormap JSON on 1-band uint8 COG
            if path.name == "dtype_uint8.tif":
                # Feature 2: nodata override (125 is the mode pixel value in the interior tile)
                img_nd = src.tile(
                    ix, iy, iz,
                    tilesize=256,
                    resampling_method="nearest",
                    reproject_method="nearest",
                    nodata=125,
                )
                img_nd.rescale(in_range=((50, 230),), out_range=((0, 255),))
                arr, m = img_nd.apply_colormap(viridis)
                rgba = np.zeros((256, 256, 4), dtype=np.uint8)
                rgba[:, :, :3] = np.transpose(arr, (1, 2, 0))
                rgba[:, :, 3] = m
                rgba_file = f"{slug}__feature_nodata.rgba"
                (out_dir / rgba_file).write_bytes(rgba.tobytes())
                entry["tiles"].append({
                    "role": "feature_nodata",
                    "z": iz,
                    "x": ix,
                    "y": iy,
                    "resamp": "nearest",
                    "wasm_opts": {"reproject": "nearest", "nodata": 125, "rescale": [50, 230], "colormap": "viridis"},
                    "rgba_file": rgba_file,
                    "exact": False,
                })

                # Feature 4: custom_colormap JSON (interval colormap) on 1-band COG
                img_cm = src.tile(
                    ix, iy, iz,
                    tilesize=256,
                    resampling_method="nearest",
                    reproject_method="nearest",
                )
                rgba_cm = apply_interval_colormap(img_cm.data[0].astype(np.float32), img_cm.mask, CUSTOM_INTERVAL_CMAP)
                rgba_file = f"{slug}__feature_custom_colormap.rgba"
                (out_dir / rgba_file).write_bytes(rgba_cm.tobytes())
                entry["tiles"].append({
                    "role": "feature_custom_colormap",
                    "z": iz,
                    "x": ix,
                    "y": iy,
                    "resamp": "nearest",
                    "wasm_opts": {
                        "reproject": "nearest",
                        "custom_colormap": json.dumps(CUSTOM_INTERVAL_CMAP),
                    },
                    "rgba_file": rgba_file,
                    "exact": True,
                })

            # Feature 3: color_formula "Gamma RGB 1.5" on 3-band uint8 RGB COG
            if path.name == "layout_rgb_pixel_u8.tif":
                img_g = src.tile(
                    ix, iy, iz,
                    tilesize=256,
                    resampling_method="nearest",
                    reproject_method="nearest",
                )
                rgba_base = np.zeros((256, 256, 4), dtype=np.uint8)
                rgba_base[:, :, :3] = np.transpose(img_g.data[:3].astype(np.uint8), (1, 2, 0))
                rgba_base[:, :, 3] = img_g.mask.astype(np.uint8)
                rgba_gamma = apply_gamma_rgb(rgba_base, 1.5)
                # Sanity-check that gamma transform actually changed pixel values
                assert not np.array_equal(rgba_base[:, :, :3], rgba_gamma[:, :, :3]), "Gamma transform was a no-op"
                rgba_file = f"{slug}__feature_color_formula.rgba"
                (out_dir / rgba_file).write_bytes(rgba_gamma.tobytes())
                entry["tiles"].append({
                    "role": "feature_color_formula",
                    "z": iz,
                    "x": ix,
                    "y": iy,
                    "resamp": "nearest",
                    "wasm_opts": {"reproject": "nearest", "color_formula": "Gamma RGB 1.5"},
                    "rgba_file": rgba_file,
                    "exact": True,
                })

        manifest.append(entry)

    if not manifest:
        print("ERROR: generated empty manifest", file=sys.stderr)
        sys.exit(1)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(manifest)} COG oracles ({sum(len(e['tiles']) for e in manifest)} tiles) -> {out_dir}")


if __name__ == "__main__":
    main()
