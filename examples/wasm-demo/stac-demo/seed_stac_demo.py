#!/usr/bin/env python3
"""
Generate a reproducible seeded STAC collection of 5 overlapping, dated GDAL COGs
for testing STAC-backed WASM mosaics (`first` vs `p25` percentile compositing).

Scenes (collection `demo-puget-overlap`, WGS84):
  - scene-2026-06-01  [-122.6, 47.4, -122.0, 47.8]  RGB ( 20,  40, 200)  blue
  - scene-2026-06-08  [-122.6, 47.4, -122.0, 47.8]  RGB ( 40, 180,  60)  green
  - scene-2026-06-15  [-122.6, 47.4, -122.0, 47.8]  RGB (220, 180,  30)  amber
  - scene-2026-06-22  [-122.6, 47.4, -122.0, 47.8]  RGB (240, 240, 240)  bright white (newest, 100% overlap)
  - scene-2026-05-15  [-122.6, 47.4, -122.0, 47.6]  RGB (200,  40, 180)  magenta (May, south half)

Why these values:
  - In June 2026 over [-122.6, 47.4, -122.0, 47.8], `first` (newest-first) renders
    `scene-2026-06-22` -> RGB (240, 240, 240).
  - `p25` (25th percentile over all 4 overlapping scenes) renders a clearly darker,
    colored pixel (~(35, 145, 52) / distinct per channel from 240,240,240), proving
    all 4 overlapping scenes reached WASM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

COLLECTION_ID = "demo-puget-overlap"
FULL_BBOX = [-122.6, 47.4, -122.0, 47.8]
SOUTH_BBOX = [-122.6, 47.4, -122.0, 47.6]

SCENES = [
    {
        "id": "scene-2026-06-01",
        "datetime": "2026-06-01T18:00:00Z",
        "bbox": FULL_BBOX,
        "rgb": (20, 40, 200),
        "cloud_cover": 5.0,
    },
    {
        "id": "scene-2026-06-08",
        "datetime": "2026-06-08T18:00:00Z",
        "bbox": FULL_BBOX,
        "rgb": (40, 180, 60),
        "cloud_cover": 10.0,
    },
    {
        "id": "scene-2026-06-15",
        "datetime": "2026-06-15T18:00:00Z",
        "bbox": FULL_BBOX,
        "rgb": (220, 180, 30),
        "cloud_cover": 25.0,
    },
    {
        "id": "scene-2026-06-22",
        "datetime": "2026-06-22T18:00:00Z",
        "bbox": FULL_BBOX,
        "rgb": (240, 240, 240),
        "cloud_cover": 95.0,
    },
    {
        "id": "scene-2026-05-15",
        "datetime": "2026-05-15T18:00:00Z",
        "bbox": SOUTH_BBOX,
        "rgb": (200, 40, 180),
        "cloud_cover": 15.0,
    },
]


def bbox_polygon(bbox: list[float]) -> dict:
    w, s, e, n = bbox
    return {
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
    }


def write_cog(path: Path, bbox: list[float], rgb: tuple[int, int, int]) -> None:
    width, height = 512, 512
    data = np.empty((3, height, width), dtype=np.uint8)
    for idx, val in enumerate(rgb):
        data[idx, :, :] = val
    transform = from_bounds(*bbox, width, height)
    profile = {
        "driver": "COG",
        "dtype": "uint8",
        "count": 3,
        "width": width,
        "height": height,
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "DEFLATE",
        "blocksize": 256,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed overlapping COGs + STAC items.json")
    default_dir = Path(__file__).resolve().parent
    parser.add_argument("--cogs-dir", type=Path, default=default_dir / "cogs")
    parser.add_argument("--items-out", type=Path, default=default_dir / "items.json")
    parser.add_argument("--cogs-base-url", default="/cogs")
    args = parser.parse_args()

    args.cogs_dir.mkdir(parents=True, exist_ok=True)
    base = args.cogs_base_url.rstrip("/")

    features = []
    for sc in SCENES:
        cog_name = f"{sc['id']}.tif"
        write_cog(args.cogs_dir / cog_name, sc["bbox"], sc["rgb"])
        features.append(
            {
                "type": "Feature",
                "stac_version": "1.0.0",
                "id": sc["id"],
                "collection": COLLECTION_ID,
                "bbox": sc["bbox"],
                "geometry": bbox_polygon(sc["bbox"]),
                "properties": {
                    "datetime": sc["datetime"],
                    "eo:cloud_cover": sc["cloud_cover"],
                },
                "assets": {
                    "visual": {
                        "href": f"{base}/{cog_name}",
                        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                        "roles": ["visual", "data"],
                    },
                    "broken": {
                        "href": f"{base}/does-not-exist-{sc['id']}.tif",
                        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                    },
                },
            }
        )

    catalog = {
        "type": "FeatureCollection",
        "numberMatched": len(features),
        "numberReturned": len(features),
        "features": features,
    }
    args.items_out.parent.mkdir(parents=True, exist_ok=True)
    args.items_out.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(features)} COGs in {args.cogs_dir} and STAC catalog {args.items_out}")


if __name__ == "__main__":
    main()
