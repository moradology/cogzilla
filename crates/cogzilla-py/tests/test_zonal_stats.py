"""Native pixel coverage and empty-zone schema across reader backends (#3228)."""

import json

import numpy as np
import pytest

import cogzilla

rasterio = pytest.importorskip("rasterio")
Affine = rasterio.Affine
READERS = ["cog", "stac", "mosaic", "zarr"]


def _reader(tmp_path, kind, transform, bands=1, selection="first"):
    pixels = np.array([[1, 7], [1, 7]], dtype="<i2")
    if kind == "zarr":
        root = tmp_path / "cells.zarr"
        metadata = {".zgroup": {"zarr_format": 2}, ".zattrs": {}}
        for name, dims, values in [
            ("x", ["x"], transform.c + transform.a * np.array([0.5, 1.5])),
            ("y", ["y"], transform.f + transform.e * np.array([0.5, 1.5])),
            ("cells", ["y", "x"], pixels),
        ]:
            (root / name).mkdir(parents=True)
            metadata[f"{name}/.zarray"] = {
                "zarr_format": 2, "shape": values.shape, "chunks": values.shape,
                "dtype": values.dtype.str, "compressor": None, "fill_value": None,
                "order": "C", "filters": None,
            }
            metadata[f"{name}/.zattrs"] = {"_ARRAY_DIMENSIONS": dims}
            (root / name / ".".join(["0"] * values.ndim)).write_bytes(values.tobytes())
        metadata["x/.zattrs"]["standard_name"] = "longitude"
        metadata["y/.zattrs"]["standard_name"] = "latitude"
        (root / ".zmetadata").write_text(json.dumps({
            "zarr_consolidated_format": 1, "metadata": metadata,
        }))
        return cogzilla.open_zarr(root, variable="cells")

    path = tmp_path / "cells.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=bands,
                       dtype="int16", crs="EPSG:4326", transform=transform) as ds:
        for band in range(1, bands + 1):
            ds.write(pixels * band, band)
        bounds = list(ds.bounds)
    if kind == "cog":
        return cogzilla.open_cog(path)
    if kind == "stac":
        return cogzilla.open_stac({
            "type": "Feature", "id": "cells", "bbox": bounds,
            "assets": {"data": {"href": str(path)}},
        }, assets=["data"])
    catalog = tmp_path / "mosaic.json"
    catalog.write_text(json.dumps({
        "mosaicjson": "0.0.3", "version": "1.0.0", "minzoom": 1,
        "maxzoom": 4, "quadkey_zoom": 1, "tiles": {"1": [str(path)]},
    }))
    return cogzilla.open_mosaic(catalog, pixel_selection=selection)


def _polygon(*corners):
    return {"type": "Polygon", "coordinates": [[*corners, corners[0]]]}


@pytest.mark.parametrize("kind", READERS)
def test_zonal_stats_clips_before_max_size(tmp_path, kind):
    step = 1 / 1024
    reader = _reader(tmp_path, kind, Affine(step, 0, 10, 0, -step, 12))
    bottom = 12 - 2 * step
    polygon = _polygon((10, bottom), (14, bottom), (14, 12), (10, 12))
    for cap in (0, 1024, 2048):
        row, = reader.zonal_stats(polygon, stats=["count", "sum"], exact=True,
                                  resampling="nearest", max_size=cap).to_dicts()
        assert (row["count"], row["sum"]) == pytest.approx((4, 16)), cap


@pytest.mark.parametrize("kind", ["cog", "stac", "mosaic"])
def test_zonal_stats_rotated_native_cells(tmp_path, kind):
    reader = _reader(tmp_path, kind, Affine(1, 0.5, 10, 0.5, -1, 12))
    footprint = _polygon((12, 13), (13, 11), (11, 10), (10, 12))
    # Right column only, so a correct total with transposed pixels cannot pass.
    right = _polygon((12, 13), (13, 11), (12, 10.5), (11, 12.5))
    # First column plus one quarter of the second in native pixel space.
    partial = _polygon((10, 12), (11.25, 12.625), (12.25, 10.625), (11, 10))
    for polygon, expected in [
        (footprint, (4, 16)), (right, (2, 14)), (partial, (2.5, 5.5)),
    ]:
        row, = reader.zonal_stats(polygon, stats=["count", "sum"]).to_dicts()
        assert (row["count"], row["sum"]) == pytest.approx(expected)


@pytest.mark.parametrize("kind,bands", [
    ("cog", 1), ("stac", 1), ("mosaic", 1), ("zarr", 1),
    ("cog", 2), ("stac", 2), ("mosaic", 2),
])
@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("default_bands", [True, False])
def test_zonal_stats_disjoint_feature(tmp_path, kind, bands, exact, default_bands):
    reader = _reader(tmp_path, kind, Affine(1, 0, 10, 0, -1, 12), bands)
    zones = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": x, "properties": {},
         "geometry": _polygon((x, 10), (x + 2, 10), (x + 2, 12), (x, 12))}
        for x in (10, 13, -12)
    ]}
    kwargs = {} if default_bands else {"bands": list(range(1, bands + 1))}
    rows = reader.zonal_stats(zones, stats=["count", "sum"], exact=exact, **kwargs).to_dicts()
    assert [row["id"] for row in rows] == [10, 13, -12]
    for band in range(1, bands + 1):
        prefix = "" if bands == 1 else f"b{band}_"
        assert [row[prefix + "count"] for row in rows] == [4, 0, 0]
        assert [row[prefix + "sum"] for row in rows] == [16 * band, 0, 0]
    if bands == 2:
        assert all("count" not in row for row in rows)


def test_zonal_stats_empty_mosaic_before_first_read(tmp_path):
    reader = _reader(tmp_path, "mosaic", Affine(1, 0, 10, 0, -1, 12), 2)
    outside = _polygon((-12, 10), (-10, 10), (-10, 12), (-12, 12))
    row, = reader.zonal_stats(outside, stats=["count"]).to_dicts()
    assert row["b1_count"] == row["b2_count"] == 0
    assert "count" not in row


@pytest.mark.parametrize("selection", ["count", "lastbandhigh"])
def test_zonal_stats_empty_mosaic_respects_reducer(tmp_path, selection):
    reader = _reader(tmp_path, "mosaic", Affine(1, 0, 10, 0, -1, 12), 2, selection)
    # A coarse catalog hit outside the TIFF and a miss outside the quadkey.
    for x in (10, 13, -12):
        polygon = _polygon((x, 10), (x + 2, 10), (x + 2, 12), (x, 12))
        row, = reader.zonal_stats(polygon, stats=["count"], bands=[1, 2]).to_dicts()
        assert row["count"] == (4 if x == 10 else 0)


@pytest.mark.parametrize("kind", ["cog", "stac"])
def test_zonal_stats_disjoint_still_validates_bands(tmp_path, kind):
    reader = _reader(tmp_path, kind, Affine(1, 0, 10, 0, -1, 12))
    outside = _polygon((13, 10), (15, 10), (15, 12), (13, 12))
    with pytest.raises(cogzilla.BadRequestError, match="band 99 out of range"):
        reader.zonal_stats(outside, bands=[99])
