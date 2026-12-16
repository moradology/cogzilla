"""Focused pytest coverage for DatasetReader.point() and DatasetReader.statistics() (#957)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import cogzilla

_REQUIRED_BAND_STAT_KEYS = {
    "min",
    "max",
    "mean",
    "count",
    "sum",
    "std",
    "median",
    "majority",
    "minority",
    "unique",
    "valid_percent",
    "masked_pixels",
    "valid_pixels",
    "histogram",
}


def _make_multiband_cog_bytes(width: int = 16, height: int = 16) -> tuple[bytes, np.ndarray]:
    """Create a 3-band float32 EPSG:4326 COG over [0, 0, width, height]."""
    gbox = cogzilla.GeoBox.from_bbox(
        [0.0, 0.0, float(width), float(height)],
        crs="EPSG:4326",
        width=width,
        height=height,
    )
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    b1 = 10.0 + xs * 2.0 + ys
    b2 = 100.0 + xs * 3.0 + ys * 0.5
    b3 = 200.0 + xs + ys * 4.0
    cube = np.stack([b1, b2, b3], axis=0).astype(np.float32)
    arr = cogzilla.RasterArray.from_numpy(cube, gbox)
    cog_bytes = arr.to_cog_bytes(
        compression="none",
        predictor=1,
        tile_size=width,
        overviews=False,
    )
    return cog_bytes, cube


def _make_singleband_gradient_cog_bytes(width: int = 16, height: int = 16) -> tuple[bytes, np.ndarray]:
    """Create a 1-band float32 EPSG:4326 COG over [0, 0, width, height]."""
    gbox = cogzilla.GeoBox.from_bbox(
        [0.0, 0.0, float(width), float(height)],
        crs="EPSG:4326",
        width=width,
        height=height,
    )
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    plane = (20.0 + xs * 2.0 + ys * 1.5).astype(np.float32)
    cube = plane[np.newaxis, :, :]
    arr = cogzilla.RasterArray.from_numpy(cube, gbox)
    cog_bytes = arr.to_cog_bytes(
        compression="none",
        predictor=1,
        tile_size=width,
        overviews=False,
    )
    return cog_bytes, plane


def _write_temporal_zarr_v2_with_nan(zroot) -> None:
    """Write a 3D (time=2, y=4, x=4) Zarr v2 store with a NaN pixel in slice time=1."""
    for sub in ("time", "x", "y", "temp"):
        (zroot / sub).mkdir(parents=True, exist_ok=True)
    zmeta = {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {},
            "time/.zarray": {
                "zarr_format": 2,
                "shape": [2],
                "chunks": [2],
                "dtype": "<f8",
                "compressor": None,
                "fill_value": None,
                "order": "C",
                "filters": None,
            },
            "time/.zattrs": {"_ARRAY_DIMENSIONS": ["time"]},
            "x/.zarray": {
                "zarr_format": 2,
                "shape": [4],
                "chunks": [4],
                "dtype": "<f8",
                "compressor": None,
                "fill_value": None,
                "order": "C",
                "filters": None,
            },
            "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"},
            "y/.zarray": {
                "zarr_format": 2,
                "shape": [4],
                "chunks": [4],
                "dtype": "<f8",
                "compressor": None,
                "fill_value": None,
                "order": "C",
                "filters": None,
            },
            "y/.zattrs": {"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"},
            "temp/.zarray": {
                "zarr_format": 2,
                "shape": [2, 4, 4],
                "chunks": [2, 4, 4],
                "dtype": "<f4",
                "compressor": None,
                "fill_value": "NaN",
                "order": "C",
                "filters": None,
            },
            "temp/.zattrs": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]},
        },
    }
    (zroot / ".zmetadata").write_text(json.dumps(zmeta))
    (zroot / "time" / "0").write_bytes(np.array([0.0, 1.0], dtype="<f8").tobytes())
    (zroot / "x" / "0").write_bytes(np.array([0.5, 1.5, 2.5, 3.5], dtype="<f8").tobytes())
    (zroot / "y" / "0").write_bytes(np.array([3.5, 2.5, 1.5, 0.5], dtype="<f8").tobytes())

    slice0 = np.arange(10.0, 26.0, dtype="<f4")
    slice1 = np.array(
        [np.nan if i == 0 else 100.0 + 2.0 * i for i in range(16)],
        dtype="<f4",
    )
    (zroot / "temp" / "0.0.0").write_bytes(np.concatenate([slice0, slice1]).tobytes())


def test_cog_reader_point_and_statistics_multiband_and_options():
    """Verify CogReader.point() and CogReader.statistics() across bands, percentiles, histograms, and nodata."""
    cog_bytes, cube = _make_multiband_cog_bytes(16, 16)
    ds = cogzilla.open_cog(cog_bytes)

    # Pixel (col=5, row=3) -> lon=5.5, lat=16 - 3.5 = 12.5
    pt = ds.point(5.5, 12.5)
    assert pt["coordinates"] == pytest.approx([5.5, 12.5])
    assert pt["band_names"] == ["b1", "b2", "b3"]
    expected = [float(cube[b, 3, 5]) for b in range(3)]
    assert pt["values"] == pytest.approx(expected, abs=1e-4)

    # Nodata override masks the matching band value while keeping the other bands intact.
    pt_nd = ds.point(5.5, 12.5, nodata=expected[0])
    assert pt_nd["values"][0] is None
    assert pt_nd["values"][1] == pytest.approx(expected[1], abs=1e-4)
    assert pt_nd["values"][2] == pytest.approx(expected[2], abs=1e-4)

    # Out-of-bounds point raises OutOfBoundsError.
    with pytest.raises(cogzilla.OutOfBoundsError):
        ds.point(120.0, 60.0)

    # Default statistics() covers all 3 bands and exposes full BandStats schema.
    stats = ds.statistics()
    assert set(stats.keys()) == {"b1", "b2", "b3"}
    for idx, key in enumerate(("b1", "b2", "b3")):
        band_stats = stats[key]
        assert _REQUIRED_BAND_STAT_KEYS.issubset(band_stats.keys())
        assert "percentile_2" in band_stats
        assert "percentile_98" in band_stats
        plane = cube[idx]
        assert band_stats["min"] == pytest.approx(float(plane.min()), abs=1e-4)
        assert band_stats["max"] == pytest.approx(float(plane.max()), abs=1e-4)
        assert band_stats["mean"] == pytest.approx(float(plane.mean()), abs=1e-3)
        assert band_stats["valid_pixels"] == 256
        assert band_stats["masked_pixels"] == 0
        assert band_stats["valid_percent"] == pytest.approx(100.0)

    # Custom bands, percentiles, histogram_bins, max_size.
    custom = ds.statistics(
        bands=[2, 3],
        percentiles=[10.0, 50.0, 90.0],
        histogram_bins=5,
        max_size=16,
    )
    assert set(custom.keys()) == {"b2", "b3"}
    for key in ("b2", "b3"):
        bs = custom[key]
        assert "percentile_10" in bs
        assert "percentile_50" in bs
        assert "percentile_90" in bs
        counts, edges = bs["histogram"]
        assert len(counts) == 5
        assert len(edges) == 6

    # Custom nodata override masks matching pixels in statistics().
    nd_stats = ds.statistics(bands=[1], nodata=float(cube[0, 0, 0]))
    assert nd_stats["b1"]["masked_pixels"] >= 1
    assert nd_stats["b1"]["valid_percent"] < 100.0

    # Invalid resampling mode raises ValueError.
    with pytest.raises(ValueError):
        ds.statistics(resampling="not_a_resample_mode")


def test_all_readers_point_and_statistics_consistency(tmp_path):
    """Verify CogReader, StacReader, and MosaicReader agree on point() and statistics()."""
    cog_bytes, plane = _make_singleband_gradient_cog_bytes(16, 16)
    tif_path = tmp_path / "gradient.tif"
    tif_path.write_bytes(cog_bytes)

    ctx = cogzilla.Context(cache_mb=16)
    cog = cogzilla.open_cog(str(tif_path), ctx=ctx)
    stac = cogzilla.open_stac(
        {
            "type": "Feature",
            "id": "item-grad",
            "bbox": [0.0, 0.0, 16.0, 16.0],
            "assets": {"data": {"href": str(tif_path)}},
        },
        assets=["data"],
        ctx=ctx,
    )
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            [
                {
                    "id": "scene-grad",
                    "href": str(tif_path),
                    "bbox": [0.0, 0.0, 16.0, 16.0],
                    "assets": {"data": {"href": str(tif_path)}},
                }
            ]
        )
    )
    cat = cogzilla.open_catalog(str(cat_path), ctx=ctx)
    mosaic = cogzilla.MosaicReader(cat, assets=["data"], ctx=ctx)

    # Pixel (col=4, row=6) -> lon=4.5, lat=16 - 6.5 = 9.5
    expected_val = float(plane[6, 4])

    for reader in (cog, stac, mosaic):
        pt = reader.point(4.5, 9.5)
        assert pt["coordinates"] == pytest.approx([4.5, 9.5])
        assert pt["values"] == pytest.approx([expected_val], abs=1e-4)
        assert len(pt["band_names"]) == 1

        pt_masked = reader.point(4.5, 9.5, nodata=expected_val)
        assert pt_masked["values"] == [None]

        if isinstance(reader, cogzilla.MosaicReader):
            # MosaicReader returns a masked/None sample when no catalog scene covers the point.
            pt_oob = reader.point(120.0, 60.0)
            assert pt_oob["values"] == [None]
        else:
            with pytest.raises(cogzilla.OutOfBoundsError):
                reader.point(120.0, 60.0)

        stats = reader.statistics()
        assert len(stats) == 1
        band_stats = next(iter(stats.values()))
        assert _REQUIRED_BAND_STAT_KEYS.issubset(band_stats.keys())
        assert band_stats["min"] == pytest.approx(float(plane.min()), abs=1e-3)
        assert band_stats["max"] == pytest.approx(float(plane.max()), abs=1e-3)
        assert band_stats["mean"] == pytest.approx(float(plane.mean()), abs=1e-2)


def test_zarr_reader_point_and_statistics_options(tmp_path):
    """Verify ZarrReader.point() and ZarrReader.statistics() with NaN fill, percentiles, and OOB."""
    zroot = tmp_path / "temporal_nan.zarr"
    _write_temporal_zarr_v2_with_nan(zroot)

    ds = cogzilla.open_zarr(str(zroot), variable="temp", sel=["time=1"])

    # Top-left pixel (row=0, col=0) -> x=0.5, y=3.5 is NaN.
    pt_nan = ds.point(0.5, 3.5)
    assert pt_nan["values"] == [None]

    # Row=2 (y=1.5), col=2 (x=2.5) -> flat index 2*4 + 2 = 10 -> 100.0 + 2.0 * 10 = 120.0.
    pt_valid = ds.point(2.5, 1.5)
    assert pt_valid["coordinates"] == pytest.approx([2.5, 1.5])
    assert pt_valid["values"] == pytest.approx([120.0], abs=1e-4)
    assert pt_valid["band_names"] == ["b1"]

    with pytest.raises(cogzilla.OutOfBoundsError):
        ds.point(90.0, 45.0)

    stats = ds.statistics(percentiles=[25.0, 75.0], histogram_bins=4)
    assert "b1" in stats
    b1 = stats["b1"]
    assert _REQUIRED_BAND_STAT_KEYS.issubset(b1.keys())
    assert b1["valid_pixels"] == 15
    assert b1["masked_pixels"] == 1
    assert b1["valid_percent"] == pytest.approx(15.0 / 16.0 * 100.0, abs=1e-4)
    assert b1["min"] == pytest.approx(102.0, abs=1e-4)
    assert b1["max"] == pytest.approx(130.0, abs=1e-4)
    assert b1["mean"] == pytest.approx(116.0, abs=1e-4)
    assert "percentile_25" in b1
    assert "percentile_75" in b1
    counts, edges = b1["histogram"]
    assert len(counts) == 4
    assert len(edges) == 5
