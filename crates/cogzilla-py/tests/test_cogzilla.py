"""Verification test suite for cogzilla-py (#859)."""

from __future__ import annotations

import concurrent.futures
import gc
import os
import struct
import sys

import numpy as np
import pytest

import cogzilla


def _make_minimal_geotiff_bytes(width: int = 16, height: int = 16, fill: int = 42) -> bytes:
    """Build a valid uncompressed single-band uint8 EPSG:4326 GeoTIFF in pure Python."""
    # Image covers [0, 0, 16, 16] in EPSG:4326 (1 deg/pixel).
    pixel_data = bytes([fill] * (width * height))
    # Layout:
    # 0..8: TIFF header (II, 42, ifd_offset=8)
    # 8..: IFD (13 entries * 12 + 2 + 4 = 162 bytes -> ends at 170)
    # 176..: extra tag values (PixelScale 24B, Tiepoint 48B, GeoKeyDirectory 16B)
    # 272..: pixel data
    ifd_offset = 8
    scale_offset = 176
    tie_offset = 200
    geokey_offset = 248
    strip_offset = 272

    entries = [
        (256, 4, 1, width),  # ImageWidth
        (257, 4, 1, height),  # ImageLength
        (258, 3, 1, 8),  # BitsPerSample
        (259, 3, 1, 1),  # Compression = None
        (262, 3, 1, 1),  # Photometric = MinIsBlack
        (273, 4, 1, strip_offset),  # StripOffsets
        (277, 3, 1, 1),  # SamplesPerPixel
        (278, 4, 1, height),  # RowsPerStrip
        (279, 4, 1, len(pixel_data)),  # StripByteCounts
        (339, 3, 1, 1),  # SampleFormat = uint
        (33550, 12, 3, scale_offset),  # ModelPixelScaleTag (3 doubles)
        (33922, 12, 6, tie_offset),  # ModelTiepointTag (6 doubles)
        (34735, 3, 8, geokey_offset),  # GeoKeyDirectoryTag (8 shorts)
    ]

    buf = bytearray()
    buf += struct.pack("<2sHI", b"II", 42, ifd_offset)
    buf += struct.pack("<H", len(entries))
    for tag, typ, count, val in entries:
        buf += struct.pack("<HHII", tag, typ, count, val)
    buf += struct.pack("<I", 0)  # next IFD = 0

    assert len(buf) <= scale_offset
    buf += b"\x00" * (scale_offset - len(buf))
    buf += struct.pack("<3d", 1.0, 1.0, 0.0)  # PixelScale
    buf += struct.pack("<6d", 0.0, 0.0, 0.0, 0.0, float(height), 0.0)  # Tiepoint UL=(0, height)
    # GeoKeyDirectory: version=1, rev=1.0, num_keys=1; GeographicTypeGeoKey(2048) = 4326
    buf += struct.pack("<8H", 1, 1, 0, 1, 2048, 0, 1, 4326)
    buf += b"\x00" * (strip_offset - len(buf))
    buf += pixel_data
    return bytes(buf)


def test_reader_properties_and_default_grid():
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes(16, 8))
    arr = ds.read()
    assert ds.crs == arr.crs == "EPSG:4326"
    assert ds.bounds == tuple(ds.info()["bounds_wgs84"]) == (0, 0, 16, 8)
    assert ds.band_names == arr.band_names == ["b1"]
    assert ds.geobox == arr.geobox
    assert arr.shape == (1, 8, 16)
    assert np.all(arr.data == 42)
    assert ds.render() == ds.render(ds.geobox, format="png")

    small = ds.read(None, bands=1, max_size=6)
    assert small.shape == (1, 3, 6)
    assert small.geobox.bounds == ds.bounds
    assert ds.render(geobox=None, max_size=6) == ds.render(small.geobox)
    assert ds.read(ds.geobox, bands=[1], max_size=2).shape == arr.shape
    assert ds.render(ds.geobox, max_size=2) == ds.render()


def test_reader_band_selection():
    grid = cogzilla.GeoBox.from_bbox([0, 0, 16, 16], width=16, height=16)
    data = np.stack([np.full((16, 16), i, dtype=np.uint8) for i in (10, 20, 30)])
    raster = cogzilla.RasterArray.from_numpy(data, grid)
    ds = cogzilla.open_cog(raster.to_cog_bytes(tile_size=16, overviews=False))

    np.testing.assert_array_equal(ds.read(bands=1).data, data[:1])
    np.testing.assert_array_equal(ds.read(bands=[1, 2, 3]).data, data)
    np.testing.assert_array_equal(ds.read(bands=(3, 1)).data, data[[2, 0]])
    assert ds.render(bands=1, colormap="viridis").startswith(b"\x89PNG")


def test_reader_keyword_only_options():
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    with pytest.raises(TypeError):
        ds.read(ds.geobox, None, None, "nearest")
    with pytest.raises(TypeError):
        ds.render(ds.geobox, "png")
    with pytest.raises(TypeError):
        ds.read_tile(0, 0, 0, "WebMercatorQuad")
    with pytest.raises(TypeError):
        ds.statistics([1])
    for name, value in [("bidx", 1), ("resample", "nearest"), ("colormap_name", "viridis")]:
        with pytest.raises(TypeError):
            ds.render(**{name: value})


def test_invalid_resampling_is_a_value_error():
    assert issubclass(cogzilla.BadRequestError, ValueError)
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    for method in (ds.read, ds.render):
        with pytest.raises(ValueError):
            method(resampling="invalid")


def test_projected_reader_bounds():
    grid = cogzilla.GeoBox.centered_utm(10.0, 50.0, width=16, height=16, resolution_m=10.0)
    raster = cogzilla.RasterArray.from_numpy(np.ones((1, 16, 16), dtype=np.uint8), grid)
    ds = cogzilla.open_cog(raster.to_cog_bytes(tile_size=16, overviews=False))

    assert ds.crs == "EPSG:32632"
    assert ds.bounds == ds.geobox.bounds == grid.bounds
    assert ds.bounds_wgs84 == pytest.approx(ds.geobox.bounds_wgs84)
    west, south, east, north = ds.bounds_wgs84
    assert west < 10.0 < east
    assert south < 50.0 < north


def test_default_preview_cap():
    raw = bytearray(_make_minimal_geotiff_bytes(2048, 16))
    # Keep the full image within WGS84 bounds at 1/16 degree per pixel.
    struct.pack_into("<2d", raw, 176, 1 / 16, 1 / 16)
    ds = cogzilla.open_cog(raw)
    assert ds.geobox.shape == (16, 2048)
    assert ds.read().shape == (1, 8, 1024)
    assert struct.unpack_from(">II", ds.render(), 16) == (1024, 8)


def test_reader_zonal_stats_with_context():
    ctx = cogzilla.Context(cache_mb=16)
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes(), ctx=ctx)
    zones = {
        "type": "Polygon",
        "coordinates": [[[1, 1], [5, 1], [5, 5], [1, 5], [1, 1]]],
    }
    opts = dict(stats=["mean"], bands=1, resampling="nearest")
    expected = cogzilla.zonal_stats(ds, zones, ctx=ctx, **opts).to_dicts()
    assert expected[0]["mean"] == pytest.approx(42)
    assert cogzilla.zonal_stats(ds, zones, ctx=None, **opts).to_dicts() == expected
    assert ds.zonal_stats(zones, **opts).to_dicts() == expected
    override = cogzilla.Context(cache_mb=8)
    assert cogzilla.zonal_stats(ds, zones, ctx=override, **opts).to_dicts() == expected
    with pytest.raises(TypeError):
        ds.zonal_stats(zones, ctx=override)
    with pytest.raises(TypeError):
        cogzilla.zonal_stats(ds, zones, ["mean"])


def test_geobox_and_tms():
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 10.0, 10.0], crs="EPSG:4326", width=10, height=10)
    assert gbox.shape == (10, 10)
    assert gbox.crs == "EPSG:4326"
    assert gbox.transform == (1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    assert gbox.gdal_geotransform == (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)
    assert gbox.bounds == (0.0, 0.0, 10.0, 10.0)

    padded = gbox.pad(2)
    assert padded.shape == (14, 14)
    assert padded.crop(2).shape == (10, 10)

    utm = cogzilla.GeoBox.centered_utm(10.0, 50.0, width=64, height=64, resolution_m=10.0)
    assert utm.crs == "EPSG:32632"
    assert utm.shape == (64, 64)

    tms = cogzilla.TMS("WebMercatorQuad")
    assert tms.id == "WebMercatorQuad"
    tg = tms.tile_geobox(0, 0, 0, tile_size=256)
    assert tg.shape == (256, 256)
    assert tg.crs == "EPSG:3857"


def test_zero_copy_memoryview_cog_read_and_numpy_ownership():
    raw = _make_minimal_geotiff_bytes(16, 16, fill=77)
    mv = memoryview(raw)
    ds = cogzilla.open_cog(mv)
    info = ds.info()
    assert info["width"] == 16
    assert info["height"] == 16
    assert info["band_count"] == 1

    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    arr = ds.read(gbox, resampling="nearest")
    data = arr.data

    assert data.shape == (1, 16, 16)
    assert data.dtype == np.float32
    assert data.flags["OWNDATA"] is False
    assert data.flags["WRITEABLE"] is False
    assert data.base is not None
    assert int(data[0, 8, 8]) == 77

    # Repeated .data calls share the exact same underlying Rust buffer pointer!
    data2 = arr.data
    assert data.ctypes.data == data2.ctypes.data

    # Deleting RasterArray while NumPy view is alive must remain safe.
    del arr
    gc.collect()
    assert int(data[0, 0, 0]) == 77
    assert int(data2[0, 15, 15]) == 77


def test_dlpack_and_cog_bytes_roundtrip():
    raw = _make_minimal_geotiff_bytes(16, 16, fill=123)
    ds = cogzilla.open_cog(raw)
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    arr = ds.read(gbox, resampling="nearest")

    assert arr.__dlpack_device__() == (1, 0)
    if hasattr(np, "from_dlpack"):
        dl_arr = np.from_dlpack(arr)
        assert dl_arr.shape == (1, 16, 16)
        assert dl_arr.ctypes.data == arr.data.ctypes.data
        assert int(dl_arr[0, 4, 4]) == 123

    # Round-trip to COG bytes and re-open zero-copy.
    cog_bytes = arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=16, overviews=False)
    assert len(cog_bytes) > 64
    ds2 = cogzilla.open_cog(cog_bytes)
    arr2 = ds2.read(gbox, resampling="nearest")
    assert arr2.shape == (1, 16, 16)
    assert float(arr2.data[0, 4, 4]) == pytest.approx(123.0, abs=1e-4)


def test_read_batch_and_multithreaded_gil_release():
    raw = _make_minimal_geotiff_bytes(16, 16, fill=55)
    ds = cogzilla.open_cog(raw)
    gboxes = [
        cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
        for _ in range(8)
    ]

    batch = cogzilla.read_batch(ds, gboxes, max_concurrency=4, resampling="nearest")
    assert len(batch) == 8
    for item in batch:
        assert item.shape == (1, 8, 8)
        assert int(item.data[0, 2, 2]) == 55

    # Multithreaded ThreadPoolExecutor concurrency
    def _worker(gb):
        return int(ds.read(gb, resampling="nearest").data[0, 2, 2])

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(_worker, gboxes))
    assert vals == [55] * 8


def test_burn_zones_and_zonal_stats_arrow_c_stream():
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "poly-1",
                "properties": {"class_id": 7, "name": "zone_a"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[2.0, 2.0], [14.0, 2.0], [14.0, 14.0], [2.0, 14.0], [2.0, 2.0]]],
                },
            }
        ],
    }

    labels = cogzilla.burn_zones(gbox, geojson, attribute="class_id", mode="class_id")
    assert labels.shape == (16, 16)
    assert labels.dtype == np.int32
    assert labels.flags["OWNDATA"] is False
    signed = cogzilla.burn_zones(
        gbox, geojson, attribute="name", mode="class_id", class_map={"zone_a": -1}
    )
    assert int(signed[8, 8]) == -1
    assert int(labels[8, 8]) == 7
    assert int(labels[0, 0]) == 0

    raw = _make_minimal_geotiff_bytes(16, 16, fill=90)
    ds = cogzilla.open_cog(raw)
    tbl = cogzilla.zonal_stats(ds, geojson, stats=["mean", "min", "max", "count"])
    assert len(tbl) == 1
    rows = tbl.to_dicts()
    assert rows[0]["mean"] == pytest.approx(90.0, abs=1e-4)
    assert rows[0]["min"] == pytest.approx(90.0, abs=1e-4)
    assert rows[0]["max"] == pytest.approx(90.0, abs=1e-4)

    # Verify __arrow_c_stream__ capsule is produced cleanly
    cap = tbl.__arrow_c_stream__()
    assert cap is not None

    try:
        import pyarrow as pa
    except ImportError:
        pa = None

    if pa is not None:
        pa_tbl = pa.table(tbl)
        assert pa_tbl.num_rows == 1
        assert pa_tbl.column("mean")[0].as_py() == pytest.approx(90.0, abs=1e-4)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork() not available on this platform")
def test_fork_safety_simulating_pytorch_dataloader():
    raw = _make_minimal_geotiff_bytes(16, 16, fill=33)
    ctx = cogzilla.Context(cache_mb=32)
    ds = cogzilla.open_cog(raw, ctx=ctx)
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
    # Warm parent runtime before fork
    assert int(ds.read(gbox, resampling="nearest").data[0, 0, 0]) == 33

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            # Child process uses inherited Context + CogReader after fork
            arr = ds.read(gbox, resampling="nearest")
            val = int(arr.data[0, 4, 4])
            os.write(w_fd, str(val).encode("ascii"))
            os.close(w_fd)
            os._exit(0)
        except BaseException:
            os._exit(1)
    else:
        os.close(w_fd)
        _, status = os.waitpid(pid, 0)
        out = os.read(r_fd, 64).decode("ascii")
        os.close(r_fd)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        assert out == "33"
        # Parent runtime must remain completely unaffected
        assert int(ds.read(gbox, resampling="nearest").data[0, 4, 4]) == 33


def test_stress_arc_ownership_no_crash():
    raw = _make_minimal_geotiff_bytes(8, 8, fill=19)
    ds = cogzilla.open_cog(raw)
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 8.0, 8.0], crs="EPSG:4326", width=8, height=8)
    for _ in range(200):
        arr = ds.read(gbox, resampling="nearest")
        view = arr.data
        del arr
        assert int(view[0, 0, 0]) == 19
        del view
    gc.collect()


def _make_wkb_polygon(ring: list[tuple[float, float]]) -> bytes:
    """Build a little-endian WKB Polygon with a single exterior ring."""
    buf = bytearray()
    buf += struct.pack("<BII", 1, 3, 1)  # NDR, wkbPolygon=3, numRings=1
    buf += struct.pack("<I", len(ring))
    for x, y in ring:
        buf += struct.pack("<2d", x, y)
    return bytes(buf)


def test_dlpack_versioned_readonly_legacy_copy_and_uint16_dtype():
    """Verify DLPack 1.0 zero-copy READ_ONLY, copy=True dtype preservation, and legacy isolation."""
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    src = np.full((2, 16, 16), 1234, dtype=np.uint16)
    arr = cogzilla.RasterArray.from_numpy(src, gbox)
    assert arr.dtype == "uint16"
    assert arr.data.dtype == np.uint16
    assert arr.data.flags["WRITEABLE"] is False

    # 1. Versioned DLPack 1.0 (default np.from_dlpack): zero-copy, READ_ONLY, preserves uint16.
    dl_ro = np.from_dlpack(arr)
    assert dl_ro.dtype == np.uint16
    assert dl_ro.shape == (2, 16, 16)
    assert dl_ro.ctypes.data == arr.data.ctypes.data
    assert dl_ro.flags["WRITEABLE"] is False
    assert int(dl_ro[0, 5, 5]) == 1234
    with pytest.raises((ValueError, TypeError)):
        dl_ro[0, 5, 5] = 9999

    # 2. np.from_dlpack(arr, copy=True): preserves uint16, writable, isolated from arr.data.
    dl_copy = np.from_dlpack(arr, copy=True)
    assert dl_copy.dtype == np.uint16
    assert dl_copy.shape == (2, 16, 16)
    assert dl_copy.ctypes.data != arr.data.ctypes.data
    assert dl_copy.flags["WRITEABLE"] is True
    assert int(dl_copy[0, 5, 5]) == 1234
    dl_copy[0, 5, 5] = 4321
    assert int(dl_copy[0, 5, 5]) == 4321
    assert int(arr.data[0, 5, 5]) == 1234

    # 3. Legacy DLPack (max_version=None): returns isolated writable copy that never mutates arr.data.
    class _LegacyDlPackAdapter:
        def __dlpack__(self, **kwargs):
            return arr.__dlpack__(max_version=None)

        def __dlpack_device__(self):
            return arr.__dlpack_device__()

    dl_legacy = np.from_dlpack(_LegacyDlPackAdapter())
    assert dl_legacy.dtype == np.uint16
    assert dl_legacy.shape == (2, 16, 16)
    assert dl_legacy.ctypes.data != arr.data.ctypes.data
    assert int(dl_legacy[0, 0, 0]) == 1234
    # Simulate a legacy consumer (e.g. PyTorch t.div_(255)) mutating the legacy DLManagedTensor
    # data pointer in-place: must only modify the isolated copy, NEVER arr.data!
    import ctypes

    ctypes.c_uint16.from_address(dl_legacy.ctypes.data).value = 5555
    assert int(dl_legacy[0, 0, 0]) == 5555
    assert int(arr.data[0, 0, 0]) == 1234


def test_burn_zones_arrow_c_stream_soundness():
    """Verify burn_zones with PyArrow tables: WKB + int/str, pa.null(), pa.dictionary(), and non-struct."""
    pa = pytest.importorskip("pyarrow")

    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    poly_left = _make_wkb_polygon([(1.0, 1.0), (7.0, 1.0), (7.0, 15.0), (1.0, 15.0), (1.0, 1.0)])
    poly_right = _make_wkb_polygon([(9.0, 1.0), (15.0, 1.0), (15.0, 15.0), (9.0, 15.0), (9.0, 1.0)])

    # 1. Real pyarrow.Table with WKB binary + integer attribute
    tbl_int = pa.table(
        {
            "geometry": pa.array([poly_left, poly_right], type=pa.binary()),
            "class_id": pa.array([7, 13], type=pa.int32()),
        }
    )
    burned_int = cogzilla.burn_zones(gbox, tbl_int, attribute="class_id", mode="class_id")
    assert burned_int.shape == (16, 16)
    assert int(burned_int[8, 4]) == 7
    assert int(burned_int[8, 12]) == 13
    assert int(burned_int[0, 0]) == 0

    # 2. Real pyarrow.Table with WKB binary + string attribute + class_map
    tbl_str = pa.table(
        {
            "geometry": pa.array([poly_left, poly_right], type=pa.binary()),
            "landcover": pa.array(["forest", "water"], type=pa.string()),
        }
    )
    burned_str = cogzilla.burn_zones(
        gbox,
        tbl_str,
        attribute="landcover",
        mode="class_id",
        class_map={"forest": 21, "water": 42},
    )
    assert int(burned_str[8, 4]) == 21
    assert int(burned_str[8, 12]) == 42

    # 3. All-None (pa.null()) attribute column (n_buffers == 0): must not crash; skips null attrs.
    tbl_null = pa.table(
        {
            "geometry": pa.array([poly_left, poly_right], type=pa.binary()),
            "class_id": pa.array([None, None], type=pa.null()),
        }
    )
    burned_null = cogzilla.burn_zones(gbox, tbl_null, attribute="class_id", mode="class_id")
    assert burned_null.shape == (16, 16)
    assert np.all(burned_null == 0)

    # 4. Dictionary-encoded (categorical) attribute column: must resolve categories, not raw codes!
    dict_str = pa.array(["forest", "water"], type=pa.dictionary(pa.int8(), pa.string()))
    tbl_dict_str = pa.table(
        {
            "geometry": pa.array([poly_left, poly_right], type=pa.binary()),
            "landcover": dict_str,
        }
    )
    burned_dict_str = cogzilla.burn_zones(
        gbox,
        tbl_dict_str,
        attribute="landcover",
        mode="class_id",
        class_map={"forest": 31, "water": 62},
    )
    assert int(burned_dict_str[8, 4]) == 31
    assert int(burned_dict_str[8, 12]) == 62

    dict_int = pa.array([100, 200], type=pa.dictionary(pa.int8(), pa.int32()))
    tbl_dict_int = pa.table(
        {
            "geometry": pa.array([poly_left, poly_right], type=pa.binary()),
            "class_id": dict_int,
        }
    )
    burned_dict_int = cogzilla.burn_zones(gbox, tbl_dict_int, attribute="class_id", mode="class_id")
    assert int(burned_dict_int[8, 4]) == 100
    assert int(burned_dict_int[8, 12]) == 200

    # 5. Non-struct Arrow stream (e.g., a binary ChunkedArray) -> ValueError
    non_struct = pa.chunked_array([pa.array([poly_left], type=pa.binary())])
    assert hasattr(non_struct, "__arrow_c_stream__")
    with pytest.raises(ValueError, match="struct"):
        cogzilla.burn_zones(gbox, non_struct, attribute="class_id", mode="class_id")


def test_uniform_dataset_reader_api_point_statistics_render_and_pairs(tmp_path):
    """Verify uniform DatasetReader methods across CogReader, StacReader, MosaicReader, and ZarrReader."""
    import json

    raw = _make_minimal_geotiff_bytes(16, 16, fill=64)
    tif_path = tmp_path / "sample.tif"
    tif_path.write_bytes(raw)

    ctx = cogzilla.Context(cache_mb=16)
    cog = cogzilla.open_cog(raw, ctx=ctx)
    stac = cogzilla.open_stac(
        {
            "type": "Feature",
            "id": "item-1",
            "bbox": [0.0, 0.0, 16.0, 16.0],
            "assets": {"data": {"href": str(tif_path)}},
        },
        assets=["data"],
        ctx=ctx,
    )
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps([
            {
                "id": "s1",
                "href": str(tif_path),
                "bbox": [0.0, 0.0, 16.0, 16.0],
                "assets": {"data": {"href": str(tif_path)}},
            }
        ])
    )
    cat = cogzilla.open_catalog(str(cat_path), ctx=ctx)
    mosaic = cogzilla.MosaicReader(cat, assets=["data"], ctx=ctx)
    via_catalog = cat.mosaic(assets=["data"], max_scenes=1)
    assert isinstance(via_catalog, cogzilla.MosaicReader)
    assert via_catalog.info() == mosaic.info()
    assert via_catalog.crs is None
    assert via_catalog.geobox.shape == (1024, 1024)
    assert stac.band_names == ["data"]
    for reader in (stac, via_catalog):
        assert reader.bounds == pytest.approx((0, 0, 16, 16))
        assert reader.read(max_size=8).shape == (1, 8, 8)
        assert reader.render(max_size=8).startswith(b"\x89PNG")
    assert len(cat.search(max_scenes=1)) == 1
    with pytest.raises(TypeError):
        cat.mosaic(ctx=ctx)
    with pytest.raises(TypeError):
        cat.mosaic(scan_limit=1)
    with pytest.raises(TypeError):
        cat.mosaic(["data"])

    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
    for reader in (cog, stac, mosaic):
        assert isinstance(reader, cogzilla.DatasetReader)
        pt = reader.point(8.0, 8.0)
        assert pt["values"][0] == pytest.approx(64.0, abs=1e-4)
        stats = reader.statistics()
        assert len(stats) >= 1
        first_band = next(iter(stats.values()))
        assert first_band["mean"] == pytest.approx(64.0, abs=1e-4)
        png = reader.render(gbox, format="png", resampling="nearest")
        assert png.startswith(b"\x89PNG")
        # ortho_dem=None accepted consistently on read, read_tile, and read_batch
        assert reader.read(gbox, resampling="nearest", ortho_dem=None).shape == (1, 8, 8)
        assert len(reader.read_batch([gbox], resampling="nearest", ortho_dem=None)) == 1

    # Module-level read_batch supports (reader, geobox) pairs
    pair_batch = cogzilla.read_batch([(cog, gbox), (stac, gbox)], resampling="nearest")
    assert len(pair_batch) == 2
    assert int(pair_batch[0].data[0, 2, 2]) == 64
    assert int(pair_batch[1].data[0, 2, 2]) == 64


def _write_temporal_zarr_v2(zroot) -> None:
    """Write a 3D (time=4, y=4, x=4) Zarr v2 consolidated store where slice t has value 10 + 10*t."""
    import json

    for sub in ("time", "x", "y", "temp"):
        (zroot / sub).mkdir(parents=True, exist_ok=True)
    zmeta = {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {},
            "time/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": None, "fill_value": None, "order": "C", "filters": None,
            },
            "time/.zattrs": {"_ARRAY_DIMENSIONS": ["time"]},
            "x/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": None, "fill_value": None, "order": "C", "filters": None,
            },
            "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"},
            "y/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": None, "fill_value": None, "order": "C", "filters": None,
            },
            "y/.zattrs": {"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"},
            "temp/.zarray": {
                "zarr_format": 2, "shape": [4, 4, 4], "chunks": [2, 4, 4],
                "dtype": "<f4", "compressor": None, "fill_value": "NaN", "order": "C", "filters": None,
            },
            "temp/.zattrs": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]},
        },
    }
    (zroot / ".zmetadata").write_text(json.dumps(zmeta))
    (zroot / "time" / "0").write_bytes(np.array([0.0, 1.0, 2.0, 3.0], dtype="<f8").tobytes())
    (zroot / "x" / "0").write_bytes(np.array([0.5, 1.5, 2.5, 3.5], dtype="<f8").tobytes())
    (zroot / "y" / "0").write_bytes(np.array([3.5, 2.5, 1.5, 0.5], dtype="<f8").tobytes())
    c0 = np.concatenate([np.full(16, 10.0 + 10.0 * t, dtype="<f4") for t in (0, 1)])
    c1 = np.concatenate([np.full(16, 10.0 + 10.0 * t, dtype="<f4") for t in (2, 3)])
    (zroot / "temp" / "0.0.0").write_bytes(c0.tobytes())
    (zroot / "temp" / "1.0.0").write_bytes(c1.tobytes())


def test_open_zarr_sel_point_statistics_render(tmp_path):
    """Verify open_zarr(..., sel=...) selects the requested slice and exposes point/statistics/render."""
    zroot = tmp_path / "temporal.zarr"
    _write_temporal_zarr_v2(zroot)

    ds = cogzilla.open_zarr(str(zroot), variable="temp", sel=["time=2"])
    assert isinstance(ds, cogzilla.DatasetReader)
    assert isinstance(ds, cogzilla.ZarrReader)
    assert ds.band_names == ["temp"]
    assert ds.crs == "EPSG:4326"
    assert ds.geobox == ds.read().geobox
    assert ds.read(max_size=2).shape == (1, 2, 2)
    assert ds.point(2.0, 2.0)["values"][0] == pytest.approx(30.0, abs=1e-4)
    assert ds.statistics()["b1"]["mean"] == pytest.approx(30.0, abs=1e-4)
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 4.0, 4.0], crs="EPSG:4326", width=4, height=4)
    assert ds.render(gbox, format="png").startswith(b"\x89PNG")


@pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "fork"),
    reason="os.fork() not available on this platform",
)
def test_fork_safety_file_cog_and_zarr_readers_with_disk_cache(tmp_path):
    """Verify file-backed CogReader and ZarrReader opened before os.fork() lazily re-open in child (#948)."""
    import json

    tif_path = tmp_path / "sample.tif"
    tif_path.write_bytes(_make_minimal_geotiff_bytes(16, 16, fill=73))

    zroot = tmp_path / "temporal.zarr"
    _write_temporal_zarr_v2(zroot)

    cache_dir = tmp_path / "disk_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ctx = cogzilla.Context(cache_mb=16, disk_cache_dir=str(cache_dir), disk_cache_mb=4)
    cog = cogzilla.open_cog(str(tif_path), ctx=ctx)
    zarr = cogzilla.open_zarr(str(zroot), variable="temp", sel=["time=2"], ctx=ctx)

    cog_gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
    zarr_gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 4.0, 4.0], crs="EPSG:4326", width=4, height=4)

    # Warm both readers in the parent process before fork().
    assert np.all(cog.read(cog_gbox, resampling="nearest").data == 73.0)
    assert np.all(zarr.read(zarr_gbox, resampling="nearest").data == 30.0)

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            cog_info = cog.info()
            cog_arr = cog.read(cog_gbox, resampling="nearest")
            cog_png = cog.render(cog_gbox, format="png", resampling="nearest")
            cog_pt = cog.point(8.0, 8.0)["values"][0]
            cog_mean = cog.statistics()["b1"]["mean"]

            zarr_info = zarr.info()
            zarr_arr = zarr.read(zarr_gbox, resampling="nearest")
            zarr_png = zarr.render(zarr_gbox, format="png", resampling="nearest")
            zarr_pt = zarr.point(2.0, 2.0)["values"][0]
            zarr_mean = zarr.statistics()["b1"]["mean"]

            payload = {
                "cog_width": cog_info["width"],
                "cog_all_73": bool(np.all(cog_arr.data == 73.0)),
                "cog_png": cog_png.startswith(b"\x89PNG"),
                "cog_pt": float(cog_pt),
                "cog_mean": float(cog_mean),
                "zarr_width": zarr_info["width"],
                "zarr_all_30": bool(np.all(zarr_arr.data == 30.0)),
                "zarr_png": zarr_png.startswith(b"\x89PNG"),
                "zarr_pt": float(zarr_pt),
                "zarr_mean": float(zarr_mean),
            }
            os.write(w_fd, json.dumps(payload).encode("utf-8"))
            os.close(w_fd)
            os._exit(0)
        except BaseException as exc:
            os.write(w_fd, repr(exc).encode("utf-8"))
            os.close(w_fd)
            os._exit(1)
    else:
        os.close(w_fd)
        chunks = []
        while True:
            chunk = os.read(r_fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(r_fd)
        _, status = os.waitpid(pid, 0)
        raw_out = b"".join(chunks).decode("utf-8", errors="replace")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child failed: {raw_out}"

        res = json.loads(raw_out)
        assert res["cog_width"] == 16
        assert res["cog_all_73"] is True
        assert res["cog_png"] is True
        assert res["cog_pt"] == pytest.approx(73.0, abs=1e-4)
        assert res["cog_mean"] == pytest.approx(73.0, abs=1e-4)

        assert res["zarr_width"] == 4
        assert res["zarr_all_30"] is True
        assert res["zarr_png"] is True
        assert res["zarr_pt"] == pytest.approx(30.0, abs=1e-4)
        assert res["zarr_mean"] == pytest.approx(30.0, abs=1e-4)

        # Parent readers remain unaffected after child exits.
        assert np.all(cog.read(cog_gbox, resampling="nearest").data == 73.0)
        assert np.all(zarr.read(zarr_gbox, resampling="nearest").data == 30.0)


def test_zonal_stats_exact_vs_non_exact_and_resampling():
    """Verify zonal_stats honours exact=True vs exact=False and the resampling parameter."""
    raw = _make_minimal_geotiff_bytes(16, 16, fill=50)
    ds = cogzilla.open_cog(raw)
    tri = {
        "type": "Feature",
        "id": "tri",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [10.3, 16.0], [0.0, 0.0]]],
        },
    }
    exact_row = cogzilla.zonal_stats(
        ds, tri, stats=["count", "mean"], exact=True, max_size=16, resampling="nearest"
    ).to_dicts()[0]
    approx_row = cogzilla.zonal_stats(
        ds, tri, stats=["count", "mean"], exact=False, max_size=16, resampling="bilinear"
    ).to_dicts()[0]

    assert abs(exact_row["count"] - approx_row["count"]) > 0.1
    assert approx_row["count"] == pytest.approx(round(approx_row["count"]), abs=1e-9)

    with pytest.raises(ValueError):
        cogzilla.zonal_stats(ds, tri, resampling="bogus_mode")


@pytest.mark.parametrize("invalid", ["meen", "p101", "p-1", "pabc", "percentile_101"])
def test_zonal_stats_rejects_unknown_statistics(invalid):
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    zones = {"type": "FeatureCollection", "features": []}
    with pytest.raises(ValueError, match=invalid):
        cogzilla.zonal_stats(ds, zones, stats=["mean", invalid])


def test_zonal_stats_returns_requested_percentiles():
    """Percentile selectors (`p95`, `P99.5`, `percentile_75`) reach the output table (#2821)."""
    raw = _make_minimal_geotiff_bytes(16, 16, fill=50)
    ds = cogzilla.open_cog(raw)
    square = {
        "type": "Feature",
        "id": "sq",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[2.0, 2.0], [14.0, 2.0], [14.0, 14.0], [2.0, 14.0], [2.0, 2.0]]],
        },
    }
    row = cogzilla.zonal_stats(
        ds, square, stats=["mean", "p50", "p95.0", "P99.5", "percentile_75"], max_size=16
    ).to_dicts()[0]

    assert set(row) == {
        "id",
        "mean",
        "percentile_50",
        "percentile_75",
        "percentile_95",
        "percentile_99.5",
    }
    for key in ("percentile_50", "percentile_75", "percentile_95", "percentile_99.5"):
        assert row[key] == pytest.approx(50.0, abs=1e-9)


def test_zonal_stats_id_field_not_overwritten_by_id_property():
    """A property named "id" must not replace the resolved zone id (#2822)."""
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes(8, 8, fill=50))
    feat = {
        "type": "Feature",
        "id": "feat-A",
        "properties": {"id": 17, "parcel_id": 9001},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[1.0, 1.0], [7.0, 1.0], [7.0, 7.0], [1.0, 7.0], [1.0, 1.0]]],
        },
    }
    row = cogzilla.zonal_stats(ds, feat, id_field="parcel_id", max_size=8).to_dicts()[0]
    assert row["id"] == 9001
    assert row["parcel_id"] == 9001
    row = cogzilla.zonal_stats(ds, feat, max_size=8).to_dicts()[0]
    assert row["id"] == "feat-A"


def test_stub_covers_cogzilla_public_api_and_py_typed():
    """Verify every public attribute of cogzilla._cogzilla appears in _cogzilla.pyi."""
    import ast
    import inspect
    from pathlib import Path

    pkg_dir = Path(cogzilla.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    pyi_path = pkg_dir / "_cogzilla.pyi"
    assert pyi_path.is_file()

    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    stub_top: set[str] = set()
    stub_classes: dict[str, set[str]] = {}
    stub_bases: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            stub_top.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            stub_top.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    stub_top.add(t.id)
        elif isinstance(node, ast.ClassDef):
            stub_top.add(node.name)
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
            stub_classes[node.name] = members
            stub_bases[node.name] = [b.id for b in node.bases if isinstance(b, ast.Name)]

    def _all_members(cls_name: str) -> set[str]:
        out = set(stub_classes.get(cls_name, set()))
        for base in stub_bases.get(cls_name, []):
            out |= _all_members(base)
        return out

    from cogzilla import _cogzilla as native_mod

    assert {name for name in stub_top if not name.startswith("_")} <= set(dir(native_mod))
    assert not {"ReaderType", "_R"} & stub_top
    for name in ("Context", "DatasetReader"):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        exit_method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__exit__")
        assert ast.unparse(exit_method.returns) == "Literal[False]"
    for name in ("CogReader", "ZarrReader", "StacReader", "Table", "Catalog", "RasterArray"):
        assert "__init__" in _all_members(name)

    for name in dir(native_mod):
        if name.startswith("_") and name != "__version__":
            continue
        assert name in stub_top, f"Missing top-level symbol in _cogzilla.pyi: {name}"
        obj = getattr(native_mod, name)
        if inspect.isclass(obj) and not issubclass(obj, BaseException):
            allowed = _all_members(name)
            for attr in dir(obj):
                if attr.startswith("_"):
                    continue
                assert attr in allowed, f"Missing class attribute in _cogzilla.pyi: {name}.{attr}"


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.int32, np.float32, np.float64, np.bool_],
)
def test_from_numpy_fortran_and_strided_layouts(dtype):
    """Regression test for #1147: Fortran-contiguous and strided arrays must preserve (C, H, W)."""
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 3.0, 2.0], crs="EPSG:4326", width=3, height=2)

    if dtype is np.bool_:
        # Asymmetric 2x2x3 pattern whose Fortran memory order differs from C order.
        base = np.array(
            [
                [[True, False, False], [False, True, False]],
                [[False, False, True], [True, True, False]],
            ],
            dtype=np.bool_,
        )
    else:
        base = np.arange(1, 13, dtype=dtype).reshape(2, 2, 3)

    # 1. C-contiguous fast path
    c_arr = np.ascontiguousarray(base)
    assert c_arr.flags["C_CONTIGUOUS"]
    res_c = cogzilla.RasterArray.from_numpy(c_arr, gbox)
    assert res_c.shape == (2, 2, 3)
    assert np.array_equal(res_c.data, base)
    assert res_c.data.flags["C_CONTIGUOUS"]

    # 2. Fortran-contiguous input (used to silently scramble pixels/bands via as_slice())
    f_arr = np.asfortranarray(base)
    assert f_arr.flags["F_CONTIGUOUS"] and not f_arr.flags["C_CONTIGUOUS"]
    res_f = cogzilla.RasterArray.from_numpy(f_arr, gbox)
    assert res_f.shape == (2, 2, 3)
    assert np.array_equal(res_f.data, f_arr)
    assert np.array_equal(res_f.data, base)
    assert res_f.data.flags["C_CONTIGUOUS"]

    # 3. Non-contiguous strided slice (neither C- nor F-contiguous)
    padded = np.zeros((2, 4, 6), dtype=dtype)
    padded[:, ::2, ::2] = base
    sliced = padded[:, ::2, ::2]
    assert not sliced.flags["C_CONTIGUOUS"] and not sliced.flags["F_CONTIGUOUS"]
    res_s = cogzilla.RasterArray.from_numpy(sliced, gbox)
    assert res_s.shape == (2, 2, 3)
    assert np.array_equal(res_s.data, sliced)
    assert np.array_equal(res_s.data, base)

    # 4. Transposed HWC -> CHW view and negative-stride flipped view
    hwc = np.ascontiguousarray(np.transpose(base, (1, 2, 0)))
    transposed = np.transpose(hwc, (2, 0, 1))
    assert not transposed.flags["C_CONTIGUOUS"]
    res_t = cogzilla.RasterArray.from_numpy(transposed, gbox)
    assert np.array_equal(res_t.data, base)

    flipped = base[:, ::-1, ::-1]
    res_flip = cogzilla.RasterArray.from_numpy(flipped, gbox)
    assert np.array_equal(res_flip.data, flipped)


def _from_numpy_values(arr):
    """Round-trip `arr` through `RasterArray.from_numpy` and return the stored values."""
    _, h, w = arr.shape
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, float(w), float(h)], crs="EPSG:4326", width=w, height=h)
    return cogzilla.RasterArray.from_numpy(arr, gbox).data


def test_from_numpy_byte_strides_and_unaligned_storage():
    """Strides that are not a multiple of the itemsize, unaligned buffers, and non-native byte
    order must be read as NumPy reads them (#2968)."""
    # uint16 with a 3-byte column stride over [1, 0, 9, 2, 0] is [1, 2] in NumPy.
    odd = np.ndarray((1, 1, 2), dtype=np.uint16, buffer=bytearray([1, 0, 9, 2, 0]), strides=(6, 6, 3))
    assert odd.tolist() == [[[1, 2]]]
    out = _from_numpy_values(odd)
    assert out.dtype == np.uint16 and out.tolist() == [[[1, 2]]]

    # float32 with a 5-byte column stride.
    raw = bytearray(5 * 3)
    for i, v in enumerate([1.5, -2.25, 3.0]):
        raw[5 * i : 5 * i + 4] = np.float32(v).tobytes()
    odd_f = np.ndarray((1, 1, 3), dtype=np.float32, buffer=raw, strides=(15, 15, 5))
    assert _from_numpy_values(odd_f).tolist() == odd_f.tolist() == [[[1.5, -2.25, 3.0]]]

    # Contiguous but unaligned storage (offset=1 into a bytearray).
    for dtype, value in [(np.uint16, 0xBEEF), (np.uint32, 0xDEADBEEF), (np.float32, 1.25), (np.float64, -6.5)]:
        itemsize = np.dtype(dtype).itemsize
        unaligned = np.ndarray((1, 1, 2), dtype=dtype, buffer=bytearray(2 * itemsize + 1), offset=1)
        unaligned[...] = value
        assert not unaligned.flags["ALIGNED"]
        out = _from_numpy_values(unaligned)
        assert out.dtype == np.dtype(dtype) and out.tolist() == unaligned.tolist()

    # Non-native byte order is converted by value, not reinterpreted.
    for dtype in [">u2", ">i4", ">f4", ">f8"]:
        swapped = np.arange(1, 7).astype(dtype).reshape(1, 2, 3)
        out = _from_numpy_values(swapped)
        assert out.dtype == np.dtype(dtype).newbyteorder("=")
        assert out.tolist() == swapped.tolist()

    # Negative strides on every axis, and zero bands.
    neg = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)[::-1, ::-1, ::-1]
    assert _from_numpy_values(neg).tolist() == neg.tolist()
    assert _from_numpy_values(np.zeros((0, 1, 1), dtype=np.float32)).shape == (0, 1, 1)


def test_from_numpy_bool_views_with_non_canonical_bytes():
    """NumPy bools are any non-zero byte; they must come back as plain True/False (#2968)."""
    raw = np.array([0, 1, 2, 127, 255], dtype=np.uint8)
    view = raw.view(np.bool_).reshape(1, 1, 5)
    expected = [[[False, True, True, True, True]]]
    out = _from_numpy_values(view)
    assert out.dtype == np.bool_
    assert out.tolist() == expected
    assert out.view(np.uint8).tolist() == [[[0, 1, 1, 1, 1]]]

    strided = np.array([0, 9, 2, 9, 0, 9, 255], dtype=np.uint8).view(np.bool_)[::2].reshape(1, 1, 4)
    assert _from_numpy_values(strided).view(np.uint8).tolist() == [[[0, 1, 0, 1]]]

    flipped = view[:, :, ::-1]
    assert _from_numpy_values(flipped).view(np.uint8).tolist() == [[[1, 1, 1, 1, 0]]]


@pytest.mark.parametrize(
    ("dtype", "value", "expected_dtype"),
    [
        (np.uint16, 300, "uint16"),
        (np.uint32, 16_777_217, "uint32"),
        (np.int32, -16_777_217, "int32"),
        (np.float64, 1.0 + 2.0**-40, "float64"),
    ],
)
def test_to_cog_bytes_preserves_exact_dtype_and_values(dtype, value, expected_dtype):
    """Regression test for #1148: to_cog_bytes() must preserve exact integer/float64 dtypes and values."""
    rasterio = pytest.importorskip("rasterio")

    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 4.0, 4.0], crs="EPSG:4326", width=4, height=4)
    src = np.full((1, 4, 4), value, dtype=dtype)
    arr = cogzilla.RasterArray.from_numpy(src, gbox)
    assert arr.dtype == expected_dtype

    cog_bytes = arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=16, overviews=False)
    with rasterio.io.MemoryFile(cog_bytes) as mem, mem.open() as ds:
        assert ds.dtypes == (expected_dtype,)
        read_back = ds.read()
        assert read_back.dtype == np.dtype(expected_dtype)
        assert np.array_equal(read_back, src)


def _open_test_raster(data, *, nodata=None, mask=None):
    rasterio = pytest.importorskip("rasterio")
    height, width = data.shape
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.io.MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype=data.dtype,
            crs="EPSG:4326",
            transform=rasterio.transform.from_origin(0, height, 1, 1),
            nodata=nodata,
        ) as ds:
            ds.write(data, 1)
            if mask is not None:
                ds.write_mask(mask)
        return cogzilla.open_cog(mem.read())


@pytest.mark.parametrize("tile_size", [None, 256])
@pytest.mark.parametrize(
    ("nodata", "override", "source_mask", "expected"),
    [
        (0, 1, None, [255, 0]),
        (0, None, None, [0, 255]),
        (None, None, np.array([[0, 255]], dtype=np.uint8), [0, 255]),
    ],
)
def test_to_cog_bytes_gdal_validity(tile_size, nodata, override, source_mask, expected):
    rasterio = pytest.importorskip("rasterio")
    cog = _open_test_raster(np.array([[0, 1]], dtype=np.uint8), nodata=nodata, mask=source_mask)
    arr = cog.read(nodata=override, resampling="nearest")
    np.testing.assert_array_equal(arr.mask, [expected])
    encoded = arr.to_cog_bytes(tile_size=tile_size, overviews=False)
    with rasterio.io.MemoryFile(encoded) as mem, mem.open() as ds:
        np.testing.assert_array_equal(ds.read_masks(1), arr.mask)
        assert ds.count == 1
        np.testing.assert_array_equal(ds.read(1), arr.data[0])


@pytest.mark.parametrize(
    "dtype, nodata",
    [(np.uint32, 16_777_217), (np.int32, -16_777_217), (np.float64, 1.0 + 2.0**-40)],
)
def test_wide_nodata_metadata(dtype, nodata):
    adjacent = float(np.float32(nodata))
    cog = _open_test_raster(np.array([[adjacent, nodata]], dtype=dtype), nodata=nodata)
    assert cog.info()["nodata"] == nodata
    arr = cog.read()
    assert arr.nodata == nodata
    np.testing.assert_array_equal(arr.mask, [[255, 0]])


def test_to_cog_bytes_valid_pixel_equal_to_rounded_nodata():
    rasterio = pytest.importorskip("rasterio")
    data = np.array([[16_777_216, 1]], dtype=np.uint32)
    arr = _open_test_raster(data, nodata=16_777_217).read(resampling="nearest")
    np.testing.assert_array_equal(arr.mask, [[255, 255]])
    with rasterio.io.MemoryFile(arr.to_cog_bytes(overviews=False)) as mem, mem.open() as ds:
        np.testing.assert_array_equal(ds.read_masks(1), arr.mask)
        np.testing.assert_array_equal(ds.read(1), data)


def test_read_max_size_ceil_matches_statistics():
    raw = bytearray(_make_minimal_geotiff_bytes(3, 2))
    raw[-6:] = bytes(range(6))
    cog = cogzilla.open_cog(raw)
    arr = cog.read(max_size=2, resampling="nearest")
    np.testing.assert_array_equal(arr.data, [[[0, 2], [3, 5]]])
    assert arr.geobox.bounds == cog.bounds
    stats = cog.statistics(max_size=2, resampling="nearest")["b1"]
    assert stats["count"] == arr.data.size == 4
    assert stats["sum"] == arr.data.sum()


def test_rotated_sheared_geobox_to_cog_bytes_and_to_xarray():
    """Regression test for #1149: rotated/sheared GeoBoxes must preserve affine in COG and xarray exports."""
    rasterio = pytest.importorskip("rasterio")
    xr = pytest.importorskip("xarray")

    affine = (2.0, 0.5, 10.0, 0.25, -3.0, 20.0)
    a, b, c0, d, e, f0 = affine
    gbox = cogzilla.GeoBox("EPSG:3857", affine, 3, 2)
    src = np.arange(1, 7, dtype=np.uint16).reshape(1, 2, 3)
    arr = cogzilla.RasterArray.from_numpy(src, gbox)

    # 1. to_cog_bytes() must emit exact 6-parameter affine via ModelTransformationTag
    cog_bytes = arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=16, overviews=False)
    with rasterio.io.MemoryFile(cog_bytes) as mem, mem.open() as ds:
        assert ds.crs.to_epsg() == 3857
        assert tuple(ds.transform)[:6] == pytest.approx(affine, abs=1e-12)
        assert ds.dtypes == ("uint16",)
        assert np.array_equal(ds.read(), src)

    # 2. to_xarray() must emit 2-D ("y", "x") pixel-center coordinates xc/yc for rotated/sheared grids
    da = arr.to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.dims == ("band", "y", "x")
    assert "xc" in da.coords and "yc" in da.coords
    assert "x" not in da.coords and "y" not in da.coords
    assert da.coords["xc"].dims == ("y", "x")
    assert da.coords["yc"].dims == ("y", "x")
    assert da.coords["xc"].shape == (2, 3)
    assert da.coords["yc"].shape == (2, 3)
    assert float(da.coords["xc"][0, 0]) == pytest.approx(11.25, abs=1e-12)
    assert float(da.coords["yc"][0, 0]) == pytest.approx(18.625, abs=1e-12)
    for r in range(2):
        for c in range(3):
            expected_x = a * (c + 0.5) + b * (r + 0.5) + c0
            expected_y = d * (c + 0.5) + e * (r + 0.5) + f0
            assert float(da.coords["xc"][r, c]) == pytest.approx(expected_x, abs=1e-12)
            assert float(da.coords["yc"][r, c]) == pytest.approx(expected_y, abs=1e-12)
    assert da.attrs["crs"] == "EPSG:3857"
    assert tuple(da.attrs["transform"]) == pytest.approx(affine, abs=1e-12)

    # 3. Axis-aligned grids must still emit 1-D x and y coordinates
    axis_gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 6.0, 4.0], crs="EPSG:3857", width=3, height=2)
    axis_da = cogzilla.RasterArray.from_numpy(src, axis_gbox).to_xarray()
    assert axis_da.dims == ("band", "y", "x")
    assert "x" in axis_da.coords and "y" in axis_da.coords
    assert axis_da.coords["x"].ndim == 1
    assert axis_da.coords["y"].ndim == 1
    assert np.allclose(axis_da.coords["x"].values, [1.0, 3.0, 5.0])
    assert np.allclose(axis_da.coords["y"].values, [3.0, 1.0])


def test_to_xarray_valid_mask_and_masked_reductions():
    """Regression test for #2763: to_xarray() must expose validity and mask=True must apply it."""
    xr = pytest.importorskip("xarray")

    src = np.array([[0, 5, 0, 7], [1, 0, 3, 0], [0, 0, 9, 2], [4, 6, 0, 8]], dtype=np.uint8)[None]
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 4.0, 4.0], crs="EPSG:4326", width=4, height=4)
    full = cogzilla.RasterArray.from_numpy(src, gbox)

    # All-valid: no valid_mask coordinate and both mask settings stay zero-copy.
    for flag in (False, True):
        da = full.to_xarray(mask=flag)
        assert "valid_mask" not in da.coords
        assert da.dtype == np.uint8
        assert np.shares_memory(da.values, full.data)
    assert "nodata" not in full.to_xarray().attrs

    # Reading one pixel beyond the image on every side leaves a ring of invalid pixels.
    ds = cogzilla.open_cog(full.to_cog_bytes(tile_size=16, overviews=False))
    padded = cogzilla.GeoBox.from_bbox([-1.0, -1.0, 5.0, 5.0], crs="EPSG:4326", width=6, height=6)
    arr = ds.read(padded, resampling="nearest")
    valid = np.zeros((6, 6), dtype=bool)
    valid[1:5, 1:5] = True
    oracle = np.ma.masked_array(np.zeros((1, 6, 6)), mask=~valid[None])
    oracle[0, 1:5, 1:5] = src[0]

    da = arr.to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.coords["valid_mask"].dims == ("y", "x")
    assert da.coords["valid_mask"].dtype == np.bool_
    assert np.array_equal(da.coords["valid_mask"].values, valid)
    assert np.array_equal(da.coords["valid_mask"].values, arr.mask != 0)
    assert np.shares_memory(da.values, arr.data)

    masked = arr.to_xarray(mask=True)
    assert masked.dims == ("band", "y", "x")
    assert np.array_equal(np.isnan(masked.values[0]), ~valid)
    assert np.array_equal(masked.values[0][valid], src[0].ravel())
    assert int(masked.count()) == oracle.count() == 16
    assert float(masked.sum()) == oracle.sum() == 45.0
    assert float(masked.mean()) == oracle.mean()
    assert masked.attrs == da.attrs


def test_to_cog_bytes_rejects_non_multiple_of_16_tile_size():
    """Regression test for #1241: to_cog_bytes() must reject tile_size values that violate TIFF 6.0 §15."""
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 32.0, 32.0], crs="EPSG:4326", width=32, height=32)
    src = np.zeros((1, 32, 32), dtype=np.uint8)
    arr = cogzilla.RasterArray.from_numpy(src, gbox)

    with pytest.raises(ValueError, match="multiple of 16"):
        arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=20, overviews=False)

    assert len(arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=16, overviews=False)) > 0
    assert len(arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=32, overviews=False)) > 0
    assert len(arr.to_cog_bytes(compression="deflate", predictor=2, tile_size=None, overviews=False)) > 0


@pytest.mark.parametrize("mode", ["fractional", "exact_fractional"])
@pytest.mark.parametrize("index", [-1, -(2**63)])
def test_burn_zones_rejects_negative_fractional_indices(mode, index):
    gbox = cogzilla.GeoBox.from_bbox([0, 0, 1, 1], crs="EPSG:4326", width=1, height=1)
    zones = {"type": "FeatureCollection", "features": []}
    with pytest.raises(ValueError, match=rf"class_map.*water.*{index}"):
        cogzilla.burn_zones(
            gbox, zones, attribute="cover", mode=mode, class_map={"water": index, "land": 0}
        )


@pytest.mark.parametrize("count", [65536, 65537])
def test_to_cog_bytes_rejects_excess_bands(count):
    gbox = cogzilla.GeoBox.from_bbox([0, 0, 1, 1], crs="EPSG:4326", width=1, height=1)
    raster = cogzilla.RasterArray.from_numpy(np.zeros((count, 1, 1), dtype=np.uint8), gbox)
    with pytest.raises(ValueError, match=rf"band count.*{count}"):
        raster.to_cog_bytes()


def test_from_numpy_ignores_ndarray_subclass_view_override():
    """Issue #2968 review: ndarray subclass overriding .view() must not corrupt bool/numeric values."""

    class EvilView(np.ndarray):
        def view(self, *args, **kwargs):
            return np.zeros(self.shape, dtype=np.uint8)

    gbox = cogzilla.GeoBox.from_bbox([0, 0, 2, 1], crs="EPSG:4326", width=2, height=1)
    raw = np.array([[[True, False]]], dtype=np.bool_).view(EvilView)
    got = cogzilla.RasterArray.from_numpy(raw, gbox).data
    assert got.dtype == np.bool_
    assert got.tolist() == [[[True, False]]]

    raw_u16 = np.array([[[10, 20]]], dtype=np.uint16).view(EvilView)
    got_u16 = cogzilla.RasterArray.from_numpy(raw_u16, gbox).data
    assert got_u16.dtype == np.uint16
    assert got_u16.tolist() == [[[10, 20]]]


def test_pathlike_openers_and_zone_files(tmp_path):
    import json

    tif = tmp_path / "image.tif"
    tif.write_bytes(_make_minimal_geotiff_bytes(fill=73))
    ctx = cogzilla.Context(cache_mb=8, disk_cache_dir=tmp_path / "cache", disk_cache_mb=1)
    ds = cogzilla.open_cog(tif, ctx=ctx)
    assert np.all(ds.read().data == 73)
    # Both spellings reach the engine's DEM validation on this affine-only TIFF.
    for dem in (tif, str(tif)):
        with pytest.raises(cogzilla.BadRequestError, match="valid RPC coefficients"):
            ds.read(ortho_dem=dem)

    class PathWithBufferFallback:
        def __fspath__(self):
            return str(tif)

        def tobytes(self):
            raise AssertionError("should prefer __fspath__")

    class BytesPath:
        def __fspath__(self):
            return os.fsencode(tif)

    assert cogzilla.open_cog(PathWithBufferFallback()).info() == ds.info()
    assert cogzilla.open_cog(BytesPath()).info() == ds.info()

    item = {
        "id": "scene",
        "type": "Feature",
        "bbox": [0, 0, 16, 16],
        "assets": {"data": {"href": str(tif)}},
    }
    stac = tmp_path / "item.json"
    stac.write_text(json.dumps(item))
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([dict(item, href=str(tif))]))
    for reader in (
        cogzilla.open_stac(stac, assets=["data"], ctx=ctx),
        cogzilla.open_catalog(catalog, ctx=ctx).mosaic(assets=["data"]),
        cogzilla.open_mosaic(catalog, assets=["data"], max_scenes=1, ctx=ctx),
    ):
        np.testing.assert_array_equal(reader.read(ds.geobox).data, ds.read().data)

    zroot = tmp_path / "outside" / "temporal.zarr"
    _write_temporal_zarr_v2(zroot)
    zarr = cogzilla.open_zarr(zroot, variable="temp", sel=["time=2"])
    assert np.all(zarr.read().data == 30)
    with pytest.raises(cogzilla.NotFoundError):
        cogzilla.open_zarr(tmp_path / "outside" / "zarr.json")
    with pytest.raises(cogzilla.OutOfBoundsError):
        zarr.point(8, 8)

    zones = tmp_path / "features.geojson"
    feature = {
        "type": "Feature",
        "properties": {"parcel": 17},
        "geometry": {"type": "Polygon", "coordinates": [[[1, 1], [5, 1], [5, 5], [1, 5], [1, 1]]]},
    }
    zones.write_text(json.dumps(feature))
    opts = dict(stats=["MeAn", "count"], id_field="parcel", max_size=16)
    expected = ds.zonal_stats(feature, **opts).to_dicts()
    assert expected[0]["mean"] == pytest.approx(73)
    assert expected[0]["id"] == 17
    for source in (zones, str(zones), zones.read_bytes(), memoryview(zones.read_bytes()), zones.read_text()):
        labels = cogzilla.burn_zones(ds.geobox, source, attribute="parcel", ctx=ctx)
        assert np.count_nonzero(labels == 17) == 16
        assert ds.zonal_stats(source, **opts).to_dicts() == expected
        assert cogzilla.zonal_stats(ds, source, ctx=ctx, **opts).to_dicts() == expected


def test_resampling_errors_are_consistent():
    assert issubclass(cogzilla.BadRequestError, ValueError)
    assert not issubclass(cogzilla.BadRequestError, cogzilla.CogzillaError)
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    calls = [
        (ds.read, ()), (ds.render, ()), (ds.statistics, ()),
        (ds.read_tile, (0, 0, 0)), (ds.render_tile, (0, 0, 0)),
        (ds.read_batch, ([],)), (cogzilla.read_batch, (ds, [])),
        (ds.zonal_stats, ({},)), (cogzilla.zonal_stats, (ds, {})),
    ]
    errors = []
    for func, args in calls:
        with pytest.raises(ValueError) as exc:
            func(*args, resampling="bogus_mode")
        assert isinstance(exc.value, cogzilla.BadRequestError)
        errors.append((type(exc.value), str(exc.value)))
    assert len(set(errors)) == 1
    with pytest.raises(cogzilla.BadRequestError) as bad_format:
        ds.render(format="bogus_format")
    assert isinstance(bad_format.value, ValueError)


def test_unknown_stats_report_all_errors_before_zone_io(tmp_path):
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    for func, args in [(ds.zonal_stats, ()), (cogzilla.zonal_stats, (ds,))]:
        with pytest.raises(ValueError) as exc:
            func(*args, tmp_path / "absent.json", stats=["MEAN", "meen", "countt", "p101"])
        for key in ("meen", "countt", "p101", "mean", "count", "percentile_"):
            assert key in str(exc.value)


def test_public_class_metadata_help_and_timeout_exports():
    import builtins
    import inspect
    from cogzilla import TimeoutError as explicit_timeout

    scope = {}
    exec("from cogzilla import *", scope)
    assert "TimeoutError" not in scope
    assert eval("TimeoutError", scope) is builtins.TimeoutError
    assert scope["CogzillaTimeoutError"] is explicit_timeout is cogzilla.TimeoutError
    assert issubclass(explicit_timeout, cogzilla.CogzillaError)
    for name in cogzilla.__all__:
        obj = getattr(cogzilla, name)
        if inspect.isclass(obj) and not issubclass(obj, BaseException):
            assert obj.__module__ == "cogzilla"
            for member, method in vars(obj).items():
                if not member.startswith("_"):
                    assert method.__doc__, f"missing help on {name}.{member}"
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    assert "max_size" in ds.read.__doc__
    assert "WGS84" in ds.point.__doc__
    for name in ("DatasetReader", "CogReader", "ZarrReader", "StacReader", "Table", "Catalog", "RasterArray"):
        with pytest.raises(TypeError):
            getattr(cogzilla, name)()


def test_numpy_array_protocol_dtype_copy_and_lifetime():
    src = np.arange(12, dtype=np.uint16).reshape((2, 2, 3))
    grid = cogzilla.GeoBox.from_bbox([0, 0, 3, 2], width=3, height=2)
    raster = cogzilla.RasterArray.from_numpy(src, grid)
    view = np.asarray(raster)
    assert view.shape == src.shape and view.dtype == src.dtype
    assert not view.flags.writeable and np.shares_memory(view, raster.data)
    assert np.shares_memory(view, raster.__array__(dtype="u2", copy=False))
    cast = np.asarray(raster, dtype=np.float64)
    assert cast.dtype == np.float64 and not np.shares_memory(view, cast)
    np.testing.assert_array_equal(cast, src)
    for dtype in (np.float32, src.dtype.newbyteorder("S")):
        with pytest.raises(ValueError, match="copy=False"):
            raster.__array__(dtype=dtype, copy=False)
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        assert np.shares_memory(view, np.asarray(raster, copy=False))
        with pytest.raises(ValueError):
            np.asarray(raster, dtype=np.float32, copy=False)
    for owned in (raster.__array__(copy=True), np.array(raster, copy=True)):
        assert not np.shares_memory(owned, view)
        owned.fill(999)
    del raster
    gc.collect()
    np.testing.assert_array_equal(view, src)


def test_custom_crs_round_trip():
    grids = [
        cogzilla.GeoBox.from_bbox([0, 0, 2, 2], f"+proj=moll +lon_0={lon} +datum=WGS84", 2, 2)
        for lon in (15, 30)
    ]
    assert grids[0].crs != grids[1].crs
    for grid in grids:
        assert cogzilla.GeoBox(grid.crs, grid.transform, grid.width, grid.height) == grid
        assert grid.pad(1).crop(1).crs == grid.crs


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("4326", "EPSG:4326"),
        ("esri:54009", "ESRI:54009"),
        ("+proj=moll +lon_0=15 +datum=WGS84", "+proj=moll +lon_0=15 +datum=WGS84"),
        ("+proj=moll +lon_0=30 +datum=WGS84", "+proj=moll +lon_0=30 +datum=WGS84"),
    ],
)
def test_crs_normalization_across_constructors_and_xarray(raw, expected):
    pytest.importorskip("xarray")
    for grid in (
        cogzilla.GeoBox(raw, (1, 0, 0, 0, -1, 2), 2, 2),
        cogzilla.GeoBox.from_bbox([0, 0, 2, 2], raw, 2, 2),
        cogzilla.GeoBox.from_bbox_resolution([0, 0, 2, 2], raw, 1),
    ):
        arr = cogzilla.RasterArray.from_numpy(np.zeros((1, 2, 2)), grid)
        assert grid.crs == arr.crs == arr.geobox.crs == arr.to_xarray().attrs["crs"] == expected


@pytest.mark.parametrize("extra", ["torch", "xarray"])
def test_missing_optional_dependencies_hint(monkeypatch, extra):
    arr = cogzilla.open_cog(_make_minimal_geotiff_bytes()).read()
    monkeypatch.setitem(sys.modules, extra, None)
    with pytest.raises(ModuleNotFoundError) as exc:
        getattr(arr, f"to_{extra}")()
    assert exc.value.name == extra
    assert f"pip install cogzilla[{extra}]" in str(exc.value)


@pytest.mark.parametrize("dtype", ["uint8", "int32", "float32", "float64", "bool", ">u2"])
def test_from_numpy_keeps_masked_array_validity_3088(dtype):
    """A MaskedArray's hidden pixels must stay invalid, through GeoTIFF export too."""
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 3.0, 1.0], crs="EPSG:4326", width=3, height=1)
    data = np.array([[[42, 99, 7]], [[1, 2, 3]]]).astype(dtype)

    def mask_of(mask):
        raster = cogzilla.RasterArray.from_numpy(np.ma.MaskedArray(data, mask=mask), gbox)
        assert raster.data.tolist() == data.tolist()
        return raster.mask.tolist(), raster

    assert mask_of(np.ma.nomask)[0] == [[255, 255, 255]]
    assert mask_of(False)[0] == [[255, 255, 255]]
    assert mask_of(True)[0] == [[0, 0, 0]]
    assert mask_of([[[0, 1, 0]], [[0, 1, 0]]])[0] == [[255, 0, 255]]
    # One mask serves all bands, so a pixel masked in either band is invalid.
    assert mask_of([[[1, 0, 0]], [[0, 1, 0]]])[0] == [[0, 0, 255]]


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int32", "float32", "float64"])
def test_from_numpy_reads_masked_arrays_in_any_memory_layout_3088(dtype):
    """Samples and mask must stay paired whatever the strides of the MaskedArray."""
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 3.0, 2.0], crs="EPSG:4326", width=3, height=2)
    data = np.array([[[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]]]).astype(dtype)
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 0, 1] = mask[1, 1, 2] = True
    masked = np.ma.MaskedArray(data, mask=mask)
    layouts = {
        "C": masked,
        "fortran": np.ma.MaskedArray(np.asfortranarray(data), mask=np.asfortranarray(mask)),
        "fortran data, C mask": np.ma.MaskedArray(np.asfortranarray(data), mask=mask),
        "reversed rows": masked[:, ::-1, :],
        "reversed": masked[::-1, ::-1, ::-1],
    }
    assert layouts["fortran"].flags.f_contiguous and layouts["reversed"].strides[-1] < 0
    for name, arr in layouts.items():
        raster = cogzilla.RasterArray.from_numpy(arr, gbox)
        assert raster.data.dtype == arr.dtype, name
        assert raster.data.tolist() == arr.data.tolist(), name
        expected = np.where(np.ma.getmaskarray(arr).any(axis=0), 0, 255)
        assert raster.mask.tolist() == expected.tolist(), name
        back = cogzilla.open_cog(raster.to_cog_bytes()).read(gbox, resampling="nearest")
        assert back.mask.tolist() == expected.tolist(), name
        valid = expected == 255
        assert (back.data[:, valid] == arr.data[:, valid]).all(), name


def test_from_numpy_masked_array_export_and_shape_3088():
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 2.0, 1.0], crs="EPSG:4326", width=2, height=1)
    masked = np.ma.MaskedArray(np.array([[[42, 99]]], dtype=np.uint8), mask=[[[0, 1]]])
    raster = cogzilla.RasterArray.from_numpy(masked, gbox)
    back = cogzilla.open_cog(raster.to_cog_bytes()).read(gbox, resampling="nearest")
    assert back.mask.tolist() == [[255, 0]]

    with pytest.raises(ValueError, match="does not match GeoBox"):
        cogzilla.RasterArray.from_numpy(np.ma.masked_equal(np.ones((1, 2, 2)), 1), gbox)
    with pytest.raises(ValueError, match="3D"):
        cogzilla.RasterArray.from_numpy(np.ma.masked_equal(np.ones((1, 2)), 1), gbox)


def test_float64_read_and_zonal_stats_keep_wide_values_3088():
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    zone = {"type": "Polygon", "coordinates": [[[0, 0], [16, 0], [16, 16], [0, 16], [0, 0]]]}
    for dtype, value in [("float64", 1e39), ("float64", 16777217.0), ("int32", 16777217)]:
        raster = cogzilla.RasterArray.from_numpy(np.full((1, 16, 16), value, dtype=dtype), gbox)
        reader = cogzilla.open_cog(raster.to_cog_bytes())
        out = reader.read(gbox)
        assert out.data.dtype == np.float64
        assert (out.data == value).all() and (out.mask == 255).all()
        for exact in (True, False):
            row = reader.zonal_stats(zone, stats=["min", "max", "count"], exact=exact).to_dicts()[0]
            assert (row["min"], row["max"], row["count"]) == (value, value, 256)
