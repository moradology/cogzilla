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
    arr = ds.read(gbox, resample="nearest")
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
    arr = ds.read(gbox, resample="nearest")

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
    arr2 = ds2.read(gbox, resample="nearest")
    assert arr2.shape == (1, 16, 16)
    assert float(arr2.data[0, 4, 4]) == pytest.approx(123.0, abs=1e-4)


def test_read_batch_and_multithreaded_gil_release():
    raw = _make_minimal_geotiff_bytes(16, 16, fill=55)
    ds = cogzilla.open_cog(raw)
    gboxes = [
        cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
        for _ in range(8)
    ]

    batch = cogzilla.read_batch(ds, gboxes, max_concurrency=4, resample="nearest")
    assert len(batch) == 8
    for item in batch:
        assert item.shape == (1, 8, 8)
        assert int(item.data[0, 2, 2]) == 55

    # Multithreaded ThreadPoolExecutor concurrency
    def _worker(gb):
        return int(ds.read(gb, resample="nearest").data[0, 2, 2])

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
    assert int(ds.read(gbox, resample="nearest").data[0, 0, 0]) == 33

    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            # Child process uses inherited Context + CogReader after fork
            arr = ds.read(gbox, resample="nearest")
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
        assert int(ds.read(gbox, resample="nearest").data[0, 4, 4]) == 33


def test_stress_arc_ownership_no_crash():
    raw = _make_minimal_geotiff_bytes(8, 8, fill=19)
    ds = cogzilla.open_cog(raw)
    gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 8.0, 8.0], crs="EPSG:4326", width=8, height=8)
    for _ in range(200):
        arr = ds.read(gbox, resample="nearest")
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

    # 5. Non-struct Arrow stream (e.g., ChunkedArray of binary with top-level format 'z') -> ValueError
    non_struct = pa.chunked_array([pa.array([poly_left], type=pa.binary())])
    assert hasattr(non_struct, "__arrow_c_stream__")
    with pytest.raises(ValueError, match=r"\+s"):
        cogzilla.burn_zones(gbox, non_struct, attribute="class_id", mode="class_id")
