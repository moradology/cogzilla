"""Regression tests for GitHub issue #1706:
1. Fork-safe runtime/context/reader ownership under concurrent parent locks and child drops.
2. GIL-free Arrow C Stream consumption and producer error propagation.
3. burn_zones EWKB SRID preservation and mixed-SRID rejection.
4. RasterArray.crs parity with GeoBox.crs (and xarray attrs['crs']) on UTM grids.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading

import numpy as np
import pytest

import cogzilla
from test_cogzilla import _make_minimal_geotiff_bytes

pa = pytest.importorskip("pyarrow")


def _make_ewkb_polygon(ring: list[tuple[float, float]], srid: int | None = None) -> bytes:
    """Encode a 2D little-endian WKB/EWKB Polygon."""
    buf = bytearray()
    buf += struct.pack("<B", 1)  # NDR (little-endian)
    geom_type = 3 | (0x2000_0000 if srid is not None else 0)
    buf += struct.pack("<I", geom_type)
    if srid is not None:
        buf += struct.pack("<I", srid)
    buf += struct.pack("<I", 1)  # 1 ring
    buf += struct.pack("<I", len(ring))
    for x, y in ring:
        buf += struct.pack("<dd", float(x), float(y))
    return bytes(buf)


def _make_ewkb_geometry_collection(children: list[bytes], srid: int | None = None) -> bytes:
    """Encode a 2D little-endian WKB/EWKB GeometryCollection from pre-encoded children."""
    buf = bytearray()
    buf += struct.pack("<B", 1)  # NDR
    geom_type = 7 | (0x2000_0000 if srid is not None else 0)
    buf += struct.pack("<I", geom_type)
    if srid is not None:
        buf += struct.pack("<I", srid)
    buf += struct.pack("<I", len(children))
    for child in children:
        buf += child
    return bytes(buf)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork() not available on this platform")
def test_fork_with_active_parent_threads_and_child_drop():
    """Subprocess fork test with parent threads actively using context/reader + watchdog."""
    script = r"""
import gc
import os
import signal
import struct
import sys
import threading
import time

import numpy as np
import cogzilla


def make_geotiff(width=16, height=16, fill=77):
    pixel_data = bytes([fill] * (width * height))
    ifd_offset, scale_offset, tie_offset, geokey_offset, strip_offset = 8, 176, 200, 248, 272
    entries = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, strip_offset),
        (277, 3, 1, 1),
        (278, 4, 1, height),
        (279, 4, 1, len(pixel_data)),
        (339, 3, 1, 1),
        (33550, 12, 3, scale_offset),
        (33922, 12, 6, tie_offset),
        (34735, 3, 8, geokey_offset),
    ]
    buf = bytearray()
    buf += struct.pack("<2sHI", b"II", 42, ifd_offset)
    buf += struct.pack("<H", len(entries))
    for tag, typ, count, val in entries:
        buf += struct.pack("<HHII", tag, typ, count, val)
    buf += struct.pack("<I", 0)
    buf += b"\x00" * (scale_offset - len(buf))
    buf += struct.pack("<3d", 1.0, 1.0, 0.0)
    buf += struct.pack("<6d", 0.0, 0.0, 0.0, 0.0, float(height), 0.0)
    buf += struct.pack("<8H", 1, 1, 0, 1, 2048, 0, 1, 4326)
    buf += b"\x00" * (strip_offset - len(buf))
    buf += pixel_data
    return bytes(buf)


raw = make_geotiff(16, 16, fill=77)
ctx = cogzilla.Context(cache_mb=16)
ds = cogzilla.open_cog(raw, ctx=ctx)
gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=8, height=8)
# Warm up NumPy C API before spawning threads so Python's module import lock is not held during fork().
assert int(ds.read(gbox, resample="nearest").data[0, 4, 4]) == 77

stop = threading.Event()
started = threading.Event()
errors = []


def parent_hammer():
    started.set()
    while not stop.is_set():
        try:
            arr = ds.read(gbox, resample="nearest")
            assert int(arr.data[0, 4, 4]) == 77
            _ = repr(ds)
        except Exception as exc:
            errors.append(exc)
            break


threads = [threading.Thread(target=parent_hammer, daemon=True) for _ in range(2)]
for t in threads:
    t.start()
assert started.wait(timeout=5.0)
time.sleep(0.05)

# Child 1: read from inherited reader/context after fork while parent threads are active.
pid1 = os.fork()
if pid1 == 0:
    signal.alarm(10)
    arr = ds.read(gbox, resample="nearest")
    assert int(arr.data[0, 4, 4]) == 77
    assert arr.crs == "EPSG:4326"
    del arr, ds, ctx
    gc.collect()
    os._exit(0)

# Child 2: merely drop inherited reader and context without invoking any methods.
pid2 = os.fork()
if pid2 == 0:
    signal.alarm(10)
    del ds, ctx
    gc.collect()
    os._exit(0)

_, status1 = os.waitpid(pid1, 0)
_, status2 = os.waitpid(pid2, 0)
stop.set()
for t in threads:
    t.join(timeout=5.0)

assert not errors, f"parent thread errors: {errors}"
assert os.WIFEXITED(status1) and os.WEXITSTATUS(status1) == 0, f"child 1 failed: {status1}"
assert os.WIFEXITED(status2) and os.WEXITSTATUS(status2) == 0, f"child 2 failed: {status2}"

# Parent reader must remain healthy after children exited.
parent_arr = ds.read(gbox, resample="nearest")
assert int(parent_arr.data[0, 4, 4]) == 77
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, (
        f"fork subprocess failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_arrow_c_stream_gil_free_and_error_propagation():
    """Arrow C Stream consumption must release the GIL before get_next and propagate producer errors."""
    grid = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    poly_wkb = _make_ewkb_polygon([(2, 2), (14, 2), (14, 14), (2, 14), (2, 2)])
    schema = pa.schema([("geometry", pa.binary()), ("cls", pa.int32())])

    # 1. Producer whose get_next waits on a Python threading.Event set by another Python thread.
    #    If burn_zones held the GIL while calling get_next, this would deadlock until timeout.
    producer_entered = threading.Event()
    allow_yield = threading.Event()

    def gated_batches():
        producer_entered.set()
        if not allow_yield.wait(timeout=5.0):
            raise TimeoutError("watchdog: helper thread never ran (GIL was likely held)")
        yield pa.record_batch({"geometry": [poly_wkb], "cls": pa.array([5], type=pa.int32())})

    def helper():
        if producer_entered.wait(timeout=5.0):
            allow_yield.set()

    t = threading.Thread(target=helper, daemon=True)
    t.start()
    reader = pa.RecordBatchReader.from_batches(schema, gated_batches())
    burned = cogzilla.burn_zones(grid, reader, attribute="cls")
    t.join(timeout=5.0)
    assert not t.is_alive(), "helper thread did not finish"
    assert int(burned[8, 8]) == 5
    assert int(burned[0, 0]) == 0

    # 2. Producer error propagation: exception raised inside get_next must surface as ValueError.
    def failing_batches():
        raise RuntimeError("boom from arrow producer")
        yield  # pragma: no cover

    failing_reader = pa.RecordBatchReader.from_batches(schema, failing_batches())
    with pytest.raises(ValueError, match="boom from arrow producer"):
        cogzilla.burn_zones(grid, failing_reader, attribute="cls")


def test_burn_zones_arrow_ewkb_srid_preservation_and_mixed_srid_rejection():
    """burn_zones must preserve EWKB SRID from Arrow streams and reject mixed SRIDs."""
    # EPSG:3857 grid covering [1_000_000, 2_000_000, 1_016_000, 2_016_000] (1000 m/pixel).
    grid = cogzilla.GeoBox.from_bbox(
        [1_000_000.0, 2_000_000.0, 1_016_000.0, 2_016_000.0],
        crs="EPSG:3857",
        width=16,
        height=16,
    )
    ring_3857 = [
        (1_002_000.0, 2_002_000.0),
        (1_014_000.0, 2_002_000.0),
        (1_014_000.0, 2_014_000.0),
        (1_002_000.0, 2_014_000.0),
        (1_002_000.0, 2_002_000.0),
    ]
    ewkb_3857 = _make_ewkb_polygon(ring_3857, srid=3857)
    tbl = pa.table({"geometry": [ewkb_3857], "cls": pa.array([7], type=pa.int32())})

    # Without explicit source_crs, EWKB SRID=3857 must be preserved and match explicit source_crs.
    burned_auto = cogzilla.burn_zones(grid, tbl, attribute="cls")
    burned_explicit = cogzilla.burn_zones(grid, tbl, attribute="cls", source_crs="EPSG:3857")
    assert int(burned_auto[8, 8]) == 7
    assert int(burned_auto[0, 0]) == 0
    np.testing.assert_array_equal(burned_auto, burned_explicit)

    # Mixed SRIDs across rows must raise an explicit ValueError.
    ewkb_4326 = _make_ewkb_polygon([(1, 1), (5, 1), (5, 5), (1, 5), (1, 1)], srid=4326)
    mixed_rows = pa.table(
        {"geometry": [ewkb_3857, ewkb_4326], "cls": pa.array([7, 8], type=pa.int32())}
    )
    with pytest.raises(ValueError, match="mixed EWKB SRID"):
        cogzilla.burn_zones(grid, mixed_rows, attribute="cls")

    # Mixed SRIDs within a single GeometryCollection must also raise an explicit ValueError.
    mixed_gc = _make_ewkb_geometry_collection([ewkb_3857, ewkb_4326])
    mixed_gc_tbl = pa.table({"geometry": [mixed_gc], "cls": pa.array([7], type=pa.int32())})
    with pytest.raises(ValueError, match="mixed EWKB SRID"):
        cogzilla.burn_zones(grid, mixed_gc_tbl, attribute="cls")


def test_raster_array_crs_parity_with_geobox_and_xarray_on_utm():
    """array.crs == array.geobox.crs (and xarray attrs['crs'] if installed) on a UTM grid."""
    utm_gbox = cogzilla.GeoBox.from_bbox(
        [500_000.0, 4_500_000.0, 500_160.0, 4_500_160.0],
        crs="EPSG:32615",
        width=16,
        height=16,
    )
    src = np.full((1, 16, 16), 9, dtype=np.uint8)
    arr = cogzilla.RasterArray.from_numpy(src, utm_gbox)

    assert arr.crs == "EPSG:32615"
    assert arr.crs == arr.geobox.crs == utm_gbox.crs

    # Also verify reader.read() on a UTM target GeoBox preserves EPSG:32615 parity.
    raw = _make_minimal_geotiff_bytes(16, 16, fill=42)
    ds = cogzilla.open_cog(raw)
    utm_centered = cogzilla.GeoBox.centered_utm(8.0, 8.0, width=8, height=8, resolution_m=100.0)
    read_arr = ds.read(utm_centered, resample="nearest")
    assert read_arr.crs == read_arr.geobox.crs == utm_centered.crs
    assert read_arr.crs.startswith("EPSG:326")

    try:
        import xarray as xr
    except ImportError:
        return
    da = arr.to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.attrs["crs"] == arr.crs == "EPSG:32615"
