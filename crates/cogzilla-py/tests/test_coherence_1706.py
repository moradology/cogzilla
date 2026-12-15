"""Regression tests for GitHub issue #1706:
1. Fork-safe runtime/context/reader/slab-pool ownership under held parent locks and child drops.
2. GIL-free Arrow C Stream consumption (verified natively via PyGILState_Check) and error propagation.
3. burn_zones EWKB SRID preservation (including 900913), plain Parquet parity, and mixed-SRID rejection.
4. RasterArray.crs parity with GeoBox.crs (and xarray attrs['crs']) on UTM grids.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import cogzilla
from test_cogzilla import _make_minimal_geotiff_bytes

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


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
    """Subprocess fork test with synchronized parent locks, float32 slab decode, and last-owner child Drop."""
    script = r"""
import gc
import os
import signal
import struct
import sys
import threading

import numpy as np
import cogzilla


def make_float32_geotiff(width=256, height=256, fill=77.5):
    pixel_data = np.full((height, width), fill, dtype="<f4").tobytes()
    ifd_offset, scale_offset, tie_offset, geokey_offset, strip_offset = 8, 176, 200, 248, 272
    entries = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 32),  # 32-bit float
        (259, 3, 1, 1),   # uncompressed
        (262, 3, 1, 1),   # BlackIsZero
        (273, 4, 1, strip_offset),
        (277, 3, 1, 1),   # 1 band
        (278, 4, 1, height),
        (279, 4, 1, len(pixel_data)),
        (339, 3, 1, 3),   # SampleFormat = IEEEFP (float)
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


raw = make_float32_geotiff(256, 256, fill=77.5)
ctx = cogzilla.Context(cache_mb=16)
ds = cogzilla.open_cog(raw, ctx=ctx)
gbox = cogzilla.GeoBox.from_bbox([0.0, 0.0, 256.0, 256.0], crs="EPSG:4326", width=256, height=256)
# Warm up NumPy C API and the 256x256 AlignedF32Slab recycle pool before spawning threads.
warm = ds.read(gbox, resampling="nearest")
assert abs(float(warm.data[0, 128, 128]) - 77.5) < 1e-5
del warm

# Separate context + reader with NO references held by parent worker threads so Child 2's
# `del drop_ds, drop_ctx` actually executes Rust Drop in the child process.
drop_ctx = cogzilla.Context(cache_mb=16)
drop_ds = cogzilla.open_cog(raw, ctx=drop_ctx)
drop_warm = drop_ds.read(gbox, resampling="nearest")
assert abs(float(drop_warm.data[0, 128, 128]) - 77.5) < 1e-5
del drop_warm

stop = threading.Event()
lock_held = threading.Event()
hammer_ready = threading.Event()
parent_lock = threading.Lock()
errors = []


def lock_holder():
    # Hold a lock explicitly across fork() until the parent signals stop.
    with parent_lock:
        lock_held.set()
        stop.wait(timeout=15.0)


def parent_hammer():
    first = True
    while not stop.is_set():
        try:
            arr = ds.read(gbox, resampling="nearest")
            assert abs(float(arr.data[0, 128, 128]) - 77.5) < 1e-5
            _ = repr(ds)
            if first:
                hammer_ready.set()
                first = False
        except Exception as exc:
            errors.append(exc)
            hammer_ready.set()
            break


holder_thread = threading.Thread(target=lock_holder, daemon=True)
hammer_thread = threading.Thread(target=parent_hammer, daemon=True)
holder_thread.start()
hammer_thread.start()
assert lock_held.wait(timeout=5.0), "lock_holder never acquired lock"
assert hammer_ready.wait(timeout=5.0), "parent_hammer never completed initial read"
assert parent_lock.locked(), "parent_lock must be held across fork()"

# Child 1: read float32 256x256 tile from inherited reader/context after fork.
pid1 = os.fork()
if pid1 == 0:
    signal.alarm(10)
    arr = ds.read(gbox, resampling="nearest")
    assert abs(float(arr.data[0, 128, 128]) - 77.5) < 1e-5
    assert arr.crs == "EPSG:4326"
    del arr, ds, ctx
    gc.collect()
    os._exit(0)

# Child 2: drop a solely-owned inherited reader & context without invoking any methods on them,
# verifying Rust Drop does not deadlock or touch parent handles.
pid2 = os.fork()
if pid2 == 0:
    signal.alarm(10)
    assert sys.getrefcount(drop_ds) == 2, f"unexpected drop_ds refcount: {sys.getrefcount(drop_ds)}"
    assert sys.getrefcount(drop_ctx) == 2, f"unexpected drop_ctx refcount: {sys.getrefcount(drop_ctx)}"
    del drop_ds, drop_ctx
    gc.collect()
    os._exit(0)

_, status1 = os.waitpid(pid1, 0)
_, status2 = os.waitpid(pid2, 0)
stop.set()
holder_thread.join(timeout=5.0)
hammer_thread.join(timeout=5.0)

assert not errors, f"parent thread errors: {errors}"
assert os.WIFEXITED(status1) and os.WEXITSTATUS(status1) == 0, f"child 1 failed: {status1}"
assert os.WIFEXITED(status2) and os.WEXITSTATUS(status2) == 0, f"child 2 failed: {status2}"

# Parent reader must remain healthy after children exited.
parent_arr = ds.read(gbox, resampling="nearest")
assert abs(float(parent_arr.data[0, 128, 128]) - 77.5) < 1e-5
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


_ARROW_GIL_PROXY_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};

typedef int (*gil_check_fn)(void);

struct ProxyState {
    struct ArrowArrayStream inner;
    gil_check_fn gil_check;
    int calls_get_schema;
    int calls_get_next;
    int calls_release;
    int gil_held_get_schema;
    int gil_held_get_next;
    int gil_held_release;
};

static int proxy_get_schema(struct ArrowArrayStream* self, struct ArrowSchema* out) {
    struct ProxyState* st = (struct ProxyState*)self->private_data;
    st->calls_get_schema += 1;
    if (st->gil_check()) {
        st->gil_held_get_schema = 1;
    }
    return st->inner.get_schema(&st->inner, out);
}

static int proxy_get_next(struct ArrowArrayStream* self, struct ArrowArray* out) {
    struct ProxyState* st = (struct ProxyState*)self->private_data;
    st->calls_get_next += 1;
    if (st->gil_check()) {
        st->gil_held_get_next = 1;
    }
    return st->inner.get_next(&st->inner, out);
}

static const char* proxy_get_last_error(struct ArrowArrayStream* self) {
    struct ProxyState* st = (struct ProxyState*)self->private_data;
    return st->inner.get_last_error(&st->inner);
}

static void proxy_release(struct ArrowArrayStream* self) {
    struct ProxyState* st = (struct ProxyState*)self->private_data;
    st->calls_release += 1;
    if (st->gil_check()) {
        st->gil_held_release = 1;
    }
    if (st->inner.release != NULL) {
        st->inner.release(&st->inner);
    }
    self->release = NULL;
}

void* make_gil_checking_stream(void* inner_stream_ptr, void* gil_check_ptr, void** out_state) {
    struct ArrowArrayStream* src = (struct ArrowArrayStream*)inner_stream_ptr;
    struct ProxyState* st = (struct ProxyState*)calloc(1, sizeof(struct ProxyState));
    struct ArrowArrayStream* wrapper = (struct ArrowArrayStream*)calloc(1, sizeof(struct ArrowArrayStream));
    if (!st || !wrapper) {
        free(st);
        free(wrapper);
        return NULL;
    }
    memcpy(&st->inner, src, sizeof(struct ArrowArrayStream));
    src->release = NULL;
    st->gil_check = (gil_check_fn)gil_check_ptr;

    wrapper->get_schema = proxy_get_schema;
    wrapper->get_next = proxy_get_next;
    wrapper->get_last_error = proxy_get_last_error;
    wrapper->release = proxy_release;
    wrapper->private_data = st;
    *out_state = st;
    return wrapper;
}

void read_proxy_stats(void* state_ptr, int* out_six_ints) {
    struct ProxyState* st = (struct ProxyState*)state_ptr;
    out_six_ints[0] = st->calls_get_schema;
    out_six_ints[1] = st->calls_get_next;
    out_six_ints[2] = st->calls_release;
    out_six_ints[3] = st->gil_held_get_schema;
    out_six_ints[4] = st->gil_held_get_next;
    out_six_ints[5] = st->gil_held_release;
}

void free_proxy(void* stream_ptr, void* state_ptr) {
    struct ArrowArrayStream* wrapper = (struct ArrowArrayStream*)stream_ptr;
    if (wrapper && wrapper->release != NULL) {
        wrapper->release(wrapper);
    }
    free(wrapper);
    free(state_ptr);
}
"""


def _build_arrow_gil_proxy_lib(tmp_path: Path) -> ctypes.CDLL:
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler not available to build native Arrow GIL-check proxy")
    src = tmp_path / "arrow_gil_proxy.c"
    lib_path = tmp_path / ("libarrow_gil_proxy.dylib" if sys.platform == "darwin" else "libarrow_gil_proxy.so")
    src.write_text(_ARROW_GIL_PROXY_C)
    cmd = [cc, "-shared", "-fPIC", "-O2", str(src), "-o", str(lib_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"failed to compile native GIL proxy:\n{proc.stderr}"
    lib = ctypes.CDLL(str(lib_path))
    lib.make_gil_checking_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.make_gil_checking_stream.restype = ctypes.c_void_p
    lib.read_proxy_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.read_proxy_stats.restype = None
    lib.free_proxy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.free_proxy.restype = None
    return lib


def test_arrow_c_stream_gil_free_and_error_propagation(tmp_path: Path):
    """Arrow C Stream consumption must release the GIL in get_schema/get_next/release and propagate errors."""
    grid = cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)
    poly_wkb = _make_ewkb_polygon([(2, 2), (14, 2), (14, 14), (2, 14), (2, 2)])
    schema = pa.schema([("geometry", pa.binary()), ("cls", pa.int32())])

    # 1. Native C ArrowArrayStream proxy calling PyGILState_Check() directly inside get_schema,
    #    get_next, and release without acquiring the GIL (proving PyGILState_Check() == 0).
    lib = _build_arrow_gil_proxy_lib(tmp_path)
    pyapi = ctypes.pythonapi
    pyapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pyapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    pyapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    pyapi.PyCapsule_New.restype = ctypes.py_object
    gil_check_addr = ctypes.cast(pyapi.PyGILState_Check, ctypes.c_void_p).value
    assert gil_check_addr, "PyGILState_Check symbol unavailable"

    tbl = pa.table({"geometry": [poly_wkb], "cls": pa.array([5], type=pa.int32())})
    inner_capsule = tbl.__arrow_c_stream__()
    inner_ptr = pyapi.PyCapsule_GetPointer(inner_capsule, b"arrow_array_stream")
    state_ptr = ctypes.c_void_p()
    wrapper_ptr = lib.make_gil_checking_stream(inner_ptr, gil_check_addr, ctypes.byref(state_ptr))
    assert wrapper_ptr and state_ptr.value

    class _NativeGilCheckingStream:
        def __arrow_c_stream__(self, requested_schema=None):
            return pyapi.PyCapsule_New(wrapper_ptr, b"arrow_array_stream", None)

    try:
        burned_native = cogzilla.burn_zones(grid, _NativeGilCheckingStream(), attribute="cls")
        stats = (ctypes.c_int * 6)()
        lib.read_proxy_stats(state_ptr, stats)
        calls_schema, calls_next, calls_release, gil_schema, gil_next, gil_release = list(stats)
        assert calls_schema >= 1, f"expected get_schema to be called, got {calls_schema}"
        assert calls_next >= 2, f"expected get_next to be called for batch + EOF, got {calls_next}"
        assert calls_release >= 1, f"expected release to be called, got {calls_release}"
        assert gil_schema == 0, "GIL was held during ArrowArrayStream.get_schema!"
        assert gil_next == 0, "GIL was held during ArrowArrayStream.get_next!"
        assert gil_release == 0, "GIL was held during ArrowArrayStream.release!"
        assert int(burned_native[8, 8]) == 5
        assert int(burned_native[0, 0]) == 0
    finally:
        lib.free_proxy(wrapper_ptr, state_ptr)

    # 2. Multi-threaded Python generator producer: helper thread must be able to run while
    #    burn_zones consumes the stream.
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

    # 3. Producer error propagation: exception raised inside get_next must surface as ValueError.
    def failing_batches():
        raise RuntimeError("boom from arrow producer")
        yield  # pragma: no cover

    failing_reader = pa.RecordBatchReader.from_batches(schema, failing_batches())
    with pytest.raises(ValueError, match="boom from arrow producer"):
        cogzilla.burn_zones(grid, failing_reader, attribute="cls")


def test_burn_zones_parquet_across_antimeridian(tmp_path: Path):
    grid = cogzilla.GeoBox.from_bbox([178, -2, 182, 2], crs="EPSG:4326", width=8, height=8)
    ring = [(-180, -1), (-178.5, -1), (-178.5, 1), (-180, 1), (-180, -1)]
    path = tmp_path / "wrapped.parquet"
    pq.write_table(pa.table({"geometry": [_make_ewkb_polygon(ring)], "cls": [7]}), path)

    burned = cogzilla.burn_zones(grid, str(path), attribute="cls", source_crs="EPSG:4326")
    assert int(burned[4, 5]) == 7
    assert int(burned[4, 1]) == 0


def test_burn_zones_arrow_and_plain_parquet_ewkb_srid_parity(tmp_path: Path):
    """burn_zones must preserve EWKB SRID (3857 and 900913) across Arrow and plain Parquet, and reject mixed SRIDs."""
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
    ewkb_900913 = _make_ewkb_polygon(ring_3857, srid=900913)

    for srid, wkb in [(3857, ewkb_3857), (900913, ewkb_900913)]:
        tbl = pa.table({"geometry": [wkb], "cls": pa.array([7], type=pa.int32())})
        burned_arrow = cogzilla.burn_zones(grid, tbl, attribute="cls")
        burned_explicit = cogzilla.burn_zones(grid, tbl, attribute="cls", source_crs=f"EPSG:{srid}")
        assert int(burned_arrow[8, 8]) == 7
        assert int(burned_arrow[0, 0]) == 0
        np.testing.assert_array_equal(burned_arrow, burned_explicit)

        # Plain Parquet (no GeoParquet "geo" metadata, no file CRS, no bbox column) must burn
        # identically to Arrow input without discarding rows against degree bounds.
        pq_path = tmp_path / f"plain_ewkb_{srid}.parquet"
        pq.write_table(tbl, pq_path)
        burned_parquet = cogzilla.burn_zones(grid, str(pq_path), attribute="cls")
        np.testing.assert_array_equal(burned_parquet, burned_arrow)

    # Mixed SRIDs across rows must raise an explicit ValueError (both Arrow and plain Parquet).
    ewkb_4326 = _make_ewkb_polygon([(1, 1), (5, 1), (5, 5), (1, 5), (1, 1)], srid=4326)
    mixed_rows = pa.table(
        {"geometry": [ewkb_3857, ewkb_4326], "cls": pa.array([7, 8], type=pa.int32())}
    )
    with pytest.raises(ValueError, match="mixed EWKB SRID"):
        cogzilla.burn_zones(grid, mixed_rows, attribute="cls")

    mixed_pq = tmp_path / "plain_mixed_srid.parquet"
    pq.write_table(mixed_rows, mixed_pq)
    with pytest.raises(ValueError, match="mixed EWKB SRID"):
        cogzilla.burn_zones(grid, str(mixed_pq), attribute="cls")

    # Mixed SRIDs within a single GeometryCollection must also raise an explicit ValueError.
    mixed_gc = _make_ewkb_geometry_collection([ewkb_3857, ewkb_4326])
    mixed_gc_tbl = pa.table({"geometry": [mixed_gc], "cls": pa.array([7], type=pa.int32())})
    with pytest.raises(ValueError, match="mixed EWKB SRID"):
        cogzilla.burn_zones(grid, mixed_gc_tbl, attribute="cls")


def test_raster_array_crs_parity_with_geobox_on_utm():
    """array.crs == array.geobox.crs on a UTM grid."""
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
    read_arr = ds.read(utm_centered, resampling="nearest")
    assert read_arr.crs == read_arr.geobox.crs == utm_centered.crs
    assert read_arr.crs.startswith("EPSG:326")


def test_raster_array_xarray_crs_parity_on_utm():
    """to_xarray().attrs['crs'] must match RasterArray.crs on a UTM grid."""
    xr = pytest.importorskip("xarray")
    utm_gbox = cogzilla.GeoBox.from_bbox(
        [500_000.0, 4_500_000.0, 500_160.0, 4_500_160.0],
        crs="EPSG:32615",
        width=16,
        height=16,
    )
    src = np.full((1, 16, 16), 9, dtype=np.uint8)
    arr = cogzilla.RasterArray.from_numpy(src, utm_gbox)
    da = arr.to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.attrs["crs"] == arr.crs == "EPSG:32615"
