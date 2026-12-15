"""Test the RasterArray DLPack protocol."""

from __future__ import annotations

import ctypes
import gc
import resource
import sys
import warnings

import numpy as np
import pytest

import cogzilla
from test_cogzilla import _make_minimal_geotiff_bytes


DTYPES = (
    "bool",
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
    "float32",
    "float64",
)


def _raster_from_numpy(dtype):
    geobox = cogzilla.GeoBox.from_bbox(
        [0.0, 0.0, 16.0, 8.0], crs="EPSG:4326", width=16, height=8
    )
    values = np.arange(2 * 8 * 16).reshape(2, 8, 16)
    if dtype == "bool":
        values = values % 2
    return cogzilla.RasterArray.from_numpy(values.astype(dtype), geobox)


@pytest.fixture
def raster():
    return _raster_from_numpy("uint16")


@pytest.fixture
def small_raster():
    dataset = cogzilla.open_cog(_make_minimal_geotiff_bytes(8, 8))
    geobox = cogzilla.GeoBox.from_bbox(
        [0.0, 0.0, 8.0, 8.0], crs="EPSG:4326", width=8, height=8
    )
    return dataset.read(geobox, resampling="nearest")


def _data_pointer(array):
    return array.__array_interface__["data"][0]


@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_values_equal(dtype):
    raster = _raster_from_numpy(dtype)
    source = raster.data
    exported = np.from_dlpack(raster)
    assert exported.dtype == source.dtype == np.dtype(dtype)
    assert exported.shape == source.shape
    assert exported.strides == source.strides
    np.testing.assert_array_equal(exported, source)


def test_numpy_zero_copy_pointer(raster):
    first = np.from_dlpack(raster)
    second = np.from_dlpack(raster)
    assert _data_pointer(first) == _data_pointer(second) == _data_pointer(raster.data)


@pytest.mark.parametrize("max_version", (None, (1, 0), (1, 1)))
def test_readonly(raster, max_version, monkeypatch):
    capsule = raster.__dlpack__(max_version=max_version)
    # NumPy picks its own max_version. Feed it the capsule exported for this case.
    monkeypatch.setattr(type(raster), "__dlpack__", lambda self, **kwargs: capsule)
    exported = np.from_dlpack(raster)
    assert exported.flags.writeable is False


def _capsule_name(capsule):
    is_valid = ctypes.pythonapi.PyCapsule_IsValid
    is_valid.argtypes = (ctypes.py_object, ctypes.c_char_p)
    is_valid.restype = ctypes.c_int
    for name in (b"dltensor", b"dltensor_versioned"):
        if is_valid(capsule, name):
            return name.decode("ascii")
    pytest.fail("capsule has neither DLPack name")


@pytest.mark.parametrize(
    ("max_version", "name"),
    (
        (None, "dltensor"),
        ((0, 8), "dltensor"),
        ((1, 0), "dltensor_versioned"),
        ((1, 1), "dltensor_versioned"),
        ((2, 0), "dltensor_versioned"),
    ),
)
def test_capsule_names(raster, max_version, name):
    assert _capsule_name(raster.__dlpack__(max_version=max_version)) == name


@pytest.mark.parametrize(("copy", "shares_pointer"), ((None, True), (True, False), (False, True)))
def test_copy_argument(raster, copy, shares_pointer):
    exported = np.from_dlpack(raster, copy=copy)
    assert (_data_pointer(exported) == _data_pointer(raster.data)) is shares_pointer


@pytest.mark.parametrize("dl_device", (None, (1, 0), (2, 0)))
def test_dl_device_argument(raster, dl_device):
    if dl_device == (2, 0):
        with pytest.raises(ValueError):
            raster.__dlpack__(dl_device=dl_device)
    else:
        assert _capsule_name(raster.__dlpack__(dl_device=dl_device)) == "dltensor"


def _check_peak_rss(operation, label):
    gc.collect()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(2):
        for _ in range(100_000):
            value = operation()
            del value
        gc.collect()
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes and Linux reports KiB.
    bytes_per_unit = 1 if sys.platform == "darwin" else 1024
    growth_bytes = (after - before) * bytes_per_unit
    unit = "bytes" if bytes_per_unit == 1 else "KiB"
    print(f"{label}: ru_maxrss {before} -> {after} {unit}, growth {growth_bytes} bytes")
    assert growth_bytes < 50_000_000


def test_unconsumed_capsules_do_not_leak(small_raster):
    _check_peak_rss(small_raster.__dlpack__, "unconsumed capsules")


def test_consumed_arrays_do_not_leak(small_raster):
    _check_peak_rss(lambda: np.from_dlpack(small_raster), "consumed NumPy arrays")


def test_torch_roundtrip(small_raster):
    torch = pytest.importorskip("torch")
    expected = torch.from_numpy(small_raster.data.copy())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exported = torch.from_dlpack(small_raster)
    assert not caught
    assert exported.device.type == "cpu"
    torch.testing.assert_close(exported, expected)
