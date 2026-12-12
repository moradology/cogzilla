#!/usr/bin/env python3
"""Unit tests for benches/oracle_lib.py (#505)."""

from __future__ import annotations

import ast
import io
import json
import os
import random
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import oracle_lib as olib

try:
    import numpy as np
except ImportError:
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds
except ImportError:
    rasterio = None

try:
    import projection_oracle as poracle
except ImportError:
    poracle = None

try:
    import titiler_diff_oracle as toracle
except ImportError:
    toracle = None

try:
    import adversarial_diff_oracle as aoracle
except ImportError:
    aoracle = None


class OracleLibTests(unittest.TestCase):

    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_validity_band_is_positive_for_int8_internal_mask(self):
        data = np.array([[[-5, 3], [7, -1]]], dtype=np.int8)
        with MemoryFile() as mem:
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with mem.open(driver="GTiff", width=2, height=2, count=1, dtype="int8") as ds:
                    ds.write(data)
                    ds.write_mask(np.array([[255, 0], [255, 255]], dtype=np.uint8))
            with mem.open() as ds:
                out = olib.read_with_validity_band(ds)
        self.assertEqual(out.shape, (2, 2, 2))
        np.testing.assert_array_equal(out[0], data[0])
        np.testing.assert_array_equal(out[1] > 0, [[True, False], [True, True]])
    def test_compare_json_normalizes_base_and_volatile(self):
        a = {"url": "http://127.0.0.1:18823/searches/abc", "lastused": "2026-01-01", "v": 1.0000000001}
        b = {"url": "http://127.0.0.1:18821/searches/abc", "usecount": 42, "v": 1.0}
        ok, _ = olib.compare_json(a, b, base_a="http://127.0.0.1:18823", base_b="http://127.0.0.1:18821")
        self.assertTrue(ok)

        c = {"url": "http://127.0.0.1:18821/searches/xyz", "v": 1.0}
        ok2, note2 = olib.compare_json(a, c, base_a="http://127.0.0.1:18823", base_b="http://127.0.0.1:18821")
        self.assertFalse(ok2)
        self.assertIn("$.url", note2)

    def test_same_place(self):
        ra = SimpleNamespace(headers={"content-crs": "<http://www.opengis.net/def/crs/EPSG/0/4326>", "content-bbox": "0.0,1.0,2.0,3.0"})
        rb = SimpleNamespace(headers={"content-crs": "<http://www.opengis.net/def/crs/EPSG/0/4326>", "content-bbox": "0.0,1.0,2.0000001,3.0"})
        ok, _ = olib.same_place(ra, rb)
        self.assertTrue(ok)

        rc = SimpleNamespace(headers={"content-crs": "<http://www.opengis.net/def/crs/EPSG/0/3857>", "content-bbox": "0.0,1.0,2.0,3.0"})
        ok2, note2 = olib.same_place(ra, rc)
        self.assertFalse(ok2)
        self.assertIn("content-crs", note2)

    def test_stats_and_zonal_diff(self):
        a = {
            "b1": {
                "mean": 100.0,
                "std": 10.0,
                "count": 1000,
                "valid_pixels": 1000,
                "masked_pixels": 100,
                "valid_percent": 90.9,
                "histogram": [[400, 600], [0.0, 50.0, 100.0]],
            }
        }
        b = {
            "b1": {
                "mean": 102.0,
                "std": 10.1,
                "count": 1010,
                "valid_pixels": 1010,
                "masked_pixels": 102,
                "valid_percent": 91.5,
                "histogram": [[405, 605], [0.0, 50.0, 100.0]],
            }
        }
        self.assertIsNone(olib.stats_diff(a, b))
        self.assertIsNotNone(olib.zonal_diff(a, b))

        za = {"properties": {"statistics": {"b1": {"mean": 42.0, "count": 100.0}}}}
        zb = {"properties": {"statistics": {"b1": {"mean": 42.0 + 1e-7, "count": 100.0}}}}
        self.assertIsNone(olib.zonal_diff(za, zb))

    def test_stats_diff_catches_count_mask_percent_and_histogram_regressions(self):
        base = {
            "b1": {
                "mean": 50.0,
                "std": 5.0,
                "count": 1000,
                "valid_pixels": 1000,
                "masked_pixels": 200,
                "valid_percent": 83.33,
                "histogram": [[300, 500, 200], [0.0, 33.3, 66.6, 100.0]],
            }
        }
        self.assertIsNone(olib.stats_diff(base, base))

        # valid_percent regression (> 1.0 percentage point)
        bad_vp = json.loads(json.dumps(base))
        bad_vp["b1"]["valid_percent"] = 80.0
        d_vp = olib.stats_diff(bad_vp, base)
        self.assertIsNotNone(d_vp)
        self.assertIn("valid_percent", d_vp)

        # count regression (> 3% and > 2 units)
        bad_cnt = json.loads(json.dumps(base))
        bad_cnt["b1"]["count"] = 900
        d_cnt = olib.stats_diff(bad_cnt, base)
        self.assertIsNotNone(d_cnt)
        self.assertIn("count", d_cnt)

        # valid_pixels regression
        bad_valid = json.loads(json.dumps(base))
        bad_valid["b1"]["valid_pixels"] = 850
        d_valid = olib.stats_diff(bad_valid, base)
        self.assertIsNotNone(d_valid)
        self.assertIn("valid_pixels", d_valid)

        # masked_pixels regression
        bad_masked = json.loads(json.dumps(base))
        bad_masked["b1"]["masked_pixels"] = 250
        d_masked = olib.stats_diff(bad_masked, base)
        self.assertIsNotNone(d_masked)
        self.assertIn("masked_pixels", d_masked)

        # histogram distribution (L1 > 0.08) regression
        bad_hist_l1 = json.loads(json.dumps(base))
        bad_hist_l1["b1"]["histogram"] = [[700, 200, 100], [0.0, 33.3, 66.6, 100.0]]
        d_hl1 = olib.stats_diff(bad_hist_l1, base)
        self.assertIsNotNone(d_hl1)
        self.assertIn("histogram", d_hl1)

        # histogram bin-edge regression
        bad_hist_edges = json.loads(json.dumps(base))
        bad_hist_edges["b1"]["histogram"] = [[300, 500, 200], [0.0, 40.0, 70.0, 100.0]]
        d_hedges = olib.stats_diff(bad_hist_edges, base)
        self.assertIsNotNone(d_hedges)
        self.assertIn("histogram", d_hedges)

        # histogram count-sum regression
        bad_hist_sum = json.loads(json.dumps(base))
        bad_hist_sum["b1"]["histogram"] = [[30, 50, 20], [0.0, 33.3, 66.6, 100.0]]
        d_hsum = olib.stats_diff(bad_hist_sum, base)
        self.assertIsNotNone(d_hsum)
        self.assertIn("histogram", d_hsum)

    def test_compare_wmts_xml_both_modes(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1">
          <Contents>
            <Layer>
              <ows:Title>demo</ows:Title>
              <ResourceURL template="http://HOST/tiles/{z}/{x}/{y}.png"/>
              <TileMatrixSetLink><TileMatrixSet>WebMercatorQuad</TileMatrixSet></TileMatrixSetLink>
            </Layer>
            <TileMatrixSet>
              <ows:Identifier>WebMercatorQuad</ows:Identifier>
              <TileMatrix><ows:Identifier>0</ows:Identifier></TileMatrix>
            </TileMatrixSet>
          </Contents>
        </Capabilities>"""
        a = xml.replace("HOST", "127.0.0.1:18823").encode()
        b = xml.replace("HOST", "127.0.0.1:18821").encode()
        ok_summary, _ = olib.compare_wmts_xml(a, b)
        self.assertTrue(ok_summary)
        ok_deep, _ = olib.compare_wmts_xml(a, b, base_a="http://127.0.0.1:18823", base_b="http://127.0.0.1:18821")
        self.assertTrue(ok_deep)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_and_response_dispatch(self):
        arr = np.zeros((2, 8, 8), dtype=np.uint8)
        arr[0] = 42
        arr[1] = 255
        buf = io.BytesIO()
        np.save(buf, arr)
        raw = buf.getvalue()
        ok, _ = olib.compare_response("application/x-binary", raw, raw)
        self.assertTrue(ok)

        arr2 = arr.copy()
        arr2[0] = 99
        buf2 = io.BytesIO()
        np.save(buf2, arr2)
        raw2 = buf2.getvalue()
        ok2, _ = olib.compare_response("application/x-binary", raw, raw2)
        self.assertFalse(ok2)

        # compare_npy checks values by default and when check_values=True (#950).
        ok_npy_same, _ = olib.compare_npy(raw, raw)
        self.assertTrue(ok_npy_same)
        ok_npy_diff_default, _ = olib.compare_npy(raw, raw2)
        self.assertFalse(ok_npy_diff_default)
        ok_npy_diff_explicit, _ = olib.compare_npy(raw, raw2, check_values=True)
        self.assertFalse(ok_npy_diff_explicit)
        # Explicit shape-only mode still passes same-shape wrong-value arrays.
        ok_npy_shape_only, _ = olib.compare_npy(raw, raw2, check_values=False)
        self.assertTrue(ok_npy_shape_only)

        # Unmasked (return_mask=false) 1-band float arrays also catch value regressions.
        f1 = np.full((1, 8, 8), 10.0, dtype=np.float32)
        f2 = np.full((1, 8, 8), 25.0, dtype=np.float32)
        bf1, bf2 = io.BytesIO(), io.BytesIO()
        np.save(bf1, f1)
        np.save(bf2, f2)
        ok_f_same, _ = olib.compare_npy(bf1.getvalue(), bf1.getvalue(), check_values=True, masked=False)
        self.assertTrue(ok_f_same)
        ok_f_diff, _ = olib.compare_npy(bf1.getvalue(), bf2.getvalue(), check_values=True, masked=False)
        self.assertFalse(ok_f_diff)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_float64_returns_native_bool_and_json_serializable(self):
        # Issue #1142: float comparisons must return native Python `bool` (not `np.bool_`)
        # so JSON report serialization does not fail under NumPy 2.x.
        a = np.full((1, 8, 8), 1.00, dtype=np.float64)
        b_pass = np.full((1, 8, 8), 1.01, dtype=np.float64)
        b_fail = np.full((1, 8, 8), 5.00, dtype=np.float64)

        def to_npy(arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        raw_a, raw_pass, raw_fail = to_npy(a), to_npy(b_pass), to_npy(b_fail)

        ok_pass, detail_pass = olib.compare_arrays(raw_a, raw_pass, masked=False)
        self.assertTrue(ok_pass)
        self.assertIs(type(ok_pass), bool)
        self.assertEqual(json.loads(json.dumps({"ok": ok_pass, "detail": detail_pass}))["ok"], True)

        ok_fail, detail_fail = olib.compare_arrays(raw_a, raw_fail, masked=False)
        self.assertFalse(ok_fail)
        self.assertIs(type(ok_fail), bool)
        self.assertEqual(json.loads(json.dumps({"ok": ok_fail, "detail": detail_fail}))["ok"], False)

        # Also verify through compare_npy wrapper.
        ok_npy_pass, detail_npy_pass = olib.compare_npy(raw_a, raw_pass, check_values=True, masked=False)
        self.assertTrue(ok_npy_pass)
        self.assertIs(type(ok_npy_pass), bool)
        self.assertEqual(json.loads(json.dumps({"ok": ok_npy_pass, "detail": detail_npy_pass}))["ok"], True)

        ok_npy_fail, detail_npy_fail = olib.compare_npy(raw_a, raw_fail, check_values=True, masked=False)
        self.assertFalse(ok_npy_fail)
        self.assertIs(type(ok_npy_fail), bool)
        self.assertEqual(json.loads(json.dumps({"ok": ok_npy_fail, "detail": detail_npy_fail}))["ok"], False)

    @unittest.skipIf(np is None or Image is None, "numpy or PIL not installed")
    def test_compare_images_and_response_dispatch(self):
        img = Image.fromarray(np.full((16, 16, 4), [10, 20, 30, 255], dtype=np.uint8), mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        ok, note = olib.compare_response("image/png", raw, raw)
        self.assertTrue(ok)
        self.assertIn("PSNR=99.0dB", note)

        # Translucent alpha (e.g. 128 vs 255) must fail compare_images (#555).
        img_half = Image.fromarray(np.full((16, 16, 4), [10, 20, 30, 128], dtype=np.uint8), mode="RGBA")
        buf_half = io.BytesIO()
        img_half.save(buf_half, format="PNG")
        raw_half = buf_half.getvalue()
        ok_same, _ = olib.compare_images(raw_half, raw_half)
        self.assertTrue(ok_same)
        ok_bin, note_bin = olib.compare_images(raw, raw_half)
        self.assertFalse(ok_bin)
        self.assertIn("aMAE=", note_bin)

    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_compare_geotiffs_both_modes(self):
        arr = np.zeros((2, 16, 16), dtype=np.uint8)
        arr[0] = 77
        arr[1] = 255
        with MemoryFile() as mem:
            with mem.open(
                driver="GTiff",
                height=16,
                width=16,
                count=2,
                dtype="uint8",
                crs=CRS.from_epsg(3857),
                transform=from_bounds(0, 0, 16, 16, 16, 16),
            ) as dst:
                dst.write(arr)
            tif = mem.read()
        ok_meta, _ = olib.compare_geotiffs(tif, tif, compare_pixels=False)
        self.assertTrue(ok_meta)
        ok_px, _ = olib.compare_geotiffs(tif, tif, compare_pixels=True)
        self.assertTrue(ok_px)
        ok_default, _ = olib.compare_geotiffs(tif, tif)
        self.assertTrue(ok_default)
        ok_disp, _ = olib.compare_response("image/tiff; application=geotiff", tif, tif)
        self.assertTrue(ok_disp)

        # Same dimensions, CRS, and bounds, but different pixel values must fail by default (#950).
        arr_bad = arr.copy()
        arr_bad[0] = 199
        with MemoryFile() as mem_bad:
            with mem_bad.open(
                driver="GTiff",
                height=16,
                width=16,
                count=2,
                dtype="uint8",
                crs=CRS.from_epsg(3857),
                transform=from_bounds(0, 0, 16, 16, 16, 16),
            ) as dst:
                dst.write(arr_bad)
            tif_bad = mem_bad.read()

        ok_bad_default, _ = olib.compare_geotiffs(tif, tif_bad)
        self.assertFalse(ok_bad_default)
        ok_bad_px, _ = olib.compare_geotiffs(tif, tif_bad, compare_pixels=True)
        self.assertFalse(ok_bad_px)
        ok_bad_meta, _ = olib.compare_geotiffs(tif, tif_bad, compare_pixels=False)
        self.assertTrue(ok_bad_meta)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_native_int64_and_uint64_above_2_pow_53(self):
        # Issue #950 (Oracle priority 1 of 8): integer arrays must be compared natively
        # without casting to float64, where 2**53 and 2**53 + 1 are indistinguishable.
        def to_npy(arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        # Negative control: 1 valid uint64 sample = 2**53 vs 2**53 + 1 (masked=True).
        u_a = np.zeros((2, 2, 2), dtype=np.uint64)
        u_a[0, 0, 0] = np.uint64(2**53)
        u_a[1, 0, 0] = np.uint64(np.iinfo(np.uint64).max)
        u_b = u_a.copy()
        u_b[0, 0, 0] = np.uint64(2**53 + 1)

        raw_ua, raw_ub = to_npy(u_a), to_npy(u_b)
        ok_same, _ = olib.compare_arrays(raw_ub, raw_ub)
        self.assertTrue(ok_same)
        ok_diff, note_diff = olib.compare_arrays(raw_ua, raw_ub)
        self.assertFalse(ok_diff, f"expected uint64 2**53 vs 2**53+1 mismatch, got pass: {note_diff}")
        self.assertIs(type(ok_diff), bool)
        ok_npy_diff, _ = olib.compare_npy(raw_ua, raw_ub)
        self.assertFalse(ok_npy_diff)
        ok_resp_diff, _ = olib.compare_response("application/x-binary", raw_ua, raw_ub)
        self.assertFalse(ok_resp_diff)

        # Unmasked (return_mask=false) uint64 array with 2**53 vs 2**53 + 1.
        u_unmasked_a = np.zeros((1, 2, 2), dtype=np.uint64)
        u_unmasked_a[0, 0, 0] = np.uint64(2**53)
        u_unmasked_b = np.zeros((1, 2, 2), dtype=np.uint64)
        u_unmasked_b[0, 0, 0] = np.uint64(2**53 + 1)
        ok_unmasked_same, _ = olib.compare_arrays(to_npy(u_unmasked_b), to_npy(u_unmasked_b), masked=False)
        self.assertTrue(ok_unmasked_same)
        ok_unmasked_diff, _ = olib.compare_arrays(to_npy(u_unmasked_a), to_npy(u_unmasked_b), masked=False)
        self.assertFalse(ok_unmasked_diff)

        # Signed int64 negative controls: +2**53 vs +2**53+1 and -2**53 vs -2**53-1.
        i_min = np.iinfo(np.int64).min
        i_max = np.iinfo(np.int64).max
        for va, vb in [(2**53, 2**53 + 1), (-(2**53), -(2**53) - 1)]:
            ia = np.full((2, 2, 2), i_min, dtype=np.int64)
            ia[0, 0, 0] = np.int64(va)
            ia[1, 0, 0] = np.int64(i_max)
            ib = ia.copy()
            ib[0, 0, 0] = np.int64(vb)
            ok_i, _ = olib.compare_arrays(to_npy(ia), to_npy(ib))
            self.assertFalse(ok_i, f"expected int64 {va} vs {vb} mismatch")

        # Smooth mode with extreme int64 / uint64 values must not overflow or underflow.
        ext_a = np.full((2, 2, 2), i_min, dtype=np.int64)
        ext_a[0, 0, 0] = np.int64(i_min)
        ext_a[1, 0, 0] = np.int64(i_max)
        ext_b = ext_a.copy()
        ext_b[0, 0, 0] = np.int64(i_max)
        ok_ext, _ = olib.compare_arrays(to_npy(ext_a), to_npy(ext_b), smooth=True)
        self.assertFalse(ok_ext)

    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_compare_geotiffs_catches_internal_mask_mismatch_and_native_uint64(self):
        # Issue #950 (Oracle priority 1 of 8): two 2x2 GeoTIFFs whose data bands match
        # identically but whose internal masks differ at one pixel must fail comparison.
        from rasterio.enums import ColorInterp

        def make_internal_mask_tif(data: np.ndarray, mask: np.ndarray) -> bytes:
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with MemoryFile() as mem:
                    with mem.open(
                        driver="GTiff",
                        height=data.shape[1],
                        width=data.shape[2],
                        count=data.shape[0],
                        dtype=str(data.dtype),
                        crs=CRS.from_epsg(3857),
                        transform=from_bounds(0, 0, 2, 2, 2, 2),
                    ) as dst:
                        dst.write(data)
                        dst.write_mask(mask)
                    return mem.read()

        data_1b = np.array([[[10, 20], [30, 40]]], dtype=np.uint8)
        mask_all_valid = np.array([[255, 255], [255, 255]], dtype=np.uint8)
        mask_one_masked = np.array([[255, 255], [255, 0]], dtype=np.uint8)

        tif_a = make_internal_mask_tif(data_1b, mask_all_valid)
        tif_b = make_internal_mask_tif(data_1b, mask_one_masked)

        ok_same, _ = olib.compare_geotiffs(tif_b, tif_b)
        self.assertTrue(ok_same)

        # Negative control: identical 1-band data, 1 pixel differs in internal mask.
        ok_diff, note_diff = olib.compare_geotiffs(tif_a, tif_b)
        self.assertFalse(ok_diff, f"expected internal mask mismatch to fail, got pass: {note_diff}")
        self.assertIn("mask", note_diff.lower())
        ok_diff_unmasked, _ = olib.compare_geotiffs(tif_a, tif_b, masked=False)
        self.assertFalse(ok_diff_unmasked)
        ok_diff_resp, _ = olib.compare_response("image/tiff; application=geotiff", tif_a, tif_b)
        self.assertFalse(ok_diff_resp)

        # Positive control: matching internal mask ignores raw pixel difference at the masked pixel.
        data_1b_masked_diff = data_1b.copy()
        data_1b_masked_diff[0, 1, 1] = 250
        tif_b_masked_diff = make_internal_mask_tif(data_1b_masked_diff, mask_one_masked)
        ok_ignored, _ = olib.compare_geotiffs(tif_b, tif_b_masked_diff)
        self.assertTrue(ok_ignored)

        # 3-band RGB 2x2 GeoTIFF with identical data bands but differing internal mask must fail.
        data_3b = np.stack([data_1b[0], data_1b[0] + 1, data_1b[0] + 2], axis=0)
        tif_rgb_a = make_internal_mask_tif(data_3b, mask_all_valid)
        tif_rgb_b = make_internal_mask_tif(data_3b, mask_one_masked)
        ok_rgb_same, _ = olib.compare_geotiffs(tif_rgb_b, tif_rgb_b)
        self.assertTrue(ok_rgb_same)
        ok_rgb_diff, _ = olib.compare_geotiffs(tif_rgb_a, tif_rgb_b)
        self.assertFalse(ok_rgb_diff)

        # Float32 GeoTIFF with trailing alpha band (TiTiler format): alpha mismatch must fail.
        def make_f32_alpha_tif(alpha_band: np.ndarray) -> bytes:
            with MemoryFile() as mem:
                with mem.open(
                    driver="GTiff",
                    height=2,
                    width=2,
                    count=2,
                    dtype="float32",
                    crs=CRS.from_epsg(3857),
                    transform=from_bounds(0, 0, 2, 2, 2, 2),
                ) as dst:
                    dst.colorinterp = (ColorInterp.gray, ColorInterp.alpha)
                    dst.write(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), 1)
                    dst.write(alpha_band, 2)
                return mem.read()

        f32_a = make_f32_alpha_tif(np.array([[255.0, 255.0], [255.0, 255.0]], dtype=np.float32))
        f32_b = make_f32_alpha_tif(
            np.array([[255.0, 255.0], [255.0, np.finfo(np.float32).min]], dtype=np.float32)
        )
        self.assertTrue(olib.compare_geotiffs(f32_a, f32_a)[0])
        self.assertFalse(olib.compare_geotiffs(f32_a, f32_b)[0])

        # Native uint64 GeoTIFF: 2**53 vs 2**53 + 1 must fail.
        u64_a = np.full((1, 2, 2), np.uint64(2**53), dtype=np.uint64)
        u64_b = np.full((1, 2, 2), np.uint64(2**53 + 1), dtype=np.uint64)
        tif_u64_a = make_internal_mask_tif(u64_a, mask_all_valid)
        tif_u64_b = make_internal_mask_tif(u64_b, mask_all_valid)
        self.assertTrue(olib.compare_geotiffs(tif_u64_a, tif_u64_a)[0])
        self.assertFalse(olib.compare_geotiffs(tif_u64_a, tif_u64_b)[0])

    def test_compare_response_json_dispatch(self):
        a = json.dumps({"x": 1, "lastused": "t1"}).encode()
        b = json.dumps({"x": 1, "lastused": "t2"}).encode()
        ok, _ = olib.compare_response("application/json", a, b)
        self.assertTrue(ok)

    @unittest.skipIf(toracle is None, "titiler_diff_oracle dependencies not installed")
    def test_titiler_resolve_families_fails_when_explicit_mosaic_missing(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            # Explicitly passing the default family list (e.g. CI --families cog,stac,mosaicjson)
            # must fail rather than silently skipping mosaicjson (#950).
            with self.assertRaises(SystemExit) as ctx_all:
                toracle.resolve_families("cog,stac,mosaicjson")
            self.assertIn("titiler.mosaic", str(ctx_all.exception))

            with self.assertRaises(SystemExit) as ctx_one:
                toracle.resolve_families("mosaicjson")
            self.assertIn("titiler.mosaic", str(ctx_one.exception))

            # Omitting --families (None) still allows skipping optional mosaicjson locally.
            active = toracle.resolve_families(None)
            self.assertEqual(active, {"cog", "stac"})

    @unittest.skipIf(toracle is None, "titiler_diff_oracle dependencies not installed")
    def test_titiler_check_error_status_enforces_expected_codes(self):
        # Exact expected status rejects any mismatched or wrong code.
        self.assertTrue(toracle.check_error_status("status_exact:422", 422, 422)[0])
        self.assertFalse(toracle.check_error_status("status_exact:422", 400, 422)[0])
        self.assertFalse(toracle.check_error_status("status_exact:422", 413, 413)[0])

        # Allowed-set status accepts listed codes and rejects unrelated 4xx codes like 413.
        self.assertTrue(toracle.check_error_status("status_in:400,422", 400, 422)[0])
        self.assertTrue(toracle.check_error_status("status_in:404,422", 404, 422)[0])
        self.assertFalse(toracle.check_error_status("status_in:400,422", 413, 422)[0])
        self.assertFalse(toracle.check_error_status("status_in:400,422", 404, 422)[0])

        # Open 4xx still rejects 5xx/2xx.
        self.assertTrue(toracle.check_error_status("status_4xx", 400, 422)[0])
        self.assertFalse(toracle.check_error_status("status_4xx", 500, 422)[0])

    @unittest.skipIf(toracle is None or np is None, "titiler_diff_oracle or numpy not installed")
    def test_titiler_serialize_summary_handles_numpy_scalars(self):
        summary = [
            {
                "endpoint": "GET /cog/tiles/1/0/0.npy (float64)",
                "ok": np.bool_(True),
                "cogzilla_ms": np.float64(1.25),
                "titiler_ms": np.float64(12.5),
                "speedup": np.float64(10.0),
                "parity": "float64 (2, 8, 8)",
            },
            {
                "endpoint": "GET /cog/tiles/1/0/1.npy (mismatch)",
                "ok": np.bool_(False),
                "cogzilla_ms": np.float64(2.0),
                "titiler_ms": np.float64(10.0),
                "speedup": np.float64(5.0),
                "parity": "mean 1 vs 5",
            },
        ]
        parsed = json.loads(toracle.serialize_summary(summary))
        self.assertEqual(len(parsed), 2)
        self.assertIs(parsed[0]["ok"], True)
        self.assertIs(parsed[1]["ok"], False)
        self.assertAlmostEqual(parsed[0]["speedup"], 10.0)

    def test_zarr_parity_oracle_has_no_bare_asserts(self):
        # Under `python -O`, bare `assert` statements are stripped; zarr_parity_oracle.py
        # must use explicit runtime checks instead (#950).
        zarr_oracle_path = Path(__file__).resolve().parent / "zarr_parity_oracle.py"
        tree = ast.parse(zarr_oracle_path.read_text(), filename=str(zarr_oracle_path))
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(assert_lines, [], f"Bare assert statements found in zarr_parity_oracle.py at lines {assert_lines}")

    @unittest.skipIf(poracle is None, "projection_oracle dependencies not installed")
    def test_projection_oracle_5xx_is_failure_not_refused(self):
        for code in (500, 502, 503, None):
            tag, failed, _ = poracle.classify_case_result(code, 0.0, 0, 10.0, "internal error", crs_def="EPSG:3857")
            self.assertEqual(tag, "ERROR")
            self.assertTrue(failed)

        tag_404, failed_404, _ = poracle.classify_case_result(404, 0.0, 0, 10.0, "outside bounds", crs_def="EPSG:3857")
        self.assertEqual(tag_404, "WRONG")
        self.assertTrue(failed_404)

        tag_422, failed_422, _ = poracle.classify_case_result(422, 0.0, 0, 10.0, "unsupported CRS", crs_def="EPSG:3857")
        self.assertEqual(tag_422, "WRONG")
        self.assertTrue(failed_422)

        for crs, msg, expected in [
            ("EPSG:3857", "unsupported CRS in GeoTIFF", True),
            ("EPSG:9311", "unsupported CRS in GeoTIFF", False),
            ("EPSG:9311", "invalid band", True),
        ]:
            _, failed, _ = poracle.classify_case_result(400, 0.0, 0, 10.0, msg, crs_def=crs)
            self.assertEqual(failed, expected)

        tag_ok, failed_ok, _ = poracle.classify_case_result(200, 0.1, 0, 10.0, "", crs_def="EPSG:3857")
        self.assertEqual(tag_ok, "ok")
        self.assertFalse(failed_ok)

    def test_dsn_from_env_precedence_defaults_and_escaping(self):
        # Empty environment uses built-in defaults.
        self.assertEqual(
            olib.dsn_from_env({}),
            "postgresql://username:password@127.0.0.1:5439/postgis",
        )

        # DATABASE_URL takes precedence over all PG* variables.
        self.assertEqual(
            olib.dsn_from_env(
                {
                    "DATABASE_URL": "postgresql://explicit@db.internal:5432/prod",
                    "PGUSER": "ignored",
                    "PGPORT": "9999",
                }
            ),
            "postgresql://explicit@db.internal:5432/prod",
        )

        # Empty DATABASE_URL falls back to PG* variables; PGSTAC_PORT overrides default 5439.
        self.assertEqual(
            olib.dsn_from_env({"DATABASE_URL": "", "PGSTAC_PORT": "5440"}),
            "postgresql://username:password@127.0.0.1:5440/postgis",
        )

        # PGPORT takes precedence over PGSTAC_PORT; user/password special chars are escaped.
        self.assertEqual(
            olib.dsn_from_env(
                {
                    "PGUSER": "ops/admin",
                    "PGPASSWORD": "p@ss/w:rd%",
                    "PGHOST": "pg.local",
                    "PGPORT": "5433",
                    "PGSTAC_PORT": "5440",
                    "PGDATABASE": "stac",
                }
            ),
            "postgresql://ops%2Fadmin:p%40ss%2Fw%3Ard%25@pg.local:5433/stac",
        )

        # Zero-arg call reads from os.environ.
        with mock.patch.dict(os.environ, {"PGHOST": "envhost", "PGSTAC_PORT": "6432"}, clear=True):
            self.assertEqual(
                olib.dsn_from_env(),
                "postgresql://username:password@envhost:6432/postgis",
            )

    def test_parse_zooms(self):
        self.assertEqual(olib.parse_zooms("5"), [5])
        self.assertEqual(olib.parse_zooms("5-8"), [5, 6, 7, 8])
        self.assertEqual(olib.parse_zooms("5-7,10, 12-13"), [5, 6, 7, 10, 12, 13])
        self.assertEqual(olib.parse_zooms(""), [])

    def test_wait_ready_with_client_retries_and_timeout(self):
        attempts = [RuntimeError("conn refused"), SimpleNamespace(status_code=503), SimpleNamespace(status_code=200)]

        class FakeClient:
            def __init__(self, responses):
                self._responses = list(responses)
                self.calls = 0

            def get(self, url, timeout=1.0):
                self.calls += 1
                item = self._responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        client = FakeClient(attempts)
        olib.wait_ready("http://127.0.0.1:1/healthz", timeout_s=2.0, poll_s=0.001, client=client)
        self.assertEqual(client.calls, 3)

        failing = FakeClient([SimpleNamespace(status_code=503)] * 20)
        with self.assertRaises(RuntimeError):
            olib.wait_ready("http://127.0.0.1:1/healthz", timeout_s=0.01, poll_s=0.002, client=failing)

    def test_stats_diff_and_zonal_diff_reject_nan_inf_and_bool(self):
        base = {
            "b1": {
                "mean": 50.0,
                "std": 5.0,
                "count": 1000,
                "valid_pixels": 1000,
                "masked_pixels": 200,
                "valid_percent": 83.33,
                "histogram": [[300, 500, 200], [0.0, 33.3, 66.6, 100.0]],
            }
        }
        # NaN / Inf in any numeric stats field must never silently pass (#950).
        for field in ("mean", "valid_percent", "count", "valid_pixels", "masked_pixels"):
            bad = json.loads(json.dumps(base))
            bad["b1"][field] = float("nan")
            d = olib.stats_diff(bad, base)
            self.assertIsNotNone(d, f"expected NaN in {field} to fail stats_diff")
            self.assertIn(field, d)

        bad_inf = json.loads(json.dumps(base))
        bad_inf["b1"]["mean"] = float("inf")
        self.assertIsNotNone(olib.stats_diff(bad_inf, base))

        bad_hist_edge_nan = json.loads(json.dumps(base))
        bad_hist_edge_nan["b1"]["histogram"][1][1] = float("nan")
        self.assertIsNotNone(olib.stats_diff(bad_hist_edge_nan, base))

        bad_hist_cnt_nan = json.loads(json.dumps(base))
        bad_hist_cnt_nan["b1"]["histogram"][0][0] = float("nan")
        self.assertIsNotNone(olib.stats_diff(bad_hist_cnt_nan, base))

        # zonal_diff must reject NaN and bool masquerading as int/float.
        z_ref = {"properties": {"statistics": {"b1": {"mean": 1.0, "count": 100.0}}}}
        z_nan = {"properties": {"statistics": {"b1": {"mean": float("nan"), "count": 100.0}}}}
        z_bool = {"properties": {"statistics": {"b1": {"mean": True, "count": 100.0}}}}
        self.assertIsNotNone(olib.zonal_diff(z_nan, z_ref))
        self.assertIsNotNone(olib.zonal_diff(z_bool, z_ref))

    def test_same_place_rejects_nan_and_inf_bbox(self):
        good = SimpleNamespace(
            headers={
                "content-crs": "<http://www.opengis.net/def/crs/EPSG/0/4326>",
                "content-bbox": "0.0,1.0,2.0,3.0",
            }
        )
        for bad_box in ("nan,1.0,2.0,3.0", "0.0,inf,2.0,3.0", "0.0,1.0,2.0"):
            bad = SimpleNamespace(
                headers={
                    "content-crs": "<http://www.opengis.net/def/crs/EPSG/0/4326>",
                    "content-bbox": bad_box,
                }
            )
            ok, _ = olib.same_place(bad, good)
            self.assertFalse(ok, f"expected content-bbox {bad_box!r} to fail same_place")

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_float_per_band_no_cancellation_and_nonfinite_parity(self):
        def to_npy(arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        # Negative control 1: cross-band cancellation (+20 on band 0, -20 on band 1 -> identical combined mean).
        ref = np.full((3, 8, 8), 100.0, dtype=np.float32)
        ref[2] = np.finfo(np.float32).max
        canc = ref.copy()
        canc[0] = 120.0
        canc[1] = 80.0
        ok_canc, note_canc = olib.compare_arrays(to_npy(canc), to_npy(ref))
        self.assertFalse(ok_canc, f"expected cross-band float cancellation to fail, got pass: {note_canc}")
        ok_npy_canc, _ = olib.compare_npy(to_npy(canc), to_npy(ref))
        self.assertFalse(ok_npy_canc)

        # Negative control 2: matching +inf pixel must not hide wildly wrong finite pixels.
        inf_ref = np.full((2, 8, 8), 10.0, dtype=np.float32)
        inf_ref[1] = np.finfo(np.float32).max
        inf_ref[0, 0, 0] = np.inf
        inf_bad = inf_ref.copy()
        inf_bad[0] = 500.0
        inf_bad[0, 0, 0] = np.inf
        ok_inf_bad, _ = olib.compare_arrays(to_npy(inf_bad), to_npy(inf_ref))
        self.assertFalse(ok_inf_bad, "expected matching +inf to not mask finite pixel divergence")
        # Positive control: matching +inf and matching finite pixels pass.
        ok_inf_same, _ = olib.compare_arrays(to_npy(inf_ref), to_npy(inf_ref))
        self.assertTrue(ok_inf_same)

        # Negative control 3: NaN at a valid pixel where reference is finite must fail.
        nan_bad = ref.copy()
        nan_bad[0, 0, 0] = np.nan
        ok_nan, note_nan = olib.compare_arrays(to_npy(nan_bad), to_npy(ref))
        self.assertFalse(ok_nan)
        self.assertIn("non-finite", note_nan)

    def test_check_stats_coverage_and_require_nonzero_cases(self):
        ref = {"valid_percent": 80.0, "count": 1000, "valid_pixels": 1000, "masked_pixels": 250}
        close = {"valid_percent": 80.5, "count": 1015, "valid_pixels": 1015, "masked_pixels": 252}
        self.assertIsNone(olib.check_stats_coverage(close, ref, "b1"))

        # Absent keys in one or both payloads are ignored without error.
        self.assertIsNone(olib.check_stats_coverage({"mean": 1.0}, {"mean": 1.0}, "b1"))

        for field, bad_val in (
            ("valid_percent", 100.0),
            ("count", 900),
            ("valid_pixels", 900),
            ("masked_pixels", 300),
            ("valid_percent", float("nan")),
            ("count", None),
        ):
            bad = dict(ref)
            bad[field] = bad_val
            diff = olib.check_stats_coverage(bad, ref, "b1")
            self.assertIsNotNone(diff, f"expected {field}={bad_val!r} to fail check_stats_coverage")
            self.assertIn(field, diff)

        ok_zero, msg_zero = olib.require_nonzero_cases(0, "--only 'nonexistent_typo'")
        self.assertFalse(ok_zero)
        self.assertIn("0 checks matched", msg_zero)
        self.assertIn("nonexistent_typo", msg_zero)
        ok_pos, _ = olib.require_nonzero_cases(5, "--only 'cog'")
        self.assertTrue(ok_pos)

    @unittest.skipIf(toracle is None, "titiler_diff_oracle dependencies not installed")
    def test_titiler_evaluate_response_rejects_unknown_kind(self):
        dummy = SimpleNamespace(content=b"{}", headers={}, json=lambda: {})
        ok, detail = toracle.evaluate_response("unknown_made_up_kind", "/cog/info", dummy, dummy)
        self.assertFalse(ok)
        self.assertIn("unknown kind", detail.lower())
        self.assertIn("unknown_made_up_kind", detail)

    @unittest.skipIf(toracle is None, "titiler_diff_oracle dependencies not installed")
    def test_titiler_evaluate_response_stats_check_coverage_and_nan(self):
        def make_resp(payload, headers=None):
            return SimpleNamespace(content=b"", headers=headers or {}, json=lambda: payload)

        ref_stats = {
            "b1": {
                "mean": 100.0,
                "std": 10.0,
                "count": 1000,
                "valid_pixels": 1000,
                "masked_pixels": 250,
                "valid_percent": 80.0,
            }
        }
        # Positive control: matching stats pass.
        self.assertTrue(toracle.evaluate_response("json_stats", "/cog/statistics", make_resp(ref_stats), make_resp(ref_stats))[0])

        # Negative controls: matching mean/std but wrong valid_percent / count / masked_pixels or NaN fail.
        for field, bad_val in (
            ("valid_percent", 100.0),
            ("count", 800),
            ("valid_pixels", 800),
            ("masked_pixels", 0),
            ("mean", float("nan")),
        ):
            bad = json.loads(json.dumps(ref_stats))
            bad["b1"][field] = bad_val
            ok, detail = toracle.evaluate_response("json_stats", "/cog/statistics", make_resp(bad), make_resp(ref_stats))
            self.assertFalse(ok, f"expected json_stats to fail on {field}={bad_val!r}, got pass: {detail}")

        # json_post_stats: count, valid_pixels and valid_percent are geometry-relative on both
        # servers and still compared; masked_pixels is window-relative in TiTiler and is not.
        ref_feat = {"type": "Feature", "properties": {"statistics": ref_stats}}
        self.assertTrue(
            toracle.evaluate_response("json_post_stats", "/cog/statistics", make_resp(ref_feat), make_resp(ref_feat))[0]
        )
        for field, bad_val in (("valid_percent", 100.0), ("count", 400), ("valid_pixels", 400)):
            bad_feat = json.loads(json.dumps(ref_feat))
            bad_feat["properties"]["statistics"]["b1"][field] = bad_val
            ok_post, detail_post = toracle.evaluate_response(
                "json_post_stats", "/cog/statistics", make_resp(bad_feat), make_resp(ref_feat)
            )
            self.assertFalse(ok_post, f"{field}={bad_val} passed: {detail_post}")
            self.assertIn(field, detail_post)
        window_relative = json.loads(json.dumps(ref_feat))
        window_relative["properties"]["statistics"]["b1"]["masked_pixels"] = 0
        self.assertTrue(
            toracle.evaluate_response(
                "json_post_stats", "/cog/statistics", make_resp(window_relative), make_resp(ref_feat)
            )[0]
        )
        negative = json.loads(json.dumps(ref_feat))
        negative["properties"]["statistics"]["b1"]["masked_pixels"] = -1
        self.assertFalse(
            toracle.evaluate_response("json_post_stats", "/cog/statistics", make_resp(negative), make_resp(ref_feat))[0]
        )

        # json_point and geo_headers must reject NaN.
        pt_ref = {"values": [1.0, 2.0], "band_names": ["b1", "b2"]}
        pt_nan = {"values": [float("nan"), 2.0], "band_names": ["b1", "b2"]}
        self.assertFalse(toracle.evaluate_response("json_point", "/cog/point", make_resp(pt_nan), make_resp(pt_ref))[0])

        hdr_ref = {"content-crs": "<EPSG:4326>", "content-bbox": "0,1,2,3"}
        hdr_nan = {"content-crs": "<EPSG:4326>", "content-bbox": "nan,1,2,3"}
        self.assertFalse(
            toracle.evaluate_response("geo_headers", "/cog/tiles", make_resp({}, hdr_nan), make_resp({}, hdr_ref))[0]
        )

    @unittest.skipIf(toracle is None or np is None, "titiler_diff_oracle or numpy not installed")
    def test_titiler_evaluate_response_npy_checks_values_not_shape_only(self):
        def to_resp(arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            return SimpleNamespace(content=buf.getvalue(), headers={})

        a = np.zeros((2, 8, 8), dtype=np.uint8)
        a[0] = 42
        a[1] = 255
        b = a.copy()
        b[0] = 99
        self.assertTrue(toracle.evaluate_response("npy", "/cog/tiles/12/652/1583.npy", to_resp(a), to_resp(a))[0])
        self.assertFalse(toracle.evaluate_response("npy", "/cog/tiles/12/652/1583.npy", to_resp(a), to_resp(b))[0])

    def test_adversarial_oracle_wires_shared_coverage_and_nonzero_guards(self):
        # Even in slim CI environments without mercantile/pyproj, verify adversarial_diff_oracle.py
        # wires the shared oracle_lib guards (and run direct unit tests when deps are installed).
        adv_path = Path(__file__).resolve().parent / "adversarial_diff_oracle.py"
        src = adv_path.read_text()
        self.assertIn("check_stats_coverage(", src)
        self.assertIn("require_nonzero_cases(", src)

        if aoracle is not None:
            ref = {
                "b1": {
                    "min": 0.0,
                    "max": 100.0,
                    "mean": 50.0,
                    "std": 10.0,
                    "median": 50.0,
                    "percentile_2": 2.0,
                    "percentile_98": 98.0,
                    "count": 1000,
                    "valid_pixels": 1000,
                    "masked_pixels": 250,
                    "valid_percent": 80.0,
                }
            }
            self.assertTrue(aoracle.compare_stats_strict(ref, ref)[0])
            bad_vp = json.loads(json.dumps(ref))
            bad_vp["b1"]["valid_percent"] = 100.0
            ok_vp, det_vp = aoracle.compare_stats_strict(bad_vp, ref)
            self.assertFalse(ok_vp)
            self.assertIn("valid_percent", det_vp)

            self.assertFalse(
                aoracle.compare_point_strict({"values": [float("nan")]}, {"values": [1.0]})[0]
            )

        # One-sided missing coverage key must be flagged.
        missing_cov = olib.check_stats_coverage({"valid_percent": 100.0}, {}, "$")
        self.assertIsNotNone(missing_cov)
        self.assertIn("valid_percent", missing_cov)

        # Explicit atol=0.0 on all-zero float arrays must not divide by zero.
        if np is not None:
            zeros = np.zeros((2, 4, 4), dtype=np.float32)
            zeros[1] = 1.0
            buf = io.BytesIO()
            np.save(buf, zeros)
            raw = buf.getvalue()
            ok_z, _ = olib.compare_arrays(raw, raw, atol=0.0)
            self.assertTrue(ok_z)

    def test_lonlat_to_tile_known_coords_clamping_and_errors(self):
        self.assertEqual(olib.lonlat_to_tile(0.0, 0.0, 0), (0, 0))
        self.assertEqual(olib.lonlat_to_tile(0.0, 0.0, 1), (1, 1))
        # San Francisco at z=10
        self.assertEqual(olib.lonlat_to_tile(-122.4194, 37.7749, 10), (163, 395))
        # Extreme bounds clamp cleanly into [0, 2**z - 1]
        self.assertEqual(olib.lonlat_to_tile(-180.0, 90.0, 4), (0, 0))
        self.assertEqual(olib.lonlat_to_tile(180.0, -90.0, 4), (15, 15))
        # Determinism
        self.assertEqual(
            olib.lonlat_to_tile(-122.4194, 37.7749, 12),
            olib.lonlat_to_tile(-122.4194, 37.7749, 12),
        )
        with self.assertRaises(ValueError):
            olib.lonlat_to_tile(0.0, 0.0, -1)

    def test_sample_tiles_determinism_inset_and_validation(self):
        with self.assertRaises(ValueError):
            olib.sample_tiles([0.0, 1.0, 2.0], 5, 3, random.Random(0))
        with self.assertRaises(ValueError):
            olib.sample_tiles([0.0, 0.0, 10.0, 10.0], 5, 3, random.Random(0), inset=-0.1)
        with self.assertRaises(ValueError):
            olib.sample_tiles([0.0, 0.0, 10.0, 10.0], 5, 3, random.Random(0), inset=0.5)
        with self.assertRaises(ValueError):
            olib.sample_tiles([0.0, 0.0, 10.0, 10.0], 5, -1, random.Random(0))

        seen_args: list[tuple] = []

        class FakeMercantile:
            @staticmethod
            def tiles(w, s, e, n, zooms):
                seen_args.append((w, s, e, n, zooms))
                return [(z, x, 0) for z in zooms for x in range(10)]

        with mock.patch.dict(sys.modules, {"mercantile": FakeMercantile}):
            t1 = olib.sample_tiles([0.0, 10.0, 20.0, 30.0], 7, 4, random.Random(42))
            t2 = olib.sample_tiles([0.0, 10.0, 20.0, 30.0], 7, 4, random.Random(42))
            self.assertEqual(t1, t2)
            self.assertEqual(len(t1), 4)
            self.assertEqual(seen_args[0], (3.0, 13.0, 17.0, 27.0, [7]))
            self.assertEqual(olib.sample_tiles([0.0, 10.0, 20.0, 30.0], 7, 0, random.Random(42)), [])

    def test_http_request_get_post_headers_and_error_handling(self):
        captured: list[tuple[str, str, bytes | None, dict[str, str], float]] = []

        class FakeResp:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]):
                self.status = status
                self._body = body
                self.headers = headers

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(req, timeout=30.0):
            captured.append((req.full_url, req.get_method(), req.data, dict(req.header_items()), timeout))
            if req.full_url.endswith("/err"):
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", {"X-Err": "1"}, io.BytesIO(b"missing")
                )
            return FakeResp(200, b"ok-body", {"Content-Type": "text/plain"})

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            status, body, hdrs = olib.http_request("http://127.0.0.1:9/ping", timeout=5.0)
            self.assertEqual((status, body, hdrs), (200, b"ok-body", {"Content-Type": "text/plain"}))
            self.assertEqual(captured[-1][1], "GET")
            self.assertNotIn("Content-type", captured[-1][3])
            self.assertEqual(captured[-1][4], 5.0)

            # POST with body sets default JSON Content-Type.
            olib.http_request("http://127.0.0.1:9/post", method="POST", body=b"{}")
            self.assertEqual(captured[-1][3].get("Content-type"), "application/json")

            # Explicit Content-Type is preserved case-insensitively.
            olib.http_request(
                "http://127.0.0.1:9/post",
                method="POST",
                body=b"raw",
                headers={"content-type": "application/octet-stream", "X-Test": "yes"},
            )
            self.assertEqual(captured[-1][3].get("Content-type"), "application/octet-stream")
            self.assertEqual(captured[-1][3].get("X-test"), "yes")

            # Error path: default returns (status, body, headers); raise_for_status=True re-raises.
            es, eb, eh = olib.http_request("http://127.0.0.1:9/err")
            self.assertEqual((es, eb, eh), (404, b"missing", {"X-Err": "1"}))
            with self.assertRaises(urllib.error.HTTPError):
                olib.http_request("http://127.0.0.1:9/err", raise_for_status=True)

    def test_time_request_warmup_median_and_non_200(self):
        class FakeClient:
            def __init__(self, statuses):
                self._statuses = list(statuses)
                self.calls = 0

            def request(self, method, url, json=None):
                self.calls += 1
                return SimpleNamespace(status_code=self._statuses.pop(0), tag=self.calls)

        # Non-200 warm-up returns immediately with 0.0 ms.
        c_fail = FakeClient([500, 200, 200])
        resp_f, ms_f = olib.time_request(c_fail, "GET", "http://127.0.0.1/fail", iters=3)
        self.assertEqual(resp_f.status_code, 500)
        self.assertEqual(ms_f, 0.0)
        self.assertEqual(c_fail.calls, 1)

        # 200 warm-up runs `iters` timed calls and returns median latency in ms.
        c_ok = FakeClient([200, 200, 200, 200])
        # Samples: 30ms, 10ms, 20ms -> median 20ms.
        ticks = iter([0.000, 0.030, 0.100, 0.110, 0.200, 0.220])
        with mock.patch("oracle_lib.time.perf_counter", side_effect=lambda: next(ticks)):
            resp_ok, ms_ok = olib.time_request(c_ok, "GET", "http://127.0.0.1/ok", iters=3)
        self.assertEqual(resp_ok.tag, 4)
        self.assertAlmostEqual(ms_ok, 20.0, places=6)

    @unittest.skipIf(np is None or Image is None, "numpy or PIL not installed")
    def test_measure_images_metrics_errors_and_no_overlap(self):
        def to_png(arr):
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
            return buf.getvalue()

        solid = to_png(np.full((8, 8, 4), [40, 80, 120, 255], dtype=np.uint8))
        m, err = olib.measure_images(solid, solid)
        self.assertIsNone(err)
        self.assertIsNotNone(m)
        self.assertEqual(m.shape, (8, 8, 4))
        self.assertEqual(m.mask_pct, 100.0)
        self.assertEqual(m.valid_pct_a, 100.0)
        self.assertEqual(m.valid_pct_b, 100.0)
        self.assertTrue(m.has_overlap)
        self.assertEqual(m.mae, 0.0)
        self.assertEqual(m.psnr, 99.0)

        # Undecodable input fails cleanly.
        m_bad, err_bad = olib.measure_images(b"not-an-image", solid)
        self.assertIsNone(m_bad)
        self.assertIn("undecodable", err_bad)

        # Shape mismatch fails cleanly.
        small = to_png(np.full((4, 4, 4), [40, 80, 120, 255], dtype=np.uint8))
        m_sh, err_sh = olib.measure_images(solid, small)
        self.assertIsNone(m_sh)
        self.assertIn("SHAPE DIFF", err_sh)

        # Disjoint valid masks: has_overlap=False, valid_pct reported per side.
        left = np.zeros((4, 4, 4), dtype=np.uint8)
        left[:, :2, :] = [10, 20, 30, 255]
        right = np.zeros((4, 4, 4), dtype=np.uint8)
        right[:, 2:, :] = [200, 210, 220, 255]
        m_disj, err_disj = olib.measure_images(to_png(left), to_png(right))
        self.assertIsNone(err_disj)
        self.assertFalse(m_disj.has_overlap)
        self.assertEqual(m_disj.mask_pct, 0.0)
        self.assertEqual(m_disj.valid_pct_a, 50.0)
        self.assertEqual(m_disj.valid_pct_b, 50.0)

    def test_write_cog_validation_and_overwrite_guard(self):
        fake_2d = SimpleNamespace(ndim=2, shape=(8, 8), dtype="uint8")
        fake_1d = SimpleNamespace(ndim=1, shape=(8,), dtype="uint8")
        # Must provide exactly one of transform or bounds.
        with self.assertRaises(ValueError):
            olib.write_cog("/tmp/unused.tif", fake_2d, "EPSG:3857")
        with self.assertRaises(ValueError):
            olib.write_cog("/tmp/unused.tif", fake_2d, "EPSG:3857", transform="t", bounds=(0, 0, 1, 1))
        with self.assertRaises(ValueError):
            olib.write_cog("/tmp/unused.tif", fake_1d, "EPSG:3857", bounds=(0, 0, 1, 1))

        # overwrite=False returns existing path without modifying it.
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "keep.tif"
            existing.write_bytes(b"sentinel")
            fake_3d = SimpleNamespace(ndim=3, shape=(1, 8, 8), dtype="uint8")
            ret = olib.write_cog(existing, fake_3d, "EPSG:3857", bounds=(0, 0, 1, 1), overwrite=False)
            self.assertEqual(ret, existing)
            self.assertEqual(existing.read_bytes(), b"sentinel")

    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_write_cog_roundtrip_with_rasterio(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "single.tif"
            arr2d = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
            olib.write_cog(
                p1,
                arr2d,
                CRS.from_epsg(3857),
                bounds=(0.0, 0.0, 64.0, 64.0),
                compress="DEFLATE",
                predictor=2,
                blocksize=32,
                overviews=[2],
                tag_overviews=True,
                scales=(0.5,),
                offsets=(10.0,),
            )
            with rasterio.open(p1) as ds:
                self.assertEqual(ds.count, 1)
                self.assertEqual(ds.dtypes, ("uint16",))
                self.assertEqual(ds.overviews(1), [2])
                self.assertEqual(ds.scales, (0.5,))
                self.assertEqual(ds.offsets, (10.0,))
                self.assertTrue(np.array_equal(ds.read(1), arr2d))

    def test_bench_scripts_reuse_shared_oracle_lib_helpers(self):
        benches_dir = Path(__file__).resolve().parent
        expectations = {
            "parity_gauntlet.py": ("lonlat_to_tile", "measure_images", "pick_distinct_ports", "time_request", "write_cog"),
            "pgstac_baseline.py": ("measure_images", "sample_tiles"),
            "pgstac_lean_check.py": ("sample_tiles",),
            "projection_oracle.py": ("pick_free_port", "wait_ready"),
            "s3_bench.py": ("measure_images", "pick_distinct_ports", "wait_ready"),
            "adversarial_diff_oracle.py": ("ensure_dtype_fixtures", "lonlat_to_tile", "pick_distinct_ports", "verify_gpu_dispatches"),
            "zarr_parity_oracle.py": ("http_request",),
            "zarr_bench.py": ("http_request",),
            "generate_fixtures.py": ("write_cog",),
            "generate_landsat_sar_fixtures.py": ("write_cog",),
            "titiler_diff_oracle.py": ("ensure_dtype_fixtures", "pick_distinct_ports"),
        }
        for filename, symbols in expectations.items():
            src = (benches_dir / filename).read_text()
            for sym in symbols:
                self.assertIn(sym, src, f"Expected {filename} to reuse oracle_lib.{sym}")
    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_geometry_coverage_truth_flags_masked_pixels_inside_an_all_valid_raster(self):
        # An overlapping GeometryCollection once reported its overlap as masked (84.6% valid)
        # on a raster with no nodata under the polygons. The file, not TiTiler, settles it.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "valid.tif")
            with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1, dtype="float32",
                               nodata=float("nan"), crs=CRS.from_epsg(3857),
                               transform=from_bounds(0, 0, 100, 100, 100, 100)) as dst:
                dst.write(np.ones((1, 100, 100), dtype=np.float32))
            req = f"/cog/statistics?url={path}&coord_crs=EPSG:3857"
            gc = {"type": "Feature", "geometry": {"type": "GeometryCollection", "geometries": [
                {"type": "Polygon", "coordinates": [[[10, 10], [60, 10], [60, 60], [10, 60], [10, 10]]]},
                {"type": "Polygon", "coordinates": [[[40, 40], [90, 40], [90, 90], [40, 90], [40, 40]]]},
            ]}}
            good = {"b1": {"count": 4600.0, "valid_pixels": 4600.0, "masked_pixels": 0.0, "valid_percent": 100.0}}
            bad = {"b1": {"count": 4600.0, "valid_pixels": 4600.0, "masked_pixels": 400.0, "valid_percent": 92.0}}
            self.assertIsNone(olib.geometry_coverage_truth(req, gc, good, ""))
            self.assertIsNotNone(olib.geometry_coverage_truth(req, gc, bad, ""))
            # Out-of-range fields fail whatever the geometry.
            self.assertIsNotNone(olib.geometry_coverage_truth(req, None, {"b1": {"valid_percent": 140.0}}, ""))
            # A polygon reaching outside the raster has no exact expectation.
            out = {"type": "Polygon", "coordinates": [[[50, 50], [150, 50], [150, 150], [50, 150], [50, 50]]]}
            self.assertIsNone(olib.geometry_coverage_truth(req, out, bad, ""))

    @unittest.skipIf(np is None or rasterio is None, "numpy or rasterio not installed")
    def test_compare_geotiffs_float_alpha_band_against_internal_mask(self):
        # TiTiler writes validity as a float32 `alpha` band, which GDAL does not honour as a
        # mask; cogzilla writes an internal mask IFD (#1404). Same pixels and validity pass,
        # a different mask or different values still fail.
        data = np.arange(64, dtype=np.float32).reshape(1, 8, 8) + 1.0
        valid = np.ones((8, 8), dtype=bool)
        valid[:, :3] = False

        def internal_mask_tif(d: np.ndarray, v: np.ndarray) -> bytes:
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), MemoryFile() as mem:
                with mem.open(driver="GTiff", height=8, width=8, count=1, dtype="float32",
                              crs=CRS.from_epsg(3857), transform=from_bounds(0, 0, 8, 8, 8, 8)) as dst:
                    dst.write(d)
                    dst.write_mask(np.where(v, 255, 0).astype(np.uint8))
                return mem.read()

        def alpha_band_tif(d: np.ndarray, v: np.ndarray) -> bytes:
            top, low = np.finfo(np.float32).max, np.finfo(np.float32).min
            stacked = np.concatenate([d, np.where(v, top, low).astype(np.float32)[None]])
            with MemoryFile() as mem:
                with mem.open(driver="GTiff", height=8, width=8, count=2, dtype="float32", ALPHA="YES",
                              crs=CRS.from_epsg(3857), transform=from_bounds(0, 0, 8, 8, 8, 8)) as dst:
                    dst.write(stacked)
                return mem.read()

        ours = internal_mask_tif(data, valid)
        ok, note = olib.compare_geotiffs(ours, alpha_band_tif(data, valid))
        self.assertTrue(ok, note)
        other_valid = valid.copy()
        other_valid[:, 3:5] = False
        ok_mask, _ = olib.compare_geotiffs(ours, alpha_band_tif(data, other_valid))
        self.assertFalse(ok_mask)
        ok_vals, _ = olib.compare_geotiffs(ours, alpha_band_tif(data * 3.0, valid))
        self.assertFalse(ok_vals)

        # Per-band masks are compared too: band 2 of the GDAL side has its own nodata hole,
        # which dataset_mask() hides because band 1 is valid there.
        two = np.stack([data[0], data[0]])
        top, low = np.finfo(np.float32).max, np.finfo(np.float32).min
        alpha = np.where(valid, top, low).astype(np.float32)
        full = np.where(valid, 255, 0).astype(np.uint8)
        holed = np.stack([full, full.copy()])
        holed[1, 5:8, 5:8] = 0
        where = "epsg 3857 [0.0, 0.0, 8.0, 8.0]"
        gdal_side = olib.DecodedGeoTiff(two, full, holed, ("gray", "undefined"), f"float32 x2 {where}")
        alpha_side = olib.DecodedGeoTiff(
            np.concatenate([two, alpha[None]]),
            np.full((8, 8), 255, np.uint8),
            np.full((3, 8, 8), 255, np.uint8),
            ("gray", "undefined", "alpha"),
            f"float32 x3 {where}",
        )
        same_side = gdal_side._replace(band_masks=np.stack([full, full]))
        with mock.patch.object(olib, "decode_geotiff", side_effect=[same_side, alpha_side]):
            ok_same, note_same = olib.compare_geotiffs(b"a", b"b")
        self.assertTrue(ok_same, note_same)
        with mock.patch.object(olib, "decode_geotiff", side_effect=[gdal_side, alpha_side]):
            ok_band, note_band = olib.compare_geotiffs(b"a", b"b")
        self.assertFalse(ok_band, note_band)
        self.assertIn("band 1 validity mask mismatch", note_band)

    def test_geometry_stats_coverage_compares_what_both_servers_mean_the_same_way(self):
        ours = {"count": 100.0, "valid_pixels": 100.0, "masked_pixels": 0.0, "valid_percent": 100.0}
        ref = {"count": 100.0, "valid_pixels": 100.0, "masked_pixels": 900.0, "valid_percent": 100.0}
        poly = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        line = {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}
        path = "/cog/statistics?url=x.tif"
        # masked_pixels is window-relative in TiTiler: not compared.
        self.assertIsNone(olib.geometry_stats_coverage(path, poly, ours, ref, "b1"))
        # count is compared for polygons, not for lines (clipped length).
        self.assertIsNotNone(olib.geometry_stats_coverage(path, poly, {**ours, "count": 141.4}, ref, "b1"))
        self.assertIsNone(olib.geometry_stats_coverage(path, line, {**ours, "count": 141.4}, ref, "b1"))
        # A projected coord_crs counts on different grids: only valid_percent is compared.
        proj = path + "&coord_crs=EPSG:3857"
        self.assertIsNone(olib.geometry_stats_coverage(proj, poly, {**ours, "count": 64000.0}, ref, "b1"))
        self.assertIsNotNone(olib.geometry_stats_coverage(proj, poly, {**ours, "valid_percent": 80.0}, ref, "b1"))

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_unmasked_nan_fill_against_zero_fill(self):
        # return_mask=false: cogzilla fills outside the footprint with NaN, TiTiler with 0.
        def npy(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        ref = np.full((1, 16, 16), 600.0, dtype=np.float64)
        ref[:, :, :4] = 0.0
        ours = ref.copy()
        ours[:, :, :4] = np.nan
        ok, note = olib.compare_arrays(npy(ours), npy(ref), masked=False)
        self.assertTrue(ok, note)
        # NaN over real data (a quarter of the tile) is a validity mismatch.
        wide = ours.copy()
        wide[:, :, 4:8] = np.nan
        ok_wide, _ = olib.compare_arrays(npy(wide), npy(ref), masked=False)
        self.assertFalse(ok_wide)
        # NaN over a few interior pixels (under 1%) is not an edge difference and fails.
        scattered = ours.copy()
        scattered[:, 8, 8] = np.nan
        ok_scattered, note_scattered = olib.compare_arrays(npy(scattered), npy(ref), masked=False)
        self.assertFalse(ok_scattered, note_scattered)
        # Wrong values inside the footprint still fail.
        off = ours.copy()
        off[:, :, 4:] = 900.0
        ok_off, _ = olib.compare_arrays(npy(off), npy(ref), masked=False)
        self.assertFalse(ok_off)

    @unittest.skipIf(toracle is None or np is None or Image is None, "titiler_diff_oracle, numpy, or PIL not installed")
    def test_titiler_png_mask_rejects_wrong_pixels_with_matching_alpha(self):
        # Negative control (#950): identical shape and opaque alpha mask, but wrong RGB pixels
        # must fail `png_mask` (previously min_psnr=0.0 ignored pixel content completely).
        def to_resp(rgb):
            arr = np.full((16, 16, 4), [*rgb, 255], dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
            return SimpleNamespace(content=buf.getvalue(), headers={})

        good_a = to_resp([40, 80, 120])
        good_b = to_resp([40, 80, 120])
        wrong = to_resp([200, 10, 10])

        ok_same, note_same = toracle.evaluate_response("png_mask", "/cog/tiles/12/657/1582.png", good_a, good_b)
        self.assertTrue(ok_same, note_same)

        ok_wrong, note_wrong = toracle.evaluate_response("png_mask", "/cog/tiles/12/657/1582.png", good_a, wrong)
        self.assertFalse(ok_wrong, f"expected wrong-pixel PNG to fail png_mask, got pass: {note_wrong}")

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_tightened_tolerances_and_negative_controls(self):
        def npy(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        # Float band mean: 1.5% drift fails tightened default rtol=0.01 (used to pass at 0.02).
        fa = np.full((1, 8, 8), 100.0, dtype=np.float32)
        fb = np.full((1, 8, 8), 101.5, dtype=np.float32)
        self.assertFalse(olib.compare_arrays(npy(fa), npy(fb), masked=False)[0])
        # Explicit looser rtol still works when justified by caller.
        self.assertTrue(olib.compare_arrays(npy(fa), npy(fb), masked=False, rtol=0.02)[0])

        # Integer band: 85% equal (15% wrong) fails tightened default min_same_pct=95.0 (used to pass at 75%).
        ia = np.full((2, 10, 10), 50, dtype=np.uint8)
        ia[1] = 255
        ib = ia.copy()
        ib[0, :15 // 10, :] = 120  # 10 pixels wrong
        ib[0, 1, :5] = 120  # 15/100 pixels wrong -> 85% equal
        self.assertFalse(olib.compare_arrays(npy(ia), npy(ib))[0])
        self.assertTrue(olib.compare_arrays(npy(ia), npy(ib), min_same_pct=80.0)[0])

        # Smooth integer band: 7% relative MAE fails tightened default smooth_max_pct=5.0 (used to pass at 10%).
        sa = np.full((2, 10, 10), 100, dtype=np.uint8)
        sa[1] = 255
        sb = sa.copy()
        sb[0] = 107
        self.assertFalse(olib.compare_arrays(npy(sa), npy(sb), smooth=True)[0])
        self.assertTrue(olib.compare_arrays(npy(sa), npy(sb), smooth=True, smooth_max_pct=10.0)[0])

    def test_stats_diff_tightened_tolerances_and_negative_controls(self):
        base = {
            "b1": {
                "mean": 100.0,
                "std": 10.0,
                "count": 1000,
                "valid_pixels": 1000,
                "masked_pixels": 200,
                "valid_percent": 83.33,
                "histogram": [[500, 500], [0.0, 50.0, 100.0]],
            }
        }
        # 3.5% mean drift fails tightened default rel_tol=0.02 (used to pass at 5%).
        drift_mean = json.loads(json.dumps(base))
        drift_mean["b1"]["mean"] = 103.5
        self.assertIsNotNone(olib.stats_diff(drift_mean, base))
        self.assertIsNone(olib.stats_diff(drift_mean, base, rel_tol=0.05))

        # 1.5-unit drift on a small value fails tightened default abs_tol=1.0 (used to pass at 2.0).
        small_ref = {"b1": {"mean": 0.0}}
        small_bad = {"b1": {"mean": 1.5}}
        self.assertIsNotNone(olib.stats_diff(small_bad, small_ref))
        self.assertIsNone(olib.stats_diff(small_bad, small_ref, abs_tol=2.0))

        # Histogram L1 = 0.07 fails tightened default hist_l1_tol=0.05 (used to pass at 0.08).
        drift_hist = json.loads(json.dumps(base))
        drift_hist["b1"]["histogram"] = [[535, 465], [0.0, 50.0, 100.0]]
        self.assertIsNotNone(olib.stats_diff(drift_hist, base))
        self.assertIsNone(olib.stats_diff(drift_hist, base, hist_l1_tol=0.08))

    def test_pick_free_port_and_issue_950_invariants(self):
        port = olib.pick_free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        self.assertLess(port, 65536)

        benches_dir = Path(__file__).resolve().parent
        # No remaining hardcoded 18811/18812/18801/18802 ports in the oracle/bench scripts.
        for name in (
            "projection_oracle.py",
            "s3_bench.py",
            "parity_gauntlet.py",
            "titiler_diff_oracle.py",
            "adversarial_diff_oracle.py",
        ):
            src = (benches_dir / name).read_text()
            for legacy_port in ("18811", "18812", "18801", "18802"):
                self.assertNotIn(legacy_port, src, f"Hardcoded port {legacy_port} found in {name}")

        # titiler_diff_oracle.py must not use min_psnr=0.0 or a status_4xx case.
        tt_src = (benches_dir / "titiler_diff_oracle.py").read_text()
        self.assertNotIn("min_psnr=0.0", tt_src)
        self.assertNotIn(', "status_4xx")', tt_src)

        # adversarial_diff_oracle.py must generate its own dtypes/ fixtures.
        adv_src = (benches_dir / "adversarial_diff_oracle.py").read_text()
        self.assertIn("ensure_dtype_fixtures(DTYPES)", adv_src)

        # diff-oracle CI workflow must run --check-cpu-vs-gpu.
        wf_path = benches_dir.parent / ".github" / "workflows" / "diff-oracle.yml"
        wf_src = wf_path.read_text()
        self.assertIn("--check-cpu-vs-gpu", wf_src)

    def test_verify_gpu_dispatches_catches_zero_or_missing_metric(self):
        class FakeClient:
            def __init__(self, status: int, text: str):
                self._status = status
                self._text = text

            def get(self, url, timeout=5.0):
                return SimpleNamespace(status_code=self._status, text=self._text)

        # Positive control: GPU server executed dispatches.
        ok, msg = olib.verify_gpu_dispatches(
            "http://127.0.0.1:9999",
            client=FakeClient(200, "# HELP cogzilla_gpu_dispatches_total Total.\ncogzilla_gpu_dispatches_total 17\n"),
        )
        self.assertTrue(ok, msg)
        self.assertIn("17", msg)

        # Negative control 1: zero GPU dispatches (silent CPU fallback on Lavapipe).
        ok_zero, msg_zero = olib.verify_gpu_dispatches(
            "http://127.0.0.1:9999",
            client=FakeClient(200, "cogzilla_gpu_dispatches_total 0\n"),
        )
        self.assertFalse(ok_zero)
        self.assertIn("0 GPU dispatches", msg_zero)

        # Negative control 2: metric absent (GPU backend never initialized).
        ok_missing, msg_missing = olib.verify_gpu_dispatches(
            "http://127.0.0.1:9999",
            client=FakeClient(200, "cogzilla_requests_total 50\n"),
        )
        self.assertFalse(ok_missing)
        self.assertIn("missing", msg_missing)

        # Negative control 3: non-200 /metrics.
        ok_err, _ = olib.verify_gpu_dispatches("http://127.0.0.1:9999", client=FakeClient(500, "err"))
        self.assertFalse(ok_err)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_compare_arrays_float_rejects_same_mean_swapped_pixels(self):
        def npy(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        # Negative control: [1.0, 3.0] vs [3.0, 1.0] has identical band mean (2.0),
        # so mean-only comparison passed even at rtol=0. Paired-pixel comparison must fail.
        a = np.array([[[1.0, 3.0], [1.0, 3.0]]], dtype=np.float32)
        b = np.array([[[3.0, 1.0], [3.0, 1.0]]], dtype=np.float32)
        self.assertFalse(olib.compare_arrays(npy(a), npy(b), masked=False)[0])
        self.assertFalse(olib.compare_arrays(npy(a), npy(b), masked=False, rtol=0.0)[0])
        self.assertFalse(olib.compare_arrays(npy(a), npy(b), masked=False, smooth=True)[0])
        # Positive control: identical array passes.
        self.assertTrue(olib.compare_arrays(npy(a), npy(a), masked=False)[0])

    @unittest.skipIf(np is None or Image is None, "numpy or PIL not installed")
    def test_compare_images_rejects_nonempty_ref_with_empty_overlap(self):
        def to_png(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
            return buf.getvalue()

        # 16x16 with 1 opaque reference pixel (0.39% valid -> 99.61% mask agreement)
        # vs all-transparent candidate (0% overlap): must NOT pass via 99 dB placeholder!
        ref_arr = np.zeros((16, 16, 4), dtype=np.uint8)
        ref_arr[0, 0] = [255, 0, 0, 255]
        empty_arr = np.zeros((16, 16, 4), dtype=np.uint8)
        ref_png, empty_png = to_png(ref_arr), to_png(empty_arr)

        ok, note = olib.compare_images(empty_png, ref_png)
        self.assertFalse(ok, f"expected empty overlap with non-empty ref to fail, got pass: {note}")
        self.assertIn("NO OVERLAP", note)

        if toracle is not None:
            ok_pm, note_pm = toracle.evaluate_response(
                "png_mask",
                "/cog/tiles/12/657/1582.png",
                SimpleNamespace(content=empty_png, headers={}),
                SimpleNamespace(content=ref_png, headers={}),
            )
            self.assertFalse(ok_pm, f"expected png_mask to fail on empty overlap, got pass: {note_pm}")

        # Positive control: both all-transparent still passes.
        self.assertTrue(olib.compare_images(empty_png, empty_png)[0])

    def test_pick_distinct_ports_and_wait_ready_child_liveness(self):
        ports = olib.pick_distinct_ports(3)
        self.assertEqual(len(ports), 3)
        self.assertEqual(len(set(ports)), 3)

        # Duplicate explicit overrides must fail fast.
        with self.assertRaises(ValueError):
            olib.pick_distinct_ports(2, overrides=(18123, 18123))
        with self.assertRaises(ValueError):
            olib.pick_distinct_ports(2, overrides=(0, None))

        # wait_ready must fail fast when child proc has already exited (even if another server answers 200).
        dead_proc = SimpleNamespace(poll=lambda: 1, returncode=1)
        always_200 = SimpleNamespace(get=lambda url, timeout=1.0: SimpleNamespace(status_code=200))
        with self.assertRaises(RuntimeError) as ctx:
            olib.wait_ready("http://127.0.0.1:1/healthz", timeout_s=5.0, client=always_200, proc=dead_proc)
        self.assertIn("exited prematurely", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
