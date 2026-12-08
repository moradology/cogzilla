#!/usr/bin/env python3
"""Deterministic offline unit tests for benches/corpus_fuzzer.py (#1825)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_fuzzer as cf  # noqa: E402


def _make_minimal_png_bytes() -> bytes:
    """Build a structurally valid minimal 1x1 PNG (signature + IHDR + IDAT + IEND)."""
    import zlib

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _make_bigtiff_bytes() -> bytes:
    """Build a minimal valid BigTIFF (version 43, big-endian) with ZSTD + Predictor 3 + UTM North."""
    # Header: MM, version 43, offsetsize 8, const 0, first_ifd=16
    hdr = b"MM" + struct.pack(">HHHQ", 43, 8, 0, 16)
    # GeoKeyDirectoryTag (34735): 12 shorts = 24 bytes (stored after IFD)
    geokeys = [1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, 32610]
    geokey_bytes = struct.pack(">" + "H" * len(geokeys), *geokeys)

    entries_spec = [
        (256, 4, 1, struct.pack(">I", 1024)),       # ImageWidth
        (257, 4, 1, struct.pack(">I", 1024)),       # ImageLength
        (258, 3, 1, struct.pack(">H", 32)),         # BitsPerSample
        (259, 3, 1, struct.pack(">H", 50000)),      # Compression = ZSTD
        (262, 3, 1, struct.pack(">H", 1)),          # Photometric = MINISBLACK
        (277, 3, 1, struct.pack(">H", 1)),          # SamplesPerPixel
        (284, 3, 1, struct.pack(">H", 1)),          # PlanarConfiguration = CONTIG
        (317, 3, 1, struct.pack(">H", 3)),          # Predictor = 3
        (339, 3, 1, struct.pack(">H", 3)),          # SampleFormat = ieee_float
        (34735, 3, len(geokeys), geokey_bytes),     # GeoKeyDirectoryTag
    ]
    n = len(entries_spec)
    ifd_size = 8 + n * 20 + 8
    extra_off = 16 + ifd_size
    ifd = bytearray(struct.pack(">Q", n))
    extra = bytearray()
    for tag, ttype, cnt, raw in entries_spec:
        if len(raw) <= 8:
            ifd.extend(struct.pack(">HHQ", tag, ttype, cnt))
            ifd.extend(raw + b"\x00" * (8 - len(raw)))
        else:
            ifd.extend(struct.pack(">HHQQ", tag, ttype, cnt, extra_off + len(extra)))
            extra.extend(raw)
    ifd.extend(struct.pack(">Q", 0))  # next_ifd = 0
    return hdr + bytes(ifd) + bytes(extra)


class TiffFingerprintingTests(unittest.TestCase):
    def test_classic_geotiff_roundtrip_all_dimensions(self):
        sig = cf.TiffSignature(
            compression="DEFLATE",
            predictor=3,
            sample_format="ieee_float",
            bits_per_sample=32,
            photometric="MINISBLACK",
            planar_config="SEPARATE",
            extra_samples="unassoc_alpha",
            mask_layout="internal_mask+alpha+nodata",
            overview_ratios=(2, 4),
            crs_family="albers",
            geotransform_type="rotated",
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "exotic.tif"
            cf.write_minimal_geotiff(p, sig, size=64, nodata=-9999.0)
            got, meta = cf.fingerprint_tiff(p)
            self.assertEqual(got, sig)
            self.assertEqual(meta["width"], 64)
            self.assertEqual(meta["height"], 64)
            self.assertEqual(meta["epsg"], 5070)
            self.assertTrue(meta["tiled"])
            self.assertFalse(meta["bigtiff"])

    def test_bigtiff_big_endian_zstd_utm_north(self):
        raw = _make_bigtiff_bytes()
        sig, meta = cf.fingerprint_tiff(raw)
        self.assertEqual(sig.compression, "ZSTD")
        self.assertEqual(sig.predictor, 3)
        self.assertEqual(sig.sample_format, "ieee_float")
        self.assertEqual(sig.bits_per_sample, 32)
        self.assertEqual(sig.crs_family, "utm_north")
        self.assertTrue(meta["bigtiff"])
        self.assertEqual(meta["epsg"], 32610)

    def test_palette_and_south_up_and_predictor_2(self):
        sig = cf.TiffSignature(
            compression="DEFLATE",
            predictor=2,
            sample_format="uint",
            bits_per_sample=8,
            photometric="PALETTE",
            planar_config="CONTIG",
            extra_samples="none",
            mask_layout="nodata",
            overview_ratios=(2,),
            crs_family="epsg:4326",
            geotransform_type="south_up",
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "palette.tif"
            cf.write_minimal_geotiff(p, sig, size=64, nodata=0)
            got, _ = cf.fingerprint_tiff(p)
            self.assertEqual(got, sig)

    def test_int8_signed_byte_shrinker_does_not_crash(self):
        sig = cf.TiffSignature(
            compression="DEFLATE",
            predictor=2,
            sample_format="int",
            bits_per_sample=8,
            photometric="MINISBLACK",
            planar_config="CONTIG",
            extra_samples="none",
            mask_layout="nodata",
            overview_ratios=(2,),
            crs_family="epsg:4326",
            geotransform_type="north_up",
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "int8.tif"
            cf.write_minimal_geotiff(p, sig, size=64, nodata=-128)
            got, _ = cf.fingerprint_tiff(p)
            self.assertEqual(got, sig)

    def test_classic_tiff_subifd_type_13_decoded(self):
        # Main IFD at offset 8 with SubIFDs tag 330 using TIFF type 13 (IFD) pointing to a 32x32 overview.
        sub_ifd_off = 8 + 2 + 5 * 12 + 4
        main_entries = [
            (256, 4, 1, struct.pack("<I", 64)),
            (257, 4, 1, struct.pack("<I", 64)),
            (258, 3, 1, struct.pack("<H", 8)),
            (259, 3, 1, struct.pack("<H", 1)),
            (330, 13, 1, struct.pack("<I", sub_ifd_off)),  # type 13 = IFD
        ]
        sub_entries = [
            (254, 4, 1, struct.pack("<I", 1)),  # reduced-res overview
            (256, 4, 1, struct.pack("<I", 32)),
            (257, 4, 1, struct.pack("<I", 32)),
        ]
        hdr = b"II" + struct.pack("<HI", 42, 8)
        raw = hdr + cf._pack_ifd_block(main_entries, 8, 0) + cf._pack_ifd_block(sub_entries, sub_ifd_off, 0)
        sig, _ = cf.fingerprint_tiff(raw)
        self.assertEqual(sig.overview_ratios, (2,))

    def test_bigtiff_header_validation_and_ifd_tag_count_cap(self):
        # Invalid offset_size (4 instead of 8)
        bad_hdr = b"II" + struct.pack("<HHHQ", 43, 4, 0, 16)
        with self.assertRaises(ValueError):
            cf.fingerprint_tiff(bad_hdr)

        # Invalid reserved != 0
        bad_res = b"II" + struct.pack("<HHHQ", 43, 8, 1, 16)
        with self.assertRaises(ValueError):
            cf.fingerprint_tiff(bad_res)

        # Huge BigTIFF IFD tag count exceeds MAX_IFD_TAGS
        huge_count = b"II" + struct.pack("<HHHQ", 43, 8, 0, 16) + struct.pack("<Q", 999_999_999)
        with self.assertRaises(ValueError):
            cf.fingerprint_tiff(huge_count)

    def test_http_byte_source_validates_206_content_range_and_caps_200(self):
        class _FakeResp:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]):
                self.status = status
                self._body = body
                self.headers = headers

            def read(self, n: int = -1) -> bytes:
                return self._body if n < 0 else self._body[:n]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

        # Mismatched Content-Range start on 206 must fail
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(206, b"abcdef", {"Content-Range": "bytes 10-15/100"})):
            with cf._ByteSource("https://example.invalid/test.tif", header_prefetch=8) as src:
                with self.assertRaises(ValueError):
                    src.read_at(0, 4)

        # 200 OK slices cleanly within cap, and rejects offset >= MAX_FALLBACK_HTTP_BYTES
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(200, b"0123456789ABCDEF", {})):
            with cf._ByteSource("https://example.invalid/test.tif", header_prefetch=8) as src:
                self.assertEqual(src.read_at(8, 4), b"89AB")
                with self.assertRaises(ValueError):
                    src.read_at(cf.MAX_FALLBACK_HTTP_BYTES, 4)


class ZarrFingerprintingTests(unittest.TestCase):
    def test_zarr_v3_sharded_3d_noleap_lon_0_360(self):
        sig = cf.ZarrSignature(
            zarr_format=3,
            codec_pipeline=("sharding_indexed", "transpose", "bytes", "gzip"),
            chunk_order="F",
            sharding="sharded:1x8x8",
            dim_count=3,
            coord_monotonicity="lon_0_360_desc_y_asc_x",
            calendar="noleap",
            fill_value_kind="negative_sentinel",
        )
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "v3_exotic.zarr"
            cf.write_minimal_zarr(store, sig, variable="tas")
            got, meta = cf.fingerprint_zarr(store)
            self.assertEqual(got, sig)
            self.assertEqual(meta["variable"], "tas")
            self.assertEqual(meta["shape"], [2, 8, 8])

    def test_zarr_v2_consolidated_irregular_360_day(self):
        sig = cf.ZarrSignature(
            zarr_format=2,
            codec_pipeline=("zlib",),
            chunk_order="F",
            sharding="none",
            dim_count=3,
            coord_monotonicity="irregular",
            calendar="360_day",
            fill_value_kind="nan",
        )
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "v2_exotic.zarr"
            cf.write_minimal_zarr(store, sig, variable="pr")
            self.assertTrue((store / ".zmetadata").is_file())
            got, meta = cf.fingerprint_zarr(store)
            self.assertEqual(got, sig)
            self.assertEqual(meta["variable"], "pr")

    def test_zarr_v2_filters_and_v3_chunk_key_encoding_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Path traversal in write_minimal_zarr must be sanitized inside out_dir
            sig = cf.ZarrSignature(
                zarr_format=3,
                codec_pipeline=("bytes", "gzip"),
                chunk_order="C",
                sharding="none",
                dim_count=2,
                coord_monotonicity="desc_y_asc_x",
                calendar="none",
                fill_value_kind="nan",
            )
            store = root / "safe_store.zarr"
            cf.write_minimal_zarr(store, sig, variable="../../etc/passwd")
            self.assertFalse((root / "etc").exists())
            self.assertTrue((store / "passwd" / "zarr.json").is_file())

            # 2. Zarr v3 dot-separated chunk_key_encoding on coordinates
            v3_dot = root / "v3_dot.zarr"
            (v3_dot / "x").mkdir(parents=True)
            (v3_dot / "y").mkdir(parents=True)
            (v3_dot / "data").mkdir(parents=True)
            (v3_dot / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
            (v3_dot / "data" / "zarr.json").write_text(json.dumps({
                "zarr_format": 3, "node_type": "array", "shape": [2, 2], "data_type": "float32",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0.0,
            }))
            for cname, vals in (("x", [10.0, 20.0]), ("y", [50.0, 40.0])):
                (v3_dot / cname / "zarr.json").write_text(json.dumps({
                    "zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "float64",
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                }))
                (v3_dot / cname / "c.0").write_bytes(struct.pack("<2d", *vals))
            got_v3, _ = cf.fingerprint_zarr(v3_dot)
            self.assertEqual(got_v3.coord_monotonicity, "desc_y_asc_x")

            # 3. Zarr v2 filters + compressor captured in codec_pipeline
            v2_flt = root / "v2_flt.zarr"
            v2_flt.mkdir()
            (v2_flt / ".zarray").write_text(json.dumps({
                "zarr_format": 2, "shape": [4, 4], "chunks": [2, 2], "dtype": "<i4",
                "filters": [{"id": "delta", "dtype": "<i4"}],
                "compressor": {"id": "blosc", "cname": "zstd"},
                "fill_value": -9999, "order": "C",
            }))
            got_v2, _ = cf.fingerprint_zarr(v2_flt)
            self.assertEqual(got_v2.codec_pipeline, ("delta", "blosc:zstd"))


class DiscoveryAndNoveltyRankerTests(unittest.TestCase):
    def _make_tiff_cand(self, name: str, **overrides) -> cf.CorpusCandidate:
        base = dict(
            compression="DEFLATE",
            predictor=2,
            sample_format="uint",
            bits_per_sample=16,
            photometric="MINISBLACK",
            planar_config="CONTIG",
            extra_samples="none",
            mask_layout="nodata",
            overview_ratios=(2, 4, 8),
            crs_family="utm_north",
            geotransform_type="north_up",
        )
        base.update(overrides)
        return cf.CorpusCandidate(
            url=f"/corpus/{name}.tif",
            kind="tiff",
            source="test",
            name=name,
            signature=cf.TiffSignature(**base),
        )

    def _make_zarr_cand(self, name: str, **overrides) -> cf.CorpusCandidate:
        base = dict(
            zarr_format=3,
            codec_pipeline=("bytes", "gzip"),
            chunk_order="C",
            sharding="none",
            dim_count=2,
            coord_monotonicity="desc_y_asc_x",
            calendar="none",
            fill_value_kind="nan",
        )
        base.update(overrides)
        return cf.CorpusCandidate(
            url=f"/corpus/{name}.zarr",
            kind="zarr",
            source="test",
            name=name,
            signature=cf.ZarrSignature(**base),
        )

    def test_greedy_ranker_prefers_exotic_over_50_identical_sentinel2(self):
        cands = [self._make_tiff_cand(f"sentinel2_{i:03d}") for i in range(50)]
        exotic = [
            self._make_tiff_cand(
                "exotic_albers_f32",
                compression="ZSTD",
                predictor=3,
                sample_format="ieee_float",
                bits_per_sample=32,
                crs_family="albers",
                geotransform_type="rotated",
                mask_layout="internal_mask",
            ),
            self._make_tiff_cand(
                "exotic_palette_polar",
                compression="LZW",
                predictor=1,
                bits_per_sample=8,
                photometric="PALETTE",
                crs_family="polar_stereo",
                geotransform_type="south_up",
            ),
            self._make_tiff_cand(
                "exotic_rgb_separate",
                compression="WEBP",
                photometric="RGB",
                planar_config="SEPARATE",
                extra_samples="unassoc_alpha",
                mask_layout="alpha",
                crs_family="epsg:3857",
            ),
            self._make_zarr_cand(
                "exotic_zarr_v3_sharded",
                sharding="sharded:1x8x8",
                dim_count=3,
                calendar="noleap",
                coord_monotonicity="lon_0_360_desc_y_asc_x",
                fill_value_kind="negative_sentinel",
            ),
            self._make_zarr_cand(
                "exotic_zarr_v2_fortran",
                zarr_format=2,
                codec_pipeline=("blosc:lz4",),
                chunk_order="F",
                calendar="360_day",
                coord_monotonicity="irregular",
                fill_value_kind="zero",
            ),
        ]
        all_cands = cands + exotic
        ranked = cf.rank_by_novelty(all_cands, max_select=6)
        selected_names = {r.candidate.name for r in ranked}
        for ex in exotic:
            self.assertIn(ex.name, selected_names)
        # Exactly 1 Sentinel-2 should be chosen among the top 6
        s2_selected = [n for n in selected_names if n.startswith("sentinel2_")]
        self.assertEqual(len(s2_selected), 1)
        # All 6 top selections must have new_tuple=True
        self.assertTrue(all(r.new_tuple for r in ranked))

        # Selecting a 7th forces a duplicate Sentinel-2 with new_tuple=False and score=0
        ranked7 = cf.rank_by_novelty(all_cands, max_select=7)
        self.assertFalse(ranked7[-1].new_tuple)
        self.assertEqual(ranked7[-1].novelty_score, 0.0)

        # Tie-breaking is deterministic under input reversal
        ranked_rev = cf.rank_by_novelty(list(reversed(all_cands)), max_select=6)
        self.assertEqual([r.candidate.url for r in ranked], [r.candidate.url for r in ranked_rev])

    def test_discover_local_dir_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_sig = cf.TiffSignature(
                compression="NONE",
                predictor=1,
                sample_format="uint",
                bits_per_sample=8,
                photometric="RGB",
                planar_config="CONTIG",
                extra_samples="none",
                mask_layout="none",
                overview_ratios=(),
                crs_family="epsg:4326",
                geotransform_type="north_up",
            )
            z_sig = cf.ZarrSignature(
                zarr_format=2,
                codec_pipeline=("none",),
                chunk_order="C",
                sharding="none",
                dim_count=2,
                coord_monotonicity="desc_y_asc_x",
                calendar="none",
                fill_value_kind="zero",
            )
            tif_path = root / "sample.tif"
            zarr_path = root / "sample.zarr"
            cf.write_minimal_geotiff(tif_path, t_sig, size=64)
            cf.write_minimal_zarr(zarr_path, z_sig)

            local_cands = cf.discover_local_dir(root)
            self.assertEqual(len(local_cands), 2)
            self.assertEqual({c.kind for c in local_cands}, {"tiff", "zarr"})

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps([{"url": str(tif_path), "kind": "tiff"}, {"url": str(zarr_path), "kind": "zarr"}]),
                encoding="utf-8",
            )
            man_cands = cf.discover_manifest(manifest)
            self.assertEqual(len(man_cands), 2)


class DifferentialOracleAndShrinkerTests(unittest.TestCase):
    def test_divergence_and_5xx_trigger_semantic_shrink_and_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tif_sig = cf.TiffSignature(
                compression="DEFLATE",
                predictor=2,
                sample_format="int",
                bits_per_sample=16,
                photometric="MINISBLACK",
                planar_config="CONTIG",
                extra_samples="none",
                mask_layout="internal_mask+nodata",
                overview_ratios=(2, 4),
                crs_family="utm_south",
                geotransform_type="north_up",
            )
            zarr_sig = cf.ZarrSignature(
                zarr_format=3,
                codec_pipeline=("sharding_indexed", "bytes", "gzip"),
                chunk_order="C",
                sharding="sharded:1x8x8",
                dim_count=3,
                coord_monotonicity="asc_y_asc_x",
                calendar="noleap",
                fill_value_kind="nan",
            )
            tif_path = root / "src_utm_south.tif"
            zarr_path = root / "src_noleap.zarr"
            cf.write_minimal_geotiff(tif_path, tif_sig, size=64, nodata=-32768)
            cf.write_minimal_zarr(zarr_path, zarr_sig)

            cands = cf.discover_local_dir(root)
            ranked = cf.rank_by_novelty(cands, max_select=10)

            png_a = b"\x89PNG\r\n\x1a\nAAA"
            png_b = b"\x89PNG\r\n\x1a\nBBB"

            def fake_http(url: str) -> tuple[int, bytes, dict[str, str]]:
                # Zarr triggers a 500 on /zarr/bounds -> should shrink into 2-chunk Zarr fixture
                if "/zarr/bounds" in url:
                    return 500, b"internal error: calendar decode panic", {"content-type": "text/plain"}
                # TIFF passes bounds, diverges on /cog/statistics vs reference, and diverges CPU vs GPU
                if "/cog/bounds" in url:
                    return 200, json.dumps({"bounds": [-122.4, 37.7, -122.3, 37.8]}).encode(), {"content-type": "application/json"}
                if "/cog/statistics" in url:
                    if url.startswith("http://ref"):
                        return 200, json.dumps({"b1": {"mean": 100.0, "valid_percent": 100.0, "count": 100, "valid_pixels": 100, "masked_pixels": 0}}).encode(), {"content-type": "application/json"}
                    return 200, json.dumps({"b1": {"mean": 250.0, "valid_percent": 100.0, "count": 100, "valid_pixels": 100, "masked_pixels": 0}}).encode(), {"content-type": "application/json"}
                if "/cog/tiles/" in url:
                    if url.startswith("http://gpu"):
                        return 200, png_b, {"content-type": "application/octet-stream"}
                    return 200, png_a, {"content-type": "application/octet-stream"}
                return 404, b"not found", {}

            shrink_dir = root / "shrunk"
            report = cf.run_differential_checks(
                ranked,
                cogzilla_url="http://cw",
                reference_url="http://ref",
                gpu_url="http://gpu",
                shrink_dir=shrink_dir,
                http_get=fake_http,
            )

            s = report["summary"]
            self.assertEqual(s["selected_candidates"], 2)
            self.assertEqual(s["unique_tiff_signatures"], 1)
            self.assertEqual(s["unique_zarr_signatures"], 1)
            self.assertGreaterEqual(s["divergences"], 2)  # stats divergence + CPU-vs-GPU divergence
            self.assertEqual(s["errors_5xx"], 1)
            self.assertEqual(s["shrunk_fixtures"], 2)

            # Verify shrunk fixtures exist, are valid, preserve their signatures, and record reproduction status
            for rec in report["shrunk_fixtures"]:
                fpath = Path(rec["fixture"])
                mpath = Path(rec["metadata"])
                self.assertTrue(fpath.exists())
                self.assertTrue(mpath.exists())
                meta = json.loads(mpath.read_text(encoding="utf-8"))
                self.assertEqual(meta["approximated_dimensions"], {})
                self.assertIn("reproduced", meta)
                self.assertIn(meta["verification"], ("verified", "synthetic_only"))
                if fpath.suffix == ".tif":
                    re_sig, re_meta = cf.fingerprint_tiff(fpath)
                    self.assertEqual(re_sig, tif_sig)
                    self.assertEqual((re_meta["width"], re_meta["height"]), (64, 64))
                else:
                    re_sig, _ = cf.fingerprint_zarr(fpath)
                    self.assertEqual(re_sig, zarr_sig)

    def test_no_false_passes_and_zarr_variable_forwarding_and_shrink_resilience(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            z_sig = cf.ZarrSignature(
                zarr_format=3,
                codec_pipeline=("bytes", "gzip"),
                chunk_order="C",
                sharding="none",
                dim_count=2,
                coord_monotonicity="desc_y_asc_x",
                calendar="none",
                fill_value_kind="nan",
            )
            zpath = root / "multi.zarr"
            cf.write_minimal_zarr(zpath, z_sig, variable="tas")
            cands = cf.discover_local_dir(root)
            ranked = cf.rank_by_novelty(cands)

            # 1. Valid payloads with NO reference oracle must be marked 'unverified', never 'pass'
            seen_urls: list[str] = []
            valid_png = _make_minimal_png_bytes()

            def ok_no_ref(url: str):
                seen_urls.append(url)
                if "/bounds" in url:
                    return 200, json.dumps({"bounds": [-122.4, 37.5, -122.0, 37.9]}).encode(), {"content-type": "application/json"}
                if "/statistics" in url:
                    return 200, json.dumps({"b1": {"min": 0.0, "max": 10.0, "mean": 5.0}}).encode(), {"content-type": "application/json"}
                return 200, valid_png, {"content-type": "image/png"}

            rep_unv = cf.run_differential_checks(ranked, cogzilla_url="http://cw", http_get=ok_no_ref)
            self.assertEqual(rep_unv["summary"]["passes"], 0)
            self.assertEqual(rep_unv["summary"]["unverified"], 3)
            self.assertEqual(rep_unv["summary"]["divergences"], 0)
            self.assertTrue(all("variable=tas" in u for u in seen_urls))

            # 2. Empty {} bounds, empty {} stats, and 4-byte PNG stub must all be flagged as divergences
            def bad_payloads(url: str):
                if "/bounds" in url:
                    return 200, b"{}", {"content-type": "application/json"}
                return 200, b"\x89PNG", {"content-type": "image/png"}

            rep_bad = cf.run_differential_checks(ranked, cogzilla_url="http://cw", http_get=bad_payloads)
            self.assertEqual(rep_bad["summary"]["divergences"], 1)
            self.assertEqual(rep_bad["summary"]["passes"], 0)

            # 3. Shrinker exception must not abort the report
            with mock.patch.object(cf, "shrink_failing_candidate", side_effect=RuntimeError("disk full")):
                rep_err = cf.run_differential_checks(
                    ranked,
                    cogzilla_url="http://cw",
                    shrink_dir=root / "shrunk_fail",
                    http_get=bad_payloads,
                )
            self.assertEqual(rep_err["summary"]["divergences"], 1)
            self.assertIn("shrink_error", rep_err["results"][0]["detail"])

    def test_cli_oracle_mode_exits_nonzero_on_empty_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            rc_fail = cf.main(["--local-dir", td, "--cogzilla-url", "http://127.0.0.1:9999"])
            self.assertEqual(rc_fail, 1)
            rc_allow = cf.main(["--local-dir", td, "--cogzilla-url", "http://127.0.0.1:9999", "--allow-empty"])
            self.assertEqual(rc_allow, 0)

    def test_cli_offline_discovery_and_json_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_sig = cf.TiffSignature(
                compression="DEFLATE",
                predictor=1,
                sample_format="uint",
                bits_per_sample=8,
                photometric="MINISBLACK",
                planar_config="CONTIG",
                extra_samples="none",
                mask_layout="none",
                overview_ratios=(),
                crs_family="epsg:3857",
                geotransform_type="north_up",
            )
            cf.write_minimal_geotiff(root / "a.tif", t_sig, size=64)
            out_json = root / "report.json"
            rc = cf.main(["--local-dir", str(root), "--max-select", "5", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["summary"]["selected_candidates"], 1)
            self.assertEqual(rep["summary"]["unique_tiff_signatures"], 1)


if __name__ == "__main__":
    unittest.main()
