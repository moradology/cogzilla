#!/usr/bin/env python3
"""Deterministic offline unit tests for benches/corpus_fuzzer.py (#1825)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_fuzzer as cf  # noqa: E402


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

            # Verify shrunk fixtures exist, are valid, and preserve their signatures
            for rec in report["shrunk_fixtures"]:
                fpath = Path(rec["fixture"])
                mpath = Path(rec["metadata"])
                self.assertTrue(fpath.exists())
                self.assertTrue(mpath.exists())
                meta = json.loads(mpath.read_text(encoding="utf-8"))
                self.assertEqual(meta["approximated_dimensions"], {})
                if fpath.suffix == ".tif":
                    re_sig, re_meta = cf.fingerprint_tiff(fpath)
                    self.assertEqual(re_sig, tif_sig)
                    self.assertEqual((re_meta["width"], re_meta["height"]), (64, 64))
                else:
                    re_sig, _ = cf.fingerprint_zarr(fpath)
                    self.assertEqual(re_sig, zarr_sig)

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
