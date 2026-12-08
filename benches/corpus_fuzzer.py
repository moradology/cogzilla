#!/usr/bin/env python3
"""Public real-world COG/Zarr corpus fuzzer ranked by uncovered feature signatures (#1825).

Discovers public or local COG (GeoTIFF) and Zarr (v2/v3) datasets, fingerprints each by its
structural feature signature, greedily selects a high-diversity corpus maximizing newly covered
code-path signatures, runs strict differential oracle checks against Cogzilla (reusing
`benches/oracle_lib.py` plus optional GDAL/rasterio/xarray/pyproj and CPU-vs-GPU parity), and
semantically shrinks any failing dataset into a tiny self-contained local regression fixture
(64x64 GeoTIFF or 2-chunk Zarr v2/v3 store) with ready-to-commit metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_lib as olib  # noqa: E402

# ---------------------------------------------------------------------------
# TIFF & GeoTIFF constants
# ---------------------------------------------------------------------------

TIFF_COMPRESSION_NAMES: dict[int, str] = {
    1: "NONE",
    2: "CCITTRLE",
    5: "LZW",
    6: "OJPEG",
    7: "JPEG",
    8: "DEFLATE",
    32773: "PACKBITS",
    32946: "DEFLATE",
    34712: "JPEG2000",
    34887: "LERC",
    50000: "ZSTD",
    50001: "WEBP",
}

TIFF_COMPRESSION_CODES: dict[str, int] = {
    "NONE": 1,
    "LZW": 5,
    "JPEG": 7,
    "DEFLATE": 8,
    "PACKBITS": 32773,
    "JPEG2000": 34712,
    "LERC": 34887,
    "ZSTD": 50000,
    "WEBP": 50001,
}

TIFF_SAMPLE_FORMAT_NAMES: dict[int, str] = {
    1: "uint",
    2: "int",
    3: "ieee_float",
    4: "undefined",
    5: "complex_int",
    6: "complex_float",
}

TIFF_SAMPLE_FORMAT_CODES: dict[str, int] = {v: k for k, v in TIFF_SAMPLE_FORMAT_NAMES.items()}

TIFF_PHOTOMETRIC_NAMES: dict[int, str] = {
    0: "MINISWHITE",
    1: "MINISBLACK",
    2: "RGB",
    3: "PALETTE",
    4: "MASK",
    5: "CMYK",
    6: "YCBCR",
    8: "CIELAB",
}

TIFF_PHOTOMETRIC_CODES: dict[str, int] = {v: k for k, v in TIFF_PHOTOMETRIC_NAMES.items()}

TIFF_PLANAR_NAMES: dict[int, str] = {
    1: "CONTIG",
    2: "SEPARATE",
}

TIFF_EXTRA_SAMPLE_NAMES: dict[int, str] = {
    0: "unspecified",
    1: "assoc_alpha",
    2: "unassoc_alpha",
}

TIFF_TYPE_SIZES: dict[int, int] = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    6: 1,   # SBYTE
    7: 1,   # UNDEFINED
    8: 2,   # SSHORT
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
    13: 4,  # IFD (Classic TIFF SubIFD offset)
    16: 8,  # LONG8
    17: 8,  # SLONG8
    18: 8,  # IFD8
}

MAX_IFD_TAGS = 1024
MAX_FALLBACK_HTTP_BYTES = 4 * 1024 * 1024  # 4 MiB cap when server ignores HTTP Range

# Curated public STAC catalogs & open geospatial endpoints (used only when --discover-public is passed)
DEFAULT_PUBLIC_CATALOGS: tuple[dict[str, Any], ...] = (
    {
        "name": "earth-search-sentinel2-l2a",
        "kind": "stac",
        "url": "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items?limit=4",
        "asset_keys": ("visual", "red", "scl"),
    },
    {
        "name": "earth-search-cop-dem-glo-30",
        "kind": "stac",
        "url": "https://earth-search.aws.element84.com/v1/collections/cop-dem-glo-30/items?limit=4",
        "asset_keys": ("data",),
    },
    {
        "name": "planetary-computer-landsat-c2-l2",
        "kind": "stac",
        "url": "https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items?limit=4",
        "asset_keys": ("red", "lwir11", "qa_pixel"),
    },
    {
        "name": "planetary-computer-naip",
        "kind": "stac",
        "url": "https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip/items?limit=4",
        "asset_keys": ("image",),
    },
)


# ---------------------------------------------------------------------------
# Feature-signature data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TiffSignature:
    """11-dimensional structural feature signature for a GeoTIFF / COG."""

    compression: str
    predictor: int
    sample_format: str
    bits_per_sample: int
    photometric: str
    planar_config: str
    extra_samples: str
    mask_layout: str
    overview_ratios: tuple[int, ...]
    crs_family: str
    geotransform_type: str

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            self.compression,
            self.predictor,
            self.sample_format,
            self.bits_per_sample,
            self.photometric,
            self.planar_config,
            self.extra_samples,
            self.mask_layout,
            self.overview_ratios,
            self.crs_family,
            self.geotransform_type,
        )

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["overview_ratios"] = list(self.overview_ratios)
        return d

    def dimension_values(self) -> dict[str, str]:
        return {
            "tiff.compression": self.compression,
            "tiff.predictor": str(self.predictor),
            "tiff.sample_format": self.sample_format,
            "tiff.bits_per_sample": str(self.bits_per_sample),
            "tiff.photometric": self.photometric,
            "tiff.planar_config": self.planar_config,
            "tiff.extra_samples": self.extra_samples,
            "tiff.mask_layout": self.mask_layout,
            "tiff.overview_ratios": ",".join(str(r) for r in self.overview_ratios) or "none",
            "tiff.crs_family": self.crs_family,
            "tiff.geotransform_type": self.geotransform_type,
        }

    def fingerprint_hash(self) -> str:
        payload = json.dumps(["tiff", self.as_dict()], sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class ZarrSignature:
    """8-dimensional structural feature signature for a Zarr v2/v3 store."""

    zarr_format: int
    codec_pipeline: tuple[str, ...]
    chunk_order: str
    sharding: str
    dim_count: int
    coord_monotonicity: str
    calendar: str
    fill_value_kind: str

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            self.zarr_format,
            self.codec_pipeline,
            self.chunk_order,
            self.sharding,
            self.dim_count,
            self.coord_monotonicity,
            self.calendar,
            self.fill_value_kind,
        )

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["codec_pipeline"] = list(self.codec_pipeline)
        return d

    def dimension_values(self) -> dict[str, str]:
        return {
            "zarr.zarr_format": str(self.zarr_format),
            "zarr.codec_pipeline": "+".join(self.codec_pipeline) or "none",
            "zarr.chunk_order": self.chunk_order,
            "zarr.sharding": self.sharding,
            "zarr.dim_count": str(self.dim_count),
            "zarr.coord_monotonicity": self.coord_monotonicity,
            "zarr.calendar": self.calendar,
            "zarr.fill_value_kind": self.fill_value_kind,
        }

    def fingerprint_hash(self) -> str:
        payload = json.dumps(["zarr", self.as_dict()], sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class CorpusCandidate:
    """A discovered COG or Zarr dataset with its extracted feature signature."""

    url: str
    kind: str  # "tiff" or "zarr"
    source: str
    name: str
    signature: TiffSignature | ZarrSignature
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "kind": self.kind,
            "source": self.source,
            "name": self.name,
            "signature_hash": self.signature.fingerprint_hash(),
            "signature": self.signature.as_dict(),
            "metadata": self.metadata,
        }


@dataclass
class RankedCandidate:
    """A candidate selected by the greedy novelty ranker with its marginal gain."""

    candidate: CorpusCandidate
    novelty_score: float
    new_tuple: bool
    newly_covered_dims: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.as_dict(),
            "novelty_score": round(self.novelty_score, 4),
            "new_tuple": self.new_tuple,
            "newly_covered_dims": list(self.newly_covered_dims),
        }


@dataclass
class CheckResult:
    """Outcome of one differential oracle check against a dataset."""

    candidate_url: str
    candidate_name: str
    kind: str
    signature_hash: str
    endpoint: str
    status: str  # "pass", "divergence", "error_5xx", "skipped"
    http_status: int | None = None
    detail: str = ""
    shrunk_fixture: str | None = None
    regression_meta: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure-Python TIFF/BigTIFF range reader & fingerprinting
# ---------------------------------------------------------------------------


class _ByteSource:
    """Random-access byte source over a local file, in-memory bytes, or HTTP Range endpoint."""

    def __init__(self, path_or_url: str | Path | bytes, *, timeout: float = 20.0, header_prefetch: int = 65536):
        self._timeout = timeout
        self._raw: bytes | None = None
        self._fh: Any = None
        self._url: str | None = None
        self._cache: dict[int, bytes] = {}
        self._page_size = header_prefetch

        if isinstance(path_or_url, (bytes, bytearray)):
            self._raw = bytes(path_or_url)
        else:
            s = str(path_or_url)
            if s.startswith(("http://", "https://")):
                self._url = s
            else:
                self._fh = open(Path(s), "rb")

    def read_at(self, offset: int, size: int) -> bytes:
        if offset < 0 or size <= 0:
            return b""
        if self._raw is not None:
            return self._raw[offset : offset + size]
        if self._fh is not None:
            self._fh.seek(offset)
            return self._fh.read(size)
        assert self._url is not None
        # Page-cached HTTP Range reads so header/IFD walking takes 1-2 requests.
        end = offset + size
        out = bytearray()
        pos = offset
        while pos < end:
            page_idx = pos // self._page_size
            page_start = page_idx * self._page_size
            page = self._cache.get(page_idx)
            if page is None:
                page_end = page_start + self._page_size - 1
                req = urllib.request.Request(
                    self._url,
                    headers={"Range": f"bytes={page_start}-{page_end}"},
                )
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    status = getattr(resp, "status", 200)
                    if status == 206:
                        cr = resp.headers.get("Content-Range", "")
                        m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr.strip())
                        if m is None or int(m.group(1)) != page_start:
                            raise ValueError(
                                f"Unexpected Content-Range {cr!r} for requested start {page_start}"
                            )
                        page = resp.read(self._page_size)
                    elif status == 200:
                        if page_start >= MAX_FALLBACK_HTTP_BYTES:
                            raise ValueError(
                                f"Remote server ignored Range request (200 OK) at offset {page_start} "
                                f">= {MAX_FALLBACK_HTTP_BYTES} byte cap"
                            )
                        capped = resp.read(min(MAX_FALLBACK_HTTP_BYTES, page_end + 1))
                        page = capped[page_start : page_end + 1]
                    else:
                        raise ValueError(f"Unexpected HTTP status {status} for Range request")
                self._cache[page_idx] = page
            rel = pos - page_start
            if rel >= len(page):
                break
            take = min(end - pos, len(page) - rel)
            out.extend(page[rel : rel + take])
            pos += take
        return bytes(out)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> _ByteSource:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def classify_crs_family(epsg: int | None, *, is_geographic: bool | None = None, proj_name: str = "") -> str:
    """Map an EPSG code or projection metadata into a canonical CRS family bucket."""
    if epsg is not None:
        if epsg == 4326:
            return "epsg:4326"
        if epsg == 3857:
            return "epsg:3857"
        if 32601 <= epsg <= 32660:
            return "utm_north"
        if 32701 <= epsg <= 32760:
            return "utm_south"
        if epsg in (3413, 3031, 3995, 3996, 3571, 3572, 3573, 3574, 3575, 3576):
            return "polar_stereo"
        if epsg in (5070, 5071, 5072, 3005, 3338, 3577, 102003, 102008):
            return "albers"
        if epsg in (2154, 3035, 3395, 3978, 3979, 27700):
            return "lambert"
        if epsg in (4269, 4258, 4674, 4267):
            return "geographic_other"
        if 26901 <= epsg <= 26923:
            return "utm_north"
        return f"epsg:{epsg}"

    low = proj_name.lower()
    if "utm" in low:
        return "utm_south" if "south" in low else "utm_north"
    if "albers" in low:
        return "albers"
    if "stere" in low or "polar" in low:
        return "polar_stereo"
    if "lambert" in low or "lcc" in low or "laea" in low:
        return "lambert"
    if "sinusoid" in low:
        return "sinusoidal"
    if "mercator" in low:
        return "mercator"
    if is_geographic is True:
        return "custom_geographic"
    if is_geographic is False:
        return "custom_projected"
    return "none"


def _parse_ifd(src: _ByteSource, offset: int, endian: str, bigtiff: bool) -> tuple[dict[int, Any], int]:
    """Parse a single Classic TIFF or BigTIFF IFD, returning `(tags_dict, next_ifd_offset)`."""
    tags: dict[int, Any] = {}
    if offset <= 0:
        return tags, 0

    if bigtiff:
        cnt_bytes = src.read_at(offset, 8)
        if len(cnt_bytes) < 8:
            return tags, 0
        count = struct.unpack(endian + "Q", cnt_bytes)[0]
        if count > MAX_IFD_TAGS:
            raise ValueError(f"BigTIFF IFD tag count {count} exceeds safety cap {MAX_IFD_TAGS}")
        entry_size = 20
        entries_raw = src.read_at(offset + 8, count * entry_size + 8)
        if len(entries_raw) < count * entry_size + 8:
            return tags, 0
        next_ifd = struct.unpack(endian + "Q", entries_raw[count * entry_size : count * entry_size + 8])[0]
    else:
        cnt_bytes = src.read_at(offset, 2)
        if len(cnt_bytes) < 2:
            return tags, 0
        count = struct.unpack(endian + "H", cnt_bytes)[0]
        if count > MAX_IFD_TAGS:
            raise ValueError(f"TIFF IFD tag count {count} exceeds safety cap {MAX_IFD_TAGS}")
        entry_size = 12
        entries_raw = src.read_at(offset + 2, count * entry_size + 4)
        if len(entries_raw) < count * entry_size + 4:
            return tags, 0
        next_ifd = struct.unpack(endian + "I", entries_raw[count * entry_size : count * entry_size + 4])[0]

    # Only read value payloads for tags we care about (keeps remote HTTP Range fetches tiny).
    interesting_tags = {
        254, 256, 257, 258, 259, 262, 277, 284, 317, 322, 323, 330, 338, 339,
        33550, 33922, 34264, 34735, 34737, 42113,
    }

    for i in range(count):
        base = i * entry_size
        if bigtiff:
            tag_id, tag_type, val_count = struct.unpack(endian + "HHQ", entries_raw[base : base + 12])
            val_field = entries_raw[base + 12 : base + 20]
            inline_limit = 8
        else:
            tag_id, tag_type, val_count = struct.unpack(endian + "HHI", entries_raw[base : base + 8])
            val_field = entries_raw[base + 8 : base + 12]
            inline_limit = 4

        if tag_id not in interesting_tags:
            continue
        unit_size = TIFF_TYPE_SIZES.get(tag_type, 1)
        total_bytes = unit_size * val_count
        if total_bytes <= 0 or total_bytes > 1_048_576:
            continue
        if total_bytes <= inline_limit:
            raw_val = val_field[:total_bytes]
        else:
            val_off = struct.unpack(endian + ("Q" if bigtiff else "I"), val_field)[0]
            raw_val = src.read_at(val_off, total_bytes)
            if len(raw_val) < total_bytes:
                continue

        tags[tag_id] = _decode_tiff_value(raw_val, tag_type, val_count, endian)

    return tags, next_ifd


def _decode_tiff_value(raw: bytes, tag_type: int, count: int, endian: str) -> Any:
    if tag_type == 2:  # ASCII
        return raw.rstrip(b"\x00").decode("utf-8", errors="replace")
    fmt_map = {
        1: "B",
        3: "H",
        4: "I",
        6: "b",
        7: "B",
        8: "h",
        9: "i",
        11: "f",
        12: "d",
        13: "I",
        16: "Q",
        17: "q",
        18: "Q",
    }
    ch = fmt_map.get(tag_type)
    if ch is not None:
        vals = struct.unpack(endian + (ch * count), raw)
        return vals[0] if count == 1 else vals
    return raw


def _as_tuple(val: Any) -> tuple[Any, ...]:
    if val is None:
        return ()
    if isinstance(val, tuple):
        return val
    if isinstance(val, list):
        return tuple(val)
    return (val,)


def _parse_geokeys(geokey_dir: Any) -> tuple[int | None, bool | None]:
    """Extract `(epsg_code, is_geographic)` from GeoKeyDirectoryTag (34735)."""
    vals = _as_tuple(geokey_dir)
    if len(vals) < 4:
        return None, None
    num_keys = int(vals[3])
    model_type: int | None = None
    geog_epsg: int | None = None
    proj_epsg: int | None = None
    for i in range(num_keys):
        idx = 4 + i * 4
        if idx + 3 >= len(vals):
            break
        key_id, tiff_tag_loc, key_count, val_off = (int(vals[idx + j]) for j in range(4))
        if tiff_tag_loc != 0 or key_count != 1:
            continue
        if key_id == 1024:  # GTModelTypeGeoKey (1=Projected, 2=Geographic)
            model_type = val_off
        elif key_id == 2048 and val_off != 32767:  # GeographicTypeGeoKey
            geog_epsg = val_off
        elif key_id == 3072 and val_off != 32767:  # ProjectedCSTypeGeoKey
            proj_epsg = val_off
    if proj_epsg is not None:
        return proj_epsg, False
    if geog_epsg is not None:
        return geog_epsg, True
    if model_type == 2:
        return None, True
    if model_type == 1:
        return None, False
    return None, None


def _classify_geotransform(tags: Mapping[int, Any]) -> tuple[str, dict[str, Any]]:
    """Classify GeoTIFF geotransform tags into `north_up`, `south_up`, `rotated`, `model_matrix`, `tiepoint_only`, `none`."""
    meta: dict[str, Any] = {}
    if 34264 in tags:  # ModelTransformationTag (16 doubles, row-major 4x4)
        m = _as_tuple(tags[34264])
        if len(m) == 16:
            a, b, _, tx = float(m[0]), float(m[1]), float(m[2]), float(m[3])
            d, e, _, ty = float(m[4]), float(m[5]), float(m[6]), float(m[7])
            meta["affine"] = [a, b, tx, d, e, ty]
            if abs(b) > 1e-12 or abs(d) > 1e-12:
                return "rotated", meta
            if a > 0 and e < 0:
                return "model_matrix", meta
            if a > 0 and e > 0:
                return "south_up", meta
            return "model_matrix", meta
    scale = _as_tuple(tags.get(33550))
    tie = _as_tuple(tags.get(33922))
    if len(scale) >= 2 and len(tie) >= 6:
        sx, sy = float(scale[0]), float(scale[1])
        ox, oy = float(tie[3]), float(tie[4])
        meta["scale"] = [sx, sy]
        meta["origin"] = [ox, oy]
        if sy < 0:
            return "south_up", meta
        return "north_up", meta
    if len(tie) >= 6:
        return "tiepoint_only", meta
    return "none", meta


def fingerprint_tiff(
    path_or_url: str | Path | bytes,
    *,
    timeout: float = 20.0,
) -> tuple[TiffSignature, dict[str, Any]]:
    """Extract the 11-dimensional `TiffSignature` and auxiliary metadata from a local or remote GeoTIFF.

    Uses a zero-dependency pure-Python TIFF/BigTIFF IFD parser (with HTTP Range requests for remote
    URLs), so it works identically offline and in environments without GDAL/rasterio installed.
    """
    with _ByteSource(path_or_url, timeout=timeout) as src:
        hdr = src.read_at(0, 16)
        if len(hdr) < 8:
            raise ValueError("Truncated TIFF header (< 8 bytes)")
        bom = hdr[:2]
        if bom == b"II":
            endian = "<"
        elif bom == b"MM":
            endian = ">"
        else:
            raise ValueError(f"Not a TIFF file (magic={hdr[:4]!r})")

        version = struct.unpack(endian + "H", hdr[2:4])[0]
        if version == 42:
            bigtiff = False
            first_ifd = struct.unpack(endian + "I", hdr[4:8])[0]
        elif version == 43:
            bigtiff = True
            if len(hdr) < 16:
                raise ValueError("Truncated BigTIFF header (< 16 bytes)")
            offset_size, reserved = struct.unpack(endian + "HH", hdr[4:8])
            if offset_size != 8 or reserved != 0:
                raise ValueError(f"Invalid BigTIFF header: offset_size={offset_size}, reserved={reserved}")
            first_ifd = struct.unpack(endian + "Q", hdr[8:16])[0]
        else:
            raise ValueError(f"Unsupported TIFF version: {version}")

        ifds: list[dict[int, Any]] = []
        visited: set[int] = set()
        next_off = first_ifd
        while next_off and next_off not in visited and len(ifds) < 64:
            visited.add(next_off)
            tags, next_off = _parse_ifd(src, next_off, endian, bigtiff)
            if not tags:
                break
            ifds.append(tags)
            # Also follow SubIFDs (tag 330) if present on the main IFD
            for sub_off in _as_tuple(tags.get(330)):
                sub_off_i = int(sub_off)
                if sub_off_i and sub_off_i not in visited and len(ifds) < 64:
                    visited.add(sub_off_i)
                    sub_tags, _ = _parse_ifd(src, sub_off_i, endian, bigtiff)
                    if sub_tags:
                        ifds.append(sub_tags)

    if not ifds:
        raise ValueError("TIFF contains no readable IFDs")

    main = ifds[0]
    width = int(main.get(256, 0))
    height = int(main.get(257, 0))
    comp_code = int(main.get(259, 1))
    compression = TIFF_COMPRESSION_NAMES.get(comp_code, f"CODE_{comp_code}")
    predictor = int(main.get(317, 1))

    sf_vals = _as_tuple(main.get(339, 1))
    sf_code = int(sf_vals[0]) if sf_vals else 1
    sample_format = TIFF_SAMPLE_FORMAT_NAMES.get(sf_code, f"code_{sf_code}")

    bps_vals = _as_tuple(main.get(258, 8))
    bits_per_sample = int(bps_vals[0]) if bps_vals else 8

    photo_code = int(main.get(262, 1))
    photometric = TIFF_PHOTOMETRIC_NAMES.get(photo_code, f"CODE_{photo_code}")

    planar_code = int(main.get(284, 1))
    planar_config = TIFF_PLANAR_NAMES.get(planar_code, f"CODE_{planar_code}")

    extra_vals = _as_tuple(main.get(338))
    if not extra_vals:
        extra_samples = "none"
    else:
        extra_samples = ",".join(TIFF_EXTRA_SAMPLE_NAMES.get(int(v), f"code_{int(v)}") for v in extra_vals)

    has_internal_mask = False
    overview_ratios_set: set[int] = set()
    for sub in ifds[1:]:
        subfile = int(sub.get(254, 0))
        sub_photo = int(sub.get(262, -1))
        if (subfile & 4) != 0 or sub_photo == 4:
            has_internal_mask = True
            continue
        sub_w = int(sub.get(256, 0))
        if width > 0 and 0 < sub_w < width:
            ratio = max(2, int(round(width / float(sub_w))))
            overview_ratios_set.add(ratio)

    has_nodata = 42113 in main and str(main[42113]).strip() != ""
    has_alpha = any(int(v) in (1, 2) for v in extra_vals)
    mask_parts: list[str] = []
    if has_internal_mask:
        mask_parts.append("internal_mask")
    if has_alpha:
        mask_parts.append("alpha")
    if has_nodata:
        mask_parts.append("nodata")
    mask_layout = "+".join(mask_parts) if mask_parts else "none"

    epsg, is_geog = _parse_geokeys(main.get(34735))
    crs_family = classify_crs_family(epsg, is_geographic=is_geog)
    geotransform_type, gt_meta = _classify_geotransform(main)

    sig = TiffSignature(
        compression=compression,
        predictor=predictor,
        sample_format=sample_format,
        bits_per_sample=bits_per_sample,
        photometric=photometric,
        planar_config=planar_config,
        extra_samples=extra_samples,
        mask_layout=mask_layout,
        overview_ratios=tuple(sorted(overview_ratios_set)),
        crs_family=crs_family,
        geotransform_type=geotransform_type,
    )

    meta: dict[str, Any] = {
        "width": width,
        "height": height,
        "samples_per_pixel": int(main.get(277, 1)),
        "bigtiff": bigtiff,
        "epsg": epsg,
        "nodata": main.get(42113),
        "tiled": (322 in main and 323 in main),
        **gt_meta,
    }
    return sig, meta


# ---------------------------------------------------------------------------
# Zarr v2/v3 metadata reader & fingerprinting
# ---------------------------------------------------------------------------


def _read_store_bytes(root: str | Path, rel_path: str, *, timeout: float = 20.0) -> bytes | None:
    s = str(root).rstrip("/")
    if s.startswith(("http://", "https://")):
        url = f"{s}/{rel_path.lstrip('/')}"
        try:
            st, body, _ = olib.http_request(url, timeout=timeout)
            return body if st == 200 else None
        except Exception:
            return None
    p = Path(s) / rel_path
    if not p.is_file():
        return None
    return p.read_bytes()


def _read_store_json(root: str | Path, rel_path: str, *, timeout: float = 20.0) -> dict[str, Any] | None:
    raw = _read_store_bytes(root, rel_path, timeout=timeout)
    if raw is None:
        return None
    try:
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _classify_fill_value(fv: Any) -> str:
    if fv is None:
        return "null"
    if isinstance(fv, str):
        low = fv.strip().lower()
        if low in ("nan", "+nan", "-nan"):
            return "nan"
        if "inf" in low:
            return "inf"
        try:
            fv = float(low)
        except ValueError:
            return "string"
    if isinstance(fv, bool):
        return "bool"
    if isinstance(fv, (int, float)):
        if math.isnan(fv):
            return "nan"
        if math.isinf(fv):
            return "inf"
        if fv == 0:
            return "zero"
        if fv < 0:
            return "negative_sentinel"
        return "positive_sentinel"
    return "other"


def _extract_v3_codecs(codecs_cfg: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, ...], str, str]:
    """Return `(codec_pipeline, chunk_order, sharding)` from a Zarr v3 `codecs` list."""
    pipeline: list[str] = []
    chunk_order = "C"
    sharding = "none"

    def walk(codecs: Sequence[Mapping[str, Any]]) -> None:
        nonlocal chunk_order, sharding
        for c in codecs:
            name = str(c.get("name", "unknown"))
            cfg = c.get("configuration") or {}
            if name == "sharding_indexed":
                chunk_shape = cfg.get("chunk_shape")
                sharding = f"sharded:{'x'.join(str(x) for x in chunk_shape)}" if chunk_shape else "sharded"
                pipeline.append("sharding_indexed")
                inner = cfg.get("codecs") or []
                if isinstance(inner, list):
                    walk(inner)
                continue
            if name == "transpose":
                order = cfg.get("order")
                if isinstance(order, list) and order == list(reversed(range(len(order)))):
                    chunk_order = "F"
                elif order == "F":
                    chunk_order = "F"
                elif order is not None and order != "C":
                    chunk_order = "transposed"
                pipeline.append("transpose")
                continue
            if name == "blosc":
                cname = cfg.get("cname", "lz4")
                pipeline.append(f"blosc:{cname}")
                continue
            pipeline.append(name)

    walk(codecs_cfg)
    return tuple(pipeline) if pipeline else ("none",), chunk_order, sharding


def _extract_v2_codecs(zarray: Mapping[str, Any]) -> tuple[str, ...]:
    pipeline: list[str] = []
    for flt in zarray.get("filters") or []:
        if isinstance(flt, Mapping):
            pipeline.append(str(flt.get("id", "filter")))
    comp = zarray.get("compressor")
    if isinstance(comp, Mapping):
        cid = str(comp.get("id", "unknown"))
        if cid == "blosc":
            cid = f"blosc:{comp.get('cname', 'lz4')}"
        pipeline.append(cid)
    return tuple(pipeline) if pipeline else ("none",)


def _decode_small_1d_coord_v2(root: str | Path, name: str, zarray: Mapping[str, Any]) -> list[float] | None:
    """Decode a tiny 1D coordinate array from a local Zarr v2 store (uncompressed or zlib/gzip)."""
    shape = zarray.get("shape") or []
    chunks = zarray.get("chunks") or []
    if len(shape) != 1 or not chunks or shape[0] <= 0 or shape[0] > 4096:
        return None
    dtype = str(zarray.get("dtype", ""))
    fmt_map = {"<f8": "<d", ">f8": ">d", "<f4": "<f", ">f4": ">f", "<i4": "<i", "<i8": "<q"}
    sfmt = fmt_map.get(dtype)
    if sfmt is None:
        return None
    raw = _read_store_bytes(root, f"{name}/0")
    if raw is None:
        return None
    comp = zarray.get("compressor")
    if isinstance(comp, Mapping):
        cid = comp.get("id")
        if cid == "zlib":
            raw = zlib.decompress(raw)
        elif cid == "gzip":
            import gzip

            raw = gzip.decompress(raw)
        else:
            return None
    elem_size = struct.calcsize(sfmt)
    n = min(int(shape[0]), len(raw) // elem_size)
    if n <= 0:
        return None
    return list(struct.unpack(sfmt[0] + (sfmt[1] * n), raw[: n * elem_size]))


def _decode_small_1d_coord_v3(root: str | Path, name: str, zmeta: Mapping[str, Any]) -> list[float] | None:
    """Decode a tiny 1D coordinate array from a local Zarr v3 store (bytes +/- gzip)."""
    shape = zmeta.get("shape") or []
    if len(shape) != 1 or shape[0] <= 0 or shape[0] > 4096:
        return None
    dt = str(zmeta.get("data_type", ""))
    fmt_map = {"float64": "<d", "float32": "<f", "int32": "<i", "int64": "<q"}
    sfmt = fmt_map.get(dt)
    if sfmt is None:
        return None
    cke = zmeta.get("chunk_key_encoding") or {}
    cke_name = str(cke.get("name", "default"))
    cke_sep = str((cke.get("configuration") or {}).get("separator", "/"))
    if cke_name == "v2":
        chunk_rel = f"{name}/0"
    else:
        chunk_rel = f"{name}/c{cke_sep}0"
    raw = _read_store_bytes(root, chunk_rel)
    if raw is None and chunk_rel != f"{name}/c/0":
        raw = _read_store_bytes(root, f"{name}/c/0")
    if raw is None:
        return None
    codecs = zmeta.get("codecs") or []
    endian = "<"
    for c in reversed(codecs):
        cname = c.get("name")
        cfg = c.get("configuration") or {}
        if cname == "gzip":
            import gzip

            raw = gzip.decompress(raw)
        elif cname == "bytes":
            endian = ">" if cfg.get("endian") == "big" else "<"
        elif cname == "crc32c":
            raw = raw[:-4]
        else:
            return None
    full_fmt = endian + sfmt[1]
    elem_size = struct.calcsize(full_fmt)
    n = min(int(shape[0]), len(raw) // elem_size)
    if n <= 0:
        return None
    return list(struct.unpack(endian + (sfmt[1] * n), raw[: n * elem_size]))


def _classify_coord_monotonicity(
    xs: list[float] | None,
    ys: list[float] | None,
) -> str:
    """Classify spatial coordinate monotonicity and 0..360 longitude wrapping."""
    if not xs and not ys:
        return "unknown"

    def _axis_dir(vals: list[float]) -> tuple[str, bool]:
        if len(vals) < 2:
            return "const", True
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        pos = all(d > 0 for d in diffs)
        neg = all(d < 0 for d in diffs)
        if not pos and not neg:
            return "non_monotonic", False
        abs_diffs = [abs(d) for d in diffs]
        mean_d = sum(abs_diffs) / len(abs_diffs)
        regular = all(abs(d - mean_d) <= 1e-3 * max(1.0, mean_d) for d in abs_diffs)
        return ("asc" if pos else "desc"), regular

    x_dir, x_reg = _axis_dir(xs) if xs else ("unknown", True)
    y_dir, y_reg = _axis_dir(ys) if ys else ("unknown", True)
    if x_dir == "non_monotonic" or y_dir == "non_monotonic":
        return "non_monotonic"
    if not x_reg or not y_reg:
        return "irregular"

    lon_0_360 = bool(xs and max(xs) > 180.5 and min(xs) >= -1.0)
    prefix = "lon_0_360_" if lon_0_360 else ""
    if y_dir in ("asc", "desc") and x_dir in ("asc", "desc"):
        return f"{prefix}{y_dir}_y_{x_dir}_x"
    if y_dir in ("asc", "desc"):
        return f"{prefix}{y_dir}_y"
    if x_dir in ("asc", "desc"):
        return f"{prefix}{x_dir}_x"
    return "unknown"


def _list_local_subdirs(root: str | Path) -> list[str]:
    s = str(root)
    if s.startswith(("http://", "https://")):
        return []
    p = Path(s)
    if not p.is_dir():
        return []
    return sorted(child.name for child in p.iterdir() if child.is_dir() and not child.name.startswith("."))


def fingerprint_zarr(
    path_or_url: str | Path,
    *,
    variable: str | None = None,
    timeout: float = 20.0,
) -> tuple[ZarrSignature, dict[str, Any]]:
    """Extract the 8-dimensional `ZarrSignature` and auxiliary metadata from a Zarr v2 or v3 store."""
    coord_names = {"x", "y", "lon", "longitude", "lat", "latitude", "time", "spatial_ref", "crs"}

    # 1. Try Zarr v3 (`zarr.json`)
    v3_root = _read_store_json(path_or_url, "zarr.json", timeout=timeout)
    if v3_root is not None and int(v3_root.get("zarr_format", 0)) == 3:
        arrays: dict[str, dict[str, Any]] = {}
        if v3_root.get("node_type") == "array":
            arrays[""] = v3_root
        else:
            # Check consolidated_metadata (if present) or local subdirectories
            consolidated = (v3_root.get("consolidated_metadata") or {}).get("metadata") or {}
            if isinstance(consolidated, dict) and consolidated:
                for k, v in consolidated.items():
                    if isinstance(v, dict) and v.get("node_type") == "array":
                        arrays[k] = v
            else:
                for sub in _list_local_subdirs(path_or_url):
                    sub_meta = _read_store_json(path_or_url, f"{sub}/zarr.json", timeout=timeout)
                    if sub_meta and sub_meta.get("node_type") == "array":
                        arrays[sub] = sub_meta
                # Also probe common variable names for remote stores without consolidated metadata
                if not arrays:
                    for probe in ("data", "tas", "band_data", "x", "y", "time"):
                        sub_meta = _read_store_json(path_or_url, f"{probe}/zarr.json", timeout=timeout)
                        if sub_meta and sub_meta.get("node_type") == "array":
                            arrays[probe] = sub_meta

        if not arrays:
            raise ValueError(f"Zarr v3 store at {path_or_url} contains no discoverable arrays")

        var_name, var_meta = _select_primary_array(arrays, variable, coord_names)
        codecs = var_meta.get("codecs") or []
        codec_pipeline, chunk_order, sharding = _extract_v3_codecs(codecs)
        dim_count = len(var_meta.get("shape") or [])
        fill_value_kind = _classify_fill_value(var_meta.get("fill_value"))

        calendar = "none"
        for tname in ("time", "t"):
            tmeta = arrays.get(tname)
            if tmeta:
                tattrs = tmeta.get("attributes") or {}
                if tattrs.get("calendar"):
                    calendar = str(tattrs["calendar"]).lower()
                    break

        xs = _decode_first_coord(path_or_url, arrays, ("x", "lon", "longitude"), _decode_small_1d_coord_v3)
        ys = _decode_first_coord(path_or_url, arrays, ("y", "lat", "latitude"), _decode_small_1d_coord_v3)
        coord_mono = _classify_coord_monotonicity(xs, ys)

        sig = ZarrSignature(
            zarr_format=3,
            codec_pipeline=codec_pipeline,
            chunk_order=chunk_order,
            sharding=sharding,
            dim_count=dim_count,
            coord_monotonicity=coord_mono,
            calendar=calendar,
            fill_value_kind=fill_value_kind,
        )
        meta = {
            "variable": var_name,
            "shape": var_meta.get("shape"),
            "data_type": var_meta.get("data_type"),
            "fill_value": var_meta.get("fill_value"),
            "dimension_names": var_meta.get("dimension_names"),
        }
        return sig, meta

    # 2. Try Zarr v2 (`.zmetadata`, `.zarray`, or `.zgroup` + child `.zarray`)
    zarrays: dict[str, dict[str, Any]] = {}
    zattrs_map: dict[str, dict[str, Any]] = {}

    zmeta = _read_store_json(path_or_url, ".zmetadata", timeout=timeout)
    if zmeta is not None and isinstance(zmeta.get("metadata"), dict):
        for key, val in zmeta["metadata"].items():
            if not isinstance(val, dict):
                continue
            if key == ".zarray":
                zarrays[""] = val
            elif key.endswith("/.zarray"):
                zarrays[key[: -len("/.zarray")]] = val
            elif key == ".zattrs":
                zattrs_map[""] = val
            elif key.endswith("/.zattrs"):
                zattrs_map[key[: -len("/.zattrs")]] = val
    else:
        root_arr = _read_store_json(path_or_url, ".zarray", timeout=timeout)
        if root_arr is not None:
            zarrays[""] = root_arr
            ra = _read_store_json(path_or_url, ".zattrs", timeout=timeout)
            if ra:
                zattrs_map[""] = ra
        else:
            for sub in _list_local_subdirs(path_or_url):
                sa = _read_store_json(path_or_url, f"{sub}/.zarray", timeout=timeout)
                if sa is not None:
                    zarrays[sub] = sa
                    sat = _read_store_json(path_or_url, f"{sub}/.zattrs", timeout=timeout)
                    if sat:
                        zattrs_map[sub] = sat

    if not zarrays:
        raise ValueError(f"Not a recognizable Zarr v2/v3 store: {path_or_url}")

    var_name, var_meta = _select_primary_array(zarrays, variable, coord_names)
    codec_pipeline = _extract_v2_codecs(var_meta)
    chunk_order = str(var_meta.get("order", "C")).upper()
    dim_count = len(var_meta.get("shape") or [])
    fill_value_kind = _classify_fill_value(var_meta.get("fill_value"))

    calendar = "none"
    for tname in ("time", "t"):
        tattrs = zattrs_map.get(tname) or {}
        if tattrs.get("calendar"):
            calendar = str(tattrs["calendar"]).lower()
            break

    xs = _decode_first_coord(path_or_url, zarrays, ("x", "lon", "longitude"), _decode_small_1d_coord_v2)
    ys = _decode_first_coord(path_or_url, zarrays, ("y", "lat", "latitude"), _decode_small_1d_coord_v2)
    coord_mono = _classify_coord_monotonicity(xs, ys)

    sig = ZarrSignature(
        zarr_format=2,
        codec_pipeline=codec_pipeline,
        chunk_order=chunk_order,
        sharding="none",
        dim_count=dim_count,
        coord_monotonicity=coord_mono,
        calendar=calendar,
        fill_value_kind=fill_value_kind,
    )
    meta = {
        "variable": var_name,
        "shape": var_meta.get("shape"),
        "chunks": var_meta.get("chunks"),
        "dtype": var_meta.get("dtype"),
        "fill_value": var_meta.get("fill_value"),
    }
    return sig, meta


def _select_primary_array(
    arrays: Mapping[str, dict[str, Any]],
    variable: str | None,
    coord_names: set[str],
) -> tuple[str, dict[str, Any]]:
    if variable is not None and variable in arrays:
        return variable, arrays[variable]
    non_coords = [(k, v) for k, v in arrays.items() if k.rsplit("/", 1)[-1].lower() not in coord_names]
    pool = non_coords if non_coords else list(arrays.items())
    # Prefer highest dimensionality, then deterministic name ordering.
    pool.sort(key=lambda kv: (-len(kv[1].get("shape") or []), kv[0]))
    return pool[0]


def _decode_first_coord(
    root: str | Path,
    arrays: Mapping[str, dict[str, Any]],
    names: Sequence[str],
    decoder: Callable[[str | Path, str, Mapping[str, Any]], list[float] | None],
) -> list[float] | None:
    for name in names:
        if name in arrays:
            vals = decoder(root, name, arrays[name])
            if vals is not None:
                return vals
    return None


# ---------------------------------------------------------------------------
# Catalog discovery (local-dir, manifest, public STAC)
# ---------------------------------------------------------------------------


def _is_zarr_dir(path: Path) -> bool:
    return any((path / marker).is_file() for marker in ("zarr.json", ".zmetadata", ".zgroup", ".zarray"))


def discover_local_dir(root_dir: str | Path) -> list[CorpusCandidate]:
    """Recursively discover local GeoTIFFs and Zarr stores and fingerprint each."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Local corpus directory does not exist: {root}")
    candidates: list[CorpusCandidate] = []

    def walk(d: Path) -> None:
        if _is_zarr_dir(d):
            try:
                sig, meta = fingerprint_zarr(d)
                candidates.append(
                    CorpusCandidate(
                        url=str(d.resolve()),
                        kind="zarr",
                        source=f"local:{root.name}",
                        name=d.name,
                        signature=sig,
                        metadata=meta,
                    )
                )
            except Exception:
                pass
            return  # Do not descend into Zarr sub-arrays as independent stores
        for child in sorted(d.iterdir()):
            if child.name.startswith("."):
                continue
            if child.is_dir():
                walk(child)
            elif child.is_file() and child.suffix.lower() in (".tif", ".tiff"):
                try:
                    sig, meta = fingerprint_tiff(child)
                    candidates.append(
                        CorpusCandidate(
                            url=str(child.resolve()),
                            kind="tiff",
                            source=f"local:{root.name}",
                            name=child.name,
                            signature=sig,
                            metadata=meta,
                        )
                    )
                except Exception:
                    pass

    walk(root)
    return candidates


def discover_manifest(manifest_path: str | Path, *, timeout: float = 20.0) -> list[CorpusCandidate]:
    """Load a JSON or newline-delimited manifest of COG/Zarr URLs or paths and fingerprint each."""
    p = Path(manifest_path)
    text = p.read_text(encoding="utf-8").strip()
    entries: list[dict[str, Any]] = []
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        raw_list = parsed if isinstance(parsed, list) else parsed.get("items", [])
        for item in raw_list:
            if isinstance(item, str):
                entries.append({"url": item})
            elif isinstance(item, dict) and item.get("url"):
                entries.append(item)
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            entries.append({"url": line})

    candidates: list[CorpusCandidate] = []
    for entry in entries:
        url = str(entry["url"])
        kind = str(entry.get("kind") or _infer_kind(url)).lower()
        name = str(entry.get("name") or Path(urllib.parse.urlparse(url).path).name or url)
        source = str(entry.get("source") or f"manifest:{p.name}")
        try:
            if kind == "zarr":
                sig, meta = fingerprint_zarr(url, variable=entry.get("variable"), timeout=timeout)
            else:
                kind = "tiff"
                sig, meta = fingerprint_tiff(url, timeout=timeout)
            candidates.append(
                CorpusCandidate(url=url, kind=kind, source=source, name=name, signature=sig, metadata=meta)
            )
        except Exception:
            continue
    return candidates


def _infer_kind(url: str) -> str:
    low = urllib.parse.urlparse(url).path.lower().rstrip("/")
    if low.endswith(".zarr") or low.endswith("zarr.json") or low.endswith(".zmetadata"):
        return "zarr"
    p = Path(url)
    if p.is_dir() and _is_zarr_dir(p):
        return "zarr"
    return "tiff"


def discover_stac_catalog(
    catalog_url: str,
    *,
    source_name: str = "stac",
    asset_keys: Sequence[str] | None = None,
    max_items: int = 8,
    timeout: float = 20.0,
) -> list[CorpusCandidate]:
    """Sample COG and Zarr asset URLs from a STAC items endpoint and fingerprint each."""
    st, body, _ = olib.http_request(catalog_url, timeout=timeout)
    if st != 200:
        return []
    doc = json.loads(body.decode("utf-8"))
    features = doc.get("features") or []
    candidates: list[CorpusCandidate] = []
    seen_urls: set[str] = set()

    for feat in features[:max_items]:
        feat_id = str(feat.get("id", "item"))
        assets = feat.get("assets") or {}
        for akey, asset in assets.items():
            if asset_keys and akey not in asset_keys:
                continue
            href = str(asset.get("href", ""))
            if not href.startswith(("http://", "https://")) or href in seen_urls:
                continue
            atype = str(asset.get("type", "")).lower()
            is_zarr = "zarr" in atype or href.rstrip("/").endswith(".zarr")
            is_tiff = "tiff" in atype or "geotiff" in atype or href.lower().split("?")[0].endswith((".tif", ".tiff"))
            if not is_zarr and not is_tiff:
                continue
            seen_urls.add(href)
            try:
                if is_zarr:
                    sig, meta = fingerprint_zarr(href, timeout=timeout)
                    kind = "zarr"
                else:
                    sig, meta = fingerprint_tiff(href, timeout=timeout)
                    kind = "tiff"
                candidates.append(
                    CorpusCandidate(
                        url=href,
                        kind=kind,
                        source=source_name,
                        name=f"{feat_id}:{akey}",
                        signature=sig,
                        metadata=meta,
                    )
                )
            except Exception:
                continue
    return candidates


# ---------------------------------------------------------------------------
# Greedy novelty ranker
# ---------------------------------------------------------------------------


def rank_by_novelty(
    candidates: Sequence[CorpusCandidate],
    *,
    max_select: int | None = None,
    covered_signatures: Iterable[tuple[str, tuple[Any, ...]]] = (),
    covered_dim_values: Iterable[tuple[str, str]] = (),
) -> list[RankedCandidate]:
    """Greedily select candidates maximizing uncovered feature-signature diversity.

    Scoring at each greedy step:
      - +10.0 if the full `(kind, signature.as_tuple())` has never been seen before
      - +2.0  for each uncovered `(dimension, value)` pair
      - +0.5  normalized pairwise interaction bonus for uncovered `(dim_i=v_i, dim_j=v_j)` pairs
      - +0.25 kind-balance bonus when selecting the currently under-represented kind (tiff vs zarr)

    Deterministic tie-breaking uses `(score desc, signature_hash asc, url asc)`.
    """
    seen_tuples: set[tuple[str, tuple[Any, ...]]] = set(covered_signatures)
    seen_dims: set[tuple[str, str]] = set(covered_dim_values)
    seen_pairs: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    kind_counts: dict[str, int] = {"tiff": 0, "zarr": 0}

    remaining = list(candidates)
    limit = len(remaining) if max_select is None else min(max_select, len(remaining))
    selected: list[RankedCandidate] = []

    def _dim_pairs(dim_items: list[tuple[str, str]]) -> list[tuple[tuple[str, str], tuple[str, str]]]:
        pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []
        n = len(dim_items)
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((dim_items[i], dim_items[j]))
        return pairs

    for _ in range(limit):
        if not remaining:
            break
        best_idx = 0
        best_key: tuple[float, str, str, str, str] | None = None
        best_info: tuple[float, bool, tuple[str, ...], list[tuple[str, str]], list[tuple[tuple[str, str], tuple[str, str]]]] | None = None

        min_kind_count = min(kind_counts.values())

        for idx, cand in enumerate(remaining):
            tup_key = (cand.kind, cand.signature.as_tuple())
            dim_items = sorted(cand.signature.dimension_values().items())
            new_tuple = tup_key not in seen_tuples
            new_dims = [d for d in dim_items if d not in seen_dims]
            pairs = _dim_pairs(dim_items)
            new_pairs_count = sum(1 for pr in pairs if pr not in seen_pairs)
            norm_pair_bonus = (0.5 * new_pairs_count / max(1, len(pairs))) * 4.0

            score = (10.0 if new_tuple else 0.0) + 2.0 * len(new_dims) + norm_pair_bonus
            if kind_counts.get(cand.kind, 0) == min_kind_count and new_tuple:
                score += 0.25

            sort_key = (-score, cand.signature.fingerprint_hash(), cand.source, cand.name, cand.url)
            if best_key is None or sort_key < best_key:
                best_key = sort_key
                best_idx = idx
                best_info = (
                    score,
                    new_tuple,
                    tuple(f"{k}={v}" for k, v in new_dims),
                    dim_items,
                    pairs,
                )

        assert best_info is not None
        chosen = remaining.pop(best_idx)
        score, new_tuple, newly_covered_dims, dim_items, pairs = best_info
        seen_tuples.add((chosen.kind, chosen.signature.as_tuple()))
        seen_dims.update(dim_items)
        seen_pairs.update(pairs)
        kind_counts[chosen.kind] = kind_counts.get(chosen.kind, 0) + 1
        selected.append(
            RankedCandidate(
                candidate=chosen,
                novelty_score=score,
                new_tuple=new_tuple,
                newly_covered_dims=newly_covered_dims,
            )
        )

    return selected


# ---------------------------------------------------------------------------
# Semantic shrinker (64x64 GeoTIFF & 2-chunk Zarr v2/v3)
# ---------------------------------------------------------------------------


def _crs_family_to_epsg(crs_family: str, orig_epsg: int | None = None) -> int | None:
    if orig_epsg is not None and orig_epsg > 0:
        return orig_epsg
    if crs_family.startswith("epsg:"):
        try:
            return int(crs_family.split(":", 1)[1])
        except ValueError:
            return 4326
    mapping = {
        "utm_north": 32610,
        "utm_south": 32718,
        "albers": 5070,
        "polar_stereo": 3413,
        "lambert": 3035,
        "geographic_other": 4269,
        "custom_geographic": 4326,
        "custom_projected": 3857,
        "mercator": 3857,
        "sinusoidal": 3857,
        "none": None,
    }
    return mapping.get(crs_family, 4326)


def _apply_predictor_2(row_bytes: bytes, width: int, spp: int, bps: int) -> bytes:
    """Apply TIFF Predictor=2 horizontal differencing on one scanline."""
    bytes_per_sample = max(1, bps // 8)
    out = bytearray(row_bytes)
    if bytes_per_sample == 1:
        for x in range(width - 1, 0, -1):
            for s in range(spp):
                idx = x * spp + s
                prev = (x - 1) * spp + s
                out[idx] = (out[idx] - out[prev]) & 0xFF
        return bytes(out)
    fmt = "<H" if bytes_per_sample == 2 else "<I"
    mask = (1 << (8 * bytes_per_sample)) - 1
    for x in range(width - 1, 0, -1):
        for s in range(spp):
            off = (x * spp + s) * bytes_per_sample
            poff = ((x - 1) * spp + s) * bytes_per_sample
            cur = struct.unpack_from(fmt, out, off)[0]
            prv = struct.unpack_from(fmt, out, poff)[0]
            struct.pack_into(fmt, out, off, (cur - prv) & mask)
    return bytes(out)


def _apply_predictor_3(row_bytes: bytes, width: int, spp: int, bps: int) -> bytes:
    """Apply TIFF Predictor=3 floating-point byte-plane shuffling + horizontal differencing."""
    b = max(4, bps // 8)
    n_samples = width * spp
    # Little-endian input -> big-endian byte planes (MSB first)
    planes = bytearray(n_samples * b)
    for i in range(n_samples):
        for byte_idx in range(b):
            # byte_idx 0 = MSB (b - 1 in little-endian)
            planes[byte_idx * n_samples + i] = row_bytes[i * b + (b - 1 - byte_idx)]
    # Horizontal differencing across the entire byte-shuffled row
    out = bytearray(planes)
    for i in range(len(out) - 1, 0, -1):
        out[i] = (out[i] - out[i - 1]) & 0xFF
    return bytes(out)


def _make_sample_tile_bytes(
    width: int,
    height: int,
    spp: int,
    sample_format: str,
    bits_per_sample: int,
    planar_config: str,
    predictor: int,
    compression: str,
) -> list[bytes]:
    """Generate deterministic tile byte payload(s) for a 64x64 synthetic GeoTIFF."""
    bps = bits_per_sample if bits_per_sample in (8, 16, 32, 64) else 8
    if sample_format == "ieee_float":
        bps = 64 if bps == 64 else 32
        fmt = "<d" if bps == 64 else "<f"
    elif sample_format == "int":
        fmt = {8: "<b", 16: "<h", 32: "<i", 64: "<q"}[bps]
    else:
        fmt = {8: "<B", 16: "<H", 32: "<I", 64: "<Q"}[bps]

    def pixel_val(x: int, y: int, s: int) -> Any:
        if sample_format == "ieee_float":
            v = (x * 3 + y * 5 + s * 17) % 200 + 10
            return float(v) * 0.25
        if sample_format == "int" and bps == 8:
            return int(((x * 3 + y * 5 + s * 17) % 200) - 100)
        v = (x * 3 + y * 5 + s * 17) % 200 + 10
        return int(v)

    tile_specs = [(spp, list(range(spp)))] if planar_config == "CONTIG" else [(1, [s]) for s in range(spp)]
    tiles: list[bytes] = []
    for tile_spp, band_indices in tile_specs:
        raw_rows = bytearray()
        for y in range(height):
            row = bytearray()
            for x in range(width):
                for s in band_indices:
                    row.extend(struct.pack(fmt, pixel_val(x, y, s)))
            if predictor == 2 and sample_format != "ieee_float":
                row = bytearray(_apply_predictor_2(bytes(row), width, tile_spp, bps))
            elif predictor == 3 and sample_format == "ieee_float":
                row = bytearray(_apply_predictor_3(bytes(row), width, tile_spp, bps))
            raw_rows.extend(row)
        payload = zlib.compress(bytes(raw_rows), level=6) if compression == "DEFLATE" else bytes(raw_rows)
        tiles.append(payload)
    return tiles


def _pack_ifd_block(
    entries: list[tuple[int, int, int, bytes]],
    base_offset: int,
    next_ifd_offset: int,
) -> bytes:
    """Serialize one Classic TIFF IFD (entries sorted by tag_id) plus its out-of-line tag data."""
    entries_sorted = sorted(entries, key=lambda e: e[0])
    n = len(entries_sorted)
    ifd_size = 2 + n * 12 + 4
    data_cursor = base_offset + ifd_size
    ifd_buf = bytearray(struct.pack("<H", n))
    extra_buf = bytearray()

    for tag_id, tag_type, count, val_bytes in entries_sorted:
        if len(val_bytes) <= 4:
            padded = val_bytes + b"\x00" * (4 - len(val_bytes))
            ifd_buf.extend(struct.pack("<HHI", tag_id, tag_type, count))
            ifd_buf.extend(padded)
        else:
            ifd_buf.extend(struct.pack("<HHII", tag_id, tag_type, count, data_cursor))
            extra_buf.extend(val_bytes)
            data_cursor += len(val_bytes)
            if len(val_bytes) % 2 == 1:
                extra_buf.append(0)
                data_cursor += 1

    ifd_buf.extend(struct.pack("<I", next_ifd_offset))
    return bytes(ifd_buf) + bytes(extra_buf)


def write_minimal_geotiff(
    out_path: Path,
    sig: TiffSignature,
    *,
    size: int = 64,
    orig_epsg: int | None = None,
    nodata: Any = None,
) -> tuple[Path, str]:
    """Write a self-contained `size x size` tiled GeoTIFF preserving `sig` using only stdlib.

    Returns `(path, actual_compression)`. Supports NONE and DEFLATE natively; if another
    compression (e.g. ZSTD/LZW) was requested and `rasterio` is not available, falls back
    cleanly to DEFLATE while preserving predictor, dtype, photometric, planar config, masks,
    overviews, CRS GeoKeys, and geotransform tags.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    actual_comp = "NONE" if sig.compression == "NONE" else "DEFLATE"
    comp_code = TIFF_COMPRESSION_CODES[actual_comp]
    photo_code = TIFF_PHOTOMETRIC_CODES.get(sig.photometric, 1)
    sf_code = TIFF_SAMPLE_FORMAT_CODES.get(sig.sample_format, 1)
    planar_code = 2 if sig.planar_config == "SEPARATE" else 1
    bps = sig.bits_per_sample if sig.bits_per_sample in (8, 16, 32, 64) else 8
    if sig.sample_format == "ieee_float":
        bps = 64 if bps == 64 else 32
    predictor = sig.predictor if sig.predictor in (1, 2, 3) else 1

    base_bands = 3 if sig.photometric in ("RGB", "YCBCR") else (4 if sig.photometric == "CMYK" else 1)
    extra_codes: list[int] = []
    if sig.extra_samples != "none":
        rev_extra = {v: k for k, v in TIFF_EXTRA_SAMPLE_NAMES.items()}
        for part in sig.extra_samples.split(","):
            extra_codes.append(rev_extra.get(part.strip(), 2))
    elif "alpha" in sig.mask_layout.split("+"):
        extra_codes.append(2)
    spp = base_bands + len(extra_codes)

    epsg = _crs_family_to_epsg(sig.crs_family, orig_epsg=orig_epsg)
    is_geog = epsg in (4326, 4269, 4258, 4674, 4267) or sig.crs_family in ("epsg:4326", "geographic_other", "custom_geographic")

    # Build list of IFD specs: main IFD + optional overviews + optional internal mask IFD
    ifd_specs: list[dict[str, Any]] = [
        {"kind": "main", "w": size, "h": size, "subfile": 0}
    ]
    for ratio in sig.overview_ratios:
        if ratio >= 2:
            ow = max(4, size // ratio)
            oh = max(4, size // ratio)
            if ow < size:
                ifd_specs.append({"kind": "overview", "w": ow, "h": oh, "subfile": 1})
    if "internal_mask" in sig.mask_layout.split("+"):
        ifd_specs.append({"kind": "mask", "w": size, "h": size, "subfile": 4})

    # Pre-generate tile payloads for every IFD
    buf = bytearray(b"II" + struct.pack("<HI", 42, 0))  # placeholder for first IFD offset
    ifd_tile_layouts: list[tuple[list[int], list[int]]] = []
    for spec in ifd_specs:
        if spec["kind"] == "mask":
            raw_mask = bytes([255 if (x + y) % 7 != 0 else 0 for y in range(spec["h"]) for x in range(spec["w"])])
            tiles = [zlib.compress(raw_mask) if actual_comp == "DEFLATE" else raw_mask]
        else:
            tiles = _make_sample_tile_bytes(
                spec["w"],
                spec["h"],
                spp,
                sig.sample_format,
                bps,
                sig.planar_config,
                predictor,
                actual_comp,
            )
        offsets: list[int] = []
        counts: list[int] = []
        for t in tiles:
            offsets.append(len(buf))
            counts.append(len(t))
            buf.extend(t)
            if len(t) % 2 == 1:
                buf.append(0)
        ifd_tile_layouts.append((offsets, counts))

    # Helper to build entries for one IFD
    def build_entries(idx: int) -> list[tuple[int, int, int, bytes]]:
        spec = ifd_specs[idx]
        offsets, counts = ifd_tile_layouts[idx]
        w, h = spec["w"], spec["h"]
        is_mask = spec["kind"] == "mask"
        e_spp = 1 if is_mask else spp
        e_bps = 8 if is_mask else bps
        e_photo = 4 if is_mask else photo_code
        e_sf = 1 if is_mask else sf_code
        e_pred = 1 if is_mask else predictor
        e_planar = 1 if is_mask else planar_code

        entries: list[tuple[int, int, int, bytes]] = [
            (254, 4, 1, struct.pack("<I", spec["subfile"])),
            (256, 4, 1, struct.pack("<I", w)),
            (257, 4, 1, struct.pack("<I", h)),
            (258, 3, e_spp, struct.pack("<" + "H" * e_spp, *([e_bps] * e_spp))),
            (259, 3, 1, struct.pack("<H", comp_code)),
            (262, 3, 1, struct.pack("<H", e_photo)),
            (277, 3, 1, struct.pack("<H", e_spp)),
            (284, 3, 1, struct.pack("<H", e_planar)),
            (317, 3, 1, struct.pack("<H", e_pred)),
            (322, 4, 1, struct.pack("<I", w)),
            (323, 4, 1, struct.pack("<I", h)),
            (324, 4, len(offsets), struct.pack("<" + "I" * len(offsets), *offsets)),
            (325, 4, len(counts), struct.pack("<" + "I" * len(counts), *counts)),
            (339, 3, e_spp, struct.pack("<" + "H" * e_spp, *([e_sf] * e_spp))),
        ]

        if not is_mask and extra_codes:
            entries.append((338, 3, len(extra_codes), struct.pack("<" + "H" * len(extra_codes), *extra_codes)))

        if not is_mask and sig.photometric == "PALETTE":
            # 256-entry grayscale/ramp colormap (R[256], G[256], B[256]) in 16-bit TIFF units
            cmap = [i * 257 for i in range(256)] * 3
            entries.append((320, 3, len(cmap), struct.pack("<" + "H" * len(cmap), *cmap)))

        if spec["kind"] == "main":
            # Geotransform tags
            if sig.geotransform_type == "rotated":
                mat = [
                    0.001, 0.0002, 0.0, -122.4,
                    0.0002, -0.001, 0.0, 37.8,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ]
                entries.append((34264, 12, 16, struct.pack("<16d", *mat)))
            elif sig.geotransform_type == "model_matrix":
                mat = [
                    0.001, 0.0, 0.0, -122.4,
                    0.0, -0.001, 0.0, 37.8,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ]
                entries.append((34264, 12, 16, struct.pack("<16d", *mat)))
            elif sig.geotransform_type == "south_up":
                scale = (0.001, -0.001, 0.0) if is_geog else (10.0, -10.0, 0.0)
                tie = (0.0, 0.0, 0.0, -122.4 if is_geog else 500000.0, 37.7 if is_geog else 4180000.0, 0.0)
                entries.append((33550, 12, 3, struct.pack("<3d", *scale)))
                entries.append((33922, 12, 6, struct.pack("<6d", *tie)))
            elif sig.geotransform_type == "tiepoint_only":
                tie = (0.0, 0.0, 0.0, -122.4, 37.8, 0.0)
                entries.append((33922, 12, 6, struct.pack("<6d", *tie)))
            elif sig.geotransform_type != "none":
                scale = (0.001, 0.001, 0.0) if is_geog else (10.0, 10.0, 0.0)
                tie = (0.0, 0.0, 0.0, -122.4 if is_geog else 500000.0, 37.8 if is_geog else 4180000.0, 0.0)
                entries.append((33550, 12, 3, struct.pack("<3d", *scale)))
                entries.append((33922, 12, 6, struct.pack("<6d", *tie)))

            # GeoKeyDirectoryTag (34735)
            if epsg is not None:
                geokeys = [
                    1, 1, 0, 2,
                    1024, 0, 1, 2 if is_geog else 1,
                    2048 if is_geog else 3072, 0, 1, epsg,
                ]
                entries.append((34735, 3, len(geokeys), struct.pack("<" + "H" * len(geokeys), *geokeys)))

            # GDAL_NODATA (42113)
            if "nodata" in sig.mask_layout.split("+"):
                nd_str = str(nodata if nodata is not None else (-9999 if sig.sample_format != "uint" else 0))
                nd_bytes = nd_str.encode("ascii") + b"\x00"
                entries.append((42113, 2, len(nd_bytes), nd_bytes))

        return entries

    # Serialize IFDs chained at the end of the file
    first_ifd_offset = len(buf)
    struct.pack_into("<I", buf, 4, first_ifd_offset)
    for idx in range(len(ifd_specs)):
        entries = build_entries(idx)
        cur_off = len(buf)
        # Measure block size with dummy next_ifd=0, then rewrite with real next_ifd offset
        trial = _pack_ifd_block(entries, cur_off, 0)
        next_off = cur_off + len(trial) if idx + 1 < len(ifd_specs) else 0
        block = _pack_ifd_block(entries, cur_off, next_off)
        buf.extend(block)

    out_path.write_bytes(bytes(buf))
    return out_path, actual_comp


def _fill_value_for_kind(kind: str, is_float: bool = True) -> Any:
    if kind == "null":
        return None
    if kind == "nan":
        return "NaN" if is_float else 0
    if kind == "inf":
        return "Infinity" if is_float else 0
    if kind == "zero":
        return 0.0 if is_float else 0
    if kind == "negative_sentinel":
        return -9999.0 if is_float else -9999
    if kind == "positive_sentinel":
        return 65535.0 if is_float else 65535
    return 0.0 if is_float else 0


def _make_coord_values(monotonicity: str, nx: int = 8, ny: int = 8) -> tuple[list[float], list[float]]:
    if monotonicity == "irregular":
        xs = [-122.4 + 0.01 * (i * i + i) for i in range(nx)]
        ys = [37.9 - 0.01 * (i * i + i) for i in range(ny)]
        return xs, ys
    if monotonicity == "non_monotonic":
        xs = [-122.4, -122.2, -122.3, -122.1, -122.0, -121.9, -121.8, -121.7][:nx]
        ys = [37.9 - 0.02 * i for i in range(ny)]
        return xs, ys

    lon_0_360 = monotonicity.startswith("lon_0_360_")
    rest = monotonicity[len("lon_0_360_") :] if lon_0_360 else monotonicity
    x_desc = rest.endswith("_desc_x") or rest == "desc_x"
    y_asc = rest.startswith("asc_y")

    if lon_0_360:
        xs = [170.0 + 5.0 * i for i in range(nx)]
    else:
        xs = [-122.4 + 0.05 * i for i in range(nx)]
    if x_desc:
        xs = list(reversed(xs))

    ys = [37.5 + 0.05 * i for i in range(ny)] if y_asc else [37.9 - 0.05 * i for i in range(ny)]
    return xs, ys


def _build_v3_shard_bytes(inner_chunks: list[bytes]) -> bytes:
    """Pack a minimal Zarr v3 `sharding_indexed` shard binary (payloads + end-of-shard uint64 index)."""
    body = bytearray()
    index = bytearray()
    for chunk in inner_chunks:
        off = len(body)
        body.extend(chunk)
        index.extend(struct.pack("<QQ", off, len(chunk)))
    return bytes(body) + bytes(index)


def _sanitize_zarr_variable(variable: str) -> str:
    """Sanitize a Zarr variable name so it can never escape the target fixture directory."""
    raw = str(variable or "").strip()
    # Reject path separators and traversal segments; keep only safe identifier characters.
    leaf = raw.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", leaf).lstrip(".")
    if not cleaned or cleaned in (".", "..") or ".." in cleaned:
        return "data"
    return cleaned[:64]


def write_minimal_zarr(
    out_dir: Path,
    sig: ZarrSignature,
    *,
    variable: str = "data",
) -> Path:
    """Write a self-contained 2-chunk Zarr v2 or v3 store preserving `sig` using only stdlib."""
    import gzip

    if out_dir.exists():
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_var = _sanitize_zarr_variable(variable)
    root_resolved = out_dir.resolve()
    var_resolved = (root_resolved / safe_var).resolve()
    if not var_resolved.is_relative_to(root_resolved) or var_resolved == root_resolved:
        raise ValueError(f"Unsafe Zarr variable path: {variable!r}")
    variable = safe_var

    dims = max(2, min(4, sig.dim_count))
    nx, ny = 8, 8
    xs, ys = _make_coord_values(sig.coord_monotonicity, nx=nx, ny=ny)
    has_time = dims >= 3 or sig.calendar != "none"

    if dims == 2:
        shape = [ny, nx]
        chunk_shape = [ny // 2, nx]  # 2 chunks along y
        dim_names = ["y", "x"]
    elif dims == 3:
        shape = [2, ny, nx]
        chunk_shape = [1, ny, nx]  # 2 chunks along time
        dim_names = ["time", "y", "x"]
    else:
        shape = [2, 1, ny, nx]
        chunk_shape = [1, 1, ny, nx]  # 2 chunks along time
        dim_names = ["time", "level", "y", "x"]

    fv = _fill_value_for_kind(sig.fill_value_kind, is_float=True)
    n_elems_per_chunk = 1
    for d in chunk_shape:
        n_elems_per_chunk *= d

    def encode_chunk(chunk_idx: int, use_gzip: bool = False, use_zlib: bool = False) -> bytes:
        vals = [float(chunk_idx * 100 + i) * 0.5 for i in range(n_elems_per_chunk)]
        raw = struct.pack("<" + "f" * n_elems_per_chunk, *vals)
        if use_gzip:
            return gzip.compress(raw)
        if use_zlib:
            return zlib.compress(raw)
        return raw

    if sig.zarr_format == 3:
        codecs: list[dict[str, Any]] = []
        inner_codecs: list[dict[str, Any]] = []
        if sig.chunk_order == "F":
            inner_codecs.append({"name": "transpose", "configuration": {"order": list(reversed(range(dims)))}})
        elif sig.chunk_order == "transposed" and dims >= 2:
            order = [1, 0] + list(range(2, dims))
            inner_codecs.append({"name": "transpose", "configuration": {"order": order}})
        inner_codecs.append({"name": "bytes", "configuration": {"endian": "little"}})
        use_gzip = any(c in ("gzip", "zstd", "zlib") or c.startswith("blosc") for c in sig.codec_pipeline)
        if use_gzip:
            inner_codecs.append({"name": "gzip", "configuration": {"level": 5}})

        is_sharded = sig.sharding.startswith("sharded")
        if is_sharded:
            # 1 shard holding 2 inner chunks
            shard_shape = list(shape)
            codecs = [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": chunk_shape,
                        "codecs": inner_codecs,
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_location": "end",
                    },
                }
            ]
            grid_chunk_shape = shard_shape
        else:
            codecs = inner_codecs
            grid_chunk_shape = chunk_shape

        root_meta = {"zarr_format": 3, "node_type": "group", "attributes": {"title": "shrunk_regression_fixture"}}
        (out_dir / "zarr.json").write_text(json.dumps(root_meta, indent=2), encoding="utf-8")

        var_dir = out_dir / variable
        var_dir.mkdir(parents=True, exist_ok=True)
        var_meta = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": grid_chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": fv,
            "codecs": codecs,
            "dimension_names": dim_names,
            "attributes": {"_ARRAY_DIMENSIONS": dim_names},
        }
        (var_dir / "zarr.json").write_text(json.dumps(var_meta, indent=2), encoding="utf-8")

        if is_sharded:
            c0 = encode_chunk(0, use_gzip=use_gzip)
            c1 = encode_chunk(1, use_gzip=use_gzip)
            shard_bytes = _build_v3_shard_bytes([c0, c1])
            shard_path = var_dir / "c" / Path(*(["0"] * dims))
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            shard_path.write_bytes(shard_bytes)
        else:
            for cidx in (0, 1):
                key_parts = [str(cidx)] + ["0"] * (dims - 1)
                cpath = var_dir / "c" / Path(*key_parts)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_bytes(encode_chunk(cidx, use_gzip=use_gzip))

        # Write 1D coordinate arrays (x, y, optional time)
        def write_v3_coord(cname: str, vals: list[float], attrs: dict[str, Any]) -> None:
            cdir = out_dir / cname
            (cdir / "c").mkdir(parents=True, exist_ok=True)
            cmeta = {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [len(vals)],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [len(vals)]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": [cname],
                "attributes": attrs,
            }
            (cdir / "zarr.json").write_text(json.dumps(cmeta, indent=2), encoding="utf-8")
            (cdir / "c" / "0").write_bytes(struct.pack("<" + "d" * len(vals), *vals))

        write_v3_coord("x", xs, {"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"})
        write_v3_coord("y", ys, {"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"})
        if has_time:
            tattrs: dict[str, Any] = {"_ARRAY_DIMENSIONS": ["time"], "units": "days since 2000-01-01"}
            if sig.calendar != "none":
                tattrs["calendar"] = sig.calendar
            write_v3_coord("time", [0.0, 31.0], tattrs)
        return out_dir

    # Zarr v2
    use_zlib = any(c != "none" for c in sig.codec_pipeline)
    compressor = {"id": "zlib", "level": 5} if use_zlib else None
    order = "F" if sig.chunk_order == "F" else "C"

    zgroup = {"zarr_format": 2}
    root_attrs = {"title": "shrunk_regression_fixture"}
    (out_dir / ".zgroup").write_text(json.dumps(zgroup, indent=2), encoding="utf-8")
    (out_dir / ".zattrs").write_text(json.dumps(root_attrs, indent=2), encoding="utf-8")

    consolidated: dict[str, Any] = {".zgroup": zgroup, ".zattrs": root_attrs}

    var_dir = out_dir / variable
    var_dir.mkdir(parents=True, exist_ok=True)
    var_zarray = {
        "zarr_format": 2,
        "shape": shape,
        "chunks": chunk_shape,
        "dtype": "<f4",
        "compressor": compressor,
        "fill_value": fv,
        "order": order,
        "filters": None,
    }
    var_zattrs = {"_ARRAY_DIMENSIONS": dim_names}
    (var_dir / ".zarray").write_text(json.dumps(var_zarray, indent=2), encoding="utf-8")
    (var_dir / ".zattrs").write_text(json.dumps(var_zattrs, indent=2), encoding="utf-8")
    consolidated[f"{variable}/.zarray"] = var_zarray
    consolidated[f"{variable}/.zattrs"] = var_zattrs

    for cidx in (0, 1):
        key = ".".join([str(cidx)] + ["0"] * (dims - 1))
        (var_dir / key).write_bytes(encode_chunk(cidx, use_zlib=use_zlib))

    def write_v2_coord(cname: str, vals: list[float], attrs: dict[str, Any]) -> None:
        cdir = out_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        za = {
            "zarr_format": 2,
            "shape": [len(vals)],
            "chunks": [len(vals)],
            "dtype": "<f8",
            "compressor": None,
            "fill_value": "NaN",
            "order": "C",
            "filters": None,
        }
        (cdir / ".zarray").write_text(json.dumps(za, indent=2), encoding="utf-8")
        (cdir / ".zattrs").write_text(json.dumps(attrs, indent=2), encoding="utf-8")
        (cdir / "0").write_bytes(struct.pack("<" + "d" * len(vals), *vals))
        consolidated[f"{cname}/.zarray"] = za
        consolidated[f"{cname}/.zattrs"] = attrs

    write_v2_coord("x", xs, {"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"})
    write_v2_coord("y", ys, {"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"})
    if has_time:
        tattrs = {"_ARRAY_DIMENSIONS": ["time"], "units": "days since 2000-01-01"}
        if sig.calendar != "none":
            tattrs["calendar"] = sig.calendar
        write_v2_coord("time", [0.0, 31.0], tattrs)

    (out_dir / ".zmetadata").write_text(
        json.dumps({"zarr_consolidated_format": 1, "metadata": consolidated}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug[:48] or "fixture"


def shrink_failing_candidate(
    candidate: CorpusCandidate,
    *,
    failure_reason: str,
    endpoint: str,
    out_dir: str | Path,
    tiff_size: int = 64,
) -> tuple[Path, Path]:
    """Synthesize a minimal self-contained local regression fixture and metadata JSON for a failing dataset."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{candidate.kind}_{_safe_slug(candidate.name)}_{candidate.signature.fingerprint_hash()[:8]}"

    if candidate.kind == "tiff":
        assert isinstance(candidate.signature, TiffSignature)
        fixture_path = target_dir / f"{stem}.tif"
        fixture_path, actual_comp = write_minimal_geotiff(
            fixture_path,
            candidate.signature,
            size=tiff_size,
            orig_epsg=candidate.metadata.get("epsg"),
            nodata=candidate.metadata.get("nodata"),
        )
        shrunk_sig, _ = fingerprint_tiff(fixture_path)
        extra_meta = {
            "requested_compression": candidate.signature.compression,
            "actual_compression": actual_comp,
            "dimensions": [tiff_size, tiff_size],
        }
    else:
        assert isinstance(candidate.signature, ZarrSignature)
        fixture_path = target_dir / f"{stem}.zarr"
        var_name = str(candidate.metadata.get("variable") or "data")
        write_minimal_zarr(fixture_path, candidate.signature, variable=var_name)
        shrunk_sig, _ = fingerprint_zarr(fixture_path)
        extra_meta = {
            "chunks": 2,
            "variable": var_name,
        }

    orig_dims = candidate.signature.dimension_values()
    shrunk_dims = shrunk_sig.dimension_values()
    preserved = sorted(k for k, v in orig_dims.items() if shrunk_dims.get(k) == v)
    approximated = {
        k: {"original": v, "shrunk": shrunk_dims.get(k)}
        for k, v in orig_dims.items()
        if shrunk_dims.get(k) != v
    }

    meta_path = target_dir / f"{stem}.regression.json"
    regression_doc = {
        "source_url": candidate.url,
        "source": candidate.source,
        "candidate_name": candidate.name,
        "kind": candidate.kind,
        "endpoint": endpoint,
        "failure_reason": failure_reason,
        "fixture_path": str(fixture_path.name),
        "original_signature": candidate.signature.as_dict(),
        "shrunk_signature": shrunk_sig.as_dict(),
        "preserved_dimensions": preserved,
        "approximated_dimensions": approximated,
        **extra_meta,
    }
    meta_path.write_text(json.dumps(regression_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return fixture_path, meta_path


# ---------------------------------------------------------------------------
# Differential oracle runner
# ---------------------------------------------------------------------------

HttpFn = Callable[[str], tuple[int, bytes, dict[str, str]]]


def _default_http_get(url: str, timeout: float = 30.0) -> tuple[int, bytes, dict[str, str]]:
    return olib.http_request(url, timeout=timeout)


def _compute_tile_xyz(bounds: Sequence[float] | None) -> tuple[int, int, int]:
    """Choose a valid WebMercatorQuad `(z, x, y)` tile near the center of `bounds`."""
    if not bounds or len(bounds) != 4:
        return 6, 10, 24
    w, s, e, n = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (w, s, e, n)):
        return 6, 10, 24
    lon = max(-179.9, min(179.9, (w + e) * 0.5))
    lat = max(-85.0, min(85.0, (s + n) * 0.5))
    span = max(abs(e - w), abs(n - s), 1e-4)
    z = max(1, min(14, int(round(math.log2(360.0 / span)))))
    x, y = olib.lonlat_to_tile(lon, lat, z)
    return z, x, y


def _local_rasterio_bounds_wgs84(url: str) -> list[float] | None:
    try:
        import rasterio
        from rasterio.warp import transform_bounds

        with rasterio.open(url) as ds:
            if ds.crs is None:
                return None
            return list(transform_bounds(ds.crs, "EPSG:4326", *ds.bounds))
    except Exception:
        return None


def _validate_bounds_payload(body: bytes) -> tuple[list[float] | None, str | None]:
    """Validate `/bounds` JSON payload: must have a 4-element finite `[w, s, e, n]` list."""
    try:
        doc = json.loads(body.decode("utf-8"))
    except Exception as exc:
        return None, f"invalid bounds JSON: {exc}"
    if not isinstance(doc, dict) or "bounds" not in doc:
        return None, "missing 'bounds' key in bounds response"
    b = doc["bounds"]
    if not isinstance(b, list) or len(b) != 4:
        return None, f"expected 4-element bounds list, got {b!r}"
    vals: list[float] = []
    for v in b:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None, f"non-finite bounds element: {b!r}"
        vals.append(float(v))
    if vals[0] > vals[2] or vals[1] > vals[3]:
        return None, f"inverted bounds: {vals!r}"
    return vals, None


def _validate_stats_payload(body: bytes) -> tuple[dict[str, Any] | None, str | None]:
    """Validate `/statistics` JSON payload: non-empty dict of band summaries with finite numeric stats."""
    try:
        doc = json.loads(body.decode("utf-8"))
    except Exception as exc:
        return None, f"invalid statistics JSON: {exc}"
    if not isinstance(doc, dict) or not doc:
        return None, "empty or non-object statistics response"
    valid_bands = 0
    for band, stats in doc.items():
        if not isinstance(stats, dict):
            continue
        if any(
            k in stats and not isinstance(stats[k], bool) and isinstance(stats[k], (int, float)) and math.isfinite(float(stats[k]))
            for k in ("min", "max", "mean", "count", "valid_percent")
        ):
            valid_bands += 1
    if valid_bands == 0:
        return None, f"statistics response contains no valid band metrics: keys={sorted(doc.keys())!r}"
    return doc, None


def _validate_png_payload(body: bytes) -> tuple[bool, str]:
    """Validate that `body` is a structurally valid PNG (signature, IHDR with positive dims, IEND; or PIL decode)."""
    if len(body) < 33 or body[:8] != b"\x89PNG\r\n\x1a\n":
        return False, f"not a valid PNG signature (len={len(body)}, head={body[:8]!r})"
    if body[12:16] != b"IHDR":
        return False, f"PNG missing IHDR chunk (got {body[12:16]!r})"
    w, h = struct.unpack(">II", body[16:24])
    if w == 0 or h == 0 or w > 16384 or h > 16384:
        return False, f"PNG has invalid dimensions {w}x{h}"
    if b"IEND" not in body[-16:]:
        return False, "PNG missing IEND trailer"
    try:
        from PIL import Image
        import io as _io

        im = Image.open(_io.BytesIO(body))
        im.load()
    except ImportError:
        pass
    except Exception as exc:
        return False, f"PIL failed to decode PNG: {exc}"
    return True, f"valid PNG ({w}x{h})"


def _rewrite_endpoint_url(endpoint: str, local_path: Path) -> str:
    """Replace the `url=` query parameter in `endpoint` with `local_path` (stripping gpu/cpu_vs_gpu prefix)."""
    ep = endpoint
    for pfx in ("cpu_vs_gpu:", "gpu:"):
        if ep.startswith(pfx):
            ep = ep[len(pfx) :]
    parsed = urllib.parse.urlsplit(ep)
    q = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    new_q = [(k, str(local_path.resolve()) if k == "url" else v) for k, v in q]
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(new_q), ""))


def run_differential_checks(
    ranked: Sequence[RankedCandidate],
    *,
    cogzilla_url: str,
    reference_url: str | None = None,
    gpu_url: str | None = None,
    shrink_dir: str | Path | None = None,
    http_get: HttpFn | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run strict differential oracle checks on selected candidates and shrink any failures."""
    base = cogzilla_url.rstrip("/")
    ref_base = reference_url.rstrip("/") if reference_url else None
    gpu_base = gpu_url.rstrip("/") if gpu_url else None
    fetcher: HttpFn = http_get if http_get is not None else (lambda u: _default_http_get(u, timeout=timeout))

    results: list[CheckResult] = []
    shrunk_records: list[dict[str, Any]] = []
    shrunk_hashes: set[str] = set()

    def _replay_shrunk(fpath: Path, mpath: Path, res: CheckResult) -> bool:
        """Replay the failing check against the shrunk local fixture and update regression metadata."""
        replay_ep = _rewrite_endpoint_url(res.endpoint, fpath)
        replay_url = f"{base}{replay_ep}"
        reproduced = False
        replay_status: int | None = None
        replay_note = ""
        try:
            rst, rbody, rhdrs = fetcher(replay_url)
            replay_status = rst
            if res.status == "error_5xx":
                reproduced = rst >= 500
                replay_note = f"HTTP {rst}"
            elif rst >= 500:
                reproduced = True
                replay_note = f"HTTP {rst}"
            elif rst == 200:
                if "/bounds" in replay_ep:
                    _, err = _validate_bounds_payload(rbody)
                    if err is not None:
                        reproduced = True
                        replay_note = err
                    elif ref_base is not None:
                        ref_st, ref_body, _ = fetcher(f"{ref_base}{replay_ep}")
                        if ref_st == 200:
                            ok, note = olib.compare_json(rbody, ref_body, rel_tol=1e-3, abs_tol=1e-3)
                            reproduced = not ok
                            replay_note = note
                elif "/statistics" in replay_ep:
                    _, err = _validate_stats_payload(rbody)
                    if err is not None:
                        reproduced = True
                        replay_note = err
                    elif ref_base is not None:
                        ref_st, ref_body, _ = fetcher(f"{ref_base}{replay_ep}")
                        if ref_st == 200:
                            diff = olib.stats_diff(json.loads(rbody), json.loads(ref_body))
                            reproduced = diff is not None
                            replay_note = diff or "stats matched on replay"
                elif "/tiles/" in replay_ep:
                    ct = rhdrs.get("content-type", rhdrs.get("Content-Type", "image/png"))
                    if res.endpoint.startswith("cpu_vs_gpu:") and gpu_base is not None:
                        gst, gbody, _ = fetcher(f"{gpu_base}{replay_ep}")
                        if gst == 200:
                            ok, note = olib.compare_response(ct, rbody, gbody)
                            reproduced = not ok
                            replay_note = note
                    elif ref_base is not None:
                        ref_st, ref_body, _ = fetcher(f"{ref_base}{replay_ep}")
                        if ref_st == 200:
                            ok, note = olib.compare_response(ct, rbody, ref_body)
                            reproduced = not ok
                            replay_note = note
        except Exception as exc:
            replay_note = f"replay error: {exc}"

        try:
            doc = json.loads(mpath.read_text(encoding="utf-8"))
            doc["reproduced"] = reproduced
            doc["verification"] = "verified" if reproduced else "synthetic_only"
            doc["reproduction_url"] = replay_url
            doc["reproduction_status"] = replay_status
            doc["reproduction_note"] = replay_note
            mpath.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except Exception:
            pass
        return reproduced

    def record_and_maybe_shrink(cand: CorpusCandidate, res: CheckResult) -> None:
        if res.status in ("divergence", "error_5xx") and shrink_dir is not None:
            key = f"{cand.kind}:{cand.signature.fingerprint_hash()}"
            if key not in shrunk_hashes:
                shrunk_hashes.add(key)
                try:
                    fpath, mpath = shrink_failing_candidate(
                        cand,
                        failure_reason=res.detail,
                        endpoint=res.endpoint,
                        out_dir=shrink_dir,
                    )
                    reproduced = _replay_shrunk(fpath, mpath, res)
                    res.shrunk_fixture = str(fpath)
                    res.regression_meta = str(mpath)
                    shrunk_records.append(
                        {
                            "candidate": cand.name,
                            "signature_hash": cand.signature.fingerprint_hash(),
                            "fixture": str(fpath),
                            "metadata": str(mpath),
                            "reproduced": reproduced,
                            "verification": "verified" if reproduced else "synthetic_only",
                        }
                    )
                except Exception as exc:
                    res.detail = f"{res.detail} [shrink_error: {exc}]"
        results.append(res)

    for item in ranked:
        cand = item.candidate
        sig_hash = cand.signature.fingerprint_hash()
        q_url = urllib.parse.quote(cand.url, safe="")
        prefix = "/zarr" if cand.kind == "zarr" else "/cog"
        var_q = ""
        if cand.kind == "zarr" and cand.metadata.get("variable"):
            var_q = f"&variable={urllib.parse.quote(str(cand.metadata['variable']), safe='')}"

        # 1. Bounds check
        bounds_ep = f"{prefix}/bounds?url={q_url}{var_q}"
        st, body, _ = fetcher(f"{base}{bounds_ep}")
        bounds: list[float] | None = None
        if st >= 500:
            record_and_maybe_shrink(
                cand,
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=bounds_ep,
                    status="error_5xx",
                    http_status=st,
                    detail=f"HTTP {st}: {body[:200].decode('utf-8', errors='replace')}",
                ),
            )
            continue
        elif st != 200:
            results.append(
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=bounds_ep,
                    status="skipped",
                    http_status=st,
                    detail=f"HTTP {st}: {body[:160].decode('utf-8', errors='replace')}",
                )
            )
            continue
        else:
            bounds, bounds_err = _validate_bounds_payload(body)
            if bounds_err is not None or bounds is None:
                record_and_maybe_shrink(
                    cand,
                    CheckResult(
                        candidate_url=cand.url,
                        candidate_name=cand.name,
                        kind=cand.kind,
                        signature_hash=sig_hash,
                        endpoint=bounds_ep,
                        status="divergence",
                        http_status=st,
                        detail=bounds_err or "invalid bounds",
                    ),
                )
                continue

            # Independent comparison required for PASS; otherwise record UNVERIFIED.
            bounds_status = "unverified"
            bounds_note = "bounds schema valid (no independent oracle configured)"
            if ref_base is not None:
                rst, rbody, _ = fetcher(f"{ref_base}{bounds_ep}")
                if rst == 200:
                    ok, bounds_note = olib.compare_json(body, rbody, rel_tol=1e-3, abs_tol=1e-3)
                    bounds_status = "pass" if ok else "divergence"
                else:
                    bounds_note = f"bounds schema valid (reference returned HTTP {rst})"
            elif cand.kind == "tiff":
                rio_bounds = _local_rasterio_bounds_wgs84(cand.url)
                if rio_bounds is not None:
                    err = max(abs(float(a) - float(b)) for a, b in zip(bounds, rio_bounds))
                    if err > 0.05:
                        bounds_status = "divergence"
                        bounds_note = f"bounds diverged from rasterio/pyproj: cw={bounds} vs rio={rio_bounds}"
                    else:
                        bounds_status = "pass"
                        bounds_note = f"bounds matched rasterio/pyproj (max_err={err:.5f})"

            record_and_maybe_shrink(
                cand,
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=bounds_ep,
                    status=bounds_status,
                    http_status=st,
                    detail=bounds_note,
                ),
            )

        # 2. Statistics differential check
        stats_ep = f"{prefix}/statistics?url={q_url}{var_q}"
        sst, sbody, _ = fetcher(f"{base}{stats_ep}")
        if sst >= 500:
            record_and_maybe_shrink(
                cand,
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=stats_ep,
                    status="error_5xx",
                    http_status=sst,
                    detail=f"HTTP {sst}: {sbody[:200].decode('utf-8', errors='replace')}",
                ),
            )
        elif sst != 200:
            results.append(
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=stats_ep,
                    status="skipped",
                    http_status=sst,
                    detail=f"HTTP {sst}: {sbody[:160].decode('utf-8', errors='replace')}",
                )
            )
        else:
            sdoc, serr = _validate_stats_payload(sbody)
            if serr is not None or sdoc is None:
                record_and_maybe_shrink(
                    cand,
                    CheckResult(
                        candidate_url=cand.url,
                        candidate_name=cand.name,
                        kind=cand.kind,
                        signature_hash=sig_hash,
                        endpoint=stats_ep,
                        status="divergence",
                        http_status=sst,
                        detail=serr or "invalid statistics payload",
                    ),
                )
            elif ref_base is not None:
                rst, rbody, _ = fetcher(f"{ref_base}{stats_ep}")
                if rst == 200:
                    try:
                        diff = olib.stats_diff(sdoc, json.loads(rbody))
                    except Exception as exc:
                        diff = f"invalid reference stats JSON: {exc}"
                    record_and_maybe_shrink(
                        cand,
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=stats_ep,
                            status="pass" if diff is None else "divergence",
                            http_status=sst,
                            detail=diff or "stats parity OK",
                        ),
                    )
                else:
                    results.append(
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=stats_ep,
                            status="unverified",
                            http_status=sst,
                            detail=f"stats schema valid (reference returned HTTP {rst})",
                        )
                    )
            else:
                results.append(
                    CheckResult(
                        candidate_url=cand.url,
                        candidate_name=cand.name,
                        kind=cand.kind,
                        signature_hash=sig_hash,
                        endpoint=stats_ep,
                        status="unverified",
                        http_status=sst,
                        detail="stats schema valid (no independent oracle configured)",
                    )
                )

        # 3. Tile differential check (vs reference_url and/or CPU vs GPU)
        z, x, y = _compute_tile_xyz(bounds)
        tile_ep = f"{prefix}/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={q_url}{var_q}"
        tst, tbody, thdrs = fetcher(f"{base}{tile_ep}")
        ct = thdrs.get("content-type", thdrs.get("Content-Type", "image/png"))
        if tst >= 500:
            record_and_maybe_shrink(
                cand,
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=tile_ep,
                    status="error_5xx",
                    http_status=tst,
                    detail=f"HTTP {tst}: {tbody[:200].decode('utf-8', errors='replace')}",
                ),
            )
        elif tst != 200:
            results.append(
                CheckResult(
                    candidate_url=cand.url,
                    candidate_name=cand.name,
                    kind=cand.kind,
                    signature_hash=sig_hash,
                    endpoint=tile_ep,
                    status="skipped",
                    http_status=tst,
                    detail=f"HTTP {tst}: {tbody[:160].decode('utf-8', errors='replace')}",
                )
            )
        else:
            is_png_ct = "png" in ct.lower()
            if is_png_ct:
                png_ok, png_note = _validate_png_payload(tbody)
                if not png_ok:
                    record_and_maybe_shrink(
                        cand,
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=tile_ep,
                            status="divergence",
                            http_status=tst,
                            detail=png_note,
                        ),
                    )
                    continue
            else:
                png_note = f"tile payload ({len(tbody)} B, ct={ct})"

            if ref_base is not None:
                rtst, rtbody, _ = fetcher(f"{ref_base}{tile_ep}")
                if rtst == 200:
                    ok, note = olib.compare_response(ct, tbody, rtbody)
                    record_and_maybe_shrink(
                        cand,
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=tile_ep,
                            status="pass" if ok else "divergence",
                            http_status=tst,
                            detail=note,
                        ),
                    )
                else:
                    results.append(
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=tile_ep,
                            status="unverified",
                            http_status=tst,
                            detail=f"{png_note} (reference returned HTTP {rtst})",
                        )
                    )
            elif gpu_base is None:
                results.append(
                    CheckResult(
                        candidate_url=cand.url,
                        candidate_name=cand.name,
                        kind=cand.kind,
                        signature_hash=sig_hash,
                        endpoint=tile_ep,
                        status="unverified",
                        http_status=tst,
                        detail=f"{png_note} (no independent oracle configured)",
                    )
                )

            # Optional CPU vs GPU parity check
            if gpu_base is not None:
                gst, gbody, _ = fetcher(f"{gpu_base}{tile_ep}")
                if gst >= 500:
                    record_and_maybe_shrink(
                        cand,
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=f"gpu:{tile_ep}",
                            status="error_5xx",
                            http_status=gst,
                            detail=f"GPU HTTP {gst}: {gbody[:200].decode('utf-8', errors='replace')}",
                        ),
                    )
                elif gst == 200:
                    ok, note = olib.compare_response(ct, tbody, gbody)
                    record_and_maybe_shrink(
                        cand,
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=f"cpu_vs_gpu:{tile_ep}",
                            status="pass" if ok else "divergence",
                            http_status=gst,
                            detail=f"CPU vs GPU: {note}",
                        ),
                    )
                else:
                    results.append(
                        CheckResult(
                            candidate_url=cand.url,
                            candidate_name=cand.name,
                            kind=cand.kind,
                            signature_hash=sig_hash,
                            endpoint=f"cpu_vs_gpu:{tile_ep}",
                            status="unverified",
                            http_status=gst,
                            detail=f"GPU returned HTTP {gst}",
                        )
                    )

    return build_report(ranked, results, shrunk_records)


def build_report(
    ranked: Sequence[RankedCandidate],
    results: Sequence[CheckResult],
    shrunk_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Assemble a structured JSON report of signature coverage, oracle verdicts, and shrunk fixtures."""
    unique_tiff: set[str] = set()
    unique_zarr: set[str] = set()
    dim_coverage: dict[str, set[str]] = {}
    for item in ranked:
        sig = item.candidate.signature
        if item.candidate.kind == "tiff":
            unique_tiff.add(sig.fingerprint_hash())
        else:
            unique_zarr.add(sig.fingerprint_hash())
        for dk, dv in sig.dimension_values().items():
            dim_coverage.setdefault(dk, set()).add(dv)

    passes = [r for r in results if r.status == "pass"]
    divergences = [r for r in results if r.status == "divergence"]
    errors_5xx = [r for r in results if r.status == "error_5xx"]
    skipped = [r for r in results if r.status == "skipped"]
    unverified = [r for r in results if r.status == "unverified"]

    return {
        "schema_version": 1,
        "generated_at_unix": int(time.time()),
        "summary": {
            "selected_candidates": len(ranked),
            "unique_tiff_signatures": len(unique_tiff),
            "unique_zarr_signatures": len(unique_zarr),
            "total_checks": len(results),
            "passes": len(passes),
            "divergences": len(divergences),
            "errors_5xx": len(errors_5xx),
            "skipped": len(skipped),
            "unverified": len(unverified),
            "shrunk_fixtures": len(shrunk_records),
        },
        "dimension_coverage": {k: sorted(v) for k, v in sorted(dim_coverage.items())},
        "selected": [item.as_dict() for item in ranked],
        "results": [r.as_dict() for r in results],
        "shrunk_fixtures": list(shrunk_records),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-dir", action="append", default=[], help="Local directory to scan for COGs/Zarrs")
    p.add_argument("--manifest", action="append", default=[], help="JSON or line-delimited manifest of URLs/paths")
    p.add_argument("--discover-public", action="store_true", help="Sample curated public STAC catalogs")
    p.add_argument("--stac-url", action="append", default=[], help="Additional STAC items URL to sample")
    p.add_argument("--max-select", type=int, default=25, help="Maximum novelty-ranked datasets to select")
    p.add_argument("--cogzilla-url", default="", help="Running cogzilla-server base URL (e.g. http://127.0.0.1:8080)")
    p.add_argument("--reference-url", default="", help="Optional reference oracle URL (e.g. TiTiler)")
    p.add_argument("--check-cpu-vs-gpu", action="store_true", help="Compare CPU and GPU Cogzilla endpoints")
    p.add_argument("--gpu-url", default="", help="Cogzilla GPU server base URL when --check-cpu-vs-gpu is set")
    p.add_argument("--shrink-dir", default="benches/results/corpus_shrunk", help="Output directory for shrunk fixtures")
    p.add_argument("--json-out", default="", help="Path to write structured JSON report")
    p.add_argument("--allow-empty", action="store_true", help="Allow 0 executed checks in oracle mode without failing")
    p.add_argument("--timeout", type=float, default=20.0, help="HTTP request timeout in seconds")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    candidates: list[CorpusCandidate] = []

    for d in args.local_dir:
        candidates.extend(discover_local_dir(d))
    for m in args.manifest:
        candidates.extend(discover_manifest(m, timeout=args.timeout))
    if args.discover_public:
        for cat in DEFAULT_PUBLIC_CATALOGS:
            candidates.extend(
                discover_stac_catalog(
                    cat["url"],
                    source_name=cat["name"],
                    asset_keys=cat.get("asset_keys"),
                    timeout=args.timeout,
                )
            )
    for stac_url in args.stac_url:
        candidates.extend(discover_stac_catalog(stac_url, source_name="stac-custom", timeout=args.timeout))

    ranked = rank_by_novelty(candidates, max_select=args.max_select)

    if args.cogzilla_url:
        gpu_url = args.gpu_url if args.check_cpu_vs_gpu and args.gpu_url else None
        report = run_differential_checks(
            ranked,
            cogzilla_url=args.cogzilla_url,
            reference_url=args.reference_url or None,
            gpu_url=gpu_url,
            shrink_dir=args.shrink_dir,
            timeout=args.timeout,
        )
    else:
        report = build_report(ranked, [], [])

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"Corpus fuzzer: discovered={len(candidates)} selected={s['selected_candidates']} "
        f"(tiff_sigs={s['unique_tiff_signatures']}, zarr_sigs={s['unique_zarr_signatures']}) "
        f"checks={s['total_checks']} pass={s['passes']} unverified={s['unverified']} "
        f"div={s['divergences']} 5xx={s['errors_5xx']} shrunk={s['shrunk_fixtures']}"
    )
    if args.cogzilla_url and s["total_checks"] == 0 and not args.allow_empty:
        print("Corpus fuzzer error: 0 checks executed in oracle mode (pass --allow-empty to override).", file=sys.stderr)
        return 1
    return 1 if (s["divergences"] > 0 or s["errors_5xx"] > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
