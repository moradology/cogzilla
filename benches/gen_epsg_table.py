#!/usr/bin/env python3
"""
Generate cogzilla's EPSG table and its PROJ reference points.

Walks every projected CRS in PROJ's EPSG database and keeps those cogzilla can
place exactly:

  * the projection method is one cogzilla implements (Transverse Mercator,
    Lambert Conformal Conic, Albers, polar stereographic, Lambert azimuthal
    equal-area, sinusoidal), with conventional east/north axes and the
    Greenwich prime meridian;
  * units are metres, feet or US survey feet;
  * the ellipsoid is WGS84 or GRS80 (a sphere is allowed for the two
    equal-area world projections, as PROJ and GDAL treat it); and
  * PROJ's own transformation from WGS84 differs from applying no datum shift
    by less than 2 m across the CRS's area of use.

Writes:
  crates/cogzilla-proj/src/epsg_table.rs                     core WGS84-equivalent table
  crates/cogzilla-proj/tests/data/epsg_reference.csv         core PROJ reference points
  crates/cogzilla-proj/src/epsg_extended_table.rs            extended Helmert-shifted table
  crates/cogzilla-proj/tests/data/extended_epsg_reference.csv  extended directional reference points

Attribution:
  Data is derived from the EPSG Geodetic Parameter Dataset, owned and
  maintained by the International Association of Oil & Gas Producers (IOGP)
  (https://epsg.org/), extracted via PROJ (MIT License, Copyright (c) 2000
  Frank Warmerdam and PROJ contributors). See NOTICE at the repository root.

Reproducible regeneration (using the pinned PROJ / EPSG wheel in benches/requirements-epsg.txt):

    uv venv --python 3.12 benches/.venv
    uv pip install --python benches/.venv/bin/python -r benches/requirements-epsg.txt
    benches/.venv/bin/python benches/gen_epsg_table.py

    # Extended table only (keeps existing core table):
    benches/.venv/bin/python benches/gen_epsg_table.py --extended-only --max-accuracy 2.0

See docs/architecture.md#regenerating-the-epsg-tables for how to intentionally
bump PROJ / EPSG versions.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sqlite3
import warnings
from collections import Counter
from pathlib import Path

import pyproj
from pyproj import CRS, Transformer
from pyproj.database import query_crs_info
from pyproj.enums import PJType
from pyproj.aoi import AreaOfInterest
from pyproj.exceptions import ProjError
from pyproj.transformer import TransformerGroup

warnings.filterwarnings("ignore")
pyproj.network.set_network_enabled(False)

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "crates/cogzilla-proj/src/epsg_table.rs"
REFERENCE = ROOT / "crates/cogzilla-proj/tests/data/epsg_reference.csv"

DATUM_TOLERANCE_M = 2.0
# Modern geocentric frames known to agree with WGS84 within ~2 m even when PROJ
# only offers a ballpark transformation to EPSG:4326 (for example, newer
# realizations without an explicit EPSG transform to WGS84, or zones outside a
# regional transformation's area of use). Any ballpark-only CRS whose datum is
# NOT matched here is rejected rather than treated as a zero-shift match.
WGS84_EQUIVALENT_BALLPARK_DATUMS = frozenset({
    "China 2000",
    "North American Datum 1983",
    "European Terrestrial Reference System 1989 ensemble",
    "Geocentric Datum of Australia 1994",
    "Geocentric Datum of Australia 2020",
    "World Geodetic System 1984 ensemble",
})
WGS84_EQUIVALENT_BALLPARK_PREFIXES = (
    "NAD83 (",
    "North American Datum of 1983 (",
    "ETRS89",
    "Nordic Geodetic Commission ETRF",
    "International Terrestrial Reference Frame ",
    "SIRGAS",
    "CR-SIRGAS",
)
_IGS_DATUM_RE = re.compile(r"^IG[Sb]\d\d$")


def is_wgs84_equivalent_ballpark_datum(crs: CRS) -> bool:
    d = crs.datum or crs.datum_ensemble
    if d is None:
        return False
    name = d.name or ""
    return (
        name in WGS84_EQUIVALENT_BALLPARK_DATUMS
        or name.startswith(WGS84_EQUIVALENT_BALLPARK_PREFIXES)
        or bool(_IGS_DATUM_RE.match(name))
    )
UNITS = {"m": (0, 1.0), "ft": (1, 0.3048), "us-ft": (2, 1200.0 / 3937.0)}
ALLOWED_KEYS = {
    "proj", "zone", "south", "lat_0", "lon_0", "lat_1", "lat_2", "lat_ts", "k", "k_0", "x_0", "y_0",
    "lonc", "alpha", "gamma", "no_uoff",
    "ellps", "datum", "a", "rf", "b", "R", "units", "no_defs", "type", "towgs84",
}
# Method ids shared with epsg_table.rs.
TM, LCC2, LCC1, AEA, PS_TS, PS_K, LAEA, SINU, CEA, EQEARTH, OMERC_A, OMERC_B = range(12)
METHOD_NAMES = [
    "Tm", "Lcc2sp", "Lcc1sp", "Albers", "PolarTs", "PolarK",
    "Laea", "Sinusoidal", "Cea", "EqualEarth", "OmercA", "OmercB",
]


def ellipsoid_ok(crs: CRS, allow_sphere: bool):
    ell = crs.ellipsoid
    a, rf = ell.semi_major_metre, ell.inverse_flattening or 0.0
    if abs(a - 6378137.0) < 0.5 and abs(rf - 298.25722) < 1e-3:
        return a, rf
    if allow_sphere and rf == 0.0 and 6.35e6 < a < 6.40e6:
        return a, 0.0
    return None


def sample_points(crs: CRS):
    aou = crs.area_of_use
    if aou is None:
        return []
    w, s, e, n = aou.west, aou.south, aou.east, aou.north
    if e < w:  # crosses the antimeridian
        e += 360.0
    pts = []
    for fx, fy in ((0.5, 0.5), (0.1, 0.15), (0.9, 0.85), (0.15, 0.9), (0.85, 0.1)):
        lon = w + fx * (e - w)
        lon = lon - 360.0 if lon > 180.0 else lon
        lat = max(-89.9, min(89.9, s + fy * (n - s)))
        pts.append((lon, lat))
    return pts


def classify(code: int):
    """Return (entry, reference rows) or a string reason for leaving the code out."""
    crs = CRS.from_epsg(code)
    d = crs.to_dict()
    extra = set(d) - ALLOWED_KEYS
    if extra:
        return f"proj4 keys {sorted(extra)}"
    if "towgs84" in d and any(float(v) != 0.0 for v in d["towgs84"]):
        return "non-zero towgs84"
    if crs.prime_meridian.longitude != 0.0:
        return "prime meridian"
    unit = UNITS.get(d.get("units", "m"))
    if unit is None:
        return f"units {d.get('units')}"
    unit_id, unit_m = unit
    proj = d.get("proj")
    ell = ellipsoid_ok(crs, allow_sphere=proj in ("laea", "sinu", "cea"))
    if ell is None:
        return "ellipsoid"
    a, rf = ell
    x0, y0 = d.get("x_0", 0.0) / unit_m, d.get("y_0", 0.0) / unit_m
    lat0, lon0 = d.get("lat_0", 0.0), d.get("lon_0", 0.0)
    k = d.get("k", d.get("k_0", 1.0))

    if proj == "utm":
        zone = int(d["zone"])
        method, p = TM, [0.0, zone * 6.0 - 183.0, 0.9996, 500000.0, 10_000_000.0 if "south" in d else 0.0]
    elif proj == "tmerc":
        method, p = TM, [lat0, lon0, k, x0, y0]
    elif proj == "lcc":
        lat1 = d.get("lat_1", lat0)
        lat2 = d.get("lat_2", lat1)
        if lat1 != lat2:
            if k != 1.0:
                return "lcc 2sp with scale factor"
            method, p = LCC2, [lat1, lat2, lat0, lon0, x0, y0]
        elif lat1 == lat0:
            method, p = LCC1, [lat0, lon0, k, x0, y0]
        elif k == 1.0:
            method, p = LCC2, [lat1, lat1, lat0, lon0, x0, y0]
        else:
            return "lcc 1sp with a separate origin and scale"
    elif proj == "aea":
        method, p = AEA, [d["lat_1"], d.get("lat_2", d["lat_1"]), lat0, lon0, x0, y0]
    elif proj == "stere":
        if abs(abs(lat0) - 90.0) > 1e-9:
            return "oblique stereographic"
        lat_ts = d.get("lat_ts")
        if lat_ts is not None and abs(abs(lat_ts) - 90.0) > 1e-9:
            if k != 1.0:
                return "polar stereographic with both lat_ts and k"
            if (lat_ts > 0) != (lat0 > 0):
                return "lat_ts in the opposite hemisphere"
            method, p = PS_TS, [lat_ts, lon0, x0, y0]
        else:
            method, p = PS_K, [1.0 if lat0 > 0 else -1.0, k, lon0, x0, y0]
    elif proj == "laea":
        method, p = LAEA, [lat0, lon0, x0, y0]
    elif proj == "sinu":
        method, p = SINU, [lon0, x0, y0]
    elif proj == "cea":
        lat_ts = d.get("lat_ts", 0.0)
        method, p = CEA, [lat_ts, lon0, x0, y0]
    elif proj == "eqearth":
        method, p = EQEARTH, [lon0, x0, y0]
    elif proj == "omerc":
        if "lonc" not in d or "alpha" not in d:
            return "omerc two-point"
        lonc = d["lonc"]
        alpha = d["alpha"]
        gamma = d.get("gamma", alpha)
        method = OMERC_A if "no_uoff" in d else OMERC_B
        p = [lat0, lonc, alpha, gamma, k, x0, y0]
    else:
        return f"method {proj}"

    pts = sample_points(crs)
    if not pts:
        return "no area of use"
    lons, lats = [q[0] for q in pts], [q[1] for q in pts]
    geo = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    try:
        wgs = Transformer.from_crs("EPSG:4326", crs, always_xy=True, allow_ballpark=False)
    except ProjError:
        # Authalic sphere equal-area projections (rf == 0.0, already gated by
        # ellipsoid_ok) intentionally project WGS84 lon/lat onto the sphere
        # with no datum shift, as PROJ and GDAL do. All other ballpark-only
        # CRSs must be on the explicit WGS84-equivalent datum allowlist.
        if rf != 0.0 and not is_wgs84_equivalent_ballpark_datum(crs):
            return "ballpark-only datum transform"
        wgs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    gx, gy = geo.transform(lons, lats)
    wx, wy = wgs.transform(lons, lats)
    rows = []
    for lon, lat, x1, y1, x2, y2 in zip(lons, lats, gx, gy, wx, wy):
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            continue
        if math.hypot(x1 - x2, y1 - y2) * unit_m > DATUM_TOLERANCE_M:
            return "datum differs from WGS84 by more than 2 m"
        rows.append((code, lon, lat, x1, y1))
    if len(rows) < 3:
        return "too few valid sample points"
    return (code, method, unit_id, a, rf, p + [0.0] * (7 - len(p))), rows


def wgs84_like_geographic():
    """Geographic 2D CRS codes and datum codes that agree with WGS84 within tolerance."""
    gcs, datums = set(), set()
    for info in query_crs_info(auth_name="EPSG", pj_types=PJType.GEOGRAPHIC_2D_CRS, allow_deprecated=True):
        code = int(info.code)
        if code > 65535:
            continue
        try:
            crs = CRS.from_epsg(code)
            if ellipsoid_ok(crs, False) is None or crs.prime_meridian.longitude != 0.0:
                continue
            if any("degree" not in (ax.unit_name or "") for ax in crs.axis_info):
                continue
            pts = sample_points(crs)
            if not pts:
                continue
            try:
                t = Transformer.from_crs("EPSG:4326", crs, always_xy=True, allow_ballpark=False)
            except ProjError:
                if not is_wgs84_equivalent_ballpark_datum(crs):
                    continue
                t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = t.transform([q[0] for q in pts], [q[1] for q in pts])
            worst = max(
                math.hypot((x - lon) * math.cos(math.radians(lat)), y - lat) * 111_320.0
                for (lon, lat), x, y in zip(pts, xs, ys)
            )
            if not worst < DATUM_TOLERANCE_M:
                continue
            gcs.add(code)
            ids = (crs.datum.to_json_dict().get("id") or {})
            if ids.get("authority") == "EPSG" and int(ids.get("code", 0)) <= 65535:
                datums.add(int(ids["code"]))
        except Exception:  # noqa: BLE001
            continue
    return sorted(gcs), sorted(datums)


def fmt(v: float) -> str:
    r = repr(float(v))
    return r if ("." in r or "e" in r or "inf" in r) else r + ".0"


OUT_EXT_TABLE = ROOT / 'crates/cogzilla-proj/src/epsg_extended_table.rs'
OUT_EXT_REFERENCE = ROOT / 'crates/cogzilla-proj/tests/data/extended_epsg_reference.csv'

def generate_core():
    entries, reference, skipped = [], [], Counter()
    infos = query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, allow_deprecated=True)
    seen = set()
    for info in infos:
        code = int(info.code)
        if code > 65535 or code in (3857, 3785) or code in seen:
            continue
        seen.add(code)
        try:
            res = classify(code)
        except Exception as e:  # noqa: BLE001
            res = f"error {type(e).__name__}"
        if isinstance(res, str):
            skipped[res.split(" [")[0] if res.startswith("proj4") else res] += 1
            continue
        entries.append(res[0])
        reference += res[1]
    entries.sort()
    gcs, datums = wgs84_like_geographic()

    ell_map: dict[tuple[str, str], int] = {}
    ell_list: list[tuple[str, str]] = []
    param_map: dict[str, int] = {}
    param_list: list[str] = []
    compact_entries = []
    for code, method, unit_id, a, rf, p in entries:
        ekey = (fmt(a), fmt(rf))
        if ekey not in ell_map:
            ell_map[ekey] = len(ell_list)
            ell_list.append(ekey)
        ei = ell_map[ekey]
        assert ei < 4, f"CompactEpsgDef packs ellipsoid_idx into 2 bits, got {len(ell_list)}"
        p_idxs = []
        for v in p:
            vs = fmt(v)
            if vs not in param_map:
                param_map[vs] = len(param_list)
                param_list.append(vs)
            p_idxs.append(param_map[vs])
        compact_entries.append((code, method, unit_id, ei, p_idxs))
    assert len(param_list) <= 65535

    lines = [
        f"// Generated by benches/gen_epsg_table.py from PROJ {pyproj.proj_version_str}. Do not edit by hand.",
        "//",
        "// Attribution:",
        "//   This table incorporates data derived from the EPSG Geodetic Parameter",
        "//   Dataset, which is maintained by and is the property of the International",
        "//   Association of Oil & Gas Producers (IOGP) (https://epsg.org/).",
        "//   Extracted via PROJ (MIT License, Copyright (c) 2000 Frank Warmerdam and",
        "//   PROJ contributors). See NOTICE at the repository root.",
        "//",
        "// Every entry is checked against PROJ in tests/epsg_table.rs.",
        "",
        "use crate::epsg_def::{CompactEpsgDef, EpsgDef, Method::*};",
        "",
        "/// Deduplicated `(a, rf)` ellipsoids referenced by [`EPSG_TABLE`] (#1328).",
        "#[rustfmt::skip]",
        "pub static ELLIPSOIDS: &[(f64, f64)] = &[",
    ]
    for a_s, rf_s in ell_list:
        lines.append(f"    ({a_s}, {rf_s}),")
    lines += [
        "];",
        "",
        f"/// {len(param_list)} deduplicated projection parameters referenced by [`EPSG_TABLE`] (#1328).",
        "#[rustfmt::skip]",
        "pub static PARAM_POOL: &[f64] = &[",
    ]
    for i in range(0, len(param_list), 8):
        lines.append("    " + ", ".join(param_list[i : i + 8]) + ",")
    lines += [
        "];",
        "",
        f"/// {len(compact_entries)} projected EPSG codes, sorted by code (compact 18-byte entries).",
        "#[rustfmt::skip]",
        "pub static EPSG_TABLE: &[CompactEpsgDef] = &[",
    ]
    for code, method, unit_id, ei, p_idxs in compact_entries:
        ps = ", ".join(str(i) for i in p_idxs)
        lines.append(
            f"    CompactEpsgDef::new({code}, {METHOD_NAMES[method]}, {unit_id}, {ei}, [{ps}]),"
        )
    lines += [
        "];",
        "",
        "/// Expand a compact table entry into its full [`EpsgDef`].",
        "#[inline]",
        "pub fn expand_entry(entry: CompactEpsgDef) -> EpsgDef {",
        "    entry.expand(ELLIPSOIDS, PARAM_POOL)",
        "}",
        "",
    ]
    lines += [
        "/// Geographic CRS codes on a datum within 2 m of WGS84 (single source of truth in `cogzilla-raster`).",
        "pub use cogzilla_raster::WGS84_LIKE_GCS;",
        "",
    ]
    for name, doc, vals in (
        ("WGS84_LIKE_DATUM", "Geodetic datum codes within 2 m of WGS84.", datums),
    ):
        lines += [f"/// {doc}", "#[rustfmt::skip]", f"pub static {name}: &[u16] = &["]
        for i in range(0, len(vals), 12):
            lines.append("    " + ", ".join(str(v) for v in vals[i : i + 12]) + ",")
        lines += ["];", ""]
    TABLE.write_text("\n".join(lines))
    REFERENCE.write_text(
        "code,lon,lat,x,y\n" + "".join(f"{c},{lo!r},{la!r},{x!r},{y!r}\n" for c, lo, la, x, y in reference)
    )
    by_method = Counter(METHOD_NAMES[e[1]] for e in entries)
    print(f"{len(entries)} codes kept: {dict(by_method)}")
    print(f"{len(gcs)} geographic CRSs, {len(datums)} datums, {len(reference)} reference points")
    print("left out:")
    for reason, n in skipped.most_common(25):
        print(f"  {n:5d}  {reason}")
    return {e[0] for e in entries}, set(gcs)



def extract_datum_epsg(crs: CRS) -> int:
    for obj in (crs.datum, getattr(crs, "datum_ensemble", None)):
        if obj is None:
            continue
        try:
            oid = (obj.to_json_dict().get("id") or {})
            if oid.get("authority") == "EPSG":
                code = int(oid["code"])
                if 0 < code <= 65535:
                    return code
        except Exception:
            pass
    return 0

# Core special codes handled directly by `well_known_special_*_epsg` or fixed branches in crs.rs.
SPECIAL_PROJ_CODES = frozenset(
    {
        3857, 3785, 3395,
        27700, 28992, 2056, 21781, 5514, 5221, 5513, 2065, 3168, 29702,
        *range(26701, 26724),
    }
)
SPECIAL_GCS_CODES = frozenset({4326, 4277, 4289, 4149, 4150, 4267})


# ExtMethod variants shared with crates/cogzilla-proj/src/epsg_extended.rs
EXT_METHOD_NAMES = [
    "Tm", "Lcc2sp", "Lcc1sp", "Albers", "PolarTs", "PolarK",
    "Laea", "Sinusoidal", "Cea", "EqualEarth", "OmercA", "OmercB",
    "Merc1sp", "Merc2sp", "Eqc", "ObliqueStere", "Somerc",
]
(
    TM, LCC2, LCC1, AEA, PS_TS, PS_K, LAEA, SINU, CEA, EQEARTH,
    OMERC_A, OMERC_B, MERC1, MERC2, EQC, OBL_STERE, SOMERC,
) = range(len(EXT_METHOD_NAMES))

# Maximum Rust-vs-PROJ agreement error (metres) for a candidate to be admitted.
ORACLE_TOLERANCE_M = 0.01  # 1 cm
SHIFT_NONE = 0xFFFF


def load_helmert_table(con: sqlite3.Connection) -> dict[int, tuple]:
    """
    Load EPSG Helmert transformations targeting EPSG:4326 (or from EPSG:4326) into
    Position-Vector (local -> WGS84) `(dx_m, dy_m, dz_m, rx_arcsec, ry_arcsec, rz_arcsec, ds_ppm, accuracy_m, src_gcs)`.
    Supports EPSG methods:
      9603 (Geocentric translations, 3-param)
      9606 (Position Vector, 7-param)
      9607 (Coordinate Frame, 7-param -> negate rx, ry, rz)
      9636 (Molodensky-Badekas CF -> convert to PV and fold pivot P into T')
    """
    cur = con.cursor()
    cur.execute(
        """
        SELECT code, method_code, source_crs_auth_name, source_crs_code,
               target_crs_auth_name, target_crs_code, accuracy,
               tx, ty, tz, translation_uom_code,
               rx, ry, rz, rotation_uom_code,
               scale_difference, scale_difference_uom_code,
               px, py, pz, pivot_uom_code,
               rate_tx, rate_ty, rate_tz, rate_rx, rate_ry, rate_rz, rate_scale_difference
        FROM helmert_transformation_table
        WHERE auth_name = 'EPSG' AND deprecated = 0
          AND method_code IN (9603, 9606, 9607, 9636)
          AND (
              (source_crs_auth_name = 'EPSG' AND target_crs_auth_name = 'EPSG' AND target_crs_code = '4326')
          )
        """
    )
    ops: dict[int, tuple] = {}
    for row in cur.fetchall():
        (
            op_code, method_code, _sa, src_code, _ta, _tgt_code, acc,
            tx, ty, tz, t_uom, rx, ry, rz, r_uom, ds, ds_uom,
            px, py, pz, p_uom, rtx, rty, rtz, rrx, rry, rrz, rds,
        ) = row
        # Reject time-dependent rate transforms
        if any(v is not None and float(v) != 0.0 for v in (rtx, rty, rtz, rrx, rry, rrz, rds)):
            continue
        if acc is None or not math.isfinite(float(acc)):
            continue
        # Units: translation must be metres (9001), rotation arc-seconds (9104) or none, scale ppm (9202) or none
        if t_uom not in (9001, "9001"):
            continue
        dx, dy, dz = float(tx), float(ty), float(tz)
        if method_code == 9603:
            rx_as = ry_as = rz_as = ds_ppm = 0.0
        else:
            if r_uom not in (9104, "9104") or ds_uom not in (9202, "9202"):
                continue
            rx_as = float(rx or 0.0)
            ry_as = float(ry or 0.0)
            rz_as = float(rz or 0.0)
            ds_ppm = float(ds or 0.0)
            if method_code in (9607, 9636):
                # Coordinate Frame -> Position Vector: negate rotations
                rx_as, ry_as, rz_as = -rx_as, -ry_as, -rz_as
            if method_code == 9636:
                if p_uom not in (9001, "9001"):
                    continue
                # Fold ECEF pivot P into T' = T + (I - A) P
                # where A = (1 + ds * 1e-6) * (I + [r]_x) in Position Vector convention:
                # [r]_x * P = (-rz*Py + ry*Pz, rz*Px - rx*Pz, -ry*Px + rx*Py)
                p_x, p_y, p_z = float(px), float(py), float(pz)
                arcsec_to_rad = math.pi / (180.0 * 3600.0)
                rx_r, ry_r, rz_r = rx_as * arcsec_to_rad, ry_as * arcsec_to_rad, rz_as * arcsec_to_rad
                s = 1.0 + ds_ppm * 1e-6
                ax = s * (p_x - rz_r * p_y + ry_r * p_z)
                ay = s * (rz_r * p_x + p_y - rx_r * p_z)
                az = s * (-ry_r * p_x + rx_r * p_y + p_z)
                dx = dx + (p_x - ax)
                dy = dy + (p_y - ay)
                dz = dz + (p_z - az)
        ops[int(op_code)] = (
            dx, dy, dz, rx_as, ry_as, rz_as, ds_ppm, float(acc), int(src_code),
        )
    return ops


def ext_sample_points(crs: CRS) -> list[tuple[float, float]]:
    aou = crs.area_of_use
    if aou is None:
        return []
    w, s, e, n = aou.west, aou.south, aou.east, aou.north
    if e < w:
        e += 360.0
    pts = []
    for fx in (0.15, 0.5, 0.85):
        for fy in (0.15, 0.5, 0.85):
            lon = w + fx * (e - w)
            lon = lon - 360.0 if lon > 180.0 else lon
            lat = max(-89.9, min(89.9, s + fy * (n - s)))
            pts.append((lon, lat))
    return pts


def extract_epsg_op_code(t: Transformer) -> int | None:
    """Extract the single EPSG Transformation operation code from a pyproj Transformer."""
    try:
        j = t.to_json_dict()
        jtype = j.get("type")
        if jtype == "Transformation":
            oid = j.get("id") or {}
            if oid.get("authority") == "EPSG":
                return int(oid["code"])
        elif jtype == "ConcatenatedOperation":
            steps = [
                s for s in j.get("steps", [])
                if not (s.get("type") == "Conversion" and "axis order change" in (s.get("name") or ""))
            ]
            if len(steps) == 1 and steps[0].get("type") == "Transformation":
                oid = steps[0].get("id") or {}
                if oid.get("authority") == "EPSG":
                    return int(oid["code"])
    except Exception:
        pass
    return None


def select_helmert_for_gcs(
    geodetic_crs: CRS,
    aou,
    helmert_ops: dict[int, tuple],
    max_accuracy_m: float,
) -> tuple[int | None, tuple | None, str | None]:
    """
    Return `(op_code, helmert_tuple, skip_reason)`.
    `op_code == 0` with `helmert_tuple is None` means WGS84-equivalent identity (no shift).
    """
    aoi = AreaOfInterest(aou.west, aou.south, aou.east, aou.north) if aou else None
    try:
        tg = TransformerGroup(
            geodetic_crs, "EPSG:4326",
            always_xy=True, allow_ballpark=False, area_of_interest=aoi,
        )
    except Exception:
        return None, None, "no non-ballpark transform"

    if not tg.transformers:
        return None, None, "empty transformer group"

    # Reject if PROJ prefers an unavailable grid shift over our Helmert fallback.
    if tg.unavailable_operations:
        return None, None, "prefers unavailable grid shift"

    best = tg.transformers[0]
    defn = best.definition or ""
    if "hgridshift" in defn or "nadgrids" in defn:
        return None, None, "grid shift"

    # Identity / WGS84-equivalent?
    if defn.strip() in ("noop", "proj=noop") or (
        best.accuracy is not None and best.accuracy <= 2.0
        and "helmert" not in defn and "towgs84" not in defn
        and geodetic_crs.ellipsoid is not None
        and abs(geodetic_crs.ellipsoid.semi_major_metre - 6378137.0) < 0.5
        and abs((geodetic_crs.ellipsoid.inverse_flattening or 0.0) - 298.25722) < 1e-3
    ):
        return 0, None, None

    op_code = extract_epsg_op_code(best)
    if op_code is None or op_code not in helmert_ops:
        return None, None, "non-helmert or chained transform"

    # Reject regional Helmerts whose advertised area_of_use does not cover the CRS's full extent
    # (e.g. EPSG:4214 Beijing 1954 where Tarim vs Ordos differ by > 4 m across China).
    op_aou = best.area_of_use
    if aou is not None and op_aou is not None:
        op_w, op_e = op_aou.west, op_aou.east
        c_w, c_e = aou.west, aou.east
        if op_e < op_w:
            op_e += 360.0
        if c_e < c_w:
            c_e += 360.0
        if (
            op_w > c_w + 0.05
            or op_e < c_e - 0.05
            or op_aou.south > aou.south + 0.05
            or op_aou.north < aou.north - 0.05
        ):
            return None, None, "regional helmert does not cover full CRS area"

    h = helmert_ops[op_code]
    acc = h[7]
    if acc > max_accuracy_m:
        return None, None, f"published accuracy > {max_accuracy_m}m"

    # Reject if PROJ has a higher-or-equal-accuracy sub-regional operation inside the CRS's area
    # of use that disagrees with the single Helmert by more than `max_accuracy_m` (e.g. EPSG:4154
    # ED50(1977) where South Pars field op 15745 is rated 0.2 m and differs by 19.87 m from the
    # nationwide op 1514, which a coarse 3x3 grid can miss).
    if aou is not None:
        c_w, c_s, c_e, c_n = aou.west, aou.south, aou.east, aou.north
        if c_e < c_w:
            c_e += 360.0
        try:
            tg_all = TransformerGroup(
                geodetic_crs, "EPSG:4326", always_xy=True, allow_ballpark=False
            )
        except ProjError:
            tg_all = None
        if tg_all is not None:
            best_acc = best.accuracy if best.accuracy is not None else acc
            for other_op in tg_all.transformers[1:]:
                if other_op.accuracy is None or other_op.accuracy > best_acc:
                    continue
                o_aou = other_op.area_of_use
                if o_aou is None:
                    continue
                o_w, o_s, o_e, o_n = o_aou.west, o_aou.south, o_aou.east, o_aou.north
                if o_e < o_w:
                    o_e += 360.0
                iw, ie = max(c_w, o_w), min(c_e, o_e)
                is_, in_ = max(c_s, o_s), min(c_n, o_n)
                if ie <= iw or in_ <= is_:
                    continue
                mid_lon = 0.5 * (iw + ie)
                if mid_lon > 180.0:
                    mid_lon -= 360.0
                mid_lat = max(-89.9, min(89.9, 0.5 * (is_ + in_)))
                blon, blat = best.transform(mid_lon, mid_lat)
                olon, olat = other_op.transform(mid_lon, mid_lat)
                if math.isfinite(blon) and math.isfinite(olon):
                    bx, by, bz = _geod_to_ecef(blon, blat, 6378137.0, 298.257223563)
                    ox, oy, oz = _geod_to_ecef(olon, olat, 6378137.0, 298.257223563)
                    if math.sqrt((bx - ox) ** 2 + (by - oy) ** 2 + (bz - oz) ** 2) > max_accuracy_m:
                        return None, None, "regional sub-area override differs from single helmert"

    return op_code, h, None


def _geod_to_ecef(lon_deg: float, lat_deg: float, a: float, rf: float) -> tuple[float, float, float]:
    f = 0.0 if rf == 0.0 else 1.0 / rf
    e2 = f * (2.0 - f)
    lam, phi = math.radians(lon_deg), math.radians(lat_deg)
    sp, cp = math.sin(phi), math.cos(phi)
    n = a / math.sqrt(1.0 - e2 * sp * sp)
    return n * cp * math.cos(lam), n * cp * math.sin(lam), n * (1.0 - e2) * sp


def _ecef_to_geod(x: float, y: float, z: float, a: float, rf: float) -> tuple[float, float]:
    f = 0.0 if rf == 0.0 else 1.0 / rf
    e2 = f * (2.0 - f)
    p = math.hypot(x, y)
    lon = math.degrees(math.atan2(y, x))
    phi = math.atan2(z, p * (1.0 - e2))
    for _ in range(10):
        sp = math.sin(phi)
        n = a / math.sqrt(1.0 - e2 * sp * sp)
        phi_next = math.atan2(z + e2 * n * sp, p)
        if abs(phi_next - phi) < 1e-13:
            phi = phi_next
            break
        phi = phi_next
    return lon, math.degrees(phi)


def _rust_helmert_to_wgs84(
    lon_deg: float, lat_deg: float, a: float, rf: float, h: tuple,
) -> tuple[float, float]:
    dx, dy, dz, rx_as, ry_as, rz_as, ds_ppm, _acc, _src = h
    x, y, z = _geod_to_ecef(lon_deg, lat_deg, a, rf)
    s = 1.0 + ds_ppm * 1e-6
    arcsec = math.pi / (180.0 * 3600.0)
    rx, ry, rz = rx_as * arcsec, ry_as * arcsec, rz_as * arcsec
    wx = dx + s * (x - rz * y + ry * z)
    wy = dy + s * (rz * x + y - rx * z)
    wz = dz + s * (-ry * x + rx * y + z)
    return _ecef_to_geod(wx, wy, wz, 6378137.0, 298.257223563)


def _rust_helmert_from_wgs84(
    lon_deg: float, lat_deg: float, a: float, rf: float, h: tuple,
) -> tuple[float, float]:
    """Exact algebraic inverse matching `cogzilla_proj::HelmertTransform::wgs84_to_local`."""
    dx, dy, dz, rx_as, ry_as, rz_as, ds_ppm, _acc, _src = h
    wx, wy, wz = _geod_to_ecef(lon_deg, lat_deg, 6378137.0, 298.257223563)
    s = 1.0 + ds_ppm * 1e-6
    arcsec = math.pi / (180.0 * 3600.0)
    rx, ry, rz = rx_as * arcsec, ry_as * arcsec, rz_as * arcsec
    u0, u1, u2 = (wx - dx) / s, (wy - dy) / s, (wz - dz) / s
    # Algebraic inverse of (I + [r]_x): (I - [r]_x + r*r^T) / (1 + |r|^2)
    r2 = rx * rx + ry * ry + rz * rz
    denom = 1.0 + r2
    dot = rx * u0 + ry * u1 + rz * u2
    lx = (u0 + rz * u1 - ry * u2 + rx * dot) / denom
    ly = (-rz * u0 + u1 + rx * u2 + ry * dot) / denom
    lz = (ry * u0 - rx * u1 + u2 + rz * dot) / denom
    return _ecef_to_geod(lx, ly, lz, a, rf)


def verify_helmert_pipeline(
    a: float, rf: float, helmert: tuple | None,
    crs: CRS, pts: list[tuple[float, float]], unit_m: float, is_geographic: bool,
) -> tuple[list[tuple], str | None]:
    """
    Independently verify that our exact Rust-equivalent 7-parameter Position-Vector Helmert
    matches PROJ's `EPSG:4326 <-> CRS` (`allow_ballpark=False`, `only_best=True`) to < 1 cm
    in BOTH forward AND inverse directions at every sample point.
    """
    # Query PROJ WITHOUT pinning `area_of_interest` so PROJ dispatches to the true regional
    # operation at each individual sample point (automatically catching CRSs that require
    # location-dependent Helmert dispatch across their area of use).
    try:
        t_fwd = Transformer.from_crs(
            "EPSG:4326", crs, always_xy=True, allow_ballpark=False, only_best=True,
        )
        t_inv = Transformer.from_crs(
            crs, "EPSG:4326", always_xy=True, allow_ballpark=False, only_best=True,
        )
    except ProjError:
        return [], "oracle transformer failed"

    t_proj_fwd = None if is_geographic else Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    t_proj_inv = None if is_geographic else Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)

    rows = []
    for lon, lat in pts:
        try:
            rx_val, ry_val = t_fwd.transform(lon, lat, errcheck=True)
            inv_lon, inv_lat = t_inv.transform(rx_val, ry_val, errcheck=True)
        except Exception:
            continue
        if not all(map(math.isfinite, (rx_val, ry_val, inv_lon, inv_lat))):
            return [], "non-finite oracle transform"

        if helmert is not None:
            # Forward check: WGS84 -> Rust Helmert -> local projection
            slon, slat = _rust_helmert_from_wgs84(lon, lat, a, rf, helmert)
            if is_geographic:
                dlon = (slon - rx_val + 540.0) % 360.0 - 180.0
                fwd_err_m = math.hypot(dlon * math.cos(math.radians(ry_val)), slat - ry_val) * 111_320.0
                local_lon, local_lat = rx_val, ry_val
            else:
                sx, sy = t_proj_fwd.transform(slon, slat)
                fwd_err_m = math.hypot(sx - rx_val, sy - ry_val) * unit_m
                local_lon, local_lat = t_proj_inv.transform(rx_val, ry_val)
            # Inverse check: local -> Rust Helmert -> WGS84
            wlon, wlat = _rust_helmert_to_wgs84(local_lon, local_lat, a, rf, helmert)
            idlon = (wlon - inv_lon + 540.0) % 360.0 - 180.0
            inv_err_m = math.hypot(idlon * math.cos(math.radians(inv_lat)), wlat - inv_lat) * 111_320.0

            if not (math.isfinite(fwd_err_m) and math.isfinite(inv_err_m)):
                return [], "non-finite helmert check"
            if fwd_err_m > ORACLE_TOLERANCE_M or inv_err_m > ORACLE_TOLERANCE_M:
                return [], "helmert differs from PROJ oracle > 1cm"

        rows.append((lon, lat, rx_val, ry_val, inv_lon, inv_lat))

    if len(rows) < 3:
        return [], "too few valid sample points"
    return rows, None


def classify_projected(
    code: int, helmert_ops: dict[int, tuple], max_accuracy_m: float,
):
    crs = CRS.from_epsg(code)
    d = crs.to_dict()
    extra = set(d) - ALLOWED_KEYS
    if extra:
        return f"proj4 keys {sorted(extra)}"
    if crs.prime_meridian.longitude != 0.0:
        return "prime meridian"
    unit = UNITS.get(d.get("units", "m"))
    if unit is None:
        return f"units {d.get('units')}"
    unit_id, unit_m = unit

    ell = crs.ellipsoid
    if ell is None:
        return "no ellipsoid"
    a, rf = float(ell.semi_major_metre), float(ell.inverse_flattening or 0.0)
    if not (6.30e6 < a < 6.45e6) or (rf != 0.0 and not (290.0 < rf < 310.0)):
        return "unusual ellipsoid"

    proj = d.get("proj")
    x0, y0 = float(d.get("x_0", 0.0)) / unit_m, float(d.get("y_0", 0.0)) / unit_m
    lat0, lon0 = float(d.get("lat_0", 0.0)), float(d.get("lon_0", 0.0))
    k = float(d.get("k", d.get("k_0", 1.0)))

    if proj == "utm":
        zone = int(d["zone"])
        method, p = TM, [0.0, zone * 6.0 - 183.0, 0.9996, 500000.0, 10_000_000.0 if "south" in d else 0.0]
    elif proj == "tmerc":
        method, p = TM, [lat0, lon0, k, x0, y0]
    elif proj == "lcc":
        lat1 = float(d.get("lat_1", lat0))
        lat2 = float(d.get("lat_2", lat1))
        if lat1 != lat2:
            if k != 1.0:
                return "lcc 2sp with scale factor"
            method, p = LCC2, [lat1, lat2, lat0, lon0, x0, y0]
        elif lat1 == lat0:
            method, p = LCC1, [lat0, lon0, k, x0, y0]
        elif k == 1.0:
            method, p = LCC2, [lat1, lat1, lat0, lon0, x0, y0]
        else:
            return "lcc 1sp with separate origin and scale"
    elif proj == "aea":
        lat1 = float(d["lat_1"])
        method, p = AEA, [lat1, float(d.get("lat_2", lat1)), lat0, lon0, x0, y0]
    elif proj == "stere":
        if abs(abs(lat0) - 90.0) > 1e-9:
            return "oblique stereographic (non-sterea)"
        lat_ts = d.get("lat_ts")
        if lat_ts is not None and abs(abs(float(lat_ts)) - 90.0) > 1e-9:
            lat_ts = float(lat_ts)
            if k != 1.0 or (lat_ts > 0) != (lat0 > 0):
                return "polar stereographic mismatch"
            method, p = PS_TS, [lat_ts, lon0, x0, y0]
        else:
            method, p = PS_K, [1.0 if lat0 > 0 else -1.0, k, lon0, x0, y0]
    elif proj == "sterea":
        method, p = OBL_STERE, [lat0, lon0, k, x0, y0]
    elif proj == "laea":
        method, p = LAEA, [lat0, lon0, x0, y0]
    elif proj == "sinu":
        method, p = SINU, [lon0, x0, y0]
    elif proj == "cea":
        method, p = CEA, [float(d.get("lat_ts", 0.0)), lon0, x0, y0]
    elif proj == "eqearth":
        method, p = EQEARTH, [lon0, x0, y0]
    elif proj == "omerc":
        if "lonc" not in d or "alpha" not in d:
            return "omerc two-point"
        lonc, alpha = float(d["lonc"]), float(d["alpha"])
        gamma = float(d.get("gamma", alpha))
        method = OMERC_A if "no_uoff" in d else OMERC_B
        p = [lat0, lonc, alpha, gamma, k, x0, y0]
    elif proj == "merc":
        if "lat_ts" in d and abs(float(d["lat_ts"])) > 1e-12:
            if k != 1.0:
                return "merc 2sp with scale factor"
            method, p = MERC2, [float(d["lat_ts"]), lon0, x0, y0]
        else:
            method, p = MERC1, [lon0, k, x0, y0]
    elif proj == "eqc":
        method, p = EQC, [float(d.get("lat_ts", 0.0)), lat0, lon0, x0, y0]
    elif proj == "somerc":
        if abs(k - 1.0) > 1e-12:
            return "somerc with scale factor"
        method, p = SOMERC, [lat0, lon0, x0, y0]
    else:
        return f"method {proj}"

    pts = ext_sample_points(crs)
    if not pts:
        return "no area of use"

    op_code, helmert, skip = select_helmert_for_gcs(
        crs.geodetic_crs, crs.area_of_use, helmert_ops, max_accuracy_m,
    )
    if skip is not None:
        return skip

    rows, vskip = verify_helmert_pipeline(a, rf, helmert, crs, pts, unit_m, False)
    if vskip is not None:
        return vskip

    datum_epsg = extract_datum_epsg(crs)
    return (code, datum_epsg, method, unit_id, a, rf, op_code, helmert, p + [0.0] * (7 - len(p))), rows


def classify_geographic(
    code: int, helmert_ops: dict[int, tuple], max_accuracy_m: float,
):
    crs = CRS.from_epsg(code)
    if crs.prime_meridian.longitude != 0.0:
        return "prime meridian"
    if any("degree" not in (ax.unit_name or "") for ax in crs.axis_info):
        return "non-degree axis"
    ell = crs.ellipsoid
    if ell is None:
        return "no ellipsoid"
    a, rf = float(ell.semi_major_metre), float(ell.inverse_flattening or 0.0)
    if not (6.30e6 < a < 6.45e6) or not (290.0 < rf < 310.0):
        return "unusual ellipsoid"
    pts = ext_sample_points(crs)
    if not pts:
        return "no area of use"

    op_code, helmert, skip = select_helmert_for_gcs(crs, crs.area_of_use, helmert_ops, max_accuracy_m)
    if skip is not None:
        return skip
    if helmert is None:
        return "wgs84-equivalent (belongs in core)"

    rows, vskip = verify_helmert_pipeline(a, rf, helmert, crs, pts, 1.0, True)
    if vskip is not None:
        return vskip

    datum_epsg = extract_datum_epsg(crs)
    return (code, datum_epsg, a, rf, op_code, helmert), rows






def generate_extended(core_proj: set[int], core_gcs: set[int], max_accuracy: float = 2.0):
    db_path = Path(pyproj.datadir.get_data_dir()) / "proj.db"
    db_sha256 = hashlib.sha256(db_path.read_bytes()).hexdigest()[:16]
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute("SELECT value FROM metadata WHERE key = 'EPSG.VERSION'")
    epsg_ver = (cur.fetchone() or ("unknown",))[0]
    helmert_ops = load_helmert_table(con)

    proj_entries, gcs_entries, ref_rows = [], [], []
    proj_skipped, gcs_skipped = Counter(), Counter()

    seen_p = set()
    for info in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, allow_deprecated=True):
        code = int(info.code)
        if code > 65535 or code in core_proj or code in SPECIAL_PROJ_CODES or code in seen_p:
            continue
        seen_p.add(code)
        try:
            res = classify_projected(code, helmert_ops, max_accuracy)
        except Exception as e:
            res = f"error {type(e).__name__}"
        if isinstance(res, str):
            proj_skipped[res.split(" [")[0] if res.startswith("proj4") else res] += 1
            continue
        proj_entries.append(res[0])
        for lon, lat, rx, ry, ilon, ilat in res[1]:
            ref_rows.append(("P", code, lon, lat, rx, ry, ilon, ilat))

    seen_g = set()
    for info in query_crs_info(auth_name="EPSG", pj_types=PJType.GEOGRAPHIC_2D_CRS, allow_deprecated=True):
        code = int(info.code)
        if code > 65535 or code in core_gcs or code in SPECIAL_GCS_CODES or code in seen_g:
            continue
        seen_g.add(code)
        try:
            res = classify_geographic(code, helmert_ops, max_accuracy)
        except Exception as e:
            res = f"error {type(e).__name__}"
        if isinstance(res, str):
            gcs_skipped[res] += 1
            continue
        gcs_entries.append(res[0])
        for lon, lat, rx, ry, ilon, ilat in res[1]:
            ref_rows.append(("G", code, lon, lat, rx, ry, ilon, ilat))

    proj_entries.sort(key=lambda r: r[0])
    gcs_entries.sort(key=lambda r: r[0])

    ell_map: dict[tuple[str, str], int] = {}
    ell_list: list[tuple[str, str]] = []
    param_map: dict[str, int] = {}
    param_list: list[str] = []
    helmert_map: dict[int, int] = {}
    helmert_list: list[tuple[int, list[int]]] = []

    def intern_ell(a: float, rf: float) -> int:
        k = (fmt(a), fmt(rf))
        if k not in ell_map:
            ell_map[k] = len(ell_list)
            ell_list.append(k)
        return ell_map[k]

    def intern_param(v: float) -> int:
        s = fmt(v)
        if s not in param_map:
            param_map[s] = len(param_list)
            param_list.append(s)
        return param_map[s]

    def intern_helmert(op_code: int, h: tuple | None) -> int:
        if h is None:
            return SHIFT_NONE
        if op_code not in helmert_map:
            dx, dy, dz, rx, ry, rz, ds, _acc, _src = h
            idxs = [intern_param(v) for v in (dx, dy, dz, rx, ry, rz, ds)]
            helmert_map[op_code] = len(helmert_list)
            helmert_list.append((op_code, idxs))
        return helmert_map[op_code]

    compact_proj = []
    for code, datum_epsg, method, unit_id, a, rf, op_code, h, p in proj_entries:
        e_idx = intern_ell(a, rf)
        h_idx = intern_helmert(op_code, h)
        p_idxs = [intern_param(v) for v in p]
        compact_proj.append((code, datum_epsg, method, unit_id, e_idx, h_idx, p_idxs))

    compact_gcs = []
    for code, datum_epsg, a, rf, op_code, h in gcs_entries:
        e_idx = intern_ell(a, rf)
        h_idx = intern_helmert(op_code, h)
        compact_gcs.append((code, datum_epsg, e_idx, h_idx))

    assert len(ell_list) <= 65535 and len(helmert_list) < SHIFT_NONE and len(param_list) <= 65535

    lines = [
        f"// Generated by benches/gen_epsg_table.py from PROJ {pyproj.proj_version_str} / EPSG {epsg_ver}",
        f"// (proj.db sha256 prefix: {db_sha256}, max published Helmert accuracy: {max_accuracy} m).",
        "// Do not edit by hand.",
        "//",
        "// Attribution:",
        "//   This table incorporates data derived from the EPSG Geodetic Parameter",
        "//   Dataset, which is maintained by and is the property of the International",
        "//   Association of Oil & Gas Producers (IOGP) (https://epsg.org/).",
        "//   Extracted via PROJ (MIT License, Copyright (c) 2000 Frank Warmerdam and",
        "//   PROJ contributors). See NOTICE at the repository root.",
        "//",
        "// Every entry is checked directionally against PROJ in tests/extended_epsg_table.rs.",
        "",
        "use crate::epsg_extended::{ExtMethod::*, ExtendedGcsDef, ExtendedProjDef, HelmertEntry};",
        "",
        f"/// {len(ell_list)} deduplicated `(a, rf)` ellipsoids for extended EPSG tables.",
        "#[rustfmt::skip]",
        "pub static EXTENDED_ELLIPSOIDS: &[(f64, f64)] = &[",
    ]
    for a_s, rf_s in ell_list:
        lines.append(f"    ({a_s}, {rf_s}),")
    lines += ["];", "", f"/// {len(param_list)} deduplicated f64 parameters for extended EPSG tables.", "#[rustfmt::skip]", "pub static EXTENDED_PARAM_POOL: &[f64] = &["]
    for i in range(0, len(param_list), 8):
        lines.append("    " + ", ".join(param_list[i:i + 8]) + ",")
    lines += ["];", "", f"/// {len(helmert_list)} deduplicated 7-parameter Position-Vector Helmert shifts (local -> WGS84).", "#[rustfmt::skip]", "pub static EXTENDED_HELMERTS: &[HelmertEntry] = &["]
    for op_code, idxs in helmert_list:
        lines.append(f"    HelmertEntry {{ epsg_op: {op_code}, coeff: [{', '.join(map(str, idxs))}] }},")
    lines += ["];", "", f"/// {len(compact_gcs)} datum-shifted geographic 2D EPSG codes, sorted by code.", "#[rustfmt::skip]", "pub static EXTENDED_GCS_TABLE: &[ExtendedGcsDef] = &["]
    for code, datum_epsg, e_idx, h_idx in compact_gcs:
        lines.append(f"    ExtendedGcsDef {{ code: {code}, datum_epsg: {datum_epsg}, ell_idx: {e_idx}, shift_idx: {h_idx} }},")
    lines += ["];", "", f"/// {len(compact_proj)} extended projected EPSG codes, sorted by code.", "#[rustfmt::skip]", "pub static EXTENDED_PROJ_TABLE: &[ExtendedProjDef] = &["]
    for code, datum_epsg, method, unit_id, e_idx, h_idx, p_idxs in compact_proj:
        lines.append(
            f"    ExtendedProjDef {{ code: {code}, datum_epsg: {datum_epsg}, ell_idx: {e_idx}, shift_idx: {h_idx}, "
            f"p: [{', '.join(map(str, p_idxs))}], method: {EXT_METHOD_NAMES[method]}, unit: {unit_id} }},"
        )
    lines += ["];", ""]
    OUT_EXT_TABLE.write_text("\n".join(lines))

    ref_lines = ["kind,code,lon,lat,ref_x,ref_y,inv_lon,inv_lat"]
    for kind, code, lon, lat, rx, ry, ilon, ilat in ref_rows:
        ref_lines.append(f"{kind},{code},{lon!r},{lat!r},{rx!r},{ry!r},{ilon!r},{ilat!r}")
    OUT_EXT_REFERENCE.write_text("\n".join(ref_lines) + "\n")

    print(f"Extended ({max_accuracy}m): {len(compact_proj)} projected, {len(compact_gcs)} geographic, {len(ref_rows)} ref pts")
    print("SHIFTED_GCS:", [c[0] for c in compact_gcs])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--extended-only", action="store_true")
    parser.add_argument("--max-accuracy", type=float, default=2.0)
    args = parser.parse_args()
    if args.extended_only:
        txt = TABLE.read_text()
        core_proj = {int(m) for m in re.findall(r"CompactEpsgDef::new\((\d+),", txt)}
        georef_txt = (ROOT / "crates" / "cogzilla-raster" / "src" / "georef.rs").read_text()
        gb = re.search(r"WGS84_LIKE_GCS:\s*&\[u16\]\s*=\s*&\[(.*?)\];", georef_txt, re.S)
        core_gcs = {int(m) for m in re.findall(r"\b(\d+)\b", gb.group(1))} if gb else set()
    else:
        core_proj, core_gcs = generate_core()
    if not args.core_only:
        generate_extended(core_proj, core_gcs, args.max_accuracy)


if __name__ == "__main__":
    main()

