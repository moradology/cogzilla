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
  crates/cogzilla-proj/src/epsg_table.rs            the table
  crates/cogzilla-proj/tests/data/epsg_reference.csv  code,lon,lat,x,y from PROJ

Attribution:
  Data is derived from the EPSG Geodetic Parameter Dataset, owned and
  maintained by the International Association of Oil & Gas Producers (IOGP)
  (https://epsg.org/), extracted via PROJ (MIT License, Copyright (c) 2000
  Frank Warmerdam and PROJ contributors). See NOTICE at the repository root.

    benches/.venv/bin/python benches/gen_epsg_table.py
"""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from pathlib import Path

import pyproj
from pyproj import CRS, Transformer
from pyproj.database import query_crs_info
from pyproj.enums import PJType
from pyproj.exceptions import ProjError

warnings.filterwarnings("ignore")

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


def main():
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
    for name, doc, vals in (
        ("WGS84_LIKE_GCS", "Geographic CRS codes on a datum within 2 m of WGS84.", gcs),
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


if __name__ == "__main__":
    main()
