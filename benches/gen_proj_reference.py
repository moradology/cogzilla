#!/usr/bin/env python3
"""
Regenerate crates/cogzilla-proj/tests/data/proj_reference_data.rs from PROJ.

Each case pairs the GeoKeys cogzilla would read from a file with the PROJ
definition of the same CRS, and a set of lon/lat points. PROJ (through
rasterio) supplies the projected coordinates the Rust test compares against.
The source CRS is the projection's own geographic CRS, so the comparison is of
projection math alone and no datum shift enters.

    benches/.venv/bin/python benches/gen_proj_reference.py
"""

import math
from pathlib import Path

from pyproj import Transformer
from rasterio.warp import transform

OUT = Path(__file__).resolve().parent.parent / "crates/cogzilla-proj/tests/data/proj_reference_data.rs"
GRS80 = "+proj=longlat +ellps=GRS80 +no_defs"
WGS84 = "EPSG:4326"


def grid(lons, lats):
    return [(lo, la) for lo in lons for la in lats]


def epsg(code):
    return f"GeoKeys {{ model_type: Some(1), projected_cs_type: Some({code}), ..Default::default() }}"


def user(ct, unit=None, gcs=None, sphere=None, **keys):
    """A user-defined projected CRS, with the keys GDAL writes for it."""
    fields = ", ".join(f"{k}: Some({v!r})" for k, v in keys.items())
    units = f"proj_linear_units: Some({unit}), " if unit else ""
    if sphere is not None:
        datum = f"semi_major_axis: Some({sphere!r}), semi_minor_axis: Some({sphere!r}), "
    elif gcs is None:
        datum = "semi_major_axis: Some(6378137.0), inv_flattening: Some(298.257222101), "
    else:
        datum = f"geographic_type: Some({gcs}), "
    return (
        "GeoKeys { model_type: Some(1), projected_cs_type: Some(32767), "
        f"proj_coord_trans: Some({ct}), {units}{datum}{fields}, ..Default::default() }}"
    )


# (name, Rust GeoKeys, PROJ target, PROJ source, points)
CASES = [
    ("EPSG:32633 UTM 33N, to 9 degrees past the central meridian", epsg(32633), "EPSG:32633", WGS84,
     grid([6.0, 9.0, 12.0, 13.5, 15.0, 17.9, 18.0, 21.0, 24.0], [0.0, 0.5, 30.0, 45.0, 60.0, 80.0, 84.0])),
    ("EPSG:32755 UTM 55S", epsg(32755), "EPSG:32755", WGS84,
     grid([144.0, 145.5, 147.0, 149.9], [-80.0, -42.0, -10.0, -0.001])),
    ("EPSG:32601 UTM 1N across the antimeridian", epsg(32601), "EPSG:32601", WGS84,
     grid([179.0, 179.99, -180.0, -179.5, -177.0, -174.0], [10.0, 52.0, 70.0])),
    ("EPSG:32660 UTM 60N across the antimeridian", epsg(32660), "EPSG:32660", WGS84,
     grid([174.0, 177.0, 179.99, 180.0, -179.99, -179.0], [10.0, 52.0, 70.0])),
    ("EPSG:26915 NAD83 UTM 15N", epsg(26915), "EPSG:26915", "EPSG:4269",
     grid([-96.0, -93.0, -90.01], [25.0, 45.0, 60.0])),
    ("EPSG:5070 CONUS Albers", epsg(5070), "EPSG:5070", "EPSG:4269",
     grid([-160.0, -124.7, -96.0, -80.0, -66.9], [19.0, 24.5, 37.0, 49.4, 71.0])),
    ("EPSG:3310 California Albers", epsg(3310), "EPSG:3310", "EPSG:4269",
     grid([-124.4, -120.0, -114.1], [32.5, 37.0, 42.0])),
    ("EPSG:2154 Lambert-93", epsg(2154), "EPSG:2154", "EPSG:4171",
     grid([-5.0, 3.0, 9.6], [41.3, 46.5, 51.1])),
    ("EPSG:3413 NSIDC north polar", epsg(3413), "EPSG:3413", WGS84,
     grid([-180.0, -135.0, -45.0, 0.0, 45.0, 135.0, 179.0], [40.0, 60.0, 70.0, 85.0, 89.99])),
    ("EPSG:3031 Antarctic polar", epsg(3031), "EPSG:3031", WGS84,
     grid([-180.0, -90.0, 0.0, 60.0, 166.7], [-40.0, -60.0, -71.0, -85.0, -89.99])),
    ("custom TM with a latitude of origin",
     user(1, nat_origin_lat=49.0, nat_origin_long=-2.0, scale_at_nat_origin=0.9996,
          false_easting=400000.0, false_northing=-100000.0),
     "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996 +x_0=400000 +y_0=-100000 +ellps=GRS80 +units=m", GRS80,
     grid([-8.0, -2.0, 1.8], [49.9, 53.0, 60.8])),
    ("custom LCC 2SP written with false-origin keys",
     user(8, std_parallel_1=49.0, std_parallel_2=77.0, false_origin_lat=49.0, false_origin_long=-95.0,
          false_origin_easting=0.0, false_origin_northing=0.0),
     "+proj=lcc +lat_1=49 +lat_2=77 +lat_0=49 +lon_0=-95 +x_0=0 +y_0=0 +ellps=GRS80 +units=m", GRS80,
     grid([-141.0, -95.0, -52.0], [42.0, 55.0, 83.0])),
    ("custom LCC 1SP with a scale factor",
     user(9, nat_origin_lat=46.8, nat_origin_long=2.3, scale_at_nat_origin=0.9998,
          false_easting=600000.0, false_northing=200000.0),
     "+proj=lcc +lat_1=46.8 +lat_0=46.8 +lon_0=2.3 +k_0=0.9998 +x_0=600000 +y_0=200000 +ellps=GRS80 +units=m", GRS80,
     grid([-4.0, 2.3, 8.0], [42.0, 46.8, 51.0])),
    ("custom LCC 2SP in US survey feet",
     user(8, unit=9003, std_parallel_1=38.4, std_parallel_2=37.1, false_origin_lat=36.5,
          false_origin_long=-120.5, false_origin_easting=6561666.667, false_origin_northing=1640416.667),
     "+proj=lcc +lat_1=38.4 +lat_2=37.1 +lat_0=36.5 +lon_0=-120.5 +x_0=2000000.0001016 +y_0=500000.0001016 "
     "+ellps=GRS80 +units=us-ft", GRS80,
     grid([-123.0, -120.5, -118.0], [36.5, 37.5, 38.5])),
    ("custom Albers in the southern hemisphere",
     user(11, std_parallel_1=-18.0, std_parallel_2=-36.0, nat_origin_lat=0.0, nat_origin_long=132.0,
          false_easting=0.0, false_northing=0.0),
     "+proj=aea +lat_1=-18 +lat_2=-36 +lat_0=0 +lon_0=132 +x_0=0 +y_0=0 +ellps=GRS80 +units=m", GRS80,
     grid([113.0, 132.0, 153.6], [-43.6, -25.0, -10.0])),
    ("custom Albers whose central meridian is near the antimeridian",
     user(11, std_parallel_1=55.0, std_parallel_2=65.0, nat_origin_lat=50.0, nat_origin_long=-154.0,
          false_easting=400000.0, false_northing=0.0),
     "+proj=aea +lat_1=55 +lat_2=65 +lat_0=50 +lon_0=-154 +x_0=400000 +y_0=0 +ellps=GRS80 +units=m", GRS80,
     grid([172.0, 179.9, -179.9, -154.0, -130.0], [51.0, 64.0, 71.0])),
    ("custom polar stereographic with a rotated central meridian",
     user(15, gcs=4326, nat_origin_lat=60.0, straight_vert_pole_long=30.0, scale_at_nat_origin=1.0,
          false_easting=0.0, false_northing=0.0),
     "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=30 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", WGS84,
     grid([-150.0, -45.0, 30.0, 100.0], [50.0, 80.0, 89.0])),
    ("custom south polar stereographic",
     user(15, gcs=4326, nat_origin_lat=-71.0, straight_vert_pole_long=140.0, scale_at_nat_origin=1.0,
          false_easting=0.0, false_northing=0.0),
     "+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=140 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", WGS84,
     grid([-150.0, -45.0, 140.0, 166.7], [-50.0, -77.8, -89.0])),
    ("custom polar stereographic with the scale factor at the pole (UPS north)",
     user(15, gcs=4326, nat_origin_lat=90.0, straight_vert_pole_long=0.0, scale_at_nat_origin=0.994,
          false_easting=2000000.0, false_northing=2000000.0),
     "+proj=stere +lat_0=90 +lon_0=0 +k_0=0.994 +x_0=2000000 +y_0=2000000 +ellps=WGS84 +units=m", WGS84,
     grid([-150.0, -45.0, 20.0, 100.0], [60.0, 84.0, 89.0])),
    ("EPSG:3035 ETRS89 LAEA Europe", epsg(3035), "EPSG:3035", "EPSG:4258",
     grid([-31.0, -9.0, 10.0, 34.0, 44.8], [27.6, 40.0, 52.0, 71.2])),
    ("EPSG:6931 EASE-Grid 2.0 North", epsg(6931), "EPSG:6931", WGS84,
     grid([-180.0, -90.0, 0.0, 45.0, 135.0], [0.5, 30.0, 60.0, 89.9])),
    ("EPSG:6932 EASE-Grid 2.0 South", epsg(6932), "EPSG:6932", WGS84,
     grid([-180.0, -90.0, 0.0, 45.0, 135.0], [-0.5, -30.0, -60.0, -89.9])),
    ("custom oblique LAEA on WGS84",
     user(10, gcs=4326, center_lat=52.0, center_long=10.0, false_easting=4321000.0, false_northing=3210000.0),
     "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 +ellps=WGS84 +units=m", WGS84,
     grid([-60.0, -9.0, 10.0, 34.0, 120.0], [-20.0, 27.6, 52.0, 85.0])),
    ("custom equatorial LAEA on WGS84",
     user(10, gcs=4326, center_lat=0.0, center_long=20.0, false_easting=0.0, false_northing=0.0),
     "+proj=laea +lat_0=0 +lon_0=20 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", WGS84,
     grid([-30.0, 20.0, 51.0, 110.0], [-70.0, -35.0, 0.0, 37.0, 80.0])),
    ("custom oblique LAEA on a sphere (US National Atlas)",
     user(10, sphere=6370997.0, center_lat=45.0, center_long=-100.0, false_easting=0.0, false_northing=0.0),
     "+proj=laea +lat_0=45 +lon_0=-100 +x_0=0 +y_0=0 +R=6370997 +units=m", "+proj=longlat +R=6370997 +no_defs",
     grid([-170.0, -125.0, -100.0, -66.0], [18.0, 45.0, 71.0])),
    ("MODIS sinusoidal (sphere)",
     user(24, sphere=6371007.181, center_long=0.0, false_easting=0.0, false_northing=0.0),
     "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m", "+proj=longlat +R=6371007.181 +no_defs",
     grid([-179.9, -120.0, -0.1, 10.0, 100.0, 179.9], [-89.0, -60.0, -23.4, 0.0, 45.0, 80.0])),
    ("custom sinusoidal on WGS84, off-centre",
     user(24, gcs=4326, center_long=-60.0, false_easting=5000000.0, false_northing=10000000.0),
     "+proj=sinu +lon_0=-60 +x_0=5000000 +y_0=10000000 +ellps=WGS84 +units=m", WGS84,
     grid([-179.0, -100.0, -60.0, -34.0, 119.0], [-56.0, -15.0, 0.0, 13.0, 75.0])),
    ("EPSG:26931 NAD83 Alaska Zone 1 (omerc Variant A)", epsg(26931), "EPSG:26931", "EPSG:4269",
     grid([-138.0, -135.5, -133.666666666667, -131.0], [55.0, 57.0, 59.5])),
    ("EPSG:6394 NAD83(2011) Alaska Zone 1 (omerc Variant A)", epsg(6394), "EPSG:6394", "EPSG:6318",
     grid([-138.0, -135.5, -131.0], [55.0, 57.0, 59.5])),
    ("EPSG:3375 GDM2000 Peninsula RSO (omerc alpha != gamma)", epsg(3375), "EPSG:3375", "EPSG:4742",
     grid([100.2, 101.9, 103.8], [1.4, 4.0, 6.4])),
    ("custom Hotine Oblique Mercator Variant A (CT_ObliqueMercator=3, alpha != gamma)",
     user(3, center_lat=4.0, center_long=102.25, azimuth_angle=323.02579646666666,
          rectified_grid_angle=323.1301023611111, scale_at_center=0.99984,
          false_easting=804671.0, false_northing=0.0),
     "+proj=omerc +no_uoff +lat_0=4 +lonc=102.25 +alpha=323.02579646666666 +gamma=323.1301023611111 +k=0.99984 +x_0=804671 +y_0=0 +ellps=GRS80 +units=m", GRS80,
     grid([100.2, 101.9, 103.8], [1.4, 4.0, 6.4])),
    ("custom Hotine Oblique Mercator Variant B (center origin, 9815)",
     user(9815, gcs=4326, center_lat=27.5188288055556, center_long=52.6035391666667,
          azimuth_angle=0.571661194444444, rectified_grid_angle=0.571661194444444,
          scale_at_center=0.999895934, false_easting=658377.437, false_northing=3044969.194),
     "+proj=omerc +lat_0=27.5188288055556 +lonc=52.6035391666667 +alpha=0.571661194444444 +gamma=0.571661194444444 +k=0.999895934 +x_0=658377.437 +y_0=3044969.194 +ellps=WGS84 +units=m", WGS84,
     grid([51.0, 52.6, 54.0], [26.0, 27.5, 29.0])),
    ("EPSG:5514 S-JTSK / Krovak East North (Prague & Bratislava, S-JTSK Helmert)",
     epsg(5514),
     "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=-589 +y=-76 +z=-480 +step +inv +proj=cart +ellps=bessel +step +proj=pop +v_3 +step +proj=krovak +lat_0=49.5 +lon_0=24.833333333333332 +alpha=30.28813975277778 +k=0.9999 +x_0=0 +y_0=0 +ellps=bessel",
     WGS84,
     [(14.42, 50.08), (16.61, 49.19), (18.29, 49.82), (17.11, 48.15), (21.26, 48.72)]),
    ("EPSG:5513 S-JTSK / Krovak South-West",
     epsg(5513),
     "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=-589 +y=-76 +z=-480 +step +inv +proj=cart +ellps=bessel +step +proj=pop +v_3 +step +proj=krovak +axis=swu +lat_0=49.5 +lon_0=24.833333333333332 +alpha=30.28813975277778 +k=0.9999 +x_0=0 +y_0=0 +ellps=bessel",
     WGS84,
     [(14.42, 50.08), (17.11, 48.15)]),
    ("EPSG:4087 WGS 84 / World Equidistant Cylindrical", epsg(4087), "EPSG:4087", WGS84,
     [(-122.4, -45.0), (-10.0, -25.0), (0.0, 0.0), (25.0, 35.0), (30.0, 45.0), (135.0, 70.0)]),
    ("EPSG:32662 WGS 84 / Plate Carree", epsg(32662), "EPSG:32662", WGS84,
     [(-122.4, -45.0), (-10.0, -25.0), (25.0, 35.0), (135.0, 70.0)]),
    ("EPSG:32663 WGS 84 / World Equidistant Cylindrical", epsg(32663), "EPSG:32663", WGS84,
     [(-122.4, -45.0), (-10.0, -25.0), (25.0, 35.0), (135.0, 70.0)]),
    ("custom Equirectangular on WGS84 (lat_ts=40, lon_0=20)",
     user(17, gcs=4326, std_parallel_1=40.0, center_lat=0.0, center_long=20.0,
          false_easting=0.0, false_northing=0.0),
     "+proj=eqc +lat_ts=40 +lat_0=0 +lon_0=20 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", WGS84,
     [(-10.0, -25.0), (20.0, 0.0), (25.0, 35.0), (30.0, 45.0), (60.0, 65.0)]),
    ("custom Equirectangular on WGS84 with lat_0 and false origins",
     user(17, gcs=4326, std_parallel_1=40.0, center_lat=10.0, center_long=20.0,
          false_easting=500000.0, false_northing=100000.0),
     "+proj=eqc +lat_ts=40 +lat_0=10 +lon_0=20 +x_0=500000 +y_0=100000 +ellps=WGS84 +units=m", WGS84,
     [(-10.0, -25.0), (25.0, 35.0), (30.0, 45.0)]),
    ("custom Equirectangular on a sphere (lat_ts=40, lon_0=20)",
     user(17, sphere=6371000.0, std_parallel_1=40.0, center_lat=0.0, center_long=20.0,
          false_easting=0.0, false_northing=0.0),
     "+proj=eqc +lat_ts=40 +lat_0=0 +lon_0=20 +x_0=0 +y_0=0 +R=6371000 +units=m",
     "+proj=longlat +R=6371000 +no_defs",
     [(-10.0, -25.0), (25.0, 35.0), (30.0, 45.0)]),
]

# (name, Rust CrsModel expr, PROJ target, PROJ source, ground_scale_m, points)
MODEL_CASES = [
    ("GOES-16 Geostationary sweep=x (metres)",
     "CrsModel::Geostationary(Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::X, 0.0, 0.0))",
     "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +ellps=GRS80 +units=m +no_defs", GRS80, 1.0,
     [(-75.0, 0.0), (-100.0, 40.0), (-55.0, 30.0), (-120.0, -45.0), (-30.0, 55.0)]),
    ("GOES-16 Geostationary sweep=x (rad)",
     "{ let mut g = Geostationary::new(Ellipsoid::GRS80, 35_786_023.0, -75.0, SweepAxis::X, 0.0, 0.0); g.unit = 35_786_023.0; CrsModel::Geostationary(g) }",
     "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +ellps=GRS80 +to_meter=35786023 +no_defs", GRS80, 35_786_023.0,
     [(-75.0, 0.0), (-100.0, 40.0), (-55.0, 30.0)]),
    ("Meteosat SEVIRI Geostationary sweep=y",
     "CrsModel::Geostationary(Geostationary::new(Ellipsoid::new(6_378_169.0, 6_378_169.0 / (6_378_169.0 - 6_356_583.8)), 35_785_831.0, 0.0, SweepAxis::Y, 0.0, 0.0))",
     "+proj=geos +h=35785831 +lon_0=0 +sweep=y +a=6378169 +b=6356583.8 +units=m +no_defs",
     "+proj=longlat +a=6378169 +b=6356583.8 +no_defs", 1.0,
     [(0.0, 0.0), (20.0, 45.0), (-40.0, -30.0), (50.0, 50.0)]),
    ("Himawari-8 AHI Geostationary sweep=y",
     "CrsModel::Geostationary(Geostationary::new(Ellipsoid::WGS84, 35_785_863.0, 140.7, SweepAxis::Y, 0.0, 0.0))",
     "+proj=geos +h=35785863 +lon_0=140.7 +sweep=y +ellps=WGS84 +units=m +no_defs", WGS84, 1.0,
     [(140.7, 0.0), (139.7, 35.7), (151.2, -33.9), (110.0, 20.0)]),
    ("CORDEX EUR-11 Rotated Pole",
     "CrsModel::RotatedPole(RotatedPole::new(39.25, -162.0, 0.0))",
     "+proj=ob_tran +o_proj=longlat +o_lat_p=39.25 +o_lon_p=0 +lon_0=18 +ellps=WGS84 +no_defs", WGS84, 111_320.0,
     [(10.0, 50.0), (-20.0, 35.0), (40.0, 65.0), (0.0, 45.0)]),
    ("Rotated Pole with north_pole_grid_longitude=18",
     "CrsModel::RotatedPole(RotatedPole::new(39.25, -162.0, 18.0))",
     "+proj=ob_tran +o_proj=longlat +o_lat_p=39.25 +o_lon_p=18 +lon_0=18 +ellps=WGS84 +no_defs", WGS84, 111_320.0,
     [(10.0, 50.0), (-15.0, 40.0), (30.0, 60.0)]),
]


def main():
    out = [
        "// Generated from PROJ by benches/gen_proj_reference.py. Do not edit by hand.",
        "pub struct Case {",
        "    pub name: &'static str,",
        "    pub keys: GeoKeys,",
        "    /// (lon, lat, x, y)",
        "    pub points: &'static [(f64, f64, f64, f64)],",
        "}",
        "",
        "pub fn cases() -> Vec<Case> {",
        "    vec![",
    ]
    total = 0
    for name, keys, dst, src, pts in CASES:
        if dst.startswith("+proj=pipeline"):
            t = Transformer.from_pipeline(dst)
            xs, ys = t.transform([p[0] for p in pts], [p[1] for p in pts])
        else:
            xs, ys = transform(src, dst, [p[0] for p in pts], [p[1] for p in pts])
        rows = []
        for (lon, lat), x, y in zip(pts, xs, ys):
            assert math.isfinite(x) and math.isfinite(y), (name, lon, lat)
            rows.append(f"                ({lon!r}, {lat!r}, {x!r}, {y!r}),")
            total += 1
        out += [
            "        Case {",
            f'            name: "{name}",',
            f"            keys: {keys},",
            "            points: &[",
            *rows,
            "            ],",
            "        },",
        ]
    out += ["    ]", "}", ""]
    out += [
        "pub struct ModelCase {",
        "    pub name: &'static str,",
        "    pub model: CrsModel,",
        "    pub scale_m: f64,",
        "    /// (lon, lat, x, y)",
        "    pub points: &'static [(f64, f64, f64, f64)],",
        "}",
        "",
        "pub fn model_cases() -> Vec<ModelCase> {",
        "    vec![",
    ]
    for name, expr, dst, src, scale_m, pts in MODEL_CASES:
        t = Transformer.from_crs(src, dst, always_xy=True)
        xs, ys = t.transform([p[0] for p in pts], [p[1] for p in pts])
        rows = []
        for (lon, lat), x, y in zip(pts, xs, ys):
            assert math.isfinite(x) and math.isfinite(y), (name, lon, lat)
            rows.append(f"                ({lon!r}, {lat!r}, {x!r}, {y!r}),")
            total += 1
        out += [
            "        ModelCase {",
            f'            name: "{name}",',
            f"            model: {expr},",
            f"            scale_m: {scale_m!r},",
            "            points: &[",
            *rows,
            "            ],",
            "        },",
        ]
    out += ["    ]", "}", ""]
    OUT.write_text("\n".join(out))
    print(f"wrote {len(CASES) + len(MODEL_CASES)} cases, {total} points to {OUT}")


if __name__ == "__main__":
    main()
