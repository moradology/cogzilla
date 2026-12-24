//! Zones across the antimeridian and around the poles (#3273).

use cogzilla_proj::{CrsModel, Ellipsoid, LambertAzimuthalEqualArea, Projection};
use cogzilla_raster::{Affine2D, fit_gcps};
use cogzilla_zonal::{
    BurnMerge, BurnMode, BurnedLabels, Coverage, GridDesc, GroundMapping, PolygonMask,
    StatsOptions, ZonalGeom, ZoneFeature, ZoneGeometry, burn_zones_to_grid,
    compute_exact_grid_polygon_stats_in_crs, project_mask_to_grid,
};
use serde_json::{Value, json};

type Ring = Vec<[f64; 2]>;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Ring {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
}

fn circle(x: f64, y: f64, r: f64) -> Ring {
    let mut ring: Ring = (0..48)
        .map(|i| {
            let a = f64::from(i) * std::f64::consts::TAU / 48.0;
            [x + r * a.cos(), y + r * a.sin()]
        })
        .collect();
    ring.push(ring[0]);
    ring
}

fn epsg(code: u32) -> CrsModel {
    CrsModel::from_epsg(code).unwrap()
}

/// The mask through both constructors, which must agree.
fn mask(geom: &ZoneGeometry, crs: Option<&CrsModel>) -> PolygonMask {
    let (a, bbox) = PolygonMask::from_zone_geometry_in_crs(geom, crs).unwrap();
    let (b, _) = PolygonMask::from_geojson_in_crs(&geom.to_geojson(), crs).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.bbox, bbox);
    a
}

fn stats(
    pm: &PolygonMask,
    crs: &CrsModel,
    bbox: [f64; 4],
    pixels: &[f32],
    weighted: bool,
) -> Value {
    let opts = StatsOptions {
        area_weighted: weighted,
        ..Default::default()
    };
    compute_exact_grid_polygon_stats_in_crs(
        &[("b1", "", pixels)],
        bbox,
        crs,
        pixels.len(),
        1,
        pm,
        &opts,
    )
    .unwrap()["b1"]
        .clone()
}

fn close(value: &Value, expected: f64) {
    let v = value.as_f64().unwrap_or(f64::NAN);
    assert!((v - expected).abs() < 1e-9, "{v} != {expected}");
}

/// One pixel of value 7, wholly inside the zone, by every route.
fn assert_inside(geom: &ZoneGeometry, code: u32, bbox: [f64; 4]) {
    let src = epsg(code);
    let wgs = CrsModel::WGS84;
    let pm = mask(geom, Some(&src));
    for weighted in [false, true] {
        let s = stats(&pm, &wgs, bbox, &[7.0], weighted);
        close(&s["count"], 1.0);
        close(&s["sum"], 7.0);
        close(&s["mean"], 7.0);
        assert!(s["area"].as_f64().unwrap() > 0.0);
    }
    assert_eq!(pm.rasterize_all_touched_in_crs(1, 1, bbox, &wgs), [true]);
    for (c, _) in coverage(&pm, &wgs, bbox, 1, 1) {
        assert!((c - 1.0).abs() < 1e-9, "{c}");
    }
    let affine = affine(bbox, 1, 1);
    for all_touched in [false, true] {
        let burned = burn_zones_to_grid(
            &wgs,
            affine,
            1,
            1,
            &[ZoneFeature::new(geom.clone())],
            &src,
            BurnMode::InstanceId {
                all_touched,
                merge: BurnMerge::First,
            },
        )
        .unwrap();
        assert!(matches!(burned, BurnedLabels::U32 { data, .. } if data == [1]));
    }
}

fn affine(bbox: [f64; 4], w: u32, h: u32) -> Affine2D {
    Affine2D {
        a: (bbox[2] - bbox[0]) / f64::from(w),
        b: 0.0,
        c: bbox[0],
        d: 0.0,
        e: (bbox[1] - bbox[3]) / f64::from(h),
        f: bbox[3],
    }
}

/// `(coverage, covered m²)` of every cell of the grid.
fn coverage(pm: &PolygonMask, crs: &CrsModel, bbox: [f64; 4], w: u32, h: u32) -> Vec<(f64, f64)> {
    let desc = GridDesc {
        width: w,
        height: h,
        pixel_to_crs: affine(bbox, w, h),
        gcp_poly: None,
    };
    let projected = project_mask_to_grid(pm, crs, &desc, true).unwrap();
    let mut out = vec![(0.0, 0.0); (w * h) as usize];
    if projected.window().is_none() {
        return out;
    }
    let geom = ZonalGeom::new(
        projected,
        GroundMapping::Crs(crs),
        Coverage::DEFAULT_MAX_CELLS,
    )
    .unwrap();
    let win = geom.window();
    let parts = geom.into_parts();
    let areas = parts.covered.unwrap();
    for (i, &c) in parts.coverage.as_slice().iter().enumerate() {
        let (col, row) = (win.col0 + i % win.width, win.row0 + i / win.width);
        out[row * w as usize + col] = (c, areas.as_slice()[i]);
    }
    out
}

fn in_ring(ring: &[[f64; 2]], x: f64, y: f64) -> bool {
    ring.windows(2).fold(false, |inside, e| {
        let ([ax, ay], [bx, by]) = (e[0], e[1]);
        inside ^ ((ay > y) != (by > y) && x < ax + (y - ay) / (by - ay) * (bx - ax))
    })
}

fn in_part(part: &[Ring], x: f64, y: f64) -> bool {
    in_ring(&part[0], x, y) && !part[1..].iter().any(|h| in_ring(h, x, y))
}

/// Compare with points sampled in each cell and tested in the source plane.
fn check_against_samples(code: u32, polygons: Vec<Vec<Ring>>, dst: &CrsModel, lat: [f64; 2]) {
    let src = epsg(code);
    let geom = ZoneGeometry::MultiPolygon(polygons.clone());
    let pm = mask(&geom, Some(&src));
    const N: u32 = 16;
    for (west, east, w) in [
        (-180.0, 180.0, 36),
        (0.0, 360.0, 36),
        (-360.0, 0.0, 36),
        (-185.0, 175.0, 36),
        (-30.0, 45.0, 10),
        (150.0, 210.0, 12),
        (-190.0, -170.0, 7),
    ] {
        let h = 6;
        let bbox = [west, lat[0], east, lat[1]];
        let got = coverage(&pm, dst, bbox, w, h);
        let touched = pm.rasterize_all_touched_in_crs(w as usize, h as usize, bbox, dst);
        let t = affine(bbox, w, h);
        for (i, &(c, _)) in got.iter().enumerate() {
            let (col, row) = (i as u32 % w, i as u32 / w);
            let mut hits = vec![0u32; polygons.len()];
            for k in 0..N * N {
                let px = f64::from(col) + (f64::from(k % N) + 0.5) / f64::from(N);
                let py = f64::from(row) + (f64::from(k / N) + 0.5) / f64::from(N);
                let (lon, lat) = dst.to_lonlat_deg_raw(t.a * px + t.c, t.e * py + t.f);
                let (x, y) = src.from_lonlat_deg_raw(lon, lat);
                for (n, part) in hits.iter_mut().zip(&polygons) {
                    *n += u32::from(in_part(part, x, y));
                }
            }
            // In a cell that parts share, the engine adds their coverages up to 1.
            let hits: u32 = hits.iter().sum();
            let expected = (f64::from(hits) / f64::from(N * N)).min(1.0);
            assert!(
                (c - expected).abs() < 0.08,
                "EPSG:{code} {bbox:?} cell ({col}, {row}): {c} != {expected} for {polygons:?}"
            );
            assert!(hits == 0 || touched[i], "EPSG:{code} cell ({col}, {row})");
            assert!(hits > 0 || c < 0.08 && (c > 0.0 || !touched[i]));
        }
    }
}

#[test]
fn unwrapped_wgs84_rings_keep_their_longitudes() {
    let wgs = CrsModel::WGS84;
    for (west, east) in [(178.0, 182.0), (-182.0, -178.0)] {
        let geom = ZoneGeometry::Polygon(vec![rect(west, -10.0, east, 10.0)]);
        let plain = mask(&geom, None);
        let explicit = mask(&geom, Some(&wgs));
        assert_eq!(plain, explicit);
        let mut legacy = geom.to_geojson();
        legacy["crs"] = json!({"type": "name", "properties": {"name": "EPSG:4326"}});
        let (legacy, _) = PolygonMask::from_geojson_in_crs(&legacy, None).unwrap();
        assert_eq!(plain, legacy);
        for grid in [[177.0, -10.0, 183.0, 10.0], [-183.0, -10.0, -177.0, 10.0]] {
            for weighted in [false, true] {
                let s = stats(&explicit, &wgs, grid, &[1.0, 7.0, 3.0], weighted);
                close(&s["count"], 2.0);
                close(&s["sum"], 9.0);
                close(&s["mean"], 4.5);
            }
            let cells = coverage(&explicit, &wgs, grid, 3, 1);
            assert_eq!(
                cells.iter().map(|c| c.0).collect::<Vec<_>>(),
                [0.5, 1., 0.5]
            );
        }
        assert!(explicit.contains(179.0, 0.0) && explicit.contains(-179.0, 0.0));
        assert!(!explicit.contains(0.0, 0.0));
    }
    let projected = ZoneGeometry::Polygon(vec![rect(5e5, 4e6, 6e5, 5e6)]);
    assert!(PolygonMask::from_zone_geometry_in_crs(&projected, Some(&wgs)).is_err());
}

#[test]
fn unwrapped_rings_stay_connected_across_a_datum_shift() {
    let nad27 = epsg(4267);
    let wgs = CrsModel::WGS84;
    let geom = ZoneGeometry::Polygon(vec![rect(178.0, 50.0, 182.0, 52.0)]);
    let grid = [177.0, 50.5, 183.0, 51.5];
    for (src, dst) in [(&nad27, &wgs), (&wgs, &nad27)] {
        let pm = mask(&geom, Some(src));
        let s = stats(&pm, dst, grid, &[1.0, 7.0, 3.0], false);
        assert!((s["count"].as_f64().unwrap() - 2.0).abs() < 0.01, "{s}");
        let bbox = pm.bbox_in_crs(dst).unwrap();
        assert!((bbox[2] - bbox[0] - 4.0).abs() < 0.01, "{bbox:?}");
    }
}

#[test]
fn symmetric_polar_squares_are_valid() {
    for (code, lat) in [(3413, 90.0), (3031, -90.0)] {
        let crs = epsg(code);
        let side = 100_000.0;
        let geom = ZoneGeometry::Polygon(vec![rect(-side, -side, side, side)]);
        let pm = mask(&geom, Some(&crs));
        for weighted in [false, true] {
            let s = stats(&pm, &crs, [-side, -side, side, side], &[7.0], weighted);
            close(&s["count"], 1.0);
            close(&s["sum"], 7.0);
        }
        assert_eq!(pm.raw_bbox, [-side, -side, side, side]);
        assert!(pm.coord_crs_projected);
        // The edges reach closest to the equator at the corners.
        let corner = crs.to_lonlat_deg_raw(side, side).1;
        for bbox in [
            pm.bbox,
            pm.bbox_in_crs(&CrsModel::WGS84).unwrap(),
            pm.densified_bbox_in_crs(&CrsModel::WGS84).unwrap(),
        ] {
            assert_eq!([bbox[0], bbox[2]], [-180.0, 180.0]);
            let (inner, outer) = if lat > 0.0 {
                (bbox[3], bbox[1])
            } else {
                (bbox[1], bbox[3])
            };
            assert_eq!(inner, lat);
            assert!((outer - corner).abs() < 1e-9);
        }
    }
}

#[test]
fn vertices_on_one_parallel_make_a_valid_polygon() {
    // A quarter of the way round the pole, without enclosing it.
    let crs = epsg(3413);
    let r = 500_000.0;
    let ring: Ring = [0.1f64, 0.6, 1.1, 1.6, 0.1]
        .iter()
        .map(|a| [r * a.cos(), r * a.sin()])
        .collect();
    let pm = mask(&ZoneGeometry::Polygon(vec![ring]), Some(&crs));
    assert!(
        pm.bbox[1] < pm.bbox[3] && pm.bbox[3] < 90.0,
        "{:?}",
        pm.bbox
    );
}

#[test]
fn degenerate_source_geometry_is_rejected() {
    for code in [3413, 3031, 3857, 4326] {
        let crs = epsg(code);
        for ring in [rect(-10.0, 5.0, 10.0, 5.0), rect(5.0, 5.0, 5.0, 5.0)] {
            let geom = ZoneGeometry::Polygon(vec![ring]);
            let a = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&crs));
            let b = PolygonMask::from_geojson_in_crs(&geom.to_geojson(), Some(&crs));
            for err in [a.unwrap_err(), b.unwrap_err()] {
                assert!(err.to_string().contains("degenerate"), "{err}");
            }
        }
    }
}

#[test]
fn projected_polygon_across_the_antimeridian() {
    let geom = ZoneGeometry::Polygon(vec![rect(-1e5, -1.1e6, 1e5, -1e6)]);
    for shift in [0.0, -360.0] {
        assert_inside(&geom, 3031, [179.0 + shift, -80.5, 181.0 + shift, -80.25]);
    }
    assert_inside(&geom, 3031, [179.0, -80.5, 180.0, -80.25]);
    assert_inside(&geom, 3031, [-180.0, -80.5, -179.0, -80.25]);
    let pm = mask(&geom, Some(&epsg(3031)));
    let [w, _, e, _] = pm.bbox;
    assert!(w > 174.0 && w < 180.0 && e > 180.0 && e < 186.0, "{w} {e}");
}

#[test]
fn projected_polygons_around_a_pole() {
    for x1 in [1e5, 1.1e5] {
        let geom = ZoneGeometry::Polygon(vec![rect(-1e5, -1e5, x1, 1e5)]);
        assert_inside(&geom, 3413, [0.0, 89.0, 1.0, 89.75]);
        // Towards the middle of a side the zone ends 1e5 m from the pole, near 89.08°.
        for west in [0.0, 179.5, -180.0, 359.0, -45.5] {
            assert_inside(&geom, 3413, [west, 89.1, west + 1.0, 89.75]);
            assert_inside(&geom, 3413, [west, 89.1, west + 1.0, 90.0]);
            assert_inside(&geom, 3031, [west, -89.75, west + 1.0, -89.1]);
            assert_inside(&geom, 3031, [west, -90.0, west + 1.0, -89.1]);
        }
        let pm = mask(&geom, Some(&epsg(3031)));
        let wgs = CrsModel::WGS84;
        let edge = epsg(3031).to_lonlat_deg_raw(0.0, 1e5).1;
        let s = stats(&pm, &wgs, [0.0, -89.75, 1.0, -89.0], &[7.0], false);
        // The side is no parallel, but strays from one by only 1e-4° within a degree.
        let count = s["count"].as_f64().unwrap();
        assert!((count - (89.75 + edge) / 0.75).abs() < 2e-4, "{count}");
        let mut reversed = rect(-1e5, -1e5, x1, 1e5);
        reversed.reverse();
        let geom = ZoneGeometry::Polygon(vec![reversed]);
        assert_inside(&geom, 3413, [0.0, 89.0, 1.0, 89.75]);
        assert_inside(&geom, 3031, [0.0, -89.75, 1.0, -89.1]);
    }
}

#[test]
fn polar_cap_area_on_global_grids() {
    // Ground area of the cap, from the same polygon on its own equal-area plane (EPSG:6931).
    let crs = epsg(6931);
    let geom = ZoneGeometry::Polygon(vec![
        rect(-9e5, -7e5, 8e5, 6e5),
        rect(-1e5, -1e5, 2e5, 3e5),
        rect(-5e5, 3.5e5, -4e5, 5e5),
    ]);
    let exact = 17e5 * 13e5 - 3e5 * 4e5 - 1e5 * 1.5e5;
    let pm = mask(&geom, Some(&crs));
    for bbox in [
        [-180.0, 70.0, 180.0, 90.0],
        [0.0, 70.0, 360.0, 90.0],
        [-180.5, 70.0, 179.5, 90.0],
    ] {
        let cells = coverage(&pm, &CrsModel::WGS84, bbox, 360, 40);
        let area: f64 = cells.iter().map(|c| c.1).sum();
        assert!(
            (area / exact - 1.0).abs() < 1e-5,
            "{bbox:?}: {}",
            area / exact
        );
        assert!(cells.iter().all(|c| c.0 <= 1.0 + 1e-9));
    }
}

/// An asymmetric cap, a cap with a hole around the pole and more beside it, overlapping parts,
/// and edges and a vertex at or next to the pole.
fn polar_shapes() -> Vec<Vec<Vec<Ring>>> {
    let s = 3e5;
    vec![
        vec![vec![rect(-9. * s, -7. * s, 8. * s, 6. * s)]],
        vec![vec![
            rect(-9. * s, -9. * s, 9. * s, 9. * s),
            circle(0.5 * s, 0., 2. * s),
            circle(0., -5. * s, 1.5 * s),
            circle(0., 5. * s, 1.5 * s),
            circle(5. * s, 5. * s, 1.5 * s),
        ]],
        vec![
            vec![
                rect(-3. * s, -9. * s, 3. * s, -2. * s),
                circle(0., -5. * s, s),
            ],
            vec![rect(-4. * s, 2. * s, 2. * s, 9. * s)],
            vec![rect(-4. * s, s, 9. * s, 4. * s)],
        ],
        vec![vec![rect(-6. * s, 0., 6. * s, 8. * s)]],
        vec![vec![vec![[0., 0.], [8. * s, s], [s, 9. * s], [0., 0.]]]],
        vec![vec![rect(-6. * s, -8. * s, 6. * s, -1e-3)]],
    ]
}

#[test]
fn north_polar_coverage_matches_samples() {
    for polygons in polar_shapes() {
        check_against_samples(3413, polygons, &CrsModel::WGS84, [60.0, 90.0]);
    }
}

#[test]
fn south_polar_coverage_matches_samples() {
    for polygons in polar_shapes() {
        check_against_samples(3031, polygons, &CrsModel::WGS84, [-90.0, -60.0]);
    }
}

#[test]
fn nad27_polar_coverage_matches_samples() {
    for polygons in polar_shapes() {
        check_against_samples(3413, polygons, &epsg(4267), [60.0, 90.0]);
    }
}

#[test]
fn utm_coverage_across_the_antimeridian_matches_samples() {
    let hole = circle(166e3, 7.5e6, 5e4);
    let zone = vec![vec![rect(1e5, 7e6, 7e5, 8e6), hole]];
    check_against_samples(32601, zone, &CrsModel::WGS84, [60.0, 75.0]);
}

#[test]
fn oblique_coverage_around_the_pole_matches_samples() {
    let zone = vec![vec![rect(3e6, 4e6, 6e6, 9e6)]];
    check_against_samples(3035, zone, &CrsModel::WGS84, [45.0, 90.0]);
}

#[test]
fn world_wide_mercator_coverage_matches_samples() {
    let x = 20037508.342789244;
    let zone = vec![vec![rect(-x, 0., x, 1e7)]];
    check_against_samples(3857, zone, &CrsModel::WGS84, [-20.0, 80.0]);
}

#[test]
fn ring_around_both_poles_covers_what_it_encloses() {
    let src = equatorial_laea(0.0);
    let pm = mask(
        &ZoneGeometry::Polygon(vec![circle(0., 0., 1.2e7)]),
        Some(&src),
    );
    assert_eq!(pm.bbox, [-180.0, -90.0, 180.0, 90.0]);
    let row = |south: f64| -> Vec<f64> {
        let cells = coverage(
            &pm,
            &CrsModel::WGS84,
            [-180.0, south, 180.0, south + 5.0],
            36,
            1,
        );
        cells.iter().map(|c| c.0).collect()
    };
    assert!(
        row(85.0)
            .iter()
            .chain(&row(-90.0))
            .all(|c| (c - 1.0).abs() < 1e-9)
    );
    let equator = row(0.0);
    assert!(equator[0] == 0.0 && equator[35] == 0.0);
    assert!(equator[8..28].iter().all(|c| (c - 1.0).abs() < 1e-9));
}

#[test]
fn projected_lines_cross_the_antimeridian_and_the_pole() {
    let wgs = CrsModel::WGS84;
    let crs = epsg(3031);
    let line = ZoneGeometry::LineString(vec![[-1e5, -1.05e6], [1e5, -1.05e6]]);
    let pm = mask(&line, Some(&crs));
    let s = stats(&pm, &wgs, [170.0, -85.0, 190.0, -75.0], &[7.0], false);
    // The line is some 2 % longer on the plane, whose scale is true at 71° S.
    let length = s["length"].as_f64().unwrap();
    assert!((2.0e5..2.1e5).contains(&length), "{length}");
    let touched = pm.rasterize_all_touched_in_crs(36, 1, [-180.0, -85.0, 180.0, -75.0], &wgs);
    let on: Vec<_> = (0..36).filter(|&i| touched[i]).collect();
    assert_eq!(on, [0, 35]);
    // Through the pole: down one meridian and up the opposite one.
    let line = ZoneGeometry::LineString(vec![[1e6, 1e6], [-1e6, -1e6]]);
    let pm = mask(&line, Some(&crs));
    let touched = pm.rasterize_all_touched_in_crs(8, 1, [-170.0, -90.0, 190.0, -80.0], &wgs);
    assert_eq!(touched.iter().filter(|&&t| t).count(), 2);
}

#[test]
fn burned_zones_share_one_burner() {
    // Lifted and plain zones in turn keep their order, ids and holes.
    let src = epsg(3413);
    let zones = [
        ZoneFeature::new(ZoneGeometry::Polygon(vec![rect(5e5, -8e5, 6e5, -7e5)])),
        ZoneFeature::new(ZoneGeometry::Polygon(vec![
            rect(-4e5, -4e5, 4e5, 4e5),
            circle(0., 0., 2e5),
        ])),
        ZoneFeature::new(ZoneGeometry::Polygon(vec![rect(-1e6, -1e6, 1e6, 1e6)])),
    ];
    let bbox = [-180.0, 80.0, 180.0, 90.0];
    let burned = burn_zones_to_grid(
        &CrsModel::WGS84,
        affine(bbox, 72, 20),
        72,
        20,
        &zones,
        &src,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::First,
        },
    )
    .unwrap();
    let BurnedLabels::U32 { data, .. } = burned else {
        panic!("instance ids are u32");
    };
    let row = |lat: f64| {
        let r = ((90.0 - lat) / 0.5) as usize;
        &data[r * 72..(r + 1) * 72]
    };
    assert!(row(89.75).iter().all(|&v| v == 3));
    assert!(row(87.25).iter().all(|&v| v == 2));
    assert!(row(83.25).iter().all(|&v| v == 3));
    assert!(data.contains(&1));
}

fn equatorial_laea(lon0: f64) -> CrsModel {
    let plane = LambertAzimuthalEqualArea::new(Ellipsoid::WGS84, 0.0, lon0, 0.0, 0.0);
    CrsModel::new(Projection::Laea(plane))
}

/// Check the global 1° grid against the distance of each cell centre from the plane's origin.
fn assert_centres(pm: &PolygonMask, src: &CrsModel, inside: impl Fn(f64) -> bool) {
    let cells = coverage(pm, &CrsModel::WGS84, [-180., -90., 180., 90.], 360, 180);
    let mut mixed = [0, 0];
    for (i, &(c, _)) in cells.iter().enumerate() {
        let (lon, lat) = (i as f64 % 360.0 - 179.5, 89.5 - (i / 360) as f64);
        let (x, y) = src.from_lonlat_deg_raw(lon, lat);
        let r = x.hypot(y);
        // Leave out the cells an edge may cross. A degree is up to some 400 km near the rim.
        if [1.1e7, 1.2e7, 1.25e7].iter().any(|b| (r - b).abs() < 4e5) {
            continue;
        }
        let expected = if inside(r) { 1.0 } else { 0.0 };
        mixed[usize::from(inside(r))] += 1;
        assert!((c - expected).abs() < 1e-9, "({lon}, {lat}): {c}");
        assert_eq!(pm.contains(lon, lat), inside(r), "({lon}, {lat})");
    }
    assert!(mixed[1] > 1000 && (mixed[0] > 1000 || inside(0.0)));
}

#[test]
fn ring_around_both_poles_far_from_the_cut_is_detected() {
    // Its boundary stays near Greenwich, on the far side of the plane.
    let src = equatorial_laea(180.0);
    let ring = circle(0., 0., 1.25e7);
    for &[x, y] in &ring {
        let (lon, lat) = src.to_lonlat_deg_raw(x, y);
        assert!(lon.abs() < 30.0 && lat.abs() < 80.0);
    }
    let geom = ZoneGeometry::Polygon(vec![ring]);
    let pm = mask(&geom, Some(&src));
    assert_eq!(pm.bbox, [-180.0, -90.0, 180.0, 90.0]);
    assert_centres(&pm, &src, |r| r < 1.25e7);
    let zero = coverage(&pm, &CrsModel::WGS84, [-1., -1., 1., 1.], 1, 1);
    assert_eq!(zero[0].0, 0.0);
    // The burner decides by itself.
    let burned = burn_zones_to_grid(
        &CrsModel::WGS84,
        affine([-180., -90., 180., 90.], 36, 18),
        36,
        18,
        &[ZoneFeature::new(geom)],
        &src,
        BurnMode::InstanceId {
            all_touched: false,
            merge: BurnMerge::First,
        },
    )
    .unwrap();
    let BurnedLabels::U32 { data, .. } = burned else {
        panic!("instance ids are u32");
    };
    assert_eq!((data[0], data[9 * 36 + 2], data[17 * 36]), (1, 1, 1));
}

#[test]
fn hole_around_both_poles_leaves_an_annulus() {
    for lon0 in [0.0, 180.0, 90.0] {
        let src = equatorial_laea(lon0);
        let geom = ZoneGeometry::Polygon(vec![circle(0., 0., 1.2e7), circle(0., 0., 1.1e7)]);
        let pm = mask(&geom, Some(&src));
        assert!(!pm.contains(lon0, 0.0));
        assert_centres(&pm, &src, |r| (1.1e7..1.2e7).contains(&r));
        // The plane is equal-area, so the ground area is that of the polygons.
        let n = 48.0;
        let unit = 0.5 * n * (std::f64::consts::TAU / n).sin();
        let exact = unit * (1.2e7f64.powi(2) - 1.1e7f64.powi(2));
        let cells = coverage(&pm, &CrsModel::WGS84, [-180., -90., 180., 90.], 360, 180);
        let area: f64 = cells.iter().map(|c| c.1).sum();
        assert!(
            (area / exact - 1.0).abs() < 1e-4,
            "{lon0}: {}",
            area / exact
        );
    }
    // One more hole, in the band itself.
    let src = equatorial_laea(0.0);
    let rings = vec![
        circle(0., 0., 1.2e7),
        circle(1.15e7, 0., 2e5),
        circle(0., 0., 1.1e7),
    ];
    let pm = mask(&ZoneGeometry::Polygon(rings), Some(&src));
    let covered = |x: f64, y: f64| {
        let (lon, lat) = src.to_lonlat_deg_raw(x, y);
        let d = 1e-3;
        let cell = [lon - d, lat - d, lon + d, lat + d];
        coverage(&pm, &CrsModel::WGS84, cell, 1, 1)[0].0
    };
    assert_eq!(covered(1.15e7, 0.0), 0.0);
    for (x, y) in [(-1.15e7, 0.0), (0.0, 1.15e7), (0.0, -1.15e7)] {
        assert!((covered(x, y) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn finely_drawn_polar_rings_are_valid() {
    let crs = epsg(3413);
    let r = 1e6;
    let ring = |n: usize| -> Ring {
        (0..n)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / n as f64;
                [r * a.cos(), r * a.sin()]
            })
            .collect()
    };
    let lat = crs.to_lonlat_deg_raw(r, 0.0).1;
    // The last leaves no room for the vertices that close the cap.
    for n in [40_000, cogzilla_zonal::MAX_POLYGON_VERTICES] {
        let geom = ZoneGeometry::Polygon(vec![ring(n)]);
        let pm = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&crs))
            .unwrap()
            .0;
        let covered = |dst: &CrsModel, bbox: [f64; 4]| {
            let desc = GridDesc {
                width: 40,
                height: 40,
                pixel_to_crs: affine(bbox, 40, 40),
                gcp_poly: None,
            };
            let projected = project_mask_to_grid(&pm, dst, &desc, dst.is_geographic()).unwrap();
            let cells = projected.coverage_with_limit(1600).unwrap();
            cells.sum() / 1600.0
        };
        let count = covered(&crs, [-r, -r, r, r]);
        assert!(
            (count - std::f64::consts::FRAC_PI_4).abs() < 1e-7,
            "{count}"
        );
        for grid in [
            [-180., 60., 180., 90.],
            [0., 60., 360., 90.],
            [10., 60., 11., 90.],
        ] {
            let count = covered(&CrsModel::WGS84, grid);
            assert!((count - (90.0 - lat) / 30.0).abs() < 1e-6, "{n}: {count}");
        }
        // Statistics with ground areas, on a few cells at the edge and beside the pole.
        let edge = stats(&pm, &crs, [r - 5e3, 0., r + 5e3, 1e3], &[7.0; 10], true);
        assert!(
            (edge["count"].as_f64().unwrap() - 5.0).abs() < 1e-2,
            "{edge}"
        );
        let inner = stats(&pm, &CrsModel::WGS84, [0., 89., 1., 89.75], &[7.0], true);
        close(&inner["count"], 1.0);
        close(&inner["mean"], 7.0);
        assert!(pm.contains(0.0, 90.0));
    }
}

#[test]
fn collinear_source_rings_are_rejected() {
    let line: Ring = vec![[0., 0.], [1e5, 1e5], [2e5, 2e5], [0., 0.]];
    let slanted: Ring = [0.1, 0.7, 0.3, 0.1]
        .iter()
        .map(|t| [1e6 + 3e5 * t, -2e6 + 1e5 * t])
        .collect();
    let square = rect(-1e5, -1e5, 1e5, 1e5);
    for code in [3413, 3031, 32601, 3857] {
        let crs = epsg(code);
        for geom in [
            ZoneGeometry::Polygon(vec![line.clone()]),
            ZoneGeometry::Polygon(vec![slanted.clone()]),
            ZoneGeometry::MultiPolygon(vec![vec![square.clone()], vec![line.clone()]]),
            ZoneGeometry::Polygon(vec![square.clone(), line.clone()]),
        ] {
            let a = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&crs));
            let b = PolygonMask::from_geojson_in_crs(&geom.to_geojson(), Some(&crs));
            for err in [a.unwrap_err(), b.unwrap_err()] {
                assert!(err.to_string().contains("degenerate"), "{err}");
            }
        }
    }
    // The signed area of a bow-tie is zero too, but it has two lobes.
    let tie = vec![[0., 0.], [1e5, 1e5], [1e5, 0.], [0., 1e5], [0., 0.]];
    let pm = mask(&ZoneGeometry::Polygon(vec![tie]), Some(&epsg(3413)));
    let s = stats(&pm, &epsg(3413), [0., 0., 1e5, 1e5], &[7.0], false);
    close(&s["count"], 0.5);
}

#[test]
fn contains_treats_both_poles_alike() {
    for (code, pole) in [(3413, 90.0), (3031, -90.0)] {
        let crs = epsg(code);
        let square = rect(-1e6, -1e6, 1e6, 1e6);
        let cap = mask(&ZoneGeometry::Polygon(vec![square.clone()]), Some(&crs));
        let holed = ZoneGeometry::Polygon(vec![square, circle(0., 0., 5e5)]);
        let holed = mask(&holed, Some(&crs));
        for lon in [0.0, -180.0, 180.0, 47.0, 300.0] {
            assert!(cap.contains(lon, pole) && !holed.contains(lon, pole));
            assert!(!cap.contains(lon, -pole) && !holed.contains(lon, -pole));
            // Some 7° from the pole, between the hole and the sides.
            assert!(cap.contains(lon, pole * 83.0 / 90.0));
            assert!(holed.contains(lon, pole * 83.0 / 90.0));
        }
    }
    let plain = ZoneGeometry::Polygon(vec![rect(-180., -90., 180., 90.)]);
    let plain = mask(&plain, None);
    assert!(plain.contains(5.0, 90.0) && plain.contains(5.0, -90.0));
}

#[test]
fn geographic_gcp_grids_wrap() {
    // `w` columns over the longitudes [west, west + width] and 20 rows over about [10, -10],
    // which bulge by two rows: an affine fit would not be a warp.
    let check = |pm: &PolygonMask, crs: &CrsModel, west: f64, width: f64, w: u32, on: &[f64]| {
        let mut ties = Vec::new();
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for v in [0.0, 0.5, 1.0] {
                let (col, row) = (u * f64::from(w), v * 20.0 + 8.0 * u * (1.0 - u));
                ties.extend([col, row, 0.0, west + u * width, 10.0 - v * 20.0, 0.0]);
            }
        }
        let fit = fit_gcps(&ties, false).unwrap();
        let poly = fit.poly().unwrap();
        let desc = GridDesc {
            width: w,
            height: 20,
            pixel_to_crs: affine([0., 0., 1., 1.], 1, 1),
            gcp_poly: Some(poly),
        };
        let projected = project_mask_to_grid(pm, crs, &desc, true).unwrap();
        let total = projected.area_px();
        let ground = GroundMapping::Gcp { crs, poly };
        let geom = ZonalGeom::new(projected, ground, Coverage::DEFAULT_MAX_CELLS).unwrap();
        let mut row = vec![0.0; w as usize];
        let win = geom.window();
        assert_eq!((win.row0, win.height), (0, 20));
        for (i, c) in geom.coverage().as_slice()[..win.width].iter().enumerate() {
            row[win.col0 + i] = *c;
        }
        for (i, (got, want)) in row.iter().zip(on).enumerate() {
            assert!((got - want).abs() < 1e-3, "column {i}: {got} != {want}");
        }
        // Each part counts once, also those outside the grid.
        assert!((geom.total_area_px().unwrap() - total).abs() < 1e-6);
        total
    };
    let wgs = CrsModel::WGS84;
    let merc = epsg(3857);
    let (x, y) = merc.from_lonlat_deg_raw(2.0, 14.0);
    let across_zero = ZoneGeometry::Polygon(vec![rect(-x, -y, x, y)]);
    let up_to_180 = {
        let x180 = merc.from_lonlat_deg_raw(180.0, 0.0).0;
        ZoneGeometry::Polygon(vec![rect(x180 - x, -y, x180, y)])
    };
    let mut ends = vec![0.0; 360];
    for i in [0, 1, 358, 359] {
        ends[i] = 1.0;
    }
    let total = check(&mask(&across_zero, Some(&merc)), &wgs, 0., 360., 360, &ends);
    assert!((total - 112.0).abs() < 1e-3, "{total}");
    // Plain and datum-shifted geographic sources go the same way.
    let degrees = ZoneGeometry::Polygon(vec![rect(-2., -14., 2., 14.)]);
    check(&mask(&degrees, None), &wgs, 0., 360., 360, &ends);
    check(
        &mask(&degrees, Some(&epsg(4267))),
        &epsg(4267),
        0.,
        360.,
        360,
        &ends,
    );
    // A regional grid across ±180° written from 170°, and one that needs no copies.
    let west_half = mask(&up_to_180, Some(&merc));
    let mut on = vec![0.0; 20];
    (on[8], on[9]) = (1.0, 1.0);
    check(&west_half, &wgs, 170., 20., 20, &on);
    check(&west_half, &wgs, -190., 20., 20, &on);
    let mut on = vec![0.0; 20];
    on[8..12].fill(1.0);
    check(&mask(&across_zero, Some(&merc)), &wgs, -10., 20., 20, &on);
}

#[test]
fn geographic_sources_share_the_bounds_of_wgs84() {
    let wgs = CrsModel::WGS84;
    let nad27 = epsg(4267);
    for ring in [
        rect(718., 50., 722., 52.),
        rect(-361., 50., -350., 52.),
        rect(10., 89., 12., 91.),
    ] {
        let geom = ZoneGeometry::Polygon(vec![ring]);
        for crs in [&wgs, &nad27] {
            for err in [
                PolygonMask::from_zone_geometry_in_crs(&geom, Some(crs)).unwrap_err(),
                PolygonMask::from_geojson_in_crs(&geom.to_geojson(), Some(crs)).unwrap_err(),
            ] {
                assert!(matches!(err, cogzilla_zonal::ZonalError::InvalidInput(_)));
            }
        }
    }
    let point = ZoneGeometry::Point([720.0, 10.0]);
    assert!(PolygonMask::from_zone_geometry_in_crs(&point, Some(&nad27)).is_err());
    let geom = ZoneGeometry::Polygon(vec![rect(178., 50., 182., 52.)]);
    let pm = mask(&geom, Some(&nad27));
    assert!((pm.bbox[2] - pm.bbox[0] - 4.0).abs() < 0.01);
    assert!(pm.contains(179.0, 51.0) && pm.contains(-179.0, 51.0) && !pm.contains(0.0, 51.0));
}

#[test]
fn contains_follows_web_mercator_past_the_antimeridian() {
    let merc = epsg(3857);
    let per_degree = merc.from_lonlat_deg_raw(1.0, 0.0).0;
    // Across ±180° on either side of the map, and wholly past its edge.
    for (west, east) in [
        (178.0, 182.0),
        (-182.0, -178.0),
        (181.5, 183.0),
        (365.0, 370.0),
    ] {
        let zone = rect(west * per_degree, -1e6, east * per_degree, 1e6);
        let pm = mask(&ZoneGeometry::Polygon(vec![zone]), Some(&merc));
        for i in 0..720 {
            let lon = -179.75 + 0.5 * f64::from(i);
            let inside = [-360.0, 0.0, 360.0, 720.0]
                .iter()
                .any(|turn| (west..east).contains(&(lon + turn)));
            assert_eq!(pm.contains(lon, 0.0), inside, "{lon} in {west}..{east}");
        }
        assert!(!pm.contains(0.5 * (west + east), 10.0));
    }
    let zone = rect(178.0 * per_degree, -1e6, 182.0 * per_degree, 1e6);
    let pm = mask(&ZoneGeometry::Polygon(vec![zone]), Some(&merc));
    assert!(pm.contains(179.0, 0.0) && pm.contains(-179.0, 0.0) && pm.contains(181.0, 0.0));
    assert!(!pm.contains(177.0, 0.0) && !pm.contains(-177.0, 0.0) && !pm.contains(0.0, 0.0));
    let grid = [177.0, -5.0, 183.0, 5.0];
    let s = stats(&pm, &CrsModel::WGS84, grid, &[1.0, 7.0, 3.0], false);
    close(&s["count"], 2.0);
}

#[test]
fn meridional_lines_wrap_on_gcp_grids() {
    let mut ties = Vec::new();
    for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
        for v in [0.0, 0.5, 1.0] {
            let (col, row) = (u * 360.0, v * 20.0 + 8.0 * u * (1.0 - u));
            ties.extend([col, row, 0.0, u * 360.0, 10.0 - v * 20.0, 0.0]);
        }
    }
    let fit = fit_gcps(&ties, false).unwrap();
    let poly = fit.poly().unwrap();
    let desc = GridDesc {
        width: 360,
        height: 20,
        pixel_to_crs: affine([0., 0., 1., 1.], 1, 1),
        gcp_poly: Some(poly),
    };
    let wgs = CrsModel::WGS84;
    let line_length = |lons: [f64; 2]| {
        let line = ZoneGeometry::LineString(vec![[lons[0], -5.], [lons[1], 5.]]);
        let projected = project_mask_to_grid(&mask(&line, None), &wgs, &desc, true).unwrap();
        let ground = GroundMapping::Gcp { crs: &wgs, poly };
        let geom = ZonalGeom::new(projected, ground, Coverage::DEFAULT_MAX_CELLS).unwrap();
        let win = geom.window();
        let length: f64 = geom.line_lengths_m().unwrap().iter().sum();
        (win.col0, win.width, length)
    };
    // 10° of meridian about the equator.
    let (col, width, length) = line_length([-0.5, -0.5]);
    assert_eq!((col, width), (359, 1));
    assert!((length - 1_105_854.8).abs() < 200.0, "{length}");
    // One that needs no shift, and an oblique one cut at Greenwich, keep their lengths.
    assert!((line_length([20.5, 20.5]).2 - length).abs() < 200.0);
    let (_, width, oblique) = line_length([-0.5, 0.5]);
    assert_eq!(width, 360);
    assert!(
        (oblique - length.hypot(111_300.0)).abs() < 300.0,
        "{oblique}"
    );
}

#[test]
fn collinear_rings_are_rejected_in_every_geographic_crs() {
    let line: Ring = vec![[0., 0.], [1., 1.], [2., 2.], [0., 0.]];
    let square = rect(10., 10., 12., 12.);
    let (wgs, nad27) = (CrsModel::WGS84, epsg(4267));
    for geom in [
        ZoneGeometry::Polygon(vec![line.clone()]),
        ZoneGeometry::MultiPolygon(vec![vec![square.clone()], vec![line.clone()]]),
        ZoneGeometry::Polygon(vec![square.clone(), line]),
    ] {
        for crs in [None, Some(&wgs), Some(&nad27)] {
            let mut errors = vec![
                PolygonMask::from_zone_geometry_in_crs(&geom, crs).unwrap_err(),
                PolygonMask::from_geojson_in_crs(&geom.to_geojson(), crs).unwrap_err(),
            ];
            if crs.is_none() {
                errors.push(PolygonMask::from_geojson(&geom.to_geojson()).unwrap_err());
                errors.push(PolygonMask::from_zone_geometry(&geom).unwrap_err());
                let mut legacy = geom.to_geojson();
                legacy["crs"] = json!({"type": "name", "properties": {"name": "EPSG:4326"}});
                errors.push(PolygonMask::from_geojson_in_crs(&legacy, None).unwrap_err());
            }
            for err in errors {
                assert!(err.to_string().contains("degenerate"), "{err}");
            }
        }
    }
    mask(&ZoneGeometry::Polygon(vec![square]), None);
}

#[test]
fn holes_on_the_antimeridian_stay_whole_at_the_ring_limit() {
    let crs = epsg(3413);
    // Small diamonds in a row along the antimeridian, each of which it cuts in two.
    let (ux, uy) = {
        let (x, y) = crs.from_lonlat_deg_raw(180.0, 80.0);
        (x / x.hypot(y), y / x.hypot(y))
    };
    let (n, side, d) = (2048, 2.5e6, 400.0);
    let mut rings = vec![rect(-side, -side, side, side)];
    let diamonds: Vec<Vec<[f64; 2]>> = (0..n)
        .map(|i| {
            let r = 1e5 + 1e3 * f64::from(i);
            let (x, y) = (r * ux, r * uy);
            vec![[x - d, y], [x, y - d], [x + d, y], [x, y + d], [x - d, y]]
        })
        .collect();
    rings.extend(diamonds.iter().cloned());
    let holes = f64::from(n) * 2.0 * d * d;
    let pm = mask(&ZoneGeometry::Polygon(rings), Some(&crs));
    assert_eq!(pm.polygons().len(), 1);
    assert_eq!(pm.polygons()[0].len(), 2049);
    let grid = GridDesc {
        width: 50,
        height: 50,
        pixel_to_crs: affine([-side, -side, side, side], 50, 50),
        gcp_poly: None,
    };
    let cells = project_mask_to_grid(&pm, &crs, &grid, false).unwrap();
    let covered = cells.coverage_with_limit(2500).unwrap().sum() * 1e10;
    assert!((covered / (4.0 * side * side - holes) - 1.0).abs() < 1e-9);
    let (x, y) = ((1e5 + 5e3) * ux, (1e5 + 5e3) * uy);
    let s = stats(&pm, &crs, [x - d, y - d, x + d, y + d], &[7.0], true);
    assert!((s["count"].as_f64().unwrap() - 0.5).abs() < 1e-6, "{s}");
    let wgs = CrsModel::WGS84;
    for bbox in [
        pm.bbox,
        pm.bbox_in_crs(&wgs).unwrap(),
        pm.densified_bbox_in_crs(&wgs).unwrap(),
    ] {
        assert_eq!([bbox[0], bbox[2], bbox[3]], [-180.0, 180.0, 90.0]);
        assert!(bbox[1] > 55.0 && bbox[1] < 60.0);
    }
    assert!(pm.contains(0.0, 90.0) && pm.contains(0.0, 80.0));
    let hole = crs.to_lonlat_deg_raw(x, y);
    assert!(!pm.contains(hole.0, hole.1));
    let far = 1e5 + 1e3 * f64::from(n) + 5e3;
    let outside = crs.to_lonlat_deg_raw(far * ux, far * uy);
    assert!(pm.contains(outside.0, outside.1) && pm.contains(-outside.0, outside.1));

    // Grids of all conventions leave out the holes, which take a little of the cells beside 180°.
    let on = |bbox: [f64; 4], w: u32, h: u32| {
        let desc = GridDesc {
            width: w,
            height: h,
            pixel_to_crs: affine(bbox, w, h),
            gcp_poly: None,
        };
        let projected = project_mask_to_grid(&pm, &wgs, &desc, true).unwrap();
        assert_eq!(
            projected.window().map(|w| (w.width, w.height)),
            Some((w as usize, h as usize))
        );
        projected.coverage_with_limit(1 << 20).unwrap()
    };
    // A row that holds many holes.
    let lat = crs.to_lonlat_deg_raw(2e6 * ux, 2e6 * uy).1;
    let (south, north) = (lat, lat + 1.0);
    for west in [-180.0, 0.0, -360.0, 179.0] {
        let (width, w) = if west == 179.0 {
            (2.0, 2)
        } else {
            (360.0, 360)
        };
        let cover = on([west, south, west + width, north], w, 1);
        let gone: Vec<_> = cover
            .iter()
            .enumerate()
            .filter(|(_, c)| **c < 1.0 - 1e-6)
            .map(|(i, _)| west + i as f64)
            .collect();
        let beside: &[f64] = match west {
            -180.0 => &[-180.0, 179.0],
            0.0 => &[179.0, 180.0],
            -360.0 => &[-181.0, -180.0],
            _ => &[179.0, 180.0],
        };
        assert_eq!(gone, beside);
        // The same area on either side, as each hole is symmetric about its centre.
        let lost: Vec<f64> = cover
            .iter()
            .map(|c| 1.0 - c)
            .filter(|c| *c > 1e-6)
            .collect();
        assert!((lost[0] - lost[1]).abs() < 1e-3 * lost[0], "{lost:?}");
        assert!((1e-3..0.1).contains(&lost[0]), "{lost:?}");
        assert!(cover.iter().all(|&c| c <= 1.0 + 1e-9));
    }
    // Cells inside one hole, on either side of its middle.
    let (_, y0) = hole;
    let (dx, dy) = (1e-3, 1e-4);
    for middle in [180.0, -180.0] {
        for bbox in [
            [middle - dx, y0 - dy, middle, y0 + dy],
            [middle, y0 - dy, middle + dx, y0 + dy],
        ] {
            assert_eq!(pm.rasterize_all_touched_in_crs(1, 1, bbox, &wgs), [false]);
            close(&stats(&pm, &wgs, bbox, &[7.0], false)["count"], 0.0);
        }
    }
    let global = [-180.0, 60.0, 180.0, 90.0];
    let touched = pm.rasterize_all_touched_in_crs(360, 30, global, &wgs);
    // The square reaches 60° only at its corners, the middles of its sides 67°.
    for (i, &touched) in touched.iter().enumerate() {
        let (west, north) = ((i % 360) as f64 - 180.0, 90.0 - (i / 360) as f64);
        let nearest = (0..121)
            .map(|k| {
                let (u, v) = (f64::from(k % 11) / 10.0, f64::from(k / 11) / 10.0);
                let (x, y) = crs.from_lonlat_deg_raw(west + u, north - v);
                x.abs().max(y.abs()) / side
            })
            .fold(f64::INFINITY, f64::min);
        assert!(touched || nearest >= 1.0, "{west} {north}");
        assert!(!touched || nearest < 1.01, "{west} {north}");
    }
    // Columns as narrow as a hole: the outermost lie wholly in one, the next ones do not.
    let row = [-180.0, y0 - dy, 180.0, y0 + dy];
    let touched = pm.rasterize_all_touched_in_crs(72_000, 1, row, &wgs);
    assert!(!touched[0] && !touched[71_999] && touched[36_000]);
    assert_eq!(touched.iter().filter(|&&t| !t).count() % 2, 0);
    let s = stats(&pm, &wgs, row, &vec![7.0; 72_000], false);
    let count = s["count"].as_f64().unwrap();
    assert!(count < 72_000.0 - 2.0 && count > 71_000.0, "{count}");
    let s = stats(&pm, &wgs, global, &vec![7.0; 360], true);
    close(&s["mean"], 7.0);
    // Areas in square degrees, from the source geometry.
    let steps = 36_000;
    let square: f64 = (0..steps)
        .map(|i| {
            let lon = (f64::from(i) + 0.5) * 360.0 / f64::from(steps) - 180.0;
            let (x, y) = crs.from_lonlat_deg_raw(lon, 80.0);
            let scale = side / x.abs().max(y.abs());
            let south = crs.to_lonlat_deg_raw(x * scale, y * scale).1;
            (90.0 - south.max(60.0)) * 360.0 / f64::from(steps)
        })
        .sum();
    let holes: f64 = diamonds
        .iter()
        .map(|ring| {
            let at = |[x, y]: [f64; 2]| {
                let (lon, lat) = crs.to_lonlat_deg_raw(x, y);
                (lon.rem_euclid(360.0) - 180.0, lat - 80.0)
            };
            let twice: f64 = ring
                .windows(2)
                .map(|e| (at(e[0]), at(e[1])))
                .map(|(a, b)| a.0 * b.1 - b.0 * a.1)
                .sum();
            0.5 * twice.abs()
        })
        .sum();
    let count = s["count"].as_f64().unwrap();
    // Edges are followed to 1e-5 of a cell in each column, far less than the holes take.
    let tolerance = 360.0 * 1e-5;
    assert!(holes / 30.0 > 4.0 * tolerance);
    let expected = (square - holes) / 30.0;
    assert!((count - expected).abs() < tolerance, "{count} {expected}");
}

#[test]
fn holes_across_every_meridian_report_the_ring_limit() {
    // Rows of long holes, so that any cut splits some, and as many rings as the engine takes.
    let crs = epsg(3413);
    let at = |lon: f64, lat: f64| {
        let (x, y) = crs.from_lonlat_deg_raw(lon, lat);
        [x, y]
    };
    let mut rings = vec![rect(-2.5e6, -2.5e6, 2.5e6, 2.5e6)];
    for i in 0..4095 {
        let lon = f64::from(i) * 0.7;
        let lat = 70.0 + f64::from(i) * 0.004;
        rings.push(vec![
            at(lon, lat),
            at(lon + 1.0, lat),
            at(lon + 1.0, lat + 1e-3),
            at(lon, lat + 1e-3),
            at(lon, lat),
        ]);
    }
    let geom = ZoneGeometry::Polygon(rings);
    let err = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&crs)).unwrap_err();
    assert!(matches!(
        err,
        cogzilla_zonal::ZonalError::GeometryTooComplex { .. }
    ));
}

#[test]
fn holes_on_both_ends_of_a_gcp_grid_stay_within_the_ring_limit() {
    let crs = epsg(3413);
    let (ux, uy) = {
        let (x, y) = crs.from_lonlat_deg_raw(180.0, 80.0);
        (x / x.hypot(y), y / x.hypot(y))
    };
    let (n, d) = (2048, 400.0);
    let diamond = |i: i32| {
        let r = 1e5 + 1e3 * f64::from(i);
        let (x, y) = (r * ux, r * uy);
        vec![[x - d, y], [x, y - d], [x + d, y], [x, y + d], [x - d, y]]
    };
    let zone = |holes: std::ops::Range<i32>| {
        let mut rings = vec![rect(-4e6, -4e6, 4e6, 4e6)];
        rings.extend(holes.map(diamond));
        mask(&ZoneGeometry::Polygon(rings), Some(&crs))
    };
    // About 60° to 90° N, bulging by two rows.
    for west in [-180.0, 0.0] {
        let mut ties = Vec::new();
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for v in [0.0, 0.5, 1.0] {
                let (col, row) = (u * 360.0, v * 30.0 + 8.0 * u * (1.0 - u));
                ties.extend([col, row, 0.0, west + u * 360.0, 90.0 - v * 30.0, 0.0]);
            }
        }
        let fit = fit_gcps(&ties, false).unwrap();
        let desc = GridDesc {
            width: 360,
            height: 30,
            pixel_to_crs: affine([0., 0., 1., 1.], 1, 1),
            gcp_poly: Some(fit.poly().unwrap()),
        };
        let coverage = |pm: &PolygonMask| {
            let projected = project_mask_to_grid(pm, &CrsModel::WGS84, &desc, true).unwrap();
            assert_eq!(projected.dropped_vertices(), 0);
            let window = projected.window().unwrap();
            assert_eq!((window.width, window.height), (360, 30));
            let area = projected.area_px();
            (area, projected.coverage_with_limit(1 << 20).unwrap())
        };
        // Each half of the holes is within the limit as it is.
        let (whole, first, second, all) = (
            coverage(&zone(0..0)),
            coverage(&zone(0..n / 2)),
            coverage(&zone(n / 2..n)),
            coverage(&zone(0..n)),
        );
        let lost = |a: f64, b: f64, c: f64, d: f64| (a - d, 2.0 * a - b - c);
        let (got, want) = lost(whole.0, first.0, second.0, all.0);
        assert!(
            want > 0.1 && (got - want).abs() < 1e-3 * want,
            "{got} {want}"
        );
        let cells = whole.1.iter().zip(first.1.iter());
        let more = second.1.iter().zip(all.1.iter());
        for (i, ((a, b), (c, d))) in cells.zip(more).enumerate() {
            let (got, want) = lost(*a, *b, *c, *d);
            assert!((got - want).abs() < 1e-5, "{west} {i}: {got} {want}");
        }
    }
}
