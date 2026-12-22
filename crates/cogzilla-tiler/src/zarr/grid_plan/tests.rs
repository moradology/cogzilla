use cogzilla_zonal::PolygonMaskCrsExt;
use std::sync::Arc;

use cogzilla_raster::Affine2D;
use cogzilla_zarr::{CurvilinearGrid2D, RectilinearAxis, RectilinearGrid, ZarrCrs};
use serde_json::json;

use super::*;

fn regular_geo_wgs84(
    width: u32,
    height: u32,
    origin_x: f64,
    origin_y: f64,
    dx: f64,
    dy: f64,
) -> ZarrGeo {
    let aff = Affine2D {
        a: dx,
        b: 0.0,
        c: origin_x,
        d: 0.0,
        e: dy,
        f: origin_y,
    };
    let x1 = origin_x + dx * (width as f64);
    let y1 = origin_y + dy * (height as f64);
    ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Regular(aff),
        width,
        height,
        bounds: [
            origin_x.min(x1),
            origin_y.min(y1),
            origin_x.max(x1),
            origin_y.max(y1),
        ],
        x_dim: "lon".to_string(),
        y_dim: "lat".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    }
}

fn rectilinear_geo_wgs84(xs: &[f64], ys: &[f64]) -> ZarrGeo {
    let ax = RectilinearAxis::from_centers("lon", xs).expect("valid x axis");
    let ay = RectilinearAxis::from_centers("lat", ys).expect("valid y axis");
    let bounds = [ax.min_val, ay.min_val, ax.max_val, ay.max_val];
    ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid { x: ax, y: ay }),
        width: xs.len() as u32,
        height: ys.len() as u32,
        bounds,
        x_dim: "lon".to_string(),
        y_dim: "lat".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    }
}

fn smooth_curvilinear_geo_wgs84(width: u32, height: u32) -> ZarrGeo {
    let mut xs = Vec::with_capacity((width * height) as usize);
    let mut ys = Vec::with_capacity((width * height) as usize);
    for r in 0..height {
        for c in 0..width {
            // Smooth slightly sheared grid over roughly [0..32, 0..32]
            xs.push(0.5 + (c as f64) * 1.0 + (r as f64) * 0.02);
            ys.push(0.5 + ((height - 1 - r) as f64) * 1.0 + (c as f64) * 0.02);
        }
    }
    let curv =
        CurvilinearGrid2D::new("lon", "lat", width, height, xs, ys, true).expect("curv grid");
    let bounds = curv.bounds;
    ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Curvilinear2D(Arc::new(curv)),
        width,
        height,
        bounds,
        x_dim: "lon".to_string(),
        y_dim: "lat".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    }
}

#[test]
fn build_zarr_tile_plan_regular_web_mercator_and_general_tms() {
    // Covers [0..40, 0..40] in WGS84
    let geo = regular_geo_wgs84(40, 40, 0.0, 40.0, 1.0, -1.0);
    let wm = TmsDef::by_id("WebMercatorQuad").expect("WebMercatorQuad");

    // Tile z=2, x=2, y=1 covers [0..90°, 0..66.5°] -> overlaps [0..40, 0..40].
    let tile_hit = TileCoord::new(2, 2, 1);
    let bounds_hit = wm.tile_bounds(2, 2, 1, 0.0, 32).expect("tile bounds");
    let plan_wm = build_zarr_tile_plan::<32>(
        "WebMercatorQuad",
        tile_hit,
        &CrsModel::WEB_MERCATOR,
        bounds_hit,
        &geo,
    );
    assert!(plan_wm.is_some());

    // Tile z=2, x=0, y=3 is in southern/western hemisphere -> disjoint.
    let tile_miss = TileCoord::new(2, 0, 3);
    let bounds_miss = wm.tile_bounds(2, 0, 3, 0.0, 32).expect("tile bounds");
    assert!(
        build_zarr_tile_plan::<32>(
            "WebMercatorQuad",
            tile_miss,
            &CrsModel::WEB_MERCATOR,
            bounds_miss,
            &geo,
        )
        .is_none()
    );

    // Non-WebMercator TMS falls through to build_general_tile_plan_from_fn -> Exact2D.
    let plan_crs84 = build_zarr_tile_plan::<16>(
        "WorldCRS84Quad",
        TileCoord::new(0, 1, 0),
        &CrsModel::WGS84,
        [5.0, 5.0, 25.0, 25.0],
        &geo,
    )
    .expect("WorldCRS84Quad plan");
    assert!(matches!(plan_crs84, CoordPlan::Exact2D { .. }));
}

#[test]
fn small_rectilinear_extent_between_probes_overlaps_request() {
    let geo = rectilinear_geo_wgs84(&[0.42, 0.46, 0.52], &[0.52, 0.46, 0.42]);
    assert!(zarr_geo_covers_bbox(
        &geo,
        &CrsModel::WGS84,
        [0.0, 0.0, 8.0, 8.0]
    ));
    assert!(!zarr_geo_covers_bbox(
        &geo,
        &CrsModel::WGS84,
        [0.56, 0.0, 8.0, 8.0]
    ));
}

#[test]
fn build_zarr_tile_plan_rectilinear_separable_and_non_separable() {
    let xs: Vec<f64> = (0..16).map(|i| 0.5 + i as f64).collect();
    let ys: Vec<f64> = (0..16).rev().map(|i| 0.5 + i as f64).collect();
    let rect = rectilinear_geo_wgs84(&xs, &ys);

    // Separable CRS pair (Geographic -> Geographic) returns Separable1D.
    let plan = build_zarr_tile_plan::<16>(
        "WorldCRS84Quad",
        TileCoord::new(1, 1, 0),
        &CrsModel::WGS84,
        [2.0, 2.0, 14.0, 14.0],
        &rect,
    )
    .expect("rectilinear separable plan");
    match plan {
        CoordPlan::Separable1D {
            src_min_col,
            src_max_col,
            src_min_row,
            src_max_row,
            all_in_bounds,
            ..
        } => {
            assert!(src_min_col <= src_max_col && src_max_col < 16);
            assert!(src_min_row <= src_max_row && src_max_row < 16);
            assert!(all_in_bounds);
        }
        other => panic!("expected Separable1D, got {other:?}"),
    }

    // Disjoint bounds return None.
    assert!(
        build_zarr_tile_plan::<16>(
            "WorldCRS84Quad",
            TileCoord::new(1, 0, 0),
            &CrsModel::WGS84,
            [50.0, 50.0, 60.0, 60.0],
            &rect,
        )
        .is_none()
    );

    // Non-separable destination CRS (UTM 31N covering lon 0..6°, lat 2..10°) falls back to Exact2D.
    let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
    let (x0, y0) = utm31n.from_lonlat_deg_raw(2.0, 2.0);
    let (x1, y1) = utm31n.from_lonlat_deg_raw(5.0, 5.0);
    let plan_utm = build_zarr_tile_plan::<16>(
        "CustomUtm",
        TileCoord::new(0, 0, 0),
        &utm31n,
        [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)],
        &rect,
    )
    .expect("UTM fallback plan");
    assert!(matches!(plan_utm, CoordPlan::Exact2D { .. }));
}

#[test]
fn build_zarr_tile_plan_curvilinear_uses_grid2d_when_large_and_exact2d_when_small() {
    let curv = smooth_curvilinear_geo_wgs84(32, 32);

    // N = 32 (>= 16) on a smooth interior region uses Grid2D fast path.
    let grid2d = build_zarr_tile_plan::<32>(
        "WorldCRS84Quad",
        TileCoord::new(1, 1, 0),
        &CrsModel::WGS84,
        [6.0, 6.0, 24.0, 24.0],
        &curv,
    )
    .expect("curvilinear Grid2D plan");
    assert!(matches!(grid2d, CoordPlan::Grid2D(_)));

    // The final column and row of an unaligned grid agree with direct inversion.
    let CoordPlan::Grid2D(grid) = build_zarr_tile_plan::<17>(
        "WorldCRS84Quad",
        TileCoord::new(1, 1, 0),
        &CrsModel::WGS84,
        [6.0, 6.0, 24.0, 24.0],
        &curv,
    )
    .unwrap() else {
        panic!("expected Grid2D")
    };
    for (x, y) in [(16, 0), (0, 16), (16, 16)] {
        let (col, row) = curv
            .crs_to_pixel(
                6.0 + (x as f64 + 0.5) * 18.0 / 17.0,
                24.0 - (y as f64 + 0.5) * 18.0 / 17.0,
            )
            .unwrap();
        let (u, v) = grid.eval_uv(x, y);
        assert!((u - (col - 0.5) as f32).abs() < 1e-4);
        assert!((v - (row - 0.5) as f32).abs() < 1e-4);
    }

    // N = 8 (< 16) bypasses Grid2D and falls back to Exact2D.
    let exact2d = build_zarr_tile_plan::<8>(
        "WorldCRS84Quad",
        TileCoord::new(1, 1, 0),
        &CrsModel::WGS84,
        [6.0, 6.0, 24.0, 24.0],
        &curv,
    )
    .expect("curvilinear Exact2D plan");
    assert!(matches!(exact2d, CoordPlan::Exact2D { .. }));

    // Disjoint bounds return None.
    assert!(
        build_zarr_tile_plan::<32>(
            "WorldCRS84Quad",
            TileCoord::new(1, 0, 0),
            &CrsModel::WGS84,
            [80.0, 80.0, 85.0, 85.0],
            &curv,
        )
        .is_none()
    );
}

#[test]
fn zoom_range_for_zarr_geo_is_ordered_and_scales_with_resolution() {
    let wm = TmsDef::by_id("WebMercatorQuad").expect("WebMercatorQuad");
    let crs84 = TmsDef::by_id("WorldCRS84Quad").expect("WorldCRS84Quad");

    let reg_coarse = regular_geo_wgs84(64, 64, 0.0, 32.0, 0.5, -0.5);
    let reg_fine = regular_geo_wgs84(128, 128, 0.0, 32.0, 0.25, -0.25);
    let (rmin_c, rmax_c) = zoom_range_for_zarr_geo(wm, &reg_coarse);
    let (rmin_f, rmax_f) = zoom_range_for_zarr_geo(wm, &reg_fine);
    assert!(rmin_c <= rmax_c);
    assert!(rmin_f <= rmax_f);
    assert!(rmax_f >= rmax_c, "finer grid must not lower maxzoom");

    // Rectilinear1D on both WebMercatorQuad and WorldCRS84Quad.
    let xs_c: Vec<f64> = (0..32).map(|i| 0.5 + i as f64).collect();
    let ys_c: Vec<f64> = (0..32).rev().map(|i| 0.5 + i as f64).collect();
    let rect_c = rectilinear_geo_wgs84(&xs_c, &ys_c);
    let xs_f: Vec<f64> = (0..64).map(|i| 0.25 + (i as f64) * 0.5).collect();
    let ys_f: Vec<f64> = (0..64).rev().map(|i| 0.25 + (i as f64) * 0.5).collect();
    let rect_f = rectilinear_geo_wgs84(&xs_f, &ys_f);

    for tms in [wm, crs84] {
        let (min_c, max_c) = zoom_range_for_zarr_geo(tms, &rect_c);
        let (min_f, max_f) = zoom_range_for_zarr_geo(tms, &rect_f);
        assert!(min_c <= max_c);
        assert!(min_f <= max_f);
        assert!(max_f >= max_c);
    }

    // Curvilinear2D
    let curv = smooth_curvilinear_geo_wgs84(32, 32);
    let (cmin, cmax) = zoom_range_for_zarr_geo(wm, &curv);
    assert!(cmin <= cmax);
}

#[test]
fn zarr_geo_covers_bbox_and_wgs84_bounds_for_geo() {
    let reg = regular_geo_wgs84(10, 10, 10.0, 20.0, 1.0, -1.0);
    assert_eq!(wgs84_bounds_for_geo(&reg, 10, 10), [10.0, 10.0, 20.0, 20.0]);

    assert!(zarr_geo_covers_bbox(
        &reg,
        &CrsModel::WGS84,
        [12.0, 12.0, 18.0, 18.0]
    ));
    assert!(!zarr_geo_covers_bbox(
        &reg,
        &CrsModel::WGS84,
        [30.0, 30.0, 40.0, 40.0]
    ));

    // Cross-CRS check in EPSG:3857
    let (x0, y0) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(12.0, 12.0);
    let (x1, y1) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(18.0, 18.0);
    assert!(zarr_geo_covers_bbox(
        &reg,
        &CrsModel::WEB_MERCATOR,
        [x0, y0, x1, y1]
    ));

    let curv = smooth_curvilinear_geo_wgs84(16, 16);
    assert!(zarr_geo_covers_bbox(
        &curv,
        &CrsModel::WGS84,
        [4.0, 4.0, 12.0, 12.0]
    ));
    assert!(!zarr_geo_covers_bbox(
        &curv,
        &CrsModel::WGS84,
        [60.0, 60.0, 70.0, 70.0]
    ));
}

#[cfg(feature = "zonal")]
#[test]
fn sample_zarr_footprint_grid_respects_extent_and_polygon_mask() {
    // Raster covers [0..4, 0..4]. Query bbox [0..8, 0..4] at 8x4 => left half true, right half false.
    let geo = regular_geo_wgs84(4, 4, 0.0, 4.0, 1.0, -1.0);
    let mask_unmasked =
        sample_zarr_footprint_grid(&geo, [0.0, 0.0, 8.0, 4.0], &CrsModel::WGS84, 8, 4, None);
    assert_eq!(mask_unmasked.len(), 32);
    for py in 0..4 {
        for px in 0..8 {
            assert_eq!(mask_unmasked[py * 8 + px], px < 4);
        }
    }

    // Restrict further with a polygon covering [1..3, 1..3].
    let poly_json = json!({
        "type": "Polygon",
        "coordinates": [[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0], [1.0, 1.0]]]
    });
    let (poly, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("poly mask");
    let mask_poly = sample_zarr_footprint_grid(
        &geo,
        [0.0, 0.0, 4.0, 4.0],
        &CrsModel::WGS84,
        4,
        4,
        Some(&poly),
    );
    let true_count = mask_poly.iter().filter(|&&b| b).count();
    assert_eq!(true_count, 4);
    assert!(!mask_poly[0]);
    assert!(mask_poly[5]);
    assert!(mask_poly[10]);
}

#[test]
fn multiscale_downsample_factor_handles_invalid_same_crs_and_cross_crs() {
    // Invalid base_res falls back to 1.0.
    for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            multiscale_downsample_factor(
                &CrsModel::WGS84,
                [0.0, 0.0, 10.0, 10.0],
                10,
                &CrsModel::WGS84,
                bad,
            ),
            1.0
        );
    }

    // Same CRS: Geographic
    let f_geo = multiscale_downsample_factor(
        &CrsModel::WGS84,
        [0.0, 0.0, 8.0, 4.0],
        4,
        &CrsModel::WGS84,
        0.25,
    );
    // step_x = 2.0, step_y = 1.0 => min = 1.0 => 1.0 / 0.25 = 4.0
    assert!((f_geo - 4.0).abs() < 1e-9);

    // Same CRS: EPSG:3857
    let f_3857 = multiscale_downsample_factor(
        &CrsModel::WEB_MERCATOR,
        [0.0, 0.0, 1000.0, 1000.0],
        100,
        &CrsModel::WEB_MERCATOR,
        20.0,
    );
    // step = 10.0 => 10.0 / 20.0 = 0.5
    assert!((f_3857 - 0.5).abs() < 1e-9);

    // Cross-CRS: EPSG:3857 tile at equator vs Geographic base_res = 0.01 deg.
    let (x0, y0) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(0.0, 0.0);
    let (x1, y1) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(1.0, 1.0);
    let f_cross = multiscale_downsample_factor(
        &CrsModel::WEB_MERCATOR,
        [x0, y0, x1, y1],
        10,
        &CrsModel::WGS84,
        0.01,
    );
    // 1 deg / 10 px = 0.1 deg/px => factor ≈ 10.0
    assert!(
        (f_cross - 10.0).abs() < 0.2,
        "expected ~10.0, got {f_cross}"
    );
}

#[cfg(feature = "zonal")]
#[test]
fn feature_footprint_preserves_holes_unions_and_longitude_wrap() {
    let geo = regular_geo_wgs84(3, 3, 0., 3., 1., -1.);
    let poly = json!({"type":"Polygon","coordinates":[
        [[0,0],[3,0],[3,3],[0,3],[0,0]],
        [[0.9,0.9],[0.9,2.1],[2.1,2.1],[2.1,0.9],[0.9,0.9]]
    ]});
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
    let cells = sample_zarr_footprint_grid(&geo, geo.bounds, &CrsModel::WGS84, 3, 3, Some(&mask));
    assert_eq!(
        cells,
        [true, true, true, true, false, true, true, true, true]
    );

    let a = json!([[[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1], [0, 0]]]);
    let b = json!([[[3, 3], [2.9, 3], [2.9, 2.9], [3, 2.9], [3, 3]]]);
    for shape in [
        json!({"type":"MultiPolygon","coordinates":[a,b]}),
        json!({"type":"FeatureCollection","features":[
            {"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":a}},
            {"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":b}}
        ]}),
    ] {
        let (mask, _) = PolygonMask::from_geojson_in_crs(&shape, None).unwrap();
        let cells =
            sample_zarr_footprint_grid(&geo, geo.bounds, &CrsModel::WGS84, 3, 3, Some(&mask));
        assert_eq!(
            cells,
            [false, false, true, false, false, false, true, false, false]
        );
    }

    let geo = regular_geo_wgs84(4, 2, 178., 2., 1., -1.);
    // RFC 7946 splits the crossing at ±180. The western piece must wrap onto this grid.
    let seam = json!({"type":"MultiPolygon","coordinates":[
        [[[179.9,0],[180,0],[180,2],[179.9,2],[179.9,0]]],
        [[[-180,0],[-179.9,0],[-179.9,2],[-180,2],[-180,0]]]
    ]});
    let (mask, _) = PolygonMask::from_geojson_in_crs(&seam, None).unwrap();
    let cells = sample_zarr_footprint_grid(&geo, geo.bounds, &CrsModel::WGS84, 4, 2, Some(&mask));
    assert_eq!(cells, [false, true, true, false, false, true, true, false]);
}
