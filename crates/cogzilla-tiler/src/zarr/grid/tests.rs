use cogzilla_zonal::PolygonMaskCrsExt;
use std::sync::Arc;

use cogzilla_raster::Affine2D;
use cogzilla_zarr::{CurvilinearGrid2D, RectilinearAxis, RectilinearGrid, ZarrCrs};
use serde_json::json;

use super::*;

pub(in crate::zarr) fn regular_geo_wgs84(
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

pub(in crate::zarr) fn rectilinear_geo_wgs84(xs: &[f64], ys: &[f64]) -> ZarrGeo {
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

fn curvilinear_geo_wgs84(width: u32, height: u32) -> ZarrGeo {
    curvilinear_geo_from(width, height, |c, r| {
        (
            10.0 + c + r * 0.1,
            20.0 + (f64::from(height) - 1.0 - r) + c * 0.05,
        )
    })
}

/// Curvilinear WGS84 grid whose cell `(col, row)` is centred at `lon_lat(col, row)`.
pub(in crate::zarr) fn curvilinear_geo_from(
    width: u32,
    height: u32,
    lon_lat: impl Fn(f64, f64) -> (f64, f64),
) -> ZarrGeo {
    let mut xs = Vec::with_capacity((width * height) as usize);
    let mut ys = Vec::with_capacity((width * height) as usize);
    for r in 0..height {
        for c in 0..width {
            let (x, y) = lon_lat(f64::from(c), f64::from(r));
            xs.push(x);
            ys.push(y);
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
fn is_separable_crs_pair_classifies_separable_and_non_separable_pairs() {
    let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
    let eq_earth = CrsModel::from_epsg(8857).expect("EqualEarth");
    let eqc = CrsModel::from_epsg(32662).expect("Equirectangular");

    assert!(is_separable_crs_pair(
        &CrsModel::WEB_MERCATOR,
        &CrsModel::WEB_MERCATOR
    ));
    assert!(is_separable_crs_pair(&CrsModel::WGS84, &CrsModel::WGS84));
    assert!(is_separable_crs_pair(
        &CrsModel::WEB_MERCATOR,
        &CrsModel::WGS84
    ));
    assert!(is_separable_crs_pair(
        &CrsModel::WGS84,
        &CrsModel::WORLD_MERCATOR
    ));
    assert!(is_separable_crs_pair(&CrsModel::WEB_MERCATOR, &eqc));

    assert!(!is_separable_crs_pair(&CrsModel::WEB_MERCATOR, &utm31n));
    assert!(!is_separable_crs_pair(&CrsModel::WGS84, &eq_earth));
    assert!(!is_separable_crs_pair(&utm31n, &utm31n));
}

#[test]
fn straddles_src_branch_cut_detects_antimeridian_crossing() {
    let eq_earth = CrsModel::from_epsg(8857).expect("EqualEarth lon0=0");
    let eqc = CrsModel::from_epsg(32662).expect("Equirectangular lon0=0");

    // Non-branch-cut CRS never straddles.
    assert!(!straddles_src_branch_cut(
        &CrsModel::WGS84,
        &CrsModel::WGS84,
        [170.0, -10.0, 190.0, 10.0],
    ));
    assert!(!straddles_src_branch_cut(
        &CrsModel::WEB_MERCATOR,
        &CrsModel::WGS84,
        [170.0, -10.0, 190.0, 10.0],
    ));

    // Interior bounds around prime meridian do not straddle ±180°.
    assert!(!straddles_src_branch_cut(
        &eq_earth,
        &CrsModel::WGS84,
        [-10.0, -10.0, 10.0, 10.0],
    ));
    // Bounds from +170° to +190° (= -170°) cross the branch cut opposite lon0=0.
    assert!(straddles_src_branch_cut(
        &eq_earth,
        &CrsModel::WGS84,
        [170.0, -10.0, 190.0, 10.0],
    ));
    assert!(straddles_src_branch_cut(
        &eqc,
        &CrsModel::WGS84,
        [175.0, 0.0, -175.0, 10.0],
    ));
}

#[test]
fn map_separable_x_and_y_handle_regular_rectilinear_curvilinear_and_singular() {
    let reg = regular_geo_wgs84(4, 4, 10.0, 24.0, 1.0, -1.0);
    // Center of pixel (0, 0) is (10.5, 23.5) -> col=0.5, row=0.5.
    assert!((map_separable_x_val(&reg, &CrsModel::WGS84, 10.5).unwrap() - 0.5).abs() < 1e-9);
    assert!((map_separable_y_val(&reg, &CrsModel::WGS84, 12.0, 23.5).unwrap() - 0.5).abs() < 1e-9);

    // Cross-CRS (EPSG:3857 -> Geographic) maps the same point accurately.
    let (mx, my) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(12.5, 21.5);
    assert!((map_separable_x_val(&reg, &CrsModel::WEB_MERCATOR, mx).unwrap() - 2.5).abs() < 1e-6);
    assert!(
        (map_separable_y_val(&reg, &CrsModel::WEB_MERCATOR, mx, my).unwrap() - 2.5).abs() < 1e-6
    );

    // Rectilinear1D maps non-uniform spacing via binary search.
    let rect = rectilinear_geo_wgs84(&[0.0, 1.0, 4.0, 10.0], &[10.0, 6.0, 3.0, 1.0]);
    assert!((map_separable_x_val(&rect, &CrsModel::WGS84, 2.5).unwrap() - 2.0).abs() < 1e-9);
    assert!((map_separable_y_val(&rect, &CrsModel::WGS84, 2.0, 4.5).unwrap() - 2.0).abs() < 1e-9);

    // Curvilinear2D is not separable -> returns None.
    let curv = curvilinear_geo_wgs84(4, 4);
    assert!(map_separable_x_val(&curv, &CrsModel::WGS84, 11.0).is_none());
    assert!(map_separable_y_val(&curv, &CrsModel::WGS84, 11.0, 21.0).is_none());

    // Singular affine (det == 0) cannot be inverted -> returns None.
    let mut singular = regular_geo_wgs84(4, 4, 0.0, 4.0, 0.0, -1.0);
    singular.grid = ZarrGrid::Regular(Affine2D {
        a: 0.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 4.0,
    });
    assert!(map_separable_x_val(&singular, &CrsModel::WGS84, 1.0).is_none());
    assert!(map_separable_y_val(&singular, &CrsModel::WGS84, 1.0, 2.0).is_none());

    // 0..360 longitude wrapping shifts negative longitudes into [0, 360].
    let mut geo_360 = regular_geo_wgs84(10, 4, 180.0, 4.0, 1.0, -1.0);
    geo_360.lon_0_360 = true;
    // -175.5° wraps to 184.5° -> col = 4.5.
    assert!((map_separable_x_val(&geo_360, &CrsModel::WGS84, -175.5).unwrap() - 4.5).abs() < 1e-9);
}

#[test]
fn plan_zarr_rect_uv_returns_none_on_zero_dims_or_disjoint_bounds() {
    let geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
    let base = ZarrRectUvParams {
        geo: &geo,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [0.0, 0.0, 8.0, 8.0],
        out_w: 4,
        out_h: 4,
        halo: 0,
        poly_mask: None,
        native_preview: false,
        pad: 1,
    };
    assert!(plan_zarr_rect_uv(&ZarrRectUvParams { out_w: 0, ..base }).is_none());
    assert!(plan_zarr_rect_uv(&ZarrRectUvParams { out_h: 0, ..base }).is_none());
    assert!(
        plan_zarr_rect_uv(&ZarrRectUvParams {
            dst_bounds: [50.0, 50.0, 60.0, 60.0],
            ..base
        })
        .is_none()
    );

    let mut empty_geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
    empty_geo.width = 0;
    assert!(
        plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &empty_geo,
            ..base
        })
        .is_none()
    );
}

#[test]
fn plan_zarr_rect_uv_native_preview_produces_full_window_separable_plan() {
    let geo = regular_geo_wgs84(16, 8, 0.0, 8.0, 1.0, -1.0);
    let (coords, bounds) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo: &geo,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [0.0, 0.0, 16.0, 8.0],
        out_w: 4,
        out_h: 2,
        halo: 0,
        poly_mask: None,
        native_preview: true,
        pad: 0,
    })
    .expect("native preview plan");

    assert_eq!(bounds, (0, 0, 16, 8));
    match coords {
        ZarrRectCoords::Separable { u_cols, v_rows } => {
            // sx = 16/4 = 4 => (0.5*4 - 0.5) = 1.5, 5.5, 9.5, 13.5
            assert_eq!(u_cols, vec![1.5, 5.5, 9.5, 13.5]);
            // sy = 8/2 = 4 => 1.5, 5.5
            assert_eq!(v_rows, vec![1.5, 5.5]);
        }
        other => panic!("expected Separable plan for native_preview, got {other:?}"),
    }
}

#[test]
fn plan_zarr_rect_uv_separable_fast_path_respects_halo_and_pad() {
    let geo = regular_geo_wgs84(10, 10, 0.0, 10.0, 1.0, -1.0);
    let (coords, (wx0, wy0, wx1, wy1)) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo: &geo,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [3.0, 3.0, 7.0, 7.0],
        out_w: 4,
        out_h: 4,
        halo: 1,
        poly_mask: None,
        native_preview: false,
        pad: 1,
    })
    .expect("separable plan");

    match &coords {
        ZarrRectCoords::Separable { u_cols, v_rows } => {
            assert_eq!(u_cols.len(), 6);
            assert_eq!(v_rows.len(), 6);
            // Interior pixels map to u = 3,4,5,6; with halo=1 -> u = 2,3,4,5,6,7.
            assert!((u_cols[0] - 2.0).abs() < 1e-5);
            assert!((u_cols[5] - 7.0).abs() < 1e-5);
            assert!((v_rows[0] - 2.0).abs() < 1e-5);
            assert!((v_rows[5] - 7.0).abs() < 1e-5);
            // min_u = 2, max_u = 7, pad = 1 -> wx0 = 1, wx1 = min(7+1+1, 10) = 9.
            assert_eq!((wx0, wy0, wx1, wy1), (1, 1, 9, 9));
        }
        other => panic!("expected Separable plan, got {other:?}"),
    }
}

#[test]
fn plan_zarr_rect_uv_curvilinear_uses_dense_adaptive_grid() {
    let curv = curvilinear_geo_wgs84(8, 8);
    let (coords, (wx0, wy0, wx1, wy1)) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo: &curv,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [11.0, 21.0, 16.0, 26.0],
        out_w: 8,
        out_h: 8,
        halo: 0,
        poly_mask: None,
        native_preview: false,
        pad: 1,
    })
    .expect("curvilinear dense plan");

    match coords {
        ZarrRectCoords::Exact2D {
            u_map: u_coords,
            v_map: v_coords,
        } => {
            assert_eq!(u_coords.len(), 64);
            assert_eq!(v_coords.len(), 64);
            assert!(u_coords.iter().all(|u| u.is_finite()));
            assert!(v_coords.iter().all(|v| v.is_finite()));
            assert!(wx0 < wx1 && wx1 <= 8);
            assert!(wy0 < wy1 && wy1 <= 8);
        }
        other => panic!("expected Exact2D plan for Curvilinear2D, got {other:?}"),
    }
}

#[cfg(feature = "zonal")]
#[test]
fn plan_zarr_rect_uv_with_polygon_mask_filters_outside_pixels() {
    let geo = regular_geo_wgs84(8, 8, 0.0, 8.0, 1.0, -1.0);
    // Polygon covering only [2..6, 2..6]
    let poly_json = json!({
        "type": "Polygon",
        "coordinates": [[[2.0, 2.0], [6.0, 2.0], [6.0, 6.0], [2.0, 6.0], [2.0, 2.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("polygon mask");

    let (coords, (wx0, wy0, wx1, wy1)) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo: &geo,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [0.0, 0.0, 8.0, 8.0],
        out_w: 8,
        out_h: 8,
        halo: 0,
        poly_mask: Some(&mask),
        native_preview: false,
        pad: 0,
    })
    .expect("masked plan");

    match coords {
        ZarrRectCoords::Exact2D {
            u_map: u_coords,
            v_map: v_coords,
        } => {
            // Corner (0, 0) is at (0.5, 7.5), outside polygon -> NaN.
            assert!(u_coords[0].is_nan() && v_coords[0].is_nan());
            // Interior (3, 3) is at (3.5, 4.5), inside polygon -> (3.0, 3.0).
            let idx = 3 * 8 + 3;
            assert!((u_coords[idx] - 3.0).abs() < 1e-5);
            assert!((v_coords[idx] - 3.0).abs() < 1e-5);
            // Tightened window covers [2..6]
            assert_eq!((wx0, wy0, wx1, wy1), (2, 2, 6, 6));
        }
        other => panic!("expected Exact2D plan when poly_mask is Some, got {other:?}"),
    }

    // Disjoint polygon returns None.
    let disjoint_json = json!({
        "type": "Polygon",
        "coordinates": [[[20.0, 20.0], [22.0, 20.0], [22.0, 22.0], [20.0, 22.0], [20.0, 20.0]]]
    });
    let (disjoint_mask, _) =
        PolygonMask::from_geojson_in_crs(&disjoint_json, None).expect("disjoint mask");
    assert!(
        plan_zarr_rect_uv(&ZarrRectUvParams {
            geo: &geo,
            dst_crs: &CrsModel::WGS84,
            dst_bounds: [0.0, 0.0, 8.0, 8.0],
            out_w: 8,
            out_h: 8,
            halo: 0,
            poly_mask: Some(&disjoint_mask),
            native_preview: false,
            pad: 0,
        })
        .is_none()
    );
}

#[cfg(feature = "zonal")]
#[test]
fn feature_coverage_uses_destination_cells_across_grid_types() {
    use crate::zarr::grid_coords::{ZarrRectCoordsParams, build_zarr_rect_coords};
    for (geo, x, y) in [
        (regular_geo_wgs84(2, 2, 0., 2., 1., -1.), 0., 0.),
        (curvilinear_geo_wgs84(4, 4), 10.5, 20.5),
        (rectilinear_geo_wgs84(&[0.5, 1.5], &[1.5, 0.5]), 0., 0.),
    ] {
        let polygon = json!({"type":"Polygon","coordinates":[[
            [x,y],[x+2.,y],[x+2.,y+0.25],[x+0.25,y+0.25],[x+0.25,y+2.],[x,y+2.],[x,y]
        ]]});
        let (mask, bounds) = PolygonMask::from_geojson_in_crs(&polygon, None).unwrap();
        let built = build_zarr_rect_coords(&ZarrRectCoordsParams {
            geo: &geo,
            dst_crs: &CrsModel::WGS84,
            dst_bounds: bounds,
            out_w: 2,
            out_h: 2,
            halo: 0,
            poly_mask: Some(&mask),
            resample: cogzilla_kernel::ResampleMode::Average,
        })
        .unwrap()
        .unwrap();
        match built.coords {
            ZarrRectCoords::Exact2D { u_map, v_map } => {
                for map in [u_map, v_map] {
                    assert_eq!(
                        map.iter().map(|v| v.is_finite()).collect::<Vec<_>>(),
                        [true, false, true, true]
                    );
                }
            }
            ZarrRectCoords::SeparableMasked { mask_bits, .. } => assert_eq!(mask_bits, [0b1101]),
            _ => panic!("expected masked grid"),
        }
    }
}
