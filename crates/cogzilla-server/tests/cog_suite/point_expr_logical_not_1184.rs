//! Regression test for #1184: `~` over `isnan()`, `isfinite()`, `isinf()`, and boolean
//! `where(...)` must evaluate as logical NOT on bitemporal mosaic and pgSTAC point routes,
//! matching the tile VM.

use crate::common;
use std::fs;

use cogzilla_proj::CrsModel;
use cogzilla_tiler::pgstac_ops::point_expression;
use common::{
    ProjectedGrid, TempDir, decode_npy_f32, get, get_ok_json, test_engine,
    write_f32_projected_geotiff as write_f32_projected_cog,
};
use hyper::StatusCode;
use serde_json::{Value, json};

fn lonlat_to_utm(epsg: u16, lon: f64, lat: f64) -> (f64, f64) {
    CrsModel::from_epsg(u32::from(epsg))
        .unwrap()
        .from_lonlat_deg_raw(lon, lat)
}

#[tokio::test]
async fn bitemporal_mosaic_point_and_tile_logical_not_over_predicates() {
    let dir = TempDir::new("point_expr_logical_not_1184");
    let p = dir.path();

    let utm = CrsModel::from_epsg(32610).unwrap();
    let (ox, oy) = lonlat_to_utm(32610, -122.2, 37.4);
    let (ox_t1_only, oy_t1_only) = lonlat_to_utm(32610, -122.4, 37.4);
    let n_px = 64 * 64;

    let t1_path = p.join("t1.tif");
    let t2_path = p.join("t2.tif");
    let t1_only_path = p.join("t1_only.tif");

    let grid_main = ProjectedGrid {
        width: 64,
        height: 64,
        epsg: 32610,
        origin_x: ox,
        origin_y: oy,
        pixel_size: 150.0,
    };
    write_f32_projected_cog(&t1_path, &grid_main, &vec![5.0f32; n_px]);
    write_f32_projected_cog(&t2_path, &grid_main, &vec![2.0f32; n_px]);
    write_f32_projected_cog(
        &t1_only_path,
        &ProjectedGrid {
            width: 64,
            height: 64,
            epsg: 32610,
            origin_x: ox_t1_only,
            origin_y: oy_t1_only,
            pixel_size: 150.0,
        },
        &vec![5.0f32; n_px],
    );

    let wgs_main = utm
        .wgs84_bounds(
            &cogzilla_raster::Affine2D {
                a: 150.0,
                b: 0.0,
                c: ox,
                d: 0.0,
                e: -150.0,
                f: oy,
            },
            None,
            64,
            64,
        )
        .to_unwrapped_bounds()
        .to_array();
    let wgs_t1_only = utm
        .wgs84_bounds(
            &cogzilla_raster::Affine2D {
                a: 150.0,
                b: 0.0,
                c: ox_t1_only,
                d: 0.0,
                e: -150.0,
                f: oy_t1_only,
            },
            None,
            64,
            64,
        )
        .to_unwrapped_bounds()
        .to_array();

    let fc_path = p.join("catalog.json");
    let fc_json = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "t1_main",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-06-15T12:00:00Z"},
                "assets": {"visual": {"href": t1_path.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t1_west",
                "bbox": wgs_t1_only,
                "properties": {"datetime": "2024-06-15T12:00:00Z"},
                "assets": {"visual": {"href": t1_only_path.to_str().unwrap()}}
            },
            {
                "type": "Feature",
                "id": "t2_main",
                "bbox": wgs_main,
                "properties": {"datetime": "2024-09-15T12:00:00Z"},
                "assets": {"visual": {"href": t2_path.to_str().unwrap()}}
            }
        ]
    });
    fs::write(&fc_path, fc_json.to_string()).unwrap();
    let fc_url = fc_path.to_str().unwrap();

    let engine = test_engine();
    let mid_lon = 0.5 * (wgs_main[0] + wgs_main[2]);
    let mid_lat = 0.5 * (wgs_main[1] + wgs_main[3]);
    let dt_q = "datetime_a=2024-06-01/2024-06-30&datetime_b=2024-09-01/2024-09-30";

    // On a valid Float32 pixel of 5.0, point and tile (bbox .npy) routes must agree:
    //   where(~isfinite(t1_b1),0,t1_b1) -> 5.0
    //   ~isnan(t1_b1)                   -> 1.0
    //   ~(t1_b1>3)                      -> 0.0
    //   ~isinf(t1_b1)                   -> 1.0
    //   ~isfinite(t1_b1)                -> 0.0
    let (sub_w, sub_s, sub_e, sub_n) = (
        wgs_main[0] + 0.01,
        wgs_main[1] + 0.01,
        wgs_main[2] - 0.01,
        wgs_main[3] - 0.01,
    );
    for (expr, expected) in [
        ("where(~isfinite(t1_b1),0,t1_b1)", 5.0),
        ("~isnan(t1_b1)", 1.0),
        ("~(t1_b1>3)", 0.0),
        ("~isinf(t1_b1)", 1.0),
        ("~isfinite(t1_b1)", 0.0),
    ] {
        let encoded_expr = expr.replace('>', "%3E");
        let pt_json = get_ok_json(
            &engine,
            &format!(
                "/mosaicjson/point/{mid_lon},{mid_lat}?url={fc_url}&{dt_q}&expression={encoded_expr}"
            ),
        )
        .await;
        let pt_val = pt_json["values"][0]
            .as_f64()
            .unwrap_or_else(|| panic!("expected numeric value for `{expr}`, got {pt_json}"));
        assert!(
            (pt_val - expected).abs() < 1e-6,
            "bitemporal /mosaicjson/point mismatch for `{expr}`: expected {expected}, got {pt_val}"
        );

        let r_npy = get(
            &engine,
            &format!(
                "/mosaicjson/bbox/{sub_w},{sub_s},{sub_e},{sub_n}/4x4.npy?url={fc_url}&{dt_q}&expression={encoded_expr}"
            ),
        )
        .await;
        assert_eq!(
            r_npy.status,
            StatusCode::OK,
            "tile bbox failed for `{expr}`: {}",
            String::from_utf8_lossy(&r_npy.body)
        );
        let tile_val = f64::from(decode_npy_f32(&r_npy.body)[5]);
        assert!(
            (tile_val - expected).abs() < 1e-5,
            "bitemporal tile mismatch for `{expr}`: expected {expected}, got {tile_val}"
        );
        assert!(
            (pt_val - tile_val).abs() < 1e-5,
            "point vs tile divergence for `{expr}`: point={pt_val}, tile={tile_val}"
        );
    }

    // Where t2_b1 is missing (NaN) in the west t1-only scene (t1_b1 = 5.0):
    //   where(~isfinite(t2_b1),t1_b1,t2_b1) -> 5.0
    //   where(~isfinite(t2_b1),0,t1_b1)     -> 0.0
    //   where(~isnan(t2_b1),t1_b1,0)        -> 0.0
    //   where(~isinf(t2_b1),t1_b1,0)        -> 5.0
    let west_lon = 0.5 * (wgs_t1_only[0] + wgs_t1_only[2].min(wgs_main[0]));
    let west_lat = 0.5 * (wgs_t1_only[1] + wgs_t1_only[3]);
    for (expr, expected) in [
        ("where(~isfinite(t2_b1),t1_b1,t2_b1)", 5.0),
        ("where(~isfinite(t2_b1),0,t1_b1)", 0.0),
        ("where(~isnan(t2_b1),t1_b1,0)", 0.0),
        ("where(~isinf(t2_b1),t1_b1,0)", 5.0),
    ] {
        let pt_json = get_ok_json(
            &engine,
            &format!(
                "/mosaicjson/point/{west_lon},{west_lat}?url={fc_url}&{dt_q}&expression={expr}"
            ),
        )
        .await;
        let pt_val = pt_json["values"][0]
            .as_f64()
            .unwrap_or_else(|| panic!("expected numeric value for `{expr}`, got {pt_json}"));
        assert!(
            (pt_val - expected).abs() < 1e-6,
            "bitemporal NaN /mosaicjson/point mismatch for `{expr}`: expected {expected}, got {pt_val}"
        );
    }
}

#[test]
fn pgstac_point_evaluator_logical_not_over_predicates() {
    let names = vec!["data_b1".to_string()];

    // Valid Float32 5.0 sample (as served by /collections/{id}/point and /items/{item}/point).
    let valid = [json!(5.0)];
    for (expr, expected) in [
        ("where(~isfinite(b1),0,b1)", 5.0),
        ("~isnan(b1)", 1.0),
        ("~(b1>3)", 0.0),
        ("~isinf(b1)", 1.0),
        ("~isfinite(b1)", 0.0),
    ] {
        let (vals, _, _) = point_expression(expr, &valid, &names).unwrap();
        assert_eq!(
            vals,
            vec![json!(expected)],
            "pgSTAC point_expression mismatch for `{expr}`"
        );
    }

    // Missing (NaN/null) sample.
    let missing = [Value::Null];
    for (expr, expected) in [
        ("where(~isfinite(b1),0,b1)", 0.0),
        ("~isnan(b1)", 0.0),
        ("~isfinite(b1)", 1.0),
        ("~isinf(b1)", 1.0),
    ] {
        let (vals, _, _) = point_expression(expr, &missing, &names).unwrap();
        assert_eq!(
            vals,
            vec![json!(expected)],
            "pgSTAC point_expression NaN mismatch for `{expr}`"
        );
    }
}
