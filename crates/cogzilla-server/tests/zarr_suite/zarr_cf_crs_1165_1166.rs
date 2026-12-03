//! Integration tests for GitHub issues #1165 and #1166:
//! - #1165: Zarr CF grid mappings honor EPSG datum shifts (OSGB36 EPSG:27700, NAD27 EPSG:4267),
//!   linear units (US survey feet EPSG:2227, CF `units: "km"`), and the 2 m WGS84 datum gate
//!   (refusing CF-only non-WGS84 datums such as Airy 1830 with HTTP 400).
//! - #1166: Zarr CF `polar_stereographic` variant A (`scale_factor_at_projection_origin`) and
//!   variant B (`standard_parallel`), both north and south poles, and non-zero central meridians
//!   resolve identically to `cogzilla-proj` EPSG paths (`EPSG:32661`, `EPSG:32761`, `EPSG:5041`).

use crate::common;
use cogzilla_proj::CrsModel;
use common::{TempDir, get, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::path::Path;

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_file(dir: &Path, rel: &str, bytes: &[u8]) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(p, bytes).unwrap();
}

async fn get_json(
    engine: &std::sync::Arc<cogzilla_server::engine::TileEngine>,
    uri: &str,
) -> Value {
    let r = get(engine, uri).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET {uri} failed ({}): {}",
        r.status,
        String::from_utf8_lossy(&r.body)
    );
    serde_json::from_slice(&r.body).expect("valid JSON response")
}

struct XyIndexGrid<'a> {
    cx: f64,
    cy: f64,
    dx: f64,
    dy: f64,
    x_units: Option<&'a str>,
    y_units: Option<&'a str>,
}

/// Build a 64×64 Zarr v2 store with `col` and `row` float32 variables where pixel `(31, 31)` is
/// centered at `(cx, cy)` in the CRS's native coordinate units with pixel spacing `(dx, -dy)`.
fn write_xy_index_store(dir: &Path, grid: &XyIndexGrid<'_>, gm_attrs: Value) {
    let XyIndexGrid {
        cx,
        cy,
        dx,
        dy,
        x_units,
        y_units,
    } = *grid;
    const N: usize = 64;
    const TARGET: usize = 31;

    let xs: Vec<f64> = (0..N)
        .map(|i| cx + (i as f64 - TARGET as f64) * dx)
        .collect();
    let ys: Vec<f64> = (0..N)
        .map(|j| cy - (j as f64 - TARGET as f64) * dy)
        .collect();

    let mut cols = Vec::with_capacity(N * N);
    let mut rows = Vec::with_capacity(N * N);
    for r in 0..N {
        for c in 0..N {
            cols.push(c as f32);
            rows.push(r as f32);
        }
    }

    let mut x_attrs = json!({ "_ARRAY_DIMENSIONS": ["x"] });
    if let Some(u) = x_units {
        x_attrs["units"] = json!(u);
    }
    let mut y_attrs = json!({ "_ARRAY_DIMENSIONS": ["y"] });
    if let Some(u) = y_units {
        y_attrs["units"] = json!(u);
    }

    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "spatial_ref/.zarray": {
                "zarr_format": 2, "shape": [], "chunks": [],
                "dtype": "<i4", "compressor": null, "fill_value": 0, "order": "C", "filters": null
            },
            "spatial_ref/.zattrs": gm_attrs,
            "x/.zarray": {
                "zarr_format": 2, "shape": [N], "chunks": [N],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "x/.zattrs": x_attrs,
            "y/.zarray": {
                "zarr_format": 2, "shape": [N], "chunks": [N],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "y/.zattrs": y_attrs,
            "col/.zarray": {
                "zarr_format": 2, "shape": [N, N], "chunks": [N, N],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "col/.zattrs": {
                "_ARRAY_DIMENSIONS": ["y", "x"],
                "grid_mapping": "spatial_ref"
            },
            "row/.zarray": {
                "zarr_format": 2, "shape": [N, N], "chunks": [N, N],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "row/.zattrs": {
                "_ARRAY_DIMENSIONS": ["y", "x"],
                "grid_mapping": "spatial_ref"
            }
        }
    });

    write_file(dir, ".zmetadata", zmeta.to_string().as_bytes());
    write_file(dir, "spatial_ref/0", &0i32.to_le_bytes());
    write_file(dir, "x/0", &f64_le(&xs));
    write_file(dir, "y/0", &f64_le(&ys));
    write_file(dir, "col/0.0", &f32_le(&cols));
    write_file(dir, "row/0.0", &f32_le(&rows));
}

async fn assert_point_hits_target(
    engine: &std::sync::Arc<cogzilla_server::engine::TileEngine>,
    store_dir: &Path,
    lon: f64,
    lat: f64,
    label: &str,
) {
    let col_uri = format!(
        "/zarr/point/{lon},{lat}?url={}&variable=col",
        store_dir.display()
    );
    let row_uri = format!(
        "/zarr/point/{lon},{lat}?url={}&variable=row",
        store_dir.display()
    );
    let col_val = get_json(engine, &col_uri).await["values"][0]
        .as_f64()
        .expect("col value");
    let row_val = get_json(engine, &row_uri).await["values"][0]
        .as_f64()
        .expect("row value");
    assert_eq!(
        (col_val.round() as i32, row_val.round() as i32),
        (31, 31),
        "{label}: expected pixel (31, 31) at ({lon}, {lat}), got ({col_val}, {row_val})"
    );
}

#[tokio::test]
async fn issue_1165_rioxarray_datum_shifts_linear_units_and_2m_gate() {
    let tmp = TempDir::new("zarr_1165_cf_crs");
    let engine = test_engine();

    // 1. rioxarray EPSG:27700 (OSGB36 / British National Grid, ~107.5 m shift from WGS84)
    let (lon_uk, lat_uk) = (-0.1276, 51.5072);
    let (cx_bng, cy_bng) = CrsModel::from_epsg(27700)
        .unwrap()
        .from_lonlat_deg(lon_uk, lat_uk);
    let bng_dir = tmp.path().join("epsg27700.zarr");
    write_xy_index_store(
        &bng_dir,
        &XyIndexGrid { cx: cx_bng, cy: cy_bng, dx: 2.0, dy: 2.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 49.0,
            "longitude_of_central_meridian": -2.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0,
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6,
            "crs_wkt": r#"PROJCRS["OSGB36 / British National Grid",ID["EPSG",27700]]"#
        }),
    );
    assert_point_hits_target(&engine, &bng_dir, lon_uk, lat_uk, "rioxarray EPSG:27700").await;

    // 2. rioxarray EPSG:4267 (NAD27 geographic, ~36 m shift from WGS84)
    let (lon_sf, lat_sf) = (-122.4194, 37.7749);
    let (cx_nad27, cy_nad27) = CrsModel::from_epsg(4267)
        .unwrap()
        .from_lonlat_deg(lon_sf, lat_sf);
    let nad27_dir = tmp.path().join("epsg4267.zarr");
    write_xy_index_store(
        &nad27_dir,
        &XyIndexGrid { cx: cx_nad27, cy: cy_nad27, dx: 0.000_02, dy: 0.000_02, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_378_206.4,
            "inverse_flattening": 294.978_698_213_898,
            "crs_wkt": r#"GEOGCRS["NAD27",ID["EPSG",4267]]"#
        }),
    );
    assert_point_hits_target(&engine, &nad27_dir, lon_sf, lat_sf, "rioxarray EPSG:4267").await;

    // 3. rioxarray EPSG:2227 (CA State Plane Zone 3 in US survey feet, no `units` on x/y)
    let (cx_2227, cy_2227) = CrsModel::from_epsg(2227)
        .unwrap()
        .from_lonlat_deg(lon_sf, lat_sf);
    let ca_dir = tmp.path().join("epsg2227.zarr");
    write_xy_index_store(
        &ca_dir,
        &XyIndexGrid { cx: cx_2227, cy: cy_2227, dx: 10.0, dy: 10.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": [37.066_666_666_666_67, 38.433_333_333_333_33],
            "latitude_of_projection_origin": 36.5,
            "longitude_of_central_meridian": -120.5,
            "false_easting": 6_561_666.666_666_667,
            "false_northing": 1_640_416.666_666_667,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_222_101,
            "crs_wkt": r#"PROJCRS["NAD83 / California zone 3 (ftUS)",ID["EPSG",2227]]"#
        }),
    );
    assert_point_hits_target(&engine, &ca_dir, lon_sf, lat_sf, "rioxarray EPSG:2227").await;

    // 4. Hand-written CF transverse_mercator with `units: "km"` on x and y
    let (lon_km, lat_km) = (-1.5, 52.0);
    let (xm, ym) = CrsModel::from_epsg(32630)
        .unwrap()
        .from_lonlat_deg(lon_km, lat_km);
    let km_dir = tmp.path().join("cf_tm_km.zarr");
    write_xy_index_store(
        &km_dir,
        &XyIndexGrid { cx: xm / 1000.0, cy: ym / 1000.0, dx: 1.0, dy: 1.0, x_units: Some("km"), y_units: Some("km") },
        json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -3.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500.0,
            "false_northing": 0.0
        }),
    );
    assert_point_hits_target(&engine, &km_dir, lon_km, lat_km, "CF transverse_mercator km").await;

    // 5. CF-only non-WGS84 ellipsoid (Airy 1830, no EPSG, no towgs84) -> refused with HTTP 400
    let airy_dir = tmp.path().join("cf_airy_no_epsg.zarr");
    write_xy_index_store(
        &airy_dir,
        &XyIndexGrid { cx: cx_bng, cy: cy_bng, dx: 10.0, dy: 10.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 49.0,
            "longitude_of_central_meridian": -2.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0,
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6
        }),
    );
    let info_resp = get(
        &engine,
        &format!("/zarr/info?url={}&variable=col", airy_dir.display()),
    )
    .await;
    assert_eq!(
        info_resp.status,
        StatusCode::BAD_REQUEST,
        "CF-only Airy 1830 without EPSG/towgs84 must return 400, got {}: {}",
        info_resp.status,
        String::from_utf8_lossy(&info_resp.body)
    );
    let bounds_resp = get(
        &engine,
        &format!("/zarr/bounds?url={}&variable=col", airy_dir.display()),
    )
    .await;
    assert_eq!(bounds_resp.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn issue_1166_cf_polar_stereographic_variant_a_b_poles_and_central_meridian() {
    let tmp = TempDir::new("zarr_1166_polar_stereo");
    let engine = test_engine();

    // 1. rioxarray EPSG:32661 (UPS North, variant A) centered on (20°E, 80°N), 1 km grid
    let (cx_32661, cy_32661) = CrsModel::from_epsg(32661)
        .unwrap()
        .from_lonlat_deg(20.0, 80.0);
    let ups_n_dir = tmp.path().join("epsg32661.zarr");
    write_xy_index_store(
        &ups_n_dir,
        &XyIndexGrid { cx: cx_32661, cy: cy_32661, dx: 1000.0, dy: 1000.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 2_000_000.0,
            "false_northing": 2_000_000.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "crs_wkt": r#"PROJCRS["WGS 84 / UPS North (E,N)",ID["EPSG",32661]]"#
        }),
    );
    assert_point_hits_target(&engine, &ups_n_dir, 20.0, 80.0, "rioxarray EPSG:32661").await;
    let bounds_32661 = get_json(
        &engine,
        &format!("/zarr/bounds?url={}&variable=col", ups_n_dir.display()),
    )
    .await;
    let b = bounds_32661["bounds"].as_array().expect("bounds array");
    let (min_lon, min_lat, max_lon, max_lat) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    assert!(
        min_lat > 79.0 && max_lat < 81.0 && min_lon < 20.0 && max_lon > 20.0,
        "unexpected EPSG:32661 bounds: [{min_lon}, {min_lat}, {max_lon}, {max_lat}]"
    );
    let preview_resp = get(
        &engine,
        &format!(
            "/zarr/preview.png?url={}&variable=col&rescale=0,63",
            ups_n_dir.display()
        ),
    )
    .await;
    assert_eq!(preview_resp.status, StatusCode::OK);

    // 2. CF-only Variant A with non-zero central meridian (-45°), North Pole
    let model_a_n = CrsModel::PolarStereographic(cogzilla_proj::PolarStereographic::new_pole_scale(
        cogzilla_proj::Ellipsoid::WGS84,
        false,
        0.994,
        -45.0,
        0.0,
        0.0,
    ));
    let (cx_an, cy_an) = model_a_n.from_lonlat_deg(-30.0, 78.0);
    let cf_a_n_dir = tmp.path().join("cf_ps_a_north_m45.zarr");
    write_xy_index_store(
        &cf_a_n_dir,
        &XyIndexGrid { cx: cx_an, cy: cy_an, dx: 1000.0, dy: 1000.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": -45.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 0.0,
            "false_northing": 0.0
        }),
    );
    assert_point_hits_target(
        &engine,
        &cf_a_n_dir,
        -30.0,
        78.0,
        "CF polar_stereographic variant A north lon0=-45",
    )
    .await;
    let bounds_an = get_json(
        &engine,
        &format!("/zarr/bounds?url={}&variable=col", cf_a_n_dir.display()),
    )
    .await;
    let ban = bounds_an["bounds"].as_array().unwrap();
    assert!(
        ban[1].as_f64().unwrap() > 75.0 && ban[3].as_f64().unwrap() < 82.0,
        "north variant A bounds should be in northern hemisphere: {ban:?}"
    );

    // 3. CF-only Variant A South Pole (UPS South / EPSG:32761 params)
    let (cx_as, cy_as) = CrsModel::from_epsg(32761)
        .unwrap()
        .from_lonlat_deg(20.0, -80.0);
    let cf_a_s_dir = tmp.path().join("cf_ps_a_south.zarr");
    write_xy_index_store(
        &cf_a_s_dir,
        &XyIndexGrid { cx: cx_as, cy: cy_as, dx: 1000.0, dy: 1000.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": -90.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 2_000_000.0,
            "false_northing": 2_000_000.0
        }),
    );
    assert_point_hits_target(
        &engine,
        &cf_a_s_dir,
        20.0,
        -80.0,
        "CF polar_stereographic variant A south",
    )
    .await;

    // 4. CF-only Variant B (`standard_parallel`), North (EPSG:3413) & South (EPSG:3031)
    let (cx_3413, cy_3413) = CrsModel::from_epsg(3413)
        .unwrap()
        .from_lonlat_deg(-45.0, 72.0);
    let cf_b_n_dir = tmp.path().join("cf_ps_b_north.zarr");
    write_xy_index_store(
        &cf_b_n_dir,
        &XyIndexGrid { cx: cx_3413, cy: cy_3413, dx: 1000.0, dy: 1000.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "polar_stereographic",
            "standard_parallel": 70.0,
            "straight_vertical_longitude_from_pole": -45.0,
            "false_easting": 0.0,
            "false_northing": 0.0
        }),
    );
    assert_point_hits_target(
        &engine,
        &cf_b_n_dir,
        -45.0,
        72.0,
        "CF polar_stereographic variant B north",
    )
    .await;

    let (cx_3031, cy_3031) = CrsModel::from_epsg(3031)
        .unwrap()
        .from_lonlat_deg(15.0, -75.0);
    let cf_b_s_dir = tmp.path().join("cf_ps_b_south.zarr");
    write_xy_index_store(
        &cf_b_s_dir,
        &XyIndexGrid { cx: cx_3031, cy: cy_3031, dx: 1000.0, dy: 1000.0, x_units: None, y_units: None },
        json!({
            "grid_mapping_name": "polar_stereographic",
            "standard_parallel": -71.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "false_easting": 0.0,
            "false_northing": 0.0
        }),
    );
    assert_point_hits_target(
        &engine,
        &cf_b_s_dir,
        15.0,
        -75.0,
        "CF polar_stereographic variant B south",
    )
    .await;
}
