use cogzilla_proj::CrsModel;
use cogzilla_zonal::{
    PolygonMask, StatsOptions, compute_exact_grid_polygon_stats_in_crs,
    wgs84::geographic_cell_area_m2,
};
use serde_json::{Value, json};

fn grid_stats(
    geom: Value,
    bbox: [f64; 4],
    crs: &CrsModel,
    pixels: &[f32],
    opts: &StatsOptions,
) -> Value {
    let (mask, _) = PolygonMask::from_geojson(&geom).unwrap();
    compute_exact_grid_polygon_stats_in_crs(
        &[("b1", "", pixels)],
        bbox,
        crs,
        pixels.len(),
        1,
        &mask,
        opts,
    )
    .unwrap()["b1"]
        .clone()
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Value {
    json!({"type":"Polygon", "coordinates":[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]})
}

#[test]
fn nonlinear_projection_preserves_source_triangle_edges() {
    let crs = CrsModel::WEB_MERCATOR;
    let (x, y) = crs.from_lonlat_deg_raw(1., 80.);
    let triangle = json!({"type":"Polygon","coordinates":[[[0,0],[1,80],[0,80],[0,0]]]});
    let stats = grid_stats(
        triangle,
        [0., 0., x, y],
        &crs,
        &[1.],
        &StatsOptions::default(),
    );
    // GEOS area after projecting 65,536 equal source-edge subdivisions.
    assert!((stats["count"].as_f64().unwrap() - 0.63785213).abs() < 1e-6);
    // Independently integrate the WGS84 latitude bands [80 * lon, 80] over lon = 0..1°.
    assert!((stats["area"].as_f64().unwrap() / 279_053_651_383.0 - 1.0).abs() < 3e-6);
}

#[test]
fn collection_area_and_area_weights_only_include_polygons() {
    for other in [
        json!({"type":"Point","coordinates":[1.5,0.5]}),
        json!({"type":"LineString","coordinates":[[1,0.5],[2,0.5]]}),
    ] {
        let gc = json!({"type":"GeometryCollection","geometries":[rect(0.,0.,1.,1.),other]});
        for weighted in [false, true] {
            let opts = StatsOptions {
                area_weighted: weighted,
                categorical: true,
                ..Default::default()
            };
            let stats = grid_stats(
                gc.clone(),
                [0., 0., 2., 1.],
                &CrsModel::WGS84,
                &[1., 9.],
                &opts,
            );
            assert_eq!(stats["count"], 2.0);
            assert_eq!(stats["mean"], if weighted { 1.0 } else { 5.0 });
            assert_eq!(stats["area"], geographic_cell_area_m2([0., 0.], [1., 1.]));
            assert_eq!(stats["category_areas"]["9"], 0.0);
        }
        let stats = grid_stats(
            gc,
            [0., 0., 2., 1.],
            &CrsModel::WGS84,
            &[f32::NAN, 9.],
            &StatsOptions::default(),
        );
        assert_eq!(stats["count"], 1.0);
        assert_eq!(stats["area"], 0.0);
        assert!(stats["mean"].is_null());
    }
}

#[test]
fn polar_boundary_integrates_only_the_covered_strip() {
    for weighted in [false, true] {
        let opts = StatsOptions {
            area_weighted: weighted,
            categorical: true,
            ..Default::default()
        };
        let stats = grid_stats(
            rect(0., 89.5, 1., 90.),
            [0., 89., 1., 90.],
            &CrsModel::WGS84,
            &[2.],
            &opts,
        );
        assert_eq!(stats["count"], 0.5);
        assert!((stats["area"].as_f64().unwrap() - 27_217_230.).abs() < 1.0);
        assert_eq!(stats["category_areas"]["2"], stats["area"]);
    }
}

#[test]
fn meridian_in_one_cell_has_wgs84_inverse_distance() {
    let geom = json!({"type":"LineString","coordinates":[[0,0],[0,80]]});
    let stats = grid_stats(
        geom,
        [-1., 0., 1., 80.],
        &CrsModel::WGS84,
        &[1.],
        &StatsOptions::default(),
    );
    assert!((stats["length"].as_f64().unwrap() - 8_885_139.87).abs() < 0.01);
}

#[test]
fn tiny_rectangle_half_outside_keeps_fractional_count() {
    let w = 2.0_f64.powi(-13);
    let geom = rect(-w, 0.5, w, 0.5 + 2.0_f64.powi(-10));
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = grid_stats(geom, [0., 0., 1., 1.], &CrsModel::WGS84, &[3.], &opts);
    assert_eq!(stats["count"], 2.0_f64.powi(-23));
    assert_eq!(stats["valid_percent"], 50.0);
    assert_eq!(stats["categories"]["3"], stats["count"]);
}
