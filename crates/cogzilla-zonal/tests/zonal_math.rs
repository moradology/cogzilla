use cogzilla_proj::CrsModel;
use cogzilla_zonal::{
    HistDtype, PolygonMask, StatsOptions, WeightedGeom, WeightedStatsParams,
    compute_exact_grid_polygon_stats_in_crs, compute_typed_weighted_f64_band_stats,
    wgs84_geographic_cell_area_m2,
};
use serde_json::{Value, json};

fn grid_stats(geom: Value, bbox: [f64; 4], crs: &CrsModel, pixels: &[f32], opts: &StatsOptions) -> Value {
    let (mask, _) = PolygonMask::from_geojson(&geom).unwrap();
    compute_exact_grid_polygon_stats_in_crs(&[("b1", "", pixels)], bbox, crs, pixels.len(), 1, &mask, opts)
        .unwrap()["b1"]
        .clone()
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Value {
    json!({"type":"Polygon", "coordinates":[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]})
}

#[test]
fn nonlinear_projection_preserves_source_triangle_edges() {
    let crs = CrsModel::Epsg3857;
    let (x, y) = crs.from_lonlat_deg(1., 80.);
    let triangle = json!({"type":"Polygon","coordinates":[[[0,0],[1,80],[0,80],[0,0]]]});
    let stats = grid_stats(triangle, [0., 0., x, y], &crs, &[1.], &StatsOptions::default());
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
            let opts = StatsOptions { area_weighted: weighted, categorical: true, ..Default::default() };
            let stats = grid_stats(gc.clone(), [0., 0., 2., 1.], &CrsModel::Geographic, &[1., 9.], &opts);
            assert_eq!(stats["count"], 2.0);
            assert_eq!(stats["mean"], if weighted { 1.0 } else { 5.0 });
            assert_eq!(stats["area"], wgs84_geographic_cell_area_m2(0., 1., 0., 1.));
            assert_eq!(stats["category_areas"]["9"], 0.0);
        }
        let stats = grid_stats(
            gc,
            [0., 0., 2., 1.],
            &CrsModel::Geographic,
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
        let opts = StatsOptions { area_weighted: weighted, categorical: true, ..Default::default() };
        let stats =
            grid_stats(rect(0., 89.5, 1., 90.), [0., 89., 1., 90.], &CrsModel::Geographic, &[2.], &opts);
        assert_eq!(stats["count"], 0.5);
        assert!((stats["area"].as_f64().unwrap() - 27_217_230.).abs() < 1.0);
        assert_eq!(stats["category_areas"]["2"], stats["area"]);
    }
}

#[test]
fn meridian_in_one_cell_has_wgs84_inverse_distance() {
    let geom = json!({"type":"LineString","coordinates":[[0,0],[0,80]]});
    let stats = grid_stats(geom, [-1., 0., 1., 80.], &CrsModel::Geographic, &[1.], &StatsOptions::default());
    assert!((stats["length"].as_f64().unwrap() - 8_885_139.87).abs() < 0.01);
}

#[test]
fn tiny_rectangle_half_outside_keeps_fractional_count() {
    let w = 2.0_f64.powi(-13);
    let geom = rect(-w, 0.5, w, 0.5 + 2.0_f64.powi(-10));
    let opts = StatsOptions { categorical: true, ..Default::default() };
    let stats = grid_stats(geom, [0., 0., 1., 1.], &CrsModel::Geographic, &[3.], &opts);
    assert_eq!(stats["count"], 2.0_f64.powi(-23));
    assert_eq!(stats["valid_percent"], 50.0);
    assert_eq!(stats["categories"]["3"], stats["count"]);
}

fn weighted(values: &[f64], cov: &[f64], opts: &StatsOptions) -> Value {
    compute_typed_weighted_f64_band_stats(
        values,
        &WeightedStatsParams {
            cov,
            win_w: values.len(),
            win_h: 1,
            geom: WeightedGeom::Point,
            area_weighted: false,
            description: "",
            opts,
        },
    )
}

#[test]
fn typed_histogram_preserves_f64_endpoints_and_explicit_override() {
    let mut opts = StatsOptions { histogram_bins: 2, ..Default::default() };
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    assert_eq!(stats["histogram"][0], json!([1.0, 1.0]));
    opts.hist_dtype = Some(HistDtype::Float32);
    let stats = weighted(&[0.1, 0.7], &[1., 1.], &opts);
    assert_eq!(stats["histogram"][1][0], f64::from(0.1_f32));
    assert_eq!(stats["histogram"][1][2], f64::from(0.7_f32));
}

#[test]
fn midpoint_quantiles_group_equal_values_before_interpolation() {
    let opts = StatsOptions { percentiles: vec![50.0], ..Default::default() };
    for cov in [[0.25, 0.75, 1.], [0.75, 0.25, 1.]] {
        let stats = weighted(&[0., 0., 10.], &cov, &opts);
        assert_eq!(stats["median"], 5.0);
        assert_eq!(stats["percentile_50"], 5.0);
    }
    let stats = weighted(&[0., 0., 10.], &[1.; 3], &opts);
    assert!((stats["median"].as_f64().unwrap() - 10. / 3.).abs() < 1e-14);
}

#[test]
fn weighted_moments_and_quantiles_survive_extreme_ranges_and_offsets() {
    for cov in [[1., 1.], [0.5, 0.5]] {
        let stats = weighted(&[-1e308, 1e308], &cov, &StatsOptions::default());
        assert_eq!(stats["std"], 1e308);
        assert_eq!(stats["median"], 0.0);
        let a = 2.0_f64.powi(53);
        let stats = weighted(&[a, a + 2.], &cov, &StatsOptions::default());
        assert_eq!(stats["std"], 1.0);
        assert!(stats["histogram"]["error"].is_string());
    }
}
