use super::*;

#[test]
fn resolved_dem_grid_matches_mean_spacing_ground_meters_and_f64_tie() {
    let tpi = |rm: f32| DemAlgorithm::Tpi {
        radius: 1,
        radius_m: Some(rm),
        normalize: false,
    };

    // 1. Rectangular 10m x 30m EPSG:3857 bbox at equator: mean spacing is 20m -> r = 2.
    let rect = ResolvedDemGrid::from_bbox(
        tpi(40.0),
        [0.0, -150.0, 100.0, 150.0],
        &cogzilla_proj::CrsModel::WEB_MERCATOR,
        10,
        10,
    );
    assert_eq!(
        rect.algorithm,
        DemAlgorithm::Tpi {
            radius: 2,
            radius_m: None,
            normalize: false
        }
    );
    assert_eq!(rect.halo, 2);

    // 2. 60°N Web Mercator: 100m map spacing -> 50m ground spacing -> 200m / 50m = r 4.
    let (_, y60) = cogzilla_proj::CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(0.0, 60.0);
    let merc60 = ResolvedDemGrid::from_bbox(
        tpi(200.0),
        [0.0, y60 - 500.0, 1000.0, y60 + 500.0],
        &cogzilla_proj::CrsModel::WEB_MERCATOR,
        10,
        10,
    );
    assert_eq!(
        merc60.algorithm,
        DemAlgorithm::Tpi {
            radius: 4,
            radius_m: None,
            normalize: false
        }
    );
    assert_eq!(merc60.halo, 4);
    assert!((merc60.dx_m - 50.0).abs() < 0.05);

    // 3. f64 tie-break: dx = 1, dy = 1 + 2^-23 => mean > 1 => 2.5 / mean < 2.5 => r = 2.
    let tie =
        ResolvedDemGrid::from_scaled(tpi(2.5), 1.0, 1.0 + 2.0_f64.powi(-23), false, None, 1e-9);
    assert_eq!(
        tie.algorithm,
        DemAlgorithm::Tpi {
            radius: 2,
            radius_m: None,
            normalize: false
        }
    );
    assert_eq!(tie.halo, 2);
}
