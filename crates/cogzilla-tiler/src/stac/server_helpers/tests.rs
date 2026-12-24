use cogzilla_proj::CrsModel;

use super::{reproject_wgs84_bounds, resolve_query_dims};
use crate::error::TilerError;

#[test]
fn reproject_wgs84_bounds_geographic_and_epsg3857() {
    let wgs = [-122.5, 37.5, -122.0, 38.0];
    assert_eq!(reproject_wgs84_bounds(wgs, &CrsModel::WGS84).unwrap(), wgs);

    let merc = reproject_wgs84_bounds(wgs, &CrsModel::WEB_MERCATOR).unwrap();
    let (x0, y0) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(wgs[0], wgs[1]);
    let (x1, y1) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(wgs[2], wgs[3]);
    assert!((merc[0] - x0).abs() < 1e-6);
    assert!((merc[1] - y0).abs() < 1e-6);
    assert!((merc[2] - x1).abs() < 1e-6);
    assert!((merc[3] - y1).abs() < 1e-6);
    assert_eq!(
        merc,
        crate::geo::reproject_wgs84_bounds(wgs, &CrsModel::WEB_MERCATOR).unwrap()
    );

    // Global bounds in Web Mercator clamp polar latitudes to WEB_MERCATOR_MAX_LAT.
    let global =
        reproject_wgs84_bounds([-180.0, -90.0, 180.0, 90.0], &CrsModel::WEB_MERCATOR).unwrap();
    let limit = cogzilla_proj::ORIGIN_SHIFT;
    assert!((global[0] + limit).abs() < 1e-3);
    assert!((global[1] + limit).abs() < 1e-3);
    assert!((global[2] - limit).abs() < 1e-3);
    assert!((global[3] - limit).abs() < 1e-3);
}

#[test]
fn reproject_wgs84_bounds_utm_and_antimeridian() {
    let utm18n = CrsModel::from_epsg(32618).unwrap();
    let wgs = [-75.5, 40.0, -74.5, 41.0];
    let proj = reproject_wgs84_bounds(wgs, &utm18n).unwrap();
    assert_eq!(
        proj,
        crate::geo::reproject_wgs84_bounds(wgs, &utm18n).unwrap()
    );
    let (cx, cy) = utm18n.from_lonlat_deg_raw(-75.0, 40.5);
    assert!(cx > proj[0] && cx < proj[2] && cy > proj[1] && cy < proj[3]);

    // Antimeridian-crossing Fiji bounds in UTM 01S stay compact (< 1000 km wide).
    let utm01s = CrsModel::from_epsg(32701).unwrap();
    let fiji = reproject_wgs84_bounds([177.0, -20.0, -178.0, -16.0], &utm01s).unwrap();
    let (fx, fy) = utm01s.from_lonlat_deg_raw(179.5, -18.0);
    assert!(fx >= fiji[0] && fx <= fiji[2] && fy >= fiji[1] && fy <= fiji[3]);
    assert!((fiji[2] - fiji[0]) < 1_000_000.0);
}

#[test]
fn reproject_wgs84_bounds_polar_clamping_and_invalid_bounds() {
    let utm31n = CrsModel::from_epsg(32631).unwrap();
    // Global WGS84 bounds clamp to ±89.35° for TransverseMercator and succeed.
    let global_utm = reproject_wgs84_bounds([-180.0, -90.0, 180.0, 90.0], &utm31n).unwrap();
    assert!(global_utm.iter().all(|v| v.is_finite()));
    assert!(global_utm[0] < global_utm[2] && global_utm[1] < global_utm[3]);

    // Strictly polar bands collapse after ±89.35° clamping and return BadRequest.
    assert!(matches!(
        reproject_wgs84_bounds([0.0, 89.5, 10.0, 90.0], &utm31n),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        reproject_wgs84_bounds([0.0, -90.0, 10.0, -89.5], &utm31n),
        Err(TilerError::BadRequest(_))
    ));

    // Non-finite and degenerate bounds return BadRequest for projected CRSes.
    for bad in [
        [f64::NAN, 0.0, 10.0, 10.0],
        [0.0, f64::NEG_INFINITY, 10.0, 10.0],
        [10.0, 20.0, 10.0, 30.0],
        [10.0, 20.0, 20.0, 20.0],
    ] {
        assert!(
            matches!(
                reproject_wgs84_bounds(bad, &CrsModel::WEB_MERCATOR),
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for {bad:?}"
        );
    }
}

#[test]
fn resolve_query_dims_matches_plan_dims() {
    for (dw, dh, rw, rh) in [
        (512, 256, None, None),
        (512, 256, Some(1024), None),
        (512, 256, None, Some(128)),
        (512, 256, Some(300), Some(400)),
        (8000, 4000, None, None),
    ] {
        assert_eq!(
            resolve_query_dims(dw, dh, rw, rh),
            crate::plan::dims::resolve_query_dims(dw, dh, rw, rh),
        );
    }
}

#[test]
fn single_epoch_stac_point_names_bands_by_description_3291() {
    use serde_json::json;
    let assemble = |point: serde_json::Value, expr: Option<&str>| {
        super::assemble_single_epoch_stac_point(
            vec!["img".into()],
            vec![Some(point)],
            vec![(None, None)],
            "stac",
            expr,
            None,
            false,
            &[],
            &[3u16.into()],
            (0.0, 0.0),
        )
        .unwrap()["band_descriptions"]
            .clone()
    };
    let point = |descriptions: serde_json::Value| {
        json!({
            "values": [1, 2, 3],
            "band_names": ["b1", "b2", "b3"],
            "band_descriptions": descriptions,
        })
    };
    assert_eq!(
        assemble(point(json!(["red", "", "blue"])), None),
        json!(["img_red", "img_b2", "img_blue"])
    );
    assert_eq!(
        assemble(point(json!([])), None),
        json!(["img_b1", "img_b2", "img_b3"])
    );
    // Expressions keep naming bands by number.
    assert_eq!(
        assemble(point(json!(["red", "green", "blue"])), Some("b1+b3")),
        json!(["img_b1+img_b3"])
    );
}
