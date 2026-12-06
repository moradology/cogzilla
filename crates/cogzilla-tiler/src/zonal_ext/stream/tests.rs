use super::*;
use cogzilla_parquet::{GeoCrs, GeoCrsState};
use serde_json::json;

#[test]
fn resolve_zone_crs_distinguishes_default_unknown_crs84_and_projected() {
    let wgs84_bounds = SpatialFilter::Bounds([-122.5, 37.7, -122.4, 37.8]);

    // Omitted CRS -> DefaultCrs84 -> None (WGS84 lon/lat) + WGS84 query bbox
    let default_info = ZoneCrsInfo::GeoParquet(GeoCrsState::DefaultCrs84);
    let (crs, qbbox) =
        resolve_zone_crs_and_bbox(None, Some(&default_info), wgs84_bounds, None).unwrap();
    assert!(crs.is_none(), "DefaultCrs84 should resolve to WGS84 (None)");
    assert!(
        matches!(qbbox, SpatialFilter::Bounds(_)),
        "DefaultCrs84 should preserve WGS84 query bbox"
    );

    // Explicit `"crs": null` -> Unknown -> BadRequest when no explicit coord_crs override
    let unknown_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Unknown);
    let err = resolve_zone_crs_and_bbox(None, Some(&unknown_info), wgs84_bounds, None)
        .expect_err("Unknown GeoParquet CRS must be rejected when coord_crs is absent");
    assert!(
        matches!(err, TilerError::BadRequest(ref msg) if msg.contains("unknown CRS")),
        "expected BadRequest mentioning unknown CRS, got {err:?}"
    );

    // Explicit `"crs": null` with explicit coord_crs override -> allowed
    let explicit_utm = CrsModel::from_epsg(32610).unwrap();
    let (crs_override, _) = resolve_zone_crs_and_bbox(
        Some(&explicit_utm),
        Some(&unknown_info),
        wgs84_bounds,
        None,
    )
    .unwrap();
    assert!(crs_override.is_some());

    // Explicit OGC:CRS84 -> WGS84 (None)
    let crs84_json = json!({
        "type": "GeographicCRS",
        "name": "WGS 84 (CRS84)",
        "id": { "authority": "OGC", "code": "CRS84" }
    });
    let crs84_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(
        GeoCrs::from_json(&crs84_json).unwrap(),
    ));
    let (crs, _) =
        resolve_zone_crs_and_bbox(None, Some(&crs84_info), wgs84_bounds, None).unwrap();
    assert!(crs.is_none());

    // Explicit projected CRS (EPSG:32610) -> Some(CrsModel)
    let utm_json = json!({
        "type": "ProjectedCRS",
        "name": "WGS 84 / UTM zone 10N",
        "id": { "authority": "EPSG", "code": 32610 }
    });
    let utm_info = ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(
        GeoCrs::from_json(&utm_json).unwrap(),
    ));
    let (crs, _) =
        resolve_zone_crs_and_bbox(None, Some(&utm_info), wgs84_bounds, None).unwrap();
    assert!(crs.is_some(), "Projected EPSG:32610 must resolve to projected CrsModel");
}
