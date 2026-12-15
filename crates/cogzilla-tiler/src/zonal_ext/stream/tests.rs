use super::*;
use parqour::geoparquet::{GeoCrs, GeoCrsState};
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
    let (crs_override, _) =
        resolve_zone_crs_and_bbox(Some(&explicit_utm), Some(&unknown_info), wgs84_bounds, None)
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
    let (crs, _) = resolve_zone_crs_and_bbox(None, Some(&crs84_info), wgs84_bounds, None).unwrap();
    assert!(crs.is_none());

    // Explicit projected CRS (EPSG:32610) -> Some(CrsModel)
    let utm_json = json!({
        "type": "ProjectedCRS",
        "name": "WGS 84 / UTM zone 10N",
        "id": { "authority": "EPSG", "code": 32610 }
    });
    let utm_info =
        ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(GeoCrs::from_json(&utm_json).unwrap()));
    let (crs, _) = resolve_zone_crs_and_bbox(None, Some(&utm_info), wgs84_bounds, None).unwrap();
    assert!(
        crs.is_some(),
        "Projected EPSG:32610 must resolve to projected CrsModel"
    );
}

#[test]
fn geoparquet_projjson_foot_unit_parameters_are_converted_to_metres() {
    // EPSG:2230 (NAD83 / California zone 6, US survey feet): false easting and
    // northing are declared in feet and must be converted before comparison.
    let ftus = 1200.0 / 3937.0;
    let unit = json!({"type": "LinearUnit", "name": "US survey foot", "conversion_factor": ftus});
    let deg = json!("degree");
    let param = |name: &str, value: f64, unit: &serde_json::Value| json!({"name": name, "value": value, "unit": unit});
    let raw = json!({
        "type": "ProjectedCRS",
        "base_crs": {
            "type": "GeographicCRS",
            "datum": {"name": "North American Datum 1983",
                      "ellipsoid": {"name": "GRS 1980", "semi_major_axis": 6378137.0,
                                    "inverse_flattening": 298.257222101}}
        },
        "conversion": {
            "method": {"name": "Lambert Conic Conformal (2SP)"},
            "parameters": [
                param("Latitude of false origin", 32.0 + 10.0 / 60.0, &deg),
                param("Longitude of false origin", -116.25, &deg),
                param("Latitude of 1st standard parallel", 33.0 + 53.0 / 60.0, &deg),
                param("Latitude of 2nd standard parallel", 32.0 + 47.0 / 60.0, &deg),
                param("Easting at false origin", 6_561_666.667, &unit),
                param("Northing at false origin", 1_640_416.667, &unit),
            ]
        },
        "coordinate_system": {"subtype": "Cartesian", "axis": [
            {"name": "Easting", "abbreviation": "X", "direction": "east", "unit": unit},
            {"name": "Northing", "abbreviation": "Y", "direction": "north", "unit": unit}
        ]}
    });
    let model = CrsModel::from_epsg(2230).unwrap();
    validate_geoparquet_projjson(&raw, 2230, &model)
        .expect("foot-unit PROJJSON must match EPSG:2230 after unit conversion");

    // Same raw values mislabelled as metres must still be rejected.
    let mut bad = raw.clone();
    bad["conversion"]["parameters"][4]["unit"] = json!("metre");
    bad["conversion"]["parameters"][5]["unit"] = json!("metre");
    bad["coordinate_system"]["axis"][0]["unit"] = json!("metre");
    bad["coordinate_system"]["axis"][1]["unit"] = json!("metre");
    assert!(validate_geoparquet_projjson(&bad, 2230, &model).is_err());
}

#[test]
fn wide_thin_raster_keeps_utm_zone_at_parallel_minimum() {
    let utm = CrsModel::from_epsg(32614).unwrap();
    let raster = SpatialFilter::Bounds([-102., 39., -97.2, 39.005]);
    let (_, filter) = resolve_zone_crs_and_bbox(Some(&utm), None, raster, None).unwrap();
    let wgs = CrsModel::WGS84;
    let transform = wgs.transformer_to(&utm);
    // The old five longitude samples missed the minimum at -99 by over 100 m.
    for lon in [-99.01, -99., -98.99] {
        for lat in [39.0002, 39.0006] {
            let (x, y) = transform.point(lon, lat).unwrap();
            assert!(y < 4316901.12);
            match filter {
                SpatialFilter::Unrestricted => (),
                SpatialFilter::Bounds([w, s, e, n]) => {
                    assert!((w..=e).contains(&x) && (s..=n).contains(&y))
                }
                SpatialFilter::Empty => panic!("discarded UTM zone"),
            }
        }
    }
}
