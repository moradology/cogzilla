//! Ignored differential oracle cases surfacing #2828, #2831, and #2833 (`cogzilla-catalog`).

use cogzilla_catalog::cql2::{self, Cql2Filter, RowValue, parse_rfc3339_to_utc_ns};
use cogzilla_catalog::zones::geojson_str_to_zone_features;
use cogzilla_catalog::{InMemoryCatalog, MosaicJsonCatalog, SceneCatalog, tile_to_quadkey};

#[test]
#[ignore = "tracks #2828: DATE('YYYY-MM-DD') collapses to midnight instant instead of full-day interval"]
fn cql2_date_during_matches_midday_timestamp_2828() {
    let filter = Cql2Filter::parse("T_DURING(datetime, DATE('2024-06-01'))", Some("cql2-text"))
        .expect("CQL2 filter parses");
    let (midday_ns, _) = parse_rfc3339_to_utc_ns("2024-06-01T12:00:00Z").unwrap();
    let matched = filter.eval_row(&|prop| match prop {
        "datetime" => Some(RowValue::TimestampNs(midday_ns)),
        _ => None,
    });
    assert!(
        matched,
        "2024-06-01T12:00:00Z must satisfy T_DURING(datetime, DATE('2024-06-01'))"
    );
}

#[test]
#[ignore = "tracks #2828: CQL2-Text is_date accepts impossible calendar dates like 2024-02-30"]
fn cql2_text_rejects_impossible_calendar_date_2828() {
    let res = cql2::to_json_exact("datetime = DATE('2024-02-30')");
    assert!(
        res.is_err(),
        "impossible calendar date 2024-02-30 must be rejected, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #2828: CQL2 WKT parser accepts overflowing decimal coordinates as f64::INFINITY and emits JSON null"]
fn cql2_wkt_rejects_non_finite_coordinates_2828() {
    let huge = "9".repeat(310);
    let expr = format!("S_INTERSECTS(geometry, POINT({huge} 0))");
    let res = cql2::to_json_exact(&expr);
    assert!(
        res.is_err(),
        "WKT with overflowing non-finite coordinate must be rejected, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #2831: RFC 8142 GeoJSONSeq parser rejects multiline pretty-printed records"]
fn geojson_seq_accepts_multiline_rfc8142_records_2831() {
    let rfc8142 = "\u{001e}{\n  \"type\": \"Point\",\n  \"coordinates\": [1.0, 2.0]\n}\n\u{001e}{\n  \"type\": \"Point\",\n  \"coordinates\": [3.0, 4.0]\n}\n";
    let features = geojson_str_to_zone_features(rfc8142, None)
        .expect("RFC 8142 multiline GeoJSONSeq records must parse");
    assert_eq!(features.len(), 2);
}

#[test]
#[ignore = "tracks #2833: InMemoryCatalog inherits supports_named_assets() == false despite storing named assets"]
fn in_memory_catalog_reports_named_assets_2833() {
    let fc = r#"{
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "item-1",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "geometry": {"type": "Polygon", "coordinates": [[[0,0],[1,0],[1,1],[0,1],[0,0]]]},
            "properties": {"datetime": "2024-06-01T00:00:00Z"},
            "assets": {
                "red": {"href": "s3://bucket/red.tif"},
                "nir": {"href": "s3://bucket/nir.tif"}
            }
        }]
    }"#;
    let cat = InMemoryCatalog::from_json_str(fc).expect("STAC FeatureCollection parses");
    assert!(
        cat.supports_named_assets(),
        "multi-asset InMemoryCatalog must report supports_named_assets() == true"
    );
    let mut names = cat.asset_names();
    names.sort();
    assert_eq!(names, vec!["nir".to_string(), "red".to_string()]);
}

#[test]
#[ignore = "tracks #2833: MosaicJsonCatalog silently drops quadkeys whose length != quadkey_zoom"]
fn mosaic_json_rejects_mismatched_length_quadkey_2833() {
    let mosaic = r#"{
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 2,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": {
            "0": ["s3://bucket/short.tif"]
        }
    }"#;
    let res = MosaicJsonCatalog::from_json_str(mosaic);
    assert!(
        res.is_err(),
        "quadkey '0' with length 1 != quadkey_zoom 2 must be rejected, not silently dropped"
    );
}

#[test]
#[ignore = "tracks #2833: tile_to_quadkey panics on z > 32 due to shift overflow"]
fn tile_to_quadkey_does_not_panic_for_z_gt_32_2833() {
    let qk = tile_to_quadkey(33, 0, 0);
    assert!(!qk.is_empty());
}
