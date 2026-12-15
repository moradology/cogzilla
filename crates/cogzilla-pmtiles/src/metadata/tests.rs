use super::*;
use crate::directory::compress_pmtiles_bytes;

#[test]
fn mvt_wire_code_requires_vector_layers_even_for_other_variant() {
    let tile_type = TileType::Other(1);
    assert!(matches!(
        validate_archive_metadata(&serde_json::json!({}), tile_type),
        Err(PmTilesError::InvalidMetadata(_))
    ));
    validate_archive_metadata(&serde_json::json!({"vector_layers": []}), tile_type).unwrap();
}

#[test]
fn empty_and_whitespace_metadata_returns_empty_object() {
    let from_empty = PmTilesMetadata::from_compressed(&[], Compression::Gzip).unwrap();
    assert_eq!(from_empty.raw, Value::Object(serde_json::Map::new()));
    assert!(from_empty.name.is_none());
    assert!(from_empty.terrain_encoding.is_none());

    let from_ws = PmTilesMetadata::from_json_bytes(b" \t\r\n  ").unwrap();
    assert_eq!(from_ws.raw, Value::Object(serde_json::Map::new()));
    assert!(from_ws.bounds.is_none());
    assert!(from_ws.center.is_none());
}

#[test]
fn parses_full_metadata_with_array_bounds_center_and_vector_layers() {
    let json = serde_json::json!({
        "name": "  DEM Tiles  ",
        "description": "Elevation pyramid",
        "attribution": "USGS",
        "format": "png",
        "encoding": "terrarium",
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "center": [10.5, 45.2, 6.0],
        "minzoom": 0,
        "maxzoom": 14,
        "vector_layers": [{"id": "contours", "fields": {"ele": "Number"}}]
    });
    let meta = PmTilesMetadata::from_json_bytes(&serde_json::to_vec(&json).unwrap()).unwrap();

    assert_eq!(meta.name.as_deref(), Some("DEM Tiles"));
    assert_eq!(meta.description.as_deref(), Some("Elevation pyramid"));
    assert_eq!(meta.attribution.as_deref(), Some("USGS"));
    assert_eq!(meta.format.as_deref(), Some("png"));
    assert_eq!(meta.encoding.as_deref(), Some("terrarium"));
    assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::Terrarium));
    assert_eq!(meta.bounds, Some([-180.0, -85.0, 180.0, 85.0]));
    assert_eq!(meta.center, Some([10.5, 45.2, 6.0]));
    assert_eq!(meta.minzoom, Some(0));
    assert_eq!(meta.maxzoom, Some(14));
    assert!(meta.vector_layers.is_some());
    assert_eq!(meta.raw, json);
}

#[test]
fn parses_string_bounds_center_zoom_and_terrain_encoding_fallback() {
    let json = serde_json::json!({
        "name": "   ",
        "encoding": "   ",
        "terrain_encoding": "mapbox",
        "bounds": "-122.5, 37.7, -122.3, 37.8",
        "center": "-122.4, 37.75",
        "minzoom": "2",
        "maxzoom": "12",
        "vector_layers": null
    });
    let meta = PmTilesMetadata::from_json_bytes(&serde_json::to_vec(&json).unwrap()).unwrap();

    assert_eq!(meta.name, None);
    assert_eq!(meta.encoding.as_deref(), Some("mapbox"));
    assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::TerrainRgb));
    assert_eq!(meta.bounds, Some([-122.5, 37.7, -122.3, 37.8]));
    assert_eq!(meta.center, Some([-122.4, 37.75, 0.0]));
    assert_eq!(meta.minzoom, Some(2));
    assert_eq!(meta.maxzoom, Some(12));
    assert_eq!(meta.vector_layers, None);
}

#[test]
fn from_compressed_roundtrips_and_rejects_invalid_json_or_non_object() {
    let payload = br#"{"name":"world","minzoom":300,"bounds":[1,2,3],"center":[1]}"#;
    for comp in [
        Compression::None,
        Compression::Gzip,
        Compression::Brotli,
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        Compression::Zstd,
    ] {
        let compressed = compress_pmtiles_bytes(payload, comp).unwrap();
        let meta = PmTilesMetadata::from_compressed(&compressed, comp).unwrap();
        assert_eq!(meta.name.as_deref(), Some("world"));
        // Out-of-range zoom and malformed bounds/center gracefully become None.
        assert_eq!(meta.minzoom, None);
        assert_eq!(meta.bounds, None);
        assert_eq!(meta.center, None);
    }

    for invalid in [b"{not json".as_slice(), b"[1, 2, 3]", b"\"hello\"", b"42"] {
        assert!(matches!(
            PmTilesMetadata::from_json_bytes(invalid),
            Err(PmTilesError::InvalidMetadata(_))
        ));
    }
}

#[test]
fn rejects_malformed_or_wrong_arity_bounds_and_center_without_shifting() {
    for (label, json) in [
        (
            "center string with invalid middle",
            serde_json::json!({ "center": "10,invalid,7" }),
        ),
        (
            "bounds string with invalid component",
            serde_json::json!({ "bounds": "-120,bad,35,-110,45" }),
        ),
        (
            "center string with trailing comma",
            serde_json::json!({ "center": "10,20," }),
        ),
        (
            "center string with 4 components",
            serde_json::json!({ "center": "10,20,5,9" }),
        ),
        (
            "center string with NaN",
            serde_json::json!({ "center": "10,NaN,5" }),
        ),
        (
            "bounds string with Inf",
            serde_json::json!({ "bounds": "-10,0,10,inf" }),
        ),
        (
            "center array with 4 components",
            serde_json::json!({ "center": [10.0, 20.0, 5.0, 9.0] }),
        ),
        (
            "center array with invalid 3rd element",
            serde_json::json!({ "center": [10.0, 20.0, "bad"] }),
        ),
    ] {
        let meta = PmTilesMetadata::from_json_bytes(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert_eq!(meta.bounds, None, "{label}: bounds should be None");
        assert_eq!(meta.center, None, "{label}: center should be None");
    }

    // Valid 3-component string center still parses cleanly.
    let valid = serde_json::json!({ "center": "10.5, 45.2, 7" });
    let meta = PmTilesMetadata::from_json_bytes(&serde_json::to_vec(&valid).unwrap()).unwrap();
    assert_eq!(meta.center, Some([10.5, 45.2, 7.0]));
}

#[test]
fn first_recognized_terrain_encoding_wins() {
    for (primary, expected) in [
        ("custom", TerrainEncoding::Terrarium),
        ("mapbox", TerrainEncoding::TerrainRgb),
    ] {
        let raw = format!(r#"  {{"encoding":"{primary}","terrain_encoding":"terrarium"}}"#);
        let meta = PmTilesMetadata::from_json_bytes(raw.as_bytes()).unwrap();
        assert_eq!(meta.encoding.as_deref(), Some(primary));
        assert_eq!(meta.terrain_encoding, Some(expected));
    }
}
