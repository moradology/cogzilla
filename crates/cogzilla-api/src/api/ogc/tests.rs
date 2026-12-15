use super::*;

#[test]
fn strip_null_object_fields_removes_only_top_level_nulls() {
    let input = serde_json::json!({
        "a": 1,
        "b": null,
        "c": "ok",
        "nested": { "inner": null }
    });
    let stripped = strip_null_object_fields(input);
    assert_eq!(stripped.get("a"), Some(&serde_json::json!(1)));
    assert!(stripped.get("b").is_none());
    assert_eq!(stripped.get("c"), Some(&serde_json::json!("ok")));
    assert_eq!(stripped["nested"]["inner"], serde_json::Value::Null);

    let arr = serde_json::json!([1, null, 2]);
    assert_eq!(strip_null_object_fields(arr.clone()), arr);
}

#[test]
fn utc_now_rfc3339_matches_iso8601_utc_shape() {
    let ts = utc_now_rfc3339();
    assert_eq!(ts.len(), 20, "unexpected timestamp: {ts}");
    assert_eq!(&ts[4..5], "-");
    assert_eq!(&ts[7..8], "-");
    assert_eq!(&ts[10..11], "T");
    assert_eq!(&ts[13..14], ":");
    assert_eq!(&ts[16..17], ":");
    assert_eq!(&ts[19..20], "Z");
    assert!(ts[0..4].chars().all(|c| c.is_ascii_digit()));
}

#[test]
fn build_ogc_tileset_json_filters_zooms_strips_crs_and_applies_prefix() {
    let wmq = cogzilla_tms::ALL_TMS
        .iter()
        .find(|t| t.id == "WebMercatorQuad")
        .expect("WebMercatorQuad TMS");
    let doc = build_ogc_tileset_json(&OgcTilesetParams {
        host: "https://tiles.example.com",
        forwarded_prefix: "/api/v1",
        route_prefix: "cog",
        tms_def: wmq,
        raw_query: "url=s3://b/a.tif&crs=EPSG:4326&bidx=1",
        bounds: Some([-10.0, 20.0, 10.0, 40.0]),
        minzoom: Some(2),
        maxzoom: Some(4),
    });
    assert_eq!(doc["id"], "WebMercatorQuad");
    assert_eq!(
        doc["boundingBox"]["lowerLeft"],
        serde_json::json!([-10.0, 20.0])
    );
    assert_eq!(
        doc["boundingBox"]["upperRight"],
        serde_json::json!([10.0, 40.0])
    );

    let limits = doc["tileMatrixSetLimits"].as_array().unwrap();
    assert_eq!(limits.len(), 3);
    assert_eq!(limits[0]["tileMatrix"], "2");
    assert_eq!(limits[2]["tileMatrix"], "4");

    let links = doc["links"].as_array().unwrap();
    let self_href = links[0]["href"].as_str().unwrap();
    assert!(self_href.starts_with("https://tiles.example.com/api/v1/cog/tiles/WebMercatorQuad?"));
    assert!(self_href.contains("crs=EPSG:4326"));

    let item_href = links[2]["href"].as_str().unwrap();
    assert!(item_href.starts_with("https://tiles.example.com/api/v1/cog/tiles/WebMercatorQuad/{tileMatrix}/{tileCol}/{tileRow}.png?"));
    assert!(!item_href.contains("crs="));
    assert!(item_href.contains("bidx=1"));
}

#[test]
fn build_ogc_tilesets_list_contains_all_tms() {
    let list = build_ogc_tilesets_list("https://example.com", "", "cog", "", None);
    let tilesets = list["tilesets"].as_array().unwrap();
    assert_eq!(tilesets.len(), cogzilla_tms::ALL_TMS.len());
}

#[test]
fn build_stac_render_entry_and_collection_encode_render_params() {
    let render = serde_json::json!({
        "title": "True Color",
        "minmax_zoom": [0, 12],
        "tilematrixsets": ["WebMercatorQuad"],
        "assets": ["red", "green", "blue"],
        "rescale": [[0, 3000], [0, 3000], [0, 3000]],
        "bidx": [1, 2],
        "colormap": { "0": [0, 0, 0, 255] },
        "colormap_name": "viridis",
        "unscale": true,
        "nodata": 0
    });
    let entry = build_stac_render_entry(
        "https://example.com",
        "/v2",
        "https://stac.example.com/item.json",
        "true color",
        &render,
    );
    assert_eq!(entry["valid"], true);
    let links = entry["links"].as_array().unwrap();
    let self_href = links[0]["href"].as_str().unwrap();
    assert!(self_href.starts_with("https://example.com/v2/stac/renders/true%20color?url="));
    let tj_href = links[1]["href"].as_str().unwrap();
    assert!(tj_href.contains("assets=red"));
    assert!(tj_href.contains("rescale=0,3000"));
    assert!(tj_href.contains("bidx=1"));
    assert!(tj_href.contains("colormap_name=viridis"));
    assert!(tj_href.contains("unscale=true"));
    assert!(tj_href.contains("nodata=0"));
    assert!(!tj_href.contains("title="));
    assert!(!tj_href.contains("minmax_zoom="));

    let mut map = serde_json::Map::new();
    map.insert("rgb".into(), entry);
    let coll = build_renders_collection_json("https://example.com", "/v2", "https%3A%2F%2Fa", map);
    assert!(coll["renders"].get("rgb").is_some());
    assert_eq!(
        coll["links"][0]["href"],
        "https://example.com/v2/stac/renders?url=https%3A%2F%2Fa"
    );
}
