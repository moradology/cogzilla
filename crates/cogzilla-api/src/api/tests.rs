use super::*;

#[test]
fn origin_normalization_bare_host_and_trailing_slashes() {
    assert_eq!(
        normalize_http_origin("example.com:8080"),
        "http://example.com:8080"
    );
    assert_eq!(
        normalize_http_origin("localhost:8080/"),
        "http://localhost:8080"
    );
    assert_eq!(
        normalize_http_origin("localhost:8080///"),
        "http://localhost:8080"
    );
}

#[test]
fn origin_normalization_preserves_http_and_https_schemes() {
    assert_eq!(
        normalize_http_origin("http://example.com"),
        "http://example.com"
    );
    assert_eq!(
        normalize_http_origin("http://example.com/"),
        "http://example.com"
    );
    assert_eq!(
        normalize_http_origin("https://example.com/"),
        "https://example.com"
    );
    assert_eq!(
        normalize_http_origin("https://example.com///"),
        "https://example.com"
    );
    assert_eq!(
        normalize_http_origin("HTTP://example.com:8080/"),
        "HTTP://example.com:8080"
    );
    assert_eq!(
        normalize_http_origin("HTTPS://example.com/"),
        "HTTPS://example.com"
    );
    assert_eq!(
        normalize_http_origin("Http://example.com"),
        "Http://example.com"
    );
}

#[test]
fn origin_normalization_empty_host_and_path_prefixes() {
    assert_eq!(normalize_http_origin(""), "http://");
    assert_eq!(normalize_http_origin("/"), "http://");
    assert_eq!(normalize_http_origin("http://"), "http://");
    assert_eq!(normalize_http_origin("https://"), "https://");
    assert_eq!(
        normalize_http_origin("https://tiles.example.com/prefix/"),
        "https://tiles.example.com/prefix"
    );
    assert_eq!(
        normalize_http_origin("tiles.example.com/prefix/"),
        "http://tiles.example.com/prefix"
    );
}

#[test]
fn origin_normalization_with_forwarded_prefix() {
    assert_eq!(
        normalize_http_origin_with_prefix("http://example.com", "/tiles"),
        "http://example.com/tiles"
    );
    assert_eq!(
        normalize_http_origin_with_prefix("http://example.com/tiles/", "/tiles"),
        "http://example.com/tiles"
    );
    assert_eq!(
        normalize_http_origin_with_prefix("example.com:8080/", "/tiles/"),
        "http://example.com:8080/tiles"
    );
    assert_eq!(
        normalize_http_origin_with_prefix("https://tiles.example.com/prefix/", ""),
        "https://tiles.example.com/prefix"
    );
    assert_eq!(
        normalize_http_origin_with_prefix("https://tiles.example.com/prefix/", "/"),
        "https://tiles.example.com/prefix"
    );
}

#[test]
fn wms_and_renders_use_normalized_origin() {
    assert_eq!(
        wms::wms_online_resource_at("example.com:8080/", "/cog/wms", "url=a.tif&SERVICE=WMS"),
        "http://example.com:8080/cog/wms?url=a.tif&"
    );
    assert_eq!(
        wms::wms_online_resource_at("https://tiles.example.com/prefix/", "/cog/wms", ""),
        "https://tiles.example.com/prefix/cog/wms?"
    );
    let doc = ogc::build_renders_collection_json(
        "https://tiles.example.com/tiles/",
        "/tiles/",
        "https%3A%2F%2Fexample.com%2Fitem.json",
        serde_json::Map::new(),
    );
    assert_eq!(
        doc["links"][0]["href"].as_str(),
        Some(
            "https://tiles.example.com/tiles/stac/renders?url=https%3A%2F%2Fexample.com%2Fitem.json"
        )
    );
}

#[test]
fn list_all_tms_json_contains_13_entries() {
    let val = list_all_tms_json("example.com");
    let arr = val["tileMatrixSets"].as_array().unwrap();
    assert_eq!(arr.len(), 13);
}
