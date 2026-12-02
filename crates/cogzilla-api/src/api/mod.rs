//! Transport-agnostic HTTP/OGC/HTML/WMS/parsing API helpers for `cogzilla-server`.

pub mod dataset;
pub mod html;
pub mod metadata;
pub mod ogc;
pub mod ogc_docs;
pub mod parsing;
pub mod statistics;
pub mod wms;

/// Normalize a host or base URL into an `http://` or `https://` origin without a trailing slash.
///
/// - Bare hosts (e.g. `example.com:8080`) get `http://` prepended.
/// - Existing `http://` / `https://` schemes (matched ASCII case-insensitively) are preserved.
/// - Trailing `/` characters after the scheme are stripped, while path prefixes
///   (e.g. `https://tiles.example.com/prefix/`) are preserved without a trailing slash.
pub fn normalize_http_origin(host: &str) -> String {
    let scheme_len = if host.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("http://")) {
        Some(7)
    } else if host.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("https://")) {
        Some(8)
    } else {
        None
    };
    if let Some(len) = scheme_len {
        let (scheme, rest) = host.split_at(len);
        format!("{scheme}{}", rest.trim_end_matches('/'))
    } else {
        format!("http://{}", host.trim_end_matches('/'))
    }
}

/// Normalize a host or base URL and append `forwarded_prefix` when not already present.
///
/// Trailing slashes on both `host` and `forwarded_prefix` are stripped before checking
/// whether the prefix is already present on the normalized origin.
pub fn normalize_http_origin_with_prefix(host: &str, forwarded_prefix: &str) -> String {
    let origin = normalize_http_origin(host);
    let prefix = forwarded_prefix.trim_end_matches('/');
    if !prefix.is_empty() && !origin.ends_with(prefix) {
        format!("{origin}{prefix}")
    } else {
        origin
    }
}

/// Build the OGC `/tileMatrixSets` JSON listing for all 13 built-in TileMatrixSets.
pub fn list_all_tms_json(host: &str) -> serde_json::Value {
    let origin = normalize_http_origin(host);
    let sets: Vec<serde_json::Value> = cogzilla_tiler::deps::tms::ALL_TMS
        .iter()
        .map(|t| {
            serde_json::json!({
                "id": t.id,
                "title": t.title,
                "links": [{
                    "href": format!("{origin}/tileMatrixSets/{}", t.id),
                    "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme",
                    "type": "application/json",
                }]
            })
        })
        .collect();
    serde_json::json!({ "tileMatrixSets": sets })
}

/// TiTiler 2.4 `AlgorithmFactory` `GET /algorithms` response.
pub fn list_algorithms_json(host: &str) -> serde_json::Value {
    let origin = normalize_http_origin(host);
    let algorithms: Vec<serde_json::Value> = cogzilla_tiler::algorithms::ALGORITHMS
        .iter()
        .map(|def| {
            let id = def.name;
            serde_json::json!({
                "id": id,
                "links": [{
                    "href": format!("{origin}/algorithms/{id}"),
                    "rel": "item",
                    "type": "application/json",
                    "title": format!("Definition of {id} Algorithm"),
                }]
            })
        })
        .collect();
    serde_json::json!({ "algorithms": algorithms })
}

/// TiTiler `GET /colorMaps` discovery response.
pub fn list_colormaps_json(host: &str) -> serde_json::Value {
    let origin = normalize_http_origin(host);
    let items: Vec<serde_json::Value> = cogzilla_tiler::COLORMAP_CATALOG_NAMES
        .iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "links": [{
                    "href": format!("{origin}/colorMaps/{id}"),
                    "rel": "item",
                    "type": "application/json",
                    "title": format!("Definition of {id} ColorMap")
                }]
            })
        })
        .collect();
    serde_json::json!({ "colormaps": items })
}

/// Build the JSON response for `POST /mosaic/register`.
pub fn build_register_response_json(
    name: &str,
    scenes: usize,
    bounds: Option<[f64; 4]>,
    forwarded_prefix: &str,
) -> serde_json::Value {
    let mut resp_json = serde_json::json!({
        "name": name,
        "scenes": scenes,
        "tiles_url": format!("{forwarded_prefix}/mosaic/{name}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"),
    });
    if let Some(b) = bounds
        && let Some(obj) = resp_json.as_object_mut()
    {
        obj.insert("bounds".into(), serde_json::json!(b));
    }
    resp_json
}

/// Join and redact a list of URLs/asset names for `x-assets` / `x-failed-assets` response headers.
pub fn format_redacted_asset_header(items: &[String]) -> Option<String> {
    if items.is_empty() {
        return None;
    }
    Some(
        items
            .iter()
            .map(|u| cogzilla_tiler::deps::io::redact_http_url(u))
            .collect::<Vec<_>>()
            .join(","),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_normalization_bare_host_and_trailing_slashes() {
        assert_eq!(normalize_http_origin("example.com:8080"), "http://example.com:8080");
        assert_eq!(normalize_http_origin("localhost:8080/"), "http://localhost:8080");
        assert_eq!(normalize_http_origin("localhost:8080///"), "http://localhost:8080");
    }

    #[test]
    fn origin_normalization_preserves_http_and_https_schemes() {
        assert_eq!(normalize_http_origin("http://example.com"), "http://example.com");
        assert_eq!(normalize_http_origin("http://example.com/"), "http://example.com");
        assert_eq!(normalize_http_origin("https://example.com/"), "https://example.com");
        assert_eq!(normalize_http_origin("https://example.com///"), "https://example.com");
        assert_eq!(normalize_http_origin("HTTP://example.com:8080/"), "HTTP://example.com:8080");
        assert_eq!(normalize_http_origin("HTTPS://example.com/"), "HTTPS://example.com");
        assert_eq!(normalize_http_origin("Http://example.com"), "Http://example.com");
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
            wms::wms_online_resource("example.com:8080/", "url=a.tif&SERVICE=WMS"),
            "http://example.com:8080/cog/wms?url=a.tif&"
        );
        assert_eq!(
            wms::wms_online_resource("https://tiles.example.com/prefix/", ""),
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
            Some("https://tiles.example.com/tiles/stac/renders?url=https%3A%2F%2Fexample.com%2Fitem.json")
        );
    }

    #[test]
    fn list_all_tms_json_contains_13_entries() {
        let val = list_all_tms_json("example.com");
        let arr = val["tileMatrixSets"].as_array().unwrap();
        assert_eq!(arr.len(), 13);
    }
}
