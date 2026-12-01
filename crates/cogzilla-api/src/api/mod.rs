//! Transport-agnostic HTTP/OGC/HTML/WMS/parsing API helpers for `cogzilla-server`.

pub mod dataset;
pub mod html;
pub mod ogc;
pub mod parsing;
pub mod statistics;
pub mod wms;

/// Normalize a host or base URL into an `http://` or `https://` origin without a trailing slash.
pub fn normalize_http_origin(host: &str) -> String {
    let trimmed = host.trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

/// Normalize a host or base URL and append `forwarded_prefix` when not already present.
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
    fn origin_normalization() {
        assert_eq!(normalize_http_origin("localhost:8080/"), "http://localhost:8080");
        assert_eq!(normalize_http_origin("https://example.com/"), "https://example.com");
        assert_eq!(
            normalize_http_origin_with_prefix("http://example.com", "/tiles"),
            "http://example.com/tiles"
        );
        assert_eq!(
            normalize_http_origin_with_prefix("http://example.com/tiles/", "/tiles"),
            "http://example.com/tiles"
        );
    }

    #[test]
    fn list_all_tms_json_contains_13_entries() {
        let val = list_all_tms_json("example.com");
        let arr = val["tileMatrixSets"].as_array().unwrap();
        assert_eq!(arr.len(), 13);
    }
}
