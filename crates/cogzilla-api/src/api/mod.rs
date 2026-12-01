//! Transport-agnostic HTTP/OGC/HTML/WMS/parsing API helpers for `cogzilla-server`.

pub mod dataset;
pub mod html;
pub mod ogc;
pub mod parsing;
pub mod statistics;
pub mod wms;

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
