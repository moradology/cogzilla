//! Thin HTTP adapter over [`crate::api::html`].

pub(crate) use crate::api::html::{
    explicit_format, negotiate_colormap_accept, offers_html, page, wants_html,
};

/// Restrictive `Content-Security-Policy` for MapLibre GL JS HTML pages (`/`, `*/map.html`, `*/viewer`).
pub(crate) const MAP_VIEWER_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline' https://unpkg.com; style-src 'self' 'unsafe-inline' https://unpkg.com; img-src 'self' data: blob: https://tile.openstreetmap.org; connect-src 'self' https://tile.openstreetmap.org; worker-src 'self' blob:; font-src 'self' data:; frame-ancestors 'self'; base-uri 'self'; object-src 'none'";

/// Restrictive `Content-Security-Policy` for Swagger UI pages (`/docs`, `/api.html`).
pub(crate) const SWAGGER_UI_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline' https://unpkg.com; style-src 'self' 'unsafe-inline' https://unpkg.com; img-src 'self' data: blob:; connect-src 'self'; font-src 'self' data:; frame-ancestors 'self'; base-uri 'self'; object-src 'none'";

/// Restrictive `Content-Security-Policy` for OGC HTML pages (`?f=html` / `Accept: text/html`).
pub(crate) const OGC_PAGE_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com; img-src 'self' data:; frame-ancestors 'self'; base-uri 'self'; object-src 'none'";

/// Attach `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and
/// `X-Frame-Options: SAMEORIGIN` to an HTML response (preserving any stricter CSP
/// already set by a specific handler).
pub(crate) fn apply_security_headers(headers: &mut hyper::HeaderMap, default_csp: &'static str) {
    use hyper::header::{HeaderName, HeaderValue};
    const CSP: HeaderName = HeaderName::from_static("content-security-policy");
    const XCTO: HeaderName = HeaderName::from_static("x-content-type-options");
    const XFO: HeaderName = HeaderName::from_static("x-frame-options");

    if !headers.contains_key(&CSP) {
        headers.insert(CSP, HeaderValue::from_static(default_csp));
    }
    if !headers.contains_key(&XCTO) {
        headers.insert(XCTO, HeaderValue::from_static("nosniff"));
    }
    if !headers.contains_key(&XFO) {
        headers.insert(XFO, HeaderValue::from_static("SAMEORIGIN"));
    }
}

/// True for routes that exist solely to serve HTML UI pages (excluding `/` which also
/// serves the OGC API JSON landing document when `?f=json` or `Accept: application/json`
/// is requested).
pub(crate) fn is_dedicated_html_ui_path(path: &str) -> bool {
    matches!(path, "/index.html" | "/docs" | "/api.html")
        || path.ends_with("/map.html")
        || path.ends_with("/viewer")
}

/// `404 Not Found` response returned for HTML UI routes when `disable_html_ui` is enabled.
pub(crate) fn html_ui_disabled_resp() -> super::Resp {
    super::request_helpers::plain_resp(
        hyper::StatusCode::NOT_FOUND,
        bytes::Bytes::from_static(br#"{"detail":"HTML UI is disabled"}"#),
        "application/json",
    )
}
