//! Thin HTTP adapter over [`cogzilla_tiler::server_core::html`].

pub(crate) use cogzilla_tiler::server_core::html::{
    explicit_format, negotiate_colormap_accept, offers_html, page, wants_html,
};

/// Ensure `Vary` includes `Accept` without duplicating it or clobbering existing tokens.
pub(crate) fn append_vary_accept(headers: &mut hyper::HeaderMap) {
    if let Some(existing) = headers
        .get(hyper::header::VARY)
        .and_then(|v| v.to_str().ok())
    {
        let has_accept = existing
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case("accept"));
        if !has_accept
            && let Ok(hv) = hyper::header::HeaderValue::from_str(&format!("{existing}, Accept"))
        {
            headers.insert(hyper::header::VARY, hv);
        }
    } else {
        headers.insert(
            hyper::header::VARY,
            hyper::header::HeaderValue::from_static("Accept"),
        );
    }
}
