//! Thin HTTP adapter over [`crate::api::html`].

pub(crate) use crate::api::html::{
    explicit_format, negotiate_colormap_accept, offers_html, page, wants_html,
};

/// Ensure `Vary` includes every token in `tokens` without duplicating existing tokens
/// (matched case-insensitively) or clobbering other `Vary` entries.
pub(crate) fn append_vary_tokens(headers: &mut hyper::HeaderMap, tokens: &[&str]) {
    if tokens.is_empty() {
        return;
    }
    let existing = headers
        .get(hyper::header::VARY)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if existing.trim() == "*" {
        return;
    }
    let mut parts: Vec<&str> = existing
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    let initial_len = parts.len();
    for &tok in tokens {
        if !parts.iter().any(|p| p.eq_ignore_ascii_case(tok)) {
            parts.push(tok);
        }
    }
    if parts.len() != initial_len
        && let Ok(hv) = hyper::header::HeaderValue::from_str(&parts.join(", "))
    {
        headers.insert(hyper::header::VARY, hv);
    }
}

/// Ensure `Vary` includes `Accept` without duplicating it or clobbering existing tokens.
pub(crate) fn append_vary_accept(headers: &mut hyper::HeaderMap) {
    append_vary_tokens(headers, &["Accept"]);
}
