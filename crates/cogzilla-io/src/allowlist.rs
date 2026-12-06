//! Optional allowlist for caller-supplied source locations.
//!
//! By default a store opens any URI it is handed: remote objects, local
//! paths, anything the process can reach. That is convenient for trusted
//! callers and unsafe for untrusted inputs, where it would turn the process
//! into an open proxy onto its own filesystem and network. Configuring a
//! [`UrlAllowlist`] (explicitly via [`UrlAllowlist::new`] or from the
//! [`ALLOWED_URL_PREFIXES_ENV`] environment variable) restricts every
//! dynamically opened location to the configured prefixes; pre-registered
//! local datasets opened directly by the host application are not affected.

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::OnceLock;

use crate::error::IoError;

pub const ALLOWED_URL_PREFIXES_ENV: &str = "COGZILLA_ALLOWED_URL_PREFIXES";
pub const ALLOWLIST_RESOLVE_SYMLINKS_ENV: &str = "COGZILLA_ALLOWLIST_RESOLVE_SYMLINKS";

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn parse_prefixes(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Configurable URL/path allowlist policy for [`crate::CogStore`] and embedders.
///
/// Unlike the process-wide `OnceLock` fallback used by the legacy free functions
/// (`check_uri_allowed` / `allowlist_enabled`), each `UrlAllowlist` instance is
/// self-contained so multiple `CogStore` instances or tests in the same process can
/// enforce independent policies without mutating environment variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UrlAllowlist {
    /// Allowed URI prefixes. When empty, no prefix restriction is enforced.
    pub allowed_prefixes: Vec<String>,
    /// When `true`, canonicalize local filesystem paths (via `std::fs::canonicalize`)
    /// so symlinks inside an allowed directory pointing outside it are refused.
    pub resolve_symlinks: bool,
}

impl UrlAllowlist {
    /// Create a new allowlist with explicit `allowed_prefixes` and `resolve_symlinks` policy.
    pub fn new(allowed_prefixes: Vec<String>, resolve_symlinks: bool) -> Self {
        Self {
            allowed_prefixes: allowed_prefixes
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            resolve_symlinks,
        }
    }

    /// Create an allowlist with no prefix restrictions (allows all URIs).
    pub fn allow_all() -> Self {
        Self::default()
    }

    /// Enable or disable symlink canonicalization for local filesystem paths.
    pub fn with_resolve_symlinks(mut self, resolve_symlinks: bool) -> Self {
        self.resolve_symlinks = resolve_symlinks;
        self
    }

    /// Read `COGZILLA_ALLOWED_URL_PREFIXES` and `COGZILLA_ALLOWLIST_RESOLVE_SYMLINKS`
    /// directly from the current process environment (without caching in a `OnceLock`).
    pub fn from_env() -> Self {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            let allowed_prefixes = std::env::var(ALLOWED_URL_PREFIXES_ENV)
                .ok()
                .map(|raw| parse_prefixes(&raw))
                .unwrap_or_default();
            let resolve_symlinks = crate::env_parse::env_truthy(ALLOWLIST_RESOLVE_SYMLINKS_ENV);
            Self {
                allowed_prefixes,
                resolve_symlinks,
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            Self::default()
        }
    }

    /// Whether any prefix restriction is configured on this allowlist.
    pub fn is_enabled(&self) -> bool {
        !self.allowed_prefixes.is_empty()
    }

    /// Reject `uri` with [`IoError::Forbidden`] when this allowlist is enabled and `uri`
    /// falls outside `self.allowed_prefixes`.
    pub fn check_url(&self, uri: &str) -> Result<(), IoError> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            if !self.allowed_prefixes.is_empty()
                && !native::matches_any_prefix_with_opts(
                    &self.allowed_prefixes,
                    uri,
                    self.resolve_symlinks,
                )
            {
                return Err(IoError::Forbidden(crate::error::redact_http_url(uri)));
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let _ = uri;
        Ok(())
    }

    /// Enforce that a child/asset URI referenced from `parent_uri` does not cross from a remote
    /// document into a local filesystem path, and satisfies this allowlist when enabled.
    pub fn check_child_uri_allowed(
        &self,
        parent_uri: &str,
        child_uri: &str,
        context: &str,
    ) -> Result<(), IoError> {
        if is_remote_uri(parent_uri) && is_local_or_non_remote_uri(child_uri) {
            return Err(IoError::Forbidden(format!(
                "remote {context} forbidden from referencing local href {}",
                crate::error::redact_http_url(child_uri)
            )));
        }
        self.check_url(child_uri)
    }
}

/// Error returned by [`strip_file_uri_prefix`] when a `file://` URI specifies a non-local host
/// (anything other than an empty host `file:///...` or `file://localhost/...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonLocalFileUriError;

impl std::fmt::Display for NonLocalFileUriError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("non-local file:// URI host is not allowed")
    }
}

impl std::error::Error for NonLocalFileUriError {}

/// Normalize `file:///path` and `file://localhost/path` to `/path` (rejecting non-local hosts
/// like `file://evil/share`). Returns `Ok(Some(path))` if `uri` is a local `file://` URI,
/// `Ok(None)` if `uri` does not start with `file://`, or `Err(NonLocalFileUriError)` for a
/// non-localhost `file://` host.
pub fn strip_file_uri_prefix(uri: &str) -> Result<Option<&str>, NonLocalFileUriError> {
    let Some(rest) = uri.strip_prefix("file://") else {
        return Ok(None);
    };
    if rest.starts_with("localhost/") {
        return Ok(Some(&rest["localhost".len()..]));
    }
    if rest == "localhost" {
        return Ok(Some("/"));
    }
    if rest.starts_with('/') {
        return Ok(Some(rest));
    }
    Err(NonLocalFileUriError)
}

/// Returns `true` if `uri` uses an explicit remote protocol (`http://`, `https://`, `s3://`,
/// `gs://`, `az://`, `abfs://`, `abfss://`, `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`),
/// matching URI schemes case-insensitively per RFC 3986.
pub fn is_remote_uri(uri: &str) -> bool {
    cogzilla_raster::uri::is_remote_uri(uri)
}

/// Returns `true` if `uri` is NOT an explicit remote/VSI protocol URI (covering `file://`,
/// bare filesystem paths, relative paths, or unknown schemes).
pub fn is_local_or_non_remote_uri(uri: &str) -> bool {
    !is_remote_uri(uri)
}

/// Enforce that a child/asset URI referenced from `parent_uri` does not cross from a remote
/// document into a local filesystem path (`file://`, bare path, `/...`, or non-remote scheme),
/// and also satisfies `COGZILLA_ALLOWED_URL_PREFIXES` when configured.
pub fn check_child_uri_allowed(
    parent_uri: &str,
    child_uri: &str,
    context: &str,
) -> Result<(), IoError> {
    if is_remote_uri(parent_uri) && is_local_or_non_remote_uri(child_uri) {
        return Err(IoError::Forbidden(format!(
            "remote {context} forbidden from referencing local href {}",
            crate::error::redact_http_url(child_uri)
        )));
    }
    check_uri_allowed(child_uri)
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub fn check_uri_allowed(_uri: &str) -> Result<(), IoError> {
    Ok(())
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub fn allowlist_enabled() -> bool {
    false
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod native {
    use super::*;

fn global_allowlist() -> &'static UrlAllowlist {
    static GLOBAL: OnceLock<UrlAllowlist> = OnceLock::new();
    GLOBAL.get_or_init(UrlAllowlist::from_env)
}

fn is_vsi_uri(uri: &str) -> bool {
    uri.starts_with("/vsicurl/")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("/vsiaz/")
}

fn is_local_candidate(uri: &str) -> bool {
    !uri.contains("://") && !is_vsi_uri(uri)
}

fn decode_percent_once(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len()
            && let (Some(h1), Some(h2)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            ) {
                let byte = ((h1 << 4) | h2) as u8;
                if byte.is_ascii() {
                    out.push(byte as char);
                    i += 3;
                    continue;
                }
            }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// True when `uri` falls under one of `prefixes`.
///
/// A prefix only matches at a path boundary, so `https://bucket.example.com`
/// allows `https://bucket.example.com/a.tif` but not
/// `https://bucket.example.com.evil.test/a.tif`. Locations containing raw or
/// percent-encoded `..` segments (e.g. `%2e%2e`, `..%2f`, `%252e%252e`) or
/// encoded path separators (`%2f`, `%5c`) never match, since they can climb
/// out of an allowed prefix on downstream HTTP servers/proxies.
pub fn matches_any_prefix(prefixes: &[String], uri: &str) -> bool {
    matches_any_prefix_with_opts(prefixes, uri, false)
}

/// Same as [`matches_any_prefix`], with opt-in symlink canonicalization for local paths
/// (`COGZILLA_ALLOWLIST_RESOLVE_SYMLINKS=1`).
pub(super) fn matches_any_prefix_with_opts(
    prefixes: &[String],
    uri: &str,
    resolve_symlinks: bool,
) -> bool {
    // Reject ASCII control characters (including `\t`, `\r`, `\n`), which WHATWG URL parsers
    // (`url` / `reqwest`) silently strip before dot-segment resolution, enabling `.%09./` bypasses.
    if uri.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }

    // Normalize `file:///path` and `file://localhost/path` to `/path` (Z1); reject remote
    // `file://otherhost/...` URIs.
    let (is_file_uri, normalized_uri) = match strip_file_uri_prefix(uri) {
        Ok(Some(local)) => (true, local),
        Ok(None) => (false, uri),
        Err(NonLocalFileUriError) => return false,
    };

    // Unwrap GDAL `/vsicurl/http(s)://...` only for non-`file://` URIs so `file:///vsicurl/...`
    // is never treated as HTTP by the allowlist while opened as a local path by the backend.
    let (is_vsicurl, effective_uri) = if !is_file_uri {
        if let Some(rest) = normalized_uri.strip_prefix("/vsicurl/") {
            if !(rest.starts_with("http://") || rest.starts_with("https://")) {
                return false;
            }
            (true, rest)
        } else {
            (false, normalized_uri)
        }
    } else {
        (false, normalized_uri)
    };

    // For HTTP(S) URLs, inspect only the path component (before `?query` / `#fragment`) so valid
    // AWS SigV4 presigned URLs (`%2F` in `X-Amz-Credential`) and Azure SAS URLs (`%2F` in base64
    // `sig=`) are allowed. For cloud object URIs (`s3://`, `gs://`, `az://`, `abfs(s)://`, `/vsi*`)
    // and local paths, `?` and `#` are literal path/key bytes — inspect the entire URI so
    // `gs://allowed/public/?/../../../secret/key.tif` cannot bypass traversal checks.
    let is_http = effective_uri.starts_with("http://") || effective_uri.starts_with("https://");
    let inspect = if is_http {
        effective_uri.split(['?', '#']).next().unwrap_or(effective_uri)
    } else {
        effective_uri
    };
    let mut cur = inspect.to_string();
    for _ in 0..3 {
        if cur.bytes().any(|b| b <= 0x1f || b == 0x7f) {
            return false;
        }
        let lower = cur.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
            return false;
        }
        if cur.split(['/', '\\']).any(|seg| seg == "..") {
            return false;
        }
        let next = decode_percent_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }

    let matches_boundary = |candidate: &str, local_only: bool| -> bool {
        let cand_vsi = is_vsi_uri(candidate);
        let cand_http =
            !cand_vsi && (candidate.starts_with("http://") || candidate.starts_with("https://"));
        prefixes.iter().any(|raw_p| {
            let p = match strip_file_uri_prefix(raw_p.as_str()) {
                Ok(Some(local_p)) => local_p,
                _ => raw_p.as_str(),
            };
            if local_only && !is_local_candidate(p) {
                return false;
            }
            // A local filesystem prefix (e.g. `/` or `file:///`) must never match GDAL VSI
            // remote URIs (`/vsicurl/...`, `/vsis3/...`, `/vsigs/...`, `/vsiaz/...`).
            if cand_vsi && is_local_candidate(p) {
                return false;
            }
            let p = if cand_http {
                p.strip_prefix("/vsicurl/").unwrap_or(p)
            } else {
                p
            };
            let matches_prefix = |pfx: &str| match candidate.strip_prefix(pfx) {
                Some(rest) => rest.is_empty() || pfx.ends_with('/') || rest.starts_with('/'),
                None => false,
            };
            if matches_prefix(p) {
                return true;
            }
            // Canonicalize HTTP(S) prefixes (lowercasing host and stripping default ports
            // `:80`/`:443`) so prefixes like `https://Bucket.Example.com:443/` still match
            // WHATWG-normalized URLs without relaxing path-boundary or scheme checks.
            if cand_http && (p.starts_with("http://") || p.starts_with("https://"))
                && let Ok(parsed_p) = reqwest::Url::parse(p) {
                    return matches_prefix(parsed_p.as_str());
                }
            false
        })
    };

    let matched = if is_file_uri {
        matches_boundary(normalized_uri, true)
    } else {
        matches_boundary(uri, false) || (is_vsicurl && matches_boundary(effective_uri, false))
    };
    if !matched {
        return false;
    }

    // Opt-in symlink hardening (Z3): canonicalize local paths (and, when the leaf does not exist,
    // the deepest existing ancestor) so symlinks inside an allowed directory pointing outside it
    // are refused with 403 without leaking existence of files under an escaping symlinked parent.
    if resolve_symlinks && (is_file_uri || is_local_candidate(effective_uri)) {
        let canon_matches_local_prefix = |canon_str: &str| -> bool {
            prefixes.iter().any(|raw_p| {
                let p = match strip_file_uri_prefix(raw_p.as_str()) {
                    Ok(Some(local_p)) => local_p,
                    _ => raw_p.as_str(),
                };
                if !is_local_candidate(p) {
                    return false;
                }
                let cp = std::fs::canonicalize(p)
                    .map(|pb| pb.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| p.to_string());
                match canon_str.strip_prefix(cp.as_str()) {
                    Some(rest) => rest.is_empty() || cp.ends_with('/') || rest.starts_with('/'),
                    None => false,
                }
            })
        };
        match std::fs::canonicalize(effective_uri) {
            Ok(canon) => {
                if !canon_matches_local_prefix(&canon.to_string_lossy()) {
                    return false;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Reject dangling symlinks outright (target could be outside the allowlist).
                if let Ok(meta) = std::fs::symlink_metadata(effective_uri)
                    && meta.file_type().is_symlink()
                {
                    return false;
                }
                // Walk up to the deepest existing ancestor and verify it stays inside an allowed
                // local prefix (prevents `/allowed/link/missing` -> 404 vs `/allowed/link/exist` -> 403).
                let mut cur_path = std::path::Path::new(effective_uri);
                while let Some(parent) = cur_path.parent() {
                    if parent.as_os_str().is_empty() {
                        break;
                    }
                    match std::fs::canonicalize(parent) {
                        Ok(canon_parent) => {
                            if !canon_matches_local_prefix(&canon_parent.to_string_lossy()) {
                                return false;
                            }
                            break;
                        }
                        Err(pe) if pe.kind() == std::io::ErrorKind::NotFound => {
                            cur_path = parent;
                        }
                        Err(_) => return false,
                    }
                }
            }
            Err(_) => return false,
        }
    }

    // For HTTP(S) URLs, also canonicalize with `reqwest::Url::parse` (the exact parser used by
    // outbound requests) so WHATWG normalization cannot escape the allowed prefix.
    if is_http {
        let Ok(parsed) = reqwest::Url::parse(effective_uri) else {
            return false;
        };
        if parsed.path().split('/').any(|seg| seg == "..") {
            return false;
        }
        let parsed_ok = matches_boundary(parsed.as_str(), false)
            || (is_vsicurl && matches_boundary(&format!("/vsicurl/{}", parsed.as_str()), false));
        if !parsed_ok {
            return false;
        }
    }

    true
}

/// Reject `uri` with [`IoError::Forbidden`] when an allowlist is configured
/// and the location is outside it.
pub fn check_uri_allowed(uri: &str) -> Result<(), IoError> {
    global_allowlist().check_url(uri)
}

/// Whether an allowlist is in force.
pub fn allowlist_enabled() -> bool {
    global_allowlist().is_enabled()
}

#[cfg(test)]
mod tests;
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use native::{allowlist_enabled, check_uri_allowed, matches_any_prefix};
