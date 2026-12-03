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
/// `gs://`, `az://`, `abfs://`, `abfss://`, `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`).
pub fn is_remote_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("s3://")
        || trimmed.starts_with("gs://")
        || trimmed.starts_with("az://")
        || trimmed.starts_with("abfs://")
        || trimmed.starts_with("abfss://")
        || trimmed
            .strip_prefix("/vsicurl/")
            .is_some_and(|r| r.starts_with("http://") || r.starts_with("https://"))
        || trimmed.starts_with("/vsis3/")
        || trimmed.starts_with("/vsigs/")
        || trimmed.starts_with("/vsiaz/")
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
mod tests {
    use super::*;

    fn list(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_comma_separated_prefixes() {
        assert_eq!(
            parse_prefixes(" https://a.example/ , s3://bucket/,, "),
            list(&["https://a.example/", "s3://bucket/"])
        );
    }

    #[test]
    fn matches_only_at_a_path_boundary() {
        let p = list(&["https://bucket.example.com", "s3://imagery/public/"]);
        assert!(matches_any_prefix(&p, "https://bucket.example.com/a.tif"));
        assert!(matches_any_prefix(&p, "https://bucket.example.com"));
        assert!(matches_any_prefix(&p, "s3://imagery/public/scene/B4.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com.evil.test/a.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com@evil.test/a.tif"));
        assert!(!matches_any_prefix(&p, "s3://imagery/private/a.tif"));
        assert!(!matches_any_prefix(&p, "/etc/passwd"));
        assert!(!matches_any_prefix(&p, "http://169.254.169.254/latest/meta-data/"));

        // Uppercase host or explicit default port (:443 / :80) in prefix matches canonicalized URLs
        // without relaxing path-boundary or lowercase-scheme checks.
        let p_norm = list(&[
            "https://Bucket.Example.com/",
            "https://port.example.com:443/public/",
            "http://plain.example.com:80/data",
        ]);
        assert!(matches_any_prefix(&p_norm, "https://Bucket.Example.com/a.tif"));
        assert!(matches_any_prefix(&p_norm, "https://bucket.example.com/a.tif"));
        assert!(matches_any_prefix(&p_norm, "https://port.example.com:443/public/a.tif"));
        assert!(matches_any_prefix(&p_norm, "https://port.example.com/public/a.tif"));
        assert!(matches_any_prefix(&p_norm, "http://plain.example.com:80/data/a.tif"));
        assert!(!matches_any_prefix(&p_norm, "https://bucket.example.com.evil.test/a.tif"));
        assert!(!matches_any_prefix(&p_norm, "http://plain.example.com/data2/a.tif"));
        assert!(!matches_any_prefix(&p_norm, "HTTPS://bucket.example.com/a.tif"));
    }

    #[test]
    fn rejects_parent_directory_segments() {
        let p = list(&["/data/", "https://bucket.example.com/"]);
        assert!(matches_any_prefix(&p, "/data/dem.tif"));
        assert!(!matches_any_prefix(&p, "/data/../etc/passwd"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/a/../../b.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/a/%2e%2e/b.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/a/..%2fb.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/a/%252e%252e/b.tif"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/public/..?x=1"));
        assert!(!matches_any_prefix(&p, "https://bucket.example.com/public/..#frag"));
        assert!(matches_any_prefix(&p, "https://bucket.example.com/a..b.tif"));
        // Presigned S3 URLs (`%2F` in X-Amz-Credential) and Azure SAS URLs (`%2F` in base64 sig)
        // must be allowed while `%2F` in the path remains rejected.
        assert!(matches_any_prefix(
            &p,
            "https://bucket.example.com/scene.tif?X-Amz-Credential=AKIA%2F20261124%2Fus-west-2%2Fs3%2Faws4_request"
        ));
        assert!(matches_any_prefix(
            &p,
            "https://bucket.example.com/scene.tif?sig=abc%2Fdef%2B123%3D"
        ));
        // Cloud object URIs treat `?`/`#` as literal key bytes, so `?/../..` must be rejected!
        let cloud_p = list(&["gs://allowed/public/", "az://acct/public/", "s3://allowed/public/"]);
        assert!(!matches_any_prefix(&cloud_p, "gs://allowed/public/?/../../../secret-bucket/key.tif"));
        assert!(!matches_any_prefix(&cloud_p, "az://acct/public/?/../../../private/blob.tif"));
        assert!(!matches_any_prefix(&cloud_p, "s3://allowed/public/#/../../secret/key.tif"));
        assert!(matches_any_prefix(&cloud_p, "gs://allowed/public/scene.tif"));

        // WHATWG URL parser strips ASCII `\t`/`\r`/`\n` before dot-segment resolution:
        // both raw control chars and percent-encoded `%09`/`%0a`/`%0d` must be rejected.
        let gcs_http = list(&["https://storage.googleapis.com/public-bucket/"]);
        assert!(!matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/.\t./private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/.\r./private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/.\n./private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/.%09./private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/%2%09e%2%09e/private-bucket/secret.tif"
        ));
        assert!(matches_any_prefix(
            &gcs_http,
            "https://storage.googleapis.com/public-bucket/scene.tif"
        ));

        // GDAL `/vsicurl/http(s)://...` prefix unwrapping and traversal protection.
        assert!(matches_any_prefix(
            &gcs_http,
            "/vsicurl/https://storage.googleapis.com/public-bucket/scene.tif"
        ));
        assert!(!matches_any_prefix(
            &gcs_http,
            "/vsicurl/https://storage.googleapis.com/public-bucket/../private/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &list(&["/vsicurl/"]),
            "/vsicurl/file:///etc/passwd"
        ));
    }

    #[test]
    fn normalizes_file_uri_and_rejects_remote_file_hosts() {
        let p = list(&["/allowed/dir"]);
        assert!(matches_any_prefix(&p, "/allowed/dir/a.tif"));
        assert!(matches_any_prefix(&p, "file:///allowed/dir/a.tif"));
        assert!(matches_any_prefix(&p, "file://localhost/allowed/dir/a.tif"));
        assert!(!matches_any_prefix(&p, "file:///allowed/dir2/a.tif"));
        assert!(!matches_any_prefix(&p, "file:///other/a.tif"));
        assert!(!matches_any_prefix(&p, "file:///allowed/dir/../etc/passwd"));
        assert!(!matches_any_prefix(&p, "file://localhost/allowed/dir/../etc/passwd"));
        assert!(!matches_any_prefix(&p, "file://evil/allowed/dir/a.tif"));

        // Configured `file://` prefix also matches bare local paths and `file://localhost`.
        let p_file = list(&["file:///allowed/dir/"]);
        assert!(matches_any_prefix(&p_file, "/allowed/dir/a.tif"));
        assert!(matches_any_prefix(&p_file, "file:///allowed/dir/a.tif"));
        assert!(matches_any_prefix(&p_file, "file://localhost/allowed/dir/a.tif"));
        assert!(!matches_any_prefix(&p_file, "/allowed/other/a.tif"));

        // `file://` URIs must never match remote HTTP or GDAL VSI prefixes (parser differential).
        let p_remote = list(&["https://allowed.example/", "/vsis3/bucket/"]);
        assert!(!matches_any_prefix(
            &p_remote,
            "file:///vsicurl/https://allowed.example/a.tif"
        ));
        assert!(!matches_any_prefix(
            &p_remote,
            "file://localhost/vsicurl/https://allowed.example/a.tif"
        ));
        assert!(!matches_any_prefix(&p_remote, "file:///vsis3/bucket/a.tif"));
    }

    #[cfg(unix)]
    #[test]
    fn opt_in_symlink_resolution_blocks_escape() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!(
            "cogzilla-allowlist-symlink-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let allowed = base.join("allowed");
        let outside = base.join("outside");
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let ok_file = allowed.join("ok.tif");
        let secret_file = outside.join("secret.tif");
        std::fs::write(&ok_file, b"ok").unwrap();
        std::fs::write(&secret_file, b"secret").unwrap();

        let escape_link = allowed.join("escape.tif");
        symlink(&secret_file, &escape_link).unwrap();

        let prefixes = vec![allowed.to_string_lossy().into_owned()];
        let ok_str = ok_file.to_string_lossy();
        let link_str = escape_link.to_string_lossy();
        let link_file_uri = format!("file://{link_str}");

        // Default (resolve_symlinks = false): lexical match allows both.
        assert!(matches_any_prefix_with_opts(&prefixes, &ok_str, false));
        assert!(matches_any_prefix_with_opts(&prefixes, &link_str, false));

        // Opt-in (resolve_symlinks = true): regular file allowed, escaping symlink refused.
        assert!(matches_any_prefix_with_opts(&prefixes, &ok_str, true));
        assert!(!matches_any_prefix_with_opts(&prefixes, &link_str, true));
        assert!(!matches_any_prefix_with_opts(&prefixes, &link_file_uri, true));

        // Non-existent file under allowed prefix falls through to normal 404.
        let missing = allowed.join("missing.tif");
        assert!(matches_any_prefix_with_opts(
            &prefixes,
            &missing.to_string_lossy(),
            true
        ));

        // Symlinked parent dir pointing outside: both existing and missing leaves are refused (403),
        // preventing a 403-vs-404 existence oracle.
        let dir_link = allowed.join("dir_link");
        symlink(&outside, &dir_link).unwrap();
        assert!(!matches_any_prefix_with_opts(
            &prefixes,
            &dir_link.join("secret.tif").to_string_lossy(),
            true
        ));
        assert!(!matches_any_prefix_with_opts(
            &prefixes,
            &dir_link.join("does_not_exist.tif").to_string_lossy(),
            true
        ));

        // Dangling symlink pointing outside is refused (403).
        let dangling = allowed.join("dangling.tif");
        symlink(outside.join("nonexistent.tif"), &dangling).unwrap();
        assert!(!matches_any_prefix_with_opts(
            &prefixes,
            &dangling.to_string_lossy(),
            true
        ));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn local_root_prefix_rejects_vsi_remote_ssrf_and_vsicurl_prefix_allows_redirect() {
        // Audit #66 #6: local `/` or `file:///` must never allow GDAL VSI remote URIs.
        for local_root in [vec!["/".to_string()], vec!["file:///".to_string()]] {
            assert!(matches_any_prefix(&local_root, "/data/ok.tif"));
            assert!(matches_any_prefix(&local_root, "file:///data/ok.tif"));
            assert!(!matches_any_prefix(
                &local_root,
                "/vsicurl/http://169.254.169.254/latest/meta-data/"
            ));
            assert!(!matches_any_prefix(&local_root, "/vsis3/private-bucket/secret.tif"));
            assert!(!matches_any_prefix(&local_root, "/vsigs/private-bucket/secret.tif"));
            assert!(!matches_any_prefix(&local_root, "/vsiaz/private-container/secret.tif"));
        }

        // Audit #66 #9: `/vsicurl/https://...` prefix must allow same-prefix HTTP redirects.
        let vsicurl_prefixes = vec!["/vsicurl/https://allowed.example/public/".to_string()];
        assert!(matches_any_prefix(
            &vsicurl_prefixes,
            "/vsicurl/https://allowed.example/public/a.tif"
        ));
        assert!(matches_any_prefix(
            &vsicurl_prefixes,
            "https://allowed.example/public/v2/a.tif"
        ));
        assert!(!matches_any_prefix(
            &vsicurl_prefixes,
            "https://evil.example/public/a.tif"
        ));
    }

    #[test]
    fn distinct_url_allowlist_instances_enforce_independent_policies_without_env() {
        let policy_a = UrlAllowlist::new(
            vec!["https://tenant-a.example/data/".to_string()],
            false,
        );
        let policy_b = UrlAllowlist::new(
            vec!["s3://tenant-b-bucket/public/".to_string()],
            true,
        );
        let open_policy = UrlAllowlist::allow_all();

        assert!(policy_a.is_enabled());
        assert!(policy_b.is_enabled());
        assert!(!open_policy.is_enabled());

        // Policy A allows tenant-a HTTPS and rejects tenant-b S3.
        assert!(policy_a.check_url("https://tenant-a.example/data/dem.tif").is_ok());
        assert!(matches!(
            policy_a.check_url("s3://tenant-b-bucket/public/dem.tif"),
            Err(IoError::Forbidden(_))
        ));

        // Policy B allows tenant-b S3 and rejects tenant-a HTTPS.
        assert!(policy_b.check_url("s3://tenant-b-bucket/public/dem.tif").is_ok());
        assert!(matches!(
            policy_b.check_url("https://tenant-a.example/data/dem.tif"),
            Err(IoError::Forbidden(_))
        ));

        // Open policy allows both.
        assert!(open_policy.check_url("https://tenant-a.example/data/dem.tif").is_ok());
        assert!(open_policy.check_url("s3://tenant-b-bucket/public/dem.tif").is_ok());

        // Two CogStore instances with independent UrlAllowlists enforce their own policies.
        let store_a = crate::CogStore::new(1024 * 1024).with_allowlist(policy_a);
        let store_b = crate::CogStore::new(1024 * 1024).with_allowlist(policy_b);

        assert!(store_a.open_source("https://tenant-a.example/data/dem.tif").is_ok());
        assert!(matches!(
            store_a.open_source("s3://tenant-b-bucket/public/dem.tif"),
            Err(IoError::Forbidden(_))
        ));
        assert!(matches!(
            store_b.open_source("https://tenant-a.example/data/dem.tif"),
            Err(IoError::Forbidden(_))
        ));
    }

    #[test]
    fn strip_file_uri_and_remote_uri_classification() {
        assert_eq!(strip_file_uri_prefix("file:///data/a.tif"), Ok(Some("/data/a.tif")));
        assert_eq!(
            strip_file_uri_prefix("file://localhost/data/a.tif"),
            Ok(Some("/data/a.tif"))
        );
        assert_eq!(strip_file_uri_prefix("file://localhost"), Ok(Some("/")));
        assert_eq!(
            strip_file_uri_prefix("file://otherhost/data/a.tif"),
            Err(NonLocalFileUriError)
        );
        assert_eq!(strip_file_uri_prefix("file://"), Err(NonLocalFileUriError));
        assert_eq!(
            NonLocalFileUriError.to_string(),
            "non-local file:// URI host is not allowed"
        );
        let boxed: Result<Option<&str>, Box<dyn std::error::Error>> =
            (|| Ok(strip_file_uri_prefix("file://otherhost/data/a.tif")?))();
        assert_eq!(
            boxed.unwrap_err().to_string(),
            "non-local file:// URI host is not allowed"
        );
        assert_eq!(strip_file_uri_prefix("/data/a.tif"), Ok(None));
        assert_eq!(strip_file_uri_prefix("https://example.com/a.tif"), Ok(None));

        for remote in [
            "http://example.com/a.tif",
            "https://example.com/a.tif",
            "  https://example.com/a.tif  ",
            "s3://bucket/a.tif",
            "gs://bucket/a.tif",
            "az://acct/cont/a.tif",
            "abfs://cont@acct/a.tif",
            "abfss://cont@acct/a.tif",
            "/vsicurl/http://example.com/a.tif",
            "/vsicurl/https://example.com/a.tif",
            "/vsis3/bucket/a.tif",
            "/vsigs/bucket/a.tif",
            "/vsiaz/cont/a.tif",
        ] {
            assert!(is_remote_uri(remote), "expected remote: {remote}");
            assert!(!is_local_or_non_remote_uri(remote), "expected not local: {remote}");
        }

        for local in [
            "/etc/passwd",
            "relative/a.tif",
            "file:///etc/passwd",
            "/vsicurl/file:///etc/passwd",
            "ftp://example.com/a.tif",
            "",
        ] {
            assert!(!is_remote_uri(local), "expected not remote: {local}");
            assert!(is_local_or_non_remote_uri(local), "expected local/non-remote: {local}");
        }
    }

    #[test]
    fn check_child_uri_blocks_remote_to_local_even_when_allow_all() {
        let open = UrlAllowlist::allow_all();
        // Remote parent referencing local child is always forbidden regardless of allowlist.
        for child in [
            "/etc/passwd",
            "file:///etc/passwd",
            "relative.tif",
            "/vsicurl/file:///etc/passwd",
        ] {
            let err = open
                .check_child_uri_allowed("https://stac.example/item.json", child, "STAC item")
                .unwrap_err();
            assert!(matches!(err, IoError::Forbidden(_)), "expected Forbidden for {child}");
            assert!(err.to_string().contains("STAC item"));
        }

        // Local parent -> local child allowed when allow_all, enforced when allowlist active.
        assert!(open
            .check_child_uri_allowed("/data/item.json", "/data/asset.tif", "STAC item")
            .is_ok());
        let strict = UrlAllowlist::new(vec!["  /data/public/ ".into(), " ".into()], false)
            .with_resolve_symlinks(true);
        assert_eq!(strict.allowed_prefixes, vec!["/data/public/"]);
        assert!(strict.resolve_symlinks);
        assert!(strict
            .check_child_uri_allowed("/data/item.json", "/data/private/secret.tif", "STAC item")
            .is_err());

        // Remote parent -> remote child enforces allowlist and redacts credentials in error.
        let remote_only = UrlAllowlist::new(vec!["https://allowed.example/".into()], false);
        assert!(remote_only
            .check_child_uri_allowed(
                "https://allowed.example/item.json",
                "https://allowed.example/cog.tif",
                "STAC item"
            )
            .is_ok());
        let err = remote_only
            .check_child_uri_allowed(
                "https://allowed.example/item.json",
                "https://user:secret@evil.example/cog.tif?token=TOPSECRET",
                "STAC item",
            )
            .unwrap_err();
        let msg = err.to_string();
        assert!(!msg.contains("secret"), "error leaked password: {msg}");
        assert!(!msg.contains("TOPSECRET"), "error leaked query token: {msg}");
    }

    #[test]
    fn rejects_backslash_del_nul_and_triple_encoded_traversal() {
        let p = list(&["https://bucket.example.com/public/", "/data/public/"]);
        for bad in [
            "https://bucket.example.com/public/a\\..\\b.tif",
            "https://bucket.example.com/public/a%5cb.tif",
            "https://bucket.example.com/public/a%2fb.tif",
            "https://bucket.example.com/public/%25252e%25252e/secret.tif",
            "https://bucket.example.com/public/a\x7fb.tif",
            "https://bucket.example.com/public/a\0b.tif",
            "https://bucket.example.com/public/a%00b.tif",
            "/data/public/..\\secret.tif",
        ] {
            assert!(!matches_any_prefix(&p, bad), "expected rejection for {bad:?}");
        }
        // Malformed HTTP URL that passes prefix check is still rejected by Url::parse.
        let malformed_p = list(&["http://127.0.0.1:99999/"]);
        assert!(!matches_any_prefix(&malformed_p, "http://127.0.0.1:99999/a.tif"));
    }
}
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use native::{allowlist_enabled, check_uri_allowed, matches_any_prefix};
