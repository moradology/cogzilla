#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Zero-dependency runtime primitives shared across all cogzilla crates: error classification
//! ([`ErrorKind`]), working-memory budgets and cooperative cancellation ([`work`]), telemetry
//! counters, text/URI helpers ([`text`]), local file identity ([`fs_identity`]), and
//! target-portable `Send`/`Sync` markers and boxed futures ([`future`]).
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Classify errors by cause | [`ErrorKind`] |
//! | Budget transient working memory & cancel work | [`WorkingMemoryBudget`], [`WorkingMemoryLease`], [`WorkError`], [`work::CancelProbe`], [`checked_working_bytes`] |
//! | Percent-encode URIs, escape XML, and normalize paths | [`text::percent_encode_component`], [`text::percent_encode_path`], [`text::percent_decode_utf8`], [`text::xml_escape`], [`text::normalize_path_segments`] |
//! | Identify a local file for cache invalidation | [`LocalFileIdentity`] |
//! | Write `Send`-on-native, relaxed-on-`wasm32` async traits | [`MaybeSend`], [`MaybeSync`], [`BoxFuture`] |
//! | Detect local / non-remote URIs | [`is_local_or_non_remote_uri`] |

pub mod fs_identity;
pub mod future;
#[doc(hidden)]
pub mod telemetry;
pub mod text;
pub mod work;

pub use fs_identity::LocalFileIdentity;
pub use future::{BoxFuture, MaybeSend, MaybeSync};
pub use work::{
    WorkError, WorkingMemoryBudget, WorkingMemoryDenialSnapshot, WorkingMemoryLease,
    WorkingMemorySite, WorkingMemorySiteDenialSnapshot, WorkingMemorySnapshot,
    checked_working_bytes,
};

/// High-level cause classification shared across all Cogzilla library error types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The caller cancelled the work.
    Cancelled,
    /// Malformed or invalid caller input (bad URI, invalid parameters, invalid CRS/projection).
    InvalidInput,
    /// Requested dataset, asset, object, or tile matrix set does not exist.
    NotFound,
    /// Query falls outside the dataset's spatial, temporal, or zoom extent (or produced no content).
    OutOfBounds,
    /// Access refused by policy allowlist or upstream authentication/authorization (HTTP 401/403).
    Forbidden,
    /// Feature, compression, sample format, codec, or operation is not supported.
    Unsupported,
    /// Request or payload exceeded a configured policy cap or size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed (HTTP 5xx, transport error, source mutated mid-read).
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Input file, metadata, or compressed stream is structurally corrupt or truncated.
    Corrupt,
    /// Local filesystem or generic I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

/// Returns `true` if `uri` is NOT an explicit remote/VSI protocol URI (covering `file://`,
/// bare filesystem paths, relative paths, or unknown schemes like `ftp://`).
///
/// Remote schemes (`http`, `https`, `s3`, `gs`, `az`, `abfs`, `abfss`) are matched
/// case-insensitively per RFC 3986; GDAL `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`
/// paths are treated as remote (`/vsicurl/file://` is local). Mirrors
/// `cogzilla_raster::uri::is_remote_uri`. Remote manifests must never resolve targets pointing at local
/// files even when `COGZILLA_ALLOWED_URL_PREFIXES` is unset.
pub fn is_local_or_non_remote_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("/vsicurl/") {
        let starts = |p: &str| rest.get(..p.len()).is_some_and(|h| h.eq_ignore_ascii_case(p));
        return !(starts("http://") || starts("https://"));
    }
    if ["/vsis3/", "/vsigs/", "/vsiaz/"].iter().any(|p| trimmed.starts_with(p)) {
        return false;
    }
    let Some(scheme_end) = trimmed.find("://") else {
        return true;
    };
    let scheme = &trimmed[..scheme_end];
    !["http", "https", "s3", "gs", "az", "abfs", "abfss"]
        .iter()
        .any(|s| scheme.eq_ignore_ascii_case(s))
}

#[cfg(test)]
mod tests {
    use super::is_local_or_non_remote_uri;

    #[test]
    fn classifies_remote_and_local_uris() {
        for remote in [
            "http://x/a",
            "HTTPS://x/a",
            " s3://b/k",
            "gs://b/k",
            "az://c/b",
            "abfs://c/b",
            "abfss://c/b",
            "/vsicurl/https://x/a",
            "/vsis3/b/k",
        ] {
            assert!(!is_local_or_non_remote_uri(remote), "{remote}");
        }
        for local in ["file:///etc/passwd", "/tmp/a.tif", "rel/a.tif", "ftp://x/a", "mem://a", "/vsicurl/file:///etc/passwd"] {
            assert!(is_local_or_non_remote_uri(local), "{local}");
        }
    }
}
