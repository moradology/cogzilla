use super::*;

/// Encode observed HTTP/cloud `ETag` and `Last-Modified` validators into a single lossless
/// string token for carrying across `cogzilla-zarr`'s `ZarrStore` boundary.
pub(super) fn encode_remote_validator(
    etag: Option<&str>,
    last_modified: Option<&str>,
) -> Option<String> {
    match (etag, last_modified) {
        (None, None) => None,
        (Some(e), None) => Some(format!("e:{e}")),
        (None, Some(lm)) => Some(format!("lm:{lm}")),
        (Some(e), Some(lm)) => Some(format!("e:{e}\0lm:{lm}")),
    }
}

pub(super) fn range_validator(rr: &cogzilla_io::RangeResponse) -> Option<String> {
    encode_remote_validator(rr.etag.as_deref(), rr.last_modified.as_deref())
}

/// Decode a token produced by [`encode_remote_validator`] back into [`cogzilla_io::RemoteValidator`].
pub(super) fn decode_remote_validator(token: &str) -> Option<cogzilla_io::RemoteValidator> {
    if token.is_empty() {
        return None;
    }
    let mut etag = None;
    let mut last_modified = None;
    for part in token.split('\0') {
        if let Some(e) = part.strip_prefix("e:") {
            etag = Some(e.to_string());
        } else if let Some(lm) = part.strip_prefix("lm:") {
            last_modified = Some(lm.to_string());
        }
    }
    if etag.is_none() && last_modified.is_none() {
        etag = Some(token.to_string());
    }
    let rv = cogzilla_io::RemoteValidator {
        etag,
        last_modified,
    };
    rv.is_present().then_some(rv)
}

/// The validator in `token`, if it is a strong `ETag` and so identifies an object's exact bytes
/// (`Last-Modified` misses a second write within the same second).
pub(super) fn strong_validator(token: Option<&str>) -> Option<RemoteValidator> {
    token
        .and_then(decode_remote_validator)
        .filter(|v| v.strong_etag().is_some())
}

/// Cache scope for bytes read from one revision of an object. Bytes identified by a strong `ETag`
/// stay usable when a mutable store's data generation advances, so only the root scope is included;
/// weak ETags, `Last-Modified`-only, or absent validators require the full source revision.
pub(super) fn combine_cache_scope(
    revision: Option<&ZarrSourceRevision>,
    object_validator: Option<&str>,
) -> Option<String> {
    let scope = revision.map(|rev| {
        if strong_validator(object_validator).is_some() {
            rev.root_scope_key()
        } else {
            rev.cache_scope_key()
        }
    });
    match (
        scope.as_deref().filter(|s| !s.is_empty()),
        object_validator.filter(|v| !v.is_empty()),
    ) {
        (None, None) => None,
        (Some(s), None) => Some(s.to_string()),
        (None, Some(v)) => Some(format!("val:{v}")),
        (Some(s), Some(v)) => Some(format!("{s}\0val:{v}")),
    }
}

pub(super) fn scoped_cache_key(uri: &str, scope: Option<&str>) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}"),
        _ => uri.to_string(),
    }
}

/// [`scoped_cache_key`] under the full cache scope of `revision`.
pub(super) fn revision_cache_key(uri: &str, revision: Option<&ZarrSourceRevision>) -> String {
    let scope = revision.map(ZarrSourceRevision::cache_scope_key);
    scoped_cache_key(uri, scope.as_deref())
}

pub(super) fn scoped_range_cache_key(
    uri: &str,
    scope: Option<&str>,
    start: u64,
    end: u64,
) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}#r:{start}-{end}"),
        _ => format!("{uri}#r:{start}-{end}"),
    }
}

pub(super) fn scoped_suffix_cache_key(uri: &str, scope: Option<&str>, suffix_bytes: u64) -> String {
    match scope {
        Some(s) if !s.is_empty() => format!("{uri}\0gen:{s}#suffix:{suffix_bytes}"),
        _ => format!("{uri}#suffix:{suffix_bytes}"),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn scoped_whole_shard_cache_key(
    uri: &str,
    revision: Option<&ZarrSourceRevision>,
    object_validator: Option<&str>,
) -> String {
    let scope = combine_cache_scope(revision, object_validator);
    format!("{}#whole_shard", scoped_cache_key(uri, scope.as_deref()))
}
