use super::*;

/// Map a [`cogzilla_io::IoError`] into `Result<Option<T>, ZarrError>` (404 / NotFound -> `Ok(None)`).
pub fn map_io_err<T>(key: String, err: IoError) -> Result<Option<T>, ZarrError> {
    let key = cogzilla_io::redact_http_url(&key);
    match err.root() {
        IoError::Work(w) => Err(ZarrError::Work(w.clone())),
        IoError::HttpStatus { status: 404, .. } => Ok(None),
        IoError::HttpStatus {
            status: status @ (401 | 403),
            ..
        } => Err(ZarrError::UpstreamRefused {
            key,
            status: *status,
        }),
        IoError::Forbidden(_) => Err(ZarrError::Forbidden(key)),
        IoError::Unsupported(detail) => Err(ZarrError::UnsupportedOperation {
            detail: detail.clone(),
        }),
        IoError::ResponseTooLarge { limit, actual } => Err(ZarrError::CapExceeded {
            kind: "remote_response_bytes",
            computed: actual
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or_else(|| limit.saturating_add(1)),
            cap: *limit,
        }),
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        IoError::Http(e) if e.is_timeout() => Err(ZarrError::UpstreamTimeout {
            key,
            detail: e.to_string(),
        }),
        IoError::HttpStatus {
            status: status @ (408 | 504),
            ..
        } => Err(ZarrError::UpstreamTimeout {
            key,
            detail: format!("HTTP {status}"),
        }),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::TimedOut => {
            Err(ZarrError::UpstreamTimeout {
                key,
                detail: e.to_string(),
            })
        }
        IoError::SourceChanged { .. } => Err(ZarrError::SourceChanged { key }),
        other => Err(ZarrError::UpstreamError {
            key,
            detail: other.to_string(),
        }),
    }
}

/// Map a [`cogzilla_io::IoError`] for an external virtual-chunk target into
/// `Result<Option<T>, ZarrError>`, preserving HTTP 404 and local ENOENT as explicit
/// [`ZarrError::UpstreamError`] instead of silently treating missing targets as absent chunks.
pub(super) fn map_io_err_external<T>(key: String, err: IoError) -> Result<Option<T>, ZarrError> {
    let key = cogzilla_io::redact_http_url(&key);
    match err.root() {
        IoError::HttpStatus { status: 404, .. } => Err(ZarrError::UpstreamError {
            key,
            detail: "HTTP 404 Not Found".to_string(),
        }),
        IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Err(ZarrError::UpstreamError {
                key,
                detail: e.to_string(),
            })
        }
        _ => map_io_err(key, err),
    }
}

/// Scrub `?query`, `#fragment`, and `user:pass@` credentials from any URL tokens embedded
/// inside free-form error text.
use cogzilla_io::redact_urls_in_text;

/// Map a [`ZarrError`] into [`TilerError`], preserving error kind semantics across Zarr, STAC,
/// and mosaic operations.
pub fn zarr_err_to_tiler_err(err: ZarrError) -> TilerError {
    match err {
        ZarrError::NotFound { key } => TilerError::NotFound(cogzilla_io::redact_http_url(&key)),
        ZarrError::OutOfBounds { detail } => TilerError::NotFound(redact_urls_in_text(&detail)),
        ZarrError::Forbidden(detail) => {
            TilerError::Io(IoError::Forbidden(redact_urls_in_text(&detail)))
        }
        ZarrError::UpstreamRefused { key, status } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Io(IoError::Forbidden(format!(
                "upstream refused ({status}) for {safe}"
            )))
        }
        ZarrError::UpstreamTimeout { key, detail } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Io(IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("Zarr upstream timeout for '{safe}': {detail}"),
            )))
        }
        ZarrError::UnsupportedCodec {
            codec,
            chunk_key,
            supported,
        } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::NotImplemented(format!(
                "unsupported codec {codec:?} on chunk '{safe}' (supported: {supported})"
            ))
        }
        e @ (ZarrError::UnsupportedOperation { .. } | ZarrError::UnsupportedCodecId { .. }) => {
            TilerError::NotImplemented(e.to_string())
        }
        ZarrError::MissingChunk { chunk_key } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::Upstream(format!(
                "chunk '{safe}' is missing and array has no fill value"
            ))
        }
        ZarrError::Codec {
            codec,
            chunk_key,
            detail,
        } => {
            let safe = cogzilla_io::redact_http_url(&chunk_key);
            TilerError::Upstream(format!(
                "codec {codec:?} failed on chunk '{safe}': {detail}"
            ))
        }
        ZarrError::Io { key, message } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Upstream(format!(
                "store I/O error on key '{safe}': {}",
                redact_urls_in_text(&message)
            ))
        }
        ZarrError::SourceChanged { key } => TilerError::Io(IoError::SourceChanged {
            url: cogzilla_io::redact_http_url(&key),
        }),
        ZarrError::Work(err) => TilerError::Work(err),
        ZarrError::UpstreamError { key, detail } => {
            let safe = cogzilla_io::redact_http_url(&key);
            TilerError::Upstream(format!(
                "Zarr upstream error for '{safe}': {}",
                redact_urls_in_text(&detail)
            ))
        }
        ZarrError::CapExceeded {
            kind,
            computed,
            cap,
        } => TilerError::BadRequest(format!("Zarr cap exceeded ({kind}: {computed} > {cap})")),
        ZarrError::ChunkTooLarge {
            chunk_key,
            bytes,
            cap,
        } => TilerError::BadRequest(format!(
            "Zarr chunk '{}' too large ({bytes} > {cap})",
            cogzilla_io::redact_http_url(&chunk_key)
        )),
        err @ (ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_)) => TilerError::BadRequest(err.to_string()),
        other => TilerError::Zarr(other),
    }
}
