#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::fs::File;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::Path;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use bytes::Bytes;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cloud::{
    AzureConfig, AzureTarget, AzureTokenCache, GcsConfig, GcsTokenCache, parse_azure_uri,
    parse_gcs_uri,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use crate::error::io_error_from_reqwest;
pub use crate::error::{
    ErrorKind, IoError, IoMetrics, RangeResponse, RemoteValidator, parse_content_range_total_str,
    redact_http_url, validate_content_range_headers,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::limiter::AimdLimiter;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::s3::{DynamicCredsCache, S3Config, parse_s3_uri};

/// Shared credential and OAuth token caches for S3, GCS, and Azure backends.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Default)]
pub struct CloudAuthCaches {
    /// Cached AWS STS / IMDS / SSO credentials.
    pub dynamic_creds: Arc<DynamicCredsCache>,
    /// Cached GCS OAuth2 access tokens.
    pub gcs_token_cache: Arc<GcsTokenCache>,
    /// Cached Azure OAuth2 access tokens.
    pub azure_token_cache: Arc<AzureTokenCache>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Clone)]
pub enum CogSource {
    LocalFile {
        file: Arc<File>,
        initial_len: u64,
    },
    RemoteS3 {
        bucket: String,
        key: String,
        client: reqwest::Client,
        s3_cfg: S3Config,
        dynamic_creds: Arc<DynamicCredsCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteHttp {
        url: String,
        client: reqwest::Client,
        max_retries: u32,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteGcs {
        bucket: String,
        key: String,
        client: reqwest::Client,
        cfg: GcsConfig,
        token_cache: Arc<GcsTokenCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
    RemoteAzure {
        target: AzureTarget,
        client: reqwest::Client,
        cfg: AzureConfig,
        token_cache: Arc<AzureTokenCache>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl std::fmt::Debug for CogSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LocalFile { file, .. } => f
                .debug_struct("CogSource::LocalFile")
                .field("len", &file.metadata().ok().map(|m| m.len()))
                .finish_non_exhaustive(),
            Self::RemoteS3 { bucket, key, .. } => f
                .debug_struct("CogSource::RemoteS3")
                .field("bucket", bucket)
                .field("key", key)
                .finish_non_exhaustive(),
            Self::RemoteHttp { url, max_retries, .. } => f
                .debug_struct("CogSource::RemoteHttp")
                .field("url", url)
                .field("max_retries", max_retries)
                .finish_non_exhaustive(),
            Self::RemoteGcs { bucket, key, .. } => f
                .debug_struct("CogSource::RemoteGcs")
                .field("bucket", bucket)
                .field("key", key)
                .finish_non_exhaustive(),
            Self::RemoteAzure { target, .. } => f
                .debug_struct("CogSource::RemoteAzure")
                .field("target", target)
                .finish_non_exhaustive(),
        }
    }
}

/// Strip `file://` / `file://localhost` for local paths, or reject any unrecognized `<scheme>://`
/// URI with [`IoError::InvalidUri`] naming the unsupported scheme and the supported ones.
pub fn resolve_local_or_reject_scheme(uri: &str) -> Result<&str, IoError> {
    match crate::allowlist::strip_file_uri_prefix(uri) {
        Ok(Some(local)) => return Ok(local),
        Ok(None) => {}
        Err(_) => {
            return Err(IoError::InvalidUri(format!(
                "non-local host in file:// URI '{uri}' (expected file:///path or file://localhost/path)"
            )));
        }
    }
    if let Some(idx) = uri.find("://") {
        let scheme = &uri[..idx];
        let is_valid_scheme = !scheme.is_empty()
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if is_valid_scheme {
            return Err(IoError::InvalidUri(format!(
                "unsupported URI scheme '{scheme}://' (supported: http, https, s3, gs, az, abfs, abfss, file, or local path)"
            )));
        }
    }
    Ok(uri)
}

/// A requested tile byte range `(slot_idx, file_offset, byte_len)` using `(offset, len)`
/// semantics.
///
/// `len` is `u32` because this struct is designed for TIFF tile/strip byte counts (`<= 4 GiB`).
/// Generic callers with `u64` lengths must validate `u32::try_from(len)` (returning an error or
/// issuing a direct `u64` range fetch) rather than clamping to `u32::MAX`.
#[derive(Debug, Clone, Copy)]
pub struct TileByteReq {
    pub slot: usize,
    pub offset: u64,
    pub len: u32,
}

/// A coalesced contiguous HTTP byte range `[start, end)` covering one or more `TileByteReq`s.
#[derive(Debug, Clone)]
pub struct CoalescedSpan {
    pub start: u64,
    pub end: u64,
    pub items: Vec<TileByteReq>,
}

/// Coalesce nearby byte ranges separated by `<= gap_threshold` bytes (up to `max_span_bytes`)
/// to minimize HTTP/S3 round trips.
pub fn coalesce_ranges(
    mut reqs: Vec<TileByteReq>,
    gap_threshold: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedSpan> {
    if reqs.is_empty() {
        return Vec::new();
    }
    reqs.sort_unstable_by_key(|r| r.offset);

    let mut spans: Vec<CoalescedSpan> = Vec::with_capacity(reqs.len());
    for r in reqs {
        let r_end = r.offset.saturating_add(r.len as u64);
        if let Some(last) = spans.last_mut() {
            let new_end = last.end.max(r_end);
            let contained = r.offset >= last.start && r_end <= last.end;
            if contained
                || (r.offset <= last.end.saturating_add(gap_threshold)
                    && new_end.saturating_sub(last.start) <= max_span_bytes)
            {
                last.end = new_end;
                last.items.push(r);
                continue;
            }
        }
        spans.push(CoalescedSpan {
            start: r.offset,
            end: r_end,
            items: vec![r],
        });
    }
    spans
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), unix))]
fn read_file_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), windows))]
fn read_file_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

/// Positioned read (`pread` on Unix, `seek_read` on Windows) of up to `buf.len()` bytes starting
/// at `offset`. Stops cleanly at EOF without risking `SIGBUS` if the file is truncated in place.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn pread_up_to(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut total = 0usize;
    while !buf.is_empty() {
        match read_file_at(file, buf, offset) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                offset = offset.saturating_add(n as u64);
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_raster::LocalFileIdentity;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn fetch_local_range(
    file: &File,
    initial_len: u64,
    start: u64,
    end: u64,
    validator: Option<&RemoteValidator>,
    want_etag: bool,
) -> Result<RangeResponse, IoError> {
    let meta_before = file.metadata()?;
    let id_before = LocalFileIdentity::from_metadata(&meta_before);
    let total_size = id_before.len();
    let mut formatted_etag: Option<String> = None;
    if let Some(v) = validator {
        let etag = id_before.to_etag();
        v.check_headers("local-file", Some(etag.as_str()), None, false)?;
        formatted_etag = Some(etag);
    }
    if total_size < initial_len && end > total_size {
        return Err(IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "local file truncated from {initial_len} to {total_size} bytes while reading [{start}, {end})"
            ),
        )));
    }
    if start >= total_size {
        let etag = if want_etag {
            Some(formatted_etag.unwrap_or_else(|| id_before.to_etag()))
        } else {
            None
        };
        return Ok(RangeResponse {
            bytes: Bytes::new(),
            etag,
            last_modified: None,
            total_size: Some(total_size),
        });
    }
    let clamped_end = end.min(total_size);
    let len = usize::try_from(clamped_end - start).map_err(|_| {
        IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "local range length exceeds addressable memory",
        ))
    })?;
    let mut buf = vec![0u8; len];
    let got = pread_up_to(file, &mut buf, start)?;
    if got < len {
        return Err(IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "local file truncated mid-read at offset {} while reading [{start}, {end})",
                start.saturating_add(got as u64)
            ),
        )));
    }
    if validator.is_some() {
        let meta_after = file.metadata()?;
        let id_after = LocalFileIdentity::from_metadata(&meta_after);
        if id_after != id_before {
            return Err(IoError::SourceChanged {
                url: "local-file".to_string(),
            });
        }
    }
    let etag = if want_etag {
        Some(formatted_etag.unwrap_or_else(|| id_before.to_etag()))
    } else {
        None
    };
    Ok(RangeResponse {
        bytes: Bytes::from(buf),
        etag,
        last_modified: None,
        total_size: Some(total_size),
    })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogSource {
    pub fn open_local(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let file = File::open(path)?;
        let initial_len = file.metadata()?.len();
        Ok(Self::LocalFile {
            file: Arc::new(file),
            initial_len,
        })
    }

    /// Return `fstat` metadata from the open local file descriptor, or `Ok(None)` for remote
    /// sources. Capturing freshness metadata from the opened FD eliminates the `stat`/`open`
    /// TOCTOU window when a local file is atomically replaced via rename.
    pub fn local_metadata(&self) -> Result<Option<std::fs::Metadata>, IoError> {
        match self {
            Self::LocalFile { file, .. } => Ok(Some(file.metadata()?)),
            _ => Ok(None),
        }
    }

    pub fn open_remote(
        uri: &str,
        client: reqwest::Client,
        s3_cfg: Option<S3Config>,
        metrics: Arc<IoMetrics>,
    ) -> Result<Self, IoError> {
        Self::open_remote_limited(uri, client, s3_cfg, metrics, Arc::new(AimdLimiter::from_env()))
    }

    pub fn open_remote_limited(
        uri: &str,
        client: reqwest::Client,
        s3_cfg: Option<S3Config>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
    ) -> Result<Self, IoError> {
        Self::open_remote_with_caches(
            uri,
            client,
            s3_cfg,
            metrics,
            limiter,
            CloudAuthCaches::default(),
        )
    }

    pub fn open_remote_with_caches(
        uri: &str,
        client: reqwest::Client,
        s3_cfg: Option<S3Config>,
        metrics: Arc<IoMetrics>,
        limiter: Arc<AimdLimiter>,
        caches: CloudAuthCaches,
    ) -> Result<Self, IoError> {
        let CloudAuthCaches {
            dynamic_creds,
            gcs_token_cache,
            azure_token_cache,
        } = caches;
        if let Some((bucket, key)) = parse_s3_uri(uri) {
            let cfg = s3_cfg.unwrap_or_else(S3Config::from_env_full);
            Ok(Self::RemoteS3 {
                bucket: bucket.to_string(),
                key: key.to_string(),
                client,
                s3_cfg: cfg,
                dynamic_creds,
                metrics,
                limiter,
            })
        } else if uri.starts_with("s3://") || uri.starts_with("/vsis3/") {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some((bucket, key)) = parse_gcs_uri(uri) {
            Ok(Self::RemoteGcs {
                bucket: bucket.to_string(),
                key: key.to_string(),
                client,
                cfg: GcsConfig::from_env(),
                token_cache: gcs_token_cache,
                metrics,
                limiter,
            })
        } else if uri.starts_with("gs://") || uri.starts_with("/vsigs/") {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some(target) = parse_azure_uri(uri, None) {
            Ok(Self::RemoteAzure {
                target,
                client,
                cfg: AzureConfig::from_env(),
                token_cache: azure_token_cache,
                metrics,
                limiter,
            })
        } else if uri.starts_with("az://")
            || uri.starts_with("abfs://")
            || uri.starts_with("abfss://")
            || uri.starts_with("/vsiaz/")
        {
            Err(IoError::InvalidUri(uri.to_string()))
        } else if let Some(http_url) = uri
            .strip_prefix("/vsicurl/")
            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
            .or_else(|| {
                (uri.starts_with("http://") || uri.starts_with("https://")).then_some(uri)
            })
        {
            let max_retries = crate::retry::RetryPolicy::from_env().max_retries;
            Ok(Self::RemoteHttp {
                url: http_url.to_string(),
                client,
                max_retries,
                metrics,
                limiter,
            })
        } else if uri.starts_with("/vsicurl/") {
            Err(IoError::InvalidUri(uri.to_string()))
        } else {
            let local_path = resolve_local_or_reject_scheme(uri)?;
            Self::open_local(local_path)
        }
    }

    /// Best-effort redacted URI label for diagnostics and error messages.
    pub(crate) fn redacted_uri(&self) -> String {
        match self {
            Self::LocalFile { .. } => "local-file".to_string(),
            Self::RemoteHttp { url, .. } => redact_http_url(url),
            Self::RemoteS3 { bucket, key, .. } => format!("s3://{bucket}/{key}"),
            Self::RemoteGcs { bucket, key, .. } => format!("gs://{bucket}/{key}"),
            Self::RemoteAzure { target, .. } => {
                format!("az://{}/{}/{}", target.account, target.container, target.blob)
            }
        }
    }

    /// Fetch a byte range `[start, end)` (exclusive end) from a remote source.
    pub async fn fetch_range(&self, start: u64, end: u64) -> Result<Bytes, IoError> {
        if start >= end {
            return Ok(Bytes::new());
        }
        if let Self::LocalFile { file, initial_len } = self {
            return Ok(fetch_local_range(file, *initial_len, start, end, None, false)?.bytes);
        }
        Ok(self.fetch_range_with_meta(start, end, None).await?.bytes)
    }

    /// Fetch a byte range `[start, end)` (exclusive end), optionally sending `If-Match` and
    /// verifying that the response's `ETag` / `Last-Modified` match `validator` so a single read
    /// can never mix bytes from two versions of a replaced remote file.
    pub async fn fetch_range_with_meta(
        &self,
        start: u64,
        end: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        if start >= end {
            return Ok(RangeResponse {
                bytes: Bytes::new(),
                etag: None,
                last_modified: None,
                total_size: None,
            });
        }
        match self {
            Self::LocalFile { file, initial_len } => {
                fetch_local_range(file, *initial_len, start, end, validator, true)
            }
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes={start}-{}", end.saturating_sub(1));
                let expected_len = end.saturating_sub(start).min(64 * 1024 * 1024) as usize;
                crate::s3::fetch_s3_range_with_meta(
                    &crate::s3::S3RequestContext {
                        client,
                        cfg: s3_cfg,
                        dynamic_creds: Some(dynamic_creds),
                        limiter: Some(limiter),
                        metrics: Some(metrics),
                    },
                    bucket,
                    key,
                    &range_hdr,
                    expected_len,
                    validator,
                )
                .await
            }
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes={start}-{}", end.saturating_sub(1));
                let strong_etag = validator
                    .and_then(|v| v.etag.as_deref())
                    .filter(|e| !e.trim_start().starts_with("W/"));
                let redacted = redact_http_url(url);
                crate::retry::execute_get_with_retry(
                    || {
                        let mut req = client.get(url).header("Range", &range_hdr);
                        if let Some(etag) = strong_etag {
                            req = req.header("If-Match", etag);
                        }
                        Ok((req, redacted.clone()))
                    },
                    crate::retry::FetchSpec {
                        range: Some((start, end)),
                        max_bytes: None,
                        validator,
                        max_retries: *max_retries,
                    },
                    limiter,
                    metrics,
                )
                .await
            }
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::fetch_gcs_range_with_meta(
                    &crate::cloud::GcsRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    bucket,
                    key,
                    start,
                    end,
                    validator,
                )
                .await
            }
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::fetch_azure_range_with_meta(
                    &crate::cloud::AzureRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    target,
                    start,
                    end,
                    validator,
                )
                .await
            }
        }
    }

    /// Fetch up to the last `suffix_bytes` of this source in a single round-trip and return
    /// a [`RangeResponse`] (preserving `etag`, `last_modified`, and `total_size`) when the
    /// backend supports suffix ranges and returns the total object size.
    pub async fn fetch_suffix_with_meta(
        &self,
        suffix_bytes: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        if suffix_bytes == 0 || suffix_bytes > 64 * 1024 * 1024 {
            return Ok(None);
        }
        match self {
            Self::LocalFile { file, .. } => {
                let meta_before = file.metadata()?;
                let id_before = LocalFileIdentity::from_metadata(&meta_before);
                let total = id_before.len();
                let n = suffix_bytes.min(total);
                let start = total - n;
                let len = usize::try_from(n).map_err(|_| {
                    IoError::Fs(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "suffix length exceeds addressable memory",
                    ))
                })?;
                let mut buf = vec![0u8; len];
                let got = pread_up_to(file, &mut buf, start)?;
                buf.truncate(got);
                let meta_after = file.metadata()?;
                let id_after = LocalFileIdentity::from_metadata(&meta_after);
                if id_after != id_before {
                    return Err(IoError::SourceChanged {
                        url: "local-file".to_string(),
                    });
                }
                Ok(Some(RangeResponse {
                    bytes: Bytes::from(buf),
                    etag: Some(id_after.to_etag()),
                    last_modified: None,
                    total_size: Some(total),
                }))
            }
            Self::RemoteHttp {
                url,
                client,
                max_retries,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes=-{suffix_bytes}");
                let redacted = redact_http_url(url);
                let res = crate::retry::execute_get_with_shape_and_retry(
                    || Ok((client.get(url).header("Range", &range_hdr), redacted.clone())),
                    crate::retry::FetchSpec {
                        range: None,
                        max_bytes: Some(suffix_bytes as usize),
                        validator: None,
                        max_retries: *max_retries,
                    },
                    Some(crate::range_classify::ReadShape::Suffix),
                    limiter,
                    metrics,
                )
                .await;
                match res {
                    Ok(mut rr) => {
                        if rr.total_size.is_none() {
                            return Ok(None);
                        }
                        if rr.bytes.len() as u64 > suffix_bytes {
                            rr.bytes = rr
                                .bytes
                                .slice((rr.bytes.len() - suffix_bytes as usize)..);
                        }
                        Ok(Some(rr))
                    }
                    Err(IoError::HttpStatus { status: 416, .. })
                    | Err(IoError::RangeNotSupported { .. })
                    | Err(IoError::ResponseTooLarge { .. }) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => {
                let range_hdr = format!("bytes=-{suffix_bytes}");
                let res = crate::s3::fetch_s3_suffix_with_meta(
                    &crate::s3::S3RequestContext {
                        client,
                        cfg: s3_cfg,
                        dynamic_creds: Some(dynamic_creds),
                        limiter: Some(limiter),
                        metrics: Some(metrics),
                    },
                    bucket,
                    key,
                    &range_hdr,
                    suffix_bytes as usize,
                )
                .await;
                match res {
                    Ok(mut rr) => {
                        if rr.total_size.is_none() {
                            return Ok(None);
                        }
                        if rr.bytes.len() as u64 > suffix_bytes {
                            rr.bytes = rr
                                .bytes
                                .slice((rr.bytes.len() - suffix_bytes as usize)..);
                        }
                        Ok(Some(rr))
                    }
                    Err(IoError::HttpStatus { status: 416, .. })
                    | Err(IoError::RangeNotSupported { .. })
                    | Err(IoError::ResponseTooLarge { .. }) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                let res = crate::cloud::fetch_gcs_suffix_with_meta(
                    &crate::cloud::GcsRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    bucket,
                    key,
                    suffix_bytes,
                )
                .await;
                match res {
                    Ok(rr) if rr.total_size.is_some() => Ok(Some(rr)),
                    Ok(_)
                    | Err(IoError::HttpStatus { status: 416, .. })
                    | Err(IoError::RangeNotSupported { .. })
                    | Err(IoError::ResponseTooLarge { .. }) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                let res = crate::cloud::fetch_azure_suffix_with_meta_with_cache(
                    client,
                    target,
                    cfg,
                    token_cache,
                    suffix_bytes,
                    metrics,
                    limiter,
                )
                .await;
                match res {
                    Ok(rr) if rr.total_size.is_some() => Ok(Some(rr)),
                    Ok(_)
                    | Err(IoError::HttpStatus { status: 416, .. })
                    | Err(IoError::RangeNotSupported { .. })
                    | Err(IoError::ResponseTooLarge { .. }) => Ok(None),
                    Err(e) => Err(e),
                }
            }
        }
    }

    /// Fetch the last `suffix_bytes` of this source AND its total byte size in a single round-trip
    /// using HTTP `Range: bytes=-{suffix_bytes}` + `Content-Range` (supported by HTTP(S) and S3).
    ///
    /// Returns `Ok(None)` when the backend does not support suffix ranges, the origin rejects
    /// suffix ranges (`416` / `RangeNotSupported`), or `Content-Range` omits the total size, so
    /// callers can transparently fall back to `size()` + `fetch_range()`.
    pub async fn fetch_suffix_with_size(
        &self,
        suffix_bytes: u64,
    ) -> Result<Option<(Bytes, u64)>, IoError> {
        Ok(self
            .fetch_suffix_with_meta(suffix_bytes)
            .await?
            .and_then(|rr| rr.total_size.map(|tot| (rr.bytes, tot))))
    }

    /// Return the total byte length of this source (`Ok(None)` on `404`), using a 1-byte
    /// `Range: bytes=0-0` GET on S3/GCS/Azure/HTTP when total size is needed.
    pub async fn fetch_size(&self) -> Result<Option<u64>, IoError> {
        match self {
            Self::LocalFile { file, .. } => Ok(Some(file.metadata()?.len())),
            Self::RemoteHttp { .. } => {
                let res = self.fetch_range_with_meta(0, 1, None).await;
                match res {
                    Ok(rr) => Ok(rr.total_size),
                    Err(IoError::HttpStatus { status: 404, .. }) => Ok(None),
                    Err(IoError::HttpStatus { status: 416, .. }) => Ok(Some(0)),
                    Err(e) => Err(e),
                }
            }
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => {
                let res = crate::s3::fetch_s3_suffix_with_size(
                    &crate::s3::S3RequestContext {
                        client,
                        cfg: s3_cfg,
                        dynamic_creds: Some(dynamic_creds),
                        limiter: Some(limiter),
                        metrics: Some(metrics),
                    },
                    bucket,
                    key,
                    "bytes=0-0",
                    1,
                )
                .await;
                match res {
                    Ok((_, tot)) => Ok(tot),
                    Err(IoError::HttpStatus { status: 404, .. }) => Ok(None),
                    Err(IoError::HttpStatus { status: 416, .. }) => Ok(Some(0)),
                    Err(e) => Err(e),
                }
            }
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => crate::cloud::fetch_gcs_size(
                &crate::cloud::GcsRequestContext {
                    client,
                    cfg,
                    token_cache,
                    metrics,
                    limiter,
                },
                bucket,
                key,
            )
            .await,
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::fetch_azure_size_with_cache(
                    client,
                    target,
                    cfg,
                    token_cache,
                    metrics,
                    limiter,
                )
                .await
            }
        }
    }

    /// Revalidate a cached remote HTTP or cloud (S3, GCS, Azure) source using `If-None-Match` /
    /// `If-Modified-Since` on a 1-byte `Range: bytes=0-0` GET (avoiding `HEAD`, which some origins
    /// forbid).
    /// Returns `Ok(true)` if unchanged, `Ok(false)` if modified and must be re-opened, or `Err`
    /// if the origin reports an error (e.g. `404` when deleted).
    pub async fn revalidate_remote(&self, validator: &RemoteValidator) -> Result<bool, IoError> {
        match self {
            Self::LocalFile { .. } => Ok(false),
            Self::RemoteHttp {
                url,
                client,
                metrics,
                limiter,
                max_retries,
            } => {
                let redacted = redact_http_url(url);
                crate::retry::execute_revalidate_with_retry(
                    || {
                        let mut req = client.get(url).header("Range", "bytes=0-0");
                        if let Some(ref etag) = validator.etag {
                            req = req.header("If-None-Match", etag);
                        } else if let Some(ref lm) = validator.last_modified {
                            req = req.header("If-Modified-Since", lm);
                        }
                        Ok((req, redacted.clone()))
                    },
                    validator,
                    *max_retries,
                    limiter,
                    metrics,
                )
                .await
            }
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => {
                crate::s3::revalidate_s3_object(
                    &crate::s3::S3RequestContext {
                        client,
                        cfg: s3_cfg,
                        dynamic_creds: Some(dynamic_creds),
                        limiter: Some(limiter),
                        metrics: Some(metrics),
                    },
                    bucket,
                    key,
                    validator,
                )
                .await
            }
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::revalidate_gcs_object(
                    &crate::cloud::GcsRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    bucket,
                    key,
                    validator,
                )
                .await
            }
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::revalidate_azure_object(
                    &crate::cloud::AzureRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    target,
                    validator,
                )
                .await
            }
        }
    }

    /// Fetch a whole cloud object up to `max_bytes` while preserving response `ETag` /
    /// `Last-Modified` validators (used by `CogStore::fetch_uri_bytes_conditional`).
    pub(crate) async fn fetch_object_capped_with_meta(
        &self,
        max_bytes: usize,
    ) -> Result<RangeResponse, IoError> {
        match self {
            Self::RemoteS3 {
                bucket,
                key,
                client,
                s3_cfg,
                dynamic_creds,
                metrics,
                limiter,
            } => {
                crate::s3::fetch_s3_object_capped_with_meta(
                    &crate::s3::S3RequestContext {
                        client,
                        cfg: s3_cfg,
                        dynamic_creds: Some(dynamic_creds),
                        limiter: Some(limiter),
                        metrics: Some(metrics),
                    },
                    bucket,
                    key,
                    None,
                    max_bytes,
                )
                .await
            }
            Self::RemoteGcs {
                bucket,
                key,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::fetch_gcs_object_capped_with_meta(
                    &crate::cloud::GcsRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    bucket,
                    key,
                    max_bytes,
                )
                .await
            }
            Self::RemoteAzure {
                target,
                client,
                cfg,
                token_cache,
                metrics,
                limiter,
            } => {
                crate::cloud::fetch_azure_object_capped_with_meta(
                    &crate::cloud::AzureRequestContext {
                        client,
                        cfg,
                        token_cache,
                        metrics,
                        limiter,
                    },
                    target,
                    max_bytes,
                )
                .await
            }
            _ => Err(IoError::Unsupported(
                "fetch_object_capped_with_meta is only supported for cloud sources".into(),
            )),
        }
    }

    /// Whether this source reads from a local file via positioned `pread` / `seek_read`.
    #[inline(always)]
    pub fn is_local(&self) -> bool {
        matches!(self, Self::LocalFile { .. })
    }

    /// Read exactly `len` bytes at `offset` from a local file via `pread` (`seek_read` on
    /// Windows). Returns `Ok(None)` for remote sources and `Err(IoError::Tiff(NeedMoreBytes))`
    /// if the file was truncated before `offset + len` (never raising `SIGBUS`).
    pub fn read_local_exact(&self, offset: u64, len: u32) -> Result<Option<Vec<u8>>, IoError> {
        match self {
            Self::LocalFile { file, .. } => {
                let mut buf = vec![0u8; len as usize];
                let got = pread_up_to(file, &mut buf, offset)?;
                if got < len as usize {
                    return Err(IoError::Tiff(cogzilla_tiff::TiffError::NeedMoreBytes {
                        required: offset.saturating_add(len as u64),
                        available: offset.saturating_add(got as u64),
                    }));
                }
                Ok(Some(buf))
            }
            Self::RemoteS3 { .. }
            | Self::RemoteHttp { .. }
            | Self::RemoteGcs { .. }
            | Self::RemoteAzure { .. } => Ok(None),
        }
    }

    /// Read up to `max_len` bytes starting at `offset` from a local file via `pread`.
    /// Returns `Ok(None)` for remote sources and an empty `Vec` if `offset` is at or past EOF.
    pub fn read_local_up_to(&self, offset: u64, max_len: u64) -> Result<Option<Vec<u8>>, IoError> {
        match self {
            Self::LocalFile { file, .. } => {
                let total = file.metadata()?.len();
                if offset >= total || max_len == 0 {
                    return Ok(Some(Vec::new()));
                }
                let to_read = max_len.min(total - offset);
                let len = usize::try_from(to_read).map_err(|_| {
                    IoError::Fs(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "local read length exceeds addressable memory",
                    ))
                })?;
                let mut buf = vec![0u8; len];
                let got = pread_up_to(file, &mut buf, offset)?;
                buf.truncate(got);
                Ok(Some(buf))
            }
            Self::RemoteS3 { .. }
            | Self::RemoteHttp { .. }
            | Self::RemoteGcs { .. }
            | Self::RemoteAzure { .. } => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{redact_http_url, validate_content_range_headers};

    #[test]
    fn redact_http_url_strips_credentials_query_and_fragment() {
        assert_eq!(
            redact_http_url("https://user:secret@example.com/a/b.tif?X-Amz-Signature=deadbeef#frag"),
            "https://example.com/a/b.tif"
        );
        assert_eq!(
            redact_http_url("https://example.com/cog.tif?sig=123"),
            "https://example.com/cog.tif"
        );
        assert_eq!(
            redact_http_url("https://example.com/cog.tif"),
            "https://example.com/cog.tif"
        );
    }

    #[test]
    fn content_range_validation_rejects_mismatched_start_and_multipart() {
        assert!(validate_content_range_headers(None, Some("bytes 4096-8191/65536"), 4096));
        assert!(validate_content_range_headers(Some("image/tiff"), Some("BYTES 0-1023/*"), 0));
        assert!(validate_content_range_headers(Some("image/tiff"), None, 4096));
        assert!(!validate_content_range_headers(None, Some("bytes 0-4095/65536"), 4096));
        assert!(!validate_content_range_headers(None, Some("items 4096-8191/65536"), 4096));
        assert!(!validate_content_range_headers(
            Some("multipart/byteranges; boundary=abc"),
            None,
            4096
        ));
    }

    #[test]
    fn io_error_is_fatal_identifies_forbidden_through_shared_wrappers() {
        use super::IoError;
        use std::sync::Arc;

        let direct = IoError::Forbidden("https://evil.example/a.tif".into());
        assert!(direct.is_fatal());
        let wrapped = IoError::Shared(Arc::new(IoError::Shared(Arc::new(direct))));
        assert!(wrapped.is_fatal());

        assert!(!IoError::HttpStatus {
            status: 404,
            url: "https://ok.example/missing.tif".into(),
        }
        .is_fatal());
        assert!(!IoError::InvalidUri("ftp://example/a.tif".into()).is_fatal());
        assert!(!IoError::Fs(std::io::Error::new(std::io::ErrorKind::NotFound, "nope")).is_fatal());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn fetch_suffix_with_size_handles_206_200_416_and_404() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap();
                let resp = match path {
                    "/partial" => {
                        assert!(req.to_ascii_lowercase().contains("range: bytes=-4"));
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 6-9/10\r\nContent-Length: 4\r\n\r\n6789"
                    }
                    "/full200" => "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nABCD",
                    "/unsatisfiable" => {
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */10\r\nContent-Length: 0\r\n\r\n"
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
                };
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let store = crate::CogStore::new(1024 * 1024);
        let (b206, sz206) = store
            .fetch_uri_suffix_with_size(&format!("http://{addr}/partial"), 4)
            .await
            .unwrap()
            .expect("206 suffix should return (bytes, total_size)");
        assert_eq!(&b206[..], b"6789");
        assert_eq!(sz206, 10);

        let (b200, sz200) = store
            .fetch_uri_suffix_with_size(&format!("http://{addr}/full200"), 4)
            .await
            .unwrap()
            .expect("200 within cap should return (bytes, total_size)");
        assert_eq!(&b200[..], b"ABCD");
        assert_eq!(sz200, 4);

        let r416 = store
            .fetch_uri_suffix_with_size(&format!("http://{addr}/unsatisfiable"), 4)
            .await
            .unwrap();
        assert!(r416.is_none(), "416 should signal transparent fallback");

        let r404 = store
            .fetch_uri_suffix_with_size(&format!("http://{addr}/missing"), 4)
            .await;
        assert!(matches!(
            r404,
            Err(super::IoError::HttpStatus { status: 404, .. })
        ));

        server.await.unwrap();
    }

    #[test]
    fn coalesce_ranges_handles_boundaries_overlaps_and_saturation() {
        use super::{TileByteReq, coalesce_ranges};

        assert!(coalesce_ranges(Vec::new(), 64, 1024).is_empty());

        // Unsorted input merges at exact gap_threshold and splits at gap_threshold + 1.
        let reqs = vec![
            TileByteReq { slot: 2, offset: 401, len: 50 }, // gap 101 > 100 -> splits
            TileByteReq { slot: 0, offset: 100, len: 50 }, // [100, 150)
            TileByteReq { slot: 1, offset: 250, len: 50 }, // gap 100 == 100 -> merges [100, 300)
        ];
        let spans = coalesce_ranges(reqs, 100, 500);
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (100, 300));
        assert_eq!(spans[0].items.iter().map(|i| i.slot).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!((spans[1].start, spans[1].end), (401, 451));
        assert_eq!(spans[1].items.iter().map(|i| i.slot).collect::<Vec<_>>(), vec![2]);

        // max_span_bytes boundary: exact limit merges, +1 splits.
        let exact = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 100 },
                TileByteReq { slot: 1, offset: 150, len: 50 }, // total span = 200
            ],
            100,
            200,
        );
        assert_eq!(exact.len(), 1);
        assert_eq!((exact[0].start, exact[0].end), (0, 200));

        let over = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 100 },
                TileByteReq { slot: 1, offset: 150, len: 51 }, // total span = 201 > 200
            ],
            100,
            200,
        );
        assert_eq!(over.len(), 2);

        // Fully contained range merges even when parent span exceeds max_span_bytes.
        let contained = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 1000 },
                TileByteReq { slot: 1, offset: 200, len: 100 },
            ],
            0,
            500,
        );
        assert_eq!(contained.len(), 1);
        assert_eq!((contained[0].start, contained[0].end), (0, 1000));
        assert_eq!(contained[0].items.len(), 2);

        // Saturating arithmetic near u64::MAX must not panic.
        let near_max = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: u64::MAX - 10, len: 100 },
                TileByteReq { slot: 1, offset: u64::MAX - 5, len: 20 },
            ],
            64,
            1024,
        );
        assert_eq!(near_max.len(), 1);
        assert_eq!(near_max[0].end, u64::MAX);
    }

    #[test]
    fn resolve_local_or_reject_scheme_validates_file_and_unknown_schemes() {
        use super::{IoError, resolve_local_or_reject_scheme};

        assert_eq!(resolve_local_or_reject_scheme("/data/a.tif").unwrap(), "/data/a.tif");
        assert_eq!(resolve_local_or_reject_scheme("relative/a.tif").unwrap(), "relative/a.tif");
        assert_eq!(resolve_local_or_reject_scheme("file:///data/a.tif").unwrap(), "/data/a.tif");
        assert_eq!(
            resolve_local_or_reject_scheme("file://localhost/data/a.tif").unwrap(),
            "/data/a.tif"
        );
        assert_eq!(resolve_local_or_reject_scheme("file://localhost").unwrap(), "/");

        // Non-local file:// host is rejected.
        assert!(matches!(
            resolve_local_or_reject_scheme("file://other-host/share/a.tif"),
            Err(IoError::InvalidUri(_))
        ));
        // Unsupported RFC 3986 schemes are rejected.
        for uri in ["ftp://example.com/a.tif", "custom+v1-2.3://host/a.tif", "s3://bucket/a.tif"] {
            assert!(
                matches!(resolve_local_or_reject_scheme(uri), Err(IoError::InvalidUri(_))),
                "expected InvalidUri for {uri}"
            );
        }
        // Paths containing `://` after non-scheme characters are treated as local paths.
        assert_eq!(
            resolve_local_or_reject_scheme("/tmp/dir://weird.tif").unwrap(),
            "/tmp/dir://weird.tif"
        );
        assert_eq!(
            resolve_local_or_reject_scheme("123://not-a-scheme").unwrap(),
            "123://not-a-scheme"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn local_source_pread_exact_and_up_to_handle_eof_and_truncation() {
        use super::{CogSource, IoError};
        use cogzilla_tiff::TiffError;

        let path = std::env::temp_dir().join(format!(
            "cogzilla_backend_pread_{}.bin",
            std::process::id()
        ));
        let data = b"0123456789ABCDEF";
        std::fs::write(&path, data).unwrap();

        let src = CogSource::open_local(&path).unwrap();
        assert!(src.is_local());
        assert_eq!(src.read_local_exact(0, 4).unwrap().unwrap(), b"0123");
        assert_eq!(src.read_local_exact(12, 4).unwrap().unwrap(), b"CDEF");

        // Past EOF returns NeedMoreBytes with exact required/available counts.
        let err = src.read_local_exact(12, 8).unwrap_err();
        assert!(matches!(
            err,
            IoError::Tiff(TiffError::NeedMoreBytes {
                required: 20,
                available: 16
            })
        ));

        // read_local_up_to clamps to EOF and returns empty at/past EOF or zero max_len.
        assert_eq!(src.read_local_up_to(12, 100).unwrap().unwrap(), b"CDEF");
        assert!(src.read_local_up_to(16, 10).unwrap().unwrap().is_empty());
        assert!(src.read_local_up_to(100, 10).unwrap().unwrap().is_empty());
        assert!(src.read_local_up_to(0, 0).unwrap().unwrap().is_empty());

        let _ = std::fs::remove_file(&path);
        assert!(matches!(
            CogSource::open_local(&path),
            Err(IoError::Fs(e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
    }
}
