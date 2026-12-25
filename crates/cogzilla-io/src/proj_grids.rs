//! Range reads of PROJ GeoTIFF grids from a single trusted origin (#789).
//!
//! [`ProjGridStore`] owns its HTTP client: it never shares the dataset allowlist
//! or the dataset client's default headers (`GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`,
//! `GDAL_HTTP_HEADERS`, `GDAL_HTTP_HEADER_FILE`), so dataset credentials never reach the grid
//! origin. Redirects that leave the base are refused, and only bare grid file names are
//! accepted. Each reply carries the file's validator so callers can pin one generation.

use crate::error::IoError;
use crate::range_classify::{ReadShape, ResponseHead, ValidatorHeaders};
use crate::retry::{RangeCoverage, buffered_body_len};
use bytes::{Bytes, BytesMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The PROJ project's public grid CDN.
pub const PROJ_CDN_BASE: &str = "https://cdn.proj.org/";

/// Redirect hops followed inside the base.
const MAX_REDIRECTS: usize = 5;

/// One range reply.
#[derive(Debug, Clone)]
pub struct GridRange {
    /// The bytes, at most the requested length (shorter at end of file).
    pub bytes: Bytes,
    /// `ETag`, else `Last-Modified`, identifying the file generation that served the range.
    pub validator: Option<String>,
}

/// Range-reading client for grid files under one trusted base URL.
#[derive(Clone)]
pub struct ProjGridStore {
    base: Arc<str>,
    client: reqwest::Client,
    requests: Arc<AtomicU64>,
}

impl std::fmt::Debug for ProjGridStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjGridStore")
            .field("base", &self.base)
            .field("requests", &self.request_count())
            .finish()
    }
}

impl ProjGridStore {
    /// Store for [`PROJ_CDN_BASE`].
    pub fn cdn() -> Result<Self, IoError> {
        Self::with_base(PROJ_CDN_BASE)
    }

    /// Store for an explicitly configured base (`https://`, or `http://` for local mirrors and
    /// mock servers). The base must end in `/` and carry no query, fragment, or userinfo.
    pub fn with_base(base: &str) -> Result<Self, IoError> {
        let ok_scheme = base.starts_with("https://") || base.starts_with("http://");
        let host_len = base
            .split_once("://")
            .map_or(0, |(_, rest)| rest.split('/').next().map_or(0, str::len));
        if !ok_scheme || !base.ends_with('/') || base.contains(['?', '#', '@']) || host_len == 0 {
            return Err(IoError::InvalidUri(format!(
                "invalid PROJ grid base URL '{base}'"
            )));
        }
        let trusted = base.to_string();
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_REDIRECTS {
                attempt.error("too many PROJ grid redirects")
            } else if attempt.url().as_str().starts_with(&trusted) {
                attempt.follow()
            } else {
                attempt.error("PROJ grid redirect leaves the trusted base URL")
            }
        });
        let builder = reqwest::Client::builder()
            .redirect(policy)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .user_agent(concat!(
                "cogzilla/",
                env!("CARGO_PKG_VERSION"),
                " (proj-grids)"
            ));
        let certs = crate::store::builder::load_custom_ca_certs_from_env();
        let client = crate::store::builder::apply_custom_ca_certs(builder, &certs).build()?;
        Ok(Self {
            base: base.into(),
            client,
            requests: Arc::default(),
        })
    }

    /// The trusted base URL.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// Range requests issued so far.
    pub fn request_count(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    /// URL of grid `file`, which must be a bare name (`[A-Za-z0-9._-]`, not starting with `.`).
    pub fn url_for(&self, file: &str) -> Result<String, IoError> {
        let bare = !file.is_empty()
            && !file.starts_with('.')
            && file
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if !bare {
            return Err(IoError::InvalidUri(format!(
                "invalid PROJ grid name '{file}'"
            )));
        }
        Ok(format!("{}{file}", self.base))
    }

    /// Fetch `[offset, offset + len)` of grid `file`; the reply may be shorter at end of file.
    pub async fn get_range(&self, file: &str, offset: u64, len: u64) -> Result<GridRange, IoError> {
        let url = self.url_for(file)?;
        if len == 0 {
            return Ok(GridRange {
                bytes: Bytes::new(),
                validator: None,
            });
        }
        let end_inclusive = offset
            .checked_add(len)
            .ok_or_else(|| IoError::InvalidUri(format!("byte range overflow for {url}")))?
            - 1;
        let want = usize::try_from(len)
            .map_err(|_| IoError::InvalidUri(format!("byte range too large for {url}")))?;
        self.requests.fetch_add(1, Ordering::Relaxed);
        let mut resp = self
            .client
            .get(&url)
            .header(
                reqwest::header::RANGE,
                format!("bytes={offset}-{end_inclusive}"),
            )
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .send()
            .await?;
        let status = resp.status().as_u16();
        let header = |name: reqwest::header::HeaderName| {
            resp.headers()
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        };
        let strict_header = |name: reqwest::header::HeaderName| -> Result<Option<String>, IoError> {
            let mut vals = resp.headers().get_all(name).iter();
            let Some(first) = vals.next() else {
                return Ok(None);
            };
            if vals.next().is_some() {
                return Err(IoError::RangeNotSupported { url: url.clone() });
            }
            first
                .to_str()
                .map(|s| Some(s.to_string()))
                .map_err(|_| IoError::RangeNotSupported { url: url.clone() })
        };
        // Exact body length of a `206`; a `200` fallback is only bounded by `want`.
        let mut expected = None;
        match status {
            206 => {
                let content_type = strict_header(reqwest::header::CONTENT_TYPE)?;
                let content_range = strict_header(reqwest::header::CONTENT_RANGE)?;
                if !crate::error::validate_content_range_headers(
                    content_type.as_deref(),
                    content_range.as_deref(),
                    offset,
                ) {
                    return Err(IoError::RangeNotSupported { url });
                }
                let head = ResponseHead {
                    status,
                    content_length: resp.content_length(),
                    content_type: content_type.as_deref(),
                    content_range: content_range.as_deref(),
                    validators: ValidatorHeaders::default(),
                };
                expected = buffered_body_len(
                    &head,
                    ReadShape::From(offset),
                    Some(len),
                    content_range
                        .as_deref()
                        .and_then(crate::error::parse_content_range_total_str),
                    RangeCoverage::Complete,
                    &url,
                )?;
            }
            // A full `200` reply is only usable from the start of the file.
            200 if offset == 0 => {}
            200 => return Err(IoError::RangeNotSupported { url }),
            416 => {
                return Ok(GridRange {
                    bytes: Bytes::new(),
                    validator: None,
                });
            }
            _ => return Err(IoError::HttpStatus { status, url }),
        }
        let validator =
            header(reqwest::header::ETAG).or_else(|| header(reqwest::header::LAST_MODIFIED));
        let mut buf = BytesMut::new();
        // A `206` is read to the end so that an overlong body is caught.
        while expected.is_some() || buf.len() < want {
            let Some(c) = resp.chunk().await? else {
                break;
            };
            match expected {
                Some(n) if (buf.len() + c.len()) as u64 > n => {
                    buf.extend_from_slice(&c);
                    break;
                }
                Some(_) => buf.extend_from_slice(&c),
                None => buf.extend_from_slice(&c[..c.len().min(want - buf.len())]),
            }
        }
        if let Some(n) = expected
            && buf.len() as u64 != n
        {
            return Err(IoError::Transport(format!(
                "206 body length mismatch for {url}: expected {n} bytes, received {}",
                buf.len()
            )));
        }
        Ok(GridRange {
            bytes: buf.freeze(),
            validator,
        })
    }
}

#[cfg(test)]
mod tests;
