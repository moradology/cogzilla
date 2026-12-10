//! Range reads of PROJ GeoTIFF grids from a single trusted origin (#789).
//!
//! [`ProjGridStore`] owns its HTTP client: it never shares the dataset allowlist
//! or the dataset client's default headers (`GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`,
//! `GDAL_HTTP_HEADERS`, `GDAL_HTTP_HEADER_FILE`), so dataset credentials never reach the grid
//! origin. Redirects that leave the base are refused, and only bare grid file names are
//! accepted. Each reply carries the file's validator so callers can pin one generation.

use crate::error::IoError;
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
        self.requests.fetch_add(1, Ordering::Relaxed);
        let mut resp = self
            .client
            .get(&url)
            .header(
                reqwest::header::RANGE,
                format!("bytes={offset}-{}", offset + len - 1),
            )
            .send()
            .await?;
        let status = resp.status().as_u16();
        // A full `200` reply is only usable from the start of the file.
        let skip = match status {
            206 => 0,
            200 => offset,
            416 => {
                return Ok(GridRange {
                    bytes: Bytes::new(),
                    validator: None,
                });
            }
            _ => return Err(IoError::HttpStatus { status, url }),
        };
        let header = |name: reqwest::header::HeaderName| {
            resp.headers()
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        };
        let validator =
            header(reqwest::header::ETAG).or_else(|| header(reqwest::header::LAST_MODIFIED));
        // Read no more than the range (plus any skipped prefix of a `200`).
        let want = usize::try_from(skip.saturating_add(len))
            .map_err(|_| IoError::InvalidUri(url.clone()))?;
        let mut buf = BytesMut::new();
        while buf.len() < want {
            match resp.chunk().await? {
                Some(c) => buf.extend_from_slice(&c[..c.len().min(want - buf.len())]),
                None => break,
            }
        }
        let bytes = buf.freeze();
        let start = usize::try_from(skip).unwrap_or(usize::MAX).min(bytes.len());
        Ok(GridRange {
            bytes: bytes.slice(start..),
            validator,
        })
    }
}

#[cfg(test)]
mod tests;
