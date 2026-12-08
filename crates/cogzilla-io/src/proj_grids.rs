//! Range reads of PROJ GeoTIFF grids from a single trusted origin (#789).
//!
//! [`ProjGridStore`] wraps a dedicated [`CogStore`] whose allowlist is exactly the grid base
//! URL, so it never shares `COGZILLA_ALLOWED_URL_PREFIXES` with user datasets and refuses
//! redirects that leave the base. Only bare grid file names are accepted.

use crate::allowlist::UrlAllowlist;
use crate::byte_store::ByteStore;
use crate::error::IoError;
use crate::store::CogStore;
use bytes::Bytes;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The PROJ project's public grid CDN.
pub const PROJ_CDN_BASE: &str = "https://cdn.proj.org/";

/// Range-reading client for grid files under one trusted base URL.
#[derive(Clone)]
pub struct ProjGridStore {
    base: Arc<str>,
    store: CogStore,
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
    pub fn cdn() -> Self {
        Self::with_base(PROJ_CDN_BASE).unwrap_or_else(|_| unreachable!("constant base is valid"))
    }

    /// Store for an explicitly configured base (`https://`, or `http://` for local mirrors and
    /// mock servers). The base must end in `/` and carry no query or fragment.
    pub fn with_base(base: &str) -> Result<Self, IoError> {
        let ok_scheme = base.starts_with("https://") || base.starts_with("http://");
        let host_len = base.split_once("://").map_or(0, |(_, rest)| rest.split('/').next().map_or(0, str::len));
        if !ok_scheme || !base.ends_with('/') || base.contains(['?', '#', '@']) || host_len == 0 {
            return Err(IoError::InvalidUri(format!("invalid PROJ grid base URL '{base}'")));
        }
        let store = CogStore::builder()
            .cache_mb(0)
            .raw_cache_mb(0)
            .range_coalescing(false)
            .allowlist(UrlAllowlist::new(vec![base.to_string()], false))
            .build();
        Ok(Self { base: base.into(), store, requests: Arc::default() })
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
            && file.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if !bare {
            return Err(IoError::InvalidUri(format!("invalid PROJ grid name '{file}'")));
        }
        Ok(format!("{}{file}", self.base))
    }

    /// Fetch `[offset, offset + len)` of grid `file`; the reply may be shorter at end of file.
    pub async fn get_range(&self, file: &str, offset: u64, len: u64) -> Result<Bytes, IoError> {
        let url = self.url_for(file)?;
        self.requests.fetch_add(1, Ordering::Relaxed);
        Ok(self.store.get_range(&url, offset, len).await?.bytes)
    }
}

#[cfg(test)]
mod tests;
