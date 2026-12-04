#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Pure async PostgreSQL/pgSTAC database client.
//!
//! `cogzilla-pgstac` owns PostgreSQL connection pooling (`deadpool-postgres` + `tokio-postgres`),
//! `rustls` TLS verification, bounded in-memory TTL caching, mosaic item href validation, and
//! pgSTAC SQL queries. HTTP routing and response shaping live outside this crate.
//!
//! # Architecture
//!
//! Exports the pooled database client and core domain types ([`PgStac`], [`PgStacConfig`],
//! [`TlsVerify`], [`PgStacError`], [`SearchRecord`], [`SearchLimits`], [`SearchOrder`],
//! [`SearchField`], [`MosaicItem`], [`Lookup`], [`LeanMode`], [`SampleGrid`], [`PgStacStats`]):
//! - **Compatibility path** ([`PgStac::register_search`], [`PgStac::compile_search`],
//!   [`PgStac::items_for_geometry`], [`PgStac::items_for_search_geometry`]): runs pgSTAC's
//!   `search_query` and `geojsonsearch` SQL functions directly.
//! - **Lean pixel-coverage path** ([`PgStac::items_for_pixels`],
//!   [`PgStac::items_for_search_pixels`]): lists only the items needed to cover a [`SampleGrid`]
//!   with plain indexed queries, falling back automatically to the reference path for any search
//!   shape it cannot plan directly.
//! - Read-only queries require only read access to the `pgstac` schema and install nothing in the
//!   database ([`PgStac::register_search`] additionally writes to `pgstac.searches`;
//!   [`PgStac::compile_search`] evaluates read-only inside a transaction with
//!   `pgstac.readonly = true`).
//!
//! # Offline vs. Live Database Usage
//!
//! The following entry points work **without a live PostgreSQL database**:
//! - Parsing and validating connection strings, libpq environment variables, TLS modes
//!   (`sslmode`, `sslrootcert`, [`TlsVerify`]), pool size, cache TTL/capacity, and [`LeanMode`]
//!   via [`PgStacConfig::from_connection_string`], [`PgStacConfig::from_env`], and
//!   [`PgStacConfig::from_lookup`].
//! - Constructing a lazy [`PgStac`] pool via [`PgStac::new`] (no TCP or TLS connection is opened
//!   until the first query), inspecting pool and cache occupancy via [`PgStac::stats`], and
//!   clearing caches via [`PgStac::clear_caches`].
//! - Building query parameters ([`SearchLimits`], [`SearchOrder`], [`SearchField`], [`Lookup`],
//!   [`SampleGrid::for_image`]).
//! - Resolving and validating mosaic item asset hrefs ([`MosaicItem::asset_href`],
//!   [`MosaicItem::check_asset_href_remote_policy`], [`MosaicItem::to_json`]), checking remote
//!   URI schemes ([`is_remote_uri`]), and ordering keys like Postgres `jsonb`
//!   ([`jsonb_key_order`]).
//!
//! Executing queries ([`PgStac::version`], [`PgStac::register_search`],
//! [`PgStac::compile_search`], [`PgStac::get_search`], [`PgStac::list_searches`],
//! [`PgStac::get_collection`], [`PgStac::get_item`], [`PgStac::items_for_geometry`],
//! [`PgStac::items_for_pixels`], and their `*_cached` / `items_for_search_*` variants) requires a
//! live PostgreSQL instance with the `pgstac` schema.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Parse PostgreSQL/pgSTAC connection strings, TLS, & pool config | [`PgStacConfig`], [`PgStacConfig::from_connection_string`], [`PgStacConfig::from_env`], [`PgStacConfig::from_lookup`], [`TlsVerify`], [`LeanMode`] |
//! | Construct a lazy pool, check version, & inspect/clear TTL caches | [`PgStac`], [`PgStac::new`], [`PgStac::version`], [`PgStac::stats`], [`PgStac::clear_caches`], [`PgStacStats`] |
//! | Register, compile, look up, and list pgSTAC searches | [`PgStac::register_search`], [`PgStac::compile_search`], [`PgStac::get_search`], [`PgStac::list_searches`], [`SearchRecord`], [`SearchOrder`], [`SearchField`] |
//! | Query mosaic items by geometry or lean pixel-coverage grid | [`PgStac::items_for_geometry`], [`PgStac::items_for_search_geometry`], [`PgStac::items_for_pixels`], [`PgStac::items_for_search_pixels`], [`SearchLimits`], [`Lookup`], [`SampleGrid`] |
//! | Fetch individual STAC collections and items | [`PgStac::get_collection`], [`PgStac::get_item`] |
//! | Resolve & validate mosaic asset hrefs and `jsonb` key ordering | [`MosaicItem`], [`MosaicItem::asset_href`], [`MosaicItem::check_asset_href_remote_policy`], [`MosaicItem::to_json`], [`is_remote_uri`], [`jsonb_key_order`] |
//! | Classify PostgreSQL, policy, and configuration errors | [`PgStacError`], [`ErrorKind`] |
//!
//! # Examples
//!
//! Configure a lazy [`PgStac`] pool, query limits, and mosaic item href policy **without a live
//! database**:
//!
//! ```
//! use std::collections::BTreeMap;
//! use cogzilla_pgstac::{
//!     LeanMode, MosaicItem, PgStac, PgStacConfig, SampleGrid, SearchField, SearchLimits,
//!     SearchOrder, is_remote_uri, jsonb_key_order,
//! };
//!
//! // Parse configuration from an explicit lookup without touching process env vars.
//! let mut cfg = PgStacConfig::from_lookup(&|k| match k {
//!     "DATABASE_URL" => Some("postgresql://reader@db.example:5432/postgis?sslmode=verify-full".into()),
//!     "DB_MAX_CONN_SIZE" => Some("8".into()),
//!     "TITILER_PGSTAC_CACHE_TTL" => Some("60".into()),
//!     _ => None,
//! })?
//! .expect("DATABASE_URL is configured");
//! cfg.lean = LeanMode::Auto;
//! assert_eq!(cfg.max_connections, 8);
//! assert_eq!(cfg.cache_ttl_secs, 60);
//!
//! // PgStac::new builds the pool lazily (no network I/O until the first query).
//! let pgstac = PgStac::new(cfg)?;
//! assert_eq!(pgstac.stats().total_cache_entries(), 0);
//!
//! // Build query limits, ordering, and pixel-coverage grid.
//! let limits = SearchLimits::default();
//! assert_eq!(limits.items_limit, 100);
//! let _order = [SearchOrder { field: SearchField::LastUsed, descending: true }];
//! let grid = SampleGrid::for_image(256, 256, true);
//! assert!(grid.is_some());
//!
//! // Validate mosaic item asset hrefs against the remote-item policy.
//! let mut assets = BTreeMap::new();
//! assets.insert("visual".into(), serde_json::json!({ "href": "./TCI.tif" }));
//! assets.insert("local".into(), serde_json::json!({ "href": "file:///etc/passwd" }));
//! let item = MosaicItem {
//!     id: "S2B_example".into(),
//!     collection: Some("sentinel-2-l2a".into()),
//!     bbox: Some([-122.5, 37.5, -122.0, 38.0]),
//!     assets,
//!     self_href: Some("https://stac.example/items/S2B_example.json".into()),
//! };
//! let resolved = item.asset_href("visual").expect("relative href resolves against self_href");
//! assert_eq!(resolved, "https://stac.example/items/TCI.tif");
//! assert!(is_remote_uri(&resolved));
//! item.check_asset_href_remote_policy(&resolved)?;
//!
//! let local_href = item.asset_href("local").expect("local href present");
//! assert!(item.check_asset_href_remote_policy(&local_href).is_err());
//!
//! // Match Postgres jsonb key ordering when hashing search payloads.
//! let mut keys = vec!["visual".into(), "nir".into(), "blue".into()];
//! jsonb_key_order(&mut keys);
//! assert_eq!(keys, ["nir", "blue", "visual"]);
//! # Ok::<(), cogzilla_pgstac::PgStacError>(())
//! ```
//!
//! Register a search and resolve mosaic items against a **live PostgreSQL/pgSTAC database**:
//!
//! ```no_run
//! use cogzilla_pgstac::{Lookup, PgStac, PgStacConfig, SampleGrid, SearchLimits};
//!
//! # async fn run() -> Result<(), cogzilla_pgstac::PgStacError> {
//! let cfg = PgStacConfig::from_connection_string("postgresql://postgres@localhost:5432/postgis")?;
//! let pgstac = PgStac::new(cfg)?;
//!
//! let search = serde_json::json!({ "collections": ["sentinel-2-l2a"] });
//! let record = pgstac.register_search(&search, &serde_json::json!({})).await?;
//!
//! let geom = serde_json::json!({
//!     "type": "Polygon",
//!     "coordinates": [[[-122.5, 37.5], [-122.0, 37.5], [-122.0, 38.0], [-122.5, 38.0], [-122.5, 37.5]]]
//! });
//! let grid = SampleGrid::for_image(256, 256, true);
//! let items = pgstac
//!     .items_for_pixels(
//!         &geom,
//!         &record.hash,
//!         SearchLimits::default(),
//!         &["visual".to_string()],
//!         grid,
//!         Lookup::Configured,
//!     )
//!     .await?;
//! println!("matched {} items", items.len());
//! # Ok(())
//! # }
//! ```

mod config;
mod coverage;
mod lean;
mod tls;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deadpool_postgres::{Manager, ManagerConfig, RecyclingMethod, Runtime};
use parking_lot::Mutex;
use serde_json::Value;
use thiserror::Error;

pub use config::{LeanMode, PgStacConfig};
pub use coverage::SampleGrid;
pub use tls::TlsVerify;

/// Which lookup lists the items of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lookup {
    /// As configured (`COGZILLA_PGSTAC_LEAN`).
    #[default]
    Configured,
    /// The lean lookup, on any pgSTAC version.
    Lean,
    /// pgSTAC's `geojsonsearch`.
    Reference,
}

/// High-level cause classification for [`PgStacError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input (bad connection configuration, invalid SQL filter/queryable).
    InvalidInput,
    /// Requested search, collection, or item does not exist.
    NotFound,
    /// Query falls outside the spatial, temporal, or zoom extent.
    OutOfBounds,
    /// Access refused by read-only mode, local-asset policy, or PostgreSQL authorization.
    Forbidden,
    /// Requested operation or feature is not supported.
    Unsupported,
    /// Request or payload exceeded a configured policy cap or size limit.
    LimitExceeded,
    /// PostgreSQL backend or connection pool failed or is unavailable.
    Upstream,
    /// Database query or operation timed out (e.g. `QUERY_CANCELED`).
    Timeout,
    /// PostgreSQL returned an unexpected or malformed result shape.
    Corrupt,
    /// Local filesystem or generic I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PgStacError {
    #[error("database configuration: {0}")]
    Config(String),
    #[error("database unavailable: {0}")]
    Unavailable(String),
    #[error("database error: {0}")]
    Db(#[from] tokio_postgres::Error),
    #[error("pgSTAC is in read-only mode, so searches cannot be registered")]
    ReadOnly,
    #[error("unexpected pgSTAC result: {0}")]
    Shape(String),
    #[error("remote pgSTAC item forbidden from referencing local href {0:?}")]
    ForbiddenLocalAsset(String),
}

fn classify_sql_state(code: &tokio_postgres::error::SqlState) -> ErrorKind {
    use tokio_postgres::error::SqlState;
    match *code {
        SqlState::QUERY_CANCELED => ErrorKind::Timeout,
        SqlState::INSUFFICIENT_PRIVILEGE
        | SqlState::INVALID_AUTHORIZATION_SPECIFICATION
        | SqlState::INVALID_PASSWORD => ErrorKind::Forbidden,
        _ => match code.code().get(..2) {
            // Class 22: Data Exception, Class 42: Syntax Error or Access Rule Violation
            Some("22" | "42") => ErrorKind::InvalidInput,
            _ => ErrorKind::Upstream,
        },
    }
}

impl PgStacError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Config(_) => ErrorKind::InvalidInput,
            Self::Unavailable(_) => ErrorKind::Upstream,
            Self::Db(e) => match e.as_db_error() {
                Some(db) => classify_sql_state(db.code()),
                None => ErrorKind::Upstream,
            },
            Self::ReadOnly | Self::ForbiddenLocalAsset(_) => ErrorKind::Forbidden,
            Self::Shape(_) => ErrorKind::Corrupt,
        }
    }

    /// The message Postgres itself raised, when the failure came from the server (a bad
    /// filter, an unknown queryable). These describe the request, not the deployment.
    pub fn server_message(&self) -> Option<&str> {
        match self {
            Self::Db(e) => e.as_db_error().map(|d| d.message()),
            _ => None,
        }
    }
}

/// Order object keys the way Postgres `jsonb` does: shorter keys first, then bytewise.
/// A list built from a `jsonb` object's keys has to keep this order to hash the same.
pub fn jsonb_key_order(keys: &mut [String]) {
    keys.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.as_bytes().cmp(b.as_bytes())));
}

/// One row of `pgstac.searches`.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRecord {
    pub hash: String,
    pub search: Value,
    /// pgSTAC's compiled SQL filter. Stored only by some pgSTAC versions.
    pub where_clause: Option<String>,
    /// pgSTAC's compiled `ORDER BY`. Stored only by some pgSTAC versions.
    pub orderby: Option<String>,
    /// UTC timestamp formatted as RFC 3339 with microseconds (e.g. `2026-11-24T05:34:04.949443Z`).
    pub lastused: Option<String>,
    pub usecount: Option<i64>,
    pub metadata: Value,
}

/// Execution limits passed to pgSTAC's `geojsonsearch` and lean lookup paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SearchLimits {
    pub scan_limit: i32,
    pub items_limit: i32,
    pub time_limit_secs: i32,
    pub exitwhenfull: bool,
    pub skipcovered: bool,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            scan_limit: 10_000,
            items_limit: 100,
            time_limit_secs: 5,
            exitwhenfull: true,
            skipcovered: true,
        }
    }
}

/// An item as the mosaic path needs it: who it is and where its assets live.
#[derive(Debug, Clone, PartialEq)]
pub struct MosaicItem {
    pub id: String,
    pub collection: Option<String>,
    pub bbox: Option<[f64; 4]>,
    /// Asset key to the asset object exactly as pgSTAC returned it.
    pub assets: BTreeMap<String, Value>,
    /// The item's `self` link, which its relative asset hrefs are relative to.
    pub self_href: Option<String>,
}

/// Case-insensitive URI scheme classification shared by [`is_remote_uri`], [`href_is_absolute`],
/// [`SelfHrefState`], base resolution, and remote SSRF policy checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UriSchemeClass {
    /// `http://` or `https://` (case-insensitive).
    Http,
    /// Remote object-store scheme (`s3://`, `gs://`, `az://`, `abfs://`, `abfss://`, case-insensitive).
    ObjectStore,
    /// GDAL remote virtual filesystem (`/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`).
    VsiRemote,
    /// `file://` (case-insensitive).
    File,
    /// Any other syntactically valid `<scheme>://` (e.g. `ftp://`).
    Other,
}

impl UriSchemeClass {
    fn is_remote(self) -> bool {
        matches!(self, Self::Http | Self::ObjectStore | Self::VsiRemote)
    }
}

fn is_valid_uri_scheme(scheme: &str) -> bool {
    let mut bytes = scheme.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() < prefix.len() || !s.is_char_boundary(prefix.len()) {
        return None;
    }
    let (head, tail) = s.split_at(prefix.len());
    head.eq_ignore_ascii_case(prefix).then_some(tail)
}

fn classify_uri_scheme(uri: &str) -> Option<UriSchemeClass> {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("/vsicurl/") {
        return (strip_prefix_ignore_ascii_case(rest, "http://").is_some()
            || strip_prefix_ignore_ascii_case(rest, "https://").is_some())
        .then_some(UriSchemeClass::VsiRemote);
    }
    if trimmed.starts_with("/vsis3/")
        || trimmed.starts_with("/vsigs/")
        || trimmed.starts_with("/vsiaz/")
    {
        return Some(UriSchemeClass::VsiRemote);
    }
    let scheme_end = trimmed.find("://")?;
    let scheme = &trimmed[..scheme_end];
    if !is_valid_uri_scheme(scheme) {
        return None;
    }
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        Some(UriSchemeClass::Http)
    } else if scheme.eq_ignore_ascii_case("s3")
        || scheme.eq_ignore_ascii_case("gs")
        || scheme.eq_ignore_ascii_case("az")
        || scheme.eq_ignore_ascii_case("abfs")
        || scheme.eq_ignore_ascii_case("abfss")
    {
        Some(UriSchemeClass::ObjectStore)
    } else if scheme.eq_ignore_ascii_case("file") {
        Some(UriSchemeClass::File)
    } else {
        Some(UriSchemeClass::Other)
    }
}

/// Whether an href says where it is by itself: a URL or a GDAL `/vsi` path.
pub(crate) fn href_is_absolute(href: &str) -> bool {
    let trimmed = href.trim();
    classify_uri_scheme(trimmed).is_some() || trimmed.starts_with("/vsi")
}

/// Returns `true` if `uri` uses an explicit remote protocol (`http://`, `https://`, `s3://`,
/// `gs://`, `az://`, `abfs://`, `abfss://`, `/vsicurl/http(s)://`, `/vsis3/`, `/vsigs/`, `/vsiaz/`),
/// matching URI schemes case-insensitively per RFC 3986.
pub fn is_remote_uri(uri: &str) -> bool {
    classify_uri_scheme(uri).is_some_and(UriSchemeClass::is_remote)
}

/// Classification of a valid `self_href` base for relative asset resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssetBase<'a> {
    /// `http://host[:port][/path]` or `https://host[:port][/path]` (case-insensitive scheme).
    Http {
        scheme: &'a str,
        origin: &'a str,
        path: &'a str,
        query: Option<&'a str>,
    },
    /// Object-store or other scheme-with-authority URI (`s3://bucket[/key]`, `gs://...`,
    /// `az://...`, `abfs://...`, `abfss://...`, `file://[host]/path`, etc.).
    AuthorityUri {
        origin: &'a str,
        path: &'a str,
        query: Option<&'a str>,
        is_remote: bool,
    },
    /// Local filesystem path (`/dir/item.json`).
    Filesystem {
        path: &'a str,
        query: Option<&'a str>,
    },
}

impl AssetBase<'_> {
    fn is_remote(&self) -> bool {
        match self {
            Self::Http { .. } => true,
            Self::AuthorityUri { is_remote, .. } => *is_remote,
            Self::Filesystem { .. } => false,
        }
    }
}

/// Explicit state of an item's `self` link so absent `self` links are never confused with
/// malformed remote `self` links (which must fail closed on relative/root-relative assets
/// and enforce remote SSRF policy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelfHrefState<'a> {
    /// No `self` link was provided (or it was empty).
    Absent,
    /// A valid base URI or absolute filesystem path.
    Valid(AssetBase<'a>),
    /// A remote-schemed `self` link that failed base validation (e.g. `https:///bad`, `s3://`).
    InvalidRemote(&'a str),
    /// A non-remote `self` link that is not a valid base (e.g. `./relative.json`).
    InvalidLocal,
}

fn split_base_query_and_fragment(base: &str) -> (&str, Option<&str>) {
    let without_frag = base.split('#').next().unwrap_or(base);
    match without_frag.find('?') {
        Some(at) => (&without_frag[..at], Some(&without_frag[at..])),
        None => (without_frag, None),
    }
}

fn classify_asset_base(raw: &str) -> Option<AssetBase<'_>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (base, query) = split_base_query_and_fragment(trimmed);
    match classify_uri_scheme(trimmed) {
        Some(UriSchemeClass::VsiRemote) => None,
        Some(scheme_class) => {
            let scheme_end = base.find("://")?;
            let scheme = &base[..scheme_end];
            let after_scheme = scheme_end + 3;
            let rest = &base[after_scheme..];
            let (origin, path) = match rest.find('/') {
                Some(at) => (&base[..after_scheme + at], &rest[at..]),
                None => (base, ""),
            };
            match scheme_class {
                UriSchemeClass::Http => {
                    if origin.len() == after_scheme {
                        return None;
                    }
                    Some(AssetBase::Http { scheme, origin, path, query })
                }
                UriSchemeClass::ObjectStore | UriSchemeClass::Other => {
                    if origin.len() == after_scheme {
                        return None;
                    }
                    Some(AssetBase::AuthorityUri {
                        origin,
                        path,
                        query,
                        is_remote: scheme_class.is_remote(),
                    })
                }
                UriSchemeClass::File => Some(AssetBase::AuthorityUri {
                    origin,
                    path,
                    query,
                    is_remote: false,
                }),
                UriSchemeClass::VsiRemote => unreachable!(),
            }
        }
        None => {
            if base.starts_with('/') && !base.starts_with("//") {
                Some(AssetBase::Filesystem { path: base, query })
            } else {
                None
            }
        }
    }
}

pub(crate) fn classify_self_href(self_href: Option<&str>) -> SelfHrefState<'_> {
    let Some(raw) = self_href.map(str::trim).filter(|s| !s.is_empty()) else {
        return SelfHrefState::Absent;
    };
    if let Some(base) = classify_asset_base(raw) {
        SelfHrefState::Valid(base)
    } else if is_remote_uri(raw) {
        SelfHrefState::InvalidRemote(raw)
    } else {
        SelfHrefState::InvalidLocal
    }
}

/// Preserve valid bases and malformed remote `self` links (never discarding a malformed remote
/// `self` link as `None`), while ignoring non-remote relative `self` links.
pub(crate) fn parse_self_href(raw: Option<&str>) -> Option<String> {
    let raw = raw?.trim();
    match classify_self_href(Some(raw)) {
        SelfHrefState::Valid(_) | SelfHrefState::InvalidRemote(_) => Some(raw.to_string()),
        SelfHrefState::Absent | SelfHrefState::InvalidLocal => None,
    }
}

/// RFC 3986 Section 5.2.4 `remove_dot_segments`, preserving significant empty path segments
/// (e.g. `qa//mask.tif`).
fn remove_dot_segments(mut input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix("../") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("./") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("/./") {
            // Replace "/./" with "/" by slicing from the second slash.
            input = &input[2..];
            let _ = rest;
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") {
            input = &input[3..];
            if let Some(idx) = output.rfind('/') {
                output.truncate(idx);
            } else {
                output.clear();
            }
        } else if input == "/.." {
            input = "/";
            if let Some(idx) = output.rfind('/') {
                output.truncate(idx);
            } else {
                output.clear();
            }
        } else if input == "." || input == ".." {
            input = "";
        } else {
            let seg_end = if let Some(rest) = input.strip_prefix('/') {
                rest.find('/').map(|i| i + 1).unwrap_or(input.len())
            } else {
                input.find('/').unwrap_or(input.len())
            };
            output.push_str(&input[..seg_end]);
            input = &input[seg_end..];
        }
    }
    output
}

/// Merge a non-empty relative or root-relative URI path against `base_path` and remove dot
/// segments per RFC 3986 Sections 5.2.3 and 5.2.4, preserving empty path segments.
fn resolve_uri_path(base_has_authority: bool, base_path: &str, href_path: &str) -> String {
    if href_path.starts_with('/') {
        return remove_dot_segments(href_path);
    }
    let merged = if base_has_authority && base_path.is_empty() {
        format!("/{href_path}")
    } else if let Some(idx) = base_path.rfind('/') {
        format!("{}{href_path}", &base_path[..=idx])
    } else {
        href_path.to_string()
    };
    remove_dot_segments(&merged)
}

impl MosaicItem {
    fn from_feature(feature: &Value) -> Option<Self> {
        let id = feature.get("id")?.as_str()?.to_string();
        let collection = feature
            .get("collection")
            .and_then(Value::as_str)
            .map(str::to_string);
        let bbox = feature.get("bbox").and_then(Value::as_array).and_then(|a| {
            // A 3D bbox is [minx, miny, minz, maxx, maxy, maxz].
            let idx: [usize; 4] = match a.len() {
                4 => [0, 1, 2, 3],
                6 => [0, 1, 3, 4],
                _ => return None,
            };
            Some([
                a[idx[0]].as_f64()?,
                a[idx[1]].as_f64()?,
                a[idx[2]].as_f64()?,
                a[idx[3]].as_f64()?,
            ])
        });
        let assets = feature
            .get("assets")
            .and_then(Value::as_object)
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let self_href = parse_self_href(
            feature
                .get("links")
                .and_then(Value::as_array)
                .and_then(|links| {
                    links.iter().find(|l| l.get("rel").and_then(Value::as_str) == Some("self"))
                })
                .and_then(|l| l.get("href")?.as_str()),
        );
        Some(Self {
            id,
            collection,
            bbox,
            assets,
            self_href,
        })
    }

    pub(crate) fn self_href_state(&self) -> SelfHrefState<'_> {
        classify_self_href(self.self_href.as_deref())
    }

    /// The `href` of one asset, if the item has it. A relative href is resolved against the
    /// item's `self` link (classified as HTTP(S) URL, object-store/authority URI, or local
    /// filesystem path); with no such link there is nowhere it is relative to, and the
    /// item is taken not to have the asset rather than resolving against the process working directory.
    /// A malformed remote `self` link fails closed for all relative and root-relative asset hrefs.
    pub fn asset_href(&self, key: &str) -> Option<std::borrow::Cow<'_, str>> {
        let href = self.assets.get(key)?.get("href")?.as_str()?;
        if href_is_absolute(href) {
            return Some(href.into());
        }
        let base_kind = match self.self_href_state() {
            SelfHrefState::Absent => {
                // A path from the root is a file of this machine when the item says no more.
                return (href.starts_with('/') && !href.starts_with("//")).then(|| href.into());
            }
            SelfHrefState::Valid(base) => base,
            SelfHrefState::InvalidRemote(_) | SelfHrefState::InvalidLocal => return None,
        };
        if href.starts_with("//") {
            return match base_kind {
                AssetBase::Http { scheme, .. } => Some(format!("{scheme}:{href}").into()),
                AssetBase::AuthorityUri { .. } | AssetBase::Filesystem { .. } => None,
            };
        }
        let (href_path, href_suffix) = match href.find(['?', '#']) {
            Some(at) => (&href[..at], &href[at..]),
            None => (href, ""),
        };
        if href_path.is_empty() {
            // RFC 3986 Section 5.2.2: empty path (query-only `?q`, fragment-only `#f`, or `""`)
            // resolves against the base resource itself, not its enclosing directory.
            let suffix_with_base_query = |base_query: Option<&str>| {
                if href_suffix.starts_with('?') {
                    href_suffix.to_string()
                } else if let Some(q) = base_query {
                    format!("{q}{href_suffix}")
                } else {
                    href_suffix.to_string()
                }
            };
            return match base_kind {
                AssetBase::Http { origin, path, query, .. }
                | AssetBase::AuthorityUri { origin, path, query, .. } => {
                    let tail = suffix_with_base_query(query);
                    Some(format!("{origin}{path}{tail}").into())
                }
                AssetBase::Filesystem { path, query } => {
                    let tail = suffix_with_base_query(query);
                    Some(format!("{path}{tail}").into())
                }
            };
        }
        match base_kind {
            AssetBase::Http { origin, path, .. }
            | AssetBase::AuthorityUri { origin, path, .. } => {
                let normalized = resolve_uri_path(true, path, href_path);
                Some(format!("{origin}{normalized}{href_suffix}").into())
            }
            AssetBase::Filesystem { path, .. } => {
                let normalized = resolve_uri_path(false, path, href_path);
                Some(format!("{normalized}{href_suffix}").into())
            }
        }
    }

    /// Reject local filesystem / `file://` asset hrefs when the item's `self` link is remote
    /// (including malformed remote `self` links, which fail closed).
    pub fn check_asset_href_remote_policy(&self, href: &str) -> Result<(), PgStacError> {
        let base_is_remote = match self.self_href_state() {
            SelfHrefState::Valid(base) => base.is_remote(),
            SelfHrefState::InvalidRemote(_) => true,
            SelfHrefState::Absent | SelfHrefState::InvalidLocal => false,
        };
        if base_is_remote && !is_remote_uri(href) {
            return Err(PgStacError::ForbiddenLocalAsset(href.to_string()));
        }
        Ok(())
    }

    /// Serialize the item to a JSON object containing `id`, `assets`, and optional `bbox` /
    /// `collection` fields.
    pub fn to_json(&self) -> Value {
        let mut out = serde_json::Map::new();
        out.insert("id".into(), Value::String(self.id.clone()));
        if let Some(b) = self.bbox {
            out.insert("bbox".into(), serde_json::json!(b));
        }
        out.insert(
            "assets".into(),
            Value::Object(self.assets.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        );
        if let Some(c) = &self.collection {
            out.insert("collection".into(), Value::String(c.clone()));
        }
        Value::Object(out)
    }
}

const SEARCH_COLUMNS: &str = "hash, search, _where, orderby, \
     to_char(lastused AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS.US\"Z\"') AS lastused, \
     usecount, metadata";

fn search_from_row(row: &tokio_postgres::Row) -> Result<SearchRecord, PgStacError> {
    let get = |e: tokio_postgres::Error| PgStacError::Shape(e.to_string());
    Ok(SearchRecord {
        hash: row.try_get("hash").map_err(get)?,
        search: row.try_get("search").map_err(get)?,
        where_clause: row.try_get("_where").map_err(get)?,
        orderby: row.try_get("orderby").map_err(get)?,
        lastused: row.try_get("lastused").map_err(get)?,
        usecount: row.try_get("usecount").map_err(get)?,
        metadata: row
            .try_get::<_, Option<Value>>("metadata")
            .map_err(get)?
            .unwrap_or_else(|| Value::Object(Default::default())),
    })
}

/// What a list of searches is sorted by: one of the two counters pgSTAC keeps, or a key of
/// the metadata a search was registered with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchField {
    LastUsed,
    UseCount,
    Metadata(String),
}

/// One term of the order of a list of searches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOrder {
    pub field: SearchField,
    pub descending: bool,
}

trait ShareableError: Send + Sync + 'static {
    fn share_for_waiter(&self) -> Self;
}

impl ShareableError for PgStacError {
    fn share_for_waiter(&self) -> Self {
        match self {
            Self::Config(s) => Self::Config(s.clone()),
            Self::Unavailable(s) => Self::Unavailable(s.clone()),
            Self::Db(e) => Self::Unavailable(format!("coalesced query failed: {e}")),
            Self::ReadOnly => Self::ReadOnly,
            Self::Shape(s) => Self::Shape(s.clone()),
            Self::ForbiddenLocalAsset(s) => Self::ForbiddenLocalAsset(s.clone()),
        }
    }
}

#[cfg(test)]
impl ShareableError for () {
    fn share_for_waiter(&self) -> Self {}
}

#[cfg(test)]
impl ShareableError for String {
    fn share_for_waiter(&self) -> Self {
        self.clone()
    }
}

struct TtlEntry<V> {
    inserted_at: Instant,
    last_used_seq: u64,
    value: V,
}

struct InFlightSlot<V, E> {
    notify: Arc<tokio::sync::Notify>,
    /// Populated by the leader before removing the slot and waking waiters.
    /// `None` means the leader was cancelled/dropped without completing, so a
    /// waiting follower should promote to leader and retry.
    outcome: Mutex<Option<Result<Option<V>, E>>>,
}

struct TtlCacheState<K, V, E> {
    entries: std::collections::HashMap<K, TtlEntry<V>>,
    in_flight: std::collections::HashMap<K, Arc<InFlightSlot<V, E>>>,
    access_seq: u64,
    epoch: u64,
}

impl<K, V, E> Default for TtlCacheState<K, V, E> {
    fn default() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            in_flight: std::collections::HashMap::new(),
            access_seq: 0,
            epoch: 0,
        }
    }
}

/// Drop guard that removes a singleflight key and wakes waiting followers even if the
/// leader future is cancelled or returns an error.
struct InFlightGuard<'a, K: Eq + std::hash::Hash, V, E> {
    state: &'a Mutex<TtlCacheState<K, V, E>>,
    key: K,
    slot: Arc<InFlightSlot<V, E>>,
}

impl<K: Eq + std::hash::Hash, V, E> Drop for InFlightGuard<'_, K, V, E> {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        if st.in_flight.get(&self.key).is_some_and(|s| Arc::ptr_eq(s, &self.slot)) {
            st.in_flight.remove(&self.key);
        }
        drop(st);
        self.slot.notify.notify_waiters();
    }
}

/// A bounded, time-limited LRU memo with per-key async singleflight and invalidation-epoch
/// gating, standing in for titiler-pgstac's `TTLCache` so repeated or concurrent requests for a
/// tile do not stampede Postgres and pre-clear loads cannot republish after [`Self::clear`].
struct TtlCache<K, V, E = PgStacError> {
    ttl: Duration,
    max_entries: usize,
    state: Mutex<TtlCacheState<K, V, E>>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone, E: ShareableError> TtlCache<K, V, E> {
    fn new(ttl: Duration, max_entries: usize) -> Option<Self> {
        (!ttl.is_zero() && max_entries > 0).then(|| Self {
            ttl,
            max_entries,
            state: Mutex::new(TtlCacheState::default()),
        })
    }

    fn from_config(config: &PgStacConfig) -> Option<Self> {
        if config.cache_disabled {
            return None;
        }
        Self::new(Duration::from_secs(config.cache_ttl_secs), config.cache_max_entries)
    }

    #[cfg(test)]
    fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        self.get_with_epoch(key).0
    }

    /// Look up `key` and capture the cache's current invalidation epoch under the same lock,
    /// so a caller performing a direct `get -> await -> put` fill can pass the captured epoch
    /// to [`Self::put_if_epoch`] and never republish stale pre-clear data.
    fn get_with_epoch<Q>(&self, key: &Q) -> (Option<V>, u64)
    where
        K: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        let mut st = self.state.lock();
        let epoch = st.epoch;
        let next_seq = st.access_seq.wrapping_add(1);
        let hit = match st.entries.get_mut(key) {
            Some(entry) if entry.inserted_at.elapsed() < self.ttl => {
                entry.last_used_seq = next_seq;
                let value = entry.value.clone();
                st.access_seq = next_seq;
                Some(value)
            }
            Some(_) => {
                st.entries.remove(key);
                None
            }
            None => None,
        };
        (hit, epoch)
    }

    fn put_locked(&self, st: &mut TtlCacheState<K, V, E>, key: K, value: V) {
        let now = Instant::now();
        st.access_seq = st.access_seq.wrapping_add(1);
        let seq = st.access_seq;
        if let Some(entry) = st.entries.get_mut(&key) {
            entry.inserted_at = now;
            entry.last_used_seq = seq;
            entry.value = value;
            return;
        }
        if st.entries.len() >= self.max_entries {
            let ttl = self.ttl;
            st.entries.retain(|_, entry| entry.inserted_at.elapsed() < ttl);
            while st.entries.len() >= self.max_entries {
                let Some(lru_key) = st
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_seq)
                    .map(|(k, _)| k.clone())
                else {
                    break;
                };
                st.entries.remove(&lru_key);
            }
        }
        st.entries.insert(key, TtlEntry { inserted_at: now, last_used_seq: seq, value });
    }

    #[cfg(test)]
    fn put(&self, key: K, value: V) {
        let mut st = self.state.lock();
        self.put_locked(&mut st, key, value);
    }

    /// Insert `value` only if the cache has not been cleared since `expected_epoch` was captured.
    /// Returns `true` if inserted, `false` if discarded as stale.
    fn put_if_epoch(&self, key: K, value: V, expected_epoch: u64) -> bool {
        let mut st = self.state.lock();
        if st.epoch != expected_epoch {
            return false;
        }
        self.put_locked(&mut st, key, value);
        true
    }

    /// Look up `key`, coalescing concurrent misses on the same key into one `load` call.
    async fn get_or_try_init<F, Fut>(&self, key: K, mut load: F) -> Result<V, E>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<V, E>>,
    {
        match self
            .get_or_try_init_opt(key, || {
                let fut = load();
                async move { fut.await.map(Some) }
            })
            .await
        {
            Ok(Some(v)) => Ok(v),
            Ok(None) => load().await,
            Err(e) => Err(e),
        }
    }

    /// Look up `key`, coalescing concurrent misses into one `load` call and caching only `Some(V)`.
    ///
    /// Both `Ok(None)` misses and `Err(e)` failures are shared with already-queued waiters for the
    /// same flight (without caching them) so bursts do not serialize N sequential backend queries
    /// or N sequential timeouts. If the leader future is cancelled before completing, a waiter
    /// promotes to leader and retries. If [`Self::clear`] runs while a load is in flight, its
    /// singleflight slot is detached and its result is not published into the post-clear cache.
    async fn get_or_try_init_opt<F, Fut>(&self, key: K, mut load: F) -> Result<Option<V>, E>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Option<V>, E>>,
    {
        loop {
            let wait_or_lead = {
                let mut st = self.state.lock();
                let next_seq = st.access_seq.wrapping_add(1);
                if let Some(entry) = st.entries.get_mut(&key) {
                    if entry.inserted_at.elapsed() < self.ttl {
                        entry.last_used_seq = next_seq;
                        let value = entry.value.clone();
                        st.access_seq = next_seq;
                        return Ok(Some(value));
                    }
                    st.entries.remove(&key);
                }
                if let Some(existing) = st.in_flight.get(&key) {
                    let slot = Arc::clone(existing);
                    let notified = Arc::clone(&slot.notify).notified_owned();
                    Err((slot, notified))
                } else {
                    let slot = Arc::new(InFlightSlot {
                        notify: Arc::new(tokio::sync::Notify::new()),
                        outcome: Mutex::new(None),
                    });
                    let observed_epoch = st.epoch;
                    st.in_flight.insert(key.clone(), Arc::clone(&slot));
                    Ok((slot, observed_epoch))
                }
            };
            match wait_or_lead {
                Ok((slot, observed_epoch)) => {
                    let _guard = InFlightGuard {
                        state: &self.state,
                        key: key.clone(),
                        slot: Arc::clone(&slot),
                    };
                    match load().await {
                        Ok(Some(value)) => {
                            let mut st = self.state.lock();
                            // Publish into `entries` only if the cache was not cleared and this
                            // flight is still active (not detached by a concurrent `clear()`, #1663).
                            if st.epoch == observed_epoch
                                && st
                                    .in_flight
                                    .get(&key)
                                    .is_some_and(|cur| Arc::ptr_eq(cur, &slot))
                            {
                                self.put_locked(&mut st, key, value.clone());
                            }
                            *slot.outcome.lock() = Some(Ok(Some(value.clone())));
                            return Ok(Some(value));
                        }
                        Ok(None) => {
                            *slot.outcome.lock() = Some(Ok(None));
                            return Ok(None);
                        }
                        Err(err) => {
                            *slot.outcome.lock() = Some(Err(err.share_for_waiter()));
                            return Err(err);
                        }
                    }
                }
                Err((slot, notified)) => {
                    notified.await;
                    let shared = slot.outcome.lock();
                    if let Some(res) = shared.as_ref() {
                        return match res {
                            Ok(opt) => Ok(opt.clone()),
                            Err(err) => Err(err.share_for_waiter()),
                        };
                    }
                    // Leader was cancelled before setting an outcome; loop to promote and retry.
                }
            }
        }
    }

    fn clear(&self) {
        let mut st = self.state.lock();
        st.epoch = st.epoch.wrapping_add(1);
        st.entries.clear();
        // Detach pre-clear flights so post-clear callers start a fresh load and pre-clear loads
        // cannot publish stale values back into `entries` (#1663). `InFlightGuard::drop` still
        // notifies pre-clear waiters unconditionally.
        st.in_flight.clear();
    }

    fn len(&self) -> usize {
        self.state.lock().entries.len()
    }
}

/// Snapshot of pgSTAC connection pool and TTL cache occupancy for diagnostics and telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct PgStacStats {
    pub pool_size: usize,
    pub pool_available: usize,
    pub pool_waiting: usize,
    pub cache_items: usize,
    pub cache_searches: usize,
    pub cache_collections: usize,
    pub cache_item_docs: usize,
    pub cache_plans: usize,
}

impl PgStacStats {
    /// Total entries currently held across all pgSTAC TTL caches.
    pub fn total_cache_entries(&self) -> usize {
        self.cache_items
            + self.cache_searches
            + self.cache_collections
            + self.cache_item_docs
            + self.cache_plans
    }
}

/// Serialize a JSON value canonically with recursively sorted object keys so semantically
/// equivalent search and metadata payloads always produce identical cache identities.
pub fn canonical_json(value: &Value) -> String {
    fn write_canonical(out: &mut String, value: &Value) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => {
                if let Ok(encoded) = serde_json::to_string(s) {
                    out.push_str(&encoded);
                }
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_canonical(out, item);
                }
                out.push(']');
            }
            Value::Object(map) => {
                let mut entries: Vec<(&str, &Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(a, _)| *a);
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Ok(encoded) = serde_json::to_string(k) {
                        out.push_str(&encoded);
                    }
                    out.push(':');
                    write_canonical(out, v);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    write_canonical(&mut out, value);
    out
}

/// Typed search-cache key separating registered hash lookups from compiled and derived searches
/// so no string prefix (e.g. `"compile|k"`) can collide across namespaces.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SearchCacheKey {
    RegisteredHash(String),
    Compiled {
        key: String,
        canonical_search: String,
        canonical_metadata: String,
    },
    RegisteredDerived {
        key: String,
        canonical_search: String,
        canonical_metadata: String,
    },
}

/// Distinct namespaces for cached mosaic item lists so registered vs. compiled and geometry vs.
/// pixel lookups can never collide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ItemCacheNamespace {
    RegisteredGeometry,
    CompiledGeometry,
    RegisteredPixels,
    CompiledPixels,
}

/// Effective compiled-search identity boxed inside [`ItemSearchKey`] and [`PlanCacheKey`] so
/// async state machines that hold cache keys stay compact on the stack.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CompiledSearchIdentity {
    hash: String,
    where_clause: Option<String>,
    orderby: Option<String>,
    canonical_search: String,
}

/// Effective search identity for [`ItemCacheKey`]: registered searches are identified by their
/// `pgstac.searches` hash, whereas compiled searches include their effective compiled predicate
/// (`where_clause`), ordering (`orderby`), and canonical search JSON so two `SearchRecord`s with
/// the same `hash` but different predicates/ordering never collide.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ItemSearchKey {
    Registered(String),
    Compiled(Box<CompiledSearchIdentity>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ItemCacheKey {
    namespace: ItemCacheNamespace,
    search: ItemSearchKey,
    limits: SearchLimits,
    grid: Option<(u32, u32, bool)>,
    assets: Vec<String>,
    geometry: String,
}

impl ItemCacheKey {
    fn for_registered(
        namespace: ItemCacheNamespace,
        search_hash: &str,
        limits: SearchLimits,
        grid: Option<SampleGrid>,
        assets: &[String],
        geometry: &Value,
    ) -> Self {
        Self {
            namespace,
            search: ItemSearchKey::Registered(search_hash.to_string()),
            limits,
            grid: grid.map(|g| (g.cols, g.rows, g.mercator_rows)),
            assets: assets.to_vec(),
            geometry: canonical_json(geometry),
        }
    }

    fn for_compiled(
        namespace: ItemCacheNamespace,
        search: &SearchRecord,
        limits: SearchLimits,
        grid: Option<SampleGrid>,
        assets: &[String],
        geometry: &Value,
    ) -> Self {
        Self {
            namespace,
            search: ItemSearchKey::Compiled(Box::new(CompiledSearchIdentity {
                hash: search.hash.clone(),
                where_clause: search.where_clause.clone(),
                orderby: search.orderby.clone(),
                canonical_search: canonical_json(&search.search),
            })),
            limits,
            grid: grid.map(|g| (g.cols, g.rows, g.mercator_rows)),
            assets: assets.to_vec(),
            geometry: canonical_json(geometry),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PlanCacheKey(Box<CompiledSearchIdentity>);

/// Wrapper around a pooled connection that tracks whether the borrower finished its SQL
/// cleanly. If a query future is dropped mid-`.await` (e.g. HTTP request cancellation),
/// `abandoned` remains `true` so [`CancelAwareManager::recycle`] retires the connection
/// instead of handing a busy or uncommitted socket to the next borrower under
/// `RecyclingMethod::Fast`.
#[derive(Debug)]
struct TrackedClient<T> {
    client: T,
    abandoned: bool,
}

impl<T> TrackedClient<T> {
    fn mark_clean(&mut self) {
        self.abandoned = false;
    }
}

impl<T> std::ops::Deref for TrackedClient<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

impl<T> std::ops::DerefMut for TrackedClient<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.client
    }
}

/// [`deadpool::managed::Manager`] wrapper that rejects connections abandoned
/// mid-query while preserving zero-cost `RecyclingMethod::Fast` on healthy checkouts.
struct CancelAwareManager<M> {
    inner: M,
}

impl<M> CancelAwareManager<M> {
    fn new(inner: M) -> Self {
        Self { inner }
    }
}

impl<M> deadpool::managed::Manager for CancelAwareManager<M>
where
    M: deadpool::managed::Manager,
{
    type Type = TrackedClient<M::Type>;
    type Error = M::Error;

    async fn create(&self) -> Result<Self::Type, Self::Error> {
        let client = self.inner.create().await?;
        Ok(TrackedClient {
            client,
            abandoned: false,
        })
    }

    async fn recycle(
        &self,
        obj: &mut Self::Type,
        metrics: &deadpool::managed::Metrics,
    ) -> deadpool::managed::RecycleResult<Self::Error> {
        if obj.abandoned {
            return Err(deadpool::managed::RecycleError::message(
                "connection abandoned mid-query",
            ));
        }
        self.inner.recycle(&mut obj.client, metrics).await
    }

    fn detach(&self, obj: &mut Self::Type) {
        self.inner.detach(&mut obj.client);
    }
}

type CancelAwarePool = deadpool::managed::Pool<CancelAwareManager<Manager>>;
type TrackedObject = deadpool::managed::Object<CancelAwareManager<Manager>>;

/// A pooled connection to one pgSTAC database.
pub struct PgStac {
    pool: CancelAwarePool,
    items: Option<TtlCache<ItemCacheKey, Arc<Vec<MosaicItem>>>>,
    searches: Option<TtlCache<SearchCacheKey, Arc<SearchRecord>>>,
    collections: Option<TtlCache<String, Arc<Value>>>,
    item_docs: Option<TtlCache<(String, String), Arc<Value>>>,
    plans: Option<TtlCache<PlanCacheKey, Arc<lean::Plan>>>,
    lean_mode: LeanMode,
    /// Whether the installed pgSTAC is a version the lean lookup was checked against.
    lean_checked: tokio::sync::OnceCell<bool>,
    lean_warned: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for PgStac {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgStac")
            .field("lean_mode", &self.lean_mode)
            .field("cache_enabled", &self.items.is_some())
            .finish_non_exhaustive()
    }
}

impl PgStac {
    /// Build the pool. No connection is opened until the first query, so a database
    /// that is down at start-up does not block application startup.
    pub fn new(config: PgStacConfig) -> Result<Self, PgStacError> {
        let connector = tls::make_connector(config.verify, config.root_cert.as_deref())?;
        let manager = CancelAwareManager::new(Manager::from_config(
            config.pg.clone(),
            connector,
            ManagerConfig {
                recycling_method: RecyclingMethod::Fast,
            },
        ));
        let pool = CancelAwarePool::builder(manager)
            .max_size(config.max_connections)
            .runtime(Runtime::Tokio1)
            .wait_timeout(Some(config.acquire_timeout))
            .create_timeout(Some(config.acquire_timeout))
            .build()
            .map_err(|e| PgStacError::Config(e.to_string()))?;
        Ok(Self {
            pool,
            items: TtlCache::from_config(&config),
            searches: TtlCache::from_config(&config),
            collections: TtlCache::from_config(&config),
            item_docs: TtlCache::from_config(&config),
            plans: TtlCache::from_config(&config),
            lean_mode: config.lean,
            lean_checked: tokio::sync::OnceCell::new(),
            lean_warned: std::sync::atomic::AtomicBool::new(false),
        })
    }

    async fn client(&self) -> Result<TrackedObject, PgStacError> {
        let mut obj = self.pool.get().await.map_err(|e| match e {
            deadpool::managed::PoolError::Backend(db) => PgStacError::Db(db),
            other => PgStacError::Unavailable(other.to_string()),
        })?;
        // Mark dirty before any SQL is dispatched. Callers clear this via `mark_clean()` after
        // all SQL awaits complete; if the future is dropped mid-query, `abandoned` stays `true`
        // so `CancelAwareManager::recycle` retires the connection on next checkout.
        obj.abandoned = true;
        Ok(obj)
    }

    /// The installed pgSTAC version, which doubles as a connectivity check.
    pub async fn version(&self) -> Result<String, PgStacError> {
        let mut client = self.client().await?;
        let res = client.query_one("SELECT get_version()", &[]).await;
        client.mark_clean();
        let row = res?;
        row.try_get(0).map_err(|e| PgStacError::Shape(e.to_string()))
    }

    /// Clear all in-memory pgSTAC TTL caches (items, searches, collections, item docs, and lean plans).
    pub fn clear_caches(&self) {
        if let Some(c) = &self.items {
            c.clear();
        }
        if let Some(c) = &self.searches {
            c.clear();
        }
        if let Some(c) = &self.collections {
            c.clear();
        }
        if let Some(c) = &self.item_docs {
            c.clear();
        }
        if let Some(c) = &self.plans {
            c.clear();
        }
    }

    /// Snapshot current deadpool-postgres pool status and TTL cache entry counts.
    pub fn stats(&self) -> PgStacStats {
        let s = self.pool.status();
        PgStacStats {
            pool_size: s.size,
            pool_available: s.available,
            pool_waiting: s.waiting,
            cache_items: self.items.as_ref().map_or(0, TtlCache::len),
            cache_searches: self.searches.as_ref().map_or(0, TtlCache::len),
            cache_collections: self.collections.as_ref().map_or(0, TtlCache::len),
            cache_item_docs: self.item_docs.as_ref().map_or(0, TtlCache::len),
            cache_plans: self.plans.as_ref().map_or(0, TtlCache::len),
        }
    }

    /// Register a STAC search in `pgstac.searches` via pgSTAC's `search_query` SQL function
    /// (returning the existing row if an identical search is already registered).
    pub async fn register_search(
        &self,
        search: &Value,
        metadata: &Value,
    ) -> Result<SearchRecord, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<SearchRecord, PgStacError> = async {
            // Older pgSTAC versions have no readonly(); they are never read-only.
            if let Ok(row) = client.query_one("SELECT readonly()", &[]).await
                && row.try_get::<_, bool>(0).unwrap_or(false)
            {
                return Err(PgStacError::ReadOnly);
            }
            let sql = format!(
                "SELECT {SEARCH_COLUMNS} FROM search_query($1::jsonb, _metadata => $2::jsonb)"
            );
            let stmt = client.prepare_cached(&sql).await?;
            let row = client.query_one(&stmt, &[search, metadata]).await?;
            search_from_row(&row)
        }
        .await;
        client.mark_clean();
        res
    }

    /// Compile a STAC search using pgSTAC's own SQL functions (`search_query`) inside a
    /// transaction with `pgstac.readonly = true`, so no row is inserted into or updated in
    /// `pgstac.searches`. Used for ephemeral read-only searches (such as collection mosaics and
    /// temporal window queries).
    pub async fn compile_search(
        &self,
        search: &Value,
        metadata: &Value,
    ) -> Result<SearchRecord, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<tokio_postgres::Row, PgStacError> = async {
            let tx = client.transaction().await?;
            let q: Result<tokio_postgres::Row, PgStacError> = async {
                tx.execute("SELECT set_config('pgstac.readonly', 'true', true)", &[])
                    .await?;
                let sql = format!(
                    "SELECT {SEARCH_COLUMNS} FROM search_query($1::jsonb, false, $2::jsonb)"
                );
                let stmt = tx.prepare_cached(&sql).await?;
                let row = tx.query_one(&stmt, &[search, metadata]).await?;
                Ok(row)
            }
            .await;
            match q {
                Ok(row) => {
                    tx.commit().await?;
                    Ok(row)
                }
                Err(e) => {
                    let _ = tx.rollback().await;
                    Err(e)
                }
            }
        }
        .await;
        client.mark_clean();
        let row = res?;
        search_from_row(&row)
    }

    /// [`Self::compile_search`] behind the bounded time-limited in-memory cache, for searches
    /// derived from read-only requests (e.g. a collection's mosaic or temporal window) without
    /// persisting rows to `pgstac.searches`. `key` plus canonical `(search, metadata)` identify
    /// the cached compiled record.
    pub async fn compile_search_cached(
        &self,
        key: &str,
        search: &Value,
        metadata: &Value,
    ) -> Result<Arc<SearchRecord>, PgStacError> {
        let cache_key = SearchCacheKey::Compiled {
            key: key.to_string(),
            canonical_search: canonical_json(search),
            canonical_metadata: canonical_json(metadata),
        };
        let cached = self.searches.as_ref().map(|c| c.get_with_epoch(&cache_key));
        if let Some((Some(hit), _)) = cached {
            return Ok(hit);
        }
        let rec = Arc::new(self.compile_search(search, metadata).await?);
        if let (Some(cache), Some((_, epoch))) = (&self.searches, cached) {
            cache.put_if_epoch(cache_key, rec.clone(), epoch);
        }
        Ok(rec)
    }

    /// [`Self::register_search`] behind the time-limited cache, for searches that are
    /// derived from the request on every call. `key` plus canonical `(search, metadata)` identify
    /// the cached record.
    pub async fn register_search_cached(
        &self,
        key: &str,
        search: &Value,
        metadata: &Value,
    ) -> Result<Arc<SearchRecord>, PgStacError> {
        let cache_key = SearchCacheKey::RegisteredDerived {
            key: key.to_string(),
            canonical_search: canonical_json(search),
            canonical_metadata: canonical_json(metadata),
        };
        let cached = self.searches.as_ref().map(|c| c.get_with_epoch(&cache_key));
        if let Some((Some(hit), _)) = cached {
            return Ok(hit);
        }
        let rec = Arc::new(self.register_search(search, metadata).await?);
        if let (Some(cache), Some((_, epoch))) = (&self.searches, cached) {
            cache.put_if_epoch(cache_key, rec.clone(), epoch);
        }
        Ok(rec)
    }

    /// [`Self::get_collection`] behind the time-limited cache. Only collections that exist
    /// are remembered.
    pub async fn get_collection_cached(&self, id: &str) -> Result<Option<Arc<Value>>, PgStacError> {
        let load = || async { Ok(self.get_collection(id).await?.map(Arc::new)) };
        match &self.collections {
            Some(cache) => cache.get_or_try_init_opt(id.to_string(), load).await,
            None => load().await,
        }
    }

    /// One item's full JSON, as pgSTAC's `get_item` returns it, or `None` when the collection
    /// has no item with that id.
    pub async fn get_item(&self, collection: &str, id: &str) -> Result<Option<Value>, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<Option<Value>, PgStacError> = async {
            let stmt = client
                .prepare_cached("SELECT get_item($1::text, $2::text)")
                .await?;
            let row = client.query_one(&stmt, &[&id, &collection]).await?;
            let value: Option<Value> =
                row.try_get(0).map_err(|e| PgStacError::Shape(e.to_string()))?;
            Ok(value.filter(|v| !v.is_null()))
        }
        .await;
        client.mark_clean();
        res
    }

    /// [`Self::get_item`] behind the time-limited cache. Only items that exist are remembered.
    pub async fn get_item_cached(
        &self,
        collection: &str,
        id: &str,
    ) -> Result<Option<Arc<Value>>, PgStacError> {
        let load = || async { Ok(self.get_item(collection, id).await?.map(Arc::new)) };
        match &self.item_docs {
            Some(cache) => {
                cache
                    .get_or_try_init_opt((collection.to_string(), id.to_string()), load)
                    .await
            }
            None => load().await,
        }
    }

    /// A collection's JSON, or `None` when pgSTAC has no collection with that id.
    pub async fn get_collection(&self, id: &str) -> Result<Option<Value>, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<Option<Value>, PgStacError> = async {
            let stmt = client
                .prepare_cached("SELECT get_collection($1::text)")
                .await?;
            let row = client.query_one(&stmt, &[&id]).await?;
            let value: Option<Value> =
                row.try_get(0).map_err(|e| PgStacError::Shape(e.to_string()))?;
            Ok(value.filter(|v| !v.is_null()))
        }
        .await;
        client.mark_clean();
        res
    }

    /// Look a registered search up by its hash.
    pub async fn get_search(&self, hash: &str) -> Result<Option<SearchRecord>, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<Option<SearchRecord>, PgStacError> = async {
            let sql = format!("SELECT {SEARCH_COLUMNS} FROM searches WHERE hash = $1");
            let stmt = client.prepare_cached(&sql).await?;
            match client.query_opt(&stmt, &[&hash]).await? {
                Some(row) => search_from_row(&row).map(Some),
                None => Ok(None),
            }
        }
        .await;
        client.mark_clean();
        res
    }

    /// [`Self::get_search`] behind the time-limited cache, for per-tile use. Only searches
    /// that exist are remembered, so one registered a moment ago is found at once.
    pub async fn get_search_cached(
        &self,
        hash: &str,
    ) -> Result<Option<Arc<SearchRecord>>, PgStacError> {
        let cache_key = SearchCacheKey::RegisteredHash(hash.to_string());
        let cached = self.searches.as_ref().map(|c| c.get_with_epoch(&cache_key));
        if let Some((Some(hit), _)) = cached {
            return Ok(Some(hit));
        }
        let Some(found) = self.get_search(hash).await? else {
            return Ok(None);
        };
        let found = Arc::new(found);
        if let (Some(cache), Some((_, epoch))) = (&self.searches, cached) {
            cache.put_if_epoch(cache_key, found.clone(), epoch);
        }
        Ok(Some(found))
    }

    /// Page through the searches registered as mosaics. Returns the page and the total.
    pub async fn list_searches(
        &self,
        limit: i64,
        offset: i64,
        order: &[SearchOrder],
        metadata: &[(String, String)],
    ) -> Result<(Vec<SearchRecord>, i64), PgStacError> {
        let mut client = self.client().await?;
        let res: Result<(Vec<SearchRecord>, i64), PgStacError> = async {
            // Nothing of the request is written into the SQL: the metadata asked for and the
            // metadata keys sorted by are parameters, and the rest is fixed text. As in
            // titiler-pgstac a metadata value is compared as text, whatever its JSON type.
            let mut params: Vec<&(dyn tokio_postgres::types::ToSql + Sync)> = Vec::new();
            let mut filter = String::from("WHERE metadata->>'type' = 'mosaic'");
            for (key, value) in metadata {
                params.push(key);
                params.push(value);
                filter.push_str(&format!(
                    " AND metadata->>(${}::text) = ${}::text",
                    params.len() - 1,
                    params.len()
                ));
            }
            // The statements differ with the request, so they are not kept: a client cannot
            // grow the connection's statement cache by varying what it sorts and filters by.
            let matched: i64 = client
                .query_one(&format!("SELECT count(*) FROM searches {filter}"), &params)
                .await?
                .try_get(0)
                .map_err(|e| PgStacError::Shape(e.to_string()))?;
            let mut terms = Vec::with_capacity(order.len());
            for term in order {
                let column = match &term.field {
                    SearchField::LastUsed => "lastused".to_string(),
                    SearchField::UseCount => "usecount".to_string(),
                    SearchField::Metadata(key) => {
                        params.push(key);
                        format!("metadata->>(${}::text)", params.len())
                    }
                };
                terms.push(format!(
                    "{column} {}",
                    if term.descending { "DESC" } else { "ASC" }
                ));
            }
            let order_sql = if terms.is_empty() {
                String::new()
            } else {
                format!("ORDER BY {}", terms.join(", "))
            };
            let sql = format!(
                "SELECT {SEARCH_COLUMNS} FROM searches {filter} {order_sql} LIMIT ${} OFFSET ${}",
                params.len() + 1,
                params.len() + 2
            );
            params.push(&limit);
            params.push(&offset);
            let rows = client.query(&sql, &params).await?;
            let searches = rows
                .iter()
                .map(search_from_row)
                .collect::<Result<Vec<_>, _>>()?;
            Ok((searches, matched))
        }
        .await;
        client.mark_clean();
        res
    }

    /// The items of a search that cover `geometry` (GeoJSON, WGS84), in the search's
    /// order: pgSTAC's `geojsonsearch`, called as titiler-pgstac calls it.
    pub async fn items_for_geometry(
        &self,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        let load = || async {
            let mut client = self.client().await?;
            let res: Result<Arc<Vec<MosaicItem>>, PgStacError> = async {
                let stmt = client
                    .prepare_cached(
                        "SELECT geojsonsearch($1::jsonb, $2::text, $3::jsonb, $4::int, $5::int, \
                         $6::text::interval, $7::bool, $8::bool)",
                    )
                    .await?;
                let fields = serde_json::json!({
                    "include": ["assets", "id", "bbox", "collection", "links"]
                });
                let time_limit = format!("{} seconds", limits.time_limit_secs);
                let row = client
                    .query_one(
                        &stmt,
                        &[
                            geometry,
                            &search_hash,
                            &fields,
                            &limits.scan_limit,
                            &limits.items_limit,
                            &time_limit,
                            &limits.exitwhenfull,
                            &limits.skipcovered,
                        ],
                    )
                    .await?;
                let collection: Value =
                    row.try_get(0).map_err(|e| PgStacError::Shape(e.to_string()))?;
                let items: Vec<MosaicItem> = collection
                    .get("features")
                    .and_then(Value::as_array)
                    .map(|fs| fs.iter().filter_map(MosaicItem::from_feature).collect())
                    .unwrap_or_default();
                Ok(Arc::new(items))
            }
            .await;
            client.mark_clean();
            res
        };
        match &self.items {
            Some(cache) => {
                let key = ItemCacheKey::for_registered(
                    ItemCacheNamespace::RegisteredGeometry,
                    search_hash,
                    limits,
                    None,
                    &[],
                    geometry,
                );
                cache.get_or_try_init(key, load).await
            }
            None => load().await,
        }
    }

    /// Evaluate an unregistered (compiled) search against `geometry` with the same PostGIS
    /// coverage semantics as [`Self::items_for_geometry`] (`geojsonsearch`), without requiring
    /// or writing a row in `pgstac.searches`.
    pub async fn items_for_search_geometry(
        &self,
        geometry: &Value,
        search: &SearchRecord,
        limits: SearchLimits,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        let load = || async {
            let mut client = self.client().await?;
            let res = lean::reference_items_for_search(&mut client, search, geometry, limits).await;
            client.mark_clean();
            Ok(Arc::new(res?))
        };
        match &self.items {
            Some(cache) => {
                let key = ItemCacheKey::for_compiled(
                    ItemCacheNamespace::CompiledGeometry,
                    search,
                    limits,
                    None,
                    &[],
                    geometry,
                );
                cache.get_or_try_init(key, load).await
            }
            None => load().await,
        }
    }

    /// Evaluate an unregistered (compiled) search for pixel rendering, using the lean lookup
    /// when enabled and falling back to [`Self::items_for_search_geometry`] — never writing
    /// to `pgstac.searches`.
    pub async fn items_for_search_pixels(
        &self,
        geometry: &Value,
        search: &SearchRecord,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
        lookup: Lookup,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        let lean = match lookup {
            Lookup::Lean => true,
            Lookup::Reference => false,
            Lookup::Configured => match self.lean_mode {
                LeanMode::On => true,
                LeanMode::Off => false,
                LeanMode::Auto => self.lean_checked().await,
            },
        };
        if !lean {
            return self.items_for_search_geometry(geometry, search, limits).await;
        }
        let load = || async {
            match self
                .lean_items_for_record(geometry, search, limits, assets, grid)
                .await
            {
                Ok(Some(items)) => Ok(Arc::new(items)),
                Ok(None) => self.items_for_search_geometry(geometry, search, limits).await,
                Err(e @ PgStacError::Unavailable(_)) => Err(e),
                Err(e) => {
                    use std::sync::atomic::Ordering;
                    if self.lean_warned.swap(true, Ordering::Relaxed) {
                        tracing::debug!(error = %e, "lean pgSTAC lookup failed; answering with read-only reference lookup");
                    } else {
                        tracing::warn!(
                            error = %e,
                            "lean pgSTAC lookup failed; answering with read-only reference lookup (later failures are logged at debug)"
                        );
                    }
                    self.items_for_search_geometry(geometry, search, limits).await
                }
            }
        };
        match &self.items {
            Some(cache) => {
                let key = ItemCacheKey::for_compiled(
                    ItemCacheNamespace::CompiledPixels,
                    search,
                    limits,
                    grid,
                    assets,
                    geometry,
                );
                cache.get_or_try_init(key, load).await
            }
            None => load().await,
        }
    }

    /// The items a picture of `geometry` is made from: an id and, for each of `assets`,
    /// an href. `grid` is where the picture samples the geometry; an item is listed when
    /// its footprint holds a sample no earlier item's did. That leaves out the items
    /// `geojsonsearch` keeps for a sliver between samples and is otherwise its list.
    ///
    /// The answer is `geojsonsearch`'s own when the lean lookup is off, when `grid` is
    /// `None` for an area, and whenever the lean lookup stands aside or fails.
    pub async fn items_for_pixels(
        &self,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
        lookup: Lookup,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        let lean = match lookup {
            Lookup::Lean => true,
            Lookup::Reference => false,
            Lookup::Configured => match self.lean_mode {
                LeanMode::On => true,
                LeanMode::Off => false,
                LeanMode::Auto => self.lean_checked().await,
            },
        };
        if !lean {
            return self.items_for_geometry(geometry, search_hash, limits).await;
        }
        let load = || async {
            match self.lean_items(geometry, search_hash, limits, assets, grid).await {
                Ok(Some(items)) => Ok(Arc::new(items)),
                Ok(None) => self.items_for_geometry(geometry, search_hash, limits).await,
                // No connection to be had: the reference path would only wait for one again.
                Err(e @ PgStacError::Unavailable(_)) => Err(e),
                Err(e) => {
                    use std::sync::atomic::Ordering;
                    if self.lean_warned.swap(true, Ordering::Relaxed) {
                        tracing::debug!(error = %e, "lean pgSTAC lookup failed; answering with geojsonsearch");
                    } else {
                        tracing::warn!(
                            error = %e,
                            "lean pgSTAC lookup failed; answering with geojsonsearch (later failures are logged at debug)"
                        );
                    }
                    self.items_for_geometry(geometry, search_hash, limits).await
                }
            }
        };
        // Whichever path answered, the answer is kept under this request's key, so one the
        // lean lookup cannot answer does not walk again on every repeat.
        match &self.items {
            Some(cache) => {
                let key = ItemCacheKey::for_registered(
                    ItemCacheNamespace::RegisteredPixels,
                    search_hash,
                    limits,
                    grid,
                    assets,
                    geometry,
                );
                cache.get_or_try_init(key, load).await
            }
            None => load().await,
        }
    }

    /// Whether the installed pgSTAC is a version the lean lookup was checked against. A
    /// version that cannot be read is not one, and the reference path serves the request.
    ///
    /// Transient PostgreSQL errors (query cancellation, shutdown, serialization/deadlock,
    /// connection/timeout failures) fall back to the reference path for the current request
    /// without permanently latching `lean_checked = false`.
    async fn lean_checked(&self) -> bool {
        if let Some(known) = self.lean_checked.get() {
            return *known;
        }
        let probe = self.version().await;
        match &probe {
            Ok(version) => self.apply_lean_version_probe(Ok(version.as_str())),
            Err(PgStacError::Shape(_)) => {
                self.apply_lean_version_probe(Err(LeanProbeFailure::Shape))
            }
            Err(PgStacError::Db(e)) => match e.as_db_error() {
                Some(db) => {
                    self.apply_lean_version_probe(Err(LeanProbeFailure::SqlState(db.code())))
                }
                None => self.apply_lean_version_probe(Err(LeanProbeFailure::Transient)),
            },
            Err(_) => self.apply_lean_version_probe(Err(LeanProbeFailure::Transient)),
        }
    }

    fn apply_lean_version_probe(&self, result: Result<&str, LeanProbeFailure<'_>>) -> bool {
        if let Some(known) = self.lean_checked.get() {
            return *known;
        }
        let (checked, settled) = match result {
            Ok(version) => (lean_checked_version(version), true),
            // The database answered with an unexpected result shape: that will not change.
            Err(LeanProbeFailure::Shape) => (false, true),
            // Permanent missing-function / undefined-object / schema error: latch false.
            Err(LeanProbeFailure::SqlState(code)) if lean_version_sql_state_is_permanent(code) => {
                (false, true)
            }
            // Transient server or transport error (query_canceled, shutdown, deadlock, timeout,
            // connection failure): fall back for this call and probe again next time.
            Err(LeanProbeFailure::SqlState(_) | LeanProbeFailure::Transient) => (false, false),
        };
        if settled {
            let _ = self.lean_checked.set(checked);
        }
        checked
    }

    /// `None` when the lean lookup stands aside.
    async fn lean_items(
        &self,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Option<Vec<MosaicItem>>, PgStacError> {
        // An unknown search is the reference path's error to raise.
        let Some(search) = self.get_search_cached(search_hash).await? else {
            return Ok(None);
        };
        self.lean_items_for_record(geometry, &search, limits, assets, grid).await
    }

    async fn lean_items_for_record(
        &self,
        geometry: &Value,
        search: &SearchRecord,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Option<Vec<MosaicItem>>, PgStacError> {
        let mut client = self.client().await?;
        let res: Result<Option<Vec<MosaicItem>>, PgStacError> = async {
            let plan_key = PlanCacheKey(Box::new(CompiledSearchIdentity {
                hash: search.hash.clone(),
                where_clause: search.where_clause.clone(),
                orderby: search.orderby.clone(),
                canonical_search: canonical_json(&search.search),
            }));
            let cached_plan = self.plans.as_ref().map(|c| c.get_with_epoch(&plan_key));
            let plan = match cached_plan {
                Some((Some(plan), _)) => plan,
                other => {
                    let plan = Arc::new(lean::Plan::build(&mut client, search).await?);
                    if let (Some(cache), Some((_, epoch))) = (&self.plans, other) {
                        cache.put_if_epoch(plan_key, plan.clone(), epoch);
                    }
                    plan
                }
            };
            match plan.items(&mut client, geometry, limits, assets, grid).await? {
                lean::Outcome::Items(items) => Ok(Some(items)),
                lean::Outcome::Aside(why) => {
                    tracing::debug!(?why, "lean pgSTAC lookup stood aside");
                    Ok(None)
                }
            }
        }
        .await;
        client.mark_clean();
        res
    }
}

enum LeanProbeFailure<'a> {
    Shape,
    SqlState(&'a tokio_postgres::error::SqlState),
    Transient,
}

/// Returns `true` for permanent PostgreSQL server errors (including `42501` insufficient
/// privilege, `42883` undefined function, `42P01` undefined table, `42703` undefined column,
/// `3F000` invalid schema name, etc.) so `lean_checked` latches `false` instead of re-probing on
/// every request. Only known-transient SQLSTATE classes (`08xxx` connection exception, `40xxx`
/// transaction rollback, `53xxx` insufficient resources, `57xxx` operator intervention / query
/// canceled / shutdown) return `false` so `lean_checked` stays unlatched and can recover.
fn lean_version_sql_state_is_permanent(code: &tokio_postgres::error::SqlState) -> bool {
    !matches!(code.code().get(..2), Some("08" | "40" | "53" | "57"))
}

/// The lean lookup reads pgSTAC's tables directly, so it is on by default only for the
/// release lines it has been run against `geojsonsearch` on: 0.10 (a catalog of 46,476
/// items, and the HTTP tests) and 0.9 (the HTTP tests, in CI on 0.9.11).
fn lean_checked_version(version: &str) -> bool {
    version.starts_with("0.10.") || version.starts_with("0.9.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_become_items() {
        let f = serde_json::json!({
            "id": "S2B_31TGJ_20241231_0_L2A",
            "collection": "sentinel-2-l2a",
            "bbox": [6.8, 44.1, 7.9, 45.1],
            "assets": {
                "visual": { "href": "https://example.test/TCI.tif", "type": "image/tiff" },
                "thumbnail": { "href": "https://example.test/t.jpg" }
            }
        });
        let item = MosaicItem::from_feature(&f).unwrap();
        assert_eq!(item.id, "S2B_31TGJ_20241231_0_L2A");
        assert_eq!(item.bbox, Some([6.8, 44.1, 7.9, 45.1]));
        assert_eq!(item.asset_href("visual").as_deref(), Some("https://example.test/TCI.tif"));
        assert_eq!(item.asset_href("missing"), None);
        // A relative href is relative to the item's own address, and to nothing without one.
        let mut relative = item.clone();
        relative.assets.insert("visual".into(), serde_json::json!({ "href": "./data/TCI.tif" }));
        assert_eq!(relative.asset_href("visual"), None);
        relative.self_href = Some("https://example.test/c/items/i.json?x=1".into());
        assert_eq!(relative.asset_href("visual").as_deref(), Some("https://example.test/c/items/data/TCI.tif"));
        relative.assets.insert("visual".into(), serde_json::json!({ "href": "/data/TCI.tif" }));
        assert_eq!(relative.asset_href("visual").as_deref(), Some("https://example.test/data/TCI.tif"));
        let back = item.to_json();
        assert_eq!(back["collection"], "sentinel-2-l2a");
        assert_eq!(back["assets"]["visual"]["type"], "image/tiff");
    }

    #[test]
    fn three_dimensional_bbox_keeps_the_horizontal_extent() {
        let f = serde_json::json!({ "id": "a", "bbox": [1.0, 2.0, 0.0, 3.0, 4.0, 100.0] });
        assert_eq!(MosaicItem::from_feature(&f).unwrap().bbox, Some([1.0, 2.0, 3.0, 4.0]));
        let f = serde_json::json!({ "id": "a", "bbox": [1.0, 2.0] });
        assert_eq!(MosaicItem::from_feature(&f).unwrap().bbox, None);
        assert!(MosaicItem::from_feature(&serde_json::json!({ "bbox": [] })).is_none());
    }

    #[test]
    fn item_cache_expires_and_stays_bounded() {
        let cache = TtlCache::<String, _, ()>::new(Duration::from_millis(30), 2).unwrap();
        let v: Arc<Vec<MosaicItem>> = Arc::new(Vec::new());
        cache.put("a".into(), v.clone());
        cache.put("b".into(), v.clone());
        // Touch "a" so "b" becomes the least-recently-used entry.
        assert!(cache.get("a").is_some());
        cache.put("c".into(), v.clone());
        assert_eq!(cache.len(), 2);
        assert!(cache.get("a").is_some(), "hot entry must survive LRU eviction");
        assert!(cache.get("b").is_none(), "LRU entry must be evicted");
        assert!(cache.get("c").is_some());
        std::thread::sleep(Duration::from_millis(40));
        assert!(cache.get("c").is_none());
    }

    #[test]
    fn keys_sort_like_jsonb() {
        let mut keys: Vec<String> =
            ["visual", "red", "aot-jp2", "nir", "blue", "aot"].iter().map(|s| s.to_string()).collect();
        jsonb_key_order(&mut keys);
        assert_eq!(keys, ["aot", "nir", "red", "blue", "visual", "aot-jp2"]);
    }

    #[test]
    fn lean_lookup_is_on_for_the_lines_it_was_run_on() {
        for version in ["0.9.0", "0.9.11", "0.10.2"] {
            assert!(lean_checked_version(version), "{version}");
        }
        // Not 0.8, not what comes after 0.10, and not a version that merely starts alike.
        for version in ["0.8.6", "0.11.0", "0.90.1", "0.100.0", "1.0.0", "", "unreleased"] {
            assert!(!lean_checked_version(version), "{version}");
        }
    }

    #[test]
    fn default_limits_match_titiler_pgstac() {
        let l = SearchLimits::default();
        assert_eq!((l.scan_limit, l.items_limit, l.time_limit_secs), (10_000, 100, 5));
        assert!(l.exitwhenfull && l.skipcovered);
    }

    #[test]
    fn ttl_cache_clear_and_len() {
        let cache = TtlCache::<String, _, ()>::new(Duration::from_secs(60), 8).unwrap();
        assert_eq!(cache.len(), 0);
        cache.put("k1".into(), 1usize);
        cache.put("k2".into(), 2usize);
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.get("k1").is_none());
    }

    #[test]
    fn ttl_cache_lru_preserves_hot_working_set_above_capacity() {
        let cache = TtlCache::<String, _, ()>::new(Duration::from_secs(60), 512).unwrap();
        for i in 0..512 {
            cache.put(format!("tile-{i}"), i);
        }
        // Touch tile-0 so tile-1 is the LRU entry.
        assert_eq!(cache.get("tile-0"), Some(0));
        // Inserting the 513th live entry must evict only 1 entry (tile-1), not wipe all 512!
        cache.put("tile-512".into(), 512);
        assert_eq!(cache.len(), 512);
        assert_eq!(cache.get("tile-0"), Some(0));
        assert_eq!(cache.get("tile-1"), None);
        let survived = (2..512).filter(|i| cache.get(&format!("tile-{i}")).is_some()).count();
        assert_eq!(survived, 510, "all 510 other live entries must remain cached");
    }

    #[tokio::test]
    async fn ttl_cache_singleflight_coalesces_concurrent_misses_and_handles_leader_cancel() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache =
            Arc::new(TtlCache::<String, usize, ()>::new(Duration::from_secs(60), 64).unwrap());
        let loads = Arc::new(AtomicUsize::new(0));

        // 1. 64 concurrent misses on the same key must execute only 1 loader call.
        let mut handles = Vec::with_capacity(64);
        for _ in 0..64 {
            let c = Arc::clone(&cache);
            let l = Arc::clone(&loads);
            handles.push(tokio::spawn(async move {
                c.get_or_try_init("hot-key".into(), || {
                    let l = Arc::clone(&l);
                    async move {
                        l.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        Ok(42)
                    }
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.await.unwrap(), 42);
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1, "64 concurrent misses must coalesce into 1 load");

        // 2. Cancelling the leader mid-flight must wake the follower so it promotes and succeeds.
        let started = Arc::new(tokio::sync::Notify::new());
        let c1 = Arc::clone(&cache);
        let s1 = Arc::clone(&started);
        let leader = tokio::spawn(async move {
            c1.get_or_try_init("cancel-key".into(), || {
                let s1 = Arc::clone(&s1);
                async move {
                    s1.notify_waiters();
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok(1)
                }
            })
            .await
        });
        started.notified().await;
        let c2 = Arc::clone(&cache);
        let follower = tokio::spawn(async move {
            c2.get_or_try_init("cancel-key".into(), || async { Ok(99) })
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        leader.abort();
        let _ = leader.await;
        assert_eq!(follower.await.unwrap(), 99);
    }

    #[tokio::test]
    async fn ttl_cache_singleflight_shares_errors_and_none_without_caching() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Concurrent callers on a failing key share the leader's error in one round-trip
        //    instead of serializing N sequential timeouts, and errors are not cached.
        let err_cache =
            Arc::new(TtlCache::<String, usize, String>::new(Duration::from_secs(60), 16).unwrap());
        let err_loads = Arc::new(AtomicUsize::new(0));
        let mut err_handles = Vec::with_capacity(16);
        for _ in 0..16 {
            let c = Arc::clone(&err_cache);
            let l = Arc::clone(&err_loads);
            err_handles.push(tokio::spawn(async move {
                c.get_or_try_init("fail-key".into(), || {
                    let l = Arc::clone(&l);
                    async move {
                        l.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Err("db timeout".to_string())
                    }
                })
                .await
            }));
        }
        for h in err_handles {
            assert_eq!(h.await.unwrap(), Err("db timeout".to_string()));
        }
        assert_eq!(err_loads.load(Ordering::SeqCst), 1, "16 concurrent failures must share 1 load");
        assert_eq!(err_cache.len(), 0, "errors must not be cached");

        // 2. Concurrent callers on a None miss in get_or_try_init_opt share None without caching.
        let opt_cache =
            Arc::new(TtlCache::<String, usize, String>::new(Duration::from_secs(60), 16).unwrap());
        let opt_loads = Arc::new(AtomicUsize::new(0));
        let mut opt_handles = Vec::with_capacity(16);
        for _ in 0..16 {
            let c = Arc::clone(&opt_cache);
            let l = Arc::clone(&opt_loads);
            opt_handles.push(tokio::spawn(async move {
                c.get_or_try_init_opt("missing-key".into(), || {
                    let l = Arc::clone(&l);
                    async move {
                        l.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Ok(None)
                    }
                })
                .await
            }));
        }
        for h in opt_handles {
            assert_eq!(h.await.unwrap(), Ok(None));
        }
        assert_eq!(opt_loads.load(Ordering::SeqCst), 1, "16 concurrent None misses must share 1 load");
        assert_eq!(opt_cache.len(), 0, "None misses must not be cached");

        // A subsequent request after the flight finishes must execute a fresh load.
        let next = opt_cache
            .get_or_try_init_opt("missing-key".into(), || {
                let l = Arc::clone(&opt_loads);
                async move {
                    l.fetch_add(1, Ordering::SeqCst);
                    Ok(Some(7))
                }
            })
            .await;
        assert_eq!(next, Ok(Some(7)));
        assert_eq!(opt_loads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn remote_pgstac_item_rejects_local_file_asset_href() {
        let remote_evil = MosaicItem::from_feature(&serde_json::json!({
            "id": "evil",
            "links": [{ "rel": "self", "href": "https://stac.example/collections/c/items/evil" }],
            "assets": { "visual": { "href": "file:///data/private.tif" } }
        }))
        .unwrap();
        let href = remote_evil.asset_href("visual").unwrap();
        assert!(remote_evil.check_asset_href_remote_policy(&href).is_err());

        // Local/no-self item referencing a local file continues to work.
        let local_item = MosaicItem::from_feature(&serde_json::json!({
            "id": "local",
            "assets": { "visual": { "href": "file:///data/local.tif" } }
        }))
        .unwrap();
        let href = local_item.asset_href("visual").unwrap();
        assert!(local_item.check_asset_href_remote_policy(&href).is_ok());

        // Remote item referencing a remote asset succeeds.
        let remote_ok = MosaicItem::from_feature(&serde_json::json!({
            "id": "ok",
            "links": [{ "rel": "self", "href": "https://stac.example/collections/c/items/ok" }],
            "assets": { "visual": { "href": "https://cdn.example/ok.tif" } }
        }))
        .unwrap();
        let href = remote_ok.asset_href("visual").unwrap();
        assert!(remote_ok.check_asset_href_remote_policy(&href).is_ok());
    }

    #[test]
    fn ttl_cache_from_config_honors_ttl_capacity_and_disable() {
        let lookup = |pairs: &[(&str, &str)]| {
            let map: std::collections::HashMap<String, String> =
                pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };

        let cfg = PgStacConfig::from_lookup(&lookup(&[
            ("PGHOST", "127.0.0.1"),
            ("TITILER_PGSTAC_CACHE_TTL", "12"),
            ("TITILER_PGSTAC_CACHE_MAXSIZE", "3"),
        ]))
        .unwrap()
        .unwrap();
        let cache = TtlCache::<String, usize>::from_config(&cfg).expect("cache should be enabled");
        assert_eq!(cache.ttl, Duration::from_secs(12));
        assert_eq!(cache.max_entries, 3);
        cache.put("k1".into(), 1);
        cache.put("k2".into(), 2);
        cache.put("k3".into(), 3);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get("k1"), Some(1));
        // Inserting past capacity evicts/clears and stays bounded.
        cache.put("k4".into(), 4);
        assert!(cache.len() <= 3);
        assert_eq!(cache.get("k4"), Some(4));

        // Disabled via flag, zero TTL, or zero capacity produces None.
        let mut disabled = cfg.clone();
        disabled.cache_disabled = true;
        assert!(TtlCache::<String, usize>::from_config(&disabled).is_none());

        let mut zero_ttl = cfg.clone();
        zero_ttl.cache_ttl_secs = 0;
        assert!(TtlCache::<String, usize>::from_config(&zero_ttl).is_none());

        let mut zero_cap = cfg.clone();
        zero_cap.cache_max_entries = 0;
        assert!(TtlCache::<String, usize>::from_config(&zero_cap).is_none());

        // PgStac::new wires cache settings from PgStacConfig directly.
        let pg_enabled = PgStac::new(cfg).unwrap();
        assert!(pg_enabled.items.is_some());
        assert_eq!(pg_enabled.items.as_ref().unwrap().ttl, Duration::from_secs(12));
        assert_eq!(pg_enabled.items.as_ref().unwrap().max_entries, 3);

        let pg_disabled = PgStac::new(disabled).unwrap();
        assert!(pg_disabled.items.is_none());
        assert!(pg_disabled.searches.is_none());
        assert!(pg_disabled.collections.is_none());
        assert!(pg_disabled.item_docs.is_none());
        assert!(pg_disabled.plans.is_none());
    }

    #[test]
    fn pgstac_error_kind_classifies_every_variant() {
        assert_eq!(
            PgStacError::Config("invalid connection string".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            PgStacError::Unavailable("pool closed".into()).kind(),
            ErrorKind::Upstream
        );
        let db_err = "port=notanumber"
            .parse::<tokio_postgres::Config>()
            .unwrap_err();
        assert_eq!(PgStacError::Db(db_err).kind(), ErrorKind::Upstream);
        assert_eq!(PgStacError::ReadOnly.kind(), ErrorKind::Forbidden);
        assert_eq!(
            PgStacError::Shape("missing column".into()).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            PgStacError::ForbiddenLocalAsset("file:///etc/passwd".into()).kind(),
            ErrorKind::Forbidden
        );
    }

    #[test]
    fn classify_sql_state_maps_postgres_codes() {
        use tokio_postgres::error::SqlState;

        assert_eq!(classify_sql_state(&SqlState::QUERY_CANCELED), ErrorKind::Timeout);
        assert_eq!(
            classify_sql_state(&SqlState::INSUFFICIENT_PRIVILEGE),
            ErrorKind::Forbidden
        );
        assert_eq!(
            classify_sql_state(&SqlState::INVALID_AUTHORIZATION_SPECIFICATION),
            ErrorKind::Forbidden
        );
        assert_eq!(
            classify_sql_state(&SqlState::INVALID_PASSWORD),
            ErrorKind::Forbidden
        );
        assert_eq!(
            classify_sql_state(&SqlState::INVALID_TEXT_REPRESENTATION),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            classify_sql_state(&SqlState::SYNTAX_ERROR),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            classify_sql_state(&SqlState::UNDEFINED_COLUMN),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            classify_sql_state(&SqlState::CONNECTION_FAILURE),
            ErrorKind::Upstream
        );
        assert_eq!(
            classify_sql_state(&SqlState::INTERNAL_ERROR),
            ErrorKind::Upstream
        );
    }

    #[test]
    fn is_remote_uri_accepts_remote_schemes_case_insensitively_and_rejects_local_or_disallowed() {
        for remote in [
            "http://example.test/a.tif",
            "https://example.test/a.tif",
            "HTTP://example.test/a.tif",
            "Https://example.test/a.tif",
            "HTTPS://example.test/a.tif",
            "  https://example.test/trimmed.tif  ",
            "s3://bucket/key.tif",
            "S3://bucket/key.tif",
            "gs://bucket/key.tif",
            "GS://bucket/key.tif",
            "az://container/blob.tif",
            "AZ://container/blob.tif",
            "abfs://container/blob.tif",
            "abfss://container/blob.tif",
            "/vsicurl/http://example.test/a.tif",
            "/vsicurl/https://example.test/a.tif",
            "/vsicurl/HTTP://example.test/a.tif",
            "/vsicurl/Https://example.test/a.tif",
            "/vsis3/bucket/key.tif",
            "/vsigs/bucket/key.tif",
            "/vsiaz/container/blob.tif",
        ] {
            assert!(is_remote_uri(remote), "expected remote: {remote:?}");
        }

        for non_remote in [
            "",
            "   ",
            "relative/path.tif",
            "./local.tif",
            "../parent.tif",
            "/etc/passwd",
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "ftp://example.test/a.tif",
            "FTP://example.test/a.tif",
            "data:image/png;base64,AAAA",
            "/vsicurl/ftp://example.test/a.tif",
            "/vsicurl//etc/passwd",
            "/vsizip//tmp/archive.zip/a.tif",
            "/vsimem/a.tif",
        ] {
            assert!(!is_remote_uri(non_remote), "expected non-remote: {non_remote:?}");
        }
    }

    #[test]
    fn mosaic_item_asset_href_and_remote_policy_edge_cases() {
        // Without self_href: absolute URLs, /vsi*, and root paths work; relative paths return None.
        let mut item = MosaicItem {
            id: "item-1".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([
                ("https".into(), serde_json::json!({ "href": "https://cdn.test/a.tif" })),
                ("vsi".into(), serde_json::json!({ "href": "/vsis3/b/k.tif" })),
                ("file".into(), serde_json::json!({ "href": "file:///data/a.tif" })),
                ("root_local".into(), serde_json::json!({ "href": "/data/a.tif" })),
                ("rel_dot".into(), serde_json::json!({ "href": "./sub/a.tif" })),
                ("rel_plain".into(), serde_json::json!({ "href": "sub/a.tif" })),
                ("no_href".into(), serde_json::json!({ "type": "image/tiff" })),
                ("non_str_href".into(), serde_json::json!({ "href": 123 })),
            ]),
            self_href: None,
        };
        assert_eq!(item.asset_href("https").as_deref(), Some("https://cdn.test/a.tif"));
        assert_eq!(item.asset_href("vsi").as_deref(), Some("/vsis3/b/k.tif"));
        assert_eq!(item.asset_href("file").as_deref(), Some("file:///data/a.tif"));
        assert_eq!(item.asset_href("root_local").as_deref(), Some("/data/a.tif"));
        assert_eq!(item.asset_href("rel_dot"), None);
        assert_eq!(item.asset_href("rel_plain"), None);
        assert_eq!(item.asset_href("no_href"), None);
        assert_eq!(item.asset_href("non_str_href"), None);
        // No self_href => local policy allows local paths.
        assert!(item.check_asset_href_remote_policy("/data/a.tif").is_ok());
        assert!(item.check_asset_href_remote_policy("file:///data/a.tif").is_ok());

        // With remote self_href carrying query + fragment: stripped before resolving relative paths.
        item.self_href = Some("https://stac.test/col/items/item-1.json?token=abc#frag".into());
        assert_eq!(
            item.asset_href("rel_dot").as_deref(),
            Some("https://stac.test/col/items/sub/a.tif")
        );
        assert_eq!(
            item.asset_href("rel_plain").as_deref(),
            Some("https://stac.test/col/items/sub/a.tif")
        );
        assert_eq!(
            item.asset_href("root_local").as_deref(),
            Some("https://stac.test/data/a.tif")
        );

        // Origin-only self_href (no path slash after host) still resolves root-relative href.
        let mut origin_only = item.clone();
        origin_only.self_href = Some("https://stac.test".into());
        assert_eq!(
            origin_only.asset_href("root_local").as_deref(),
            Some("https://stac.test/data/a.tif")
        );

        // Remote policy rejects local, file://, and disallowed schemes when self_href is remote.
        for forbidden in [
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "/etc/passwd",
            "./local.tif",
            "ftp://example.test/a.tif",
        ] {
            let err = item.check_asset_href_remote_policy(forbidden).unwrap_err();
            assert!(matches!(err, PgStacError::ForbiddenLocalAsset(ref h) if h == forbidden));
            assert_eq!(err.kind(), ErrorKind::Forbidden);
        }
        // Remote policy allows supported remote hrefs (case-insensitive schemes).
        for allowed in [
            "https://cdn.test/a.tif",
            "HTTPS://cdn.test/a.tif",
            "HTTP://cdn.test/a.tif",
            "s3://bucket/a.tif",
            "S3://bucket/a.tif",
            "/vsicurl/https://cdn.test/a.tif",
            "/vsis3/bucket/a.tif",
        ] {
            assert!(item.check_asset_href_remote_policy(allowed).is_ok(), "{allowed}");
        }

        // Local self_href (file://) does NOT trigger remote policy rejection.
        let mut local_self = item;
        local_self.self_href = Some("file:///catalog/items/item-1.json".into());
        assert!(local_self.check_asset_href_remote_policy("file:///data/a.tif").is_ok());
        assert!(local_self.check_asset_href_remote_policy("/data/a.tif").is_ok());
    }

    #[test]
    fn mosaic_item_from_feature_links_bbox_and_to_json_edge_cases() {
        // Non-string id -> None.
        assert!(MosaicItem::from_feature(&serde_json::json!({ "id": 42 })).is_none());

        // Relative self link is ignored; non-self links are ignored; optional fields omitted in to_json.
        let item = MosaicItem::from_feature(&serde_json::json!({
            "id": "minimal",
            "bbox": [1.0, 2.0, "bad", 4.0],
            "links": [
                { "rel": "collection", "href": "https://stac.test/col" },
                { "rel": "self", "href": "./items/minimal.json" }
            ]
        }))
        .unwrap();
        assert_eq!(item.collection, None);
        assert_eq!(item.bbox, None);
        assert_eq!(item.self_href, None);
        assert!(item.assets.is_empty());
        let j = item.to_json();
        assert_eq!(j["id"], "minimal");
        assert!(j.get("bbox").is_none());
        assert!(j.get("collection").is_none());
        assert_eq!(j["assets"], serde_json::json!({}));

        // Absolute self link is captured.
        let with_self = MosaicItem::from_feature(&serde_json::json!({
            "id": "abs",
            "links": [
                { "rel": "parent", "href": "https://stac.test/col" },
                { "rel": "self", "href": "s3://bucket/items/abs.json" }
            ]
        }))
        .unwrap();
        assert_eq!(with_self.self_href.as_deref(), Some("s3://bucket/items/abs.json"));
    }

    #[test]
    fn sample_grid_for_image_and_jsonb_key_order_edge_cases() {
        // Zero dimensions return None.
        assert!(SampleGrid::for_image(0, 256, true).is_none());
        assert!(SampleGrid::for_image(256, 0, false).is_none());
        assert!(SampleGrid::for_image(0, 0, true).is_none());

        // Oversampling factor thresholds: 5x (<=819), 3x (<=1365), 1x (<=4096), None (>4096).
        assert_eq!(
            SampleGrid::for_image(1, 1, false),
            Some(SampleGrid { cols: 5, rows: 5, mercator_rows: false })
        );
        assert_eq!(
            SampleGrid::for_image(819, 100, true),
            Some(SampleGrid { cols: 4095, rows: 500, mercator_rows: true })
        );
        assert_eq!(
            SampleGrid::for_image(820, 100, true),
            Some(SampleGrid { cols: 2460, rows: 300, mercator_rows: true })
        );
        assert_eq!(
            SampleGrid::for_image(1365, 200, false),
            Some(SampleGrid { cols: 4095, rows: 600, mercator_rows: false })
        );
        assert_eq!(
            SampleGrid::for_image(1366, 200, false),
            Some(SampleGrid { cols: 1366, rows: 200, mercator_rows: false })
        );
        assert_eq!(
            SampleGrid::for_image(SampleGrid::MAX_SIDE, SampleGrid::MAX_SIDE, true),
            Some(SampleGrid {
                cols: SampleGrid::MAX_SIDE,
                rows: SampleGrid::MAX_SIDE,
                mercator_rows: true,
            })
        );
        assert!(SampleGrid::for_image(SampleGrid::MAX_SIDE + 1, 256, true).is_none());
        assert!(SampleGrid::for_image(256, SampleGrid::MAX_SIDE + 1, false).is_none());

        // jsonb_key_order edge cases: empty, single, equal-length bytewise, UTF-8 byte length, duplicates.
        let mut empty: Vec<String> = Vec::new();
        jsonb_key_order(&mut empty);
        assert!(empty.is_empty());

        let mut single = vec!["only".to_string()];
        jsonb_key_order(&mut single);
        assert_eq!(single, ["only"]);

        let mut mixed: Vec<String> = ["b", "a", "B", "aa", "a", "é", "zz"]
            .into_iter()
            .map(str::to_string)
            .collect();
        jsonb_key_order(&mut mixed);
        // Byte lengths: "B"(1), "a"(1), "a"(1), "b"(1), "aa"(2), "zz"(2), "é"(2 bytes: 0xC3 0xA9 > 'z'=0x7A)
        assert_eq!(mixed, ["B", "a", "a", "b", "aa", "zz", "é"]);
    }

    #[test]
    fn search_types_stats_debug_and_server_message() {
        let ord = SearchOrder {
            field: SearchField::Metadata("name".into()),
            descending: true,
        };
        assert_eq!(ord.clone(), ord);
        assert_eq!(Lookup::default(), Lookup::Configured);

        let stats = PgStacStats {
            pool_size: 4,
            pool_available: 3,
            pool_waiting: 1,
            cache_items: 2,
            cache_searches: 3,
            cache_collections: 5,
            cache_item_docs: 7,
            cache_plans: 11,
        };
        assert_eq!(stats.total_cache_entries(), 28);

        let cfg = PgStacConfig::from_lookup(&|k| match k {
            "PGHOST" => Some("127.0.0.1".into()),
            "PGPASSWORD" => Some("never-logged-pw".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let client = PgStac::new(cfg).unwrap();
        let dbg = format!("{client:?}");
        assert!(dbg.contains("PgStac"), "{dbg}");
        assert!(!dbg.contains("never-logged-pw"), "{dbg}");
        assert_eq!(client.stats().total_cache_entries(), 0);
        client.clear_caches();
        assert_eq!(client.stats().total_cache_entries(), 0);

        // server_message is None for non-server errors.
        assert_eq!(PgStacError::ReadOnly.server_message(), None);
        assert_eq!(PgStacError::Config("x".into()).server_message(), None);
        assert_eq!(PgStacError::Unavailable("x".into()).server_message(), None);
        assert_eq!(PgStacError::Shape("x".into()).server_message(), None);
        assert_eq!(PgStacError::ForbiddenLocalAsset("x".into()).server_message(), None);
        let parse_err = "port=bad".parse::<tokio_postgres::Config>().unwrap_err();
        assert_eq!(PgStacError::Db(parse_err).server_message(), None);
    }

    #[tokio::test]
    async fn issue_1704_ttl_cache_epoch_gates_singleflight_and_direct_fills_across_clear() {
        // 1. Singleflight path: pause loader A, clear(), run B on same key, release A last.
        //    Post-clear callers and cache must see B, never stale A.
        let cache =
            Arc::new(TtlCache::<String, &'static str, ()>::new(Duration::from_secs(60), 16).unwrap());
        let a_started = Arc::new(tokio::sync::Notify::new());
        let release_a = Arc::new(tokio::sync::Notify::new());

        let c_a = Arc::clone(&cache);
        let s_a = Arc::clone(&a_started);
        let r_a = Arc::clone(&release_a);
        let task_a = tokio::spawn(async move {
            c_a.get_or_try_init("k".into(), || {
                let s = Arc::clone(&s_a);
                let r = Arc::clone(&r_a);
                async move {
                    s.notify_one();
                    r.notified().await;
                    Ok("A")
                }
            })
            .await
            .unwrap()
        });

        a_started.notified().await;
        // Clear detaches A's in-flight slot and advances the epoch.
        cache.clear();

        // Post-clear loader B must NOT coalesce onto A and must publish B.
        let b_res = cache
            .get_or_try_init("k".into(), || async { Ok("B") })
            .await
            .unwrap();
        assert_eq!(b_res, "B");
        assert_eq!(cache.get("k"), Some("B"));

        // Release pre-clear loader A last: A completes for its own caller, but must NOT overwrite B.
        release_a.notify_one();
        assert_eq!(task_a.await.unwrap(), "A");
        assert_eq!(cache.get("k"), Some("B"));

        // 2. Direct get_with_epoch -> await -> put_if_epoch fill path:
        //    capture epoch for A, clear(), run B and put_if_epoch, release A last.
        let (hit_a, epoch_a) = cache.get_with_epoch("direct");
        assert!(hit_a.is_none());

        cache.clear();

        let (hit_b, epoch_b) = cache.get_with_epoch("direct");
        assert!(hit_b.is_none());
        assert_ne!(epoch_a, epoch_b);
        assert!(cache.put_if_epoch("direct".into(), "B", epoch_b));
        assert_eq!(cache.get("direct"), Some("B"));

        // Pre-clear A attempts to publish with stale epoch_a: must be rejected.
        assert!(!cache.put_if_epoch("direct".into(), "A", epoch_a));
        assert_eq!(cache.get("direct"), Some("B"));
    }

    #[test]
    fn issue_1704_typed_search_and_item_cache_namespaces_cannot_collide() {
        let cfg = PgStacConfig::from_lookup(&|k| match k {
            "PGHOST" => Some("127.0.0.1".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let pg = PgStac::new(cfg).unwrap();
        let searches = pg.searches.as_ref().unwrap();
        let items = pg.items.as_ref().unwrap();

        let rec_a = Arc::new(SearchRecord {
            hash: "compiled-hash".into(),
            search: serde_json::json!({ "collections": ["col-a"] }),
            where_clause: None,
            orderby: None,
            lastused: None,
            usecount: None,
            metadata: serde_json::json!({ "bounds": [-10.0, -10.0, 10.0, 10.0] }),
        });

        // 1. Lookup of "compile|k" as registered hash gives the same result (None) before and
        //    after warming compiled key "k".
        let reg_key = SearchCacheKey::RegisteredHash("compile|k".into());
        assert!(searches.get(&reg_key).is_none());

        let comp_key = SearchCacheKey::Compiled {
            key: "k".into(),
            canonical_search: canonical_json(&rec_a.search),
            canonical_metadata: canonical_json(&rec_a.metadata),
        };
        searches.put(comp_key.clone(), Arc::clone(&rec_a));
        assert_eq!(searches.get(&comp_key).as_deref(), Some(rec_a.as_ref()));
        assert!(
            searches.get(&reg_key).is_none(),
            "warming compiled key `k` must not populate registered hash `compile|k`"
        );

        // 2. Changing only metadata (e.g. bounds or render defaults) with the same caller key
        //    produces a distinct compiled SearchCacheKey.
        let meta_changed = serde_json::json!({ "bounds": [-20.0, -20.0, 20.0, 20.0] });
        let comp_key_bounds_changed = SearchCacheKey::Compiled {
            key: "k".into(),
            canonical_search: canonical_json(&rec_a.search),
            canonical_metadata: canonical_json(&meta_changed),
        };
        assert_ne!(comp_key, comp_key_bounds_changed);
        assert!(searches.get(&comp_key_bounds_changed).is_none());

        // 3. items_for_pixels (RegisteredPixels) and items_for_search_pixels (CompiledPixels)
        //    with identical hash, limits, grid, assets, and geometry cannot collide.
        let geom = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        });
        let limits = SearchLimits::default();
        let grid = SampleGrid::for_image(256, 256, true);
        let assets = vec!["visual".to_string()];

        let same_hash_rec = SearchRecord {
            hash: "same-hash".into(),
            search: serde_json::json!({ "collections": ["col-a"] }),
            where_clause: Some("collection = 'col-a'".into()),
            orderby: Some("datetime DESC, id DESC".into()),
            lastused: None,
            usecount: None,
            metadata: serde_json::json!({}),
        };
        let reg_pixels_key = ItemCacheKey::for_registered(
            ItemCacheNamespace::RegisteredPixels,
            "same-hash",
            limits,
            grid,
            &assets,
            &geom,
        );
        let comp_pixels_key = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledPixels,
            &same_hash_rec,
            limits,
            grid,
            &assets,
            &geom,
        );
        assert_ne!(reg_pixels_key, comp_pixels_key);

        let reg_items = Arc::new(vec![MosaicItem {
            id: "from-registered".into(),
            collection: None,
            bbox: None,
            assets: Default::default(),
            self_href: None,
        }]);
        let comp_items = Arc::new(vec![MosaicItem {
            id: "from-compiled".into(),
            collection: None,
            bbox: None,
            assets: Default::default(),
            self_href: None,
        }]);
        items.put(reg_pixels_key.clone(), Arc::clone(&reg_items));
        items.put(comp_pixels_key.clone(), Arc::clone(&comp_items));
        assert_eq!(items.get(&reg_pixels_key).unwrap()[0].id, "from-registered");
        assert_eq!(items.get(&comp_pixels_key).unwrap()[0].id, "from-compiled");

        // RegisteredGeometry and CompiledGeometry also stay disjoint even with a "ref|" prefix.
        let reg_geom_key = ItemCacheKey::for_registered(
            ItemCacheNamespace::RegisteredGeometry,
            "ref|same-hash",
            limits,
            None,
            &[],
            &geom,
        );
        let comp_geom_key = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledGeometry,
            &same_hash_rec,
            limits,
            None,
            &[],
            &geom,
        );
        assert_ne!(reg_geom_key, comp_geom_key);
    }

    #[test]
    fn issue_1704_w2_compiled_item_cache_keys_include_where_clause_and_orderby() {
        let cfg = PgStacConfig::from_lookup(&|k| match k {
            "PGHOST" => Some("127.0.0.1".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let pg = PgStac::new(cfg).unwrap();
        let items = pg.items.as_ref().unwrap();

        let geom = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        });
        let limits = SearchLimits::default();
        let grid = SampleGrid::for_image(256, 256, true);
        let assets = vec!["visual".to_string()];

        let rec_desc = SearchRecord {
            hash: "shared-hash".into(),
            search: serde_json::json!({ "collections": ["col-a"] }),
            where_clause: Some("collection = 'col-a'".into()),
            orderby: Some("datetime DESC, id DESC".into()),
            lastused: None,
            usecount: None,
            metadata: serde_json::json!({}),
        };
        let rec_asc = SearchRecord {
            orderby: Some("datetime ASC, id ASC".into()),
            ..rec_desc.clone()
        };
        let rec_other_where = SearchRecord {
            where_clause: Some("collection = 'col-b'".into()),
            ..rec_desc.clone()
        };

        // CompiledGeometry: same hash with different orderby or where_clause produce distinct keys.
        let geom_desc = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledGeometry,
            &rec_desc,
            limits,
            None,
            &[],
            &geom,
        );
        let geom_asc = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledGeometry,
            &rec_asc,
            limits,
            None,
            &[],
            &geom,
        );
        let geom_where = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledGeometry,
            &rec_other_where,
            limits,
            None,
            &[],
            &geom,
        );
        assert_ne!(geom_desc, geom_asc);
        assert_ne!(geom_desc, geom_where);
        assert_ne!(geom_asc, geom_where);

        // CompiledPixels: same hash with different orderby or where_clause produce distinct keys.
        let pix_desc = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledPixels,
            &rec_desc,
            limits,
            grid,
            &assets,
            &geom,
        );
        let pix_asc = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledPixels,
            &rec_asc,
            limits,
            grid,
            &assets,
            &geom,
        );
        let pix_where = ItemCacheKey::for_compiled(
            ItemCacheNamespace::CompiledPixels,
            &rec_other_where,
            limits,
            grid,
            &assets,
            &geom,
        );
        assert_ne!(pix_desc, pix_asc);
        assert_ne!(pix_desc, pix_where);
        assert_ne!(pix_asc, pix_where);

        let make_rows = |ids: &[&str]| {
            Arc::new(
                ids.iter()
                    .map(|id| MosaicItem {
                        id: (*id).into(),
                        collection: None,
                        bbox: None,
                        assets: Default::default(),
                        self_href: None,
                    })
                    .collect::<Vec<_>>(),
            )
        };

        items.put(geom_desc.clone(), make_rows(&["new", "old"]));
        items.put(geom_asc.clone(), make_rows(&["old", "new"]));
        items.put(geom_where.clone(), make_rows(&["col-b-1"]));
        assert_eq!(items.get(&geom_desc).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["new", "old"]);
        assert_eq!(items.get(&geom_asc).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["old", "new"]);
        assert_eq!(items.get(&geom_where).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["col-b-1"]);

        items.put(pix_desc.clone(), make_rows(&["p-new", "p-old"]));
        items.put(pix_asc.clone(), make_rows(&["p-old", "p-new"]));
        items.put(pix_where.clone(), make_rows(&["p-col-b-1"]));
        assert_eq!(items.get(&pix_desc).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["p-new", "p-old"]);
        assert_eq!(items.get(&pix_asc).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["p-old", "p-new"]);
        assert_eq!(items.get(&pix_where).unwrap().iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), vec!["p-col-b-1"]);
    }

    #[test]
    fn issue_1704_lean_checked_recovers_from_transient_sql_errors_and_latches_permanent() {
        use tokio_postgres::error::SqlState;

        let new_pg = || {
            let cfg = PgStacConfig::from_lookup(&|k| match k {
                "PGHOST" => Some("127.0.0.1".into()),
                _ => None,
            })
            .unwrap()
            .unwrap();
            PgStac::new(cfg).unwrap()
        };

        // 1. Transient server & transport errors must NOT permanently latch lean_checked = false.
        let pg = new_pg();
        for transient in [
            SqlState::QUERY_CANCELED,
            SqlState::ADMIN_SHUTDOWN,
            SqlState::CRASH_SHUTDOWN,
            SqlState::CANNOT_CONNECT_NOW,
            SqlState::T_R_SERIALIZATION_FAILURE,
            SqlState::T_R_DEADLOCK_DETECTED,
            SqlState::TOO_MANY_CONNECTIONS,
            SqlState::CONNECTION_FAILURE,
        ] {
            assert!(!lean_version_sql_state_is_permanent(&transient), "{transient:?}");
            assert!(!pg.apply_lean_version_probe(Err(LeanProbeFailure::SqlState(&transient))));
            assert_eq!(pg.lean_checked.get(), None, "{transient:?} must not latch lean_checked");
        }
        assert!(!pg.apply_lean_version_probe(Err(LeanProbeFailure::Transient)));
        assert_eq!(pg.lean_checked.get(), None);

        // Once the transient failure clears, a valid pgSTAC version enables and latches lean path.
        assert!(pg.apply_lean_version_probe(Ok("0.10.0")));
        assert_eq!(pg.lean_checked.get(), Some(&true));

        // 2. Permanent server errors (missing function/object/schema, insufficient privilege, etc.)
        // MUST latch false.
        for permanent in [
            SqlState::INSUFFICIENT_PRIVILEGE,
            SqlState::UNDEFINED_FUNCTION,
            SqlState::UNDEFINED_TABLE,
            SqlState::UNDEFINED_COLUMN,
            SqlState::UNDEFINED_OBJECT,
            SqlState::INVALID_SCHEMA_NAME,
        ] {
            assert!(lean_version_sql_state_is_permanent(&permanent), "{permanent:?}");
            let pg_perm = new_pg();
            assert!(!pg_perm.apply_lean_version_probe(Err(LeanProbeFailure::SqlState(&permanent))));
            assert_eq!(
                pg_perm.lean_checked.get(),
                Some(&false),
                "{permanent:?} must permanently latch lean_checked = false"
            );
            // Subsequent probe stays latched false.
            assert!(!pg_perm.apply_lean_version_probe(Ok("0.10.0")));
        }

        // Shape error also latches false.
        let pg_shape = new_pg();
        assert!(!pg_shape.apply_lean_version_probe(Err(LeanProbeFailure::Shape)));
        assert_eq!(pg_shape.lean_checked.get(), Some(&false));
    }

    #[test]
    fn issue_1704_asset_href_resolves_host_only_nested_root_object_store_and_local_bases() {
        let make = |self_href: Option<&str>, href: &str| MosaicItem {
            id: "i1".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([("a".into(), serde_json::json!({ "href": href }))]),
            self_href: self_href.map(str::to_string),
        };

        // 1. Host-only HTTP(S) URL: must NOT corrupt into "https://tile.tif".
        assert_eq!(
            make(Some("https://catalog.example"), "tile.tif").asset_href("a").as_deref(),
            Some("https://catalog.example/tile.tif")
        );
        assert_eq!(
            make(Some("https://catalog.example"), "./sub/tile.tif").asset_href("a").as_deref(),
            Some("https://catalog.example/sub/tile.tif")
        );
        assert_eq!(
            make(Some("https://catalog.example/"), "tile.tif").asset_href("a").as_deref(),
            Some("https://catalog.example/tile.tif")
        );

        // 2. Nested HTTP(S) URL with ../ and query/fragment preservation.
        assert_eq!(
            make(Some("https://catalog.example/a/b/item.json?sig=old"), "../c/tile.tif?v=2#f")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/a/c/tile.tif?v=2#f")
        );
        assert_eq!(
            make(Some("https://catalog.example/a/item.json"), "../../../../tile.tif")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/tile.tif")
        );

        // 3. Root-relative href against HTTP(S) base.
        assert_eq!(
            make(Some("https://catalog.example/a/b/item.json"), "/x/y/../z.tif")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/x/z.tif")
        );

        // 4. Object-store URIs (s3://, gs://, az://): nested, bucket-only, ../, and root-relative.
        assert_eq!(
            make(Some("s3://bucket/dir/sub/item.json"), "../tile.tif").asset_href("a").as_deref(),
            Some("s3://bucket/dir/tile.tif")
        );
        assert_eq!(
            make(Some("s3://bucket"), "tile.tif").asset_href("a").as_deref(),
            Some("s3://bucket/tile.tif")
        );
        assert_eq!(
            make(Some("gs://bucket/prefix/item.json"), "/top/tile.tif").asset_href("a").as_deref(),
            Some("gs://bucket/top/tile.tif")
        );
        assert_eq!(
            make(Some("az://container/a/b/item.json"), "../../c.tif").asset_href("a").as_deref(),
            Some("az://container/c.tif")
        );

        // 5. Local filesystem base (both plain absolute path and file:// URI).
        assert_eq!(
            make(Some("/mnt/stac/col/item.json"), "../data/tile.tif").asset_href("a").as_deref(),
            Some("/mnt/stac/data/tile.tif")
        );
        assert_eq!(
            make(Some("/mnt/stac/col/item.json"), "/abs/tile.tif").asset_href("a").as_deref(),
            Some("/abs/tile.tif")
        );
        assert_eq!(
            make(Some("file:///mnt/stac/col/item.json"), "../data/tile.tif")
                .asset_href("a")
                .as_deref(),
            Some("file:///mnt/stac/data/tile.tif")
        );
        assert_eq!(
            make(Some("file:///mnt/stac/col/item.json"), "/abs/tile.tif")
                .asset_href("a")
                .as_deref(),
            Some("file:///abs/tile.tif")
        );
    }

    #[test]
    fn issue_1704_w2_malformed_remote_self_link_fails_closed_and_mixed_case_enforces_policy() {
        // 1. Malformed remote `self` links must NOT be discarded as `None` (which would let
        //    the no-base branch accept a root-relative asset like `/etc/passwd` as local).
        for bad_remote in [
            "https:///bad/item.json",
            "HTTP:///bad/item.json",
            "Https://",
            "s3:///missing-bucket/item.json",
            "S3://",
            "/vsicurl/https://example.com/item.json",
        ] {
            let item = MosaicItem::from_feature(&serde_json::json!({
                "id": "malformed-remote",
                "links": [{ "rel": "self", "href": bad_remote }],
                "assets": {
                    "root_rel": { "href": "/etc/passwd" },
                    "rel": { "href": "tile.tif" },
                    "file_abs": { "href": "file:///etc/passwd" }
                }
            }))
            .unwrap();
            assert_eq!(
                item.self_href.as_deref(),
                Some(bad_remote),
                "malformed remote self link must be preserved: {bad_remote}"
            );
            assert!(
                matches!(item.self_href_state(), SelfHrefState::InvalidRemote(_)),
                "expected InvalidRemote for {bad_remote}"
            );
            assert_eq!(
                item.asset_href("root_rel"),
                None,
                "root-relative asset must fail closed on malformed remote self link {bad_remote}"
            );
            assert_eq!(
                item.asset_href("rel"),
                None,
                "relative asset must fail closed on malformed remote self link {bad_remote}"
            );
            assert!(
                matches!(
                    item.check_asset_href_remote_policy("/etc/passwd"),
                    Err(PgStacError::ForbiddenLocalAsset(_))
                ),
                "malformed remote self link {bad_remote} must reject local path"
            );
            let file_abs = item.asset_href("file_abs").unwrap();
            assert!(
                matches!(
                    item.check_asset_href_remote_policy(&file_abs),
                    Err(PgStacError::ForbiddenLocalAsset(_))
                ),
                "malformed remote self link {bad_remote} must reject file:// asset"
            );
        }

        // 2. Mixed-case `HTTP://example.com/...` and `Https://example.com/...` use the same
        //    case-insensitive scheme classifier for both base resolution and remote SSRF policy.
        for mixed_base in [
            "HTTP://example.com/stac/col/items/item-1.json",
            "Https://example.com/stac/col/items/item-1.json",
        ] {
            let item = MosaicItem::from_feature(&serde_json::json!({
                "id": "mixed-case",
                "links": [{ "rel": "self", "href": mixed_base }],
                "assets": {
                    "root_rel": { "href": "/tiles/1.tif" },
                    "rel": { "href": "band.tif" },
                    "local_file": { "href": "file:///etc/passwd" }
                }
            }))
            .unwrap();
            let resolved_root = item.asset_href("root_rel").unwrap();
            assert!(resolved_root.ends_with("://example.com/tiles/1.tif"), "{resolved_root}");
            assert!(item.check_asset_href_remote_policy(&resolved_root).is_ok());

            let resolved_rel = item.asset_href("rel").unwrap();
            assert!(
                resolved_rel.ends_with("://example.com/stac/col/items/band.tif"),
                "{resolved_rel}"
            );
            assert!(item.check_asset_href_remote_policy(&resolved_rel).is_ok());

            assert!(matches!(
                item.check_asset_href_remote_policy("file:///etc/passwd"),
                Err(PgStacError::ForbiddenLocalAsset(_))
            ));
            assert!(matches!(
                item.check_asset_href_remote_policy("/etc/passwd"),
                Err(PgStacError::ForbiddenLocalAsset(_))
            ));
        }
    }

    #[test]
    fn issue_1704_w2_uri_resolution_preserves_empty_segments_and_query_only_refs() {
        let make = |self_href: &str, href: &str| MosaicItem {
            id: "i1".into(),
            collection: None,
            bbox: None,
            assets: BTreeMap::from([("a".into(), serde_json::json!({ "href": href }))]),
            self_href: Some(self_href.into()),
        };

        // Empty path segments are significant (e.g. S3/GCS/HTTP keys with `//`) and must not be dropped.
        assert_eq!(
            make("https://catalog.example/a/b/item.json", "qa//mask.tif")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/a/b/qa//mask.tif")
        );
        assert_eq!(
            make("https://catalog.example/a/b/item.json", "/qa//mask.tif")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/qa//mask.tif")
        );
        assert_eq!(
            make("s3://bucket/a//b/item.json", "qa//mask.tif")
                .asset_href("a")
                .as_deref(),
            Some("s3://bucket/a//b/qa//mask.tif")
        );
        assert_eq!(
            make("/mnt/stac/a/item.json", "qa//mask.tif").asset_href("a").as_deref(),
            Some("/mnt/stac/a/qa//mask.tif")
        );

        // Query-only references (`?token=1`) resolve against the base resource itself (RFC 3986
        // Section 5.2.2), NOT against the enclosing directory.
        assert_eq!(
            make("https://catalog.example/a/b/item.json", "?token=1")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/a/b/item.json?token=1")
        );
        assert_eq!(
            make("https://catalog.example/a/b/item.json?old=0#oldfrag", "?token=1")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/a/b/item.json?token=1")
        );
        assert_eq!(
            make("s3://bucket/dir/item.json", "?token=1").asset_href("a").as_deref(),
            Some("s3://bucket/dir/item.json?token=1")
        );
        assert_eq!(
            make("/mnt/stac/col/item.json", "?token=1").asset_href("a").as_deref(),
            Some("/mnt/stac/col/item.json?token=1")
        );
        // Fragment-only reference preserves base path and base query.
        assert_eq!(
            make("https://catalog.example/a/b/item.json?sig=abc", "#band1")
                .asset_href("a")
                .as_deref(),
            Some("https://catalog.example/a/b/item.json?sig=abc#band1")
        );
    }

    #[tokio::test]
    async fn ttl_cache_clear_detaches_inflight_and_blocks_stale_v1_publish_1663() {
        let cache =
            Arc::new(TtlCache::<String, String, PgStacError>::new(Duration::from_secs(60), 16).unwrap());
        let v1_started = Arc::new(tokio::sync::Notify::new());
        let v1_release = Arc::new(tokio::sync::Notify::new());

        let c1 = Arc::clone(&cache);
        let s1 = Arc::clone(&v1_started);
        let r1 = Arc::clone(&v1_release);
        let h_v1 = tokio::spawn(async move {
            c1.get_or_try_init_opt("k".into(), move || {
                let s1 = Arc::clone(&s1);
                let r1 = Arc::clone(&r1);
                async move {
                    s1.notify_one();
                    r1.notified().await;
                    Ok(Some("v1".to_string()))
                }
            })
            .await
            .unwrap()
        });

        v1_started.notified().await;
        // Pre-clear follower enrolls on v1's flight.
        let c_wait = Arc::clone(&cache);
        let h_wait = tokio::spawn(async move {
            c_wait
                .get_or_try_init_opt("k".into(), || async { Ok(Some("unexpected".to_string())) })
                .await
                .unwrap()
        });
        tokio::task::yield_now().await;

        // Clear detaches v1's flight; post-clear v2 must NOT join v1 and publishes v2.
        cache.clear();
        let v2 = cache
            .get_or_try_init_opt("k".into(), || async { Ok(Some("v2".to_string())) })
            .await
            .unwrap();
        assert_eq!(v2.as_deref(), Some("v2"));

        // Release v1 last: both v1 and its pre-clear waiter receive v1 without hanging,
        // and the cached value remains v2.
        v1_release.notify_one();
        assert_eq!(h_v1.await.unwrap().as_deref(), Some("v1"));
        assert_eq!(
            tokio::time::timeout(Duration::from_millis(200), h_wait)
                .await
                .expect("pre-clear waiter must wake")
                .unwrap()
                .as_deref(),
            Some("v1")
        );
        assert_eq!(cache.get("k").as_deref(), Some("v2"));
    }

    #[tokio::test]
    async fn cancel_aware_manager_retires_abandoned_connection_and_reuses_clean_one() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::{Context, Poll, Waker};

        #[derive(Default)]
        struct FakeManager {
            created: AtomicUsize,
            recycled: AtomicUsize,
            detached: AtomicUsize,
        }

        impl deadpool::managed::Manager for FakeManager {
            type Type = usize;
            type Error = std::convert::Infallible;

            async fn create(&self) -> Result<usize, Self::Error> {
                Ok(self.created.fetch_add(1, Ordering::Relaxed) + 1)
            }

            async fn recycle(
                &self,
                _obj: &mut usize,
                _metrics: &deadpool::managed::Metrics,
            ) -> deadpool::managed::RecycleResult<Self::Error> {
                self.recycled.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }

            fn detach(&self, _obj: &mut usize) {
                self.detached.fetch_add(1, Ordering::Relaxed);
            }
        }

        let pool: deadpool::managed::Pool<CancelAwareManager<FakeManager>> =
            deadpool::managed::Pool::builder(CancelAwareManager::new(FakeManager::default()))
                .max_size(1)
                .runtime(Runtime::Tokio1)
                .build()
                .unwrap();

        // Simulate a request that checks out conn #1, marks it in-flight, and is dropped
        // mid-await before calling `mark_clean()`.
        let pool_c = pool.clone();
        let mut fut = Box::pin(async move {
            let mut conn = pool_c.get().await.unwrap();
            conn.abandoned = true;
            assert_eq!(**conn, 1);
            std::future::pending::<()>().await;
            conn.mark_clean();
        });
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        drop(fut);

        // Next borrower must NOT receive conn #1; `CancelAwareManager::recycle` rejects it,
        // invokes `detach` on the inner manager, and opens fresh conn #2.
        {
            let mut conn = pool.get().await.unwrap();
            conn.abandoned = true;
            assert_eq!(**conn, 2);
            assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
            assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 0);
            conn.mark_clean();
        }

        // Clean checkout returns conn #2 to the pool and reuses it via inner `recycle`.
        {
            let mut conn = pool.get().await.unwrap();
            conn.abandoned = true;
            assert_eq!(**conn, 2);
            assert_eq!(pool.manager().inner.created.load(Ordering::Relaxed), 2);
            assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
            assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 1);
            // Simulate an ordinary SQL error returning from the query block: `mark_clean()`
            // still runs so the healthy connection is NOT retired on normal errors.
            let res: Result<(), &'static str> = async { Err("bad cql") }.await;
            conn.mark_clean();
            assert!(res.is_err());
        }

        // Next checkout still reuses conn #2 after the ordinary error return.
        {
            let conn = pool.get().await.unwrap();
            assert_eq!(**conn, 2);
            assert_eq!(pool.manager().inner.created.load(Ordering::Relaxed), 2);
            assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
            assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 2);
        }
    }
}
