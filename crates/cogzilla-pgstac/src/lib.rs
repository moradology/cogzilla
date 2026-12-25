#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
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
//! - [`PgStac::search_catalog`] builds a single-asset [`PgStacSearchCatalog`] snapshot for
//!   spatial queries against the ordered results of a registered search.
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

mod catalog;
pub use catalog::PgStacSearchCatalog;

mod config;
mod coverage;
mod lean;
mod tls;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deadpool_postgres::{Manager, ManagerConfig, RecyclingMethod, Runtime};
use parking_lot::{Mutex, RwLock};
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

pub use cogzilla_rt::ErrorKind;

/// Failures configuring the client, executing a search or interpreting a database response.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PgStacError {
    /// Invalid client configuration.
    #[error("database configuration: {0}")]
    Config(String),
    /// The pool could not provide a connection.
    #[error("database unavailable: {0}")]
    Unavailable(String),
    /// PostgreSQL rejected the operation or the connection failed.
    #[error("database error: {0}")]
    Db(#[from] tokio_postgres::Error),
    /// A [`PgStacError::Db`] shared by concurrent requests coalesced onto one query. It
    /// reports the same [`kind`](Self::kind), [`server_message`](Self::server_message),
    /// message and source as the error it shares.
    #[error("database error: {0}")]
    SharedDb(#[source] Arc<tokio_postgres::Error>),
    /// A write was requested on a read-only database.
    #[error("pgSTAC is in read-only mode, so searches cannot be registered")]
    ReadOnly,
    /// The returned data could not be interpreted as a pgSTAC result.
    #[error("unexpected pgSTAC result: {0}")]
    Shape(String),
    /// An item with a remote self link referenced a local asset.
    #[error("remote pgSTAC item forbidden from referencing local href {0:?}")]
    ForbiddenLocalAsset(String),
}

/// Whether `code` says the database is not set up for pgSTAC (no `pgstac` schema on the
/// `search_path`, a missing table or function) rather than that the request was bad.
fn is_deployment_fault(code: &tokio_postgres::error::SqlState) -> bool {
    use tokio_postgres::error::SqlState;
    matches!(
        *code,
        SqlState::UNDEFINED_TABLE
            | SqlState::UNDEFINED_FUNCTION
            | SqlState::UNDEFINED_OBJECT
            | SqlState::INVALID_SCHEMA_NAME
    )
}

fn classify_sql_state(code: &tokio_postgres::error::SqlState) -> ErrorKind {
    use tokio_postgres::error::SqlState;
    match *code {
        _ if is_deployment_fault(code) => ErrorKind::Upstream,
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

/// A pool checkout failure as an error. A connect-time failure (refused, bad auth, `pg_hba`)
/// is an outage; its detail is never echoed to the client.
pub(crate) fn map_pool_error(
    e: deadpool::managed::PoolError<tokio_postgres::Error>,
) -> PgStacError {
    match e {
        deadpool::managed::PoolError::Backend(e) => {
            tracing::debug!(error = %e, "pgSTAC connect failed");
            PgStacError::Unavailable("database connection failed".into())
        }
        other => PgStacError::Unavailable(other.to_string()),
    }
}

/// Whether a failed lean lookup may be retried on the reference path. Not after a timeout
/// or a transport failure (no server error): the reference path would only wait again.
pub(crate) fn lean_failure_allows_fallback(e: &PgStacError) -> bool {
    let transport =
        matches!(e, PgStacError::Db(_) | PgStacError::SharedDb(_)) && e.as_db_error().is_none();
    e.kind() != ErrorKind::Timeout && !transport
}

impl PgStacError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Config(_) => ErrorKind::InvalidInput,
            Self::Unavailable(_) => ErrorKind::Upstream,
            Self::Db(_) | Self::SharedDb(_) => match self.as_db_error() {
                Some(db) => classify_sql_state(db.code()),
                None => ErrorKind::Upstream,
            },
            Self::ReadOnly | Self::ForbiddenLocalAsset(_) => ErrorKind::Forbidden,
            Self::Shape(_) => ErrorKind::Corrupt,
        }
    }

    /// The message Postgres itself raised, when the failure came from the server (a bad
    /// filter, an unknown queryable). These describe the request, not the deployment, so
    /// a fault in the deployment (a missing schema, table or function) has none.
    pub fn server_message(&self) -> Option<&str> {
        self.as_db_error()
            .filter(|d| !is_deployment_fault(d.code()))
            .map(|d| d.message())
    }

    /// The error Postgres raised, plain or shared between coalesced requests.
    fn as_db_error(&self) -> Option<&tokio_postgres::error::DbError> {
        match self {
            Self::Db(e) => e.as_db_error(),
            Self::SharedDb(e) => e.as_db_error(),
            _ => None,
        }
    }
}

/// Order object keys the way Postgres `jsonb` does: shorter keys first, then bytewise.
/// A list built from a `jsonb` object's keys has to keep this order to hash the same.
pub fn jsonb_key_order(keys: &mut [String]) {
    keys.sort_by(|a, b| {
        a.len()
            .cmp(&b.len())
            .then_with(|| a.as_bytes().cmp(b.as_bytes()))
    });
}

/// One row of `pgstac.searches`.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRecord {
    /// Registered search identifier.
    pub hash: String,
    /// STAC search parameters.
    pub search: Value,
    /// pgSTAC's compiled SQL filter. Stored only by some pgSTAC versions.
    pub where_clause: Option<String>,
    /// pgSTAC's compiled `ORDER BY`. Stored only by some pgSTAC versions.
    pub orderby: Option<String>,
    /// UTC timestamp formatted as RFC 3339 with microseconds (e.g. `2026-11-24T05:34:04.949443Z`).
    pub lastused: Option<String>,
    /// Recorded number of uses, when available.
    pub usecount: Option<i64>,
    /// Application metadata associated with the search.
    pub metadata: Value,
}

/// Execution limits passed to pgSTAC's `geojsonsearch` and lean lookup paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SearchLimits {
    /// Maximum number of candidate items to examine.
    pub scan_limit: i32,
    /// Maximum number of items to return.
    pub items_limit: i32,
    /// Time budget for the search, in seconds.
    pub time_limit_secs: i32,
    /// Stop once earlier items cover the query geometry.
    pub exitwhenfull: bool,
    /// Skip items whose footprint is already covered.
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
    /// STAC item identifier.
    pub id: String,
    /// Owning STAC collection, when supplied.
    pub collection: Option<String>,
    /// WGS84 bounds in west, south, east, north order.
    pub bbox: Option<[f64; 4]>,
    /// Asset key to the asset object exactly as pgSTAC returned it.
    pub assets: BTreeMap<String, Value>,
    /// The item's `self` link, which its relative asset hrefs are relative to.
    pub self_href: Option<String>,
}

pub use cogzilla_rt::uri::is_remote_uri;
pub(crate) use cogzilla_rt::uri::{
    UriBase as AssetBase, classify_uri_base as classify_asset_base, href_is_absolute,
    resolve_against_base,
};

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
                    links
                        .iter()
                        .find(|l| l.get("rel").and_then(Value::as_str) == Some("self"))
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
        resolve_against_base(base_kind, href).map(Into::into)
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
            Value::Object(
                self.assets
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ),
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
    /// Sort by the most recent use.
    LastUsed,
    /// Sort by the recorded number of uses.
    UseCount,
    /// Sort by the named search metadata property.
    Metadata(String),
}

/// One term of the order of a list of searches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOrder {
    /// Field used for ordering.
    pub field: SearchField,
    /// Order larger values first.
    pub descending: bool,
}

/// The `ORDER BY` of a page of searches. Metadata keys are parameters numbered from
/// `params_before + 1` in the order they appear. `hash`, the primary key, always ends the
/// order, so `LIMIT`/`OFFSET` pages neither repeat nor skip rows that tie on the rest.
fn searches_order_by(order: &[SearchOrder], params_before: usize) -> String {
    let mut next = params_before;
    let mut terms: Vec<String> = order
        .iter()
        .map(|term| {
            let column = match &term.field {
                SearchField::LastUsed => "lastused".to_string(),
                SearchField::UseCount => "usecount".to_string(),
                SearchField::Metadata(_) => {
                    next += 1;
                    format!("metadata->>(${next}::text)")
                }
            };
            format!("{column} {}", if term.descending { "DESC" } else { "ASC" })
        })
        .collect();
    terms.push("hash ASC".into());
    format!("ORDER BY {}", terms.join(", "))
}

trait ShareableError: Send + Sync + 'static {
    /// The form of a leader's error that both the leader and its waiters receive. Errors
    /// that cannot be cloned are moved behind an `Arc` here, so waiters see the same error.
    fn into_shareable(self) -> Self
    where
        Self: Sized,
    {
        self
    }
    fn share_for_waiter(&self) -> Self;
}

impl ShareableError for PgStacError {
    fn into_shareable(self) -> Self {
        match self {
            Self::Db(e) => Self::SharedDb(Arc::new(e)),
            other => other,
        }
    }

    fn share_for_waiter(&self) -> Self {
        match self {
            Self::Config(s) => Self::Config(s.clone()),
            Self::Unavailable(s) => Self::Unavailable(s.clone()),
            // Unreachable from the single-flight path, which shares `into_shareable` output.
            Self::Db(e) => Self::Unavailable(format!("coalesced query failed: {e}")),
            Self::SharedDb(e) => Self::SharedDb(Arc::clone(e)),
            Self::ReadOnly => Self::ReadOnly,
            Self::Shape(s) => Self::Shape(s.clone()),
            Self::ForbiddenLocalAsset(s) => Self::ForbiddenLocalAsset(s.clone()),
        }
    }
}

struct TtlEntry<V> {
    inserted_at: Instant,
    last_used_seq: u64,
    value: V,
}

type FlightOutcome<V, E> = Option<Result<Option<V>, E>>;

struct TtlCacheState<K, V, E> {
    entries: std::collections::HashMap<K, TtlEntry<V>>,
    in_flight: std::collections::HashMap<K, tokio::sync::watch::Receiver<FlightOutcome<V, E>>>,
    access_seq: u64,
}

impl<K, V, E> Default for TtlCacheState<K, V, E> {
    fn default() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            in_flight: std::collections::HashMap::new(),
            access_seq: 0,
        }
    }
}

/// Drop guard that removes a singleflight key before closing its `watch` channel so waiting
/// followers wake on closure and can elect a new leader if the leader future is cancelled.
struct InFlightGuard<'a, K: Eq + std::hash::Hash, V, E> {
    state: &'a Mutex<TtlCacheState<K, V, E>>,
    key: K,
    tx: Option<tokio::sync::watch::Sender<FlightOutcome<V, E>>>,
}

impl<K: Eq + std::hash::Hash, V, E> InFlightGuard<'_, K, V, E> {
    fn finish(mut self, outcome: Result<Option<V>, E>) {
        self.state.lock().in_flight.remove(&self.key);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Some(outcome));
        }
    }
}

impl<K: Eq + std::hash::Hash, V, E> Drop for InFlightGuard<'_, K, V, E> {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            // Remove the in-flight entry BEFORE dropping `tx` so followers waking on channel
            // closure see an empty slot and can elect a new leader.
            self.state.lock().in_flight.remove(&self.key);
            drop(tx);
        }
    }
}

/// A bounded, time-limited LRU memo with per-key async singleflight, standing in for
/// titiler-pgstac's `TTLCache` so repeated or concurrent requests for a tile do not stampede
/// Postgres. Whole-cache invalidation is handled by atomically swapping [`CacheSet`].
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

    #[cfg(test)]
    fn from_config(config: &PgStacConfig) -> Option<Self> {
        if config.cache_disabled {
            return None;
        }
        Self::new(
            Duration::from_secs(config.cache_ttl_secs),
            config.cache_max_entries,
        )
    }

    fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        self.get_locked(&mut self.state.lock(), key)
    }

    fn get_locked<Q>(&self, st: &mut TtlCacheState<K, V, E>, key: &Q) -> Option<V>
    where
        K: std::borrow::Borrow<Q>,
        Q: Eq + std::hash::Hash + ?Sized,
    {
        let next_seq = st.access_seq.wrapping_add(1);
        match st.entries.get_mut(key) {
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
        }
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
            st.entries
                .retain(|_, entry| entry.inserted_at.elapsed() < ttl);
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
        st.entries.insert(
            key,
            TtlEntry {
                inserted_at: now,
                last_used_seq: seq,
                value,
            },
        );
    }

    fn put(&self, key: K, value: V) {
        let mut st = self.state.lock();
        self.put_locked(&mut st, key, value);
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
    /// promotes to leader and retries.
    async fn get_or_try_init_opt<F, Fut>(&self, key: K, mut load: F) -> Result<Option<V>, E>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Option<V>, E>>,
    {
        loop {
            let wait_or_lead = {
                let mut st = self.state.lock();
                if let Some(value) = self.get_locked(&mut st, &key) {
                    return Ok(Some(value));
                }
                if let Some(existing) = st.in_flight.get(&key) {
                    Err(existing.clone())
                } else {
                    let (tx, rx) = tokio::sync::watch::channel(None);
                    st.in_flight.insert(key.clone(), rx);
                    Ok(tx)
                }
            };
            match wait_or_lead {
                Ok(tx) => {
                    let guard = InFlightGuard {
                        state: &self.state,
                        key: key.clone(),
                        tx: Some(tx),
                    };
                    match load().await {
                        Ok(Some(value)) => {
                            {
                                let mut st = self.state.lock();
                                self.put_locked(&mut st, key, value.clone());
                            }
                            guard.finish(Ok(Some(value.clone())));
                            return Ok(Some(value));
                        }
                        Ok(None) => {
                            guard.finish(Ok(None));
                            return Ok(None);
                        }
                        Err(err) => {
                            let err = err.into_shareable();
                            guard.finish(Err(err.share_for_waiter()));
                            return Err(err);
                        }
                    }
                }
                Err(mut rx) => {
                    if let Ok(shared) = rx.wait_for(Option::is_some).await
                        && let Some(res) = shared.as_ref()
                    {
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

    fn len(&self) -> usize {
        self.state.lock().entries.len()
    }
}

/// Snapshot of pgSTAC connection pool and TTL cache occupancy for diagnostics and telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct PgStacStats {
    /// Connections currently in the pool.
    pub pool_size: usize,
    /// Connections available to check out.
    pub pool_available: usize,
    /// Callers waiting for a connection.
    pub pool_waiting: usize,
    /// Cached spatial item-query results.
    pub cache_items: usize,
    /// Cached registered searches.
    pub cache_searches: usize,
    /// Cached collection documents.
    pub cache_collections: usize,
    /// Cached individual item documents.
    pub cache_item_docs: usize,
    /// Cached lookup plans.
    pub cache_plans: usize,
    /// Cached time partition snapshots, independent of compiled plans.
    pub cache_partitions: usize,
}

impl PgStacStats {
    /// Total entries currently held across all pgSTAC TTL caches.
    pub fn total_cache_entries(&self) -> usize {
        self.cache_items
            + self.cache_searches
            + self.cache_collections
            + self.cache_item_docs
            + self.cache_plans
            + self.cache_partitions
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

/// `search` with its `bbox` numbers as floats. pgSTAC hashes the JSON text, so `0` and `0.0`
/// would otherwise name two searches, and titiler-pgstac always sends floats.
fn with_float_bbox(search: &Value) -> Cow<'_, Value> {
    let is_int = |n: &Value| n.is_i64() || n.is_u64();
    if !search
        .get("bbox")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().all(Value::is_number) && a.iter().any(is_int))
    {
        return Cow::Borrowed(search);
    }
    let mut search = search.clone();
    if let Some(bbox) = search.get_mut("bbox").and_then(Value::as_array_mut) {
        for n in bbox {
            if let Some(float) = n.as_f64() {
                *n = float.into();
            }
        }
    }
    Cow::Owned(search)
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

impl From<&SearchRecord> for CompiledSearchIdentity {
    fn from(search: &SearchRecord) -> Self {
        Self {
            hash: search.hash.clone(),
            where_clause: search.where_clause.clone(),
            orderby: search.orderby.clone(),
            canonical_search: canonical_json(&search.search),
        }
    }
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
            search: ItemSearchKey::Compiled(Box::new(search.into())),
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

/// Results derived from time partitions must also be retired on rediscovery.
/// Swapping this pair isolates in-flight loads from the next generation.
struct PartitionCache {
    topologies: TtlCache<lean::PartitionCacheKey, Arc<lean::PartitionTopology>>,
    pixels: TtlCache<ItemCacheKey, Arc<Vec<MosaicItem>>>,
}

impl PartitionCache {
    fn new(ttl: Duration, max_entries: usize) -> Option<Self> {
        Some(Self {
            topologies: TtlCache::new(ttl, max_entries)?,
            pixels: TtlCache::new(ttl, max_entries)?,
        })
    }
}

struct CacheSet {
    items: Arc<TtlCache<ItemCacheKey, Arc<Vec<MosaicItem>>>>,
    searches: Arc<TtlCache<SearchCacheKey, Arc<SearchRecord>>>,
    collections: Arc<TtlCache<String, Arc<Value>>>,
    item_docs: Arc<TtlCache<(String, String), Arc<Value>>>,
    plans: Arc<TtlCache<PlanCacheKey, Arc<lean::Plan>>>,
    partitions: Option<PartitionCache>,
}

impl CacheSet {
    fn new(ttl: Duration, max_entries: usize, partition_ttl: Duration) -> Option<Self> {
        Some(Self {
            items: Arc::new(TtlCache::new(ttl, max_entries)?),
            searches: Arc::new(TtlCache::new(ttl, max_entries)?),
            collections: Arc::new(TtlCache::new(ttl, max_entries)?),
            item_docs: Arc::new(TtlCache::new(ttl, max_entries)?),
            plans: Arc::new(TtlCache::new(ttl, max_entries)?),
            partitions: PartitionCache::new(partition_ttl.min(ttl), max_entries),
        })
    }

    fn partition_ttl(&self) -> Duration {
        self.partitions
            .as_ref()
            .map_or(Duration::ZERO, |p| p.topologies.ttl)
    }
}

/// A pooled connection to one pgSTAC database.
pub struct PgStac {
    pool: CancelAwarePool,
    caches: Option<RwLock<Arc<CacheSet>>>,
    lean_mode: LeanMode,
    /// Whether the installed pgSTAC is a version the lean lookup was checked against.
    lean_checked: tokio::sync::OnceCell<bool>,
    lean_warned: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for PgStac {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgStac")
            .field("lean_mode", &self.lean_mode)
            .field("cache_enabled", &self.caches.is_some())
            .finish_non_exhaustive()
    }
}

fn missing_readonly_function(code: Option<&tokio_postgres::error::SqlState>) -> bool {
    code == Some(&tokio_postgres::error::SqlState::UNDEFINED_FUNCTION)
}

impl PgStac {
    /// Build the pool. No connection is opened until the first query, so a database
    /// that is down at start-up does not block application startup.
    /// Pool wait and creation each have their own [`PgStacConfig::acquire_timeout`]
    /// (10 s by default). Creation also bounds any longer `connect_timeout`.
    /// Set `statement_timeout` separately to limit SQL execution.
    pub fn new(config: PgStacConfig) -> Result<Self, PgStacError> {
        // Callers may change the public limit after parsing.
        config::validate_pool_size(config.max_connections)?;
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
        let caches = (!config.cache_disabled)
            .then(|| {
                CacheSet::new(
                    Duration::from_secs(config.cache_ttl_secs),
                    config.cache_max_entries,
                    Duration::from_secs(config.partition_ttl_secs),
                )
            })
            .flatten()
            .map(|set| RwLock::new(Arc::new(set)));
        Ok(Self {
            pool,
            caches,
            lean_mode: config.lean,
            lean_checked: tokio::sync::OnceCell::new(),
            lean_warned: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn cache_snapshot(&self) -> Option<Arc<CacheSet>> {
        self.caches.as_ref().map(|lock| Arc::clone(&lock.read()))
    }

    async fn client(&self) -> Result<TrackedObject, PgStacError> {
        let mut obj = self.pool.get().await.map_err(map_pool_error)?;
        // Mark dirty before any SQL is dispatched. Callers clear this via `mark_clean()` after
        // all SQL awaits complete; if the future is dropped mid-query, `abandoned` stays `true`
        // so `CancelAwareManager::recycle` retires the connection on next checkout.
        obj.abandoned = true;
        Ok(obj)
    }

    async fn with_client<T>(
        &self,
        f: impl AsyncFnOnce(&mut TrackedObject) -> Result<T, PgStacError>,
    ) -> Result<T, PgStacError> {
        let mut client = self.client().await?;
        let res = f(&mut client).await;
        client.mark_clean();
        res
    }

    async fn cached_search(
        &self,
        caches: Option<&CacheSet>,
        cache_key: SearchCacheKey,
        load: impl std::future::Future<Output = Result<SearchRecord, PgStacError>>,
    ) -> Result<Arc<SearchRecord>, PgStacError> {
        if let Some(hit) = caches.and_then(|c| c.searches.get(&cache_key)) {
            return Ok(hit);
        }
        let rec = Arc::new(load.await?);
        if let Some(c) = caches {
            c.searches.put(cache_key, rec.clone());
        }
        Ok(rec)
    }

    async fn cached_items<F, Fut>(
        &self,
        caches: Option<&CacheSet>,
        key: impl FnOnce() -> ItemCacheKey,
        load: F,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<Vec<MosaicItem>>, PgStacError>>,
    {
        match caches {
            Some(c) => c.items.get_or_try_init(key(), load).await,
            None => {
                let mut load = load;
                load().await
            }
        }
    }

    async fn items_for_pixels_with_fallback<FL, FutL, FF, FutF>(
        &self,
        caches: Option<&CacheSet>,
        key: impl FnOnce() -> ItemCacheKey,
        fallback_label: &'static str,
        load_lean: FL,
        load_fallback: FF,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError>
    where
        FL: Fn() -> FutL,
        FutL: std::future::Future<Output = Result<Option<Vec<MosaicItem>>, PgStacError>>,
        FF: Fn() -> FutF,
        FutF: std::future::Future<Output = Result<Arc<Vec<MosaicItem>>, PgStacError>>,
    {
        let load = || {
            let lean_fut = load_lean();
            let fallback = &load_fallback;
            async move {
                match lean_fut.await {
                    Ok(Some(items)) => Ok(Arc::new(items)),
                    Ok(None) => fallback().await,
                    // No connection to be had: the reference path would only wait for one again.
                    Err(e @ PgStacError::Unavailable(_)) => Err(e),
                    // A timeout or a broken transport would only repeat on the reference path.
                    Err(e) if !lean_failure_allows_fallback(&e) => Err(e),
                    Err(e) => {
                        use std::sync::atomic::Ordering;
                        if self.lean_warned.swap(true, Ordering::Relaxed) {
                            tracing::debug!(error = %e, fallback = fallback_label, "lean pgSTAC lookup failed; answering with fallback");
                        } else {
                            tracing::warn!(
                                error = %e,
                                fallback = fallback_label,
                                "lean pgSTAC lookup failed; answering with fallback (later failures are logged at debug)"
                            );
                        }
                        fallback().await
                    }
                }
            }
        };
        // Whichever path answered, the answer is kept under this request's key, so one the
        // lean lookup cannot answer does not walk again on every repeat.
        match caches.and_then(|c| c.partitions.as_ref()) {
            Some(cache) => cache.pixels.get_or_try_init(key(), load).await,
            None => load().await,
        }
    }

    /// The installed pgSTAC version, which doubles as a connectivity check.
    pub async fn version(&self) -> Result<String, PgStacError> {
        self.with_client(async |client| {
            let row = client.query_one("SELECT get_version()", &[]).await?;
            row.try_get(0)
                .map_err(|e| PgStacError::Shape(e.to_string()))
        })
        .await
    }

    /// Rediscover partitions on the next lean lookup, dropping dependent pixel
    /// results but retaining compiled SQL, search records, and geometry results.
    pub fn clear_partitions(&self) {
        if let Some(lock) = &self.caches {
            let mut c = lock.write();
            *c = Arc::new(CacheSet {
                partitions: PartitionCache::new(c.partition_ttl(), c.items.max_entries),
                items: c.items.clone(),
                searches: c.searches.clone(),
                collections: c.collections.clone(),
                item_docs: c.item_docs.clone(),
                plans: c.plans.clone(),
            });
        }
    }

    /// Clear all in-memory pgSTAC TTL caches, including plans and partition discovery.
    pub fn clear_caches(&self) {
        if let Some(lock) = &self.caches {
            let mut guard = lock.write();
            if let Some(fresh) = CacheSet::new(
                guard.items.ttl,
                guard.items.max_entries,
                guard.partition_ttl(),
            ) {
                *guard = Arc::new(fresh);
            }
        }
    }

    /// Snapshot current deadpool-postgres pool status and TTL cache entry counts.
    pub fn stats(&self) -> PgStacStats {
        let s = self.pool.status();
        let caches = self.cache_snapshot();
        PgStacStats {
            pool_size: s.size,
            pool_available: s.available,
            pool_waiting: s.waiting,
            cache_items: caches.as_ref().map_or(0, |c| {
                c.items.len() + c.partitions.as_ref().map_or(0, |p| p.pixels.len())
            }),
            cache_partitions: caches
                .as_ref()
                .and_then(|c| c.partitions.as_ref())
                .map_or(0, |p| p.topologies.len()),
            cache_searches: caches.as_ref().map_or(0, |c| c.searches.len()),
            cache_collections: caches.as_ref().map_or(0, |c| c.collections.len()),
            cache_item_docs: caches.as_ref().map_or(0, |c| c.item_docs.len()),
            cache_plans: caches.as_ref().map_or(0, |c| c.plans.len()),
        }
    }

    /// Register a STAC search in `pgstac.searches` via pgSTAC's `search_query` SQL function
    /// (returning the existing row if an identical search is already registered).
    pub async fn register_search(
        &self,
        search: &Value,
        metadata: &Value,
    ) -> Result<SearchRecord, PgStacError> {
        let search = with_float_bbox(search);
        let search = search.as_ref();
        self.with_client(async |client| {
            let readonly = match client.query_one("SELECT readonly()", &[]).await {
                Ok(row) => row.try_get::<_, bool>(0)?,
                // Older pgSTAC versions lack readonly().
                Err(e) if missing_readonly_function(e.code()) => false,
                Err(e) => return Err(e.into()),
            };
            if readonly {
                return Err(PgStacError::ReadOnly);
            }
            let sql = format!(
                "SELECT {SEARCH_COLUMNS} FROM search_query($1::jsonb, _metadata => $2::jsonb)"
            );
            let stmt = client.prepare_cached(&sql).await?;
            let row = client.query_one(&stmt, &[search, metadata]).await?;
            search_from_row(&row)
        })
        .await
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
        let search = with_float_bbox(search);
        let search = search.as_ref();
        let row = self
            .with_client(async |client| {
                let tx = client.transaction().await?;
                let q: Result<tokio_postgres::Row, PgStacError> = async {
                    tx.execute("SELECT set_config('pgstac.readonly', 'true', true)", &[])
                        .await?;
                    let sql = format!(
                        "SELECT {SEARCH_COLUMNS} FROM search_query($1::jsonb, false, $2::jsonb)"
                    );
                    let stmt = tx.prepare_cached(&sql).await?;
                    Ok(tx.query_one(&stmt, &[search, metadata]).await?)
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
            })
            .await?;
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
        let search = with_float_bbox(search);
        let search = search.as_ref();
        let cache_key = SearchCacheKey::Compiled {
            key: key.to_string(),
            canonical_search: canonical_json(search),
            canonical_metadata: canonical_json(metadata),
        };
        let caches = self.cache_snapshot();
        self.cached_search(
            caches.as_deref(),
            cache_key,
            self.compile_search(search, metadata),
        )
        .await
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
        let search = with_float_bbox(search);
        let search = search.as_ref();
        let cache_key = SearchCacheKey::RegisteredDerived {
            key: key.to_string(),
            canonical_search: canonical_json(search),
            canonical_metadata: canonical_json(metadata),
        };
        let caches = self.cache_snapshot();
        self.cached_search(
            caches.as_deref(),
            cache_key,
            self.register_search(search, metadata),
        )
        .await
    }

    /// [`Self::get_collection`] behind the time-limited cache. Only collections that exist
    /// are remembered.
    pub async fn get_collection_cached(&self, id: &str) -> Result<Option<Arc<Value>>, PgStacError> {
        let load = || async { Ok(self.get_collection(id).await?.map(Arc::new)) };
        match self.cache_snapshot() {
            Some(caches) => {
                caches
                    .collections
                    .get_or_try_init_opt(id.to_string(), load)
                    .await
            }
            None => load().await,
        }
    }

    /// One item's full JSON, as pgSTAC's `get_item` returns it, or `None` when the collection
    /// has no item with that id.
    pub async fn get_item(&self, collection: &str, id: &str) -> Result<Option<Value>, PgStacError> {
        self.query_json_opt("SELECT get_item($1::text, $2::text)", &[&id, &collection])
            .await
    }

    /// [`Self::get_item`] behind the time-limited cache. Only items that exist are remembered.
    pub async fn get_item_cached(
        &self,
        collection: &str,
        id: &str,
    ) -> Result<Option<Arc<Value>>, PgStacError> {
        let load = || async { Ok(self.get_item(collection, id).await?.map(Arc::new)) };
        match self.cache_snapshot() {
            Some(caches) => {
                caches
                    .item_docs
                    .get_or_try_init_opt((collection.to_string(), id.to_string()), load)
                    .await
            }
            None => load().await,
        }
    }

    /// A collection's JSON, or `None` when pgSTAC has no collection with that id.
    pub async fn get_collection(&self, id: &str) -> Result<Option<Value>, PgStacError> {
        self.query_json_opt("SELECT get_collection($1::text)", &[&id])
            .await
    }

    /// The JSON in the one row `sql` answers, or `None` when it is SQL `NULL` or JSON `null`.
    async fn query_json_opt(
        &self,
        sql: &str,
        params: &[&(dyn tokio_postgres::types::ToSql + Sync)],
    ) -> Result<Option<Value>, PgStacError> {
        self.with_client(async |client| {
            let stmt = client.prepare_cached(sql).await?;
            let row = client.query_one(&stmt, params).await?;
            let value: Option<Value> = row
                .try_get(0)
                .map_err(|e| PgStacError::Shape(e.to_string()))?;
            Ok(value.filter(|v| !v.is_null()))
        })
        .await
    }

    /// Whether `lookup` resolves to the lean lookup under this client's configured mode.
    async fn use_lean(&self, lookup: Lookup) -> bool {
        match lookup {
            Lookup::Lean => true,
            Lookup::Reference => false,
            Lookup::Configured => match self.lean_mode {
                LeanMode::On => true,
                LeanMode::Off => false,
                LeanMode::Auto => self.lean_checked().await,
            },
        }
    }

    /// Look a registered search up by its hash.
    pub async fn get_search(&self, hash: &str) -> Result<Option<SearchRecord>, PgStacError> {
        self.with_client(async |client| {
            let sql = format!("SELECT {SEARCH_COLUMNS} FROM searches WHERE hash = $1");
            let stmt = client.prepare_cached(&sql).await?;
            match client.query_opt(&stmt, &[&hash]).await? {
                Some(row) => search_from_row(&row).map(Some),
                None => Ok(None),
            }
        })
        .await
    }

    /// [`Self::get_search`] behind the time-limited cache, for per-tile use. Only searches
    /// that exist are remembered, so one registered a moment ago is found at once.
    pub async fn get_search_cached(
        &self,
        hash: &str,
    ) -> Result<Option<Arc<SearchRecord>>, PgStacError> {
        let caches = self.cache_snapshot();
        self.get_search_cached_in(caches.as_deref(), hash).await
    }

    async fn get_search_cached_in(
        &self,
        caches: Option<&CacheSet>,
        hash: &str,
    ) -> Result<Option<Arc<SearchRecord>>, PgStacError> {
        let cache_key = SearchCacheKey::RegisteredHash(hash.to_string());
        if let Some(hit) = caches.and_then(|c| c.searches.get(&cache_key)) {
            return Ok(Some(hit));
        }
        let Some(found) = self.get_search(hash).await? else {
            return Ok(None);
        };
        let found = Arc::new(found);
        if let Some(c) = caches {
            c.searches.put(cache_key, found.clone());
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
        self.with_client(async |client| {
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
            // Keep the total and page consistent even when the offset yields no rows.
            let tx = client
                .build_transaction()
                .isolation_level(tokio_postgres::IsolationLevel::RepeatableRead)
                .read_only(true)
                .start()
                .await?;
            let matched: i64 = tx
                .query_one(&format!("SELECT count(*) FROM searches {filter}"), &params)
                .await?
                .try_get(0)
                .map_err(|e| PgStacError::Shape(e.to_string()))?;
            let order_sql = searches_order_by(order, params.len());
            for term in order {
                if let SearchField::Metadata(key) = &term.field {
                    params.push(key);
                }
            }
            let sql = format!(
                "SELECT {SEARCH_COLUMNS} FROM searches {filter} {order_sql} LIMIT ${} OFFSET ${}",
                params.len() + 1,
                params.len() + 2
            );
            params.push(&limit);
            params.push(&offset);
            let rows = tx.query(&sql, &params).await?;
            tx.commit().await?;
            let searches = rows
                .iter()
                .map(search_from_row)
                .collect::<Result<Vec<_>, _>>()?;
            Ok((searches, matched))
        })
        .await
    }

    /// Materialize one asset of a registered search as a [`cogzilla_catalog::SceneCatalog`].
    /// The snapshot covers the supplied WGS84 GeoJSON geometry and respects the item,
    /// scan, and time limits. Coverage pruning (`exitwhenfull`, `skipcovered`) is disabled
    /// during materialization so items lacking `asset` cannot hide later items that supply it.
    pub async fn search_catalog(
        &self,
        geometry: &Value,
        search_hash: &str,
        asset: &str,
        mut limits: SearchLimits,
    ) -> Result<PgStacSearchCatalog, PgStacError> {
        limits.exitwhenfull = false;
        limits.skipcovered = false;
        let items = self
            .items_for_geometry(geometry, search_hash, limits)
            .await?;
        PgStacSearchCatalog::from_items(&items, asset)
    }

    /// The items of a search that cover `geometry` (GeoJSON, WGS84), in the search's
    /// order: pgSTAC's `geojsonsearch`, called as titiler-pgstac calls it.
    pub async fn items_for_geometry(
        &self,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        let caches = self.cache_snapshot();
        self.items_for_geometry_in(caches.as_deref(), geometry, search_hash, limits)
            .await
    }

    async fn items_for_geometry_in(
        &self,
        caches: Option<&CacheSet>,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        self.cached_items(
            caches,
            || ItemCacheKey::for_registered(ItemCacheNamespace::RegisteredGeometry, search_hash, limits, None, &[], geometry),
            || self.with_client(async |client| {
                let stmt = client
                    .prepare_cached(
                        "SELECT geojsonsearch($1::jsonb, $2::text, $3::jsonb, $4::int, $5::int, \
                         $6::text::interval, $7::bool, $8::bool)",
                    )
                    .await?;
                let fields = serde_json::json!({ "include": ["assets", "id", "bbox", "collection", "links"] });
                let time_limit = format!("{} seconds", limits.time_limit_secs);
                let row = client
                    .query_one(
                        &stmt,
                        &[geometry, &search_hash, &fields, &limits.scan_limit, &limits.items_limit, &time_limit, &limits.exitwhenfull, &limits.skipcovered],
                    )
                    .await?;
                let collection: Value = row.try_get(0).map_err(|e| PgStacError::Shape(e.to_string()))?;
                let items: Vec<MosaicItem> = collection
                    .get("features")
                    .and_then(Value::as_array)
                    .map(|fs| fs.iter().filter_map(MosaicItem::from_feature).collect())
                    .unwrap_or_default();
                Ok(Arc::new(items))
            }),
        )
        .await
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
        let caches = self.cache_snapshot();
        self.items_for_search_geometry_in(caches.as_deref(), geometry, search, limits)
            .await
    }

    async fn items_for_search_geometry_in(
        &self,
        caches: Option<&CacheSet>,
        geometry: &Value,
        search: &SearchRecord,
        limits: SearchLimits,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        self.cached_items(
            caches,
            || {
                ItemCacheKey::for_compiled(
                    ItemCacheNamespace::CompiledGeometry,
                    search,
                    limits,
                    None,
                    &[],
                    geometry,
                )
            },
            || {
                self.with_client(async |client| {
                    Ok(Arc::new(
                        lean::reference_items_for_search(client, search, geometry, limits).await?,
                    ))
                })
            },
        )
        .await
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
        if !self.use_lean(lookup).await {
            return self
                .items_for_search_geometry(geometry, search, limits)
                .await;
        }
        let caches = self.cache_snapshot();
        let caches = caches.as_deref();
        self.items_for_pixels_with_fallback(
            caches,
            || {
                ItemCacheKey::for_compiled(
                    ItemCacheNamespace::CompiledPixels,
                    search,
                    limits,
                    grid,
                    assets,
                    geometry,
                )
            },
            "read-only reference lookup",
            || self.lean_items_for_record(caches, geometry, search, limits, assets, grid),
            || self.items_for_search_geometry_in(caches, geometry, search, limits),
        )
        .await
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
        if !self.use_lean(lookup).await {
            return self.items_for_geometry(geometry, search_hash, limits).await;
        }
        let caches = self.cache_snapshot();
        let caches = caches.as_deref();
        self.items_for_pixels_with_fallback(
            caches,
            || {
                ItemCacheKey::for_registered(
                    ItemCacheNamespace::RegisteredPixels,
                    search_hash,
                    limits,
                    grid,
                    assets,
                    geometry,
                )
            },
            "geojsonsearch",
            || self.lean_items(caches, geometry, search_hash, limits, assets, grid),
            || self.items_for_geometry_in(caches, geometry, search_hash, limits),
        )
        .await
    }

    /// Whether the installed pgSTAC is a version the lean lookup was checked against. A
    /// version that cannot be read is not one, and the reference path serves the request.
    ///
    /// Transient PostgreSQL errors (query cancellation, shutdown, serialization/deadlock,
    /// connection/timeout failures) fall back to the reference path for the current request
    /// without permanently latching `lean_checked = false`.
    async fn lean_checked(&self) -> bool {
        self.lean_checked
            .get_or_try_init(|| async {
                let probe = self.version().await;
                classify_lean_version_probe(match &probe {
                    Ok(version) => Ok(version.as_str()),
                    Err(PgStacError::Shape(_)) => Err(LeanProbeFailure::Shape),
                    Err(e @ (PgStacError::Db(_) | PgStacError::SharedDb(_))) => {
                        match e.as_db_error() {
                            Some(db) => Err(LeanProbeFailure::SqlState(db.code())),
                            None => Err(LeanProbeFailure::Transient),
                        }
                    }
                    Err(_) => Err(LeanProbeFailure::Transient),
                })
            })
            .await
            .copied()
            .unwrap_or(false)
    }

    #[cfg(test)]
    async fn apply_lean_version_probe(&self, result: Result<&str, LeanProbeFailure<'_>>) -> bool {
        self.lean_checked
            .get_or_try_init(|| async { classify_lean_version_probe(result) })
            .await
            .copied()
            .unwrap_or(false)
    }

    /// `None` when the lean lookup stands aside.
    async fn lean_items(
        &self,
        caches: Option<&CacheSet>,
        geometry: &Value,
        search_hash: &str,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Option<Vec<MosaicItem>>, PgStacError> {
        // An unknown search is the reference path's error to raise.
        let Some(search) = self.get_search_cached_in(caches, search_hash).await? else {
            return Ok(None);
        };
        self.lean_items_for_record(caches, geometry, &search, limits, assets, grid)
            .await
    }

    async fn lean_items_for_record(
        &self,
        caches: Option<&CacheSet>,
        geometry: &Value,
        search: &SearchRecord,
        limits: SearchLimits,
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Option<Vec<MosaicItem>>, PgStacError> {
        if lean::selects_nothing(&limits) {
            return Ok(Some(Vec::new()));
        }
        self.with_client(async |client| {
            let plan = lean::Plan::cached(client, search, caches).await?;
            let topology = plan.partitions(client, caches).await?;
            match plan
                .items_with_chunks(client, geometry, limits, assets, grid, topology.as_deref())
                .await?
            {
                lean::Outcome::Items(items) => Ok(Some(items)),
                lean::Outcome::Aside(why) => {
                    tracing::debug!(?why, "lean pgSTAC lookup stood aside");
                    Ok(None)
                }
            }
        })
        .await
    }
}

enum LeanProbeFailure<'a> {
    Shape,
    SqlState(&'a tokio_postgres::error::SqlState),
    Transient,
}

fn classify_lean_version_probe(result: Result<&str, LeanProbeFailure<'_>>) -> Result<bool, ()> {
    match result {
        Ok(version) => Ok(lean_checked_version(version)),
        // The database answered with an unexpected result shape: that will not change.
        Err(LeanProbeFailure::Shape) => Ok(false),
        // Permanent missing-function / undefined-object / schema error: latch false.
        Err(LeanProbeFailure::SqlState(code)) if lean_version_sql_state_is_permanent(code) => {
            Ok(false)
        }
        // Transient server or transport error (query_canceled, shutdown, deadlock, timeout,
        // connection failure): fall back for this call and probe again next time.
        Err(LeanProbeFailure::SqlState(_) | LeanProbeFailure::Transient) => Err(()),
    }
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
mod tests;
