#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! STAC/Mosaic spatial catalog indexing, partitioned STAC-GeoParquet querying,
//! OGC CQL2-Text/JSON parsing & row-group pruning, and unified proleptic-Gregorian
//! datetime helpers.
//!
//! # Example
//!
//! ```
//! use cogzilla_catalog::{InMemoryCatalog, SceneCatalog, SceneEntry};
//!
//! let catalog = InMemoryCatalog::new(vec![
//!     SceneEntry { uri: "s3://bucket/a.tif".into(), bbox_3857: [0.0, 0.0, 100.0, 100.0], priority: 1 },
//!     SceneEntry { uri: "s3://bucket/b.tif".into(), bbox_3857: [50.0, 50.0, 150.0, 150.0], priority: 2 },
//! ]);
//! let hits = catalog.query_bbox_3857(60.0, 60.0, 80.0, 80.0);
//! assert_eq!(hits, vec!["s3://bucket/b.tif", "s3://bucket/a.tif"]);
//! ```

use thiserror::Error;

pub mod catalog;
pub mod coverage;
pub mod cql2;
pub mod datetime;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod geoparquet;

/// Error returned by catalog loading, CQL2 parsing, and GeoParquet querying.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CatalogError {
    #[error("invalid JSON: {0}")]
    InvalidJson(String),
    #[error("invalid CQL2 filter: {0}")]
    InvalidCql2(String),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("parquet error: {0}")]
    Parquet(#[from] cogzilla_parquet::ParquetError),
    #[error("codec error: {0}")]
    Codec(#[from] cogzilla_codec::CodecError),
    #[error("I/O error: {0}")]
    Io(#[from] cogzilla_io::IoError),
}

impl CatalogError {
    /// Whether this error is fatal (such as an SSRF `IoError::Forbidden`) and must abort
    /// catalog/mosaic scanning rather than being skipped.
    pub fn is_fatal(&self) -> bool {
        matches!(self, Self::Io(e) if e.is_fatal())
    }
}

pub use catalog::{
    CatalogQuery, CatalogScene, DatetimeRange, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog,
    SceneEntry, epoch_int_to_ns, load_catalog_json_file, load_catalog_json_str,
    load_catalog_json_str_for_uri, parse_iso_datetime_bounds_ns, tile_to_quadkey,
    wgs84_bbox_to_3857,
};
pub use coverage::{Coverage, Polygon, Ring, SampleGrid, polygons_from_wkb};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use geoparquet::{
    GeoparquetCatalog, GeoparquetOptions, is_geoparquet_catalog_uri, is_geoparquet_path,
};
