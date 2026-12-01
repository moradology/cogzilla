#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! STAC and mosaic spatial catalog indexing, partitioned STAC-GeoParquet querying,
//! OGC CQL2-Text/JSON parsing & row-group pruning, and pixel-coverage scene selection.
//!
//! # Capabilities
//!
//! - **Spatial catalog backends** ([`SceneCatalog`], [`InMemoryCatalog`], [`MosaicJsonCatalog`],
//!   and `GeoparquetCatalog<S: ByteStore>` with `native-io` on non-WASM targets): index and query
//!   scene footprints in `EPSG:3857` meters with front-to-back priority ordering, multi-asset
//!   [`CatalogScene`] resolution, and dynamic [`CatalogQuery`] filters.
//! - **OGC CQL2 filtering & datetime ranges** ([`cql2`], [`DatetimeRange`]): parses CQL2-Text
//!   and CQL2-JSON filter expressions for partition/row-group pruning and per-scene evaluation,
//!   alongside proleptic-Gregorian ISO-8601 datetime interval parsing.
//! - **Pixel-coverage early exit** ([`SampleGrid`], [`Coverage`]): tracks sample-grid coverage
//!   as candidate scenes are scanned so catalogs stop reading as soon as every pixel is covered.
//!
//! # Example
//!
//! Query an [`InMemoryCatalog`] via [`SceneCatalog`] and construct a [`SampleGrid`] for
//! pixel-coverage selection:
//!
//! ```
//! use cogzilla_catalog::{
//!     InMemoryCatalog, SampleGrid, SceneCatalog, SceneEntry,
//! };
//!
//! let catalog = InMemoryCatalog::new(vec![
//!     SceneEntry { uri: "s3://bucket/a.tif".into(), bbox_3857: [0.0, 0.0, 100.0, 100.0], priority: 1 },
//!     SceneEntry { uri: "s3://bucket/b.tif".into(), bbox_3857: [50.0, 50.0, 150.0, 150.0], priority: 2 },
//! ]);
//! let hits = catalog.query_bbox_3857(60.0, 60.0, 80.0, 80.0);
//! assert_eq!(hits, vec!["s3://bucket/b.tif", "s3://bucket/a.tif"]);
//!
//! let grid = SampleGrid::for_image(256, 256, true).unwrap();
//! assert_eq!(grid.cols, 256 * 5);
//! assert_eq!(grid.rows, 256 * 5);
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
