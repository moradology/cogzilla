#![forbid(unsafe_code)]

//! STAC/Mosaic spatial catalog indexing, partitioned STAC-GeoParquet querying,
//! OGC CQL2-Text/JSON parsing & row-group pruning, and unified proleptic-Gregorian
//! datetime helpers.

use thiserror::Error;

pub mod catalog;
pub mod cql2;
pub mod datetime;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod geoparquet;
/// Temporary compatibility re-export for `cogzilla-tiler/src/mosaic/reader.rs`
/// (owned by `#869`); all other callers import [`cogzilla_kernel::pixel_selection`] directly.
pub use cogzilla_kernel::pixel_selection;

/// Error returned by catalog loading, CQL2 parsing, GeoParquet querying,
/// and pixel-selection validation.
#[derive(Debug, Error)]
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

impl From<cogzilla_kernel::pixel_selection::PixelSelectionError> for CatalogError {
    fn from(err: cogzilla_kernel::pixel_selection::PixelSelectionError) -> Self {
        Self::BadRequest(err.0)
    }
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
    parse_iso_datetime_bounds_ns, tile_to_quadkey, wgs84_bbox_to_3857,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use geoparquet::{
    GeoparquetCatalog, GeoparquetOptions, is_geoparquet_catalog_uri, is_geoparquet_path,
};
