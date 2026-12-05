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
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Query scene catalogs in `EPSG:3857` with priority & filters | [`SceneCatalog`], [`InMemoryCatalog`], [`MosaicJsonCatalog`], [`SceneEntry`], [`CatalogScene`], [`CatalogQuery`] |
//! | Query partitioned STAC-GeoParquet catalogs with row-group pruning | `GeoparquetCatalog`, `GeoparquetOptions`, `is_geoparquet_catalog_uri`, `geoparquet` *(requires `native-io`)* |
//! | Load MosaicJSON / STAC JSON catalogs & convert tile quadkeys/bboxes | [`load_catalog_json_file`], [`load_catalog_json_str`], [`load_catalog_json_str_for_uri`], [`tile_to_quadkey`], [`wgs84_bbox_to_3857`] |
//! | Parse & evaluate OGC CQL2-Text/JSON filters and ISO-8601 intervals | [`cql2`], [`DatetimeRange`], [`parse_iso_datetime_bounds_ns`], [`epoch_int_to_ns`] |
//! | Track pixel coverage & decode WKB footprints for early-exit scans | [`SampleGrid`], [`Coverage`], [`Polygon`], [`Ring`], [`decode_wkb_checked`], [`polygons_from_wkb`], [`wkb_envelope`] |
//! | Inspect catalog errors and fatal-vs-skippable status | [`CatalogError`], [`ErrorKind`] |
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

pub use cogzilla_io::ErrorKind;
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
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::InvalidJson(_) | Self::InvalidCql2(_) | Self::BadRequest(_) => {
                ErrorKind::InvalidInput
            }
            Self::NotFound(_) => ErrorKind::NotFound,
            Self::Parquet(err) => match err {
                cogzilla_parquet::ParquetError::Unsupported(_) => ErrorKind::Unsupported,
                cogzilla_parquet::ParquetError::UnknownColumn { .. } => ErrorKind::InvalidInput,
                cogzilla_parquet::ParquetError::Format(_)
                | cogzilla_parquet::ParquetError::Thrift(_)
                | cogzilla_parquet::ParquetError::Codec(_)
                | _ => ErrorKind::Corrupt,
            },
            Self::Codec(err) => match err {
                cogzilla_codec::CodecError::Unsupported(_) => ErrorKind::Unsupported,
                cogzilla_codec::CodecError::OutputLimitExceeded { .. } => ErrorKind::LimitExceeded,
                _ => ErrorKind::Corrupt,
            },
            Self::Io(err) => err.kind(),
        }
    }

    /// Whether this error is fatal (such as an SSRF `IoError::Forbidden`) and must abort
    /// catalog/mosaic scanning rather than being skipped.
    pub fn is_fatal(&self) -> bool {
        matches!(self, Self::Io(e) if e.is_fatal())
    }
}

pub use catalog::{
    CatalogFuture, CatalogQuery, CatalogScene, DatetimeRange, InMemoryCatalog, MosaicJsonCatalog,
    SceneCatalog, SceneEntry, epoch_int_to_ns, load_catalog_json_file, load_catalog_json_str,
    load_catalog_json_str_for_uri, parse_iso_datetime_bounds_ns, tile_to_quadkey,
    wgs84_bbox_to_3857,
};
pub use coverage::{
    Coverage, DecodedWkb, Polygon, Ring, SampleGrid, decode_wkb_checked, polygons_from_wkb,
    wkb_envelope,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use geoparquet::{
    GeoparquetCatalog, GeoparquetOptions, SceneExtent, decoded_column_to_row_values_with_dt,
    is_geoparquet_catalog_uri, is_geoparquet_path, query_geoparquet_extents,
};

#[cfg(test)]
mod error_kind_tests {
    use super::*;
    use cogzilla_codec::CodecError;
    use cogzilla_io::IoError;
    use cogzilla_parquet::ParquetError;

    #[test]
    fn catalog_error_kind_classifies_every_variant() {
        assert_eq!(
            CatalogError::InvalidJson("unexpected eof".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CatalogError::InvalidCql2("unknown op".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CatalogError::BadRequest("missing bbox".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CatalogError::NotFound("collection".into()).kind(),
            ErrorKind::NotFound
        );

        // ParquetError variants
        assert_eq!(
            CatalogError::Parquet(ParquetError::Unsupported("v2".into())).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            CatalogError::Parquet(ParquetError::UnknownColumn {
                path: vec!["assets".into()],
            })
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CatalogError::Parquet(ParquetError::Format("bad magic".into())).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            CatalogError::Parquet(ParquetError::Thrift("truncated".into())).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            CatalogError::Parquet(ParquetError::Codec("bad page".into())).kind(),
            ErrorKind::Corrupt
        );

        // CodecError variants
        assert_eq!(
            CatalogError::Codec(CodecError::Unsupported("lz4".into())).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            CatalogError::Codec(CodecError::OutputLimitExceeded { limit: 1024 }).kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            CatalogError::Codec(CodecError::Deflate("corrupt".into())).kind(),
            ErrorKind::Corrupt
        );

        // Delegated IoError variants
        assert_eq!(
            CatalogError::Io(IoError::Forbidden("https://blocked".into())).kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            CatalogError::Io(IoError::HttpStatus {
                status: 404,
                url: "https://ex/cat.parquet".into(),
            })
            .kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            CatalogError::Io(IoError::UpstreamTimeout("5s".into())).kind(),
            ErrorKind::Timeout
        );
        assert_eq!(
            CatalogError::Io(IoError::ResponseTooLarge {
                limit: 1024,
                actual: Some(2048),
            })
            .kind(),
            ErrorKind::LimitExceeded
        );
    }
}
