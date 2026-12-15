#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! OGC TileMatrixSet 2.0 definitions, `GeoBox` target raster grids, and automatic UTM zone selection.
//!
//! Look up any of the 13 built-in TileMatrixSets via [`TmsDef::by_id`], map coordinates and
//! WGS84 bounding boxes to tile indices with [`TmsDef::tile_at`] and
//! [`TmsDef::tiles_covering_wgs84`], or construct target raster grids with [`GeoBox`].
//! Both [`CrsModel`] and [`Affine2D`] are re-exported at the crate root for ergonomic `GeoBox` use.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Look up built-in OGC TileMatrixSet 2.0 definitions & JSON | [`TmsDef`], [`TmsDef::by_id`], [`ALL_TMS`], [`lookup_tms`], [`lookup_tms_or_err`], [`get_tms_def_json`], [`TileMatrixDef`] |
//! | Map lon/lat points & WGS84 bboxes to tile coordinates | [`TmsDef::tile_at`], [`TmsDef::tiles_covering_wgs84`], [`TileRangeIter`], [`tile_origin_span`] |
//! | Construct target raster grids from TMS tiles, bboxes, or affines | [`GeoBox`], [`GeoBox::from_tms_tile`], [`CrsModel`], [`Affine2D`], [`DEFAULT_MAX_GEOBOX_DIM`], [`SUBPIXEL_TOLERANCE`] |
//! | Select an automatic WGS84 UTM zone EPSG code | [`auto_utm_epsg`], [`utm`] |
//! | Handle TMS and `GeoBox` validation errors | [`TmsError`], [`ErrorKind`] |
//!
//! # Example
//!
//! ```
//! use cogzilla_tms::{GeoBox, TmsDef};
//!
//! let tms = TmsDef::by_id("WebMercatorQuad")?;
//! assert_eq!(tms.tile_at(-122.4194, 37.7749, 4), Some((2, 6)));
//! let gbox = GeoBox::from_tms_tile(tms, 0, 0, 0, None)?;
//! assert_eq!((gbox.width, gbox.height), (256, 256));
//! assert_eq!(gbox.epsg, Some(3857));
//! # Ok::<(), cogzilla_tms::TmsError>(())
//! ```

pub mod error;
pub mod geobox;
pub mod tms;
pub mod utm;

pub use cogzilla_proj::CrsModel;
pub use cogzilla_raster::Affine2D;
pub use error::{ErrorKind, TmsError};
pub use geobox::{DEFAULT_MAX_GEOBOX_DIM, GeoBox, SUBPIXEL_TOLERANCE};
pub use tms::{
    ALL_TMS, ResolvedMatrix, TileMatrixDef, TileRangeIter, TmsDef, VariableMatrixWidth,
    get_tms_def_json, lookup_tms, lookup_tms_or_err, tile_origin_span,
};
pub use utm::auto_utm_epsg;
