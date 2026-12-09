#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Cogzilla's projection layer: a thin facade over the external [`pure_proj`] CRS/EPSG/geodesic/RPC
//! engine plus the Cogzilla-specific [`CoordPlan`] reprojection planner and TMS zoom-range
//! estimators ([`CrsZoomExt`], [`RpcZoomExt`]).
//!
//! Everything exported by `pure-proj` (CRS resolution, WKT/PROJJSON, closed-form projections,
//! geodesics, Helmert/grid datum shifts, RPC and GCP sensor models, Web Mercator tile math) is
//! re-exported here unchanged, so downstream crates keep a single `cogzilla_proj::` vocabulary.
//! Shared raster vocabulary types (`Affine2D`, `Bounds`, `Crs`, `GeoKeys`, `GcpPoly`, ...) are
//! the same nominal types as in `cogzilla-raster`, which re-exports them from `pure-proj`.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Resolve, validate, and transform CRSs / EPSG / WKT | [`CrsModel`], [`parse_coord_crs_with_epsg`], [`extract_epsg_from_wkt`], [`DeclaredCrsParams`] (all from `pure-proj`) |
//! | Build a tile/bbox reprojection coordinate plan | [`CoordPlan`], [`RpcPlanSpec`], [`fill_adaptive_grid`], [`AdaptiveGridConfig`] |
//! | Estimate TiTiler-compatible min/max zoom | [`CrsZoomExt`], [`RpcZoomExt`] |
//! | Classify a [`ProjError`] with the workspace [`ErrorKind`] | [`ProjErrorExt::error_kind`] |
//! | Geodesics, RPC/GCP sensor models, Web Mercator tile math | re-exported from `pure-proj` |
//!
//! # Example
//!
//! ```
//! use cogzilla_proj::CrsModel;
//!
//! let mercator = CrsModel::from_epsg(3857)?;
//! assert!(mercator.is_web_mercator());
//! let (x, y) = CrsModel::Geographic
//!     .transform_point(&mercator, -122.4194, 37.7749)
//!     .expect("valid WGS84 coordinate");
//! let (lon, lat) = mercator.to_lonlat_deg(x, y);
//! assert!((lon - (-122.4194)).abs() < 1e-6);
//! assert!((lat - 37.7749).abs() < 1e-6);
//! # Ok::<(), cogzilla_proj::ProjError>(())
//! ```

pub(crate) mod plan;
mod zoom;

pub use pure_proj::*;
pub use pure_proj::{
    crs, datum, epsg, epsg_extended, epsg_extended_table, epsg_table, geodesic, mercator, rpc,
    sensor, shift_grid,
};
#[cfg(feature = "projjson")]
pub use pure_proj::projjson;

pub use cogzilla_rt::ErrorKind;
pub use plan::{
    AdaptiveCell, AdaptiveGridBounds, AdaptiveGridConfig, CoordPlan, GRID_DIM, RpcPlanSpec,
    checked_src_bounds, fill_adaptive_grid, fill_cell, grid2d_has_seam_or_curvature,
    grid2d_uv_minmax, src_window_all_in_bounds,
};
pub use zoom::{CrsZoomExt, RpcZoomExt};

/// Bridge from `pure-proj`'s own [`pure_proj::ErrorKind`] to the workspace-wide
/// [`cogzilla_rt::ErrorKind`].
pub trait ProjErrorExt {
    /// Classify this error with the workspace-wide [`ErrorKind`].
    fn error_kind(&self) -> ErrorKind;
}

impl ProjErrorExt for ProjError {
    fn error_kind(&self) -> ErrorKind {
        match self.kind() {
            pure_proj::ErrorKind::Unsupported => ErrorKind::Unsupported,
            // `pure_proj::ErrorKind` is `#[non_exhaustive]`; unknown future variants are
            // caller-input problems unless proven otherwise.
            _ => ErrorKind::InvalidInput,
        }
    }
}

#[cfg(test)]
mod crs_zoom_tests;
#[cfg(test)]
mod rpc_zoom_tests;
