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
//! Shared types such as `Affine2D`, `Bounds`, `GeoKeys` and `GcpPoly` are also available in
//! `cogzilla-raster`. That crate defines [`cogzilla_raster::Crs`], the input vocabulary
//! that [`crs_model_from_crs`] resolves into a [`CrsModel`].
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Resolve EPSG codes, CRS strings, and WKT | [`CrsModel::from_epsg`], [`CrsModel::from_user_str`], [`CrsModel::from_wkt`], [`wkt::extract_epsg`], [`crs_model_from_crs`] |
//! | Transform points and bounding boxes between CRSs | [`CrsModel::transformer_to`], [`Transformer`] |
//! | Validate declared WKT / PROJJSON parameters | [`wkt::DeclaredCrs`] |
//! | Build a tile/bbox reprojection coordinate plan | [`CoordPlan`], [`RpcPlanSpec`], [`fill_adaptive_grid`], [`AdaptiveGridConfig`] |
//! | Estimate TiTiler-compatible min/max zoom | [`CrsZoomExt`], [`RpcZoomExt`] |
//! | Walk raster edges into a target-CRS bounding box | [`edge_bounds::EdgeBoundsAcc`], [`edge_bounds::walk_edge_bounds`] |
//! | Classify a [`CrsError`] / [`TransformError`] with the workspace [`ErrorKind`] | [`ProjErrorExt::error_kind`] |
//! | Geodesics, RPC/GCP sensor models, Web Mercator tile math, GeoKeys | [`geodesic`], [`sensor`], [`tiles`], [`geotiff`] (re-exported from `pure-proj`) |
//!
//! # Example
//!
//! ```
//! use cogzilla_proj::CrsModel;
//!
//! let mercator = CrsModel::from_epsg(3857)?;
//! assert!(mercator.is_web_mercator());
//! let (x, y) = CrsModel::WGS84
//!     .transformer_to(&mercator)
//!     .point(-122.4194, 37.7749)?;
//! let (lon, lat) = mercator.to_lonlat_deg_raw(x, y);
//! assert!((lon - (-122.4194)).abs() < 1e-6);
//! assert!((lat - 37.7749).abs() < 1e-6);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub use cogzilla_raster::{
    AxisDirection, AxisTopology, LatitudeRange, LongitudeAxis, LongitudeSegments, Wgs84Extent,
};
mod geodetic;
pub use geodetic::{EllipsoidTrigExt, GeodeticTrig, LatSinCos, LonSinCos};
mod crs_bridge;
pub(crate) mod plan;
mod zoom;

/// Terrain height source used by RPC orthorectification planning.
pub trait ElevationSampler {
    /// Sample terrain height in metres at WGS84 `(lon_deg, lat_deg)`.
    /// Returns `None` if outside the DEM domain or nodata (caller falls back to default height).
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64>;

    /// Optional hint that the DEM has fine spatial detail inside a single coarse grid cell
    /// (e.g. a 16×16 pixel tile cell spanning > 1 DEM pixel), used to tighten steep-relief checks.
    fn may_have_subcell_relief(&self) -> bool {
        false
    }
}

impl<T: ElevationSampler + ?Sized> ElevationSampler for &T {
    #[inline]
    fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> Option<f64> {
        (*self).sample_lonlat(lon_deg, lat_deg)
    }

    #[inline]
    fn may_have_subcell_relief(&self) -> bool {
        (*self).may_have_subcell_relief()
    }
}

pub use pure_proj::edge_bounds;

pub use pure_proj::{
    Affine2D, Bounds, CrsError, CrsModel, DatumBridge, Ellipsoid, GeoBounds, GridFallback,
    HelmertTransform, LinearUnit, LonDomain, LonSpan, Poles, Projection, TransformError,
    Transformer, epsg_codes,
};
pub use pure_proj::{geodesic, geotiff, grids, projections, sensor, tiles, wkt};

// Flat convenience re-exports of the items the workspace reaches for most often, so downstream
// crates keep a single `cogzilla_proj::` vocabulary.
pub use pure_proj::geodesic::{
    LocalFrame, direct as geodesic_direct, inverse as geodesic_inverse, normalize_geographic_lon,
    unwrap_lon_near,
};
pub use pure_proj::geotiff::{GeoKeyError, GeoKeys, is_geographic_epsg};
pub use pure_proj::projections::*;
pub use pure_proj::sensor::{GcpFit, GcpPoly, RpcCoeffs, RpcModel, fit_gcps};
// Tile addresses are cogzilla's own (unvalidated, any TileMatrixSet); see `cogzilla_raster::TileCoord`.
pub use cogzilla_raster::mercator::{
    MAX_TILE_ZOOM, ORIGIN_SHIFT, TileCoord, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R, XyzTile,
    lonlat_deg_to_mercator, lonlat_deg_to_mercator_checked, mercator_cos_lat,
    mercator_to_lonlat_deg, mercator_to_lonlat_rad, tile_bounds_3857, tile_ground_dxy_3857,
};

mod extent;
mod rotated;
pub use cogzilla_rt::ErrorKind;
pub use crs_bridge::{crs_model_from_crs, crs_of_model, target_resolution_for_tile};
pub use extent::transform_extent_direct;
pub use plan::{
    AdaptiveCell, AdaptiveGridBounds, AdaptiveGridConfig, ControlGrid, CoordPlan, FilterFootprint,
    GRID_DIM, GridPlan, PlanOrigin, RpcPlanSpec, checked_src_bounds, fill_adaptive_grid, fill_cell,
    grid2d_has_seam_or_curvature, src_window_all_in_bounds,
};
pub use rotated::{rotated_wgs84_bounds, wgs84_edge_bounds};
pub use zoom::{
    CrsZoomExt, LatDegreesPerPixel, LonDegreesPerPixel, MercatorResolution, RpcZoomExt,
    max_overview_level, rpc_web_mercator_zoom_range_with, rpc_world_crs84_zoom_range_for_bounds,
    suggested_warp_grid,
};

/// Classify `pure-proj` errors with the workspace-wide [`cogzilla_rt::ErrorKind`].
pub trait ProjErrorExt {
    /// Classify this error with the workspace-wide [`ErrorKind`].
    fn error_kind(&self) -> ErrorKind;
}

impl ProjErrorExt for CrsError {
    fn error_kind(&self) -> ErrorKind {
        match self {
            CrsError::UnsupportedEpsg { .. } | CrsError::Unsupported { .. } => {
                ErrorKind::Unsupported
            }
            // `CrsError` is `#[non_exhaustive]`; unknown future variants are caller-input
            // problems unless proven otherwise.
            _ => ErrorKind::InvalidInput,
        }
    }
}

impl ProjErrorExt for TransformError {
    fn error_kind(&self) -> ErrorKind {
        ErrorKind::InvalidInput
    }
}

impl ProjErrorExt for GeoKeyError {
    fn error_kind(&self) -> ErrorKind {
        ErrorKind::Unsupported
    }
}

#[cfg(test)]
mod crs_zoom_tests;
#[cfg(test)]
mod rpc_zoom_tests;
