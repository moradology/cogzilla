#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Pure-Rust closed-form coordinate reference system (CRS) projections, EPSG lookups,
//! geodesic math, and adaptive reprojection grids.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Resolve or validate an EPSG code, URI, or WKT string | [`CrsModel::from_epsg`], [`CrsModel::from_user_str`], [`parse_coord_crs_with_epsg`], [`extract_epsg_from_wkt`], [`validate_wkt_against_epsg`], [`DeclaredCrsParams`] |
//! | Transform between CRSs and WGS84 lon/lat | [`CrsModel::transform_point`], [`CrsModel::from_lonlat_deg`], [`CrsModel::to_lonlat_deg`], [`LonDomain`], [`normalize_geographic_lon`] |
//! | Build a tile/bbox reprojection coordinate plan | [`CoordPlan`], [`RpcPlanSpec`], [`fill_adaptive_grid`], [`AdaptiveGridConfig`] |
//! | Look up built-in EPSG projection definitions | [`lookup_epsg`], [`EpsgDef`], [`epsg_table`] |
//! | Use closed-form map projections directly | [`TransverseMercator`], [`LambertConformalConic`], [`AlbersEqualArea`], [`PolarStereographic`], [`HotineObliqueMercator`], [`HotineObliqueMercatorParams`], [`Krovak`], [`KrovakParams`], [`ellipsoid`] |
//! | Apply ellipsoid & 7-parameter Helmert datum shifts | [`Ellipsoid`], [`HelmertTransform`] |
//! | Solve WGS84 forward & inverse geodesics | [`geodesic_inverse`], [`geodesic_direct`], [`unwrap_lon_near`] |
//! | Orthorectify & project RPC sensor models | [`RpcModel`], [`RpcPlanSpec`], [`ElevationSampler`], [`rpc`] |
//! | Fit and evaluate Ground Control Point (GCP) warps | [`fit_gcps`], [`GcpPoly`], [`gcp_pixel_to_crs`], [`gcp_crs_to_pixel`] |
//! | Compute Web Mercator XYZ tile bounds & ground scale | [`TileCoord`], [`tile_bounds_3857`], [`tile_ground_dxy_3857`], [`mercator`] |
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

pub mod crs;
pub mod datum;
pub mod ellipsoid;
pub mod epsg;
mod epsg_def;
pub mod epsg_extended;
pub mod epsg_extended_table;
pub mod epsg_table;
pub mod gcp;
pub mod geodesic;
pub mod parse;
pub mod plan;
mod projection_spec;
pub mod rpc;
mod wkt;
mod zoom;

pub use cogzilla_raster::mercator;
pub use cogzilla_raster::{Affine2D, Bounds, Crs, GcpPoly, GeoKeys, LonSpan, RpcCoeffs, Size, ValueRange};
pub use crs::{CrsModel, ErrorKind, LonDomain, ProjError, parse_linear_unit_metres};
pub use projection_spec::{ProjectionMethod, ProjectionSpec};
pub use gcp::{GcpFit, GcpPolyExt, fit_gcps, gcp_crs_to_pixel, gcp_pixel_to_crs, gcp_scaled_for_overview};
pub use parse::{extract_epsg_from_wkt, parse_coord_crs_with_epsg};
pub use wkt::{
    DeclaredCrsParams, validate_crs_params_against_epsg, validate_crs_params_against_model,
    validate_crs_params_against_model_with_ellipsoid, validate_wkt_against_epsg,
    validate_wkt_against_model, validate_wkt_against_model_with_ellipsoid,
};
pub use geodesic::{
    GeodesicDirect, GeodesicInverse, WGS84_A, WGS84_B, WGS84_E2, WGS84_F, geodesic_direct,
    geodesic_inverse, unwrap_lon_near,
};
pub use plan::{
    AdaptiveCell, AdaptiveGridBounds, AdaptiveGridConfig, CoordPlan, GRID_DIM, RpcPlanSpec,
    checked_src_bounds, fill_adaptive_grid, fill_cell, grid2d_has_seam_or_curvature,
    grid2d_uv_minmax, src_window_all_in_bounds,
};
pub use rpc::{ElevationSampler, RpcModel};
pub use epsg::{EpsgDef, lookup as lookup_epsg};
pub use ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, Equirectangular, Geostationary,
    HelmertTransform, HotineObliqueMercator, HotineObliqueMercatorParams, Krovak, KrovakParams,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Mollweide, ObliqueStereographic,
    PolarStereographic, RotatedPole, Sinusoidal, SweepAxis, SwissObliqueMercator,
    TransverseMercator,
};
pub use mercator::{
    ORIGIN_SHIFT, TileCoord, WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_R, lonlat_deg_to_mercator_checked,
    mercator_cos_lat, mercator_to_lonlat_deg, mercator_to_lonlat_rad, tile_bounds_3857,
    tile_ground_dxy_3857,
};

/// Symmetric longitude normalisation for geographic (`EPSG:4326` / CRS84) coordinates.
///
/// Accepts finite longitudes within ±2 full turns (`[-720°, +720°]`) and wraps them
/// symmetrically into `[-180°, +180°]` (preserving `-180.0` and `+180.0`). Returns `None`
/// for non-finite or out-of-range values (`|lon| > 720°`), identically in both directions.
#[inline]
pub fn normalize_geographic_lon(lon: f64) -> Option<f64> {
    if !lon.is_finite() || lon.abs() > 720.0 {
        return None;
    }
    Some(wrap_degrees(lon))
}

#[inline]
fn wrap_degrees(angle: f64) -> f64 {
    if (-180.0..=180.0).contains(&angle) {
        return angle;
    }
    let w = angle % 360.0;
    if w > 180.0 {
        w - 360.0
    } else if w < -180.0 {
        w + 360.0
    } else {
        w
    }
}

#[cfg(test)]
mod lon_norm_tests {
    use super::normalize_geographic_lon;

    #[test]
    fn normalize_geographic_lon_is_symmetric_across_two_turns() {
        assert_eq!(normalize_geographic_lon(179.5), Some(179.5));
        assert_eq!(normalize_geographic_lon(180.5), Some(-179.5));
        assert_eq!(normalize_geographic_lon(-180.5), Some(179.5));
        assert_eq!(normalize_geographic_lon(181.5), Some(-178.5));
        assert_eq!(normalize_geographic_lon(-540.5), Some(179.5));
        assert_eq!(normalize_geographic_lon(540.5), Some(-179.5));
        assert_eq!(normalize_geographic_lon(180.0), Some(180.0));
        assert_eq!(normalize_geographic_lon(-180.0), Some(-180.0));
        assert_eq!(normalize_geographic_lon(720.0), Some(0.0));
        assert_eq!(normalize_geographic_lon(-720.0), Some(0.0));
        assert_eq!(normalize_geographic_lon(900.5), None);
        assert_eq!(normalize_geographic_lon(-900.5), None);
        assert_eq!(normalize_geographic_lon(f64::NAN), None);
    }
}
