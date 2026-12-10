//! Cogzilla's zonal-statistics layer: CRS / IFD / GeoJSON adapters over the external
//! [`exactcover`] engine.
//!
//! `exactcover` implements exact analytical (`exactextract`-style) sub-pixel polygon coverage,
//! WGS84 authalic area weighting, band statistics and histograms, and vector-to-raster burning
//! in pixel / grid space. This crate keeps only the Cogzilla-specific glue:
//!
//! - **CRS binding** ([`crs`]): [`CrsModel`](cogzilla_proj::CrsModel)-aware polygon masks
//!   ([`PolygonMask`], [`PolygonMaskCrsExt`]), per-cell ground areas ([`cell_areas_in_crs`]),
//!   mask projection ([`project_mask_to_grid`], with optional GCP warps via [`GridDesc`]),
//!   prepared zonal geometry ([`ZonalGeom`]), cross-CRS burning ([`burn_zones_to_grid`],
//!   [`burn_zone_iter_to_grid`]), exact-grid statistics in a CRS
//!   ([`compute_exact_grid_polygon_stats_in_crs`]), and legacy GeoJSON `"crs"` extraction
//!   ([`extract_geojson_crs`]).
//! - **TiTiler response shaping** ([`BandStats`], [`to_titiler_json`], [`percentile_key`],
//!   [`format_category_key`], [`empty_band_stats_json`]) of the engine's typed results.
//! - **Dataset statistics options** ([`StatsOptions`]): [`exactcover::StatsOptions`] plus band
//!   selection, band-math expressions, preview size, and resampling; and bridges from the codec's
//!   `BandData` / `SampleType` ([`band_data`], [`sample_type`]).
//! - **Errors** ([`ZonalError`]) classified by the workspace [`ErrorKind`].
//! - **Zone readers' value types** ([`ZoneFeature`], [`ZoneGeometry`], [`ZoneValue`],
//!   [`ZoneReadMetrics`]).
//!
//! # Example
//!
//! Compute typed [`BandStats`] over a tiny 2x2 synthetic raster and burn a [`ZoneFeature`]
//! polygon onto a 2x2 raster grid (no external files or network required):
//!
//! ```
//! use std::collections::BTreeMap;
//! use cogzilla_proj::CrsModel;
//! use cogzilla_raster::Affine2D;
//! use cogzilla_zonal::{
//!     BandStats, BurnMode, BurnedLabels, StatCount, StatScalar, StatsOptions, ZoneFeature,
//!     ZoneGeometry, burn_zones_to_grid, compute_weighted_step_band_stats, quantile_linear_type7,
//! };
//!
//! // Typed coverage-weighted BandStats over a 2x2 synthetic raster with one NaN pixel.
//! let values = [10.0, 20.0, f64::NAN, 30.0];
//! let coverage = [1.0_f32, 0.5, 1.0, 0.5];
//! let stats: BandStats =
//!     compute_weighted_step_band_stats(&values, &coverage, "b1", &StatsOptions::default());
//! assert_eq!(stats.mean, Some(17.5));
//! assert_eq!(stats.sum, 35.0);
//! assert!(matches!(stats.min, Some(StatScalar::F64(10.0))));
//! assert!(matches!(stats.max, Some(StatScalar::F64(30.0))));
//! assert!(matches!(stats.valid_pixels, StatCount::Float(3.0)));
//! assert!(matches!(stats.masked_pixels, StatCount::Float(1.0)));
//! assert_eq!(stats.to_json()["description"], "b1");
//!
//! let sorted = [10.0, 20.0, 30.0, 40.0];
//! assert_eq!(quantile_linear_type7(&sorted, 0.5), 25.0);
//!
//! let zone = ZoneFeature::new(ZoneGeometry::Polygon(vec![vec![
//!     [0.0, 0.0],
//!     [2.0, 0.0],
//!     [2.0, 2.0],
//!     [0.0, 2.0],
//!     [0.0, 0.0],
//! ]]));
//! let affine = Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: -1.0, f: 2.0 };
//! let burned = burn_zones_to_grid(
//!     &CrsModel::WGS84,
//!     affine,
//!     2,
//!     2,
//!     &[zone],
//!     &CrsModel::WGS84,
//!     BurnMode::Constant { fill_value: 1, background: 0, all_touched: false },
//! ).unwrap();
//! assert_eq!(burned, BurnedLabels::I32 { data: vec![1, 1, 1, 1], width: 2, height: 2 });
//! ```

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod band_stats;
pub mod crs;
pub mod error;
pub mod geom_util;
pub mod segment;
pub mod zone_types;
pub use geom_util::{finite_points_bounds, ring_lon_shifts, ring_signed_area, visit_densified_lonlat};
pub use segment::{SegmentBoundary, visit_segment_cells};

pub use exactcover::{histogram, wgs84};

pub use self::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, CoreStatsOptions, StatCount,
    StatScalar, StatsFlavor, StatsOptions, TileStrideWindow, TileTransformParams, band_data,
    band_stats_acc_for, compute_f32_band_stats, compute_f32_band_stats_typed,
    compute_f64_band_stats, compute_weighted_step_band_stats, empty_band_stats_json,
    format_category_key, hist_dtype_for, percentile_key, quantile_linear_type7,
    quantile_linear_type7_f32, quantile_rank, sample_type, streaming_stats_json, to_titiler_json,
};
pub use self::crs::{
    BurnMerge, BurnMode, BurnedLabels, DEFAULT_MAX_BURN_BYTES, GridDesc, GroundMapping,
    PolygonMask, PolygonMaskCrsExt, ZonalGeom, ZonalGeomParts, burn_zone_iter_to_grid, burn_zones_to_grid,
    cell_areas_in_crs, compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_f64,
    compute_exact_grid_polygon_stats_in_crs, compute_exact_grid_polygon_stats_in_crs_f64,
    covered_areas_with, ec_affine, ec_grid, extract_geojson_crs, geom_kind_for_mask,
    lon_period_px, lonlat_to_dataset_crs, project_mask_to_grid, zone_geometry_to_geojson,
    zone_value_to_json,
};
pub use self::error::{ErrorKind, ZonalError, ZonalErrorExt};
pub use self::zone_types::{ZoneFeature, ZoneGeometry, ZoneReadMetrics, ZoneValue};
pub use exactcover::histogram::{HistDtype, bin_edges, bin_of, unsorted_weighted_counts};
pub use exactcover::{
    AreaWeights, CellAreas, CellAreasView, CellWeight, Coverage, CoveredAreas, GeomKind,
    GeomMeasure, Grid, GridKind, Histogram, HistogramSpec, ProjectedMask, Sample, StreamingZonalAcc,
    Weighting, Window, ZonalWeights, weighted_stats,
};

/// Coverage at or below this is treated as outside a zone.
pub const COV_EPS: f64 = 1e-12;
/// Minimum coverage for a cell to join a zone's pixel set (`valid_pixels`, `min`, `max`, ...).
pub const PIXEL_SET_EPS: f64 = 1e-6;
/// Maximum total vertices of one zone geometry.
pub const MAX_POLYGON_VERTICES: usize = exactcover::PolygonMask::MAX_VERTICES;

/// Snap `v` to the nearest integer when within `1e-6` of it.
#[inline]
pub fn snap_near_int(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < 1e-6 { r } else { v }
}

/// Snap near-integer coverage totals while preserving positive subpixel counts.
#[inline]
pub fn snap_count(c: f64) -> f64 {
    if c < 0.5 { c } else { snap_near_int(c) }
}

/// Polygon-relative `(valid_percent, masked_pixels)` of a zone: coverage over the polygon's full
/// pixel area when known (snapping float drift to `(100, 0)` when nothing was masked), else the
/// valid share of touched pixels.
pub fn weighted_valid_percent_and_masked(
    count_cov: f64,
    valid_pixels: usize,
    masked_pixels: usize,
    total_geom_area_px: Option<f64>,
) -> (f64, f64) {
    if let Some(poly_area) = total_geom_area_px
        && poly_area > COV_EPS
    {
        let diff = (poly_area - count_cov).max(0.0);
        if masked_pixels == 0 && diff <= 1e-6 * poly_area {
            (100.0, 0.0)
        } else {
            (((count_cov / poly_area) * 100.0).clamp(0.0, 100.0), diff)
        }
    } else {
        let total_touched = valid_pixels + masked_pixels;
        let vp = if total_touched > 0 {
            ((valid_pixels as f64 / total_touched as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        (vp, masked_pixels as f64)
    }
}
