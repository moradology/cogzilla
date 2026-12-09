//! Cogzilla's zonal-statistics layer: CRS / IFD / GeoJSON adapters over the external
//! [`exactcover`] engine.
//!
//! `exactcover` implements exact analytical (`exactextract`-style) sub-pixel polygon coverage,
//! WGS84 authalic area weighting, band statistics and histograms, and vector-to-raster burning
//! in pixel / grid space. This crate keeps only the Cogzilla-specific glue:
//!
//! - **CRS binding** ([`crs`]): [`CrsModel`](cogzilla_proj::CrsModel)-aware polygon masks
//!   ([`PolygonMaskCrsExt`]), pixel-area models ([`PixelAreaModelCrsExt`]), mask projection
//!   ([`project_mask_to_grid`], with optional GCP warps via [`GridDesc`]), cross-CRS burning
//!   ([`burn_zones_to_grid`], [`burn_zone_iter_to_grid`]), exact-grid statistics in a CRS
//!   ([`compute_exact_grid_polygon_stats_in_crs`]), and legacy GeoJSON `"crs"` extraction
//!   ([`extract_geojson_crs`]).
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
//!     &CrsModel::Geographic,
//!     affine,
//!     2,
//!     2,
//!     &[zone],
//!     &CrsModel::Geographic,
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
pub mod zone_types;

pub use exactcover::{histogram, polygon, reducers};

pub use self::band_stats::{
    CoreStatsOptions,
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    TileStrideWindow, TileTransformParams, band_data, band_stats_acc_for, compute_f32_band_stats,
    compute_f32_band_stats_typed, compute_f64_band_stats, compute_weighted_step_band_stats,
    empty_band_stats_json, format_category_key, hist_dtype_for, percentile_key,
    quantile_linear_type7, quantile_linear_type7_f32, quantile_rank, sample_type,
};
pub use self::crs::{
    GridDesc, PixelAreaModelCrsExt, PolygonMaskCrsExt, RingToPixelOpts, burn_zone_iter_to_grid,
    burn_zones_to_grid, compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_f64,
    compute_exact_grid_polygon_stats_in_crs, compute_exact_grid_polygon_stats_in_crs_f64,
    densify_ring_lonlat_to_pixel, ec_affine, extract_geojson_crs, lon_period_px,
    lonlat_to_dataset_crs, parse_coord_crs_with_epsg, project_mask_to_grid,
    rasterize_line_geodesic_lengths_m, zone_geometry_to_geojson,
};
pub use self::error::{ErrorKind, ZonalError, ZonalErrorExt};
pub use self::zone_types::{ZoneFeature, ZoneGeometry, ZoneReadMetrics, ZoneValue};
pub use exactcover::{
    AscendingBins, Binner, BurnMerge, BurnMode, BurnedLabels, COV_EPS, DEFAULT_MAX_BURN_BYTES,
    HistDtype, MAX_POLYGON_VERTICES, PIXEL_SET_EPS, PixelAreaModel, PlanarParts, PolygonMask,
    PreparedZonalGeom, ProjectedMaskWindow, SegmentBoundary, StreamingZonalAcc, WeightedGeom,
    WeightedStatsParams, ZonalGeomKind, bin_edges, bin_of, compute_typed_weighted_band_stats,
    compute_typed_weighted_f64_band_stats, compute_weighted_band_stats_with_params,
    compute_weighted_f64_band_stats_with_params, densify_ring_lonlat_with, finite_points_bounds,
    geom_kind_for_mask, insert_empty_geom_fields, polygon_total_area_px, polygon_union_area_px,
    rasterize_exact_coverage, rasterize_line_geodesic_lengths_m_with,
    rasterize_lines_and_points_into, ring_area_px, ring_lon_shifts, ring_signed_area, snap_near_int,
    sort_f32_radix, sorted_bin_ranges, unsorted_counts, unsorted_weighted_counts,
    visit_densified_lonlat, visit_segment_cells, weighted_valid_percent_and_masked,
    wgs84_authalic_q, wgs84_geographic_cell_area_m2, wgs84_lonlat_segment_length_m,
    wgs84_radii_and_cos, zone_value_to_json,
};
