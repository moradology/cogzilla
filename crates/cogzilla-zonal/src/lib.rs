//! Exact analytical (`exactextract`-style) scanline zonal statistics, band statistics,
//! histogram builders, streaming vector zone sources, and `GeoBox` vector label burning.
//!
//! # Capabilities
//!
//! - **Band & tile statistics** ([`BandStats`], [`BandStatsAcc`], [`BandStatsFinalize`],
//!   [`TileTransformParams`], [`TileStrideWindow`], [`StatsOptions`], [`compute_f64_band_stats`],
//!   [`compute_f32_band_stats`], [`compute_weighted_step_band_stats`], [`quantile_linear_type7`]):
//!   typed and JSON band summaries, O(1)-memory `U8`/`U16` counting accumulators, radix-sorted
//!   float reductions, percentiles, and categorical counts.
//! - **Exact polygon & coverage-weighted zonal statistics** ([`PolygonMask`],
//!   [`WeightedStatsParams`], [`compute_weighted_band_stats_with_params`],
//!   [`compute_weighted_f64_band_stats_with_params`], [`compute_exact_grid_polygon_stats`],
//!   [`compute_exact_grid_polygon_stats_in_crs`], [`StreamingZonalAcc`]): sub-pixel
//!   fractional-coverage and ellipsoidal-area-weighted reductions over geographic or projected
//!   evaluation grids.
//! - **Histograms** ([`BandHistogram`], [`Binner`], [`AscendingBins`]): deterministic linear and
//!   custom-edge histogram binning for both unweighted and coverage-weighted samples.
//! - **Streaming zone sources** ([`zones`], [`ZoneSource`], [`ZoneFeature`], [`ZoneGeometry`],
//!   [`FgbZoneSource`], and `GeoparquetZoneSource` when the `parquet` feature is enabled):
//!   bounded-memory spatial-index readers for FlatGeobuf and GeoParquet vector layers.
//! - **Vector-to-raster label burning** ([`burn_zones_to_grid`], [`burn_zone_iter_to_grid`],
//!   [`BurnMode`], [`BurnedLabels`]): burns [`ZoneFeature`] geometries onto any target
//!   `(CrsModel, Affine2D, width, height)` raster grid as constant masks, class IDs, instance IDs,
//!   or exact sub-pixel fractional coverage tensors.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Compute unweighted or coverage-weighted band statistics & quantiles | [`BandStats`], [`BandStatsAcc`], [`StatsOptions`], [`compute_f32_band_stats`], [`compute_f64_band_stats`], [`compute_weighted_step_band_stats`], [`quantile_linear_type7`] |
//! | Compute exact sub-pixel polygon zonal statistics | [`PolygonMask`], [`WeightedStatsParams`], [`compute_weighted_band_stats_with_params`], [`compute_exact_grid_polygon_stats`], [`compute_exact_grid_polygon_stats_in_crs`], [`StreamingZonalAcc`] |
//! | Build linear or custom-edge histograms | [`BandHistogram`], [`Binner`], [`AscendingBins`], [`bin_edges`], [`unsorted_counts`], [`unsorted_weighted_counts`] |
//! | Rasterize exact polygon coverage, line lengths, & cell areas | [`PixelAreaModel`], [`project_mask_to_ifd`], [`rasterize_exact_coverage`], [`rasterize_line_geodesic_lengths_m`], [`wgs84_geographic_cell_area_m2`] |
//! | Stream vector zone geometries from FlatGeobuf or GeoParquet | [`ZoneSource`], [`ZoneFeature`], [`ZoneGeometry`], [`FgbZoneSource`], [`zones`], `GeoparquetZoneSource` *(requires `parquet`)* |
//! | Burn vector zone geometries onto a target raster grid | [`burn_zones_to_grid`], [`burn_zone_iter_to_grid`], [`BurnMode`], [`BurnMerge`], [`BurnedLabels`] |
//! | Parse coordinate CRS specs and classify zonal errors | [`parse_coord_crs_with_epsg`], [`ZonalError`], [`ErrorKind`] |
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
//! let zone = ZoneFeature {
//!     id: None,
//!     properties: BTreeMap::new(),
//!     geometry: ZoneGeometry::Polygon(vec![vec![
//!         [0.0, 0.0],
//!         [2.0, 0.0],
//!         [2.0, 2.0],
//!         [0.0, 2.0],
//!         [0.0, 0.0],
//!     ]]),
//!     srid: None,
//! };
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
pub mod burn;
pub mod coverage;
pub mod crs;
pub mod error;
pub mod histogram;
pub mod polygon;
mod polygon_area;
pub mod reducers;
pub mod zone_types;
pub mod zones;
#[cfg(feature = "parquet")]
pub mod zones_parquet;

pub use self::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    TileStrideWindow, TileTransformParams, compute_f32_band_stats, compute_f64_band_stats,
    compute_weighted_step_band_stats, empty_band_stats_json, format_category_key, percentile_key,
    quantile_linear_type7, quantile_linear_type7_f32, quantile_rank,
};
pub use self::burn::{
    BurnMerge, BurnMode, BurnedLabels, DEFAULT_MAX_BURN_BYTES, burn_zone_iter_to_grid,
    burn_zones_to_grid,
};
pub use self::coverage::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, ProjectedMaskWindow, RingToPixelOpts, SegmentBoundary,
    ZonalGeomKind,
    densify_ring_lonlat_to_pixel, densify_ring_lonlat_with, geo_point_lon_shift,
    geo_ring_lon_shifts, geom_kind_for_mask, insert_empty_geom_fields, lonlat_to_dataset_crs,
    polygon_total_area_px, polygon_union_area_px, lon_period_px, PlanarParts, project_mask_to_ifd,
    rasterize_exact_coverage, rasterize_lines_and_points_into,
    rasterize_line_geodesic_lengths_m, rasterize_line_geodesic_lengths_m_with, ring_area_px,
    finite_points_bounds, ring_lon_shifts, ring_signed_area, snap_near_int, visit_densified_lonlat,
    wgs84_authalic_q, wgs84_geographic_cell_area_m2, wgs84_lonlat_segment_length_m,
    wgs84_radii_and_cos, visit_segment_cells,
};
pub use self::crs::parse_coord_crs_with_epsg;
pub use self::error::{ErrorKind, ZonalError};
pub use self::histogram::{
    AscendingBins, Binner, HistDtype, bin_edges, bin_of, sorted_bin_ranges, unsorted_counts,
    unsorted_weighted_counts,
};
pub use self::polygon::{
    MAX_POLYGON_VERTICES, PolygonMask, extract_geojson_crs, zone_geometry_to_geojson,
    zone_value_to_json,
};
pub use self::reducers::{
    PreparedZonalGeom, StreamingZonalAcc, WeightedGeom, WeightedStatsParams,
    compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_f64,
    compute_exact_grid_polygon_stats_in_crs, compute_exact_grid_polygon_stats_in_crs_f64,
    compute_typed_weighted_band_stats, compute_typed_weighted_f64_band_stats,
    compute_weighted_band_stats_with_params, compute_weighted_f64_band_stats_with_params,
    sort_f32_radix, weighted_valid_percent_and_masked,
};
pub use self::zones::{
    ColumnType, DefaultZoneStore, FgbFeatureStream, FgbZoneSource, GeometryType, SpatialFilter,
    ZoneColumn, ZoneCrsInfo, ZoneCrsMeta, ZoneFeature, ZoneFeatureStream, ZoneGeometry, ZoneHeader,
    ZoneReadMetrics, ZoneSource, ZoneValue,
};
#[cfg(feature = "parquet")]
pub use self::zones_parquet::{
    GeoparquetFeatureStream, GeoparquetZoneSource, wkb_to_zone_geometry,
};
