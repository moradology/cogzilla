//! Exact analytical (`exactextract`-style) scanline zonal statistics, band statistics,
//! histogram builders, and `GeoBox` vector label burning (`burn_zones_to_grid`).
//!
//! # Example
//!
//! ```
//! use cogzilla_zonal::{StatsOptions, compute_f64_band_stats, quantile_linear_type7};
//!
//! let sorted = [10.0, 20.0, 30.0, 40.0];
//! assert_eq!(quantile_linear_type7(&sorted, 0.5), 25.0);
//!
//! let stats = compute_f64_band_stats(&[10.0, 20.0, f64::NAN, 30.0], "b1", &StatsOptions::default());
//! assert_eq!(stats["mean"], 20.0);
//! assert_eq!(stats["valid_pixels"], 3);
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
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, ProjectedMaskWindow, ZonalGeomKind,
    densify_ring_lonlat_to_pixel, densify_ring_lonlat_with, geo_point_lon_shift,
    geo_ring_lon_shifts, geom_kind_for_mask, insert_empty_geom_fields, lonlat_to_dataset_crs,
    polygon_total_area_px, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m, ring_area_px, ring_lon_shifts, snap_near_int,
    wgs84_authalic_q, wgs84_geographic_cell_area_m2, wgs84_radii_and_cos,
};
pub use self::crs::parse_coord_crs_with_epsg;
pub use self::error::ZonalError;
pub use self::histogram::{
    AscendingBins, Binner, HistDtype, bin_edges, bin_of, sorted_bin_ranges, unsorted_counts,
    unsorted_weighted_counts,
};
pub use self::polygon::{
    PolygonMask, extract_geojson_crs, zone_geometry_to_geojson, zone_value_to_json,
};
pub use self::reducers::{
    StreamingZonalAcc, WeightedStatsParams, compute_exact_grid_polygon_stats,
    compute_exact_grid_polygon_stats_in_crs, compute_weighted_band_stats,
    compute_weighted_band_stats_with_geom, compute_weighted_band_stats_with_params,
    compute_weighted_f64_band_stats_with_geom, compute_weighted_f64_band_stats_with_params,
    sort_f32_radix, weighted_valid_percent_and_masked,
};
pub use self::zones::{
    ColumnType, DefaultZoneStore, FgbFeatureStream, FgbZoneSource, GeometryType, ZoneColumn,
    ZoneCrsInfo, ZoneCrsMeta, ZoneFeature, ZoneFeatureStream, ZoneGeometry, ZoneHeader,
    ZoneReadMetrics, ZoneSource, ZoneValue,
};
#[cfg(feature = "parquet")]
pub use self::zones_parquet::{
    GeoparquetFeatureStream, GeoparquetZoneSource, wkb_to_zone_geometry,
};
