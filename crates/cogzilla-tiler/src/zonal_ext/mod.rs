//! Unified `DatasetReader` zonal statistics pipeline (#856):
//! - Native-grid exact multi-COG expression & mosaic fold zonal stats (`native`)
//! - Generic streaming `ZoneSource` (`GeoJSON`, FlatGeobuf `.fgb`, GeoParquet `zones_url`) returning
//!   structured [`ZoneStatsRecord`]s (`stream`)
//! - `GeoBox`-aligned zone burning convenience wrapper ([`burn_zones_to_geobox`])

pub mod native;
pub mod stream;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod zones;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod zones;

#[cfg(feature = "mosaic")]
pub use native::{MosaicFoldStatsParams, compute_native_exact_mosaic_fold_stats};
pub use native::{
    MultiCogExprStatsParams, burn_zones_to_geobox, compute_native_exact_multi_cog_expr_stats,
    compute_native_exact_polygon_stats,
};
pub use cogzilla_zonal::zones::SpatialFilter;
pub use stream::{
    ZoneStatsRecord, ZoneStreamOptions, collect_zone_stats, compute_dataset_polygon_stats,
    compute_dataset_polygon_stats_with_mode, compute_dataset_zone_stats,
    compute_dataset_zone_stats_with_mode, intersect_wgs84_bounds, open_zone_stream,
    parse_crs_identifier, process_zone_batch, resolve_zone_crs_and_bbox,
};
