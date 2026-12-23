//! Domain operations backing pgSTAC mosaic routes (algorithms, warping, planes, encoding, stats, bitemporal).

pub mod algorithms;
pub mod algorithms_eval;
#[cfg(feature = "native-io")]
pub mod bitemporal_ops;
#[cfg(feature = "native-io")]
pub mod crs_mosaic;
pub mod encoding;
#[cfg(all(test, feature = "native-io"))]
mod first_open;
#[cfg(feature = "native-io")]
pub mod planes;
pub mod point_ops;
#[cfg(feature = "native-io")]
pub mod stats_ops;
#[cfg(feature = "native-io")]
pub mod tile_ops;
pub mod tms_ops;
#[cfg(feature = "native-io")]
pub mod warp_io;
pub mod warp_math;

pub use self::algorithms::BandAlgorithm;
pub use self::algorithms_eval::{crop, gradient};
#[cfg(feature = "native-io")]
pub use self::bitemporal_ops::{
    TemporalRasterParams, TemporalTileGeom, TemporalWindowScenes, TemporalWindowSig,
    composite_windows_point, composite_windows_raster, compute_temporal_feature_stats,
    encode_raw_f32_or_npy, resolve_temporal_part_dims, resolve_temporal_tile_geom,
    temporal_window_cache_sig,
};
#[cfg(feature = "native-io")]
pub use self::crs_mosaic::{
    CrsMosaicParams, compute_part_planes_dims, open_first_scene_cogs, render_crs_bbox_mosaic,
};
pub use self::encoding::{
    MAX_COLORMAP_INTERVALS, MapAfterFormula, MosaicColormap, one_grey_band, paint_bands,
};
#[cfg(feature = "native-io")]
pub use self::planes::{
    AssetRead, BurnMaskFn, ItemBands, Look, MAX_BANDS_PER_ITEM, MAX_PLANE_VALUES, PartMask,
    PlanesTile, Reading, Window, WindowReadParams,
};
#[cfg(feature = "native-io")]
pub use self::point_ops::sample_mosaic_points;
pub use self::point_ops::{apply_point_asset_math, point_expression};
#[cfg(feature = "native-io")]
pub use self::stats_ops::{
    MAX_COVER_SIDE, MAX_STATS_PIXELS, MAX_STATS_VALUES, StatsPlanes, StatsPlanesParams,
    compute_feature_stats_planes, polygons_of_collection, resolve_empty_stats_descriptions,
};
#[cfg(feature = "native-io")]
pub use self::tile_ops::{WebMercatorTileParams, render_web_mercator_mosaic_tile};
pub use self::tms_ops::{
    PixelSelectionParamError, bbox_3857_to_wgs84_polygon, burn_polygon_counts, burn_polygon_mask,
    compute_band_statistics_from_planes, coords_in_degrees, float32_bins,
    grid_extent_wgs84_mercator, mosaic_item_assets_to_catalog_scene, pad_degenerate_wgs84_bbox,
    parse_pixel_selection_with_quality, parse_tms_tile_addr, planes_read_all_exprs,
    resolve_item_bbox_placed, resolve_part_bboxes, rings_on_grid, tile_polygon_wgs84,
    tms_tile_polygon_wgs84, tms_tilejson_extent, validate_renderer_assets, wants_planes_mosaic,
};
#[cfg(feature = "native-io")]
pub use self::warp_io::{ResampledPlanesParams, WarpNearestParams, resampled_planes, warp_nearest};
pub use self::warp_math::{
    AssetBands, AssetSpec, MAX_HELD_BYTES, MAX_PART_SIDE, MAX_WORKING_BYTES, PICTURE_TOLERANCE,
    PartSize, WarpPath, Wgs84Grid, approx_scanline, asset_bands, band_math, check_working_bytes,
    curved_scanline, engine_gathers_too_little, f32s, fold_within_limits, gdal_overview_level,
    in_raster_type, near_pixel_edge, nodata_fits, part_dims, posted_geojson_3857_to_4326,
    resize_nearest, row_source_positions, source_cell, warped_grid, warped_resolution,
    warped_resolution_crs,
};
pub use crate::encode::{GEOTIFF_CONTENT_TYPE, encode_picture, npy_array, rgba_to_npy_u8};
pub use crate::style::paint::{formula_levels, rescale_byte};
pub use cogzilla_rt::text::python_float;
