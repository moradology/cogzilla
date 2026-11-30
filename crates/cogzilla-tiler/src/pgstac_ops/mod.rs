//! Domain operations backing pgSTAC mosaic routes (algorithms, warping, planes, encoding, stats, bitemporal).

pub mod algorithms;
pub mod algorithms_eval;
#[cfg(feature = "native-io")]
pub mod bitemporal_ops;
#[cfg(feature = "native-io")]
pub mod crs_mosaic;
pub mod encoding;
#[cfg(feature = "native-io")]
pub mod planes;
pub mod point_ops;
#[cfg(feature = "native-io")]
pub mod stats_ops;
#[cfg(feature = "native-io")]
pub mod tile_ops;
#[cfg(feature = "native-io")]
pub mod warp_io;
pub mod warp_math;

pub use self::algorithms::BandAlgorithm;
pub use self::algorithms_eval::{crop, gradient};
#[cfg(feature = "native-io")]
pub use self::bitemporal_ops::{
    TemporalRasterParams, TemporalWindowScenes, composite_windows_point, composite_windows_raster,
};
#[cfg(feature = "native-io")]
pub use self::crs_mosaic::{CrsMosaicCallbacks, CrsMosaicParams, render_crs_bbox_mosaic};
pub use self::encoding::{
    GEOTIFF_CONTENT_TYPE, MAX_COLORMAP_INTERVALS, MapAfterFormula, MosaicColormap, as_geotiff,
    encode_picture, formula_levels, grey_png, npy_array, npy_as_geotiff, one_grey_band,
    paint_bands, png_of_16_bits, python_float, rescale_byte, rgba_to_npy_u8,
};
#[cfg(feature = "native-io")]
pub use self::planes::{
    AssetRead, BurnMaskFn, ItemBands, Look, MAX_BANDS_PER_ITEM, MAX_PLANE_VALUES, PartMask,
    PlanesTile, Reading, Window,
};
#[cfg(feature = "native-io")]
pub use self::point_ops::sample_mosaic_points;
pub use self::point_ops::{apply_point_asset_math, point_expression};
#[cfg(feature = "native-io")]
pub use self::stats_ops::{
    MAX_COVER_SIDE, MAX_STATS_PIXELS, MAX_STATS_VALUES, StatsPlanes, StatsPlanesParams,
    compute_feature_stats_planes, polygons_of_collection,
};
#[cfg(feature = "native-io")]
pub use self::tile_ops::{
    WebMercatorTileCallbacks, WebMercatorTileParams, render_web_mercator_mosaic_tile,
};
#[cfg(feature = "native-io")]
pub use self::warp_io::{resampled_planes, warp_nearest};
pub use self::warp_math::{
    AssetBands, AssetSpec, MAX_HELD_BYTES, MAX_PART_SIDE, MAX_WORKING_BYTES, PICTURE_TOLERANCE,
    PartSize, WarpPath, Wgs84Grid, approx_scanline, asset_bands, band_math, check_working_bytes,
    curved_scanline, engine_gathers_too_little, f32s, fold_within_limits, gdal_overview_level,
    in_raster_type, near_pixel_edge, nodata_fits, part_dims, posted_geojson_3857_to_4326,
    resize_nearest, row_source_positions, source_cell, warped_grid, warped_resolution,
    warped_resolution_crs,
};
