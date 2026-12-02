//! Batch multi-point and geodesic/native profile sampling across COG, STAC, Mosaic, and Zarr.

pub mod cog_ops;
pub mod parse;
pub mod sample;

pub use cog_ops::{
    CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats,
    resolve_cog_map_crs_and_bboxes,
};

#[cfg(feature = "zarr")]
pub use parse::prepare_zarr_profile;
pub use parse::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    discretize_cog_profile, parse_points_body, select_matrix_bands,
};
#[cfg(feature = "mosaic")]
pub use sample::{MosaicSampleOpts, sample_mosaic_matrix};
#[cfg(feature = "stac")]
pub use sample::{StacSampleOpts, sample_stac_matrix};
#[cfg(feature = "zarr")]
pub use sample::{
    ZarrPointsJsonRequest, ZarrProfileJsonRequest, finish_zarr_profile_bands_json,
    finish_zarr_profile_json, sample_zarr_points_bands_json, sample_zarr_points_json,
};
pub use sample::sample_cog_matrix;
