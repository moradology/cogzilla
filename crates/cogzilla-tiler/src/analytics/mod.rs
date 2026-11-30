//! Batch multi-point and geodesic/native profile sampling across COG, STAC, Mosaic, and Zarr.

pub mod cog_ops;
pub mod parse;
pub mod sample;

pub use cog_ops::{
    CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats,
    query_cogs_point_with_ortho, query_single_cog_point_with_ortho,
    resolve_cog_map_crs_and_bboxes,
};

pub use parse::{
    apply_batch_expression, build_points_response_json, build_profile_response_json,
    discretize_cog_profile, parse_points_body, prepare_zarr_profile, select_matrix_bands,
};
pub use sample::{
    MosaicSampleOpts, StacSampleOpts, finish_zarr_profile_json, sample_cog_matrix,
    sample_mosaic_matrix, sample_stac_matrix, sample_zarr_points_json,
};
