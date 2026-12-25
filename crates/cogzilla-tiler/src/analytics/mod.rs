//! Batch multi-point and geodesic/native profile sampling across COG, STAC, Mosaic, and Zarr.

#[doc(hidden)]
pub mod cog_ops;

#[doc(hidden)]
pub mod parse;

#[doc(hidden)]
pub mod sample;

#[cfg(feature = "vector")]
pub mod viewshed;

#[cfg(feature = "zonal")]
pub use cog_ops::{CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats};
#[doc(hidden)]
pub use cog_ops::{ResolvedCogMapBboxes, resolve_cog_map_crs_and_bboxes};

pub use parse::{apply_batch_expression, discretize_cog_profile, select_matrix_bands};
#[doc(hidden)]
pub use parse::{build_points_response_json, build_profile_response_json};

pub use sample::sample_cog_matrix;
#[cfg(feature = "mosaic")]
pub use sample::{MosaicSampleOpts, sample_mosaic_matrix};
#[cfg(feature = "stac")]
#[doc(hidden)]
pub use sample::{StacSampleOpts, sample_stac_matrix};
#[cfg(feature = "zarr")]
#[doc(hidden)]
pub use sample::{
    finish_zarr_profile_bands_json, finish_zarr_profile_bands_json_with_complex_mode,
    sample_zarr_points_bands_json, sample_zarr_points_bands_json_with_complex_mode,
};
