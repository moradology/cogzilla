//! Batch multi-point and geodesic/native profile sampling across COG, STAC, Mosaic, and Zarr.

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod cog_ops;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod cog_ops;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod parse;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod parse;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod sample;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod sample;

pub use cog_ops::{CogStacItemOpts, build_cog_stac_item, compute_cog_whole_dem_stats};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use cog_ops::{ResolvedCogMapBboxes, resolve_cog_map_crs_and_bboxes};

pub use parse::{apply_batch_expression, discretize_cog_profile, select_matrix_bands};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use parse::{build_points_response_json, build_profile_response_json};

#[cfg(feature = "mosaic")]
pub use sample::{MosaicSampleOpts, sample_mosaic_matrix};
#[cfg(all(feature = "stac", feature = "server-compat"))]
#[doc(hidden)]
pub use sample::{StacSampleOpts, sample_stac_matrix};
#[cfg(all(feature = "zarr", feature = "server-compat"))]
#[doc(hidden)]
pub use sample::{
    ZarrPointsJsonRequest, ZarrProfileJsonRequest, finish_zarr_profile_bands_json,
    finish_zarr_profile_json, sample_zarr_points_bands_json, sample_zarr_points_json,
};
pub use sample::sample_cog_matrix;
