//! `cogzilla-tiler`: core dataset reading, rendering, orthorectification, vector extraction,
//! statistics, and optional GPU acceleration for Cogzilla.
//!
//! Dual zero-compromise execution paths on [`DatasetReader`]:
//! 1. [`DatasetReader::read`] -> contiguous typed `(C, H, W)` [`RasterBuffer`] + validity mask
//! 2. [`DatasetReader::render`] -> zero-decode JPEG/WebP passthrough + fused SIMD/GPU tile render

#![forbid(unsafe_code)]

pub mod algorithm_math;
pub mod algorithms;
pub mod analytics;
pub mod array_type;
pub mod auto_rescale;
pub mod band_stats;
pub mod bbox;
pub mod block_store;
pub mod buffer;
pub mod cog;
pub mod cog_reader;
pub mod contours;
pub mod encode;
pub mod error;
pub mod geo;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[path = "gpu_backend/mod.rs"]
pub mod gpu_impl;
#[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
#[path = "gpu_stub.rs"]
pub mod gpu_impl;
pub mod gpu_zonal;
pub mod helpers;
pub mod metadata;
pub mod mosaic;
pub mod multi_cog;
pub mod ortho;
pub mod pgstac_ops;
pub mod plan;
pub mod pmtiles;
pub mod point_batch;
pub mod profile;
pub mod reader;
pub mod server_core;
pub mod stac;
pub mod statistics;
pub mod sync_map;
pub mod vector;
pub mod zarr;
pub mod zarr_seam;
pub mod zonal_ext;
pub mod zonal_grid;
pub mod zonal_native;

/// Unified GPU backend module re-exporting `GpuBackend` (hardware or CPU stub) plus
/// GPU-accelerated weighted polygon zonal stats helpers for `#855` & `#856`.
pub mod gpu {
    pub use crate::gpu_impl::*;
    pub use crate::gpu_zonal::{try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};
}

pub use crate::algorithms::{
    ALGORITHMS, AlgorithmDef, AlgorithmId, AlgorithmKind, DemDefaults, DemParams,
    SUPPORTED_ALGORITHMS, dem_defaults, get_algorithm_json, is_supported_algorithm,
    list_algorithms_json, lookup_algorithm, resolve_dem_algorithm, resolve_dem_spec,
};
pub use crate::auto_rescale::AutoRescaleCache;
pub use crate::block_store::CogBlockStore;
pub use crate::buffer::{
    BandBuffer, BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage,
};
pub use crate::cog::{BandRequest, EngineStats, TileRequest, TilerContext};
pub use crate::cog_reader::CogReader;
pub use crate::encode::{encode_npy_f32_planes, encode_rgba_output, raster_content_type};
pub use crate::error::{TilerError, asset_fetch_error, tolerate_asset_failure};
pub use crate::mosaic::{
    FoldGpuExt, MOSAIC_SCENES_AHEAD, MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec,
};
pub use crate::multi_cog::{MultiCogReader, cogs_share_base_grid, validate_multi_cog_grid};
pub use crate::ortho::{OrthoOptions, PrefetchedDem, ResolvedCogRpc};
pub use crate::plan::{
    BandSelection, ContourExtractSpec, DatasetInfo, DatasetStatistics, DatasetStatsOpts,
    EncodedOutput, MAX_CONTOUR_LEVELS, PointOpts, PointResult, ReadOpts, RenderPlan, RenderStyle,
    TilerOutputFormat, VectorExtractMode,
};
pub use crate::reader::{DatasetReader, encode_raster_buffer};
pub use crate::stac::{StacItem, StacMultiEpochReader, StacReader};
pub use crate::zarr::{
    ByteStoreZarrAdapter, OpenedZarrAsset, TemporalRasterCube, ZarrByteStore, ZarrCacheStats,
    ZarrCaches, ZarrMetrics, ZarrOpenOpts, ZarrReader, ZarrReaderOpener, clear_zarr_caches,
};
pub use crate::zarr_seam::{BoxZarrFuture, ZarrAssetHandle, ZarrAssetOpener};
