//! Zarr v2/v3, Kerchunk (JSON/Parquet), and Icechunk dataset reader, unified
//! [`ByteStoreZarrAdapter<S>`], per-context [`ZarrCaches`], and spatiotemporal cube & timeseries
//! extraction.

mod asset;
pub mod cache;
pub(crate) mod ctx;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod grid_coords;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod grid_plan;
mod reader;
mod reader_cube;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod render_encode;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod selection;
pub mod store_adapter;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod store_open;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod grid;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod grid;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod kerchunk_parquet;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod kerchunk_parquet;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod metadata;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod metadata;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod ops;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod ops;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod render;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod render;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod tile;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod tile;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod timeseries;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod timeseries;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod timeseries_exec;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod timeseries_exec;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod zonal;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod zonal;
#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
pub(crate) mod zonal_curvilinear;

use std::sync::Arc;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

pub use self::asset::{
    OpenedZarrAsset, TemporalRasterCube, ZarrAssetOpenOpts, ZarrOpenOpts,
    build_zarr_asset_info_value, compute_zarr_asset_stats_json, compute_zarr_asset_stats_typed,
    compute_zarr_polygon_stats, open_zarr_asset, query_zarr_point_value, sample_zarr_footprint,
    sample_zarr_plane, zarr_asset_covers_bbox, zarr_zoom_range,
};
pub use cogzilla_zarr::ValidatedChunkEntry;
pub use self::cache::{
    DataGeneration, MAX_ZARR_DECODED_CHUNK_CACHE_BYTES, MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES,
    MAX_ZARR_SHARD_INDEX_CACHE_BYTES, OpenId, RootObject, ZarrCacheStats, ZarrCaches,
    ZarrDecodedChunkCache, ZarrGeoCache, ZarrHierarchyCache, ZarrMetrics, ZarrMetricsSnapshot,
    ZarrRefCache, ZarrRemoteChunkCache, ZarrRootRevision, ZarrShardIndexCache, ZarrSourceRevision,
};
pub use self::reader::ZarrReader;
pub use self::render::try_build_zarr_render_plan;
pub use self::selection::{
    TemporalPlan, ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec,
};
pub use self::store_adapter::{
    ByteStoreZarrAdapter, ZarrByteStore, is_remote_zarr_uri, map_io_err, zarr_err_to_tiler_err,
};
pub use self::timeseries::{
    TimeseriesPointSeries, TimeseriesPointsOutput, TimeseriesZonesOutput,
};

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::grid::{ZarrRectPlan, ZarrRectUvParams, plan_zarr_rect_uv};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::grid_coords::{
    BuiltZarrRectCoords, CorePlane, PaddedPlane, WindowLayout, WindowLayoutError,
    ZarrExactInt64Plane, ZarrRectCoords, ZarrRectCoordsParams, build_zarr_rect_coords,
    sample_zarr_scalar,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::grid_plan::{
    build_zarr_tile_plan, multiscale_downsample_factor, sample_zarr_footprint_grid,
    wgs84_bounds_for_geo, zarr_geo_covers_bbox, zoom_range_for_zarr_geo,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::kerchunk_parquet::{
    DEFAULT_PARQUET_RECORD_SIZE, ParquetRefStore, is_kerchunk_parquet_store,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::metadata::{
    ZarrMultiscaleTileParams, build_zarr_coordinate_json, build_zarr_dataset_dict_json,
    build_zarr_info_geojson, build_zarr_info_json, build_zarr_validate_json,
    resolve_default_multiscale_group, resolve_default_multiscale_target,
    resolve_multiscale_group_for_tile, resolve_multiscale_target_for_tile,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::ops::{
    ResolvedProfileTarget, ZarrRenderSpecParams, build_zarr_render_spec,
    compile_zarr_pointwise_expressions, eval_scalar_plane_expr_f64, eval_zarr_expr_plane,
    format_zarr_stats_json, parse_lon_lat_pair, reproject_bbox_between_crs,
    reproject_zarr_wgs84_bounds, resolve_zarr_bbox_request, resolve_zarr_contours_bounds,
    resolve_zarr_feature_bounds, resolve_zarr_profile_target, validate_point_query_spec,
    wrap_feature_statistics, zarr_bbox_to_wgs84, zarr_expression_max_band,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::render::{
    ResolvedTemporalAxis, ZarrExactInt64EncodeParams, ZarrF64EncodeParams, ZarrGpuRenderParams,
    ZarrNonSpatialSliceParams, ZarrSelectionParams, configure_band_source, coord_range_hint,
    effective_zarr_nodata, encode_zarr_exact_int64_plane, encode_zarr_f64_plane, encode_zarr_npy,
    encode_zarr_plane_typed, encode_zarr_plane_with_halo_typed, encode_zarr_raw_tif,
    f32_plane_to_le_bytes, find_coord_meta, make_zarr_multiband_key, make_zarr_slab_key,
    resolve_non_spatial_slices_parts, resolve_temporal_axis_and_slices, resolve_zarr_selection,
    resolve_zarr_tif_dtype, try_render_zarr_gpu, zarr_exact_int64_dtype, zarr_wide_f64_dtype,
};
#[doc(hidden)]
pub use self::render_encode::encode_zarr_plane_raw_f32;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::render_encode::window_blocks_as_band_source;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::store_open::{
    open_icechunk_store, open_store_and_hierarchy_url, open_store_and_hierarchy_with_ref,
    zarr_validators_hash,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::tile::{
    compute_contour_grid_dims, compute_preview_dims, parse_dims_ext, split_bbox_ext,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::timeseries::{
    PreparedFeatureSlots, PreparedPointTimeseries, PreparedZonesTimeseries, ZarrFeatureSlotParams,
    ZarrMaskSlotParams, ZarrPointsTimeseriesParams, ZarrZonesTimeseriesParams,
    build_timeseries_plan, eval_zone_slice_stats, f64_to_json, is_points_geojson,
    prepare_feature_slots, prepare_mask_slots, slice_time_label, timeseries_at_points,
    timeseries_over_zones,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::timeseries_exec::{
    TimeseriesNdjsonStream, TimeseriesOutput, run_batch_points_timeseries, run_point_timeseries,
    run_zones_timeseries,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::zonal::{PreparedZarrZone, ZoneChunkPixel, ZoneChunkSlot};

#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use self::render::effective_zarr_nodata;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use self::render_encode::window_blocks_as_band_source;

/// Flush all cached Zarr refs, hierarchies, curvilinear BVHs, remote chunks, and shard indexes
/// stored in `ctx`.
pub fn clear_zarr_caches<S: CogBlockStore>(ctx: &TilerContext<S>) {
    ctx.zarr_caches.clear();
}

impl<S: CogBlockStore + ZarrByteStore> TilerContext<S> {
    /// Open a [`ZarrReader<S>`] backed by this context's store, [`ZarrCaches`], and [`crate::GpuBackend`].
    pub async fn open_zarr(
        &self,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<ZarrReader<S>>, TilerError> {
        ZarrReader::open(
            &self.store,
            &self.zarr_caches,
            self.gpu.clone(),
            Some(Arc::clone(&self.stats)),
            uri,
            variable,
            group,
            opts,
        )
        .await
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
