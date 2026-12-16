//! Zarr v2/v3, Kerchunk (JSON/Parquet), and Icechunk dataset reader, unified
//! [`ByteStoreZarrAdapter<S>`], per-context [`ZarrCaches`], and spatiotemporal cube & timeseries
//! extraction.

mod asset;
pub mod cache;
pub(crate) mod ctx;
mod grid_coords;
mod grid_plan;
mod reader;
mod reader_cube;
mod render_encode;
mod selection;
pub(crate) use self::selection::effective_zarr_nodata_scalar;
pub mod store_adapter;
mod store_open;

#[doc(hidden)]
pub mod grid;

#[doc(hidden)]
#[cfg(feature = "parquet")]
pub mod kerchunk_parquet;

#[doc(hidden)]
pub mod metadata;

#[doc(hidden)]
pub mod ops;

#[doc(hidden)]
pub mod render;

#[doc(hidden)]
pub mod tile;

#[doc(hidden)]
pub mod timeseries;

#[doc(hidden)]
pub mod timeseries_exec;

#[doc(hidden)]
#[cfg(feature = "zonal")]
pub mod zonal;
#[cfg(feature = "zonal")]
pub(crate) mod zonal_curvilinear;

use std::sync::Arc;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

#[cfg(all(
    feature = "zonal",
    feature = "stac",
    feature = "native-io",
    not(target_arch = "wasm32")
))]
pub(crate) use self::asset::compute_zarr_grid_stats;
pub use self::asset::{
    OpenedZarrAsset, TemporalRasterCube, ZarrAssetOpenOpts, ZarrOpenOpts,
    build_zarr_asset_info_value, open_zarr_asset, query_zarr_point_value, sample_zarr_footprint,
    sample_zarr_plane, zarr_asset_covers_bbox, zarr_zoom_range,
};
#[cfg(feature = "zonal")]
pub use self::asset::{
    compute_zarr_asset_stats_json, compute_zarr_asset_stats_typed, compute_zarr_polygon_stats,
};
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
    ByteStoreZarrAdapter, is_remote_zarr_uri, map_io_err, zarr_err_to_tiler_err,
};
#[cfg(feature = "zonal")]
pub use self::timeseries::TimeseriesZonesOutput;
pub use self::timeseries::{TimeseriesPointSeries, TimeseriesPointsOutput};
pub use cogzilla_zarr::ValidatedChunkEntry;

#[doc(hidden)]
pub use self::grid::{ZarrRectUvParams, plan_zarr_rect_uv};
#[doc(hidden)]
pub use self::grid_coords::{
    BuiltZarrRectCoords, CorePlane, PaddedPlane, WindowLayout, WindowLayoutError,
    ZarrExactInt64Plane, ZarrRectCoords, ZarrRectCoordsParams, build_zarr_rect_coords,
    sample_zarr_scalar,
};
#[doc(hidden)]
pub use self::grid_plan::{
    build_zarr_tile_plan, multiscale_downsample_factor, sample_zarr_footprint_grid,
    wgs84_bounds_for_geo, zarr_geo_covers_bbox, zoom_range_for_zarr_geo,
};
#[doc(hidden)]
#[cfg(feature = "parquet")]
pub use self::kerchunk_parquet::{DEFAULT_PARQUET_RECORD_SIZE, ParquetRefStore};
#[doc(hidden)]
pub use self::metadata::{
    ZarrMultiscaleTileParams, build_zarr_coordinate_json, build_zarr_dataset_dict_json,
    build_zarr_info_geojson, build_zarr_info_json, build_zarr_validate_json,
    resolve_default_multiscale_group, resolve_default_multiscale_target,
    resolve_multiscale_group_for_tile, resolve_multiscale_target_for_tile,
};
#[cfg(feature = "zonal")]
pub use self::ops::resolve_zarr_feature_bounds;
#[doc(hidden)]
pub use self::ops::{
    ResolvedProfileTarget, ZarrRenderSpecParams, build_zarr_render_spec,
    compile_zarr_pointwise_expressions, eval_scalar_plane_expr_f32, eval_scalar_plane_expr_f64,
    eval_zarr_expr_plane, format_zarr_stats_json, parse_lon_lat_pair, reproject_bbox_between_crs,
    reproject_zarr_wgs84_bounds, resolve_zarr_bbox_request, resolve_zarr_contours_bounds,
    resolve_zarr_profile_target, validate_point_query_spec, wrap_feature_statistics,
    zarr_bbox_to_wgs84, zarr_expression_max_band,
};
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
#[doc(hidden)]
pub use self::render_encode::window_blocks_as_band_source;
#[doc(hidden)]
pub use self::store_open::{
    is_kerchunk_parquet_store, open_icechunk_store, open_store_and_hierarchy_url,
    open_store_and_hierarchy_with_ref, zarr_validators_hash,
};
#[doc(hidden)]
pub use self::tile::{
    compute_contour_grid_dims, compute_preview_dims, parse_dims_ext, split_bbox_ext,
};
#[cfg(feature = "zonal")]
pub use self::timeseries::{
    PreparedFeatureSlots, PreparedZonesTimeseries, ZarrFeatureSlotParams, ZarrMaskSlotParams,
    ZarrZonesTimeseriesParams, eval_zone_slice_stats, prepare_feature_slots, prepare_mask_slots,
    timeseries_over_zones,
};
#[doc(hidden)]
pub use self::timeseries::{
    PreparedPointTimeseries, ZarrPointsTimeseriesParams, build_timeseries_plan, f64_to_json,
    is_points_geojson, slice_time_label, timeseries_at_points,
};
#[cfg(feature = "zonal")]
pub use self::timeseries_exec::run_zones_timeseries;
#[doc(hidden)]
pub use self::timeseries_exec::{
    TimeseriesNdjsonStream, TimeseriesOutput, run_batch_points_timeseries, run_point_timeseries,
};
#[doc(hidden)]
#[cfg(feature = "zonal")]
pub use self::zonal::{PreparedZarrZone, ZoneChunkPixel, ZoneChunkSlot};

/// Flush all cached Zarr refs, hierarchies, curvilinear BVHs, remote chunks, and shard indexes
/// stored in `ctx`.
pub fn clear_zarr_caches<S: CogBlockStore>(ctx: &TilerContext<S>) {
    ctx.zarr_caches.clear();
}

impl<S: CogBlockStore> TilerContext<S> {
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
