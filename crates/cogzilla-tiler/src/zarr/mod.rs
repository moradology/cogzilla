//! Zarr v2/v3, Kerchunk (JSON/Parquet), and Icechunk dataset reader, unified
//! [`ByteStoreZarrAdapter<S>`], per-context [`ZarrCaches`], and spatiotemporal cube & timeseries
//! extraction.

mod asset;
pub mod cache;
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
pub use self::cache::{
    MAX_ZARR_DECODED_CHUNK_CACHE_BYTES, MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES,
    MAX_ZARR_SHARD_INDEX_CACHE_BYTES, ZarrCacheStats, ZarrCaches, ZarrDecodedChunkCache,
    ZarrGeoCache, ZarrHierarchyCache, ZarrMetrics, ZarrMetricsSnapshot, ZarrRefCache,
    ZarrRemoteChunkCache, ZarrShardIndexCache,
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
    ResolvedTemporalAxis, ZarrCoordsRenderParams, ZarrExactInt64EncodeParams, ZarrF64EncodeParams,
    ZarrGpuRenderParams, ZarrNonSpatialSliceParams, ZarrRectScalarParams, ZarrSelectionParams,
    ZarrWindowReadParams, configure_band_source, coord_range_hint, effective_zarr_nodata,
    encode_zarr_exact_int64_plane, encode_zarr_f64_plane, encode_zarr_npy,
    encode_zarr_plane_typed, encode_zarr_plane_with_halo_typed, encode_zarr_raw_tif,
    f32_plane_to_le_bytes, find_coord_meta, make_zarr_multiband_key, make_zarr_slab_key,
    read_zarr_window, render_zarr_rect_scalar_plane, resolve_non_spatial_slices_parts,
    resolve_temporal_axis_and_slices, resolve_zarr_selection, resolve_zarr_tif_dtype,
    try_render_zarr_gpu, zarr_exact_int64_dtype, zarr_wide_f64_dtype,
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
    ZarrPointQueryParams, ZarrTileFast256Params, ZarrTileRenderParams, ZarrWholeStatsParams,
    compute_contour_grid_dims, compute_preview_dims, compute_zarr_whole_stats_json,
    parse_dims_ext, split_bbox_ext,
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
pub use self::zonal::{
    PreparedZarrZone, ZarrAssetMaskStatsParams, ZarrMaskStatsParams, ZoneChunkPixel, ZoneChunkSlot,
    compute_zarr_mask_stats, compute_zarr_mask_stats_for_asset,
};

#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use self::render::{ZarrCoordsRenderParams, effective_zarr_nodata};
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
mod tests {
    use super::*;
    use crate::plan::{
        DatasetStatsOpts, PointOpts, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat,
    };
    use crate::reader::DatasetReader;
    use cogzilla_io::{ByteStore, MemoryByteStore};
    use cogzilla_kernel::{ColormapName, OutputFormat};
    use cogzilla_proj::CrsModel;
    use cogzilla_tms::GeoBox;
    use cogzilla_zarr::ZarrGrid;
    use cogzilla_zonal::{PolygonMask, StatCount, StatsOptions};
    use serde_json::json;

    fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Build a 2D Zarr v2 consolidated store in `MemoryByteStore`.
    fn insert_v2_2d_store(mem: &MemoryByteStore, base: &str) {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "temp/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        mem.insert(
            format!("{base}/x/0"),
            f64_le_bytes(&[0.5, 1.5, 2.5, 3.5]),
        );
        mem.insert(
            format!("{base}/y/0"),
            f64_le_bytes(&[3.5, 2.5, 1.5, 0.5]),
        );
        let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 10.0).collect();
        mem.insert(format!("{base}/temp/0.0"), f32_le_bytes(&grid));
    }

    /// Build a 3D `(time=4, y=4, x=4)` Zarr v2 consolidated store in `MemoryByteStore`.
    fn insert_v2_3d_temporal_store(mem: &MemoryByteStore, base: &str) {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "time/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "time/.zattrs": {
                    "_ARRAY_DIMENSIONS": ["time"],
                    "units": "days since 2024-01-01"
                },
                "x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "temp/.zarray": {
                    "zarr_format": 2, "shape": [4, 4, 4], "chunks": [2, 4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        mem.insert(
            format!("{base}/time/0"),
            f64_le_bytes(&[0.0, 1.0, 2.0, 3.0]),
        );
        mem.insert(
            format!("{base}/x/0"),
            f64_le_bytes(&[0.5, 1.5, 2.5, 3.5]),
        );
        mem.insert(
            format!("{base}/y/0"),
            f64_le_bytes(&[3.5, 2.5, 1.5, 0.5]),
        );
        // Chunk 0 (t=0,1): values 10 + 10*t
        let mut c0 = Vec::with_capacity(32);
        for t in 0..2 {
            for _ in 0..16 {
                c0.push(10.0 + 10.0 * (t as f32));
            }
        }
        mem.insert(format!("{base}/temp/0.0.0"), f32_le_bytes(&c0));
        // Chunk 1 (t=2,3): values 10 + 10*t
        let mut c1 = Vec::with_capacity(32);
        for t in 2..4 {
            for _ in 0..16 {
                c1.push(10.0 + 10.0 * (t as f32));
            }
        }
        mem.insert(format!("{base}/temp/1.0.0"), f32_le_bytes(&c1));
    }

    /// Build a 2D curvilinear `(y=4, x=4)` Zarr v2 store with 2D `lon` & `lat` coordinate arrays.
    fn insert_v2_curvilinear_store(mem: &MemoryByteStore, base: &str) {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "lon/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"], "standard_name": "longitude" },
                "lat/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"], "standard_name": "latitude" },
                "sst/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "sst/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"], "coordinates": "lat lon" }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        let mut lons = Vec::with_capacity(16);
        let mut lats = Vec::with_capacity(16);
        let mut vals = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                lons.push(10.0 + (c as f64) * 1.0 + (r as f64) * 0.1);
                lats.push(23.0 - (r as f64) * 1.0 + (c as f64) * 0.05);
                vals.push(20.0 + (r * 4 + c) as f32);
            }
        }
        mem.insert(format!("{base}/lon/0.0"), f64_le_bytes(&lons));
        mem.insert(format!("{base}/lat/0.0"), f64_le_bytes(&lats));
        mem.insert(format!("{base}/sst/0.0"), f32_le_bytes(&vals));
    }

    #[tokio::test]
    async fn zarr_reader_v2_read_render_point_stats_and_mvt_contours() {
        let mem = MemoryByteStore::new();
        insert_v2_2d_store(&mem, "mem://v2.zarr");
        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

        let reader = ctx
            .open_zarr("mem://v2.zarr", Some("temp"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open v2 zarr");

        assert_eq!(reader.variables(), vec!["temp"]);
        let info = reader.info();
        assert_eq!((info.width, info.height, info.band_count), (4, 4, 1));

        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4)
            .expect("geobox");
        let buf = reader.read(&geobox, &ReadOpts::default()).await.expect("read");
        assert_eq!((buf.width(), buf.height(), buf.bands()), (4, 4, 1));
        let vals = buf.band_f32_slice(0).expect("f32 band");
        assert!((vals[0] - 10.0).abs() < 1e-3);
        assert!((vals[15] - 160.0).abs() < 1e-3);

        // Render PNG
        let png_plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 200.0),
                colormap: ColormapName::Viridis,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        let png = reader.render(&geobox, &png_plan).await.expect("render png");
        assert_eq!(png.content_type, "image/png");
        assert!(png.bytes.starts_with(b"\x89PNG"));

        // Render MVT contours (#813)
        let mvt_plan = RenderPlan::new(
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: crate::plan::VectorExtractMode::Contours,
                spec: crate::plan::ContourExtractSpec {
                    increment: 25.0,
                    minz: Some(25.0),
                    maxz: Some(150.0),
                    max_levels: 32,
                },
                mvt_extent: 4096,
                mvt_buffer: 0,
                corner_lattice: false,
            },
            TilerOutputFormat::Mvt,
        );
        let mvt = reader.render(&geobox, &mvt_plan).await.expect("render mvt");
        assert_eq!(mvt.content_type, "application/vnd.mapbox-vector-tile");
        assert!(!mvt.bytes.is_empty());

        // Point query
        let pt = reader.point(0.5, 3.5, &PointOpts::default()).await.expect("point");
        assert_eq!(pt.values.len(), 1);
        assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);

        // Typed DatasetStatistics
        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .expect("statistics");
        let b1 = stats.bands.get("b1").expect("b1 stats");
        assert!(matches!(b1.valid_pixels, StatCount::Int(16)));
        assert!((b1.mean.unwrap() - 85.0).abs() < 1e-3);
    }

    #[tokio::test]
    async fn zarr_geo_cache_reuses_curvilinear_bvh_across_opens() {
        let mem = MemoryByteStore::new();
        insert_v2_curvilinear_store(&mem, "mem://curv.zarr");
        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

        let r1 = ctx
            .open_zarr("mem://curv.zarr", Some("sst"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("first open");
        assert!(matches!(r1.asset.geo.grid, ZarrGrid::Curvilinear2D(_)));
        let st1 = ctx.zarr_caches.stats();
        assert_eq!(st1.geo_cache_misses, 1);
        assert_eq!(st1.geo_cache_hits, 0);

        let r2 = ctx
            .open_zarr("mem://curv.zarr", Some("sst"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("second open");
        let st2 = ctx.zarr_caches.stats();
        assert_eq!(st2.geo_cache_misses, 1, "BVH must not be rebuilt on second open");
        assert_eq!(st2.geo_cache_hits, 1, "ZarrGeoCache must serve cached Curvilinear2D BVH");
        assert!(Arc::ptr_eq(&r1.asset.geo, &r2.asset.geo));

        // Clearing caches resets occupancy.
        clear_zarr_caches(&ctx);
        assert_eq!(ctx.zarr_caches.stats().hierarchy_cache_entries, 0);
    }

    #[tokio::test]
    async fn zarr_reader_temporal_reducers_and_timeseries() {
        let mem = MemoryByteStore::new();
        insert_v2_3d_temporal_store(&mem, "mem://cube.zarr");
        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

        let reader = ctx
            .open_zarr("mem://cube.zarr", Some("temp"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open 3d zarr");
        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4)
            .expect("geobox");

        // 1. Temporal reducer: mean (mean of 10, 20, 30, 40 = 25)
        let mean_opts = ZarrOpenOpts {
            temporal_op: Some("mean".into()),
            decode_times: true,
            require_pinned: true,
            ..ZarrOpenOpts::default()
        };
        let mean_reader = ctx
            .open_zarr("mem://cube.zarr", Some("temp"), None, &mean_opts)
            .await
            .expect("open temporal mean");
        let mean_buf = mean_reader
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("read temporal mean");
        let mean_vals = mean_buf.band_f32_slice(0).expect("f32");
        assert!((mean_vals[0] - 25.0).abs() < 1e-3);

        // 3. Temporal reducer: theil_sen slope (+10.0 per day)
        let ts_opts = ZarrOpenOpts {
            temporal_op: Some("theil_sen".into()),
            trend_unit: Some("day".into()),
            decode_times: true,
            require_pinned: true,
            ..ZarrOpenOpts::default()
        };
        let ts_reader = ctx
            .open_zarr("mem://cube.zarr", Some("temp"), None, &ts_opts)
            .await
            .expect("open temporal theil_sen");
        let ts_buf = ts_reader
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("read theil_sen");
        assert!((ts_buf.band_f32_slice(0).unwrap()[0] - 10.0).abs() < 1e-2);

        // 4. timeseries_at_points
        let pts = reader
            .timeseries_at_points(&[], true, &[(0.5, 3.5), (2.5, 1.5)], None, false)
            .await
            .expect("timeseries_at_points");
        assert_eq!(pts.times.len(), 4);
        assert_eq!(pts.series.len(), 2);
        assert_eq!(
            pts.series[0].values,
            vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0)]
        );

        // 5. timeseries_over_zones
        let poly_json = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("mask");
        let zones = reader
            .timeseries_over_zones(&[], true, &[mask], false, None, false, &StatsOptions::default())
            .await
            .expect("timeseries_over_zones");
        assert_eq!(zones.times.len(), 4);
        assert_eq!(zones.zones.len(), 1);
        assert_eq!(zones.zones[0].len(), 4);
        assert!((zones.zones[0][0]["mean"].as_f64().unwrap() - 10.0).abs() < 1e-3);
        assert!((zones.zones[0][3]["mean"].as_f64().unwrap() - 40.0).abs() < 1e-3);
    }

    #[tokio::test]
    async fn memory_byte_store_list_prefix_scans_sorted_relative_keys() {
        let mem = MemoryByteStore::new();
        mem.insert("mem://repo/refs/branch.main/0002.json", b"{}".as_slice());
        mem.insert("mem://repo/refs/branch.main/0001.json", b"{}".as_slice());
        mem.insert("mem://repo/refs/tag.v1/ref.json", b"{}".as_slice());
        let listed = mem
            .list_prefix("mem://repo/refs/branch.main/", 10)
            .await
            .expect("list_prefix");
        assert_eq!(listed, vec!["0001.json", "0002.json"]);
    }

    #[test]
    fn zarr_alg_from_name_delegates_to_canonical_resolve_dem_spec() {
        let p = crate::algorithms::DemParams::default();
        for name in [
            "hillshade",
            "multidirectional_hillshade",
            "shaded_relief",
            "slope",
            "aspect",
            "curvature",
            "tri",
            "roughness",
            "tpi",
            "svf",
            "openness",
            "shadows",
            "terrarium",
            "terrainrgb",
            "contours",
            "ceil",
            "floor",
            "bitonal",
            "lee",
            "gamma_map",
            "refined_lee",
            "isobands",
            "polygonize",
        ] {
            assert!(
                ZarrAlg::from_name(name, &p, 0.5, 7, 1.0, false).is_ok(),
                "expected algorithm '{name}' to resolve"
            );
        }
    }

    fn insert_v2_utm_store(
        mem: &MemoryByteStore,
        base: &str,
        width: usize,
        height: usize,
        bbox: [f64; 4],
    ) {
        let dx = (bbox[2] - bbox[0]) / width as f64;
        let dy = (bbox[3] - bbox[1]) / height as f64;
        let xs: Vec<f64> = (0..width).map(|c| bbox[0] + (c as f64 + 0.5) * dx).collect();
        let ys: Vec<f64> = (0..height).map(|r| bbox[3] - (r as f64 + 0.5) * dy).collect();
        let vals = vec![42.0_f32; width * height];
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "x/.zarray": {
                    "zarr_format": 2, "shape": [width], "chunks": [width],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "projection_x_coordinate" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [height], "chunks": [height],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "projection_y_coordinate" },
                "band/.zarray": {
                    "zarr_format": 2, "shape": [height, width], "chunks": [height, width],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "band/.zattrs": {
                    "_ARRAY_DIMENSIONS": ["y", "x"],
                    "proj:code": "EPSG:32610"
                }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        mem.insert(format!("{base}/x/0"), f64_le_bytes(&xs));
        mem.insert(format!("{base}/y/0"), f64_le_bytes(&ys));
        mem.insert(format!("{base}/band/0.0"), f32_le_bytes(&vals));
    }

    #[tokio::test]
    async fn zarr_and_geotiff_line_length_is_physical_metres_and_resolution_invariant() {
        use cogzilla_raster::SampleType;
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
        };
        use crate::zonal_native::compute_native_exact_polygon_stats;

        let bbox = [500_000.0, 4_200_000.0, 500_600.0, 4_200_600.0];
        let utm = CrsModel::from_epsg(32610).expect("UTM 10N");
        let (lon0, lat0) = utm.to_lonlat_deg(500_120.0, 4_200_300.0);
        let (lon1, lat1) = utm.to_lonlat_deg(500_420.0, 4_200_300.0);
        let line_json = json!({
            "type": "LineString",
            "coordinates": [[lon0, lat0], [lon1, lat1]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&line_json, None).expect("line mask");

        let mem = MemoryByteStore::new();
        insert_v2_utm_store(&mem, "mem://utm30.zarr", 20, 20, bbox);
        insert_v2_utm_store(&mem, "mem://utm60.zarr", 10, 10, bbox);

        let make_utm_cog = |w: u32, h: u32| -> Vec<u8> {
            let vals = vec![42.0_f32; (w * h) as usize];
            let raw = f32_le_bytes(&vals);
            write_geotiff_typed_f32_chw_with_options(
                &raw,
                SampleType::Float32,
                None,
                None,
                |v| v,
                GeoTiffGridSpec {
                    width: w,
                    height: h,
                    bbox,
                    epsg: 32610,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        };
        mem.insert("mem://utm30.tif", make_utm_cog(20, 20));
        mem.insert("mem://utm60.tif", make_utm_cog(10, 10));

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let opts = StatsOptions::default();

        let zarr30 = ctx
            .open_zarr("mem://utm30.zarr", Some("band"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open zarr 30m");
        let zarr60 = ctx
            .open_zarr("mem://utm60.zarr", Some("band"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open zarr 60m");

        let z30_stats = zarr30
            .mask_statistics_json(&mask, true, false, None, &opts, false)
            .await
            .expect("zarr 30m stats");
        let z30_unweighted_stats = zarr30
            .mask_statistics_json(&mask, false, false, None, &opts, false)
            .await
            .expect("zarr 30m unweighted stats");
        let z60_stats = zarr60
            .mask_statistics_json(&mask, true, false, None, &opts, false)
            .await
            .expect("zarr 60m stats");

        let cog30 = ctx.open_cog("mem://utm30.tif").await.expect("open cog 30m");
        let cog60 = ctx.open_cog("mem://utm60.tif").await.expect("open cog 60m");
        let c30_stats = compute_native_exact_polygon_stats(
            &ctx,
            &cog30,
            &utm,
            &mask,
            0,
            false,
            None,
            &opts,
        )
        .await
        .expect("cog 30m stats")
        .expect("native cog 30m");
        let c60_stats = compute_native_exact_polygon_stats(
            &ctx,
            &cog60,
            &utm,
            &mask,
            0,
            false,
            None,
            &opts,
        )
        .await
        .expect("cog 60m stats")
        .expect("native cog 60m");

        let z30_len = z30_stats["b1"]["length"].as_f64().expect("zarr 30m length");
        let z30_unw_len = z30_unweighted_stats["b1"]["length"]
            .as_f64()
            .expect("zarr 30m unweighted length");
        let z60_len = z60_stats["b1"]["length"].as_f64().expect("zarr 60m length");
        let c30_len = c30_stats["b1"]["length"].as_f64().expect("cog 30m length");
        let c60_len = c60_stats["b1"]["length"].as_f64().expect("cog 60m length");

        for (label, len) in [
            ("zarr 30m", z30_len),
            ("zarr 30m unweighted", z30_unw_len),
            ("zarr 60m", z60_len),
            ("cog 30m", c30_len),
            ("cog 60m", c60_len),
        ] {
            assert!(
                (len - 300.0).abs() < 1.0,
                "{label} length expected ~300 m (physical metres, not pixels), got {len}"
            );
        }
        assert!(
            (z30_len - c30_len).abs() < 1e-6,
            "Zarr 30m ({z30_len}) must match GeoTIFF 30m ({c30_len})"
        );
        assert!(
            (z60_len - c60_len).abs() < 1e-6,
            "Zarr 60m ({z60_len}) must match GeoTIFF 60m ({c60_len})"
        );
        assert!(
            (z30_len - z60_len).abs() < 1e-2,
            "line length must stay invariant across 30m ({z30_len}) vs 60m ({z60_len}) grids"
        );
        assert!(
            (z30_len - z30_unw_len).abs() < 1e-9,
            "unweighted line length ({z30_unw_len}) must still report physical metres ({z30_len})"
        );
    }

    #[tokio::test]
    async fn zarr_single_slice_and_streaming_timeseries_share_polygon_denominator() {
        let mem = MemoryByteStore::new();
        let base = "mem://poly_denom.zarr";
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "time/.zarray": {
                    "zarr_format": 2, "shape": [1], "chunks": [1],
                    "dtype": "<i8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "time/.zattrs": {
                    "_ARRAY_DIMENSIONS": ["time"],
                    "standard_name": "time",
                    "units": "days since 2024-01-01"
                },
                "x/.zarray": {
                    "zarr_format": 2, "shape": [2], "chunks": [2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [2], "chunks": [2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "val/.zarray": {
                    "zarr_format": 2, "shape": [1, 2, 2], "chunks": [1, 2, 2],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "val/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        mem.insert(format!("{base}/time/0"), 0_i64.to_le_bytes().to_vec());
        // Pixel (col=0, row=0) covers x in [0, 1], y in [1, 2] -> valid (10.0)
        // Pixel (col=1, row=0) covers x in [1, 2], y in [1, 2] -> masked (NaN)
        mem.insert(format!("{base}/x/0"), f64_le_bytes(&[0.5, 1.5]));
        mem.insert(format!("{base}/y/0"), f64_le_bytes(&[1.5, 0.5]));
        mem.insert(
            format!("{base}/val/0.0.0"),
            f32_le_bytes(&[10.0, f32::NAN, 20.0, 30.0]),
        );

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let reader = ctx
            .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open zarr");

        // Covers 1 whole valid pixel (1.0 px) + 1/4 of a masked pixel (0.25 px) = 1.25 px total.
        let poly_json = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 1.0], [1.25, 1.0], [1.25, 2.0], [0.0, 2.0], [0.0, 1.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("poly mask");
        let opts = StatsOptions::default();

        let single = reader
            .mask_statistics_json(&mask, false, false, None, &opts, false)
            .await
            .expect("single-slice stats");
        let ts = reader
            .timeseries_over_zones(&[], true, &[mask], false, None, false, &opts)
            .await
            .expect("1-timestep streaming timeseries");

        assert_eq!(ts.times.len(), 1);
        assert_eq!(ts.zones.len(), 1);
        assert_eq!(ts.zones[0].len(), 1);

        let single_vp = single["b1"]["valid_percent"].as_f64().unwrap();
        let single_mp = single["b1"]["masked_pixels"].as_f64().unwrap();
        let ts_vp = ts.zones[0][0]["valid_percent"].as_f64().unwrap();
        let ts_mp = ts.zones[0][0]["masked_pixels"].as_f64().unwrap();

        assert!(
            (single_vp - 80.0).abs() < 1e-9,
            "single-slice valid_percent expected 80.0, got {single_vp}"
        );
        assert!(
            (single_mp - 0.25).abs() < 1e-9,
            "single-slice masked_pixels expected 0.25, got {single_mp}"
        );
        assert!(
            (ts_vp - 80.0).abs() < 1e-9,
            "streaming timeseries valid_percent expected 80.0, got {ts_vp}"
        );
        assert!(
            (ts_mp - 0.25).abs() < 1e-9,
            "streaming timeseries masked_pixels expected 0.25, got {ts_mp}"
        );
        assert_eq!(single_vp, ts_vp);
        assert_eq!(single_mp, ts_mp);
    }

    #[tokio::test]
    async fn sharded_zarr_timeseries_uses_inner_chunk_coordinates() {
        // 2x4x4 sharded Zarr v3 array: outer shard [1, 4, 4], inner chunk [1, 2, 2].
        // Distinct values and NaN nodata across inner-chunk boundaries (col=2, row=0) and (col=3, row=3).
        let mem = MemoryByteStore::new();
        let base = "mem://sharded_ts.zarr";
        let bytes_codec = json!({ "name": "bytes", "configuration": { "endian": "little" } });

        // Coordinate arrays: time=[0, 1], x=[0.5, 1.5, 2.5, 3.5], y=[3.5, 2.5, 1.5, 0.5]
        let make_1d_v3 = |len: usize, dtype: &str, dim: &str, attrs: serde_json::Value| {
            json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [len],
                "data_type": dtype,
                "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [len] } },
                "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
                "dimension_names": [dim],
                "fill_value": 0,
                "codecs": [bytes_codec],
                "attributes": attrs,
            })
        };
        let time_meta = make_1d_v3(
            2,
            "int64",
            "time",
            json!({ "standard_name": "time", "units": "days since 2024-01-01" }),
        );
        let x_meta = make_1d_v3(4, "float64", "x", json!({ "standard_name": "longitude" }));
        let y_meta = make_1d_v3(4, "float64", "y", json!({ "standard_name": "latitude" }));
        let val_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "dimension_names": ["time", "y", "x"],
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2, 2],
                    "codecs": [bytes_codec],
                    "index_codecs": [bytes_codec],
                    "index_location": "end"
                }
            }],
            "attributes": {}
        });
        let root_json = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": false,
                "metadata": {
                    "time": time_meta,
                    "x": x_meta,
                    "y": y_meta,
                    "val": val_meta,
                }
            }
        });
        mem.insert(format!("{base}/zarr.json"), root_json.to_string().into_bytes());
        mem.insert(format!("{base}/time/zarr.json"), time_meta.to_string().into_bytes());
        let mut t_bytes = Vec::new();
        t_bytes.extend_from_slice(&0_i64.to_le_bytes());
        t_bytes.extend_from_slice(&1_i64.to_le_bytes());
        mem.insert(format!("{base}/time/c/0"), t_bytes);

        mem.insert(format!("{base}/x/zarr.json"), x_meta.to_string().into_bytes());
        mem.insert(format!("{base}/x/c/0"), f64_le_bytes(&[0.5, 1.5, 2.5, 3.5]));

        mem.insert(format!("{base}/y/zarr.json"), y_meta.to_string().into_bytes());
        mem.insert(format!("{base}/y/c/0"), f64_le_bytes(&[3.5, 2.5, 1.5, 0.5]));

        mem.insert(format!("{base}/val/zarr.json"), val_meta.to_string().into_bytes());

        // Build 2 temporal shards (t=0 and t=1), each containing 2x2 inner chunks of shape [1, 2, 2].
        // Grid layout (row 0..4, col 0..4):
        //   t=0:
        //     row 0: [  1,   2, 100, 101]
        //     row 1: [  3,   4, 102, 103]
        //     row 2: [200, 201, 300, 301]
        //     row 3: [202, 203, 302, NaN]  <- (col=3, row=3) is NaN at t=0
        //   t=1:
        //     row 0: [ 11,  12, NaN, 111]  <- (col=2, row=0) is NaN at t=1
        //     row 1: [ 13,  14, 112, 113]
        //     row 2: [210, 211, 310, 311]
        //     row 3: [212, 213, 312, 333]  <- (col=3, row=3) is 333 at t=1
        let grids: [[[f32; 4]; 4]; 2] = [
            [
                [1.0, 2.0, 100.0, 101.0],
                [3.0, 4.0, 102.0, 103.0],
                [200.0, 201.0, 300.0, 301.0],
                [202.0, 203.0, 302.0, f32::NAN],
            ],
            [
                [11.0, 12.0, f32::NAN, 111.0],
                [13.0, 14.0, 112.0, 113.0],
                [210.0, 211.0, 310.0, 311.0],
                [212.0, 213.0, 312.0, 333.0],
            ],
        ];
        for (t, grid) in grids.iter().enumerate() {
            let mut shard = Vec::new();
            let mut index = Vec::new();
            // Inner chunk grid inside shard [1, 4, 4] with inner [1, 2, 2] is [1, 2, 2] -> 4 chunks in C-order.
            for ity in 0..2 {
                for itx in 0..2 {
                    let r0 = ity * 2;
                    let c0 = itx * 2;
                    let raw = f32_le_bytes(&[
                        grid[r0][c0],
                        grid[r0][c0 + 1],
                        grid[r0 + 1][c0],
                        grid[r0 + 1][c0 + 1],
                    ]);
                    let offset = shard.len() as u64;
                    let len = raw.len() as u64;
                    index.extend_from_slice(&offset.to_le_bytes());
                    index.extend_from_slice(&len.to_le_bytes());
                    shard.extend_from_slice(&raw);
                }
            }
            shard.extend_from_slice(&index);
            mem.insert(format!("{base}/val/c/{t}/0/0"), shard);
        }

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let reader = ctx
            .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open sharded zarr");

        // 1. Point timeseries at (col=2, row=0) -> (lon=2.5, lat=3.5) and (col=3, row=3) -> (lon=3.5, lat=0.5)
        let pts = reader
            .timeseries_at_points(&[], true, &[(2.5, 3.5), (3.5, 0.5)], None, false)
            .await
            .expect("sharded point timeseries");
        assert_eq!(pts.times.len(), 2);
        assert_eq!(pts.series[0].values, vec![Some(100.0), None]);
        assert_eq!(pts.series[1].values, vec![None, Some(333.0)]);

        // 2. Zone timeseries: single-cell polygons at (col=2, row=0) and (col=3, row=3),
        //    plus a zone spanning the inner-chunk boundary (col=1..3, row=0..1).
        let (z_20, _) = PolygonMask::from_geojson_in_crs(
            &json!({"type": "Polygon", "coordinates": [[[2.0, 3.0], [3.0, 3.0], [3.0, 4.0], [2.0, 4.0], [2.0, 3.0]]]}),
            None,
        )
        .unwrap();
        let (z_33, _) = PolygonMask::from_geojson_in_crs(
            &json!({"type": "Polygon", "coordinates": [[[3.0, 0.0], [4.0, 0.0], [4.0, 1.0], [3.0, 1.0], [3.0, 0.0]]]}),
            None,
        )
        .unwrap();
        let (z_span, _) = PolygonMask::from_geojson_in_crs(
            &json!({"type": "Polygon", "coordinates": [[[1.0, 3.0], [3.0, 3.0], [3.0, 4.0], [1.0, 4.0], [1.0, 3.0]]]}),
            None,
        )
        .unwrap();
        let opts = StatsOptions::default();
        let zones = reader
            .timeseries_over_zones(&[], true, &[z_20, z_33, z_span], false, None, false, &opts)
            .await
            .expect("sharded zone timeseries");

        // Zone (2,0): t=0 -> 100.0, t=1 -> masked (null)
        assert_eq!(zones.zones[0][0]["mean"].as_f64(), Some(100.0));
        assert!(zones.zones[0][1]["mean"].is_null());
        // Zone (3,3): t=0 -> masked (null), t=1 -> 333.0
        assert!(zones.zones[1][0]["mean"].is_null());
        assert_eq!(zones.zones[1][1]["mean"].as_f64(), Some(333.0));
        // Spanning zone (cols 1 & 2, row 0): t=0 -> mean(2, 100) = 51.0, t=1 -> mean(12, NaN) = 12.0
        assert!((zones.zones[2][0]["mean"].as_f64().unwrap() - 51.0).abs() < 1e-9);
        assert!((zones.zones[2][1]["mean"].as_f64().unwrap() - 12.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn zarr_streaming_timeseries_line_valid_masked_and_off_raster() {
        let mem = MemoryByteStore::new();
        let base = "mem://line_ts.zarr";
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "time/.zarray": {
                    "zarr_format": 2, "shape": [2], "chunks": [2],
                    "dtype": "<i8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "time/.zattrs": {
                    "_ARRAY_DIMENSIONS": ["time"],
                    "standard_name": "time",
                    "units": "days since 2024-01-01"
                },
                "x/.zarray": {
                    "zarr_format": 2, "shape": [2], "chunks": [2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [2], "chunks": [2],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "val/.zarray": {
                    "zarr_format": 2, "shape": [2, 2, 2], "chunks": [2, 2, 2],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "val/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        let mut t_bytes = Vec::new();
        t_bytes.extend_from_slice(&0_i64.to_le_bytes());
        t_bytes.extend_from_slice(&1_i64.to_le_bytes());
        mem.insert(format!("{base}/time/0"), t_bytes);
        mem.insert(format!("{base}/x/0"), f64_le_bytes(&[0.5, 1.5]));
        mem.insert(format!("{base}/y/0"), f64_le_bytes(&[1.5, 0.5]));
        // t=0: all valid (10, 20, 30, 40); t=1: all NaN (masked)
        mem.insert(
            format!("{base}/val/0.0.0"),
            f32_le_bytes(&[10.0, 20.0, 30.0, 40.0, f32::NAN, f32::NAN, f32::NAN, f32::NAN]),
        );

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let reader = ctx
            .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open zarr");

        let (in_line, _) = PolygonMask::from_geojson_in_crs(
            &json!({"type": "LineString", "coordinates": [[0.0, 1.5], [2.0, 1.5]]}),
            None,
        )
        .unwrap();
        let (off_line, _) = PolygonMask::from_geojson_in_crs(
            &json!({"type": "LineString", "coordinates": [[10.0, 10.0], [12.0, 10.0]]}),
            None,
        )
        .unwrap();
        let opts = StatsOptions::default();

        let single = reader
            .mask_statistics_json(&in_line, false, false, None, &opts, false)
            .await
            .expect("single-slice line stats");
        let single_len = single["b1"]["length"].as_f64().expect("single-slice length");

        for area_weighted in [false, true] {
            let ts = reader
                .timeseries_over_zones(
                    &[],
                    true,
                    &[in_line.clone(), off_line.clone()],
                    area_weighted,
                    None,
                    false,
                    &opts,
                )
                .await
                .expect("streaming line timeseries");

            // In-bounds line at t=0 (all valid): must report physical length regardless of area_weighted
            let valid_st = &ts.zones[0][0];
            assert!(valid_st["area"].is_null(), "valid line must have area=null");
            let ts_len = valid_st["length"]
                .as_f64()
                .expect("valid line in streaming timeseries must report length");
            assert!(
                (ts_len - single_len).abs() < 1e-6,
                "area_weighted={area_weighted}: streaming length ({ts_len}) != single-slice ({single_len})"
            );

            // In-bounds line at t=1 (all masked): area=null, length=0.0
            let masked_st = &ts.zones[0][1];
            assert!(masked_st["area"].is_null(), "masked line must have area=null");
            assert_eq!(masked_st["length"].as_f64(), Some(0.0));

            // Off-raster line: must preserve Line geom_kind (area=null, length=0.0), NOT Polygon (area=0.0)
            for t_idx in 0..2 {
                let off_st = &ts.zones[1][t_idx];
                assert!(
                    off_st["area"].is_null(),
                    "off-raster line must have area=null, got {:?}",
                    off_st["area"]
                );
                assert_eq!(
                    off_st["length"].as_f64(),
                    Some(0.0),
                    "off-raster line must report length=0.0"
                );
            }
        }
    }

    #[tokio::test]
    async fn zarr_cf_valid_range_masks_tiles_point_stats_packed_and_timeseries_1857() {
        let mem = MemoryByteStore::new();
        let base = "mem://valid_range_1857.zarr";

        // 1. Issue #1857 minimal reproducer: 16x16 float32 with valid_range=[10.0, 50.0]
        //    cols 0..4 = -9999.0, cols 4..12 = 30.0, cols 12..16 = 9999.0.
        //    Plus a packed int16 array (`packed`) with valid_range=[100, 500], scale_factor=0.1, add_offset=20.0.
        //    Plus a 3D float32 array (`ts`) (time=3, y=4, x=4) with valid_range=[10.0, 50.0].
        let root_json = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": false,
                "metadata": {
                    "vr": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [16, 16],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, 16]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": "NaN",
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["lat", "lon"],
                        "attributes": {"valid_range": [10.0, 50.0]}
                    },
                    "packed": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [16, 16],
                        "data_type": "int16",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, 16]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": -32768,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["lat", "lon"],
                        "attributes": {
                            "valid_range": [100, 500],
                            "scale_factor": 0.1,
                            "add_offset": 20.0
                        }
                    },
                    "ts": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [3, 16, 16],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 16, 16]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": "NaN",
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["time", "lat", "lon"],
                        "attributes": {"valid_range": [10.0, 50.0]}
                    },
                    "lat": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [16],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": "NaN",
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["lat"],
                        "attributes": {"standard_name": "latitude"}
                    },
                    "lon": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [16],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": "NaN",
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["lon"],
                        "attributes": {"standard_name": "longitude"}
                    },
                    "time": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [3],
                        "data_type": "int64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "fill_value": 0,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["time"],
                        "attributes": {"units": "days since 2026-01-01"}
                    }
                }
            }
        });
        mem.insert(format!("{base}/zarr.json"), serde_json::to_vec(&root_json).unwrap());

        // lat: 39.6875 down to 30.3125 (16 cells spanning 30..40)
        // lon: -119.6875 up to -110.3125 (16 cells spanning -120..-110)
        let mut lat_b = Vec::new();
        let mut lon_b = Vec::new();
        for i in 0..16 {
            lat_b.extend_from_slice(&(40.0 - (i as f64 + 0.5) * (10.0 / 16.0)).to_le_bytes());
            lon_b.extend_from_slice(&(-120.0 + (i as f64 + 0.5) * (10.0 / 16.0)).to_le_bytes());
        }
        mem.insert(format!("{base}/lat/c/0"), lat_b);
        mem.insert(format!("{base}/lon/c/0"), lon_b);

        let mut time_b = Vec::new();
        for t in 0i64..3 {
            time_b.extend_from_slice(&t.to_le_bytes());
        }
        mem.insert(format!("{base}/time/c/0"), time_b);

        let mut vr_b = Vec::with_capacity(16 * 16 * 4);
        let mut packed_b = Vec::with_capacity(16 * 16 * 2);
        for _r in 0..16 {
            for c in 0..16 {
                let (vf, vp) = if c < 4 {
                    (-9999.0_f32, 50_i16)
                } else if c < 12 {
                    (30.0_f32, 300_i16)
                } else {
                    (9999.0_f32, 600_i16)
                };
                vr_b.extend_from_slice(&vf.to_le_bytes());
                packed_b.extend_from_slice(&vp.to_le_bytes());
            }
        }
        mem.insert(format!("{base}/vr/c/0/0"), vr_b);
        mem.insert(format!("{base}/packed/c/0/0"), packed_b);

        // 3D temporal array: t=0 -> -9999.0 (masked), t=1 -> 30.0 (valid), t=2 -> 9999.0 (masked)
        let mut ts_b = Vec::with_capacity(3 * 16 * 16 * 4);
        for t_val in [-9999.0_f32, 30.0_f32, 9999.0_f32] {
            for _ in 0..(16 * 16) {
                ts_b.extend_from_slice(&t_val.to_le_bytes());
            }
        }
        mem.insert(format!("{base}/ts/c/0/0/0"), ts_b);

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

        // A. `vr` point, bbox/read, and statistics
        let vr_reader = ctx
            .open_zarr(base, Some("vr"), None, &ZarrOpenOpts::default_pinned())
            .await
            .unwrap();
        let lon_col1 = -120.0 + 1.5 * (10.0 / 16.0);
        let lon_col8 = -120.0 + 8.5 * (10.0 / 16.0);
        let lon_col14 = -120.0 + 14.5 * (10.0 / 16.0);
        let lat_row8 = 40.0 - 8.5 * (10.0 / 16.0);

        assert_eq!(
            vr_reader.point(lon_col1, lat_row8, &PointOpts::default()).await.unwrap().values,
            vec![None],
            "col 1 (-9999.0 < valid_min 10.0) must be masked to None"
        );
        assert_eq!(
            vr_reader.point(lon_col8, lat_row8, &PointOpts::default()).await.unwrap().values,
            vec![Some(30.0)],
            "col 8 (30.0 inside [10, 50]) must remain 30.0"
        );
        assert_eq!(
            vr_reader.point(lon_col14, lat_row8, &PointOpts::default()).await.unwrap().values,
            vec![None],
            "col 14 (9999.0 > valid_max 50.0) must be masked to None"
        );

        let geobox = GeoBox::from_bbox([-120.0, 30.0, -110.0, 40.0], CrsModel::Geographic, 16, 16)
            .unwrap();
        let buf = vr_reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        let vals = buf.band_f32_slice(0).unwrap();
        let valid_vals: Vec<f32> = vals.iter().copied().filter(|v| !v.is_nan()).collect();
        assert_eq!(valid_vals.len(), 128, "exactly half (128/256) pixels must be valid");
        assert!(valid_vals.iter().all(|&v| (v - 30.0).abs() < 1e-4));

        let stats = vr_reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
        let b1 = stats.bands.get("b1").unwrap();
        let scalar_f64 = |s: Option<cogzilla_zonal::StatScalar>| match s {
            Some(cogzilla_zonal::StatScalar::F32(v)) => Some(f64::from(v)),
            Some(cogzilla_zonal::StatScalar::F64(v)) => Some(v),
            None => None,
        };
        assert_eq!(scalar_f64(b1.min), Some(30.0));
        assert_eq!(scalar_f64(b1.max), Some(30.0));
        assert_eq!(b1.mean, Some(30.0));
        assert!((b1.valid_percent - 50.0).abs() < 1e-3);

        // B. `packed` int16 evaluated in packed storage units [100, 500] BEFORE scale/offset
        let packed_reader = ctx
            .open_zarr(base, Some("packed"), None, &ZarrOpenOpts::default_pinned())
            .await
            .unwrap();
        let unscale_pt = PointOpts {
            unscale: true,
            ..PointOpts::default()
        };
        assert_eq!(
            packed_reader.point(lon_col1, lat_row8, &unscale_pt).await.unwrap().values,
            vec![None],
            "packed 50 < valid_min 100 must be masked before unscaling"
        );
        let mid_v = packed_reader.point(lon_col8, lat_row8, &unscale_pt).await.unwrap().values[0].unwrap();
        assert!((mid_v - 50.0).abs() < 1e-4, "packed 300 * 0.1 + 20.0 = 50.0, got {mid_v}");
        assert_eq!(
            packed_reader.point(lon_col14, lat_row8, &unscale_pt).await.unwrap().values,
            vec![None],
            "packed 600 > valid_max 500 must be masked before unscaling"
        );

        // C. 3D temporal `ts`: temporal mean across [-9999, 30, 9999] must equal 30.0 (not 10.0)
        let temp_opts = ZarrOpenOpts {
            temporal_op: Some("mean".into()),
            ..ZarrOpenOpts::default()
        };
        let ts_reader = ctx
            .open_zarr(base, Some("ts"), None, &temp_opts)
            .await
            .unwrap();
        let ts_pt = ts_reader.point(lon_col8, lat_row8, &PointOpts::default()).await.unwrap();
        assert_eq!(ts_pt.values, vec![Some(30.0)]);
    }

    #[tokio::test]
    async fn zarr_v3_unwritten_storage_fill_matches_written_fill_1878() {
        let u16_bytes = |vals: &[u16]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let build_shard = |inner_chunks: &[Option<&[u8]>]| -> Vec<u8> {
            let mut shard = Vec::new();
            let mut index = Vec::new();
            for chunk in inner_chunks {
                match chunk {
                    Some(raw) => {
                        let off = shard.len() as u64;
                        let len = raw.len() as u64;
                        index.extend_from_slice(&off.to_le_bytes());
                        index.extend_from_slice(&len.to_le_bytes());
                        shard.extend_from_slice(raw);
                    }
                    None => {
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                    }
                }
            }
            shard.extend_from_slice(&index);
            shard
        };

        let left = u16_bytes(&[1, 3, 2, 4]);
        let fill_right = u16_bytes(&[7, 7, 7, 7]);
        let x_bytes: Vec<u8> = [-1.5f64, -0.5, 0.5, 1.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let y_bytes: Vec<u8> = [0.5f64, -0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_bytes: Vec<u8> = [0i64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();

        let make_store = |base: &str, sharded: bool, write_fill: bool, attrs: serde_json::Value| {
            let mem = MemoryByteStore::new();
            let (chunk_shape_2d, codecs_2d) = if sharded {
                (
                    serde_json::json!([2, 4]),
                    serde_json::json!([{
                        "name": "sharding_indexed",
                        "configuration": {
                            "chunk_shape": [2, 2],
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "index_location": "end"
                        }
                    }]),
                )
            } else {
                (
                    serde_json::json!([2, 2]),
                    serde_json::json!([{"name": "bytes", "configuration": {"endian": "little"}}]),
                )
            };
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {},
                "consolidated_metadata": {
                    "kind": "inline",
                    "must_understand": false,
                    "metadata": {
                        "elev": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2, 4],
                            "data_type": "uint16",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape_2d}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": 7,
                            "codecs": codecs_2d,
                            "dimension_names": ["y", "x"],
                            "attributes": attrs
                        },
                        "elev_t": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2, 2, 4],
                            "data_type": "uint16",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": 7,
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["time", "y", "x"],
                            "attributes": attrs
                        },
                        "x": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [4],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": "NaN",
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["x"],
                            "attributes": {"standard_name": "longitude"}
                        },
                        "y": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": "NaN",
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["y"],
                            "attributes": {"standard_name": "latitude"}
                        },
                        "time": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [2],
                            "data_type": "int64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                            "fill_value": 0,
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "dimension_names": ["time"],
                            "attributes": {"units": "days since 2026-01-01"}
                        }
                    }
                }
            });
            mem.insert(format!("{base}/zarr.json"), serde_json::to_vec(&root).unwrap());
            mem.insert(format!("{base}/x/c/0"), x_bytes.clone());
            mem.insert(format!("{base}/y/c/0"), y_bytes.clone());
            mem.insert(format!("{base}/time/c/0"), t_bytes.clone());

            if sharded {
                let shard = if write_fill {
                    build_shard(&[Some(&left), Some(&fill_right)])
                } else {
                    build_shard(&[Some(&left), None])
                };
                mem.insert(format!("{base}/elev/c/0/0"), shard);
            } else {
                mem.insert(format!("{base}/elev/c/0/0"), left.clone());
                if write_fill {
                    mem.insert(format!("{base}/elev/c/0/1"), fill_right.clone());
                }
            }

            // 3D temporal variable: t=0 left chunk written; t=0 right & all t=1 fill-only
            // (unwritten in sparse store, physically written in explicit store).
            mem.insert(format!("{base}/elev_t/c/0/0/0"), left.clone());
            if write_fill {
                mem.insert(format!("{base}/elev_t/c/0/0/1"), fill_right.clone());
                mem.insert(format!("{base}/elev_t/c/1/0/0"), fill_right.clone());
                mem.insert(format!("{base}/elev_t/c/1/0/1"), fill_right.clone());
            }
            mem
        };

        let geobox = GeoBox::from_bbox([-2.0, -1.0, 2.0, 1.0], CrsModel::Geographic, 4, 2).unwrap();
        let temp_opts = ZarrOpenOpts {
            temporal_op: Some("mean".into()),
            ..ZarrOpenOpts::default_pinned()
        };

        for (sharded, label) in [(false, "unsharded"), (true, "sharded")] {
            // A. Empty CF attributes: sparse and explicit stores must agree on point, pixels,
            //    masks, statistics, and temporal reductions.
            let base_s = format!("mem://sparse_{label}_1878.zarr");
            let base_e = format!("mem://explicit_{label}_1878.zarr");
            let ctx_s = TilerContext::new(
                make_store(&base_s, sharded, false, serde_json::json!({})),
                8 * 1024 * 1024,
            );
            let ctx_e = TilerContext::new(
                make_store(&base_e, sharded, true, serde_json::json!({})),
                8 * 1024 * 1024,
            );

            let r_s = ctx_s
                .open_zarr(&base_s, Some("elev"), None, &ZarrOpenOpts::default_pinned())
                .await
                .unwrap();
            let r_e = ctx_e
                .open_zarr(&base_e, Some("elev"), None, &ZarrOpenOpts::default_pinned())
                .await
                .unwrap();

            // Point at (0.5, 0.5) in the right (unwritten in sparse) chunk -> [7.0] for both.
            assert_eq!(
                r_s.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(7.0)],
                "{label} sparse point"
            );
            assert_eq!(
                r_e.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(7.0)],
                "{label} explicit point"
            );

            // Numeric pixels and validity masks match identically.
            let buf_s = r_s.read(&geobox, &ReadOpts::default()).await.unwrap();
            let buf_e = r_e.read(&geobox, &ReadOpts::default()).await.unwrap();
            assert_eq!(buf_s.mask.to_alpha_vec(8), buf_e.mask.to_alpha_vec(8), "{label} mask parity");
            assert!(buf_s.mask.is_all_valid(), "{label} all 8 pixels valid");
            assert_eq!(
                buf_s.band_f32_slice(0).unwrap(),
                buf_e.band_f32_slice(0).unwrap(),
                "{label} numeric pixel parity"
            );

            // Statistics: 8 valid pixels (100%), mean = (1+3+7+7+2+4+7+7)/8 = 4.75.
            let st_s = r_s.statistics(&DatasetStatsOpts::default()).await.unwrap();
            let st_e = r_e.statistics(&DatasetStatsOpts::default()).await.unwrap();
            let b1_s = st_s.bands.get("b1").unwrap();
            let b1_e = st_e.bands.get("b1").unwrap();
            assert_eq!(b1_s.valid_percent, 100.0, "{label} sparse valid_percent");
            assert_eq!(b1_e.valid_percent, 100.0, "{label} explicit valid_percent");
            assert_eq!(b1_s.mean, Some(4.75), "{label} sparse mean");
            assert_eq!(b1_e.mean, Some(4.75), "{label} explicit mean");

            // Temporal reduction: sparse vs explicit agree on pixels, mask, and point.
            let rt_s = ctx_s
                .open_zarr(&base_s, Some("elev_t"), None, &temp_opts)
                .await
                .unwrap();
            let rt_e = ctx_e
                .open_zarr(&base_e, Some("elev_t"), None, &temp_opts)
                .await
                .unwrap();
            assert_eq!(
                rt_s.point(-1.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(4.0)],
                "{label} sparse temporal mean at (-1.5, 0.5)"
            );
            assert_eq!(
                rt_e.point(-1.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(4.0)],
                "{label} explicit temporal mean at (-1.5, 0.5)"
            );
            assert_eq!(
                rt_s.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(7.0)],
                "{label} sparse temporal mean at (0.5, 0.5)"
            );
            assert_eq!(
                rt_e.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![Some(7.0)],
                "{label} explicit temporal mean at (0.5, 0.5)"
            );
            let tbuf_s = rt_s.read(&geobox, &ReadOpts::default()).await.unwrap();
            let tbuf_e = rt_e.read(&geobox, &ReadOpts::default()).await.unwrap();
            assert_eq!(
                tbuf_s.mask.to_alpha_vec(8),
                tbuf_e.mask.to_alpha_vec(8),
                "{label} temporal mask parity"
            );
            assert_eq!(
                tbuf_s.band_f32_slice(0).unwrap(),
                tbuf_e.band_f32_slice(0).unwrap(),
                "{label} temporal pixel parity"
            );

            // B. Control: explicit CF `_FillValue: 7` masks the fill chunk in BOTH stores.
            let base_cs = format!("mem://cf_sparse_{label}_1878.zarr");
            let base_ce = format!("mem://cf_explicit_{label}_1878.zarr");
            let ctx_cs = TilerContext::new(
                make_store(&base_cs, sharded, false, serde_json::json!({"_FillValue": 7})),
                8 * 1024 * 1024,
            );
            let ctx_ce = TilerContext::new(
                make_store(&base_ce, sharded, true, serde_json::json!({"_FillValue": 7})),
                8 * 1024 * 1024,
            );
            let rc_s = ctx_cs
                .open_zarr(&base_cs, Some("elev"), None, &ZarrOpenOpts::default_pinned())
                .await
                .unwrap();
            let rc_e = ctx_ce
                .open_zarr(&base_ce, Some("elev"), None, &ZarrOpenOpts::default_pinned())
                .await
                .unwrap();
            assert_eq!(
                rc_s.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![None],
                "{label} CF sparse point must be masked"
            );
            assert_eq!(
                rc_e.point(0.5, 0.5, &PointOpts::default()).await.unwrap().values,
                vec![None],
                "{label} CF explicit point must be masked"
            );
            let cbuf_s = rc_s.read(&geobox, &ReadOpts::default()).await.unwrap();
            let cbuf_e = rc_e.read(&geobox, &ReadOpts::default()).await.unwrap();
            let cmask_s = cbuf_s.mask.to_alpha_vec(8);
            let cmask_e = cbuf_e.mask.to_alpha_vec(8);
            assert_eq!(cmask_s, cmask_e, "{label} CF mask parity");
            assert_eq!(
                cmask_s.iter().filter(|&&m| m == 255).count(),
                4,
                "{label} CF exactly 4 valid pixels"
            );
            let cst_s = rc_s.statistics(&DatasetStatsOpts::default()).await.unwrap();
            let cst_e = rc_e.statistics(&DatasetStatsOpts::default()).await.unwrap();
            assert_eq!(cst_s.bands["b1"].valid_percent, 50.0);
            assert_eq!(cst_e.bands["b1"].valid_percent, 50.0);
            assert_eq!(cst_s.bands["b1"].mean, Some(2.5));
            assert_eq!(cst_e.bands["b1"].mean, Some(2.5));
        }
    }
}
