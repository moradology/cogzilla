//! Zarr v2/v3, Kerchunk (JSON/Parquet), and Icechunk dataset reader, unified
//! [`ByteStoreZarrAdapter<S>`], per-context [`ZarrCaches`], spatiotemporal cube & timeseries
//! extraction, and STAC [`crate::zarr_seam`] integration (#855).

mod asset;
pub mod cache;
mod cache_map;
pub mod grid;
mod grid_coords;
mod grid_plan;
pub mod metadata;
pub mod ops;
mod reader;
mod reader_cube;
pub mod render;
mod render_encode;
mod selection;
pub mod store_adapter;
mod store_open;
pub mod tile;
pub mod timeseries;
pub mod timeseries_exec;
pub mod zonal;

use std::sync::Arc;

use crate::block_store::CogBlockStore;
use crate::cog::{EngineStats, TilerContext};
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::zarr_seam::{BoxZarrFuture, ZarrAssetHandle, ZarrAssetOpener};

pub use self::asset::{
    OpenedZarrAsset, TemporalRasterCube, ZarrOpenOpts, build_zarr_asset_info_value,
    compute_zarr_asset_stats_json, compute_zarr_asset_stats_typed, compute_zarr_polygon_stats,
    open_zarr_asset, query_zarr_point_value, sample_zarr_footprint, sample_zarr_plane,
    zarr_asset_covers_bbox, zarr_zoom_range,
};
pub use self::reader::ZarrReader;
pub use self::cache::{
    MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES, MAX_ZARR_SHARD_INDEX_CACHE_BYTES, ZarrCacheStats,
    ZarrCaches, ZarrGeoCache, ZarrHierarchyCache, ZarrMetrics, ZarrRefCache, ZarrRemoteChunkCache,
    ZarrShardIndexCache,
};
pub use self::grid::{
    BuiltZarrRectCoords, ZarrRectCoords, ZarrRectPlan, build_general_tile_plan,
    build_zarr_rect_coords, build_zarr_tile_plan, crs_is_separable_axis, crs_models_exact_same,
    multiscale_downsample_factor, pack_polygon_center_mask_bits, plan_zarr_rect_uv,
    sample_zarr_footprint_grid, sample_zarr_scalar, wgs84_bounds_for_geo, zarr_geo_covers_bbox,
    zoom_range_for_zarr_geo,
};
pub use self::render::{
    ResolvedTemporalAxis, TemporalPlan, ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec,
    configure_band_source, coord_range_hint, effective_zarr_nodata, encode_zarr_f64_plane,
    encode_zarr_npy, encode_zarr_plane_typed, encode_zarr_plane_with_halo_typed,
    encode_zarr_raw_tif, f32_plane_to_le_bytes, find_coord_meta, make_zarr_multiband_key,
    make_zarr_slab_key, read_zarr_window, render_zarr_coords_to_bytes,
    render_zarr_rect_scalar_plane, resolve_non_spatial_slices_parts,
    resolve_temporal_axis_and_slices, resolve_zarr_selection, resolve_zarr_tif_dtype,
    try_render_zarr_gpu, zarr_wide_f64_dtype,
};
pub use self::store_adapter::{
    ByteStoreZarrAdapter, ZarrByteStore, is_remote_zarr_uri, map_io_err, open_icechunk_store,
    open_store_and_hierarchy_url, open_store_and_hierarchy_with_ref, zarr_err_to_tiler_err,
    zarr_validators_hash,
};
pub use self::metadata::{
    build_zarr_bounds_json, build_zarr_coordinate_json, build_zarr_dataset_dict_json,
    build_zarr_info_geojson, build_zarr_info_json, build_zarr_tilejson, build_zarr_tileset_json,
    build_zarr_tileset_list_json, build_zarr_validate_json, build_zarr_wmts_xml,
    resolve_default_multiscale_group, resolve_multiscale_group_for_tile,
};
pub use self::ops::{
    OwnedSelectedVariable, ResolvedProfileTarget, ZarrRenderSpecParams, build_zarr_render_spec,
    eval_scalar_plane_expr_f64, format_zarr_metrics_prometheus, format_zarr_stats_json,
    parse_lon_lat_pair, render_zarr_tile_raster_bytes, reproject_bbox_between_crs,
    reproject_zarr_wgs84_bounds, resolve_zarr_bbox_request, resolve_zarr_contours_bounds,
    resolve_zarr_feature_bounds, resolve_zarr_profile_target, validate_point_query_spec,
    wrap_feature_statistics, zarr_bbox_to_wgs84,
};
pub use self::tile::{
    compute_contour_grid_dims, compute_preview_dims, compute_zarr_whole_stats_json,
    extract_zarr_contours_bytes, parse_dims_ext, query_zarr_point_single,
    render_zarr_contours_full, render_zarr_tile_fast_256, split_bbox_ext,
};
pub use self::timeseries::{
    PreparedFeatureSlots, PreparedPointTimeseries, PreparedZonesTimeseries, TimeseriesPointSeries,
    TimeseriesPointsOutput, TimeseriesZonesOutput, build_timeseries_plan, eval_zone_slice_stats,
    f64_to_json, is_points_geojson, prepare_feature_slots, prepare_mask_slots, slice_time_label,
    timeseries_at_points, timeseries_over_zones,
};
pub use self::timeseries_exec::{
    TimeseriesNdjsonStream, TimeseriesOutput, run_batch_points_timeseries, run_point_timeseries,
    run_zones_timeseries,
};
pub use self::zonal::{
    PreparedZarrZone, ZoneChunkPixel, ZoneChunkSlot, compute_zarr_mask_stats,
    compute_zarr_mask_stats_for_asset,
};

/// Flush all cached Zarr refs, hierarchies, curvilinear BVHs, remote chunks, and shard indexes
/// stored in `ctx`.
pub fn clear_zarr_caches<S: CogBlockStore>(ctx: &TilerContext<S>) {
    ctx.zarr_caches.clear();
}

/// Default [`ZarrAssetOpener`] registered on [`TilerContext<S>`] so `#856`'s `StacReader<S>`
/// can open Zarr STAC assets via [`crate::zarr_seam`] without importing `cogzilla_tiler::zarr`.
pub struct ZarrReaderOpener {
    caches: Arc<ZarrCaches>,
    gpu: Option<Arc<GpuBackend>>,
    stats: Option<Arc<EngineStats>>,
}

impl ZarrReaderOpener {
    pub fn new(
        caches: Arc<ZarrCaches>,
        gpu: Option<Arc<GpuBackend>>,
        stats: Option<Arc<EngineStats>>,
    ) -> Self {
        Self { caches, gpu, stats }
    }
}

impl<S: ZarrByteStore> ZarrAssetOpener<S> for ZarrReaderOpener {
    fn open_zarr_asset<'a>(
        &'a self,
        store: &'a S,
        uri: &'a str,
        variable: Option<&'a str>,
        group: Option<&'a str>,
    ) -> BoxZarrFuture<'a, Result<Arc<dyn ZarrAssetHandle>, TilerError>> {
        Box::pin(async move {
            let opts = ZarrOpenOpts::default_pinned();
            let reader = ZarrReader::open(
                store,
                &self.caches,
                self.gpu.clone(),
                self.stats.clone(),
                uri,
                variable,
                group,
                &opts,
            )
            .await?;
            let handle: Arc<dyn ZarrAssetHandle> = reader;
            Ok(handle)
        })
    }
}

impl<S: CogBlockStore + ZarrByteStore> TilerContext<S> {
    /// Open a [`ZarrReader<S>`] backed by this context's store, [`ZarrCaches`], and [`GpuBackend`].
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

    /// Return the registered [`ZarrAssetOpener<S>`], lazily initializing a default
    /// [`ZarrReaderOpener`] bound to this context's [`ZarrCaches`] and [`GpuBackend`].
    pub fn zarr_opener_or_default(&self) -> &Arc<dyn ZarrAssetOpener<S>> {
        if let Some(existing) = self.zarr_opener() {
            return existing;
        }
        let opener: Arc<dyn ZarrAssetOpener<S>> = Arc::new(ZarrReaderOpener::new(
            Arc::clone(&self.zarr_caches),
            self.gpu.clone(),
            Some(Arc::clone(&self.stats)),
        ));
        let _ = self.set_zarr_opener(opener);
        self.zarr_opener()
            .expect("zarr_opener initialized by zarr_opener_or_default")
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

        // ZarrAssetOpener / ZarrAssetHandle seam (#855 <-> #856)
        let opener = ctx.zarr_opener_or_default();
        let handle = opener
            .open_zarr_asset(&ctx.store, "mem://v2.zarr", Some("temp"), None)
            .await
            .expect("open via zarr_seam");
        let seam_pt = handle
            .point(3.5, 0.5, &PointOpts::default())
            .await
            .expect("seam point");
        assert!((seam_pt.values[0].unwrap() - 160.0).abs() < 1e-3);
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
    async fn zarr_reader_read_cube_temporal_reducers_and_timeseries() {
        let mem = MemoryByteStore::new();
        insert_v2_3d_temporal_store(&mem, "mem://cube.zarr");
        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

        // 1. read_cube (T=4, C=1, H=4, W=4)
        let reader = ctx
            .open_zarr("mem://cube.zarr", Some("temp"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open 3d zarr");
        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4)
            .expect("geobox");
        let cube = reader
            .read_cube(&geobox, &[], true, &ReadOpts::default())
            .await
            .expect("read_cube");
        assert_eq!(cube.time_steps(), 4);
        assert_eq!(cube.channels, 1);
        let slice = cube.data.as_f32_slice().expect("f32 cube");
        assert_eq!(slice.len(), 4 * 16);
        assert!((slice[0] - 10.0).abs() < 1e-3);
        assert!((slice[16] - 20.0).abs() < 1e-3);
        assert!((slice[32] - 30.0).abs() < 1e-3);
        assert!((slice[48] - 40.0).abs() < 1e-3);

        // 2. Temporal reducer: mean (mean of 10, 20, 30, 40 = 25)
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
}
