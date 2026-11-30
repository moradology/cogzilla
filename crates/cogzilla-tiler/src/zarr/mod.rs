//! Zarr v2/v3, Kerchunk (JSON/Parquet), and Icechunk dataset reader, unified
//! [`ByteStoreZarrAdapter<S>`], per-context [`ZarrCaches`], spatiotemporal cube & timeseries
//! extraction, and STAC [`crate::zarr_seam`] integration (#855).

pub mod cache;
pub mod grid;
pub mod metadata;
pub mod ops;
pub mod render;
pub mod store_adapter;
pub mod tile;
pub mod timeseries;
pub mod timeseries_exec;
pub mod zonal;

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{ByteStore, MaybeSend};
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_tms::{GeoBox, TmsDef};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, IcechunkRef, SelectedVariable, ZarrCaps, ZarrGeo, ZarrGrid,
    ZarrHierarchy, ZarrStore, read_chunk_window_with_slices_and_caps, select_variable,
};
use cogzilla_zonal::{
    BandHistogram, BandStats, PolygonMask, StatCount, StatScalar, StatsOptions,
    compute_f64_band_stats,
};
use serde_json::{Value, json};

use crate::band_stats::compute_f32_band_stats_with_gpu;
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{EngineStats, TilerContext};
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::reader::DatasetReader;
use crate::vector::{
    ContourExtractSpec as VecContourSpec, VectorExtractMode as VecExtractMode,
    extract_vector_geojson, extract_vector_mvt,
};
use crate::zarr_seam::{BoxZarrFuture, ZarrAssetHandle, ZarrAssetOpener};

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

/// Options controlling [`TilerContext::open_zarr`] and [`ZarrReader::open`].
#[derive(Debug, Clone)]
pub struct ZarrOpenOpts {
    pub icechunk_ref: IcechunkRef,
    pub sel: Vec<String>,
    pub bidx_0based: Option<u64>,
    pub decode_times: bool,
    pub temporal_op: Option<String>,
    pub trend_unit: Option<String>,
    pub threshold_explicit: Option<f64>,
    pub cube_vars_hint: Option<Vec<String>>,
    pub require_pinned: bool,
}

impl Default for ZarrOpenOpts {
    fn default() -> Self {
        Self {
            icechunk_ref: IcechunkRef::Default,
            sel: Vec::new(),
            bidx_0based: None,
            decode_times: false,
            temporal_op: None,
            trend_unit: None,
            threshold_explicit: None,
            cube_vars_hint: None,
            require_pinned: false,
        }
    }
}

impl ZarrOpenOpts {
    pub fn default_pinned() -> Self {
        Self {
            decode_times: true,
            require_pinned: true,
            ..Self::default()
        }
    }
}

/// Contiguous `(T, C, H, W)` spatiotemporal raster cube returned by [`ZarrReader::read_cube`].
#[derive(Debug)]
pub struct TemporalRasterCube {
    pub geobox: GeoBox,
    pub time_dimension: String,
    pub times: Vec<Value>,
    pub channels: usize,
    /// Contiguous `(T, C, H, W)` slab of length `times.len() * channels * H * W`.
    pub data: RasterPlanes,
    pub mask: RasterMask,
    pub band_meta: Vec<BandMeta>,
}

impl TemporalRasterCube {
    pub fn time_steps(&self) -> usize {
        self.times.len()
    }

    pub fn width(&self) -> usize {
        self.geobox.width as usize
    }

    pub fn height(&self) -> usize {
        self.geobox.height as usize
    }
}

/// Opened Zarr variable handle reusable across `/zarr/*` and `/stac/*` format-polymorphic assets.
///
/// Always routes [`ZarrGeo`] resolution through [`ZarrCaches::resolve_geo_cached`] so 1D
/// rectilinear tables and 2D curvilinear BVHs are built once per store validator.
#[derive(Clone)]
pub struct OpenedZarrAsset<S: ByteStore> {
    pub store: ByteStoreZarrAdapter<S>,
    pub caches: Arc<ZarrCaches>,
    pub store_url: String,
    pub validator: String,
    pub store_prefix: String,
    pub group_path: Option<String>,
    pub variable: String,
    pub meta: ArrayMeta,
    pub dims: ArrangedDims,
    pub pinned: Vec<(usize, u64)>,
    pub valid_min: Option<f64>,
    pub valid_max: Option<f64>,
    pub dtype: SampleType,
    pub geo: Arc<ZarrGeo>,
    pub wgs84_bounds: [f64; 4],
}

impl<S: ByteStore> OpenedZarrAsset<S> {
    pub fn selected_variable(&self) -> SelectedVariable<'_> {
        SelectedVariable {
            name: self.variable.clone(),
            store_prefix: self.store_prefix.clone(),
            meta: &self.meta,
            dims: self.dims.clone(),
            valid_min: self.valid_min,
            valid_max: self.valid_max,
        }
    }
}

/// Open a Zarr asset via [`ZarrCaches`] (caching hierarchy, virtual manifest, and `ZarrGeo` BVH).
#[allow(clippy::too_many_arguments)]
pub async fn open_zarr_asset<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    href: &str,
    variable_hint: Option<&str>,
    group_hint: Option<&str>,
    sel: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    cube_vars_hint: Option<&[String]>,
    require_pinned: bool,
) -> Result<Arc<OpenedZarrAsset<S>>, TilerError> {
    let (adapter, hierarchy, validator) = open_store_and_hierarchy_url(store, caches, href)
        .await
        .map_err(zarr_err_to_tiler_err)?;
    let group = hierarchy
        .group(group_hint)
        .map_err(zarr_err_to_tiler_err)?;

    let effective_var = match variable_hint {
        Some(v) => Some(v.to_string()),
        None => {
            let group_vars = group.data_variables();
            if group_vars.len() == 1 {
                Some(group_vars[0].clone())
            } else if let Some(hint_list) = cube_vars_hint {
                let matching: Vec<&String> = hint_list
                    .iter()
                    .filter(|v| group_vars.contains(v))
                    .collect();
                if matching.len() == 1 {
                    Some(matching[0].clone())
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let sel_var = select_variable(&hierarchy, group_hint, effective_var.as_deref())
        .map_err(zarr_err_to_tiler_err)?;
    let geo = caches
        .resolve_geo_cached(
            Some(href),
            &validator,
            &adapter,
            &group,
            group_hint,
            &sel_var.name,
            sel_var.meta,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;

    let pinned = if require_pinned {
        resolve_non_spatial_slices_parts(
            &adapter,
            &hierarchy,
            &group,
            &sel_var.name,
            sel_var.meta.rank(),
            &sel_var.dims,
            sel,
            bidx_0based,
            decode_times,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?
    } else {
        Vec::new()
    };

    let width = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let height = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let wgs84_bounds = wgs84_bounds_for_geo(&geo, width, height);

    Ok(Arc::new(OpenedZarrAsset {
        store: adapter,
        caches: Arc::clone(caches),
        store_url: href.to_string(),
        validator,
        store_prefix: sel_var.store_prefix,
        group_path: group_hint.map(str::to_string),
        variable: sel_var.name,
        meta: sel_var.meta.clone(),
        dims: sel_var.dims,
        pinned,
        valid_min: sel_var.valid_min,
        valid_max: sel_var.valid_max,
        dtype: sel_var.meta.dtype,
        geo,
        wgs84_bounds,
    }))
}

/// Build `/stac/info` metadata JSON matching `/zarr/info` for an [`OpenedZarrAsset`].
pub fn build_zarr_asset_info_value<S: ByteStore>(z: &OpenedZarrAsset<S>) -> Value {
    let width = z.meta.shape[z.dims.x_axis] as u32;
    let height = z.meta.shape[z.dims.y_axis] as u32;
    let nodata_val = z.meta.effective_nodata();
    let (nodata_type, nodata_json) = match nodata_val {
        None => ("None", Value::Null),
        Some(v) if v.is_nan() => ("Nodata", Value::String("nan".into())),
        Some(v) => ("Nodata", json!(v)),
    };
    let non_spatial_dims: Vec<Value> = z
        .dims
        .non_spatial
        .iter()
        .map(|ns| json!({ "axis": ns.axis, "name": ns.name, "size": ns.len }))
        .collect();
    let mut info = json!({
        "bounds": z.geo.bounds,
        "wgs84_bounds": z.wgs84_bounds,
        "crs": z.geo.crs.description,
        "width": width,
        "height": height,
        "count": 1,
        "dtype": z.meta.dtype_label(),
        "driver": "Zarr",
        "nodata_type": nodata_type,
        "nodata_value": nodata_json,
        "band_metadata": [["b1", z.meta.attributes]],
        "band_descriptions": [["b1", z.variable]],
        "colorinterp": ["undefined"],
        "variable": z.variable,
        "group": z.group_path.as_deref().unwrap_or(""),
        "dimensions": z.meta.dimension_names,
        "non_spatial_dimensions": non_spatial_dims,
        "attributes": z.meta.attributes,
    });
    if let Some(vmin) = z.valid_min {
        info["valid_min"] = json!(vmin);
    }
    if let Some(vmax) = z.valid_max {
        info["valid_max"] = json!(vmax);
    }
    info
}

pub fn zarr_zoom_range<S: ByteStore>(tms: &TmsDef, z: &OpenedZarrAsset<S>) -> (u8, u8) {
    zoom_range_for_zarr_geo(tms, &z.geo)
}

pub fn zarr_asset_covers_bbox<S: ByteStore>(
    z: &OpenedZarrAsset<S>,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    zarr_geo_covers_bbox(&z.geo, dst_crs, dst_bounds)
}

/// Sample an [`OpenedZarrAsset`] into an `(out_w * out_h)` `f32` plane over `(dst_bounds, dst_crs)`.
#[allow(clippy::too_many_arguments)]
pub async fn sample_zarr_plane<S: ZarrByteStore>(
    z: &OpenedZarrAsset<S>,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    resample: cogzilla_kernel::ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    native_preview: bool,
) -> Result<Vec<f32>, TilerError> {
    let n_px = (out_w as usize) * (out_h as usize);
    let use_native_swath = native_preview && matches!(z.geo.grid, ZarrGrid::Curvilinear2D(_));
    let Some(plan) = plan_zarr_rect_uv(
        &z.geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        0,
        poly_mask,
        use_native_swath,
        2,
    ) else {
        return Ok(vec![f32::NAN; n_px]);
    };
    let (wx0, wy0, wx1, wy1) = plan.window_bounds();

    let caps = ZarrCaps::from_env();
    let wb = read_chunk_window_with_slices_and_caps(
        &z.store,
        &z.store_prefix,
        &z.meta,
        &z.dims,
        &z.pinned,
        wx0,
        wy0,
        wx1,
        wy1,
        16,
        &caps,
    )
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = wb.as_band_source(&refs);
    if !unscale {
        src.scale_offset = None;
    }
    if let Some(nd) = nodata_override {
        src = src.with_nodata_override(Some(nd));
    }

    Ok(plan.sample_plane(&src, out_w as usize, out_h as usize, resample))
}

/// Footprint validity check for an [`OpenedZarrAsset`] without fetching chunks.
pub fn sample_zarr_footprint<S: ByteStore>(
    z: &OpenedZarrAsset<S>,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
) -> Vec<bool> {
    sample_zarr_footprint_grid(&z.geo, dst_bounds, dst_crs, out_w, out_h, poly_mask)
}

/// Exact single-point query against an [`OpenedZarrAsset`].
pub async fn query_zarr_point_value<S: ZarrByteStore>(
    z: &OpenedZarrAsset<S>,
    lon: f64,
    lat: f64,
    orig_x: f64,
    orig_y: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<PointResult, TilerError> {
    let norm_lon = normalize_geographic_lon(lon)
        .ok_or_else(|| TilerError::NotFound(format!("longitude {lon} out of range")))?;
    let ifd_w = z.meta.shape[z.dims.x_axis] as i32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as i32;
    let Some((col_f, row_f)) = z.geo.lonlat_to_pixel(norm_lon, lat) else {
        return Err(TilerError::NotFound(format!(
            "point ({orig_x}, {orig_y}) outside Zarr dataset bounds"
        )));
    };
    let col = col_f.floor() as i32;
    let row = row_f.floor() as i32;
    if !col_f.is_finite()
        || !row_f.is_finite()
        || col < 0
        || row < 0
        || col >= ifd_w
        || row >= ifd_h
    {
        return Err(TilerError::NotFound(format!(
            "point ({orig_x}, {orig_y}) outside Zarr dataset bounds"
        )));
    }

    let caps = ZarrCaps::from_env();
    let wb = read_chunk_window_with_slices_and_caps(
        &z.store,
        &z.store_prefix,
        &z.meta,
        &z.dims,
        &z.pinned,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
        1,
        &caps,
    )
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = wb.as_band_source(&refs);
    if !unscale {
        src.scale_offset = None;
    }
    if let Some(nd) = nodata_override {
        src = src.with_nodata_override(Some(nd));
    }

    let val = if z.meta.dtype.needs_f64() {
        let v = src.sample_f64_checked(col, row);
        v.is_finite().then_some(v)
    } else {
        let v = src.sample_checked(col, row);
        v.is_finite().then_some(f64::from(v))
    };

    Ok(PointResult {
        coordinates: [orig_x, orig_y],
        values: vec![val],
        band_names: vec!["b1".into()],
    })
}

fn json_to_band_stats(v: &Value) -> BandStats {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let hist = v
        .get("histogram")
        .and_then(|h| h.as_array())
        .and_then(|arr| {
            let counts: Vec<u64> = arr
                .first()?
                .as_array()?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0))
                .collect();
            let edges: Vec<f64> = arr
                .get(1)?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64())
                .collect();
            Some(BandHistogram::NumericInt(counts, edges))
        })
        .unwrap_or_else(|| BandHistogram::NumericInt(Vec::new(), Vec::new()));

    let mut percentiles = Vec::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            if let Some(rest) = k.strip_prefix("percentile_")
                && let Ok(p) = rest.parse::<f64>()
            {
                percentiles.push((p, val.as_f64().map(StatScalar::F64)));
            }
        }
    }

    BandStats {
        min: f("min").map(StatScalar::F64),
        max: f("max").map(StatScalar::F64),
        mean: f("mean"),
        count: StatCount::Int(u("count")),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: f("median").map(StatScalar::F64),
        majority: f("majority").map(StatScalar::F64),
        minority: f("minority").map(StatScalar::F64),
        unique: StatCount::Int(u("unique")),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: StatCount::Int(u("masked_pixels")),
        valid_pixels: StatCount::Int(u("valid_pixels")),
        percentiles,
        histogram: hist,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: v
            .get("description")
            .and_then(|d| d.as_str())
            .map(String::from),
    }
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for an [`OpenedZarrAsset`].
#[allow(clippy::too_many_arguments)]
pub async fn compute_zarr_asset_stats_json<S: ZarrByteStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    z: &OpenedZarrAsset<S>,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
) -> Result<Value, TilerError> {
    let ifd_w = z.meta.shape[z.dims.x_axis] as u32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as u32;
    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    if z.dtype.needs_f64() {
        let pixels = if max_size > 0 && (ifd_w > max_size || ifd_h > max_size) {
            let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
            let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
            let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
            let Some(built) = build_zarr_rect_coords(
                &z.geo.crs.model,
                z.geo.crs.epsg,
                z.geo.bounds,
                &z.geo,
                ifd_w,
                ifd_h,
                ow,
                oh,
                0,
                None,
                false,
            )
            .map_err(zarr_err_to_tiler_err)?
            else {
                let st = compute_f64_band_stats(&[], &z.variable, opts);
                return Ok(json!({ "b1": st }));
            };
            let caps = ZarrCaps::from_env();
            let wb = read_chunk_window_with_slices_and_caps(
                &z.store,
                &z.store_prefix,
                &z.meta,
                &z.dims,
                &z.pinned,
                built.wx0,
                built.wy0,
                built.wx1,
                built.wy1,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            z.caches.record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !unscale {
                src.scale_offset = None;
            }
            if let Some(nd) = eff_nodata {
                src = src.with_nodata_override(Some(nd));
            }
            built.coords.sample_plane_cpu_f64(
                &src,
                built.grid_w,
                built.grid_h,
                cogzilla_kernel::ResampleMode::Nearest,
            )
        } else {
            let caps = ZarrCaps::from_env();
            let wb = read_chunk_window_with_slices_and_caps(
                &z.store,
                &z.store_prefix,
                &z.meta,
                &z.dims,
                &z.pinned,
                0,
                0,
                ifd_w,
                ifd_h,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            z.caches.record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !unscale {
                src.scale_offset = None;
            }
            if let Some(nd) = eff_nodata {
                src = src.with_nodata_override(Some(nd));
            }
            let mut px = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
            for r in 0..ifd_h as i32 {
                for c in 0..ifd_w as i32 {
                    px.push(src.sample_f64_checked(c, r));
                }
            }
            px
        };
        let st = compute_f64_band_stats(&pixels, &z.variable, opts);
        return Ok(json!({ "b1": st }));
    }
    let plane: Vec<f32> = if max_size > 0 && (ifd_w > max_size || ifd_h > max_size) {
        let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
        let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
        let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
        sample_zarr_plane(
            z,
            z.geo.bounds,
            &z.geo.crs.model,
            ow,
            oh,
            None,
            cogzilla_kernel::ResampleMode::Nearest,
            eff_nodata,
            unscale,
            true,
        )
        .await?
    } else {
        let caps = ZarrCaps::from_env();
        let wb = read_chunk_window_with_slices_and_caps(
            &z.store,
            &z.store_prefix,
            &z.meta,
            &z.dims,
            &z.pinned,
            0,
            0,
            ifd_w,
            ifd_h,
            16,
            &caps,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        z.caches.record_window_metrics(&wb);
        let refs = wb.block_refs();
        let mut src = wb.as_band_source(&refs);
        if !unscale {
            src.scale_offset = None;
        }
        if let Some(nd) = eff_nodata {
            src = src.with_nodata_override(Some(nd));
        }
        let mut px = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
        for r in 0..ifd_h as i32 {
            for c in 0..ifd_w as i32 {
                px.push(src.sample_checked(c, r));
            }
        }
        px
    };
    let _ = stats;
    let st = compute_f32_band_stats_with_gpu(gpu, &plane, &z.variable, opts);
    Ok(json!({ "b1": st }))
}

/// Compute typed [`DatasetStatistics`] for an [`OpenedZarrAsset`].
#[allow(clippy::too_many_arguments)]
pub async fn compute_zarr_asset_stats_typed<S: ZarrByteStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    z: &OpenedZarrAsset<S>,
    opts: &DatasetStatsOpts,
) -> Result<DatasetStatistics, TilerError> {
    let val = compute_zarr_asset_stats_json(
        gpu,
        stats,
        z,
        opts.max_size,
        opts.unscale,
        opts.nodata_override,
        &opts.stats,
    )
    .await?;
    let mut bands = BTreeMap::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            bands.insert(k.clone(), json_to_band_stats(v));
        }
    }
    Ok(DatasetStatistics { bands })
}

/// Exact analytical coverage-weighted zonal statistics JSON for an [`OpenedZarrAsset`].
#[allow(clippy::too_many_arguments)]
pub async fn compute_zarr_polygon_stats<S: ZarrByteStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    z: &OpenedZarrAsset<S>,
    mask: &PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
) -> Result<Value, TilerError> {
    compute_zarr_mask_stats_for_asset(
        gpu,
        stats,
        &z.caches,
        &z.store,
        &z.store_prefix,
        &z.variable,
        &z.meta,
        &z.dims,
        &z.geo,
        &z.pinned,
        mask,
        area_weighted,
        unscale,
        nodata_override,
        opts,
    )
    .await
    .map_err(zarr_err_to_tiler_err)
}

/// High-level Zarr dataset reader implementing [`DatasetReader`], [`ZarrAssetHandle`],
/// multidimensional [`Self::read_cube`] `(T, C, H, W)`, and chunk-amortized timeseries APIs (#855).
#[derive(Clone)]
pub struct ZarrReader<S: ByteStore> {
    pub asset: Arc<OpenedZarrAsset<S>>,
    pub hierarchy: Arc<ZarrHierarchy>,
    pub selection: ZarrBandSelection,
    pub gpu: Option<Arc<GpuBackend>>,
    pub stats: Option<Arc<EngineStats>>,
}

impl<S: ZarrByteStore> ZarrReader<S> {
    /// Open a [`ZarrReader<S>`] directly from a store, [`ZarrCaches`], optional [`GpuBackend`],
    /// URI, optional variable/group, and [`ZarrOpenOpts`].
    #[allow(clippy::too_many_arguments)]
    pub async fn open(
        store: &S,
        caches: &Arc<ZarrCaches>,
        gpu: Option<Arc<GpuBackend>>,
        stats: Option<Arc<EngineStats>>,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, TilerError> {
        let (adapter, hierarchy, validator) =
            open_store_and_hierarchy_with_ref(store, caches, uri, &opts.icechunk_ref)
                .await
                .map_err(zarr_err_to_tiler_err)?;
        let grp = hierarchy.group(group).map_err(zarr_err_to_tiler_err)?;

        let effective_var = match variable {
            Some(v) => Some(v.to_string()),
            None => {
                let group_vars = grp.data_variables();
                if group_vars.len() == 1 {
                    Some(group_vars[0].clone())
                } else if let Some(ref hint_list) = opts.cube_vars_hint {
                    let matching: Vec<&String> = hint_list
                        .iter()
                        .filter(|v| group_vars.contains(v))
                        .collect();
                    if matching.len() == 1 {
                        Some(matching[0].clone())
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        let sel_var = select_variable(&hierarchy, group, effective_var.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let geo = caches
            .resolve_geo_cached(
                Some(uri),
                &validator,
                &adapter,
                &grp,
                group,
                &sel_var.name,
                sel_var.meta,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;

        let selection = if opts.temporal_op.is_some() || opts.require_pinned {
            resolve_zarr_selection(
                &adapter,
                &hierarchy,
                &grp,
                &sel_var,
                &opts.sel,
                opts.bidx_0based,
                opts.decode_times,
                opts.temporal_op.as_deref(),
                opts.trend_unit.as_deref(),
                opts.threshold_explicit,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?
        } else {
            ZarrBandSelection::Single(Vec::new())
        };

        let pinned = match &selection {
            ZarrBandSelection::Single(p) => p.clone(),
            ZarrBandSelection::Temporal(plan) => plan.pinned.clone(),
        };
        let width = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
        let height = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
        let wgs84_bounds = wgs84_bounds_for_geo(&geo, width, height);

        let asset = Arc::new(OpenedZarrAsset {
            store: adapter,
            caches: Arc::clone(caches),
            store_url: uri.to_string(),
            validator,
            store_prefix: sel_var.store_prefix,
            group_path: group.map(str::to_string),
            variable: sel_var.name,
            meta: sel_var.meta.clone(),
            dims: sel_var.dims,
            pinned,
            valid_min: sel_var.valid_min,
            valid_max: sel_var.valid_max,
            dtype: sel_var.meta.dtype,
            geo,
            wgs84_bounds,
        });

        Ok(Arc::new(Self {
            asset,
            hierarchy,
            selection,
            gpu,
            stats,
        }))
    }

    /// Data variable names in the active group.
    pub fn variables(&self) -> Vec<String> {
        self.hierarchy
            .group(self.asset.group_path.as_deref())
            .map(|g| g.data_variables())
            .unwrap_or_default()
    }

    /// Dimension names and sizes for the active variable.
    pub fn dims(&self) -> Vec<(String, u64)> {
        self.asset
            .meta
            .shape
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                let name = self
                    .asset
                    .meta
                    .dimension_names
                    .as_ref()
                    .and_then(|names| names.get(i))
                    .and_then(|n| n.clone())
                    .unwrap_or_else(|| format!("axis_{i}"));
                (name, sz)
            })
            .collect()
    }

    /// Coordinate array names present in the active group.
    pub fn coordinates(&self) -> Vec<String> {
        self.hierarchy
            .group(self.asset.group_path.as_deref())
            .map(|g| {
                let data_vars = g.data_variables();
                g.arrays()
                    .into_iter()
                    .filter(|(n, _)| !data_vars.iter().any(|v| v == n))
                    .map(|(n, _)| n)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Read an aligned `(T, 1, H, W)` spatiotemporal cube across `sel_params` in one
    /// chunk-coalesced pass per time step.
    pub async fn read_cube(
        &self,
        geobox: &GeoBox,
        sel_params: &[String],
        decode_times: bool,
        opts: &ReadOpts,
    ) -> Result<TemporalRasterCube, TilerError> {
        let grp = self
            .hierarchy
            .group(self.asset.group_path.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let sel_var = self.asset.selected_variable();
        let resolved = resolve_temporal_axis_and_slices(
            &self.asset.store,
            &self.hierarchy,
            &grp,
            &sel_var,
            sel_params,
            decode_times,
            false,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;

        let out_w = geobox.width;
        let out_h = geobox.height;
        let n_px = (out_w as usize) * (out_h as usize);
        let n_t = resolved.raw_slices.len();

        let Some(plan) = plan_zarr_rect_uv(
            &self.asset.geo,
            &geobox.crs,
            geobox.bounds(),
            out_w,
            out_h,
            0,
            None,
            false,
            2,
        ) else {
            let mut slab = AlignedF32Slab::new_uninit(n_t * n_px);
            slab.as_mut_slice().fill(f32::NAN);
            let times = resolved
                .raw_slices
                .iter()
                .map(|&(idx, _)| slice_time_label(&resolved.time_labels, idx))
                .collect();
            return Ok(TemporalRasterCube {
                geobox: geobox.clone(),
                time_dimension: resolved.time_dim_name,
                times,
                channels: 1,
                data: RasterPlanes::F32(slab),
                mask: RasterMask::AlphaU8(vec![0u8; n_px]),
                band_meta: vec![self.band_meta()],
            });
        };

        let (wx0, wy0, wx1, wy1) = plan.window_bounds();
        let caps = ZarrCaps::from_env();
        let mut slab = AlignedF32Slab::new_uninit(n_t * n_px);
        let dst = slab.as_mut_slice();
        let mut times = Vec::with_capacity(n_t);
        let mut any_valid = vec![0u8; n_px];

        for (t_i, &(slice_idx, _)) in resolved.raw_slices.iter().enumerate() {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            let mut pinned = resolved.pinned.clone();
            pinned.push((resolved.time_axis, slice_idx as u64));
            let wb = read_chunk_window_with_slices_and_caps(
                &self.asset.store,
                &self.asset.store_prefix,
                &self.asset.meta,
                &self.asset.dims,
                &pinned,
                wx0,
                wy0,
                wx1,
                wy1,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            self.asset.caches.record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !opts.unscale {
                src.scale_offset = None;
            }
            if let Some(nd) = opts.nodata_override {
                src = src.with_nodata_override(Some(nd as f32));
            }
            let plane = plan.sample_plane(&src, out_w as usize, out_h as usize, opts.resample);
            let off = t_i * n_px;
            dst[off..off + n_px].copy_from_slice(&plane);
            for (m, &v) in any_valid.iter_mut().zip(plane.iter()) {
                if v.is_finite() {
                    *m = 255;
                }
            }
        }

        let mask = if any_valid.iter().all(|&a| a == 255) {
            RasterMask::AllValid
        } else {
            RasterMask::AlphaU8(any_valid)
        };

        Ok(TemporalRasterCube {
            geobox: geobox.clone(),
            time_dimension: resolved.time_dim_name,
            times,
            channels: 1,
            data: RasterPlanes::F32(slab),
            mask,
            band_meta: vec![self.band_meta()],
        })
    }

    /// Chunk-amortized timeseries at one or more WGS84 `(lon, lat)` points.
    pub async fn timeseries_at_points(
        &self,
        sel_params: &[String],
        decode_times: bool,
        points_lonlat: &[(f64, f64)],
        nodata: Option<f32>,
        unscale: bool,
    ) -> Result<TimeseriesPointsOutput, TilerError> {
        let grp = self
            .hierarchy
            .group(self.asset.group_path.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let sel_var = self.asset.selected_variable();
        let resolved = resolve_temporal_axis_and_slices(
            &self.asset.store,
            &self.hierarchy,
            &grp,
            &sel_var,
            sel_params,
            decode_times,
            false,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let store_arc: Arc<dyn ZarrStore> = Arc::new(self.asset.store.clone());
        timeseries_at_points(
            store_arc,
            &self.asset.caches,
            self.asset.store_prefix.clone(),
            &self.asset.variable,
            Arc::new(self.asset.meta.clone()),
            &self.asset.dims,
            &self.asset.geo,
            &resolved,
            points_lonlat,
            nodata,
            unscale,
        )
        .await
    }

    /// Chunk-amortized zonal statistics timeseries over one or more [`PolygonMask`] zones.
    #[allow(clippy::too_many_arguments)]
    pub async fn timeseries_over_zones(
        &self,
        sel_params: &[String],
        decode_times: bool,
        zones: &[PolygonMask],
        area_weighted: bool,
        nodata: Option<f32>,
        unscale: bool,
        stats_opts: &StatsOptions,
    ) -> Result<TimeseriesZonesOutput, TilerError> {
        let grp = self
            .hierarchy
            .group(self.asset.group_path.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let sel_var = self.asset.selected_variable();
        let resolved = resolve_temporal_axis_and_slices(
            &self.asset.store,
            &self.hierarchy,
            &grp,
            &sel_var,
            sel_params,
            decode_times,
            false,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let store_arc: Arc<dyn ZarrStore> = Arc::new(self.asset.store.clone());
        timeseries_over_zones(
            store_arc,
            &self.asset.caches,
            self.asset.store_prefix.clone(),
            &self.asset.variable,
            Arc::new(self.asset.meta.clone()),
            &self.asset.dims,
            &self.asset.geo,
            &resolved,
            zones,
            area_weighted,
            nodata,
            unscale,
            stats_opts,
        )
        .await
    }

    fn band_meta(&self) -> BandMeta {
        let (scale, offset) = self.asset.meta.scale_offset().unwrap_or((1.0, 0.0));
        BandMeta {
            name: self.asset.variable.clone(),
            source_sample_type: self.asset.dtype,
            nodata: self.asset.meta.effective_nodata(),
            scale: f64::from(scale),
            offset: f64::from(offset),
            description: Some(self.asset.variable.clone()),
            wavelength: None,
            colorinterp: None,
        }
    }

    fn dataset_info(&self) -> DatasetInfo {
        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").expect("builtin WebMercatorQuad");
        let (minzoom, maxzoom) = zoom_range_for_zarr_geo(tms, &self.asset.geo);
        DatasetInfo {
            bounds_wgs84: self.asset.wgs84_bounds,
            minzoom,
            maxzoom,
            width: self.asset.meta.shape[self.asset.dims.x_axis] as u32,
            height: self.asset.meta.shape[self.asset.dims.y_axis] as u32,
            band_count: 1,
            sample_type: self.asset.dtype,
            nodata: self.asset.meta.effective_nodata(),
            band_descriptions: vec![self.asset.variable.clone()],
        }
    }

    async fn read_impl(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        let out_w = geobox.width;
        let out_h = geobox.height;
        let n_px = (out_w as usize) * (out_h as usize);
        let halo = opts.bands.halo_pixels();
        let ifd_w = self.asset.meta.shape[self.asset.dims.x_axis] as u32;
        let ifd_h = self.asset.meta.shape[self.asset.dims.y_axis] as u32;
        let dst_epsg = match &geobox.crs {
            CrsModel::Epsg3857 => Some(3857u16),
            CrsModel::Geographic => Some(4326u16),
            _ => None,
        };
        let Some(built) = build_zarr_rect_coords(
            &geobox.crs,
            dst_epsg,
            geobox.bounds(),
            &self.asset.geo,
            ifd_w,
            ifd_h,
            out_w,
            out_h,
            halo,
            None,
            false,
        )
        .map_err(zarr_err_to_tiler_err)?
        else {
            let mut slab = AlignedF32Slab::new_uninit(n_px);
            slab.as_mut_slice().fill(f32::NAN);
            return Ok(RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: 1,
                    data: RasterPlanes::F32(slab),
                },
                mask: RasterMask::AlphaU8(vec![0u8; n_px]),
                band_meta: vec![self.band_meta()],
            });
        };

        let sel_var = self.asset.selected_variable();
        let caps = ZarrCaps::from_env();
        let nodata_f32 = opts.nodata_override.map(|v| v as f32);
        let wb = read_zarr_window(
            &self.asset.store,
            &self.asset.caches,
            &sel_var,
            &self.selection,
            built.wx0,
            built.wy0,
            built.wx1,
            built.wy1,
            16,
            &caps,
            nodata_f32,
            opts.unscale,
            self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let refs = wb.block_refs();
        let src = configure_band_source(
            &wb,
            &refs,
            self.asset.dtype,
            opts.unscale,
            nodata_f32,
            &self.selection,
        );

        // Preserve f64 precision for wide dtypes when no Expr/Speckle/Complex transform is requested.
        if self.asset.dtype.needs_f64()
            && !self.selection.is_temporal()
            && matches!(opts.bands, BandSelection::All | BandSelection::Indices(_))
            && halo == 0
        {
            let vals = built.coords.sample_plane_cpu_f64(
                &src,
                built.grid_w,
                built.grid_h,
                opts.resample,
            );
            let alpha: Vec<u8> = vals
                .iter()
                .map(|&v| if v.is_finite() { 255 } else { 0 })
                .collect();
            let mask = if alpha.iter().all(|&a| a == 255) {
                RasterMask::AllValid
            } else {
                RasterMask::AlphaU8(alpha)
            };
            return Ok(RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: 1,
                    data: RasterPlanes::F64(vals),
                },
                mask,
                band_meta: vec![self.band_meta()],
            });
        }

        let complex_mode = match &opts.bands {
            BandSelection::Complex { mode, .. } => *mode,
            BandSelection::Speckle { .. } => Some(ComplexMode::Intensity),
            _ => None,
        };
        let raw_plane = built.coords.sample_plane_cpu(
            &src,
            built.grid_w,
            built.grid_h,
            opts.resample,
            complex_mode,
        );
        let plane = match &opts.bands {
            BandSelection::Expr(prog) => {
                if halo > 0 {
                    let mut out = vec![f32::NAN; n_px];
                    prog.eval_plane_with_halo(&[&raw_plane], built.grid_w, built.grid_h, &mut out);
                    out
                } else {
                    raw_plane
                        .iter()
                        .map(|&v| {
                            if v.is_finite() {
                                prog.eval(&[v])
                            } else {
                                f32::NAN
                            }
                        })
                        .collect()
                }
            }
            BandSelection::Speckle { algorithm, .. } => {
                cogzilla_kernel::speckle_filter_unpadded(
                    &raw_plane,
                    out_w as usize,
                    out_h as usize,
                    *algorithm,
                )
            }
            _ => raw_plane,
        };

        let alpha: Vec<u8> = plane
            .iter()
            .map(|&v| if v.is_finite() { 255 } else { 0 })
            .collect();
        let mask = if alpha.iter().all(|&a| a == 255) {
            RasterMask::AllValid
        } else {
            RasterMask::AlphaU8(alpha)
        };
        Ok(RasterBuffer {
            geobox: geobox.clone(),
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::from_f32_planes(&[&plane]),
            },
            mask,
            band_meta: vec![self.band_meta()],
        })
    }

    async fn render_impl(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        let target_geobox = if plan.buffer_px > 0 {
            geobox
                .pad_pixels(plan.buffer_px)
                .unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let dst_bounds = target_geobox.bounds();
        let dst_epsg = match &target_geobox.crs {
            CrsModel::Epsg3857 => 3857u16,
            _ => 4326u16,
        };
        let out_w = target_geobox.width;
        let out_h = target_geobox.height;

        // Vector extraction fast path (MVT 2.1 / GeoJSON contours, isobands, polygonize; #813).
        if let RenderStyle::Vector {
            math,
            mode,
            spec,
            mvt_buffer,
            ..
        } = &plan.style
        {
            let mut render_opts = ZarrRenderOpts {
                unscale: plan.unscale,
                nodata: plan.nodata_override,
                resample: plan.resample,
                return_mask: plan.return_mask,
                ..ZarrRenderOpts::default()
            };
            let render_spec = ZarrRenderSpec {
                expr: math.clone(),
                ..ZarrRenderSpec::default()
            };
            render_opts.has_expression = render_spec.expr.is_some();
            let sel_var = self.asset.selected_variable();
            let (plane, _, _) = render_zarr_rect_scalar_plane(
                &self.asset.store,
                &self.asset.caches,
                &sel_var,
                &self.asset.geo,
                &self.selection,
                &target_geobox.crs,
                dst_bounds,
                out_w,
                out_h,
                &render_opts,
                render_spec,
                None,
                self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            let vals: Vec<f64> = plane.into_iter().map(f64::from).collect();
            let grid = cogzilla_raster::ContourGrid::from_pixel_centers(
                dst_bounds,
                out_w as usize,
                out_h as usize,
                vals,
            )
            .map_err(TilerError::BadRequest)?;
            let vec_mode = match mode {
                crate::plan::VectorExtractMode::Contours => VecExtractMode::Contours,
                crate::plan::VectorExtractMode::Isobands => VecExtractMode::Isobands,
                crate::plan::VectorExtractMode::Polygonize => VecExtractMode::Polygonize,
            };
            let vec_spec = VecContourSpec::from_opts(
                Some(f64::from(spec.increment)),
                spec.minz.map(f64::from),
                spec.maxz.map(f64::from),
            )?;
            return match plan.format {
                TilerOutputFormat::Mvt => {
                    let bytes = extract_vector_mvt(
                        &grid,
                        dst_bounds,
                        vec_mode,
                        &vec_spec,
                        *mvt_buffer,
                    )?;
                    Ok(EncodedOutput {
                        bytes: bytes::Bytes::from(bytes),
                        content_type: "application/vnd.mapbox-vector-tile",
                    })
                }
                TilerOutputFormat::GeoJson => {
                    let bytes = extract_vector_geojson(
                        &grid,
                        &target_geobox.crs,
                        &target_geobox.crs,
                        vec_mode,
                        &vec_spec,
                    )?;
                    Ok(EncodedOutput {
                        bytes: bytes::Bytes::from(bytes),
                        content_type: "application/geo+json",
                    })
                }
                _ => Err(TilerError::BadRequest(
                    "RenderStyle::Vector requires TilerOutputFormat::Mvt or GeoJson".into(),
                )),
            };
        }

        let mut opts = ZarrRenderOpts {
            unscale: plan.unscale,
            nodata: plan.nodata_override,
            resample: plan.resample,
            return_mask: plan.return_mask,
            has_colormap_override: plan.custom_colormap.is_some(),
            has_color_formula: plan.color_formula.is_some(),
            ..ZarrRenderOpts::default()
        };
        let mut spec = ZarrRenderSpec {
            custom_cmap: plan.custom_colormap.clone(),
            color_formula: plan.color_formula.clone(),
            ..ZarrRenderSpec::default()
        };

        match &plan.style {
            RenderStyle::SingleBand {
                rescale, colormap, ..
            } => {
                opts.rescale = Some(*rescale);
                opts.colormap = *colormap;
                opts.colormap_explicit = true;
            }
            RenderStyle::ExprVm {
                prog,
                rescale,
                colormap,
            } => {
                spec.expr = Some(prog.clone());
                opts.has_expression = true;
                opts.rescale = Some(*rescale);
                opts.colormap = *colormap;
                opts.colormap_explicit = true;
            }
            RenderStyle::Dem {
                algorithm,
                rescale,
                colormap,
                math,
                ..
            } => {
                spec.expr = math.clone();
                opts.has_expression = spec.expr.is_some();
                opts.has_algorithm = true;
                spec.alg = Some(if matches!(algorithm, cogzilla_kernel::DemAlgorithm::ShadedRelief { .. }) {
                    ZarrAlg::ShadedRelief {
                        alg: *algorithm,
                        default_rescale: *rescale,
                    }
                } else {
                    ZarrAlg::DemStencil {
                        alg: *algorithm,
                        default_rescale: *rescale,
                        default_cmap: Some(*colormap),
                    }
                });
                opts.rescale = Some(*rescale);
                opts.colormap = *colormap;
                opts.colormap_explicit = true;
            }
            RenderStyle::Terrain {
                algorithm, math, ..
            } => {
                spec.expr = math.clone();
                opts.has_expression = spec.expr.is_some();
                opts.has_algorithm = true;
                spec.alg = Some(ZarrAlg::TerrainRgb(*algorithm));
            }
            RenderStyle::Speckle {
                algorithm,
                rescale_min,
                rescale_max,
                colormap,
                ..
            } => {
                opts.has_algorithm = true;
                spec.alg = Some(ZarrAlg::Speckle(*algorithm));
                opts.rescale = Some((rescale_min[0], rescale_max[0]));
                opts.colormap = *colormap;
                opts.colormap_explicit = true;
            }
            RenderStyle::Complex {
                mode,
                rescale,
                colormap,
                ..
            } => {
                opts.complex_mode = Some(*mode);
                opts.rescale = Some(*rescale);
                opts.colormap = *colormap;
                opts.colormap_explicit = true;
            }
            _ => {}
        }

        let (fmt, content_type) = match &plan.format {
            TilerOutputFormat::GeoTiff(topt) => {
                opts.tiff_options = *topt;
                (OutputFormat::RawF32, "image/tiff; application=geotiff")
            }
            TilerOutputFormat::Raster(f) => (*f, raster_content_type(*f)),
            TilerOutputFormat::Auto => (OutputFormat::Png, "image/png"),
            TilerOutputFormat::GeoJson | TilerOutputFormat::Mvt => {
                return Err(TilerError::BadRequest(
                    "vector format requires RenderStyle::Vector".into(),
                ));
            }
        };

        let sel_var = self.asset.selected_variable();
        let bytes = render_zarr_coords_to_bytes(
            self.gpu.as_deref(),
            self.stats.as_deref(),
            &self.asset.caches,
            &self.asset.store_url,
            &self.asset.validator,
            &self.asset.store,
            &sel_var,
            &self.asset.geo,
            &self.selection,
            &target_geobox.crs,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            None,
            &opts,
            &spec,
            fmt,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;

        Ok(EncodedOutput {
            bytes,
            content_type,
        })
    }
}

impl<S: ZarrByteStore> DatasetReader for ZarrReader<S> {
    fn info(&self) -> DatasetInfo {
        self.dataset_info()
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        let this = self.clone();
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move { this.read_impl(&geobox, &opts).await }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let this = self.clone();
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move { this.render_impl(&geobox, &plan).await }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        let asset = Arc::clone(&self.asset);
        let unscale = opts.unscale;
        let nodata = opts.nodata_override;
        async move { query_zarr_point_value(&asset, lon, lat, lon, lat, unscale, nodata).await }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let asset = Arc::clone(&self.asset);
        let gpu = self.gpu.clone();
        let stats = self.stats.clone();
        let opts = opts.clone();
        async move {
            compute_zarr_asset_stats_typed(gpu.as_deref(), stats.as_deref(), &asset, &opts).await
        }
    }
}

impl<S: ZarrByteStore> ZarrAssetHandle for ZarrReader<S> {
    fn info(&self) -> DatasetInfo {
        self.dataset_info()
    }

    fn read<'a>(
        &'a self,
        geobox: &'a GeoBox,
        opts: &'a ReadOpts,
    ) -> BoxZarrFuture<'a, Result<RasterBuffer, TilerError>> {
        Box::pin(async move { self.read_impl(geobox, opts).await })
    }

    fn render<'a>(
        &'a self,
        geobox: &'a GeoBox,
        plan: &'a RenderPlan,
    ) -> BoxZarrFuture<'a, Result<EncodedOutput, TilerError>> {
        Box::pin(async move { self.render_impl(geobox, plan).await })
    }

    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a PointOpts,
    ) -> BoxZarrFuture<'a, Result<PointResult, TilerError>> {
        Box::pin(async move {
            query_zarr_point_value(
                &self.asset,
                lon,
                lat,
                lon,
                lat,
                opts.unscale,
                opts.nodata_override,
            )
            .await
        })
    }

    fn statistics<'a>(
        &'a self,
        opts: &'a DatasetStatsOpts,
    ) -> BoxZarrFuture<'a, Result<DatasetStatistics, TilerError>> {
        Box::pin(async move {
            compute_zarr_asset_stats_typed(
                self.gpu.as_deref(),
                self.stats.as_deref(),
                &self.asset,
                opts,
            )
            .await
        })
    }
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
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_tms::GeoBox;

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
