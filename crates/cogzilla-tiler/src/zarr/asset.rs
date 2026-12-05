//! Opened Zarr asset representation, plane/footprint sampling, point query, and stats.

use std::collections::BTreeMap;
use std::sync::Arc;

use cogzilla_io::ByteStore;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::SampleType;
use cogzilla_tms::{GeoBox, TmsDef};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, IcechunkRef, SelectedVariable, ZarrCaps, ZarrGeo, ZarrGrid,
    select_variable,
};
use cogzilla_zonal::{PolygonMask, StatsOptions, compute_f64_band_stats};
use serde_json::{Value, json};

use crate::band_stats::compute_f32_band_stats_with_gpu;
use crate::buffer::{BandMeta, RasterMask, RasterPlanes};
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::{DatasetInfo, DatasetStatistics, DatasetStatsOpts, PointResult};
use crate::reader::json_to_band_stats;

use super::cache::{ZarrCaches, ZarrSourceRevision};
use super::ctx::ZarrVarCtx;
use super::grid::{ZarrRectUvParams, plan_zarr_rect_uv};
use super::grid_coords::{ZarrRectCoordsParams, build_zarr_rect_coords};
use super::grid_plan::{
    sample_zarr_footprint_grid, wgs84_bounds_for_geo, zarr_geo_covers_bbox,
    zoom_range_for_zarr_geo,
};
use super::render::{
    ZarrBandSelection, ZarrNonSpatialSliceParams, effective_zarr_nodata,
    resolve_non_spatial_slices_parts,
};
use super::store_adapter::{ByteStoreZarrAdapter, ZarrByteStore, zarr_err_to_tiler_err};
use super::store_open::open_store_and_hierarchy_url;
use super::zonal::{ZarrMaskStatsRequest, compute_zarr_mask_stats_bands_with_ctx};

/// Options controlling [`crate::TilerContext::open_zarr`] and [`crate::ZarrReader::open`].
#[derive(Debug, Clone)]
pub struct ZarrOpenOpts {
    /// Icechunk branch, tag, or snapshot reference to open (default: [`IcechunkRef::Default`]).
    pub icechunk_ref: IcechunkRef,
    /// Non-spatial dimension selectors in `"dim=value"` or `"dim=start..end"` range syntax
    /// (default: empty).
    pub sel: Vec<String>,
    /// Optional 0-based index along the first unpinned non-spatial dimension when not selected
    /// via `sel` (default: `None`).
    pub bidx_0based: Option<u64>,
    /// When `true`, decode CF-convention time coordinates so ISO-8601 strings can be used in
    /// `sel` (default: `false`).
    pub decode_times: bool,
    /// Optional temporal reduction operator applied across a `sel` time range, e.g. `"mean"`,
    /// `"min"`, `"max"`, `"theil_sen"` (default: `None`).
    pub temporal_op: Option<String>,
    /// Optional time unit for temporal trend slopes, e.g. `"day"` or `"year"` (requires
    /// `temporal_op`; default: `None`).
    pub trend_unit: Option<String>,
    /// Optional explicit numeric threshold for threshold-based temporal operators
    /// (default: `None`).
    pub threshold_explicit: Option<f64>,
    /// Optional candidate data-variable names (e.g. from STAC `cube:variables`) used to
    /// disambiguate when no explicit variable name is given (default: `None`).
    pub cube_vars_hint: Option<Vec<String>>,
    /// When `true`, require all non-spatial dimensions to resolve to pinned slice indices at
    /// open time (default: `false`).
    pub require_pinned: bool,
    /// When `true`, automatically select the default multiscale pyramid level when no explicit
    /// group path is provided (default: `false`).
    pub default_multiscale: bool,
    /// Optional Zarr read safety caps resolved once when opening the asset.
    /// When `None`, [`ZarrCaps::from_env`] is read once at open time.
    pub caps: Option<ZarrCaps>,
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
            default_multiscale: false,
            caps: None,
        }
    }
}

impl ZarrOpenOpts {
    /// Return options with `decode_times: true` and `require_pinned: true` (all other fields at
    /// their [`Default`] values).
    pub fn default_pinned() -> Self {
        Self {
            decode_times: true,
            require_pinned: true,
            ..Self::default()
        }
    }
}

/// Contiguous `(T, C, H, W)` spatiotemporal raster cube for multidimensional Zarr reads.
#[derive(Debug)]
pub struct TemporalRasterCube {
    /// Spatial grid geometry (`width`, `height`, CRS, and affine transform) of each time slice.
    pub geobox: GeoBox,
    /// Name of the temporal dimension axis in the source Zarr variable (e.g. `"time"`).
    pub time_dimension: String,
    /// Ordered coordinate values along `time_dimension` (ISO-8601 strings or numeric coordinates).
    pub times: Vec<Value>,
    /// Number of channels (`C`) per time step.
    pub channels: usize,
    /// Contiguous `(T, C, H, W)` slab of length `times.len() * channels * H * W`.
    pub data: RasterPlanes,
    /// Pixel validity/alpha mask covering the spatiotemporal cube.
    pub mask: RasterMask,
    /// Per-channel band metadata aligned with `channels`.
    pub band_meta: Vec<BandMeta>,
}

impl TemporalRasterCube {
    /// Number of time steps (`T`) in the cube.
    pub fn time_steps(&self) -> usize {
        self.times.len()
    }

    /// Spatial width (`W`) in pixels.
    pub fn width(&self) -> usize {
        self.geobox.width as usize
    }

    /// Spatial height (`H`) in pixels.
    pub fn height(&self) -> usize {
        self.geobox.height as usize
    }
}

/// Opened Zarr variable handle reusable across direct Zarr and STAC format-polymorphic assets.
///
/// Always routes [`ZarrGeo`] resolution through [`ZarrCaches`] so 1D rectilinear tables and
/// 2D curvilinear BVHs are built once per store validator.
#[derive(Clone)]
pub struct OpenedZarrAsset<S: ByteStore> {
    /// Underlying Zarr store adapter backed by `S`.
    pub store: ByteStoreZarrAdapter<S>,
    /// Shared Zarr hierarchy, chunk, and coordinate-grid caches.
    pub caches: Arc<ZarrCaches>,
    /// Original store URL or URI passed at open time.
    pub store_url: String,
    /// Typed source revision (Icechunk snapshot, mutable root + generation, etc.) for cache invalidation.
    pub revision: ZarrSourceRevision,
    /// Relative path prefix of the selected array inside the Zarr store.
    pub store_prefix: String,
    /// Optional Zarr group path within the store hierarchy (`None` for the root group).
    pub group_path: Option<String>,
    /// Selected data-variable name.
    pub variable: String,
    /// Parsed Zarr array metadata (shape, chunk grid, codecs, dtype, fill value, attributes).
    pub meta: ArrayMeta,
    /// Classified spatial (`x_axis`, `y_axis`) and non-spatial dimension layout.
    pub dims: ArrangedDims,
    /// Resolved `(0-based axis, 0-based index)` slices pinning each non-spatial dimension.
    pub pinned: Vec<(usize, u64)>,
    /// Optional `valid_min` attribute extracted from array metadata.
    pub valid_min: Option<f64>,
    /// Optional `valid_max` attribute extracted from array metadata.
    pub valid_max: Option<f64>,
    /// Native sample data type of the Zarr array.
    pub dtype: SampleType,
    /// Resolved spatial grid (regular affine, 1D rectilinear, or 2D curvilinear BVH) and CRS.
    pub geo: Arc<ZarrGeo>,
    /// Asset spatial extent `[min_lon, min_lat, max_lon, max_lat]` in WGS84 degrees (`EPSG:4326`).
    pub wgs84_bounds: [f64; 4],
    /// Safety caps governing chunk counts and decompressed byte budgets for reads on this asset.
    pub caps: ZarrCaps,
}

impl<S: ByteStore> std::fmt::Debug for OpenedZarrAsset<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedZarrAsset")
            .field("store_url", &self.store_url)
            .field("revision", &self.revision)
            .field("store_prefix", &self.store_prefix)
            .field("group_path", &self.group_path)
            .field("variable", &self.variable)
            .field("dtype", &self.dtype)
            .field("wgs84_bounds", &self.wgs84_bounds)
            .field("caps", &self.caps)
            .finish_non_exhaustive()
    }
}

impl<S: ByteStore> OpenedZarrAsset<S> {
    /// Build summary [`DatasetInfo`] metadata for this opened Zarr variable.
    pub fn dataset_info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self.wgs84_bounds,
            minzoom: 0,
            maxzoom: 18,
            width: self.geo.width,
            height: self.geo.height,
            band_count: 1,
            sample_type: self.dtype,
            nodata: self.meta.effective_nodata(),
            band_descriptions: vec![self.variable.clone()],
            crs: Some(self.geo.crs.model.clone()),
        }
    }

    /// Borrow a [`SelectedVariable`] view over this asset's metadata and dimension layout.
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

/// Options for [`open_zarr_asset`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ZarrAssetOpenOpts<'a> {
    /// Optional data-variable name hint within the selected group.
    pub variable_hint: Option<&'a str>,
    /// Optional group path hint within the Zarr hierarchy.
    pub group_hint: Option<&'a str>,
    /// Non-spatial dimension selectors in `"dim=value"` syntax.
    pub sel: &'a [String],
    /// Optional 0-based index along the first unpinned non-spatial dimension.
    pub bidx_0based: Option<u64>,
    /// When `true`, decode CF-convention time coordinates so ISO-8601 strings can be used in `sel`.
    pub decode_times: bool,
    /// Optional candidate data-variable names (e.g. from STAC `cube:variables`) used to
    /// disambiguate when no explicit `variable_hint` is given.
    pub cube_vars_hint: Option<&'a [String]>,
    /// When `true`, resolve and pin all non-spatial dimensions at open time.
    pub require_pinned: bool,
}

/// Open a Zarr asset via [`ZarrCaches`] (caching hierarchy, virtual manifest, and `ZarrGeo` BVH).
pub async fn open_zarr_asset<S: ZarrByteStore>(
    store: &S,
    caches: &Arc<ZarrCaches>,
    href: &str,
    opts: &ZarrAssetOpenOpts<'_>,
) -> Result<Arc<OpenedZarrAsset<S>>, TilerError> {
    let ZarrAssetOpenOpts {
        variable_hint,
        group_hint,
        sel,
        bidx_0based,
        decode_times,
        cube_vars_hint,
        require_pinned,
    } = *opts;
    let (adapter, mut hierarchy, revision) = open_store_and_hierarchy_url(store, caches, href)
        .await
        .map_err(zarr_err_to_tiler_err)?;
    if hierarchy.is_unlistable()
        && let Some(var_name) = variable_hint.map(str::trim).filter(|s| !s.is_empty())
    {
        let mut probed = (*hierarchy).clone();
        if probed
            .probe_variable(&adapter, group_hint, var_name)
            .await
            .map_err(zarr_err_to_tiler_err)?
        {
            hierarchy = Arc::new(probed);
        }
    }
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
        .resolve_geo_cached(&super::cache::ZarrGeoResolveParams {
            url: Some(href),
            revision: &revision,
            store: &adapter,
            group: &group,
            group_path: group_hint,
            variable: &sel_var.name,
            meta: sel_var.meta,
        })
        .await
        .map_err(zarr_err_to_tiler_err)?;

    let pinned = if require_pinned {
        resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &adapter,
            hierarchy: &hierarchy,
            group: &group,
            var_name: &sel_var.name,
            rank: sel_var.meta.rank(),
            dims: &sel_var.dims,
            sel_params: sel,
            bidx_0based,
            decode_times,
        })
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
        revision,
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
        caps: ZarrCaps::from_env(),
    }))
}

/// Build summary metadata JSON for an [`OpenedZarrAsset`].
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
        "crs": z.geo.crs.info_label(),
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

/// Compute the recommended `(minzoom, maxzoom)` tile zoom range for `z` under tile matrix set `tms`.
pub fn zarr_zoom_range<S: ByteStore>(tms: &TmsDef, z: &OpenedZarrAsset<S>) -> (u8, u8) {
    zoom_range_for_zarr_geo(tms, &z.geo)
}

/// Return `true` if `z`'s spatial footprint intersects `dst_bounds` (`[min_x, min_y, max_x, max_y]`)
/// in `dst_crs`.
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
    nodata_override: Option<f64>,
    unscale: bool,
    native_preview: bool,
) -> Result<Vec<f32>, TilerError> {
    let n_px = (out_w as usize) * (out_h as usize);
    let use_native_swath = native_preview && matches!(z.geo.grid, ZarrGrid::Curvilinear2D(_));
    let Some(mut plan) = plan_zarr_rect_uv(&ZarrRectUvParams {
        geo: &z.geo,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        halo: 0,
        poly_mask,
        native_preview: use_native_swath,
        pad: 2,
    }) else {
        return Ok(vec![f32::NAN; n_px]);
    };
    plan.expand_window_for_resample(
        resample,
        out_w as usize,
        out_h as usize,
        z.geo.width,
        z.geo.height,
    );
    let (wx0, wy0, wx1, wy1) = plan.window_bounds();

    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    let wb = cogzilla_zarr::ChunkWindowRequest::new(
        &z.store_prefix,
        &z.meta,
        wx0,
        wy0,
        wx1,
        wy1,
    )
    .with_slices(&z.dims, &z.pinned)
    .with_concurrency(16)
    .with_caps(z.caps)
    .with_nodata_override(eff_nodata)
    .read_chunk_window(&z.store)
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = super::render_encode::window_blocks_as_band_source(&wb, &refs);
    if !unscale {
        src = src.without_scale_offset();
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
    nodata_override: Option<f64>,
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

    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    let wb = cogzilla_zarr::ChunkWindowRequest::new(
        &z.store_prefix,
        &z.meta,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
    )
    .with_slices(&z.dims, &z.pinned)
    .with_concurrency(1)
    .with_caps(z.caps)
    .with_nodata_override(eff_nodata)
    .read_chunk_window(&z.store)
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = super::render_encode::window_blocks_as_band_source(&wb, &refs);
    if !unscale {
        src = src.without_scale_offset();
    }

    let val = if z.meta.dtype.needs_f64()
        || (unscale && !z.meta.dtype.is_complex() && z.meta.scale_offset_f64().is_some())
    {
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

async fn read_asset_window<S: ZarrByteStore>(
    z: &OpenedZarrAsset<S>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    nodata_override: Option<f64>,
) -> Result<cogzilla_zarr::ZarrWindowBlocks, TilerError> {
    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    let wb = cogzilla_zarr::ChunkWindowRequest::new(&z.store_prefix, &z.meta, x0, y0, x1, y1)
        .with_slices(&z.dims, &z.pinned)
        .with_concurrency(16)
        .with_caps(z.caps)
        .with_nodata_override(eff_nodata)
        .read_chunk_window(&z.store)
        .await
        .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    Ok(wb)
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for an [`OpenedZarrAsset`].
pub async fn compute_zarr_asset_stats_json<S: ZarrByteStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    z: &OpenedZarrAsset<S>,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<Value, TilerError> {
    let ifd_w = z.meta.shape[z.dims.x_axis] as u32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as u32;
    let eff_nodata_f32 = effective_zarr_nodata(z.dtype, nodata_override);
    let downsample = max_size > 0 && (ifd_w > max_size || ifd_h > max_size);
    fn asset_band_source<'a>(
        wb: &'a cogzilla_zarr::ZarrWindowBlocks,
        refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
        unscale: bool,
    ) -> cogzilla_kernel::BandSource<'a> {
        let mut src = super::render_encode::window_blocks_as_band_source(wb, refs);
        if !unscale {
            src = src.without_scale_offset();
        }
        src
    }
    if z.dtype.needs_f64()
        || (unscale && !z.dtype.is_complex() && z.meta.scale_offset_f64().is_some())
    {
        let pixels = if downsample {
            let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
            let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
            let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
            let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
                dst_crs: &z.geo.crs.model,
                dst_bounds: z.geo.bounds,
                geo: &z.geo,
                out_w: ow,
                out_h: oh,
                halo: 0,
                poly_mask: None,
                resample: cogzilla_kernel::ResampleMode::Nearest,
            })
            .map_err(zarr_err_to_tiler_err)?
            else {
                let st = compute_f64_band_stats(&[], &z.variable, opts);
                return Ok(json!({ "b1": st }));
            };
            let wb = read_asset_window(z, built.wx0, built.wy0, built.wx1, built.wy1, nodata_override).await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale);
            built.coords.sample_plane_cpu_f64(
                &src,
                built.grid_w,
                built.grid_h,
                cogzilla_kernel::ResampleMode::Nearest,
            )
        } else {
            let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h, nodata_override).await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale);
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
    let plane: Vec<f32> = if downsample {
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
            eff_nodata_f32,
            unscale,
            true,
        )
        .await?
    } else {
        let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h, nodata_override).await?;
        let refs = wb.block_refs();
        let src = asset_band_source(&wb, &refs, unscale);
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
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<Value, TilerError> {
    let sel_var = z.selected_variable();
    let single = [("b1".to_string(), ZarrBandSelection::Single(z.pinned.clone()))];
    compute_zarr_mask_stats_bands_with_ctx(
        ZarrVarCtx::new(&z.store, &z.caches, &sel_var),
        &ZarrMaskStatsRequest {
            gpu_backend: gpu,
            stats,
            geo: &z.geo,
            mask,
            area_weighted,
            unscale,
            nodata: nodata_override,
            opts,
            empty_if_outside: false,
            temporal_gpu: gpu.and_then(GpuBackend::temporal_cube_gpu),
        },
        &z.caps,
        &single,
        None,
    )
    .await
    .map_err(zarr_err_to_tiler_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zarr_open_opts_defaults_and_pinned() {
        let def = ZarrOpenOpts::default();
        assert!(!def.decode_times);
        assert!(!def.require_pinned);
        assert!(def.sel.is_empty());
        assert!(def.bidx_0based.is_none());
        assert!(def.temporal_op.is_none());
        assert!(!def.default_multiscale);
        assert!(def.caps.is_none());

        let pinned = ZarrOpenOpts::default_pinned();
        assert!(pinned.decode_times);
        assert!(pinned.require_pinned);
        assert!(pinned.sel.is_empty());
    }

    #[test]
    fn temporal_raster_cube_dimension_accessors() {
        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 6, 5)
            .expect("geobox");
        let cube = TemporalRasterCube {
            geobox,
            time_dimension: "time".into(),
            times: vec![json!("2024-01-01"), json!("2024-01-02"), json!("2024-01-03")],
            channels: 1,
            data: RasterPlanes::F32(cogzilla_codec::AlignedF32Slab::filled(3 * 6 * 5, 0.0)),
            mask: RasterMask::AllValid,
            band_meta: vec![],
        };
        assert_eq!(cube.time_steps(), 3);
        assert_eq!(cube.width(), 6);
        assert_eq!(cube.height(), 5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod async_tests {
        use super::*;
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::ResampleMode;
        use cogzilla_zonal::StatCount;

        fn f32_le(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn f64_le(vals: &[f64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn insert_2d_multi_var_store(mem: &MemoryByteStore, base: &str) {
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
                    "temp/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["y", "x"],
                        "valid_min": 0.0,
                        "valid_max": 200.0
                    },
                    "scaled/.zarray": {
                        "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": null, "order": "C", "filters": null
                    },
                    "scaled/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["y", "x"],
                        "scale_factor": 0.5,
                        "add_offset": 100.0
                    }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_le(&[3.5, 2.5, 1.5, 0.5]));
            let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 10.0).collect();
            mem.insert(format!("{base}/temp/0.0"), f32_le(&grid));
            mem.insert(format!("{base}/scaled/0.0"), f32_le(&grid));
        }

        fn insert_3d_single_var_store(mem: &MemoryByteStore, base: &str) {
            let zmeta = json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "time/.zarray": {
                        "zarr_format": 2, "shape": [3], "chunks": [3],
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
                        "zarr_format": 2, "shape": [3, 4, 4], "chunks": [3, 4, 4],
                        "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                    },
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
                }
            });
            mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
            mem.insert(format!("{base}/time/0"), f64_le(&[0.0, 1.0, 2.0]));
            mem.insert(format!("{base}/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5]));
            mem.insert(format!("{base}/y/0"), f64_le(&[3.5, 2.5, 1.5, 0.5]));
            let mut vals = Vec::with_capacity(48);
            for t in 0..3 {
                for _ in 0..16 {
                    vals.push(100.0 * (t as f32 + 1.0));
                }
            }
            mem.insert(format!("{base}/temp/0.0.0"), f32_le(&vals));
        }

        #[tokio::test]
        async fn open_zarr_asset_variable_selection_pinning_and_metadata() {
            let mem = MemoryByteStore::new();
            insert_2d_multi_var_store(&mem, "mem://multi.zarr");
            insert_3d_single_var_store(&mem, "mem://cube3d.zarr");
            let caches = Arc::new(ZarrCaches::new());

            // Disambiguate multi-variable store via cube_vars_hint.
            let hints = vec!["temp".to_string(), "unrelated".to_string()];
            let asset = open_zarr_asset(
                &mem,
                &caches,
                "mem://multi.zarr",
                &ZarrAssetOpenOpts {
                    cube_vars_hint: Some(&hints),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open via cube_vars_hint");
            assert_eq!(asset.variable, "temp");
            assert!(format!("{asset:?}").contains("temp"));

            let ds_info = asset.dataset_info();
            assert_eq!((ds_info.width, ds_info.height, ds_info.band_count), (4, 4, 1));
            assert_eq!(ds_info.bounds_wgs84, [0.0, 0.0, 4.0, 4.0]);
            assert_eq!(ds_info.band_descriptions, vec!["temp"]);

            let sv = asset.selected_variable();
            assert_eq!(sv.name, "temp");
            assert_eq!(sv.valid_min, Some(0.0));
            assert_eq!(sv.valid_max, Some(200.0));

            let info_val = build_zarr_asset_info_value(&asset);
            assert_eq!(info_val["driver"], "Zarr");
            assert_eq!(info_val["variable"], "temp");
            assert_eq!(info_val["width"], 4);
            assert_eq!(info_val["height"], 4);
            assert_eq!(info_val["nodata_type"], "Nodata");
            assert_eq!(info_val["nodata_value"], "nan");
            assert_eq!(info_val["valid_min"], 0.0);
            assert_eq!(info_val["valid_max"], 200.0);

            // Auto-select single variable in 3D store and pin via sel + decode_times.
            let sel_time = vec!["time=2024-01-03".to_string()];
            let a3d = open_zarr_asset(
                &mem,
                &caches,
                "mem://cube3d.zarr",
                &ZarrAssetOpenOpts {
                    sel: &sel_time,
                    decode_times: true,
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open 3d pinned by sel");
            assert_eq!(a3d.pinned, vec![(0, 2)]);
            let pt = query_zarr_point_value(&a3d, 0.5, 3.5, 0.5, 3.5, true, None)
                .await
                .expect("point on t=2");
            assert_eq!(pt.values, vec![Some(300.0)]);

            // Pin via bidx_0based when sel is empty.
            let a3d_bidx = open_zarr_asset(
                &mem,
                &caches,
                "mem://cube3d.zarr",
                &ZarrAssetOpenOpts {
                    bidx_0based: Some(1),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open 3d pinned by bidx");
            assert_eq!(a3d_bidx.pinned, vec![(0, 1)]);

            // require_pinned: false leaves pinned empty.
            let a3d_unpinned = open_zarr_asset(
                &mem,
                &caches,
                "mem://cube3d.zarr",
                &ZarrAssetOpenOpts {
                    require_pinned: false,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open 3d unpinned");
            assert!(a3d_unpinned.pinned.is_empty());
        }

        #[tokio::test]
        async fn zoom_range_bbox_coverage_footprint_plane_and_point_queries() {
            let mem = MemoryByteStore::new();
            insert_2d_multi_var_store(&mem, "mem://multi.zarr");
            let caches = Arc::new(ZarrCaches::new());

            let temp = open_zarr_asset(
                &mem,
                &caches,
                "mem://multi.zarr",
                &ZarrAssetOpenOpts {
                    variable_hint: Some("temp"),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open temp");

            // Zoom range and bbox coverage.
            let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").expect("WebMercatorQuad");
            let (minz, maxz) = zarr_zoom_range(tms, &temp);
            assert!(minz <= maxz);
            assert!(zarr_asset_covers_bbox(&temp, &CrsModel::Geographic, [1.0, 1.0, 2.0, 2.0]));
            assert!(!zarr_asset_covers_bbox(&temp, &CrsModel::Geographic, [50.0, 50.0, 60.0, 60.0]));

            // Footprint checks inside and outside bounds.
            let fp_in = sample_zarr_footprint(&temp, [0.0, 0.0, 4.0, 4.0], &CrsModel::Geographic, 4, 4, None);
            assert_eq!(fp_in.len(), 16);
            assert!(fp_in.iter().all(|&v| v));

            let fp_out = sample_zarr_footprint(&temp, [50.0, 50.0, 54.0, 54.0], &CrsModel::Geographic, 2, 2, None);
            assert_eq!(fp_out, vec![false; 4]);

            // sample_zarr_plane in-bounds, out-of-bounds, and with nodata_override.
            let plane = sample_zarr_plane(
                &temp, [0.0, 0.0, 4.0, 4.0], &CrsModel::Geographic, 4, 4, None,
                ResampleMode::Nearest, None, true, false,
            )
            .await
            .expect("sample plane");
            assert!((plane[0] - 10.0).abs() < 1e-3);
            assert!((plane[15] - 160.0).abs() < 1e-3);

            let plane_oob = sample_zarr_plane(
                &temp, [50.0, 50.0, 54.0, 54.0], &CrsModel::Geographic, 2, 2, None,
                ResampleMode::Nearest, None, true, false,
            )
            .await
            .expect("sample oob");
            assert!(plane_oob.iter().all(|v| v.is_nan()));

            let plane_nd = sample_zarr_plane(
                &temp, [0.0, 0.0, 4.0, 4.0], &CrsModel::Geographic, 4, 4, None,
                ResampleMode::Nearest, Some(10.0), true, false,
            )
            .await
            .expect("sample nodata_override");
            assert!(plane_nd[0].is_nan());
            assert!((plane_nd[1] - 20.0).abs() < 1e-3);

            // Point query: valid, nodata_override -> None, out-of-bounds -> NotFound, invalid lon -> NotFound.
            let pt = query_zarr_point_value(&temp, 0.5, 3.5, 0.5, 3.5, true, None)
                .await
                .expect("point");
            assert_eq!(pt.coordinates, [0.5, 3.5]);
            assert_eq!(pt.band_names, vec!["b1"]);
            assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);

            let pt_nd = query_zarr_point_value(&temp, 0.5, 3.5, 0.5, 3.5, true, Some(10.0))
                .await
                .expect("point nodata");
            assert_eq!(pt_nd.values, vec![None]);

            assert!(matches!(
                query_zarr_point_value(&temp, 50.0, 50.0, 50.0, 50.0, true, None).await,
                Err(TilerError::NotFound(_))
            ));
            assert!(matches!(
                query_zarr_point_value(&temp, f64::NAN, 0.0, f64::NAN, 0.0, true, None).await,
                Err(TilerError::NotFound(_))
            ));

            // Scaled array: unscale=true applies 0.5*v + 100.0 (f64 path); unscale=false returns raw.
            let scaled = open_zarr_asset(
                &mem,
                &caches,
                "mem://multi.zarr",
                &ZarrAssetOpenOpts {
                    variable_hint: Some("scaled"),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open scaled");
            let info_scaled = build_zarr_asset_info_value(&scaled);
            assert_eq!(info_scaled["nodata_type"], "None");
            assert!(info_scaled["nodata_value"].is_null());

            let pt_unscaled = query_zarr_point_value(&scaled, 0.5, 3.5, 0.5, 3.5, true, None)
                .await
                .expect("scaled point");
            assert!((pt_unscaled.values[0].unwrap() - 105.0).abs() < 1e-6);

            let pt_raw = query_zarr_point_value(&scaled, 0.5, 3.5, 0.5, 3.5, false, None)
                .await
                .expect("raw point");
            assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-6);
        }

        #[tokio::test]
        async fn compute_zarr_asset_stats_full_downsampled_scaled_typed_and_polygon() {
            let mem = MemoryByteStore::new();
            insert_2d_multi_var_store(&mem, "mem://stats.zarr");
            let caches = Arc::new(ZarrCaches::new());

            let temp = open_zarr_asset(
                &mem,
                &caches,
                "mem://stats.zarr",
                &ZarrAssetOpenOpts {
                    variable_hint: Some("temp"),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open temp");

            // Full-res f32 stats.
            let st_full = compute_zarr_asset_stats_json(
                None, None, &temp, 0, true, None, &StatsOptions::default(),
            )
            .await
            .expect("full stats");
            assert!((st_full["b1"]["mean"].as_f64().unwrap() - 85.0).abs() < 1e-3);
            assert_eq!(st_full["b1"]["valid_pixels"], 16);

            // Downsampled f32 stats (max_size = 2 on 4x4 grid).
            let st_ds = compute_zarr_asset_stats_json(
                None, None, &temp, 2, true, None, &StatsOptions::default(),
            )
            .await
            .expect("downsampled stats");
            assert_eq!(st_ds["b1"]["valid_pixels"], 4);

            // Typed DatasetStatistics.
            let typed = compute_zarr_asset_stats_typed(
                None, None, &temp, &DatasetStatsOpts::default(),
            )
            .await
            .expect("typed stats");
            let b1 = typed.bands.get("b1").expect("b1");
            assert!(matches!(b1.valid_pixels, StatCount::Int(16)));
            assert!((b1.mean.unwrap() - 85.0).abs() < 1e-3);

            // Scaled array exercises the f64 path (both full-res and downsampled).
            let scaled = open_zarr_asset(
                &mem,
                &caches,
                "mem://stats.zarr",
                &ZarrAssetOpenOpts {
                    variable_hint: Some("scaled"),
                    require_pinned: true,
                    ..ZarrAssetOpenOpts::default()
                },
            )
            .await
            .expect("open scaled");
            let st_scaled = compute_zarr_asset_stats_json(
                None, None, &scaled, 0, true, None, &StatsOptions::default(),
            )
            .await
            .expect("scaled full stats");
            // 0.5 * 85.0 + 100.0 = 142.5
            assert!((st_scaled["b1"]["mean"].as_f64().unwrap() - 142.5).abs() < 1e-6);

            let st_scaled_ds = compute_zarr_asset_stats_json(
                None, None, &scaled, 2, true, None, &StatsOptions::default(),
            )
            .await
            .expect("scaled downsampled stats");
            assert_eq!(st_scaled_ds["b1"]["valid_pixels"], 4);

            // Polygon zonal stats over bottom-left quadrant [0, 0, 2, 2]:
            // rows 2,3 and cols 0,1 -> indices 8,9,12,13 -> values 90, 100, 130, 140 -> mean 115.0.
            let poly = json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
            });
            let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).expect("mask");
            let zstats = compute_zarr_polygon_stats(
                None, None, &temp, &mask, false, true, None, &StatsOptions::default(),
            )
            .await
            .expect("polygon stats");
            assert!((zstats["b1"]["mean"].as_f64().unwrap() - 115.0).abs() < 1e-3);
        }
    }
}
