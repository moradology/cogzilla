//! Opened Zarr asset representation, plane/footprint sampling, point query, and stats.

use std::collections::BTreeMap;
use std::sync::Arc;

use cogzilla_io::ByteStore;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::SampleType;
use cogzilla_tms::{GeoBox, TmsDef};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, IcechunkRef, SelectedVariable, ZarrCaps, ZarrGeo, ZarrGrid,
    read_chunk_window_with_slices_and_caps, select_variable,
};
use cogzilla_zonal::{
    BandHistogram, BandStats, PolygonMask, StatCount, StatScalar, StatsOptions,
    compute_f64_band_stats,
};
use serde_json::{Value, json};

use crate::band_stats::compute_f32_band_stats_with_gpu;
use crate::buffer::{BandMeta, RasterMask, RasterPlanes};
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::{DatasetInfo, DatasetStatistics, DatasetStatsOpts, PointResult};

use super::cache::ZarrCaches;
use super::grid::plan_zarr_rect_uv;
use super::grid_coords::build_zarr_rect_coords;
use super::grid_plan::{
    sample_zarr_footprint_grid, wgs84_bounds_for_geo, zarr_geo_covers_bbox,
    zoom_range_for_zarr_geo,
};
use super::render::{effective_zarr_nodata, resolve_non_spatial_slices_parts};
use super::store_adapter::{ByteStoreZarrAdapter, ZarrByteStore, zarr_err_to_tiler_err};
use super::store_open::open_store_and_hierarchy_url;
use super::zonal::compute_zarr_mask_stats_for_asset;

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

/// Opened Zarr variable handle reusable across `/zarr/*` and `/stac/*` format-polymorphic assets.
///
/// Always routes [`ZarrGeo`] resolution through [`ZarrCaches::resolve_geo_cached`] so 1D
/// rectilinear tables and 2D curvilinear BVHs are built once per store validator.
#[derive(Clone)]
pub struct OpenedZarrAsset<S: ByteStore> {
    /// Underlying Zarr store adapter backed by `S`.
    pub store: ByteStoreZarrAdapter<S>,
    /// Shared Zarr hierarchy, chunk, and coordinate-grid caches.
    pub caches: Arc<ZarrCaches>,
    /// Original store URL or URI passed at open time.
    pub store_url: String,
    /// Cache validator key (e.g. Icechunk snapshot ID or store ETag/version) for cache invalidation.
    pub validator: String,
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
            .field("validator", &self.validator)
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
            nodata: self.meta.fill_value,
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
        caps: ZarrCaps::from_env(),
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
        &z.caps,
    )
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = super::render_encode::window_blocks_as_band_source(&wb, &refs);
    if !unscale {
        src = src.without_scale_offset();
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
        &z.caps,
    )
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = super::render_encode::window_blocks_as_band_source(&wb, &refs);
    if !unscale {
        src = src.without_scale_offset();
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

pub(super) fn json_to_band_stats(v: &Value) -> BandStats {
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

#[allow(clippy::too_many_arguments)]
async fn read_asset_window<S: ZarrByteStore>(
    z: &OpenedZarrAsset<S>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> Result<cogzilla_zarr::ZarrWindowBlocks, TilerError> {
    let wb = read_chunk_window_with_slices_and_caps(
        &z.store,
        &z.store_prefix,
        &z.meta,
        &z.dims,
        &z.pinned,
        x0,
        y0,
        x1,
        y1,
        16,
        &z.caps,
    )
    .await
    .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    Ok(wb)
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for an [`OpenedZarrAsset`].
#[allow(clippy::too_many_arguments)]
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
    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override).map(|v| v as f32);
    let downsample = max_size > 0 && (ifd_w > max_size || ifd_h > max_size);
    fn asset_band_source<'a>(
        wb: &'a cogzilla_zarr::ZarrWindowBlocks,
        refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
        unscale: bool,
        eff_nodata: Option<f32>,
    ) -> cogzilla_kernel::BandSource<'a> {
        let mut src = super::render_encode::window_blocks_as_band_source(wb, refs);
        if !unscale {
            src = src.without_scale_offset();
        }
        if let Some(nd) = eff_nodata {
            src = src.with_nodata_override(Some(nd));
        }
        src
    }
    if z.dtype.needs_f64() {
        let pixels = if downsample {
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
            let wb = read_asset_window(z, built.wx0, built.wy0, built.wx1, built.wy1).await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale, eff_nodata);
            built.coords.sample_plane_cpu_f64(
                &src,
                built.grid_w,
                built.grid_h,
                cogzilla_kernel::ResampleMode::Nearest,
            )
        } else {
            let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h).await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale, eff_nodata);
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
            eff_nodata,
            unscale,
            true,
        )
        .await?
    } else {
        let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h).await?;
        let refs = wb.block_refs();
        let src = asset_band_source(&wb, &refs, unscale, eff_nodata);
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
        opts.nodata_override.map(f64::from),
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
