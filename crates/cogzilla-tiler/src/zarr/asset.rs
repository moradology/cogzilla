//! Opened Zarr asset representation, plane/footprint sampling, point query, and stats.

use std::sync::Arc;

use crate::PolygonMask;
use cogzilla_io::ByteStore;
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::SampleType;
use cogzilla_tms::{GeoBox, TmsDef};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, IcechunkRef, SelectedVariable, ZarrCaps, ZarrGeo, ZarrGrid,
};
#[cfg(feature = "zonal")]
use cogzilla_zonal::{StatsOptions, compute_f64_band_stats};
use serde_json::{Value, json};

#[cfg(feature = "zonal")]
use crate::band_stats::compute_f32_band_stats_with_gpu;
use crate::buffer::{BandMeta, RasterMask, RasterPlanes};
#[cfg(feature = "zonal")]
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
#[cfg(feature = "zonal")]
use crate::gpu::GpuBackend;
use crate::plan::{DatasetInfo, PointResult};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};
#[cfg(feature = "zonal")]
use crate::reader::json_to_dataset_stats;

use super::cache::{ZarrCaches, ZarrSourceRevision};
use super::ctx::ZarrVarCtx;
use super::grid_coords::ZarrRectCoordsParams;
#[cfg(feature = "zonal")]
use super::grid_coords::build_zarr_rect_coords;
use super::grid_plan::{sample_zarr_footprint_grid, zarr_geo_covers_bbox, zoom_range_for_zarr_geo};
use super::reader::{ZarrAssetParams, resolve_opened_asset};
#[cfg(feature = "zonal")]
use super::render::ZarrBandSelection;
use super::render::effective_zarr_nodata;
#[cfg(feature = "zonal")]
use super::render_encode::sample_window;
use super::store_adapter::{ByteStoreZarrAdapter, zarr_err_to_tiler_err};
use super::store_open::open_store_and_hierarchy_url;
#[cfg(feature = "zonal")]
use super::tile::{exact_int64_slices, exact_int64_stats, read_exact_int64_band};
#[cfg(feature = "zonal")]
use super::zonal::{ZarrMaskStatsRequest, compute_zarr_mask_stats_bands_with_ctx};

/// Options controlling [`crate::TilerContext::open_zarr`] and [`crate::ZarrReader::open`].
#[derive(Debug, Clone)]
pub struct ZarrOpenOpts {
    /// Icechunk branch, tag, or snapshot reference to open (default: [`IcechunkRef::Default`]).
    pub icechunk_ref: IcechunkRef,
    /// Non-spatial dimension selectors in `"dim=value"` or `"dim=start..end"` range syntax
    /// (default: empty).
    pub sel: Vec<String>,
    /// Pre-resolved `(dimension_name, 0-based index)` pins applied directly without coordinate
    /// string round-trips (default: empty). Cannot overlap with `sel` on the same dimension.
    pub pinned_indices: Vec<(String, u64)>,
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
            pinned_indices: Vec::new(),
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
            // Zarr reads require north-up targets. Reverse descending X or
            // ascending Y at the outer edge, leaving source indexing to the sampler.
            native_affine: self.geo.regular_affine().copied().map(|mut a| {
                if a.a < 0.0 {
                    a.c += a.a * f64::from(self.geo.width);
                    a.a = -a.a;
                }
                if a.e > 0.0 {
                    a.f += a.e * f64::from(self.geo.height);
                    a.e = -a.e;
                }
                a
            }),
        }
    }

    /// Return `true` when sampling this asset requires `f64` precision (native 64-bit / int32
    /// dtypes, or non-complex arrays with `scale_factor`/`add_offset` when `unscale` is active).
    pub(super) fn needs_f64_sampling(&self, unscale: bool) -> bool {
        self.dtype.needs_f64()
            || (unscale && !self.dtype.is_complex() && self.meta.scale_offset_f64().is_some())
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

/// An explicit variable wins, then a sole data variable, then a unique cube hint.
pub(super) fn effective_variable(
    group: &cogzilla_zarr::GroupView<'_>,
    variable: Option<&str>,
    hints: Option<&[String]>,
) -> Option<String> {
    if let Some(name) = variable {
        return Some(name.to_owned());
    }
    let mut vars = group.data_variables();
    if vars.len() == 1 {
        return vars.pop();
    }
    let mut matching = hints?.iter().filter(|v| vars.contains(v));
    let first = matching.next()?;
    matching.next().is_none().then(|| first.clone())
}

/// Open a Zarr asset via [`ZarrCaches`] (caching hierarchy, virtual manifest, and `ZarrGeo` BVH).
pub async fn open_zarr_asset<S: ByteStore>(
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
    let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(store, caches, href)
        .await
        .map_err(zarr_err_to_tiler_err)?;
    // Without `require_pinned`, `sel` and `bidx_0based` are ignored and nothing is pinned.
    let (asset, _, _) = resolve_opened_asset(ZarrAssetParams {
        adapter,
        hierarchy,
        revision,
        caches,
        uri: href,
        variable: variable_hint,
        group: group_hint,
        sel: if require_pinned { sel } else { &[] },
        cube_vars_hint,
        opts: &ZarrOpenOpts {
            bidx_0based: bidx_0based.filter(|_| require_pinned),
            decode_times,
            require_pinned,
            ..ZarrOpenOpts::default()
        },
    })
    .await
    .map_err(zarr_err_to_tiler_err)?;
    Ok(asset)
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
pub async fn sample_zarr_plane<S: ByteStore>(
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
    let Some(built) = super::grid_coords::build_rect_coords(
        &ZarrRectCoordsParams {
            geo: &z.geo,
            dst_crs,
            dst_bounds,
            out_w,
            out_h,
            halo: 0,
            poly_mask,
            resample,
        },
        use_native_swath,
    )
    .map_err(zarr_err_to_tiler_err)?
    else {
        return Ok(vec![f32::NAN; n_px]);
    };
    let variable = z.selected_variable();
    let ctx = ZarrVarCtx::new(&z.store, &z.caches, &variable);
    let selection = super::selection::ZarrBandSelection::Single(z.pinned.clone());
    let wb = ctx
        .read_grid(&selection, &built, &z.caps, nodata_override, unscale, None)
        .await
        .map_err(zarr_err_to_tiler_err)?;
    let refs = wb.block_refs();
    let src = wb.source(&refs);

    Ok(built.sample_plane_cpu(&src, resample, None))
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
pub async fn query_zarr_point_value<S: ByteStore>(
    z: &OpenedZarrAsset<S>,
    lon: f64,
    lat: f64,
    orig_x: f64,
    orig_y: f64,
    unscale: bool,
    nodata_override: Option<f64>,
) -> Result<PointResult, TilerError> {
    let norm_lon = normalize_geographic_lon(lon)
        .ok_or_else(|| TilerError::OutOfBounds(format!("longitude {lon} out of range")))?;
    let ifd_w = z.meta.shape[z.dims.x_axis] as i64;
    let ifd_h = z.meta.shape[z.dims.y_axis] as i64;
    let Some((col_f, row_f)) = z.geo.lonlat_to_pixel(norm_lon, lat) else {
        return Err(TilerError::OutOfBounds(format!(
            "point ({orig_x}, {orig_y}) outside Zarr dataset bounds"
        )));
    };
    let (Some(col), Some(row)) = (
        crate::point_batch::nearest_point_cell(col_f, ifd_w),
        crate::point_batch::nearest_point_cell(row_f, ifd_h),
    ) else {
        return Err(TilerError::OutOfBounds(format!(
            "point ({orig_x}, {orig_y}) outside Zarr dataset bounds"
        )));
    };
    let (col, row) = (col as i32, row as i32);

    if !unscale && matches!(z.dtype, SampleType::Int64 | SampleType::Uint64) {
        let variable = z.selected_variable();
        let n = ZarrVarCtx::new(&z.store, &z.caches, &variable)
            .read_integer_point(&z.pinned, col, row, &z.caps, nodata_override)
            .await
            .map_err(zarr_err_to_tiler_err)?;
        return Ok(PointResult {
            coordinates: [orig_x, orig_y],
            values: vec![n.as_ref().and_then(serde_json::Number::as_f64)],
            exact_values: vec![n],
            band_names: vec!["b1".into()],
        });
    }

    let wb = read_asset_window(
        z,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
        1,
        nodata_override,
    )
    .await?;
    let refs = wb.block_refs();
    let src = asset_band_source(&wb, &refs, unscale);

    let val = if z.needs_f64_sampling(unscale) {
        let v = src.sample_f64_checked(col, row);
        v.is_finite().then_some(v)
    } else {
        let v = src.sample_checked(col, row);
        v.is_finite().then_some(f64::from(v))
    };

    Ok(PointResult {
        exact_values: vec![],
        coordinates: [orig_x, orig_y],
        values: vec![val],
        band_names: vec!["b1".into()],
    })
}

async fn read_asset_window<S: ByteStore>(
    z: &OpenedZarrAsset<S>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    concurrency: usize,
    nodata_override: Option<f64>,
) -> Result<cogzilla_zarr::ZarrWindowBlocks, TilerError> {
    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    let wb = cogzilla_zarr::ChunkWindowRequest::new(&z.store_prefix, &z.meta, x0, y0, x1, y1)
        .with_slices(&z.dims, &z.pinned)
        .with_concurrency(concurrency)
        .with_caps(z.caps)
        .with_nodata_override(eff_nodata)
        .read_chunk_window_with_probe(&z.store, &crate::work::current_cancel_probe())
        .await
        .map_err(zarr_err_to_tiler_err)?;
    z.caches.record_window_metrics(&wb);
    Ok(wb)
}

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

/// Compute single-asset statistics JSON `{ "b1": ... }` for an [`OpenedZarrAsset`].
#[cfg(feature = "zonal")]
pub async fn compute_zarr_asset_stats_json<S: ByteStore>(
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
    let downsample_dims = crate::MaxSize::from_raw(max_size)
        .as_limit()
        .filter(|n| ifd_w.max(ifd_h) > n.get())
        .map(|n| {
            let max_size = n.get();
            let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
            let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
            let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
            (ow, oh)
        });
    let _ = stats;
    let grid = downsample_dims
        .map(|(w, h)| GeoBox::from_bbox(z.geo.bounds, z.geo.crs.model.clone(), w, h))
        .transpose()?;
    compute_zarr_grid_stats(gpu, z, grid.as_ref(), unscale, nodata_override, opts).await
}

#[cfg(feature = "zonal")]
pub(crate) async fn compute_zarr_grid_stats<S: ByteStore>(
    gpu: Option<&GpuBackend>,
    z: &OpenedZarrAsset<S>,
    grid: Option<&GeoBox>,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<Value, TilerError> {
    let ifd_w = z.meta.shape[z.dims.x_axis] as u32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as u32;
    let selection = ZarrBandSelection::Single(z.pinned.clone());
    if let Some(pinned) = exact_int64_slices(&z.meta, unscale, &selection) {
        let sel_var = z.selected_variable();
        let ctx = ZarrVarCtx::new(&z.store, &z.caches, &sel_var);
        let (data, size) = if let Some(grid) = grid {
            let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
                dst_crs: &grid.crs,
                dst_bounds: grid.bounds(),
                geo: &z.geo,
                out_w: grid.width,
                out_h: grid.height,
                halo: 0,
                poly_mask: None,
                resample: cogzilla_kernel::ResampleMode::Nearest,
            })
            .map_err(zarr_err_to_tiler_err)?
            else {
                let st = compute_f64_band_stats(&[], &z.variable, opts);
                return Ok(json!({ "b1": st }));
            };
            let rect = (built.wx0, built.wy0, built.wx1, built.wy1);
            let size = (built.grid_w, built.grid_h);
            let data = read_exact_int64_band(
                ctx,
                pinned,
                &built.coords,
                rect,
                size,
                &z.caps,
                nodata_override.map(cogzilla_raster::ScalarValue::F64),
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            (data, size)
        } else {
            let axis = |len: u32| {
                (0..len)
                    .map(|i| super::grid::compact_center(f64::from(i) + 0.5))
                    .collect()
            };
            let coords = super::ZarrRectCoords::Separable {
                u_cols: axis(ifd_w),
                v_rows: axis(ifd_h),
            };
            let size = (ifd_w as usize, ifd_h as usize);
            let data = read_exact_int64_band(
                ctx,
                pinned,
                &coords,
                (0, 0, ifd_w, ifd_h),
                size,
                &z.caps,
                nodata_override.map(cogzilla_raster::ScalarValue::F64),
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            (data, size)
        };
        let st = exact_int64_stats(z.dtype, &data, size, &z.variable, opts)
            .map_err(zarr_err_to_tiler_err)?;
        return Ok(json!({ "b1": st }));
    }
    if z.needs_f64_sampling(unscale) {
        let pixels = if let Some(grid) = grid {
            let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
                dst_crs: &grid.crs,
                dst_bounds: grid.bounds(),
                geo: &z.geo,
                out_w: grid.width,
                out_h: grid.height,
                halo: 0,
                poly_mask: None,
                resample: cogzilla_kernel::ResampleMode::Nearest,
            })
            .map_err(zarr_err_to_tiler_err)?
            else {
                let st = compute_f64_band_stats(&[], &z.variable, opts);
                return Ok(json!({ "b1": st }));
            };
            let wb = read_asset_window(
                z,
                built.wx0,
                built.wy0,
                built.wx1,
                built.wy1,
                16,
                nodata_override,
            )
            .await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale);
            built.coords.sample_plane_cpu_f64(
                &src,
                built.grid_w,
                built.grid_h,
                cogzilla_kernel::ResampleMode::Nearest,
            )
        } else {
            let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h, 16, nodata_override).await?;
            let refs = wb.block_refs();
            let src = asset_band_source(&wb, &refs, unscale);
            sample_window((0, 0), (ifd_w as usize, ifd_h as usize), |c, r| {
                src.sample_f64_checked(c, r)
            })
        };
        let st = compute_f64_band_stats(&pixels, &z.variable, opts);
        return Ok(json!({ "b1": st }));
    }
    let plane: Vec<f32> = if let Some(grid) = grid {
        sample_zarr_plane(
            z,
            grid.bounds(),
            &grid.crs,
            grid.width,
            grid.height,
            None,
            cogzilla_kernel::ResampleMode::Nearest,
            effective_zarr_nodata(z.dtype, nodata_override),
            unscale,
            true,
        )
        .await?
    } else {
        let wb = read_asset_window(z, 0, 0, ifd_w, ifd_h, 16, nodata_override).await?;
        let refs = wb.block_refs();
        let src = asset_band_source(&wb, &refs, unscale);
        sample_window((0, 0), (ifd_w as usize, ifd_h as usize), |c, r| {
            src.sample_checked(c, r)
        })
    };
    let st = compute_f32_band_stats_with_gpu(gpu, &plane, &z.variable, opts);
    Ok(json!({ "b1": st }))
}

/// Compute typed [`DatasetStatistics`] for an [`OpenedZarrAsset`].
#[cfg(feature = "zonal")]
pub async fn compute_zarr_asset_stats_typed<S: ByteStore>(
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
    Ok(json_to_dataset_stats(&val))
}

/// Exact analytical coverage-weighted zonal statistics JSON for an [`OpenedZarrAsset`].
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "zonal")]
pub async fn compute_zarr_polygon_stats<S: ByteStore>(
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
    let single = [(
        "b1".to_string(),
        ZarrBandSelection::Single(z.pinned.clone()),
    )];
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
mod tests;
