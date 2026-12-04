//! [`ZarrReader<S>`] implementing [`DatasetReader`] over any [`ZarrByteStore`].

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{ByteStore, MaybeSend};
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::ComplexMode;
use cogzilla_tms::GeoBox;
use cogzilla_zarr::{GroupView, ZarrCaps, ZarrError, ZarrHierarchy, select_variable};
use cogzilla_zonal::{PolygonMask, StatsOptions};
use serde_json::Value;

use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::engine_stats::EngineStats;
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::gpu::GpuBackend;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::reader::{DatasetReader, json_to_band_stats};

use super::asset::{OpenedZarrAsset, ZarrOpenOpts, compute_zarr_asset_stats_typed};
use super::cache::{ZarrCaches, ZarrGeoResolveParams};
use super::grid_coords::{CorePlane, PaddedPlane, ZarrRectCoordsParams, build_zarr_rect_coords};
use super::grid_plan::{wgs84_bounds_for_geo, zoom_range_for_zarr_geo};
use super::metadata::{
    ZarrMultiscaleTileParams, resolve_default_multiscale_target,
    resolve_multiscale_target_for_tile,
};
#[cfg(not(target_arch = "wasm32"))]
use super::ops::eval_scalar_plane_expr_f64;
use super::render::{
    ZarrAlg, ZarrBandSelection, ZarrCoordsRenderParams, ZarrRectScalarParams, ZarrRenderOpts,
    ZarrRenderSpec, ZarrSelectionParams, ZarrWindowReadParams, configure_band_source,
    read_zarr_window, resolve_zarr_selection,
};
use super::store_adapter::{ByteStoreZarrAdapter, ZarrByteStore, zarr_err_to_tiler_err};
use super::store_open::open_store_and_hierarchy_with_ref;
use super::tile::{
    ZarrPointQueryParams, ZarrTileRenderParams, ZarrWholeStatsParams,
    compute_zarr_whole_stats_bands_json, compute_zarr_whole_stats_json,
    query_zarr_point_bands_result, query_zarr_point_result,
};
use super::zonal::{
    ZarrMaskStatsParams, compute_zarr_mask_stats, compute_zarr_mask_stats_bands,
};

fn finite_alpha_mask<T: Copy>(vals: &[T], is_finite: impl Fn(T) -> bool) -> RasterMask {
    let alpha: Vec<u8> = vals
        .iter()
        .map(|&v| if is_finite(v) { 255 } else { 0 })
        .collect();
    if alpha.iter().all(|&a| a == 255) {
        RasterMask::AllValid
    } else {
        RasterMask::AlphaU8(alpha)
    }
}


/// High-level Zarr dataset reader implementing [`DatasetReader`],
/// multidimensional Zarr reads, and chunk-amortized [`Self::timeseries_at_points`] /
/// [`Self::timeseries_over_zones`] APIs.
#[derive(Clone)]
pub struct ZarrReader<S: ByteStore> {
    pub asset: Arc<OpenedZarrAsset<S>>,
    pub hierarchy: Arc<ZarrHierarchy>,
    pub selection: ZarrBandSelection,
    pub gpu: Option<Arc<GpuBackend>>,
    pub stats: Option<Arc<EngineStats>>,
}

impl<S: ByteStore> std::fmt::Debug for ZarrReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrReader")
            .field("asset", &self.asset)
            .field("selection", &self.selection)
            .field("has_gpu", &self.gpu.is_some())
            .finish_non_exhaustive()
    }
}

struct ZarrReaderInitParams<'a, S: ZarrByteStore> {
    adapter: ByteStoreZarrAdapter<S>,
    hierarchy: Arc<ZarrHierarchy>,
    validator: String,
    caches: &'a Arc<ZarrCaches>,
    gpu: Option<Arc<GpuBackend>>,
    stats: Option<Arc<EngineStats>>,
    uri: &'a str,
    variable: Option<&'a str>,
    group: Option<&'a str>,
    opts: &'a ZarrOpenOpts,
}

impl<S: ZarrByteStore> ZarrReader<S> {
    async fn from_store_and_hierarchy(
        params: ZarrReaderInitParams<'_, S>,
    ) -> Result<Arc<Self>, ZarrError> {
        let ZarrReaderInitParams {
            adapter,
            mut hierarchy,
            validator,
            caches,
            gpu,
            stats,
            uri,
            variable,
            group,
            opts,
        } = params;
        if hierarchy.is_unlistable()
            && let Some(var_name) = variable.map(str::trim).filter(|s| !s.is_empty())
        {
            let mut probed = (*hierarchy).clone();
            if probed.probe_variable(&adapter, group, var_name).await? {
                hierarchy = Arc::new(probed);
            }
        }
        let grp = hierarchy.group(group)?;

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

        let sel_var = select_variable(&hierarchy, group, effective_var.as_deref())?;
        let geo = caches
            .resolve_geo_cached(&ZarrGeoResolveParams {
                url: Some(uri),
                validator: &validator,
                store: &adapter,
                group: &grp,
                group_path: group,
                variable: &sel_var.name,
                meta: sel_var.meta,
            })
            .await?;

        let selection = if opts.temporal_op.is_some()
            || opts.require_pinned
            || !opts.sel.is_empty()
            || opts.bidx_0based.is_some()
        {
            resolve_zarr_selection(&ZarrSelectionParams {
                store: &adapter,
                hierarchy: &hierarchy,
                group: &grp,
                sel_var: &sel_var,
                sel_params: &opts.sel,
                bidx_0based: opts.bidx_0based,
                decode_times: opts.decode_times,
                temporal_op: opts.temporal_op.as_deref(),
                trend_unit: opts.trend_unit.as_deref(),
                threshold_explicit: opts.threshold_explicit,
            })
            .await?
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
        let caps = opts.caps.unwrap_or_else(ZarrCaps::from_env);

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
            caps,
        });

        Ok(Arc::new(Self {
            asset,
            hierarchy,
            selection,
            gpu,
            stats,
        }))
    }

    /// Open a [`ZarrReader<S>`] preserving exact [`ZarrError`] variants.
    /// Respects `opts.default_multiscale` when resolving the active group.
    #[allow(clippy::too_many_arguments)]
    pub async fn open_zarr(
        store: &S,
        caches: &Arc<ZarrCaches>,
        gpu: Option<Arc<GpuBackend>>,
        stats: Option<Arc<EngineStats>>,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, ZarrError> {
        let (adapter, hierarchy, validator) =
            open_store_and_hierarchy_with_ref(store, caches, uri, &opts.icechunk_ref).await?;
        let (eff_group, eff_variable) = if opts.default_multiscale {
            resolve_default_multiscale_target(&hierarchy, group, variable)
        } else {
            (group.map(str::to_string), variable.map(str::to_string))
        };
        Self::from_store_and_hierarchy(ZarrReaderInitParams {
            adapter,
            hierarchy,
            validator,
            caches,
            gpu,
            stats,
            uri,
            variable: eff_variable.as_deref(),
            group: eff_group.as_deref(),
            opts,
        })
        .await
    }

    /// Open a [`ZarrReader<S>`] selecting the optimal multiscale overview group for a tile's
    /// target CRS, bounds, and output pixel dimension, preserving exact [`ZarrError`] variants.
    #[allow(clippy::too_many_arguments)]
    pub async fn open_zarr_for_tile(
        store: &S,
        caches: &Arc<ZarrCaches>,
        gpu: Option<Arc<GpuBackend>>,
        stats: Option<Arc<EngineStats>>,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        dst_crs: &CrsModel,
        tile_bounds: [f64; 4],
        out_dim: u32,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, ZarrError> {
        let (adapter, hierarchy, validator) =
            open_store_and_hierarchy_with_ref(store, caches, uri, &opts.icechunk_ref).await?;
        let (eff_group, eff_variable) =
            resolve_multiscale_target_for_tile(&ZarrMultiscaleTileParams {
                caches,
                url: (!uri.is_empty()).then_some(uri),
                validator: &validator,
                store: &adapter,
                hierarchy: &hierarchy,
                explicit_group: group,
                variable,
                dst_crs,
                tile_bounds,
                out_dim,
            })
            .await;
        Self::from_store_and_hierarchy(ZarrReaderInitParams {
            adapter,
            hierarchy,
            validator,
            caches,
            gpu,
            stats,
            uri,
            variable: eff_variable.as_deref(),
            group: eff_group.as_deref(),
            opts,
        })
        .await
    }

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
        Self::open_zarr(store, caches, gpu, stats, uri, variable, group, opts)
            .await
            .map_err(zarr_err_to_tiler_err)
    }

    /// Active group view in the opened Zarr hierarchy.
    pub fn group(&self) -> Result<GroupView<'_>, ZarrError> {
        self.hierarchy.group(self.asset.group_path.as_deref())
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

    pub(super) fn band_meta(&self) -> BandMeta {
        let (scale, offset) = self.asset.meta.scale_offset_f64().unwrap_or((1.0, 0.0));
        BandMeta {
            name: self.asset.variable.clone(),
            source_sample_type: self.asset.dtype,
            nodata: self.asset.meta.effective_nodata(),
            scale,
            offset,
            description: Some(self.asset.variable.clone()),
            wavelength: None,
            colorinterp: None,
        }
    }

    fn dataset_info(&self) -> DatasetInfo {
        let (minzoom, maxzoom) = cogzilla_tms::lookup_tms("WebMercatorQuad")
            .map(|tms| zoom_range_for_zarr_geo(tms, &self.asset.geo))
            .unwrap_or((0, 24));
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
            crs: Some(self.asset.geo.crs.model.clone()),
        }
    }

    async fn read_impl(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        match &opts.bands {
            BandSelection::ExprMulti(_) => {
                return Err(TilerError::NotImplemented(
                    "ZarrReader::read does not support BandSelection::ExprMulti".into(),
                ));
            }
            BandSelection::ComplexCoherence { .. } => {
                return Err(TilerError::NotImplemented(
                    "ZarrReader::read does not support BandSelection::ComplexCoherence".into(),
                ));
            }
            BandSelection::Pansharpen { .. } => {
                return Err(TilerError::NotImplemented(
                    "ZarrReader::read does not support BandSelection::Pansharpen".into(),
                ));
            }
            BandSelection::Speckle { post: Some(_), .. } => {
                return Err(TilerError::NotImplemented(
                    "ZarrReader::read does not support post-speckle spectral presets".into(),
                ));
            }
            BandSelection::All
            | BandSelection::Indices(_)
            | BandSelection::Expr(_)
            | BandSelection::Complex { .. }
            | BandSelection::Speckle { post: None, .. } => {}
        }

        let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        let north_up = grid.require_north_up("ZarrReader::read")?;
        let out_w = grid.width();
        let out_h = grid.height();
        let halo = opts.bands.halo_pixels();
        let pre_layout = crate::zarr::grid_coords::WindowLayout::new(
            out_w as usize,
            out_h as usize,
            halo,
        )
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        let n_px = pre_layout.core_len();
        let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
            dst_crs: &geobox.crs,
            dst_bounds: north_up.bbox(),
            geo: &self.asset.geo,
            out_w,
            out_h,
            halo,
            poly_mask: None,
            resample: opts.resample,
        })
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
        let wb = read_zarr_window(&ZarrWindowReadParams {
            store: &self.asset.store,
            caches: &self.asset.caches,
            sel_var: &sel_var,
            selection: &self.selection,
            x0: built.wx0,
            y0: built.wy0,
            x1: built.wx1,
            y1: built.wy1,
            max_concurrency: 16,
            caps: &self.asset.caps,
            nodata: opts.nodata_override,
            unscale: opts.unscale,
            gpu: self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
        })
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let refs = wb.block_refs();
        let src = configure_band_source(
            &wb,
            &refs,
            self.asset.dtype,
            opts.unscale,
            opts.nodata_override,
            &self.selection,
        );

        // Preserve f64 precision for wide dtypes when no Expr/Speckle/Complex transform is requested.
        if (self.asset.dtype.needs_f64()
            || (opts.unscale
                && !self.asset.dtype.is_complex()
                && self.asset.meta.scale_offset_f64().is_some()))
            && !self.selection.is_temporal()
            && matches!(opts.bands, BandSelection::All | BandSelection::Indices(_))
            && halo == 0
        {
            let vals = built.sample_plane_cpu_f64(&src, opts.resample);
            let mask = finite_alpha_mask(&vals, f64::is_finite);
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
        let raw_plane = built.sample_plane_cpu(&src, opts.resample, complex_mode);
        let plane = match &opts.bands {
            BandSelection::Expr(prog) => {
                if halo > 0 {
                    let padded = PaddedPlane::with_halo(&raw_plane, built.layout, halo)
                        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
                    let mut core = CorePlane::new_nan(built.layout);
                    prog.eval_plane_with_halo(
                        &[padded.as_slice()],
                        built.layout.sampled_w(),
                        built.layout.sampled_h(),
                        core.as_mut_slice(),
                    );
                    core.into_vec()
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
                let padded =
                    PaddedPlane::with_halo(&raw_plane, built.layout, algorithm.halo_pixels())
                        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
                let mut core = CorePlane::new_nan(built.layout);
                cogzilla_kernel::speckle_filter_plane_into(
                    padded.as_slice(),
                    built.layout.core_w(),
                    built.layout.core_h(),
                    *algorithm,
                    core.as_mut_slice(),
                );
                core.into_vec()
            }
            _ => raw_plane,
        };

        let mask = finite_alpha_mask(&plane, f32::is_finite);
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

    #[cfg(not(target_arch = "wasm32"))]
    async fn render_vector_impl(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
        geojson_crs: Option<&CrsModel>,
    ) -> Result<EncodedOutput, TilerError> {
        let target_geobox = if plan.buffer_px > 0 {
            geobox
                .pad_pixels(plan.buffer_px)
                .unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let grid = crate::plan::grid::ValidatedGrid::try_new(&target_geobox)?;
        let _ = grid.require_north_up("ZarrReader::render")?;
        let RenderStyle::Vector {
            math,
            mode,
            spec,
            mvt_buffer,
            corner_lattice,
            ..
        } = &plan.style
        else {
            return Err(TilerError::BadRequest(
                "render_vector_in_crs requires RenderStyle::Vector".into(),
            ));
        };
        let sample_geobox =
            crate::cog_reader::vector_sample_geobox(&target_geobox, *mode, *corner_lattice)?;
        let render_opts = ZarrRenderOpts {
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
        let (plane, render_spec, _) = self
            .render_scalar_plane(
                &sample_geobox.crs,
                sample_geobox.bounds(),
                sample_geobox.width,
                sample_geobox.height,
                &render_opts,
                render_spec,
                None,
            )
            .await
            .map_err(TilerError::Zarr)?;
        let vals = eval_scalar_plane_expr_f64(plane, &render_spec);
        crate::cog_reader::encode_vector_grid(
            vals,
            &crate::cog_reader::EncodeVectorGridParams {
                target_geobox: &target_geobox,
                clip_bbox: geobox.bounds(),
                grid_w: sample_geobox.width,
                grid_h: sample_geobox.height,
                mode: *mode,
                spec,
                mvt_buffer: *mvt_buffer,
                corner_lattice: *corner_lattice,
                format: &plan.format,
                geojson_crs,
            },
        )
    }

    /// Render a [`RenderStyle::Vector`] plan, encoding GeoJSON coordinates in `geojson_crs`
    /// instead of the default RFC 7946 WGS84 (`EPSG:4326`) used by [`DatasetReader::render`].
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn render_vector_in_crs(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
        geojson_crs: &CrsModel,
    ) -> Result<EncodedOutput, TilerError> {
        self.render_vector_impl(geobox, plan, Some(geojson_crs)).await
    }

    async fn render_impl(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        // Vector extraction fast path (MVT 2.1 / GeoJSON contours, isobands, polygonize; #813).
        #[cfg(target_arch = "wasm32")]
        if matches!(plan.style, RenderStyle::Vector { .. }) {
            return Err(TilerError::NotImplemented(
                "vector tile extraction is not enabled on wasm32".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if matches!(plan.style, RenderStyle::Vector { .. }) {
            return self.render_vector_impl(geobox, plan, None).await;
        }

        let target_geobox = if plan.buffer_px > 0 {
            geobox
                .pad_pixels(plan.buffer_px)
                .unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let grid = crate::plan::grid::ValidatedGrid::try_new(&target_geobox)?;
        let north_up = grid.require_north_up("ZarrReader::render")?;
        let dst_bounds = north_up.bbox();
        let out_w = grid.width();
        let out_h = grid.height();

        let mut opts = ZarrRenderOpts {
            unscale: plan.unscale,
            nodata: plan.nodata_override,
            resample: plan.resample,
            return_mask: plan.return_mask,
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
                spec.alg = Some(ZarrAlg::TerrainRgb(*algorithm));
            }
            RenderStyle::Speckle {
                algorithm,
                rescale_min,
                rescale_max,
                colormap,
                ..
            } => {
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
            RenderStyle::Rgb { .. }
            | RenderStyle::Spectral { .. }
            | RenderStyle::SarRgb { .. }
            | RenderStyle::LuptonRgb { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::Pansharpen { .. }
            | RenderStyle::ComplexCoherence { .. }
            | RenderStyle::Vector { .. } => {
                return Err(TilerError::NotImplemented(format!(
                    "Zarr render does not support style {:?}",
                    plan.style
                )));
            }
        }

        if matches!(plan.format, TilerOutputFormat::Raster(OutputFormat::RawF32)) {
            let dst_epsg = crate::reader::geobox_geotiff_epsg(&target_geobox).unwrap_or_else(|_| {
                if target_geobox.crs.is_geographic() { 4326 } else { 0 }
            });
            let bytes = self
                .render_raw_f32(&target_geobox.crs, dst_bounds, dst_epsg, out_w, out_h, None, &opts, spec)
                .await
                .map_err(|e| match e {
                    ZarrError::NotFound { key } if key.contains("outside Zarr dataset bounds") => {
                        TilerError::Zarr(ZarrError::OutOfBounds { detail: key })
                    }
                    other => TilerError::Zarr(other),
                })?;
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(OutputFormat::RawF32),
                path: crate::plan::RenderPath::FusedCpu,
            });
        }

        let (fmt, content_type, requires_geotiff_epsg) = match &plan.format {
            TilerOutputFormat::GeoTiff(topt) => {
                opts.tiff_options = *topt;
                (OutputFormat::RawF32, "image/tiff; application=geotiff", true)
            }
            TilerOutputFormat::Raster(f @ (OutputFormat::RawF64 | OutputFormat::NpyF64)) => {
                return Err(TilerError::NotImplemented(format!(
                    "Zarr render does not support format '{f:?}' directly; use GeoTIFF or NPY"
                )));
            }
            TilerOutputFormat::Raster(f) => (*f, raster_content_type(*f), false),
            TilerOutputFormat::Auto => (OutputFormat::Png, "image/png", false),
            TilerOutputFormat::GeoJson | TilerOutputFormat::Mvt => {
                return Err(TilerError::BadRequest(
                    "vector output format requires a vector style".into(),
                ));
            }
        };
        let dst_epsg = if requires_geotiff_epsg {
            crate::reader::geobox_geotiff_epsg(&target_geobox)?
        } else {
            crate::reader::geobox_geotiff_epsg(&target_geobox).unwrap_or_else(|_| {
                if target_geobox.crs.is_geographic() {
                    4326
                } else {
                    0
                }
            })
        };

        self.render_rect(
            &target_geobox.crs, dst_bounds, dst_epsg, out_w, out_h, None, &opts, &spec, fmt, content_type,
        )
        .await
        .map_err(TilerError::Zarr)
    }

    /// Render a raster tile using the 256×256 SIMD/GPU fast path when eligible and falling back
    /// to fused coordinate rendering otherwise, returning [`EncodedOutput`] with exact [`ZarrError`].
    #[allow(clippy::too_many_arguments)]
    pub async fn render_tile_raster(
        &self,
        tms_id: &str,
        tms_epsg: u16,
        coord: TileCoord,
        dst_crs: &CrsModel,
        tile_bounds: [f64; 4],
        tile_size: u32,
        out_dim: u32,
        buffer: f32,
        opts: &ZarrRenderOpts,
        spec: &ZarrRenderSpec,
        fmt: OutputFormat,
        content_type: &'static str,
    ) -> Result<EncodedOutput, ZarrError> {
        let sel_var = self.asset.selected_variable();
        let (bytes, path) =
            crate::zarr::tile::render_zarr_tile_raster_bytes_with_path_and_caps(
                &ZarrTileRenderParams {
                    gpu: self.gpu.as_deref(),
                    stats: self.stats.as_deref(),
                    caches: &self.asset.caches,
                    store_url: &self.asset.store_url,
                    validator: &self.asset.validator,
                    store: &self.asset.store,
                    sel_var: &sel_var,
                    geo: &self.asset.geo,
                    selection: &self.selection,
                    tms_id,
                    tms_epsg,
                    coord,
                    dst_crs,
                    tile_bounds,
                    tile_size,
                    out_dim,
                    buffer,
                    opts,
                    spec,
                    fmt,
                },
                &self.asset.caps,
            )
            .await?;
        Ok(EncodedOutput {
            bytes,
            content_type,
            path,
        })
    }

    /// Render an arbitrary rectangular target (bbox, preview, or polygon-masked feature) with
    /// full [`ZarrRenderOpts`]/[`ZarrRenderSpec`] fidelity and exact [`ZarrError`].
    #[allow(clippy::too_many_arguments)]
    pub async fn render_rect(
        &self,
        dst_crs: &CrsModel,
        dst_bounds: [f64; 4],
        dst_epsg: u16,
        out_w: u32,
        out_h: u32,
        poly_mask: Option<&PolygonMask>,
        opts: &ZarrRenderOpts,
        spec: &ZarrRenderSpec,
        fmt: OutputFormat,
        content_type: &'static str,
    ) -> Result<EncodedOutput, ZarrError> {
        let sel_var = self.asset.selected_variable();
        let (bytes, path) = crate::zarr::render::render_zarr_coords_to_bytes_with_path_and_caps(
            &ZarrCoordsRenderParams {
                gpu: self.gpu.as_deref(),
                stats: self.stats.as_deref(),
                caches: &self.asset.caches,
                store_url: &self.asset.store_url,
                validator: &self.asset.validator,
                store: &self.asset.store,
                sel_var: &sel_var,
                geo: &self.asset.geo,
                selection: &self.selection,
                dst_crs,
                dst_bounds,
                dst_epsg,
                out_w,
                out_h,
                poly_mask,
                opts,
                spec,
                fmt,
            },
            &self.asset.caps,
        )
        .await?;
        Ok(EncodedOutput {
            bytes,
            content_type,
            path,
        })
    }

    /// Sample a scalar `f32` plane over `dst_bounds`, apply an optional polygon mask, and
    /// encode as raw little-endian `f32` bytes.
    #[allow(clippy::too_many_arguments)]
    pub async fn render_raw_f32(
        &self,
        dst_crs: &CrsModel,
        dst_bounds: [f64; 4],
        dst_epsg: u16,
        out_w: u32,
        out_h: u32,
        poly_mask: Option<&PolygonMask>,
        opts: &ZarrRenderOpts,
        spec: ZarrRenderSpec,
    ) -> Result<bytes::Bytes, ZarrError> {
        if let Some(ZarrAlg::Vector(name)) = spec.alg {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
                ),
            });
        }
        let (mut plane, rem_spec, halo) = self
            .render_scalar_plane(dst_crs, dst_bounds, out_w, out_h, opts, spec, None)
            .await?;
        if let Some(mask) = poly_mask {
            let (w, h) = (out_w as usize, out_h as usize);
            let rw = w + 2 * halo;
            let dx = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);
            let dy = (dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64);
            for row in 0..h {
                let y = dst_bounds[3] - (row as f64 + 0.5) * dy;
                for col in 0..w {
                    let x = dst_bounds[0] + (col as f64 + 0.5) * dx;
                    let (lon, lat) = dst_crs.to_lonlat_deg(x, y);
                    if !mask.contains(lon, lat) {
                        plane[(row + halo) * rw + (col + halo)] = f32::NAN;
                    }
                }
            }
        }
        Ok(crate::zarr::render_encode::encode_zarr_plane_raw_f32(
            &plane, out_w, out_h, halo, dst_bounds, dst_epsg, opts, &rem_spec,
        ))
    }

    /// Sample a scalar `f32` plane over `dst_bounds` (used by vector tiles and contours).
    #[allow(clippy::too_many_arguments)]
    pub async fn render_scalar_plane(
        &self,
        dst_crs: &CrsModel,
        dst_bounds: [f64; 4],
        out_w: u32,
        out_h: u32,
        opts: &ZarrRenderOpts,
        spec: ZarrRenderSpec,
        resample_override: Option<ResampleMode>,
    ) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
        let sel_var = self.asset.selected_variable();
        crate::zarr::render::render_zarr_rect_scalar_plane_with_caps(
            ZarrRectScalarParams {
                store: &self.asset.store,
                caches: &self.asset.caches,
                sel_var: &sel_var,
                geo: &self.asset.geo,
                selection: &self.selection,
                dst_crs,
                dst_bounds,
                out_w,
                out_h,
                opts,
                spec,
                mode_override: resample_override,
                gpu: self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
            },
            &self.asset.caps,
        )
        .await
    }

    /// Sample a single `(px, py)` coordinate across one or more `(band_name, selection)` slices
    /// and optionally evaluate a pointwise `expression`.
    #[allow(clippy::too_many_arguments)]
    pub async fn point_zarr_bands(
        &self,
        px: f64,
        py: f64,
        coord_crs: Option<u16>,
        unscale: bool,
        nodata: Option<f64>,
        complex_mode: Option<ComplexMode>,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
    ) -> Result<PointResult, ZarrError> {
        let sel_var = self.asset.selected_variable();
        query_zarr_point_bands_result(
            &ZarrPointQueryParams {
                caches: &self.asset.caches,
                store: &self.asset.store,
                sel_var: &sel_var,
                geo: &self.asset.geo,
                selection: &self.selection,
                px,
                py,
                coord_crs,
                unscale,
                nodata,
                complex_mode,
            },
            bands,
            expression,
        )
        .await
    }

    /// Compute whole-array band statistics JSON across one or more `(band_name, selection)`
    /// slices, optionally evaluating a pointwise `expression`.
    pub async fn whole_statistics_bands_json(
        &self,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        compute_zarr_whole_stats_bands_json(
            &ZarrWholeStatsParams {
                gpu: self.gpu.as_deref(),
                stats: self.stats.as_deref(),
                caches: &self.asset.caches,
                store_url: &self.asset.store_url,
                validator: &self.asset.validator,
                store: &self.asset.store,
                sel_var: &sel_var,
                selection: &self.selection,
                unscale,
                nodata,
                opts,
            },
            bands,
            expression,
        )
        .await
    }

    /// Compute zonal statistics JSON over a polygon mask across one or more `(band_name, selection)`
    /// slices, optionally evaluating a pointwise `expression`.
    #[allow(clippy::too_many_arguments)]
    pub async fn mask_statistics_bands_json(
        &self,
        mask: &PolygonMask,
        area_weighted: bool,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        empty_if_outside: bool,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        compute_zarr_mask_stats_bands(
            &ZarrMaskStatsParams {
                gpu_backend: self.gpu.as_deref(),
                stats: self.stats.as_deref(),
                caches: &self.asset.caches,
                store: &self.asset.store,
                sel_var: &sel_var,
                geo: &self.asset.geo,
                selection: &self.selection,
                mask,
                area_weighted,
                unscale,
                nodata,
                opts,
                empty_if_outside,
                temporal_gpu: self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
            },
            bands,
            expression,
        )
        .await
    }

    /// Sample a single `(px, py)` coordinate (in `coord_crs` or WGS84) with full temporal reducer,
    /// complex SAR mode, and custom CRS support.
    pub async fn point_zarr(
        &self,
        px: f64,
        py: f64,
        coord_crs: Option<u16>,
        unscale: bool,
        nodata: Option<f64>,
        complex_mode: Option<ComplexMode>,
    ) -> Result<PointResult, ZarrError> {
        let sel_var = self.asset.selected_variable();
        query_zarr_point_result(&ZarrPointQueryParams {
            caches: &self.asset.caches,
            store: &self.asset.store,
            sel_var: &sel_var,
            geo: &self.asset.geo,
            selection: &self.selection,
            px,
            py,
            coord_crs,
            unscale,
            nodata,
            complex_mode,
        })
        .await
    }

    /// Compute whole-array band statistics JSON (`{ "b1": ... }`) using the GPU reducer when
    /// available and supporting temporal reductions and wide `f64` dtypes.
    pub async fn whole_statistics_json(
        &self,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        compute_zarr_whole_stats_json(&ZarrWholeStatsParams {
            gpu: self.gpu.as_deref(),
            stats: self.stats.as_deref(),
            caches: &self.asset.caches,
            store_url: &self.asset.store_url,
            validator: &self.asset.validator,
            store: &self.asset.store,
            sel_var: &sel_var,
            selection: &self.selection,
            unscale,
            nodata,
            opts,
        })
        .await
    }

    /// Compute zonal statistics JSON (`{ "b1": ... }`) over a polygon mask using this reader's
    /// active variable, selection (including temporal reducers), and GPU backend.
    pub async fn mask_statistics_json(
        &self,
        mask: &PolygonMask,
        area_weighted: bool,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        empty_if_outside: bool,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        compute_zarr_mask_stats(&ZarrMaskStatsParams {
            gpu_backend: self.gpu.as_deref(),
            stats: self.stats.as_deref(),
            caches: &self.asset.caches,
            store: &self.asset.store,
            sel_var: &sel_var,
            geo: &self.asset.geo,
            selection: &self.selection,
            mask,
            area_weighted,
            unscale,
            nodata,
            opts,
            empty_if_outside,
            temporal_gpu: self.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
        })
        .await
    }
}

impl<S: ZarrByteStore> DatasetReader for ZarrReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.asset.caches.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        self.dataset_info()
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        let info = self.dataset_info();
        if !info.bounds_wgs84.iter().all(|v| v.is_finite())
            || info.bounds_wgs84[1] >= info.bounds_wgs84[3]
        {
            return Err(TilerError::BadRequest(
                "Zarr dataset has non-finite or empty WGS84 bounds".into(),
            ));
        }
        Ok(info)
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
        let this = self.clone();
        let unscale = opts.unscale;
        let nodata = opts.nodata_override;
        async move {
            this.point_zarr(lon, lat, None, unscale, nodata, None)
                .await
                .map_err(TilerError::Zarr)
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let this = self.clone();
        let opts = opts.clone();
        async move {
            if opts.max_size == 0 || this.selection.is_temporal() {
                let val = this
                    .whole_statistics_json(opts.unscale, opts.nodata_override, &opts.stats)
                    .await
                    .map_err(TilerError::Zarr)?;
                let mut bands = BTreeMap::new();
                if let Some(obj) = val.as_object() {
                    for (k, v) in obj {
                        bands.insert(k.clone(), json_to_band_stats(v));
                    }
                }
                Ok(DatasetStatistics { bands })
            } else {
                compute_zarr_asset_stats_typed(
                    this.gpu.as_deref(),
                    this.stats.as_deref(),
                    &this.asset,
                    &opts,
                )
                .await
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use serde_json::json;

    fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn insert_3d_time_store(mem: &MemoryByteStore, base: &str) {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "time/.zarray": {
                    "zarr_format": 2, "shape": [3], "chunks": [3],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "time/.zattrs": { "_ARRAY_DIMENSIONS": ["time"] },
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
        mem.insert(format!("{base}/time/0"), f64_le_bytes(&[100.0, 200.0, 300.0]));
        mem.insert(format!("{base}/x/0"), f64_le_bytes(&[0.5, 1.5, 2.5, 3.5]));
        mem.insert(format!("{base}/y/0"), f64_le_bytes(&[3.5, 2.5, 1.5, 0.5]));
        // Slice t=0 -> 10.0, t=1 -> 20.0, t=2 -> 30.0
        let mut data = Vec::with_capacity(3 * 16);
        for t in 0..3 {
            data.extend(std::iter::repeat_n((t + 1) as f32 * 10.0, 16));
        }
        mem.insert(format!("{base}/temp/0.0.0"), f32_le_bytes(&data));
    }

    #[tokio::test]
    async fn zarr_open_opts_sel_applies_without_default_pinned() {
        let mem = MemoryByteStore::new();
        insert_3d_time_store(&mem, "mem://sel.zarr");
        let caches = Arc::new(ZarrCaches::new());

        // Caller uses `..ZarrOpenOpts::default()` (require_pinned == false) with `sel`.
        let opts = ZarrOpenOpts {
            sel: vec!["time=300".into()],
            ..ZarrOpenOpts::default()
        };
        assert!(!opts.require_pinned);
        let reader = ZarrReader::open(&mem, &caches, None, None, "mem://sel.zarr", Some("temp"), None, &opts)
            .await
            .expect("open zarr with sel");
        assert_eq!(
            reader.asset.pinned,
            vec![(0, 2)],
            "sel=['time=300'] must pin axis 0 to index 2 even when require_pinned is false"
        );

        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4).unwrap();
        let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        let vals = buf.band_f32_slice(0).unwrap();
        assert!(
            (vals[0] - 30.0).abs() < 1e-3,
            "expected slice t=2 value 30.0, got {}",
            vals[0]
        );

        // `bidx_0based` without `require_pinned` must also be applied.
        let bidx_opts = ZarrOpenOpts {
            bidx_0based: Some(1),
            ..ZarrOpenOpts::default()
        };
        let bidx_reader =
            ZarrReader::open(&mem, &caches, None, None, "mem://sel.zarr", Some("temp"), None, &bidx_opts)
                .await
                .expect("open zarr with bidx_0based");
        let bidx_buf = bidx_reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        let bidx_vals = bidx_buf.band_f32_slice(0).unwrap();
        assert!(
            (bidx_vals[0] - 20.0).abs() < 1e-3,
            "expected slice t=1 value 20.0, got {}",
            bidx_vals[0]
        );
    }

    #[tokio::test]
    async fn zarr_open_opts_custom_caps_honoured_on_opened_asset() {
        let mem = MemoryByteStore::new();
        insert_3d_time_store(&mem, "mem://caps.zarr");
        let caches = Arc::new(ZarrCaches::new());

        let custom_caps = ZarrCaps {
            max_chunks_per_request: 7,
            max_decoded_window_bytes: 1,
            max_curvilinear_coord_bytes: 1234,
            max_timeseries_chunks: 9,
        };
        let opts = ZarrOpenOpts {
            sel: vec!["time=100".into()],
            caps: Some(custom_caps),
            ..ZarrOpenOpts::default()
        };

        let reader =
            ZarrReader::open(&mem, &caches, None, None, "mem://caps.zarr", Some("temp"), None, &opts)
                .await
                .expect("open zarr with custom caps");

        assert_eq!(reader.asset.caps.max_chunks_per_request, 7);
        assert_eq!(reader.asset.caps.max_decoded_window_bytes, 1);
        assert_eq!(reader.asset.caps.max_curvilinear_coord_bytes, 1234);
        assert_eq!(reader.asset.caps.max_timeseries_chunks, 9);

        // Reads through both `sample_zarr_plane` and `ZarrReader::read` must enforce the
        // asset-stored caps rather than re-reading defaults from env vars.
        let plane_err = super::super::asset::sample_zarr_plane(
            &reader.asset,
            [0.0, 0.0, 4.0, 4.0],
            &CrsModel::Geographic,
            4,
            4,
            None,
            ResampleMode::Nearest,
            None,
            true,
            false,
        )
        .await;
        assert!(
            plane_err.is_err(),
            "expected sample_zarr_plane to fail against custom max_decoded_window_bytes=1"
        );

        let point_err = super::super::asset::query_zarr_point_value(
            &reader.asset,
            0.5,
            3.5,
            0.5,
            3.5,
            true,
            None,
        )
        .await;
        assert!(
            point_err.is_err(),
            "expected query_zarr_point_value to fail against custom max_decoded_window_bytes=1"
        );
    }

    #[tokio::test]
    async fn zarr_metadata_explicitly_rejects_unsupported_crs_and_missing_bounds() {
        let mem = MemoryByteStore::new();
        let caches = Arc::new(ZarrCaches::new());

        // 1. Valid Zarr store -> try_info() returns Ok with exact Geographic CRS and bounds.
        insert_3d_time_store(&mem, "mem://valid_meta.zarr");
        let valid_reader = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://valid_meta.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts {
                sel: vec!["time=100".into()],
                ..ZarrOpenOpts::default()
            },
        )
        .await
        .expect("valid zarr open");
        let valid_info = valid_reader.try_info().expect("valid zarr try_info");
        assert_eq!(valid_info.crs, Some(CrsModel::Geographic));
        assert_eq!(valid_info.bounds_wgs84, [0.0, 0.0, 4.0, 4.0]);

        // 2. Zarr store with unsupported CRS (unmodellable CF grid_mapping) -> explicit error
        //    from ZarrReader::open and valid=false + geo_error from build_zarr_validate_json.
        let unsupported_crs_meta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "projection_x_coordinate" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "projection_y_coordinate" },
                "spatial_ref/.zarray": {
                    "zarr_format": 2, "shape": [], "chunks": [],
                    "dtype": "<i4", "compressor": null, "fill_value": 0, "order": "C", "filters": null
                },
                "spatial_ref/.zattrs": {
                    "grid_mapping_name": "polyconic",
                    "crs_wkt": "PROJCS[\"Unsupported_Polyconic\"]"
                },
                "var/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "var/.zattrs": {
                    "_ARRAY_DIMENSIONS": ["y", "x"],
                    "grid_mapping": "spatial_ref"
                }
            }
        });
        mem.insert(
            "mem://bad_crs.zarr/.zmetadata",
            unsupported_crs_meta.to_string().into_bytes(),
        );
        mem.insert("mem://bad_crs.zarr/x/0", f64_le_bytes(&[1000.0, 2000.0, 3000.0, 4000.0]));
        mem.insert("mem://bad_crs.zarr/y/0", f64_le_bytes(&[4000.0, 3000.0, 2000.0, 1000.0]));
        let crs_err = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://bad_crs.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .expect_err("unsupported Zarr CRS must fail rather than defaulting to EPSG:4326");
        assert!(
            matches!(crs_err, TilerError::BadRequest(ref msg) if msg.to_lowercase().contains("crs") || msg.to_lowercase().contains("polyconic")),
            "expected explicit unsupported CRS BadRequest, got {crs_err:?}"
        );

        let (adapter, hierarchy, validator) =
            super::super::store_open::open_store_and_hierarchy_url(
                &mem,
                &caches,
                "mem://bad_crs.zarr",
            )
            .await
            .expect("open hierarchy");
        let group = hierarchy.group(None).expect("root group");
        let sel_var = cogzilla_zarr::select_variable(&hierarchy, None, Some("var")).expect("var");
        let val = super::super::metadata::build_zarr_validate_json(
            &caches,
            Some("mem://bad_crs.zarr"),
            &validator,
            &adapter,
            &hierarchy,
            None,
            &sel_var,
            &group,
        )
        .await
        .expect("validate json");
        assert_eq!(val["valid"], json!(false));
        assert!(val["crs"].is_null());
        assert!(val["bounds"].is_null());
        assert!(val["geo_error"].is_string());

        // 3. Zarr store with unavailable bounds (no spatial coordinate arrays) -> explicit error
        //    instead of fabricating [-180, -90, 180, 90].
        let no_bounds_meta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "var/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "var/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        mem.insert(
            "mem://no_bounds.zarr/.zmetadata",
            no_bounds_meta.to_string().into_bytes(),
        );
        let bounds_err = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://no_bounds.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .expect_err("Zarr variable without coordinate arrays must fail rather than fabricating bounds");
        assert!(
            matches!(bounds_err, TilerError::BadRequest(_)),
            "expected explicit BadRequest for unavailable Zarr bounds, got {bounds_err:?}"
        );
    }

    fn insert_speckle_10x5_store(mem: &MemoryByteStore, base: &str) {
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "x/.zarray": {
                    "zarr_format": 2, "shape": [10], "chunks": [10],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [5], "chunks": [5],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "amp/.zarray": {
                    "zarr_format": 2, "shape": [5, 10], "chunks": [5, 10],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "amp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        let xs: Vec<f64> = (0..10).map(|x| x as f64 + 0.5).collect();
        let ys: Vec<f64> = (0..5).map(|y| 4.5 - y as f64).collect();
        mem.insert(format!("{base}/x/0"), f64_le_bytes(&xs));
        mem.insert(format!("{base}/y/0"), f64_le_bytes(&ys));

        let mut amp = Vec::with_capacity(5 * 10);
        for y in 0..5 {
            for x in 0..10 {
                let mut v = 10.0 + x as f32 + 2.0 * y as f32;
                if x == 5 && y == 2 {
                    v += 1.0;
                }
                amp.push(v);
            }
        }
        mem.insert(format!("{base}/amp/0.0"), f32_le_bytes(&amp));
    }

    fn decode_raw_f32_le(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[tokio::test]
    async fn zarr_speckle_seam_continuity_across_read_and_render_raw_f32() {
        use cogzilla_kernel::{ColormapName, SpeckleAlgorithm};

        let mem = MemoryByteStore::new();
        insert_speckle_10x5_store(&mem, "mem://speckle_seam.zarr");
        let caches = Arc::new(ZarrCaches::new());
        let reader = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://speckle_seam.zarr",
            Some("amp"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .expect("open speckle zarr");

        let alg = SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        };
        let read_opts = ReadOpts {
            bands: BandSelection::Speckle {
                bands_1based: vec![1],
                algorithm: alg,
                post: None,
            },
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let mut render_plan = RenderPlan::new(
            RenderStyle::Speckle {
                bands_1based: vec![1],
                algorithm: alg,
                post: None,
                rescale_min: [0.0; 3],
                rescale_max: [500.0; 3],
                colormap: ColormapName::Viridis,
            },
            TilerOutputFormat::Raster(OutputFormat::RawF32),
        );
        render_plan.resample = ResampleMode::Nearest;

        // Adjacent 4x3 cores (x=1..5, x=5..9, y=1..4) and their 8x3 union (x=1..9, y=1..4).
        let left_gb = GeoBox::from_bbox([1.0, 1.0, 5.0, 4.0], CrsModel::Geographic, 4, 3).unwrap();
        let right_gb = GeoBox::from_bbox([5.0, 1.0, 9.0, 4.0], CrsModel::Geographic, 4, 3).unwrap();
        let union_gb = GeoBox::from_bbox([1.0, 1.0, 9.0, 4.0], CrsModel::Geographic, 8, 3).unwrap();

        let left_read = reader
            .read(&left_gb, &read_opts)
            .await
            .expect("read left")
            .band_f32_slice(0)
            .unwrap()
            .to_vec();
        let right_read = reader
            .read(&right_gb, &read_opts)
            .await
            .expect("read right")
            .band_f32_slice(0)
            .unwrap()
            .to_vec();
        let union_read = reader
            .read(&union_gb, &read_opts)
            .await
            .expect("read union")
            .band_f32_slice(0)
            .unwrap()
            .to_vec();

        let left_render = decode_raw_f32_le(
            &reader
                .render(&left_gb, &render_plan)
                .await
                .expect("render left")
                .bytes,
        );
        let right_render = decode_raw_f32_le(
            &reader
                .render(&right_gb, &render_plan)
                .await
                .expect("render right")
                .bytes,
        );
        let union_render = decode_raw_f32_le(
            &reader
                .render(&union_gb, &render_plan)
                .await
                .expect("render union")
                .bytes,
        );

        assert_eq!(left_read.len(), 12);
        assert_eq!(right_read.len(), 12);
        assert_eq!(union_read.len(), 24);
        assert_eq!(left_render.len(), 12);
        assert_eq!(right_render.len(), 12);
        assert_eq!(union_render.len(), 24);

        // Pixel-for-pixel agreement across the seam for both read() and render(RawF32),
        // and between read() and render(RawF32).
        for row in 0..3 {
            for col in 0..4 {
                let u_left = union_read[row * 8 + col];
                let u_right = union_read[row * 8 + (col + 4)];
                assert_eq!(
                    left_read[row * 4 + col].to_bits(),
                    u_left.to_bits(),
                    "read left mismatch at row={row}, col={col}"
                );
                assert_eq!(
                    right_read[row * 4 + col].to_bits(),
                    u_right.to_bits(),
                    "read right mismatch at row={row}, col={col}"
                );
                assert_eq!(
                    left_render[row * 4 + col].to_bits(),
                    union_render[row * 8 + col].to_bits(),
                    "render left mismatch at row={row}, col={col}"
                );
                assert_eq!(
                    right_render[row * 4 + col].to_bits(),
                    union_render[row * 8 + (col + 4)].to_bits(),
                    "render right mismatch at row={row}, col={col}"
                );
                assert_eq!(
                    left_read[row * 4 + col].to_bits(),
                    left_render[row * 4 + col].to_bits(),
                    "read vs render left mismatch at row={row}, col={col}"
                );
                assert_eq!(
                    right_read[row * 4 + col].to_bits(),
                    right_render[row * 4 + col].to_bits(),
                    "read vs render right mismatch at row={row}, col={col}"
                );
            }
        }

        // Exact expected values at seam pixels (4, 2) and (5, 2).
        // With looks=1 (cu^2=1), var < mu^2 so Lee weight w=0 and output equals local 3x3 mean intensity:
        //   (4, 2): (15^2 + 16^2 + 17^2 + 17^2 + 18^2 + 20^2 + 19^2 + 20^2 + 21^2) / 9 = 2985 / 9
        //   (5, 2): (16^2 + 17^2 + 18^2 + 18^2 + 20^2 + 20^2 + 20^2 + 21^2 + 22^2) / 9 = 3318 / 9
        let expected_4_2 = (2985.0_f64 / 9.0) as f32;
        let expected_5_2 = (3318.0_f64 / 9.0) as f32;
        // Local coordinates for y=2 (row=1): (4,2) is col=3 in left/union, (5,2) is col=0 in right (col=4 in union).
        let row_y2 = 1;
        assert!((left_read[row_y2 * 4 + 3] - expected_4_2).abs() < 1e-4);
        assert!((right_read[row_y2 * 4] - expected_5_2).abs() < 1e-4);
        assert!((union_read[row_y2 * 8 + 3] - expected_4_2).abs() < 1e-4);
        assert!((union_read[row_y2 * 8 + 4] - expected_5_2).abs() < 1e-4);
        assert!((left_render[row_y2 * 4 + 3] - expected_4_2).abs() < 1e-4);
        assert!((right_render[row_y2 * 4] - expected_5_2).abs() < 1e-4);
    }

    #[tokio::test]
    async fn zarr_read_rejects_unsupported_band_selections_with_zero_chunk_reads() {
        use cogzilla_kernel::ExprProgram;

        let mem = MemoryByteStore::new();
        insert_3d_time_store(&mem, "mem://reject_bands.zarr");
        let caches = Arc::new(ZarrCaches::new());
        let reader = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://reject_bands.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts {
                sel: vec!["time=100".into()],
                ..ZarrOpenOpts::default()
            },
        )
        .await
        .expect("open zarr");

        let intersecting =
            GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4).unwrap();
        let disjoint =
            GeoBox::from_bbox([100.0, 100.0, 104.0, 104.0], CrsModel::Geographic, 4, 4).unwrap();

        let unsupported_selections = [
            BandSelection::ExprMulti(vec![ExprProgram::compile("b1").unwrap()]),
            BandSelection::ComplexCoherence {
                bands_1based: [1, 2],
                window: 5,
            },
            BandSelection::Pansharpen {
                bands_1based: [1, 2, 3, 4, 0],
                band_count: 4,
                params: cogzilla_kernel::PansharpenParams::default(),
                ms_resample: ResampleMode::Bilinear,
            },
        ];

        let chunks_before = caches.metrics.snapshot().chunks_fetched;
        for sel in unsupported_selections {
            for (label, gb) in [("intersecting", &intersecting), ("disjoint", &disjoint)] {
                let opts = ReadOpts {
                    bands: sel.clone(),
                    ..ReadOpts::default()
                };
                let err = reader
                    .read(gb, &opts)
                    .await
                    .expect_err("unsupported BandSelection must return NotImplemented");
                assert!(
                    matches!(err, TilerError::NotImplemented(_)),
                    "expected NotImplemented on {label} bbox for {sel:?}, got {err:?}"
                );
            }
        }
        assert_eq!(
            caches.metrics.snapshot().chunks_fetched,
            chunks_before,
            "unsupported BandSelection rejection must perform zero chunk reads"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn zarr_vector_geojson_projected_crs_and_corner_lattice_edge_stitching() {
        use crate::plan::{ContourExtractSpec, VectorExtractMode};

        let mem = MemoryByteStore::new();
        insert_speckle_10x5_store(&mem, "mem://vec_3857.zarr");
        let caches = Arc::new(ZarrCaches::new());
        let reader = ZarrReader::open(
            &mem,
            &caches,
            None,
            None,
            "mem://vec_3857.zarr",
            Some("amp"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .expect("open zarr");

        let (x_min, y_min) = CrsModel::Geographic
            .transform_point(&CrsModel::Epsg3857, 1.0, 1.0)
            .expect("project min");
        let (x_mid, _) = CrsModel::Geographic
            .transform_point(&CrsModel::Epsg3857, 5.0, 1.0)
            .expect("project mid");
        let (x_max, y_max) = CrsModel::Geographic
            .transform_point(&CrsModel::Epsg3857, 9.0, 4.0)
            .expect("project max");
        let left_gb = GeoBox::from_bbox([x_min, y_min, x_mid, y_max], CrsModel::Epsg3857, 16, 16)
            .expect("left geobox");
        let right_gb = GeoBox::from_bbox([x_mid, y_min, x_max, y_max], CrsModel::Epsg3857, 16, 16)
            .expect("right geobox");

        let mut plan = RenderPlan::new(
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec {
                    increment: 2.0,
                    minz: Some(14.0),
                    maxz: Some(22.0),
                    max_levels: 128,
                },
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: true,
            },
            TilerOutputFormat::GeoJson,
        );
        plan.resample = ResampleMode::Bilinear;

        let left_out = reader.render(&left_gb, &plan).await.expect("left render");
        let right_out = reader.render(&right_gb, &plan).await.expect("right render");
        let left_json: Value = serde_json::from_slice(&left_out.bytes).expect("left geojson");
        let right_json: Value = serde_json::from_slice(&right_out.bytes).expect("right geojson");

        let collect_edge_crossings = |fc: &Value, lon_min: f64, lon_max: f64| -> BTreeMap<i64, Vec<f64>> {
            let feats = fc["features"].as_array().expect("features array");
            assert!(!feats.is_empty(), "expected non-empty GeoJSON contours");
            let mut crossings: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
            for feat in feats {
                let elev = feat["properties"]["elevation"]
                    .as_f64()
                    .or_else(|| feat["properties"]["level"].as_f64())
                    .expect("contour elevation property");
                let level_key = (elev * 1000.0).round() as i64;
                let geom_type = feat["geometry"]["type"].as_str().expect("geometry type");
                let coords = feat["geometry"]["coordinates"]
                    .as_array()
                    .expect("geometry coordinates");
                let mut points: Vec<&Value> = Vec::new();
                match geom_type {
                    "LineString" => points.extend(coords.iter()),
                    "MultiLineString" => {
                        for line in coords {
                            points.extend(line.as_array().expect("line coords").iter());
                        }
                    }
                    other => panic!("unexpected geometry type {other}"),
                }
                for pt in points {
                    let lon = pt[0].as_f64().expect("lon");
                    let lat = pt[1].as_f64().expect("lat");
                    assert!(
                        (lon_min - 1e-5..=lon_max + 1e-5).contains(&lon),
                        "expected RFC 7946 geographic lon in [{lon_min}, {lon_max}], got {lon}"
                    );
                    assert!(
                        (1.0 - 1e-5..=4.0 + 1e-5).contains(&lat),
                        "expected RFC 7946 geographic lat in [1.0, 4.0], got {lat}"
                    );
                    if (lon - 5.0).abs() < 1e-5 {
                        crossings.entry(level_key).or_default().push(lat);
                    }
                }
            }
            for v in crossings.values_mut() {
                v.sort_by(|a, b| a.total_cmp(b));
            }
            crossings
        };

        let left_edge = collect_edge_crossings(&left_json, 1.0, 5.0);
        let right_edge = collect_edge_crossings(&right_json, 5.0, 9.0);
        assert!(
            !left_edge.is_empty(),
            "corner_lattice=true must produce contour crossings on the shared tile edge lon=5.0"
        );
        assert_eq!(
            left_edge.keys().collect::<Vec<_>>(),
            right_edge.keys().collect::<Vec<_>>(),
            "adjacent tiles must cross the same contour levels at the shared edge"
        );
        for (level, l_lats) in &left_edge {
            let r_lats = &right_edge[level];
            assert_eq!(l_lats.len(), r_lats.len(), "crossing count mismatch at level {level}");
            for (ll, rl) in l_lats.iter().zip(r_lats.iter()) {
                assert!(
                    (ll - rl).abs() < 1e-5,
                    "corner_lattice contour crossing mismatch at level {level}: left={ll} right={rl}"
                );
            }
        }
    }
}

