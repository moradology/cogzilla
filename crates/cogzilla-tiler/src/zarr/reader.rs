//! [`ZarrReader<S>`] implementing [`DatasetReader`] over any [`ByteStore`].

use std::sync::Arc;

use crate::PolygonMask;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::ByteStore;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::ComplexMode;
use cogzilla_tms::GeoBox;
use cogzilla_zarr::{
    GroupView, SelectedVariable, ZarrCaps, ZarrError, ZarrHierarchy, select_variable,
};
#[cfg(feature = "zonal")]
use cogzilla_zonal::StatsOptions;
#[cfg(feature = "zonal")]
use serde_json::Value;

use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::encode::raster_content_type;
use crate::engine_stats::EngineStats;
use crate::error::TilerError;
use crate::gpu::{GpuBackend, GpuSlot};
use crate::output::product::ValidatedProduct;
use crate::plan::grid::ValidatedGrid;
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPlan,
    RenderStyle,
};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};
use crate::reader::DatasetReader;
#[cfg(feature = "zonal")]
use crate::reader::json_to_dataset_stats;

#[cfg(feature = "zonal")]
use super::asset::compute_zarr_asset_stats_typed;
use super::asset::{OpenedZarrAsset, ZarrOpenOpts};
use super::cache::{ZarrCaches, ZarrGeoResolveParams, ZarrSourceRevision};
use super::ctx::{ZarrExecCtx, ZarrVarCtx};
use super::grid_coords::{CorePlane, PaddedPlane, ZarrRectCoordsParams, build_zarr_rect_coords};
use super::grid_plan::{wgs84_bounds_for_geo, zoom_range_for_zarr_geo};
use super::metadata::{
    ZarrMultiscaleTileParams, resolve_default_multiscale_target, resolve_multiscale_target_for_tile,
};
#[cfg(all(feature = "vector", not(target_arch = "wasm32")))]
use super::ops::eval_scalar_plane_expr_f32;
use super::render::{
    ZarrAlg, ZarrBandSelection, ZarrCoordsTarget, ZarrRectScalarTarget, ZarrRenderOpts,
    ZarrRenderSpec, ZarrSelectionParams, render_zarr_coords_with_ctx,
    render_zarr_rect_scalar_with_ctx,
};
use super::selection::{ZarrCoordCacheCtx, resolve_zarr_selection_with_pins_cached};
use super::store_adapter::{ByteStoreZarrAdapter, zarr_err_to_tiler_err};
use super::store_open::open_store_and_hierarchy_with_ref;
#[cfg(feature = "zonal")]
use super::tile::compute_zarr_whole_stats_bands_projected;
use super::tile::{
    ZarrPointTarget, ZarrTileTarget, query_zarr_point_bands_with_ctx, render_zarr_tile_with_ctx,
};
#[cfg(feature = "zonal")]
use super::zonal::{ZarrMaskStatsRequest, compute_zarr_mask_stats_bands_projected};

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
    pub gpu: GpuSlot,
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

/// An opened store plus the variable, group and selection [`resolve_opened_asset`] applies to it.
pub(super) struct ZarrAssetParams<'a, S: ByteStore> {
    pub(super) adapter: ByteStoreZarrAdapter<S>,
    pub(super) hierarchy: Arc<ZarrHierarchy>,
    pub(super) revision: ZarrSourceRevision,
    pub(super) caches: &'a Arc<ZarrCaches>,
    pub(super) uri: &'a str,
    pub(super) variable: Option<&'a str>,
    pub(super) group: Option<&'a str>,
    /// Used in place of `opts.sel`.
    pub(super) sel: &'a [String],
    /// Used in place of `opts.cube_vars_hint`.
    pub(super) cube_vars_hint: Option<&'a [String]>,
    pub(super) opts: &'a ZarrOpenOpts,
}

impl<S: ByteStore> OpenedZarrAsset<S> {
    pub(crate) fn band_meta(&self) -> BandMeta {
        let (scale, offset) = self.meta.scale_offset_f64().unwrap_or((1.0, 0.0));
        BandMeta {
            name: self.variable.clone(),
            source_sample_type: self.dtype,
            nodata: self.meta.effective_nodata(),
            scale,
            offset,
            description: Some(self.variable.clone()),
            wavelength: None,
            colorinterp: None,
        }
    }
}

/// Probe and select the variable, then resolve its georeferencing and selection concurrently.
pub(super) async fn resolve_opened_asset<S: ByteStore>(
    params: ZarrAssetParams<'_, S>,
) -> Result<
    (
        Arc<OpenedZarrAsset<S>>,
        Arc<ZarrHierarchy>,
        ZarrBandSelection,
    ),
    ZarrError,
> {
    let ZarrAssetParams {
        adapter,
        hierarchy,
        revision,
        caches,
        uri,
        variable,
        group,
        sel,
        cube_vars_hint,
        opts,
    } = params;
    let hierarchy = caches
        .ensure_variable_probed_cached(
            (!uri.is_empty()).then_some(uri),
            &revision,
            &adapter,
            hierarchy,
            group,
            variable,
        )
        .await?;
    let grp = hierarchy.group(group)?;

    let effective_var = super::asset::effective_variable(&grp, variable, cube_vars_hint);
    let sel_var = select_variable(&hierarchy, group, effective_var.as_deref())?;
    let geo_params = ZarrGeoResolveParams {
        url: Some(uri),
        revision: &revision,
        store: &adapter,
        group: &grp,
        group_path: group,
        variable: &sel_var.name,
        meta: sel_var.meta,
    };
    let geo_fut = caches.resolve_geo_cached(&geo_params);
    let cache_ctx = ZarrCoordCacheCtx {
        caches,
        url: (!uri.is_empty()).then_some(uri),
        revision: &revision,
    };
    let sel_fut = async {
        if opts.temporal_op.is_some()
            || opts.require_pinned
            || !sel.is_empty()
            || !opts.pinned_indices.is_empty()
            || opts.bidx_0based.is_some()
        {
            resolve_zarr_selection_with_pins_cached(
                &ZarrSelectionParams {
                    store: &adapter,
                    hierarchy: &hierarchy,
                    group: &grp,
                    sel_var: &sel_var,
                    sel_params: sel,
                    bidx_0based: opts.bidx_0based,
                    decode_times: opts.decode_times,
                    temporal_op: opts.temporal_op.as_deref(),
                    trend_unit: opts.trend_unit.as_deref(),
                    threshold_explicit: opts.threshold_explicit,
                },
                &opts.pinned_indices,
                Some(cache_ctx),
            )
            .await
        } else {
            Ok(ZarrBandSelection::Single(Vec::new()))
        }
    };
    let (geo, selection) =
        futures_util::future::try_join(Box::pin(geo_fut), Box::pin(sel_fut)).await?;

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
        revision,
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

    Ok((asset, hierarchy, selection))
}

impl<S: ByteStore> ZarrReader<S> {
    async fn from_store_and_hierarchy(
        (adapter, hierarchy, revision): (
            ByteStoreZarrAdapter<S>,
            Arc<ZarrHierarchy>,
            ZarrSourceRevision,
        ),
        caches: &Arc<ZarrCaches>,
        (gpu, stats): (GpuSlot, Option<Arc<EngineStats>>),
        uri: &str,
        (group, variable): (Option<String>, Option<String>),
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, ZarrError> {
        let (asset, hierarchy, selection) = resolve_opened_asset(ZarrAssetParams {
            adapter,
            hierarchy,
            revision,
            caches,
            uri,
            variable: variable.as_deref(),
            group: group.as_deref(),
            sel: &opts.sel,
            cube_vars_hint: opts.cube_vars_hint.as_deref(),
            opts,
        })
        .await?;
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
        gpu: GpuSlot,
        stats: Option<Arc<EngineStats>>,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, ZarrError> {
        let (adapter, hierarchy, revision) =
            open_store_and_hierarchy_with_ref(store, caches, uri, &opts.icechunk_ref).await?;
        let target = if opts.default_multiscale {
            resolve_default_multiscale_target(&hierarchy, group, variable)
        } else {
            (group.map(str::to_string), variable.map(str::to_string))
        };
        let opened = (adapter, hierarchy, revision);
        Self::from_store_and_hierarchy(opened, caches, (gpu, stats), uri, target, opts).await
    }

    /// Open a [`ZarrReader<S>`] selecting the optimal multiscale overview group for a tile's
    /// target CRS, bounds, and output pixel dimension, preserving exact [`ZarrError`] variants.
    #[allow(clippy::too_many_arguments)]
    pub async fn open_zarr_for_tile(
        store: &S,
        caches: &Arc<ZarrCaches>,
        gpu: GpuSlot,
        stats: Option<Arc<EngineStats>>,
        uri: &str,
        variable: Option<&str>,
        group: Option<&str>,
        dst_crs: &CrsModel,
        tile_bounds: [f64; 4],
        out_dim: u32,
        opts: &ZarrOpenOpts,
    ) -> Result<Arc<Self>, ZarrError> {
        let (adapter, hierarchy, revision) =
            open_store_and_hierarchy_with_ref(store, caches, uri, &opts.icechunk_ref).await?;
        let target = resolve_multiscale_target_for_tile(&ZarrMultiscaleTileParams {
            caches,
            url: (!uri.is_empty()).then_some(uri),
            revision: &revision,
            store: &adapter,
            hierarchy: &hierarchy,
            explicit_group: group,
            variable,
            dst_crs,
            tile_bounds,
            out_dim,
        })
        .await;
        let opened = (adapter, hierarchy, revision);
        Self::from_store_and_hierarchy(opened, caches, (gpu, stats), uri, target, opts).await
    }

    /// Open a [`ZarrReader<S>`] directly from a store, [`ZarrCaches`], a [`GpuSlot`],
    /// URI, optional variable/group, and [`ZarrOpenOpts`].
    #[allow(clippy::too_many_arguments)]
    pub async fn open(
        store: &S,
        caches: &Arc<ZarrCaches>,
        gpu: GpuSlot,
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

    fn dataset_info(&self) -> DatasetInfo {
        let (minzoom, maxzoom) = cogzilla_tms::lookup_tms("WebMercatorQuad")
            .map(|tms| zoom_range_for_zarr_geo(tms, &self.asset.geo))
            .unwrap_or((0, 24));
        DatasetInfo {
            minzoom,
            maxzoom,
            ..self.asset.dataset_info()
        }
    }

    async fn read_impl(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> Result<RasterBuffer, TilerError> {
        let grid = ValidatedGrid::try_new(geobox)?;
        let north_up = grid.require_north_up("ZarrReader::read")?;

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
            BandSelection::Speckle {
                bands_1based,
                algorithm,
                post,
            } => {
                validate_zarr_speckle(bands_1based, *algorithm, *post)?;
            }
            BandSelection::Expr(prog) => super::selection::validate_single_band_expr(prog)?,
            BandSelection::All | BandSelection::Indices(_) | BandSelection::Complex { .. } => {}
        }

        let out_w = grid.width();
        let out_h = grid.height();
        let halo = opts.bands.halo_pixels();
        let pre_layout =
            crate::zarr::grid_coords::WindowLayout::new(out_w as usize, out_h as usize, halo)
                .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        let n_px = pre_layout.core_len();
        let mut band_meta = self.asset.band_meta();
        band_meta.nodata = opts.nodata_override.or(band_meta.nodata);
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
                band_meta: vec![band_meta],
            });
        };

        let sel_var = self.asset.selected_variable();
        let wb = self
            .var_ctx(&sel_var)
            .read_grid(
                &self.selection,
                &built,
                &self.asset.caps,
                opts.nodata_override,
                opts.unscale,
                self.gpu.as_deref().and_then(GpuBackend::temporal_cube_gpu),
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
        let refs = wb.block_refs();
        let src = wb.source(&refs);

        // Preserve f64 precision for wide dtypes when no Expr/Speckle/Complex transform is requested.
        if self.asset.needs_f64_sampling(opts.unscale)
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
                band_meta: vec![band_meta],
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
                    super::ops::eval_spatial_expr(
                        prog,
                        padded.as_slice(),
                        built.layout.sampled_w(),
                        built.layout.sampled_h(),
                        core.as_mut_slice(),
                    );
                    core.into_vec()
                } else {
                    let mut plane = raw_plane;
                    super::ops::eval_single_band_expr(&mut plane, prog);
                    plane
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
            band_meta: vec![band_meta],
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn render_vector_impl(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
        geojson_crs: Option<&CrsModel>,
    ) -> Result<EncodedOutput, TilerError> {
        let target_geobox = ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
        ValidatedGrid::try_new(&target_geobox)?.require_north_up("ZarrReader::render")?;
        #[cfg(not(feature = "vector"))]
        {
            let _ = (target_geobox, geojson_crs);
            Err(TilerError::BadRequest(
                "vector/contour extraction requires the `vector` feature".into(),
            ))
        }
        #[cfg(feature = "vector")]
        {
            let Some(vector) = crate::vector::extract_vector_spec(plan) else {
                return Err(TilerError::BadRequest(
                    "render_vector_in_crs requires RenderStyle::Vector".into(),
                ));
            };
            let sample_geobox = vector.sample_geobox(&target_geobox)?;
            let opts = ZarrRenderOpts {
                unscale: plan.unscale,
                nodata: plan.nodata_override,
                resample: plan.resample,
                return_mask: plan.return_mask,
                ..ZarrRenderOpts::default()
            };
            let vals = self
                .render_scalar_values(
                    &sample_geobox.crs,
                    sample_geobox.bounds(),
                    sample_geobox.width,
                    sample_geobox.height,
                    &opts,
                    ZarrRenderSpec {
                        expr: vector.math.cloned(),
                        ..ZarrRenderSpec::default()
                    },
                    None,
                )
                .await
                .map_err(TilerError::Zarr)?;
            vector.encode(
                vals,
                &target_geobox,
                geobox.bounds(),
                &sample_geobox,
                geojson_crs,
            )
        }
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
        self.render_vector_impl(geobox, plan, Some(geojson_crs))
            .await
    }

    async fn render_impl(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
        let target_geobox = ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
        let grid = ValidatedGrid::try_new(&target_geobox)?;
        // Vector extraction fast path (MVT 2.1 / GeoJSON contours, isobands, polygonize; #813).
        if matches!(
            product,
            ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson
        ) {
            #[cfg(target_arch = "wasm32")]
            return Err(TilerError::NotImplemented(
                "vector tile extraction is not enabled on wasm32".into(),
            ));
            #[cfg(not(target_arch = "wasm32"))]
            return self.render_vector_impl(geobox, plan, None).await;
        }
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
                spec.alg = Some(
                    if matches!(
                        algorithm,
                        cogzilla_kernel::DemAlgorithm::ShadedRelief { .. }
                    ) {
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
                    },
                );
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
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => {
                let alg = validate_zarr_speckle(bands_1based, *algorithm, *post)?;
                spec.alg = Some(ZarrAlg::Speckle(alg));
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

        let dst_epsg = if matches!(product, ValidatedProduct::GeoTiff(_)) {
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
        if matches!(product, ValidatedProduct::Numeric(OutputFormat::RawF32)) {
            let bytes = self
                .render_raw_f32(
                    &target_geobox.crs,
                    dst_bounds,
                    dst_epsg,
                    out_w,
                    out_h,
                    None,
                    &opts,
                    spec,
                )
                .await
                .map_err(TilerError::Zarr)?;
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(OutputFormat::RawF32),
                path: crate::plan::RenderPath::FusedCpu,
            });
        }

        let (fmt, content_type) = match product {
            ValidatedProduct::GeoTiff(topt) => {
                opts.tiff_options = topt;
                (OutputFormat::RawF32, "image/tiff; application=geotiff")
            }
            ValidatedProduct::Numeric(f @ (OutputFormat::RawF64 | OutputFormat::NpyF64)) => {
                return Err(TilerError::NotImplemented(format!(
                    "Zarr render does not support format '{f:?}' directly; use GeoTIFF or NPY"
                )));
            }
            ValidatedProduct::Visual(f) | ValidatedProduct::Numeric(f) => {
                (f, raster_content_type(f))
            }
            ValidatedProduct::AutoVisual => (OutputFormat::Png, "image/png"),
            ValidatedProduct::VectorGeoJson | ValidatedProduct::VectorMvt => unreachable!(),
        };

        self.render_rect(
            &target_geobox.crs,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            None,
            &opts,
            &spec,
            fmt,
            content_type,
        )
        .await
        .map_err(TilerError::Zarr)
    }

    fn var_ctx<'a>(
        &'a self,
        sel_var: &'a SelectedVariable<'a>,
    ) -> ZarrVarCtx<'a, ByteStoreZarrAdapter<S>> {
        ZarrVarCtx::new(&self.asset.store, &self.asset.caches, sel_var)
    }

    fn exec_ctx<'a>(
        &'a self,
        sel_var: &'a SelectedVariable<'a>,
    ) -> ZarrExecCtx<'a, ByteStoreZarrAdapter<S>> {
        ZarrExecCtx::new(
            self.var_ctx(sel_var),
            self.gpu.as_deref(),
            self.stats.as_deref(),
            &self.asset.store_url,
            &self.asset.revision,
        )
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
        let (bytes, path) = render_zarr_tile_with_ctx(
            self.exec_ctx(&sel_var),
            &ZarrTileTarget {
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
        let (bytes, path) = render_zarr_coords_with_ctx(
            self.exec_ctx(&sel_var),
            &ZarrCoordsTarget {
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
        if self.asset.dtype == cogzilla_raster::SampleType::Float64
            && matches!(spec.alg, Some(ZarrAlg::TerrainRgb(alg)) if alg.is_terrain_rgb_encoding())
            && spec.expr.is_none()
        {
            // Use the same precision-preserving sampler as PNG and NPY, then split the bytes.
            let rgba = self
                .render_rect(
                    dst_crs,
                    dst_bounds,
                    dst_epsg,
                    out_w,
                    out_h,
                    poly_mask,
                    opts,
                    &spec,
                    OutputFormat::RawRgba,
                    "application/octet-stream",
                )
                .await?;
            let planes =
                crate::encode::rgba_to_f32_chw(&rgba.bytes, out_w as usize * out_h as usize);
            return Ok(super::render::f32_plane_to_le_bytes(&planes).into());
        }
        let (plane, rem_spec, halo) = self
            .render_scalar_plane(dst_crs, dst_bounds, out_w, out_h, opts, spec, None)
            .await?;
        #[cfg(not(feature = "zonal"))]
        let _ = poly_mask;
        #[cfg(feature = "zonal")]
        let mut plane = plane;
        #[cfg(feature = "zonal")]
        if let Some(mask) = poly_mask {
            let (w, h) = (out_w as usize, out_h as usize);
            let rw = w + 2 * halo;
            let touched = mask.rasterize_all_touched_in_crs(w, h, dst_bounds, dst_crs);
            for (i, covered) in touched.into_iter().enumerate() {
                if !covered {
                    plane[(i / w + halo) * rw + (i % w + halo)] = f32::NAN;
                }
            }
        }
        Ok(crate::zarr::render_encode::encode_zarr_plane_raw_f32(
            &plane, out_w, out_h, halo, dst_bounds, dst_epsg, opts, &rem_spec,
        ))
    }

    /// Sample vector input without rounding wide source values before extraction.
    /// Spatial expressions and temporal reductions use their existing f32 pipelines.
    #[cfg(all(feature = "vector", not(target_arch = "wasm32")))]
    #[allow(clippy::too_many_arguments)]
    pub async fn render_scalar_values(
        &self,
        dst_crs: &CrsModel,
        dst_bounds: [f64; 4],
        out_w: u32,
        out_h: u32,
        opts: &ZarrRenderOpts,
        spec: ZarrRenderSpec,
        resample_override: Option<ResampleMode>,
    ) -> Result<crate::vector::ScalarGridValues, ZarrError> {
        if spec.expr.as_ref().is_some_and(|p| p.pointwise().is_none())
            || self.selection.is_temporal()
            || !self.asset.needs_f64_sampling(opts.unscale)
        {
            let (plane, remaining, _) = self
                .render_scalar_plane(
                    dst_crs,
                    dst_bounds,
                    out_w,
                    out_h,
                    opts,
                    spec,
                    resample_override,
                )
                .await?;
            return Ok(eval_scalar_plane_expr_f32(plane, &remaining).into());
        }

        spec.validate_expr()?;
        let resample = resample_override.unwrap_or(opts.resample);
        let sel_var = self.asset.selected_variable();
        let (grid, blocks) = super::render::read_scalar_grid(
            self.var_ctx(&sel_var),
            &ZarrRectCoordsParams {
                dst_crs,
                dst_bounds,
                geo: &self.asset.geo,
                out_w,
                out_h,
                halo: 0,
                poly_mask: None,
                resample,
            },
            &self.selection,
            &self.asset.caps,
            opts,
            None,
        )
        .await?;
        let refs = blocks.block_refs();
        Ok(super::render::sample_wide_scalar(
            &grid,
            &blocks.source(&refs),
            resample,
            false,
            opts.complex_mode,
            spec.expr.as_ref(),
        )
        .into())
    }

    /// Sample a scalar `f32` plane over `dst_bounds`.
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
        render_zarr_rect_scalar_with_ctx(
            self.var_ctx(&sel_var),
            ZarrRectScalarTarget {
                geo: &self.asset.geo,
                selection: &self.selection,
                dst_crs,
                dst_bounds,
                out_w,
                out_h,
                opts,
                spec,
                mode_override: resample_override,
                gpu: self.gpu.as_deref().and_then(GpuBackend::temporal_cube_gpu),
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
        self.point_zarr_bands_scalar(
            px,
            py,
            coord_crs,
            unscale,
            nodata.map(cogzilla_raster::ScalarValue::F64),
            complex_mode,
            bands,
            expression,
        )
        .await
    }

    /// Point query variant preserving exact 64-bit integer nodata overrides above `2^53` (#3321).
    #[allow(clippy::too_many_arguments)]
    pub async fn point_zarr_bands_scalar(
        &self,
        px: f64,
        py: f64,
        coord_crs: Option<u16>,
        unscale: bool,
        nodata: Option<cogzilla_raster::ScalarValue>,
        complex_mode: Option<ComplexMode>,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
    ) -> Result<PointResult, ZarrError> {
        let sel_var = self.asset.selected_variable();
        query_zarr_point_bands_with_ctx(
            self.var_ctx(&sel_var),
            &self.asset.geo,
            &ZarrPointTarget {
                px,
                py,
                coord_crs,
                unscale,
                nodata,
                complex_mode,
            },
            &self.asset.caps,
            bands,
            expression,
        )
        .await
    }

    /// Compute whole-array band statistics JSON across one or more `(band_name, selection)`
    /// slices, optionally evaluating a pointwise `expression`.
    #[cfg(feature = "zonal")]
    pub async fn whole_statistics_bands_json(
        &self,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
    ) -> Result<Value, ZarrError> {
        self.whole_statistics_bands_json_with_max_size(
            unscale, nodata, opts, bands, expression, None,
        )
        .await
    }

    /// Sample each band before evaluating expressions. An absent or zero limit
    /// keeps native resolution, as does a limit at least as large as both axes.
    #[cfg(feature = "zonal")]
    pub async fn whole_statistics_bands_json_with_max_size(
        &self,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
        max_size: Option<u32>,
    ) -> Result<Value, ZarrError> {
        self.whole_statistics_bands_json_with_complex_mode(
            unscale,
            nodata.map(cogzilla_raster::ScalarValue::F64),
            opts,
            bands,
            expression,
            max_size,
            None,
        )
        .await
    }

    /// [`Self::whole_statistics_bands_json_with_max_size`], projecting complex samples by
    /// `complex_mode` (amplitude when `None`; real arrays ignore it) and keeping 64-bit integer
    /// nodata exact.
    #[cfg(feature = "zonal")]
    #[allow(clippy::too_many_arguments)]
    pub async fn whole_statistics_bands_json_with_complex_mode(
        &self,
        unscale: bool,
        nodata: Option<cogzilla_raster::ScalarValue>,
        opts: &StatsOptions,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
        max_size: Option<u32>,
        complex_mode: Option<ComplexMode>,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        compute_zarr_whole_stats_bands_projected(
            self.exec_ctx(&sel_var),
            unscale,
            nodata,
            opts,
            &self.asset.caps,
            bands,
            expression,
            max_size,
            complex_mode,
        )
        .await
    }

    /// Compute zonal statistics JSON over a polygon mask across one or more `(band_name, selection)`
    /// slices, optionally evaluating a pointwise `expression`.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "zonal")]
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
        self.mask_statistics_bands_json_with_complex_mode(
            mask,
            area_weighted,
            unscale,
            nodata.map(cogzilla_raster::ScalarValue::F64),
            opts,
            empty_if_outside,
            bands,
            expression,
            None,
        )
        .await
    }

    /// [`Self::mask_statistics_bands_json`], projecting complex samples by `complex_mode`
    /// (amplitude when `None`). Real arrays ignore it.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "zonal")]
    pub async fn mask_statistics_bands_json_with_complex_mode(
        &self,
        mask: &PolygonMask,
        area_weighted: bool,
        unscale: bool,
        nodata: Option<cogzilla_raster::ScalarValue>,
        opts: &StatsOptions,
        empty_if_outside: bool,
        bands: &[(String, ZarrBandSelection)],
        expression: Option<&str>,
        complex_mode: Option<ComplexMode>,
    ) -> Result<Value, ZarrError> {
        let sel_var = self.asset.selected_variable();
        let gpu = self.gpu.as_deref();
        compute_zarr_mask_stats_bands_projected(
            self.var_ctx(&sel_var),
            &ZarrMaskStatsRequest {
                gpu_backend: gpu,
                stats: self.stats.as_deref(),
                geo: &self.asset.geo,
                mask,
                area_weighted,
                unscale,
                nodata: None,
                opts,
                empty_if_outside,
                temporal_gpu: gpu.and_then(GpuBackend::temporal_cube_gpu),
            },
            &self.asset.caps,
            bands,
            expression,
            complex_mode,
            nodata,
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
        let single = [("b1".to_string(), self.selection.clone())];
        self.point_zarr_bands(
            px,
            py,
            coord_crs,
            unscale,
            nodata,
            complex_mode,
            &single,
            None,
        )
        .await
    }

    /// Compute whole-array band statistics JSON (`{ "b1": ... }`) using the GPU reducer when
    /// available and supporting temporal reductions and wide `f64` dtypes.
    #[cfg(feature = "zonal")]
    pub async fn whole_statistics_json(
        &self,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
    ) -> Result<Value, ZarrError> {
        let single = [("b1".to_string(), self.selection.clone())];
        self.whole_statistics_bands_json(unscale, nodata, opts, &single, None)
            .await
    }

    /// Compute zonal statistics JSON (`{ "b1": ... }`) over a polygon mask using this reader's
    /// active variable, selection (including temporal reducers), and GPU backend.
    #[cfg(feature = "zonal")]
    pub async fn mask_statistics_json(
        &self,
        mask: &PolygonMask,
        area_weighted: bool,
        unscale: bool,
        nodata: Option<f64>,
        opts: &StatsOptions,
        empty_if_outside: bool,
    ) -> Result<Value, ZarrError> {
        let single = [("b1".to_string(), self.selection.clone())];
        self.mask_statistics_bands_json(
            mask,
            area_weighted,
            unscale,
            nodata,
            opts,
            empty_if_outside,
            &single,
            None,
        )
        .await
    }
}

impl<S: ByteStore> DatasetReader for ZarrReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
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

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        _bounds: [f64; 4],
        _ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        let geo = &self.asset.geo;
        Ok(Some(GeoBox::from_bbox(
            geo.bounds,
            geo.crs.model.clone(),
            geo.width,
            geo.height,
        )?))
    }

    async fn read(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        self.read_impl(geobox, opts).await
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        if plan.custom_algorithm.is_some() {
            return crate::reader::render_via_read(self, geobox, plan).await;
        }
        self.render_impl(geobox, plan).await
    }

    async fn point(&self, lon: f64, lat: f64, opts: &PointOpts) -> Result<PointResult, TilerError> {
        self.point_zarr(lon, lat, None, opts.unscale, opts.nodata_override, None)
            .await
            .map_err(TilerError::Zarr)
    }

    #[cfg(feature = "zonal")]
    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        if opts.size() == crate::MaxSize::Native || self.selection.is_temporal() {
            let val = self
                .whole_statistics_json(opts.unscale, opts.nodata_override, &opts.stats)
                .await
                .map_err(TilerError::Zarr)?;
            Ok(json_to_dataset_stats(&val))
        } else {
            compute_zarr_asset_stats_typed(
                self.gpu.as_deref(),
                self.stats.as_deref(),
                &self.asset,
                opts,
            )
            .await
        }
    }
}

/// Validate single-band Zarr speckle (`bands_1based == [1]`, `post: None`).
fn validate_zarr_speckle(
    bands_1based: &[u16],
    algorithm: cogzilla_kernel::SpeckleAlgorithm,
    post: Option<cogzilla_kernel::SpectralExpr>,
) -> Result<cogzilla_kernel::SpeckleAlgorithm, TilerError> {
    if let Some(post) = post {
        return Err(TilerError::NotImplemented(format!(
            "ZarrReader does not support post-speckle spectral preset {post:?}"
        )));
    }
    if bands_1based != [1] {
        return Err(TilerError::BadRequest(format!(
            "ZarrReader speckle requires bands_1based == [1], got {bands_1based:?}"
        )));
    }
    Ok(algorithm)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
