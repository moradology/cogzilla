//! [`ZarrReader<S>`] implementing [`DatasetReader`] and [`ZarrAssetHandle`] over any [`ZarrByteStore`].

use std::future::Future;
use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{ByteStore, MaybeSend};
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::CrsModel;
use cogzilla_raster::ComplexMode;
use cogzilla_tms::GeoBox;
use cogzilla_zarr::{ZarrCaps, ZarrHierarchy, select_variable};

use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::EngineStats;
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
use crate::zarr_seam::{BoxZarrFuture, ZarrAssetHandle};

use super::asset::{
    OpenedZarrAsset, ZarrOpenOpts, compute_zarr_asset_stats_typed, query_zarr_point_value,
};
use super::cache::ZarrCaches;
use super::grid::{build_zarr_rect_coords, wgs84_bounds_for_geo, zoom_range_for_zarr_geo};
use super::render::{
    ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec, configure_band_source,
    read_zarr_window, render_zarr_rect_scalar_plane,
    resolve_zarr_selection,
};
use super::store_adapter::{
    ZarrByteStore, open_store_and_hierarchy_with_ref, zarr_err_to_tiler_err,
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

    pub(super) fn band_meta(&self) -> BandMeta {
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
                        path: crate::plan::RenderPath::FusedCpu,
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
                        path: crate::plan::RenderPath::FusedCpu,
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
        let (bytes, path) = super::render::render_zarr_coords_to_bytes_with_path(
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
            path,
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

