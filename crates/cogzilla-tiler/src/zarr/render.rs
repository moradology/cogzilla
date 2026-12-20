//! Zarr selection, temporal reduction, GPU dispatch, and raster encoding pipeline.
//!
//! Pure library module decoupled from HTTP query parsing (`ZarrQuery` / `hyper`) and
//! generic over [`cogzilla_zarr::ZarrStore`]. Uses [`crate::algorithms::resolve_dem_spec`]
//! as the single authoritative DEM algorithm resolver (#848).

use crate::ExprProgram;
use crate::PolygonMask;
use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColormapName, DemAlgorithm, OutputFormat, ResampleMode, SingleBandStyle,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_zarr::{TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo, ZarrStore};

use crate::gpu::{
    GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult, MultiBandCacheKey, SlabCacheKey,
    ZarrGpuSourceKey,
};
use crate::zarr::ctx::{GridBlocks, ZarrExecCtx, ZarrVarCtx};
use crate::zarr::grid_coords::{BuiltZarrRectCoords, ZarrRectCoordsParams, build_zarr_rect_coords};

pub use super::render_encode::{
    ZarrExactInt64EncodeParams, ZarrF64EncodeParams, configure_band_source,
    encode_zarr_exact_int64_plane, encode_zarr_f64_plane, encode_zarr_npy, encode_zarr_plane_typed,
    encode_zarr_plane_with_halo_typed, encode_zarr_raw_tif, f32_plane_to_le_bytes,
    resolve_zarr_tif_dtype, zarr_exact_int64_dtype, zarr_jxl_styling, zarr_scientific_jxl_kind,
    zarr_wide_f64_dtype,
};
pub use super::selection::{
    ResolvedTemporalAxis, TemporalPlan, ZarrAlg, ZarrBandSelection, ZarrNonSpatialSliceParams,
    ZarrRenderOpts, ZarrRenderSpec, ZarrSelectionParams, coord_range_hint, effective_zarr_nodata,
    find_coord_meta, resolve_non_spatial_slices_parts, resolve_temporal_axis_and_slices,
    resolve_zarr_selection,
};

/// Build a [`crate::plan::RenderPlan`] for Zarr raster output when the output format, target EPSG,
/// and algorithm/expression combination are supported by the unified `DatasetReader::render` path.
pub fn try_build_zarr_render_plan(
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    is_complex_non_temporal: bool,
    fmt: OutputFormat,
    dst_epsg: u16,
) -> Option<crate::plan::RenderPlan> {
    use crate::plan::{RenderPlan, RenderStyle, TilerOutputFormat};

    let is_visual_jxl = matches!(fmt, OutputFormat::Jxl { .. })
        && !crate::output::select::is_unstyled(fmt, "image/jxl", zarr_jxl_styling(opts, spec));
    if !(matches!(
        fmt,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Avif { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) || is_visual_jxl)
        || !matches!(dst_epsg, 3857 | 4326)
        || opts
            .effective_nodata_scalar()
            .is_some_and(|s| !s.matches_nodata(cogzilla_raster::ScalarValue::F64(s.as_f64())))
    {
        return None;
    }
    if let Some(prog) = spec.expr.as_ref()
        && opts.complex_mode.is_some()
        && prog.first_spatial_op_name().is_none()
    {
        return None;
    }

    let style = match (&spec.alg, &spec.expr) {
        (
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
            math,
        ) => {
            let rescale = opts.rescale.unwrap_or(*default_rescale);
            let colormap = if opts.colormap_explicit {
                opts.colormap
            } else {
                default_cmap.unwrap_or(opts.colormap)
            };
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: *alg,
                rescale,
                colormap,
                math: math.clone(),
            }
        }
        (
            Some(ZarrAlg::ShadedRelief {
                alg,
                default_rescale,
            }),
            math,
        ) => {
            let rescale = opts.rescale.unwrap_or(*default_rescale);
            let colormap = if opts.colormap_explicit {
                opts.colormap
            } else {
                cogzilla_kernel::parse_catalog_name("terrain").unwrap_or(ColormapName::Viridis)
            };
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: *alg,
                rescale,
                colormap,
                math: math.clone(),
            }
        }
        (Some(ZarrAlg::TerrainRgb(alg)), math) => RenderStyle::Terrain {
            band_1based: 1,
            algorithm: *alg,
            math: math.clone(),
        },
        (Some(ZarrAlg::Speckle(alg)), None) => {
            let def_r = if alg.to_db() {
                (-25.0, 0.0)
            } else {
                (0.0, 0.5)
            };
            let r = opts.rescale.unwrap_or(def_r);
            RenderStyle::Speckle {
                bands_1based: vec![1],
                algorithm: *alg,
                post: None,
                rescale_min: [r.0; 3],
                rescale_max: [r.1; 3],
                colormap: opts.colormap,
            }
        }
        (Some(_), _) => return None,
        (None, Some(prog)) => RenderStyle::ExprVm {
            prog: prog.clone(),
            rescale: opts.rescale.unwrap_or((0.0, 255.0)),
            colormap: opts.colormap,
        },
        (None, None) if is_complex_non_temporal || opts.complex_mode.is_some() => {
            let mode = opts.complex_mode.unwrap_or(ComplexMode::Amplitude);
            let rescale = opts.rescale.unwrap_or_else(|| mode.default_rescale());
            let colormap = if !opts.colormap_explicit && mode == ComplexMode::Phase {
                cogzilla_kernel::parse_catalog_name("twilight").unwrap_or(ColormapName::Viridis)
            } else {
                opts.colormap
            };
            RenderStyle::Complex {
                band_1based: 1,
                mode,
                rescale,
                colormap,
            }
        }
        (None, None) => RenderStyle::SingleBand {
            band_1based: 1,
            rescale: opts.rescale.unwrap_or((0.0, 255.0)),
            colormap: opts.colormap,
        },
    };

    Some(RenderPlan {
        style,
        format: TilerOutputFormat::Raster(fmt),
        resample: opts.resample,
        unscale: opts.unscale,
        nodata_override: opts.nodata,
        return_mask: opts.return_mask,
        buffer_px: 0,
        custom_colormap: spec.custom_cmap.clone(),
        custom_algorithm: None,
        color_formula: spec.color_formula.clone(),
        ortho: Default::default(),
    })
}

fn build_gpu_source_key<'a>(
    store_url: &'a str,
    revision_key: &'a str,
    array_path: &'a str,
    selection: &'a ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<cogzilla_raster::ScalarValue>,
) -> ZarrGpuSourceKey<'a> {
    let (pinned_slices, temporal_axis, temporal_op, temporal_params, temporal_slices) =
        match selection {
            ZarrBandSelection::Single(p) => (p.as_slice(), None, None, None, &[][..]),
            ZarrBandSelection::Temporal(plan) => (
                plan.pinned.as_slice(),
                Some(plan.time_axis),
                Some(plan.op),
                Some(plan.params),
                plan.slices.as_slice(),
            ),
        };
    ZarrGpuSourceKey {
        store_url,
        store_validator: revision_key,
        array_path,
        pinned_slices,
        temporal_axis,
        temporal_op,
        temporal_params,
        temporal_slices,
        unscale,
        lon_wrap_shift: u32::from(lon_wrap_shift),
        nodata_override,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_zarr_slab_key(
    store_url: &str,
    revision: &super::cache::ZarrSourceRevision,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<f64>,
    src: &BandSource<'_>,
) -> Option<SlabCacheKey> {
    make_zarr_slab_key_scalar(
        store_url,
        revision,
        array_path,
        selection,
        unscale,
        lon_wrap_shift,
        nodata_override.map(cogzilla_raster::ScalarValue::F64),
        src,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_zarr_slab_key_scalar(
    store_url: &str,
    revision: &super::cache::ZarrSourceRevision,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<cogzilla_raster::ScalarValue>,
    src: &BandSource<'_>,
) -> Option<SlabCacheKey> {
    if !revision.is_chunk_immutable() {
        return None;
    }
    let rev_key = revision.cache_scope_key();
    let zkey = build_gpu_source_key(
        store_url,
        &rev_key,
        array_path,
        selection,
        unscale,
        lon_wrap_shift,
        nodata_override,
    );
    GpuBackend::zarr_slab_key(&zkey, 0, src)
}

#[allow(clippy::too_many_arguments)]
pub fn make_zarr_multiband_key(
    store_url: &str,
    revision: &super::cache::ZarrSourceRevision,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<f64>,
    src: &BandSource<'_>,
) -> Option<MultiBandCacheKey> {
    make_zarr_multiband_key_scalar(
        store_url,
        revision,
        array_path,
        selection,
        unscale,
        lon_wrap_shift,
        nodata_override.map(cogzilla_raster::ScalarValue::F64),
        src,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_zarr_multiband_key_scalar(
    store_url: &str,
    revision: &super::cache::ZarrSourceRevision,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<cogzilla_raster::ScalarValue>,
    src: &BandSource<'_>,
) -> Option<MultiBandCacheKey> {
    if !revision.is_chunk_immutable() {
        return None;
    }
    let rev_key = revision.cache_scope_key();
    let zkey = build_gpu_source_key(
        store_url,
        &rev_key,
        array_path,
        selection,
        unscale,
        lon_wrap_shift,
        nodata_override,
    );
    GpuBackend::zarr_multiband_key(&zkey, &[1], std::slice::from_ref(src))
}

fn alg_halo_pixels(
    alg: Option<&ZarrAlg>,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
) -> usize {
    match alg {
        Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
            crate::algorithms::ResolvedDemGrid::from_bbox(
                *alg,
                dst_bounds,
                dst_crs,
                out_w as usize,
                out_h as usize,
            )
            .halo
        }
        Some(ZarrAlg::Speckle(alg)) => alg.halo_pixels(),
        _ => 0,
    }
}

/// Parameters for [`try_render_zarr_gpu`].
#[derive(Clone, Copy)]
pub struct ZarrGpuRenderParams<'a> {
    pub gpu: Option<&'a GpuBackend>,
    pub store_url: &'a str,
    pub revision: &'a super::cache::ZarrSourceRevision,
    pub array_path: &'a str,
    pub selection: &'a ZarrBandSelection,
    pub built: &'a BuiltZarrRectCoords,
    pub src: &'a BandSource<'a>,
    pub dst_bounds: [f64; 4],
    pub dst_epsg: u16,
    pub out_w: u32,
    pub out_h: u32,
    pub opts: &'a ZarrRenderOpts,
    pub spec: &'a ZarrRenderSpec,
    pub fmt: OutputFormat,
    pub src_dtype: SampleType,
}

impl std::fmt::Debug for ZarrGpuRenderParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrGpuRenderParams")
            .field("store_url", &self.store_url)
            .field("array_path", &self.array_path)
            .field("out_w", &self.out_w)
            .field("out_h", &self.out_h)
            .finish_non_exhaustive()
    }
}

enum ZarrGpuPost {
    RawTif(SampleType),
    ScalarNpy,
    Passthrough,
}

fn prepare_zarr_gpu_job(
    params: &ZarrGpuRenderParams<'_>,
) -> Option<(crate::gpu::PreparedGpuBboxJob, ZarrGpuPost)> {
    let ZarrGpuRenderParams {
        gpu,
        store_url,
        revision,
        array_path,
        selection,
        built,
        src,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        opts,
        spec,
        fmt,
        src_dtype,
    } = *params;
    let gpu = gpu?;
    // The GPU expression path binds exactly one source. Constants need its mask only.
    if spec.expr.as_ref().is_some_and(|p| p.used_bands != [1]) {
        return None;
    }
    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    if styled_tif || built.native_footprint || built.footprint_sizes.is_some() || src.periodic_x() {
        return None;
    }
    let coords = built
        .coords
        .as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key_scalar(
        store_url,
        revision,
        array_path,
        selection,
        opts.unscale,
        built.lon_wrap_shift,
        opts.effective_nodata_scalar(),
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let g = crate::algorithms::ResolvedDemGrid::from_bbox_epsg(
            alg,
            dst_bounds,
            dst_epsg,
            out_w as usize,
            out_h as usize,
        );
        (g.algorithm, g.dx_m, g.dy_m)
    };

    let styled_array = matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) && !styled_array {
        let f32_out = GpuBboxOutput::F32 {
            resample: opts.resample,
        };
        let prepared = match (spec.expr.as_ref(), &spec.alg) {
            (None, None) => {
                gpu.prepare_bbox_job(coords, &GpuBboxBands::Single { cache_key, src }, &f32_out)
            }
            (Some(prog), None) => {
                let mb_key = make_zarr_multiband_key_scalar(
                    store_url,
                    revision,
                    array_path,
                    selection,
                    opts.unscale,
                    built.lon_wrap_shift,
                    opts.effective_nodata_scalar(),
                    src,
                );
                gpu.prepare_bbox_job(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: mb_key,
                        srcs: std::slice::from_ref(src),
                        prog,
                    },
                    &f32_out,
                )
            }
            (None, Some(ZarrAlg::DemStencil { alg, .. })) if !matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) =>
            {
                let (eff_alg, dx_m, dy_m) = dem_params(*alg);
                gpu.prepare_bbox_job(
                    coords,
                    &GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm: eff_alg,
                        dx_m,
                        dy_m,
                    },
                    &f32_out,
                )
            }
            _ => None,
        }?;
        let post = match fmt {
            OutputFormat::RawF32 => ZarrGpuPost::RawTif(resolve_zarr_tif_dtype(
                src_dtype,
                opts,
                Some(spec),
                selection.is_temporal(),
            )),
            OutputFormat::Npy => ZarrGpuPost::ScalarNpy,
            _ => unreachable!(),
        };
        return Some((prepared, post));
    }

    // Scientific (or rejected wide-type) `.jxl` renders take the general path.
    if !matches!(
        zarr_scientific_jxl_kind(src_dtype, opts, spec, fmt, selection.is_temporal()),
        Ok(None)
    ) {
        return None;
    }
    if !matches!(
        fmt,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Avif { .. }
            | OutputFormat::Jxl { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) {
        return None;
    }

    let prepare_styled = |bands: &GpuBboxBands<'_>,
                          rescale: (f32, f32),
                          cmap: ColormapName,
                          use_custom: bool|
     -> Option<crate::gpu::PreparedGpuBboxJob> {
        let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
            cmap,
            use_custom.then_some(spec.custom_cmap.as_ref()).flatten(),
            use_custom.then_some(spec.color_formula.as_ref()).flatten(),
        )?;
        let style = SingleBandStyle {
            rescale_min: rescale.0,
            rescale_max: rescale.1,
            colormap: cmap,
            resample: opts.resample,
            format: fmt,
        };
        gpu.prepare_bbox_job(
            coords,
            bands,
            &GpuBboxOutput::StyledLut {
                style: &style,
                rgb_lut: &rgb_lut,
                return_mask: opts.return_mask,
            },
        )
    };

    let prepared = match (spec.expr.as_ref(), &spec.alg) {
        (None, None) => prepare_styled(
            &GpuBboxBands::Single { cache_key, src },
            opts.rescale.unwrap_or((0.0, 255.0)),
            opts.colormap,
            true,
        ),
        (Some(prog), None) => {
            let mb_key = make_zarr_multiband_key_scalar(
                store_url,
                revision,
                array_path,
                selection,
                opts.unscale,
                built.lon_wrap_shift,
                opts.effective_nodata_scalar(),
                src,
            );
            prepare_styled(
                &GpuBboxBands::Expr {
                    cache_key: mb_key,
                    srcs: std::slice::from_ref(src),
                    prog,
                },
                opts.rescale.unwrap_or((0.0, 255.0)),
                opts.colormap,
                true,
            )
        }
        (
            None,
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
        ) if !matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) => {
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if !opts.colormap_explicit {
                default_cmap.unwrap_or(opts.colormap)
            } else {
                opts.colormap
            };
            prepare_styled(
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                opts.rescale.unwrap_or(*default_rescale),
                cmap,
                true,
            )
        }
        (
            None,
            Some(ZarrAlg::ShadedRelief {
                alg,
                default_rescale,
            }),
        ) if spec.custom_cmap.is_none() && spec.color_formula.is_none() => {
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if opts.colormap_explicit {
                opts.colormap
            } else {
                cogzilla_kernel::parse_catalog_name("terrain").unwrap_or(ColormapName::Viridis)
            };
            prepare_styled(
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                opts.rescale.unwrap_or(*default_rescale),
                cmap,
                false,
            )
        }
        (None, Some(ZarrAlg::TerrainRgb(alg))) if spec.color_formula.is_none() => gpu
            .prepare_bbox_job(
                coords,
                &GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm: *alg,
                },
                &GpuBboxOutput::StyledTerrain {
                    resample: opts.resample,
                    format: fmt,
                    return_mask: opts.return_mask,
                },
            ),
        _ => None,
    }?;
    Some((prepared, ZarrGpuPost::Passthrough))
}

/// Async, class-aware GPU dispatch for Zarr scalar rendering (#3403).
pub async fn try_render_zarr_gpu_async(params: &ZarrGpuRenderParams<'_>) -> Option<Bytes> {
    let gpu = params.gpu?;
    let (prepared, post) = prepare_zarr_gpu_job(params)?;
    let pixels = (params.out_w as usize).saturating_mul(params.out_h as usize);
    let work_class = crate::gpu_types::GpuWorkClass::for_render(pixels, false);
    if crate::work::current_cancel_probe().check().is_err() {
        return None;
    }
    let completed = gpu
        .await_prepared_bbox_job(prepared, None, work_class, None)
        .await?;
    if crate::work::current_cancel_probe().check().is_err() {
        return None;
    }
    let working_mem = std::sync::Arc::new(cogzilla_rt::WorkingMemoryBudget::new(0));
    let raw = gpu.finish_prepared_bbox_job(completed, &working_mem);
    Some(match post {
        ZarrGpuPost::RawTif(kind) => encode_zarr_raw_tif(
            &raw,
            params.out_w,
            params.out_h,
            params.dst_bounds,
            params.dst_epsg,
            params.opts,
            kind,
        ),
        ZarrGpuPost::ScalarNpy => {
            let plane: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            super::render_encode::encode_zarr_scalar_npy_for_spec(
                &plane,
                params.out_w,
                params.out_h,
                params.spec,
                params.opts.return_mask,
            )
        }
        ZarrGpuPost::Passthrough => raw,
    })
}

pub fn try_render_zarr_gpu(params: &ZarrGpuRenderParams<'_>) -> Option<Bytes> {
    let ZarrGpuRenderParams {
        gpu,
        store_url,
        revision,
        array_path,
        selection,
        built,
        src,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        opts,
        spec,
        fmt,
        src_dtype,
    } = *params;
    let gpu = gpu?;
    // The GPU expression path binds exactly one source. Constants need its mask only.
    if spec.expr.as_ref().is_some_and(|p| p.used_bands != [1]) {
        return None;
    }
    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    if styled_tif || built.native_footprint || built.footprint_sizes.is_some() || src.periodic_x() {
        return None;
    }
    let coords = built
        .coords
        .as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key_scalar(
        store_url,
        revision,
        array_path,
        selection,
        opts.unscale,
        built.lon_wrap_shift,
        opts.effective_nodata_scalar(),
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let g = crate::algorithms::ResolvedDemGrid::from_bbox_epsg(
            alg,
            dst_bounds,
            dst_epsg,
            out_w as usize,
            out_h as usize,
        );
        (g.algorithm, g.dx_m, g.dy_m)
    };

    let styled_array = matches!(fmt, OutputFormat::RawF32 | OutputFormat::Npy)
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) && !styled_array {
        let f32_out = GpuBboxOutput::F32 {
            resample: opts.resample,
        };
        let raw_opt = match (spec.expr.as_ref(), &spec.alg) {
            (None, None) => gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Single { cache_key, src },
                &f32_out,
            ),
            (Some(prog), None) => {
                let mb_key = make_zarr_multiband_key_scalar(
                    store_url,
                    revision,
                    array_path,
                    selection,
                    opts.unscale,
                    built.lon_wrap_shift,
                    opts.effective_nodata_scalar(),
                    src,
                );
                gpu.try_render_bbox(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: mb_key,
                        srcs: std::slice::from_ref(src),
                        prog,
                    },
                    &f32_out,
                )
            }
            (None, Some(ZarrAlg::DemStencil { alg, .. }))
                if !matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) =>
            {
                let (eff_alg, dx_m, dy_m) = dem_params(*alg);
                gpu.try_render_bbox(
                    coords,
                    &GpuBboxBands::Dem {
                        cache_key,
                        src,
                        algorithm: eff_alg,
                        dx_m,
                        dy_m,
                    },
                    &f32_out,
                )
            }
            _ => None,
        }
        .and_then(GpuBboxResult::into_bytes)?;
        return Some(match fmt {
            OutputFormat::RawF32 => {
                let kind =
                    resolve_zarr_tif_dtype(src_dtype, opts, Some(spec), selection.is_temporal());
                encode_zarr_raw_tif(&raw_opt, out_w, out_h, dst_bounds, dst_epsg, opts, kind)
            }
            OutputFormat::Npy => {
                let plane: Vec<f32> = raw_opt
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                super::render_encode::encode_zarr_scalar_npy_for_spec(
                    &plane,
                    out_w,
                    out_h,
                    spec,
                    opts.return_mask,
                )
            }
            _ => unreachable!(),
        });
    }

    // Scientific (or rejected wide-type) `.jxl` renders take the general path.
    if !matches!(
        zarr_scientific_jxl_kind(src_dtype, opts, spec, fmt, selection.is_temporal()),
        Ok(None)
    ) {
        return None;
    }
    if !matches!(
        fmt,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Avif { .. }
            | OutputFormat::Jxl { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) {
        return None;
    }

    let render_styled = |bands: &GpuBboxBands<'_>,
                         rescale: (f32, f32),
                         cmap: ColormapName,
                         use_custom: bool|
     -> Option<Bytes> {
        let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
            cmap,
            use_custom.then_some(spec.custom_cmap.as_ref()).flatten(),
            use_custom.then_some(spec.color_formula.as_ref()).flatten(),
        )?;
        let style = SingleBandStyle {
            rescale_min: rescale.0,
            rescale_max: rescale.1,
            colormap: cmap,
            resample: opts.resample,
            format: fmt,
        };
        gpu.try_render_bbox(
            coords,
            bands,
            &GpuBboxOutput::StyledLut {
                style: &style,
                rgb_lut: &rgb_lut,
                return_mask: opts.return_mask,
            },
        )
        .and_then(GpuBboxResult::into_bytes)
    };

    match (spec.expr.as_ref(), &spec.alg) {
        (None, None) => render_styled(
            &GpuBboxBands::Single { cache_key, src },
            opts.rescale.unwrap_or((0.0, 255.0)),
            opts.colormap,
            true,
        ),
        (Some(prog), None) => {
            let mb_key = make_zarr_multiband_key_scalar(
                store_url,
                revision,
                array_path,
                selection,
                opts.unscale,
                built.lon_wrap_shift,
                opts.effective_nodata_scalar(),
                src,
            );
            render_styled(
                &GpuBboxBands::Expr {
                    cache_key: mb_key,
                    srcs: std::slice::from_ref(src),
                    prog,
                },
                opts.rescale.unwrap_or((0.0, 255.0)),
                opts.colormap,
                true,
            )
        }
        (
            None,
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
        ) if !matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) => {
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if !opts.colormap_explicit {
                default_cmap.unwrap_or(opts.colormap)
            } else {
                opts.colormap
            };
            render_styled(
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                opts.rescale.unwrap_or(*default_rescale),
                cmap,
                true,
            )
        }
        (
            None,
            Some(ZarrAlg::ShadedRelief {
                alg,
                default_rescale,
            }),
        ) if spec.custom_cmap.is_none() && spec.color_formula.is_none() => {
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if opts.colormap_explicit {
                opts.colormap
            } else {
                cogzilla_kernel::parse_catalog_name("terrain").unwrap_or(ColormapName::Viridis)
            };
            render_styled(
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                opts.rescale.unwrap_or(*default_rescale),
                cmap,
                false,
            )
        }
        (None, Some(ZarrAlg::TerrainRgb(alg))) if spec.color_formula.is_none() => gpu
            .try_render_bbox(
                coords,
                &GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm: *alg,
                },
                &GpuBboxOutput::StyledTerrain {
                    resample: opts.resample,
                    format: fmt,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes),
        _ => None,
    }
}

pub(crate) struct ZarrRectScalarTarget<'a> {
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub out_w: u32,
    pub out_h: u32,
    pub opts: &'a ZarrRenderOpts,
    pub spec: ZarrRenderSpec,
    pub mode_override: Option<ResampleMode>,
    pub gpu: Option<&'a dyn TemporalCubeGpu>,
}

pub(super) async fn read_scalar_grid<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    params: &ZarrRectCoordsParams<'_>,
    selection: &ZarrBandSelection,
    caps: &ZarrCaps,
    opts: &ZarrRenderOpts,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<(BuiltZarrRectCoords, GridBlocks), ZarrError> {
    let built = build_zarr_rect_coords(params)?.ok_or_else(|| ZarrError::OutOfBounds {
        detail: "requested bbox/tile lies outside Zarr dataset bounds".into(),
    })?;
    let blocks = ctx
        .read_grid_scalar(
            selection,
            &built,
            caps,
            opts.effective_nodata_scalar(),
            opts.unscale,
            gpu,
        )
        .await?;
    Ok((built, blocks))
}

pub(crate) async fn render_zarr_rect_scalar_with_ctx<Z: ZarrStore>(
    ctx: ZarrVarCtx<'_, Z>,
    target: ZarrRectScalarTarget<'_>,
    caps: &ZarrCaps,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let ZarrRectScalarTarget {
        geo,
        selection,
        dst_crs,
        dst_bounds,
        out_w,
        out_h,
        opts,
        mut spec,
        mode_override,
        gpu,
    } = target;
    spec.validate_expr()?;
    let mode = mode_override.unwrap_or(opts.resample);
    let expr_halo = spec.expr.as_ref().map_or(0, ExprProgram::halo_pixels);
    let alg_halo = alg_halo_pixels(spec.alg.as_ref(), dst_bounds, dst_crs, out_w, out_h);
    let halo = expr_halo + alg_halo;
    let (built, wb) = read_scalar_grid(
        ctx,
        &ZarrRectCoordsParams {
            dst_crs,
            dst_bounds,
            geo,
            out_w,
            out_h,
            halo,
            poly_mask: None,
            resample: mode,
        },
        selection,
        caps,
        opts,
        gpu,
    )
    .await?;
    let refs = wb.block_refs();
    let src = wb.source(&refs);

    let effective_cm = if matches!(spec.alg, Some(ZarrAlg::Speckle(_))) {
        Some(ComplexMode::Intensity)
    } else {
        opts.complex_mode
    };
    let plane = built.sample_plane_cpu(&src, mode, effective_cm);

    if expr_halo > 0
        && let Some(prog) = spec.expr.take()
    {
        let eval_w = (out_w as usize) + 2 * alg_halo;
        let eval_h = (out_h as usize) + 2 * alg_halo;
        let mut eval_out = vec![f32::NAN; eval_w * eval_h];
        super::ops::eval_spatial_expr(&prog, &plane, built.grid_w, built.grid_h, &mut eval_out);
        return Ok((eval_out, spec, alg_halo));
    }

    Ok((plane, spec, alg_halo))
}

/// Project after resampling Cartesian components, then evaluate validated
/// pointwise math. Even a constant expression inherits the source mask.
pub(super) fn sample_wide_scalar(
    grid: &BuiltZarrRectCoords,
    src: &BandSource<'_>,
    mode: ResampleMode,
    integer: bool,
    complex_mode: Option<ComplexMode>,
    expr: Option<&ExprProgram>,
) -> Vec<f64> {
    let projection = complex_mode.or_else(|| src.is_complex().then_some(ComplexMode::Amplitude));
    let mut plane = grid.sample_plane_cpu_f64_typed(src, mode, integer, projection);
    if let Some(prog) = expr {
        for value in &mut plane {
            if value.is_finite() {
                *value = prog.eval_f64(&[*value][..prog.used_bands.len()]);
            }
        }
    }
    plane
}

pub(crate) struct ZarrCoordsTarget<'a> {
    pub geo: &'a ZarrGeo,
    pub selection: &'a ZarrBandSelection,
    pub dst_crs: &'a CrsModel,
    pub dst_bounds: [f64; 4],
    pub dst_epsg: u16,
    pub out_w: u32,
    pub out_h: u32,
    pub poly_mask: Option<&'a PolygonMask>,
    pub opts: &'a ZarrRenderOpts,
    pub spec: &'a ZarrRenderSpec,
    pub fmt: OutputFormat,
}

pub(crate) async fn render_zarr_coords_with_ctx<Z: ZarrStore>(
    ctx: ZarrExecCtx<'_, Z>,
    target: &ZarrCoordsTarget<'_>,
    caps: &ZarrCaps,
) -> Result<(Bytes, crate::plan::RenderPath), ZarrError> {
    let sel_var = ctx.var.sel_var;
    let ZarrCoordsTarget {
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        poly_mask,
        opts,
        spec,
        fmt,
    } = *target;
    use crate::plan::RenderPath;
    spec.validate_expr()?;
    if fmt == OutputFormat::Png {
        cogzilla_kernel::png_fast::check_png_dimensions(out_w, out_h).map_err(|e| {
            ZarrError::InvalidSelection {
                detail: e.to_string(),
            }
        })?;
    }
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
    zarr_scientific_jxl_kind(sel_var.meta.dtype, opts, spec, fmt, selection.is_temporal())?;
    let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs,
        dst_bounds,
        geo,
        out_w,
        out_h,
        halo: 0,
        poly_mask,
        resample: opts.resample,
    })?
    else {
        return Err(ZarrError::OutOfBounds {
            detail: if poly_mask.is_some() {
                "GeoJSON feature does not intersect Zarr dataset bounds".into()
            } else {
                "requested bbox/tile lies outside Zarr dataset bounds".into()
            },
        });
    };

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && zarr_exact_int64_dtype(sel_var.meta, opts, spec, selection).is_some()
        && let ZarrBandSelection::Single(pinned) = selection
    {
        let exact_win = cogzilla_zarr::ChunkWindowRequest::new(
            &sel_var.store_prefix,
            sel_var.meta,
            built.wx0,
            built.wy0,
            built.wx1,
            built.wy1,
        )
        .with_slices(&sel_var.dims, pinned)
        .with_concurrency(16)
        .with_caps(*caps)
        .with_nodata_scalar(opts.effective_nodata_scalar())
        .read_chunk_window_exact_int64_with_probe(
            ctx.var.store,
            None,
            &crate::work::current_cancel_probe(),
        )
        .await?;
        ctx.var.caches.record_exact_int64_window_metrics(&exact_win);
        let plane =
            built
                .coords
                .sample_plane_cpu_exact_int64(&exact_win, built.grid_w, built.grid_h);
        return Ok((
            encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
                plane: &plane,
                out_w,
                out_h,
                dst_bounds,
                dst_epsg,
                return_mask: opts.return_mask,
                tiff_options: opts.tiff_options,
                fmt,
            }),
            RenderPath::FusedCpu,
        ));
    }

    let wb = ctx
        .var
        .read_grid_scalar(
            selection,
            &built,
            caps,
            opts.effective_nodata_scalar(),
            opts.unscale,
            ctx.temporal_gpu(),
        )
        .await?;
    let refs = wb.block_refs();
    let src = wb.source(&refs);

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && let Some(out_dtype) = zarr_wide_f64_dtype(sel_var.meta, opts, spec, selection)
    {
        let meta = sel_var.meta;
        let has_cf_unscale =
            opts.unscale && !meta.dtype.is_complex() && meta.scale_offset_f64().is_some();
        let cast_target = match spec.alg {
            Some(ZarrAlg::Cast { target }) => Some(target),
            _ => None,
        };
        let source_is_int = meta.dtype.storable_range().is_some()
            && !has_cf_unscale
            && spec.expr.is_none()
            && opts.complex_mode.is_none();
        let mut vals = sample_wide_scalar(
            &built,
            &src,
            opts.resample,
            source_is_int,
            opts.complex_mode,
            spec.expr.as_ref(),
        );
        if let Some(target) = cast_target {
            for v in &mut vals {
                *v = if v.is_finite() {
                    crate::array_type::astype_exact_f64(target, *v)
                } else {
                    f64::NAN
                };
            }
        }
        // Packed source nodata was applied on read and may collide with valid derived values
        // (e.g. `b1 - 7 == 0` when source nodata was `0`; #3393).
        let is_derived = has_cf_unscale
            || spec.expr.is_some()
            || opts.complex_mode.is_some()
            || cast_target.is_some();
        let eff_nodata = if is_derived {
            None
        } else {
            opts.nodata.or_else(|| meta.effective_nodata())
        };
        return Ok((
            encode_zarr_f64_plane(&ZarrF64EncodeParams {
                vals: &vals,
                out_w,
                out_h,
                dst_bounds,
                dst_epsg,
                out_dtype,
                nodata: eff_nodata,
                return_mask: opts.return_mask,
                tiff_options: opts.tiff_options,
                fmt,
            }),
            RenderPath::FusedCpu,
        ));
    }

    // Direct elevation codes must be quantized before reducing the sampled plane to f32.
    if let Some(ZarrAlg::TerrainRgb(alg)) = spec.alg
        && alg.is_terrain_rgb_encoding()
        && spec.expr.is_none()
        && src.has_f64_samples()
    {
        let elevations = built.sample_plane_cpu_f64(&src, opts.resample);
        let mut rgba = vec![0u8; elevations.len() * 4];
        crate::encode::paint_terrain_plane_rgba(
            &mut rgba,
            &elevations,
            None,
            alg,
            spec.color_formula.as_ref(),
        );
        return Ok((
            super::render_encode::encode_rgba_for_format(
                &rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt,
            ),
            RenderPath::FusedCpu,
        ));
    }

    if !src.is_complex()
        && let Some(gpu_bytes) = try_render_zarr_gpu_async(&ZarrGpuRenderParams {
            gpu: ctx.gpu,
            store_url: ctx.store_url,
            revision: ctx.revision,
            array_path: &sel_var.store_prefix,
            selection,
            built: &built,
            src: &src,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            opts,
            spec,
            fmt,
            src_dtype: sel_var.meta.dtype,
        })
        .await
    {
        ctx.record_gpu_dispatch();
        return Ok((gpu_bytes, RenderPath::Gpu));
    }

    let halo = if poly_mask.is_none() {
        alg_halo_pixels(spec.alg.as_ref(), dst_bounds, dst_crs, out_w, out_h)
    } else {
        0
    };
    let mode = opts.resample;
    let effective_cm = if matches!(spec.alg, Some(ZarrAlg::Speckle(_))) {
        Some(ComplexMode::Intensity)
    } else {
        opts.complex_mode
    };
    if halo > 0
        && let Some(halo_built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
            dst_crs,
            dst_bounds,
            geo,
            out_w,
            out_h,
            halo,
            poly_mask: None,
            resample: mode,
        })?
    {
        let plane = if built.skip_columns.is_none()
            && halo_built.wx0 >= built.wx0
            && halo_built.wy0 >= built.wy0
            && halo_built.wx1 <= built.wx1
            && halo_built.wy1 <= built.wy1
        {
            halo_built.sample_plane_cpu(&src, mode, effective_cm)
        } else {
            let wb_h = ctx
                .var
                .read_grid_scalar(
                    selection,
                    &halo_built,
                    caps,
                    opts.effective_nodata_scalar(),
                    opts.unscale,
                    ctx.temporal_gpu(),
                )
                .await?;
            let refs_h = wb_h.block_refs();
            let src_h = wb_h.source(&refs_h);
            halo_built.sample_plane_cpu(&src_h, mode, effective_cm)
        };
        return Ok((
            encode_zarr_plane_with_halo_typed(
                &plane,
                out_w,
                out_h,
                halo,
                dst_bounds,
                dst_epsg,
                opts,
                spec,
                fmt,
                sel_var.meta.dtype,
                selection.is_temporal(),
            )?,
            RenderPath::FusedCpu,
        ));
    }

    let plane = if built.native_footprint
        && mode == ResampleMode::Average
        && !selection.is_temporal()
        && sel_var.meta.dtype.storable_range().is_some()
        && src.scale_offset_f64().is_none()
    {
        super::grid_coords::native_footprint_plane(&src, built.grid_w, built.grid_h, mode, true)
    } else {
        built.sample_plane_cpu(&src, mode, effective_cm)
    };
    Ok((
        encode_zarr_plane_typed(
            &plane,
            out_w,
            out_h,
            dst_bounds,
            dst_epsg,
            opts,
            spec,
            fmt,
            sel_var.meta.dtype,
            selection.is_temporal(),
        )?,
        RenderPath::FusedCpu,
    ))
}

#[cfg(test)]
mod tests;
