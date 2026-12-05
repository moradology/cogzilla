//! Zarr selection, temporal reduction, GPU dispatch, and raster encoding pipeline.
//!
//! Pure library module decoupled from HTTP query parsing (`ZarrQuery` / `hyper`) and
//! generic over [`cogzilla_zarr::ZarrStore`]. Uses [`crate::algorithms::resolve_dem_spec`]
//! as the single authoritative DEM algorithm resolver (#848).

use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColormapName, DemAlgorithm, ExprProgram, OutputFormat, ResampleMode,
    SingleBandStyle,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_zarr::{SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo, ZarrStore};
use cogzilla_zonal::PolygonMask;

use crate::engine_stats::EngineStats;
use crate::gpu::{
    GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult, MultiBandSlabKey, SlabKey,
    ZarrGpuSourceKey,
};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::ctx::{ZarrExecCtx, ZarrVarCtx};
use crate::zarr::grid_coords::{
    BuiltZarrRectCoords, ZarrRectCoordsParams, build_zarr_rect_coords,
};

pub use super::render_encode::{
    ZarrExactInt64EncodeParams, ZarrF64EncodeParams, configure_band_source,
    encode_zarr_exact_int64_plane, encode_zarr_f64_plane, encode_zarr_npy, encode_zarr_plane_typed,
    encode_zarr_plane_with_halo_typed, encode_zarr_raw_tif, f32_plane_to_le_bytes,
    resolve_zarr_tif_dtype, zarr_exact_int64_dtype, zarr_wide_f64_dtype,
};
pub use super::selection::{
    ResolvedTemporalAxis, TemporalPlan, ZarrAlg, ZarrBandSelection, ZarrNonSpatialSliceParams,
    ZarrRenderOpts, ZarrRenderSpec, ZarrSelectionParams, ZarrWindowReadParams, coord_range_hint,
    effective_zarr_nodata, find_coord_meta, read_zarr_window, resolve_non_spatial_slices_parts,
    resolve_temporal_axis_and_slices, resolve_zarr_selection,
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

    if !matches!(
        fmt,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
    ) || !matches!(dst_epsg, 3857 | 4326)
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
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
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
            let def_r = if alg.to_db() { (-25.0, 0.0) } else { (0.0, 0.5) };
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
                ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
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
        color_formula: spec.color_formula.clone(),
        ortho: Default::default(),
    })
}

/// Returns `true` iff `validator` proves immutable snapshot / chunk-level freshness
/// (matching [`crate::zarr::cache::StoreFreshness::ImmutableSnapshot`], currently Icechunk
/// content-addressed snapshots prefixed with `"icechunk:"`).
///
/// Mutable Zarr stores (local filesystem, HTTP/S3, Kerchunk) only stamp hierarchy metadata or
/// a TTL generation, so individual chunks may be rewritten independently of `validator`;
/// returning `false` causes [`make_zarr_slab_key`] / [`make_zarr_multiband_key`] to return
/// `None` so requests still run on GPU without caching stale slabs.
pub(crate) fn zarr_validator_is_chunk_immutable(validator: &str) -> bool {
    validator
        .strip_prefix("icechunk:")
        .is_some_and(|rest| !rest.split('|').next().unwrap_or("").is_empty())
}

fn build_gpu_source_key<'a>(
    store_url: &'a str,
    validator: &'a str,
    array_path: &'a str,
    selection: &'a ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<f64>,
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
        store_validator: validator,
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
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<f64>,
    src: &BandSource<'_>,
) -> Option<SlabKey> {
    if !zarr_validator_is_chunk_immutable(validator) {
        return None;
    }
    let zkey = build_gpu_source_key(
        store_url,
        validator,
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
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    unscale: bool,
    lon_wrap_shift: bool,
    nodata_override: Option<f64>,
    src: &BandSource<'_>,
) -> Option<MultiBandSlabKey> {
    if !zarr_validator_is_chunk_immutable(validator) {
        return None;
    }
    let zkey = build_gpu_source_key(
        store_url,
        validator,
        array_path,
        selection,
        unscale,
        lon_wrap_shift,
        nodata_override,
    );
    GpuBackend::zarr_multiband_key(&zkey, &[1], std::slice::from_ref(src))
}

fn alg_halo_pixels(alg: Option<&ZarrAlg>, step_x: f64) -> usize {
    match alg {
        Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
            alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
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
    pub validator: &'a str,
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

pub fn try_render_zarr_gpu(params: &ZarrGpuRenderParams<'_>) -> Option<Bytes> {
    let ZarrGpuRenderParams {
        gpu,
        store_url,
        validator,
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
    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    if styled_tif {
        return None;
    }
    let coords = built
        .coords
        .as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key(
        store_url,
        validator,
        array_path,
        selection,
        opts.unscale,
        built.lon_wrap_shift,
        opts.nodata,
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let (raw_dx, raw_dy) = super::render_encode::zarr_ground_meters_dxy(
            dst_bounds, dst_epsg, out_w, out_h, false, 1e-12,
        );
        let eff_alg = alg.resolve_for_pixel_size(0.5 * (raw_dx + raw_dy));
        let (dx, dy) = super::render_encode::zarr_ground_meters_dxy(
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            eff_alg.uses_ground_meters(),
            1e-9,
        );
        (eff_alg, dx as f32, dy as f32)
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
                let mb_key = make_zarr_multiband_key(
                    store_url,
                    validator,
                    array_path,
                    selection,
                    opts.unscale,
                    built.lon_wrap_shift,
                    opts.nodata,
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
                let kind = resolve_zarr_tif_dtype(
                    src_dtype,
                    opts,
                    Some(spec),
                    selection.is_temporal(),
                );
                encode_zarr_raw_tif(&raw_opt, out_w, out_h, dst_bounds, dst_epsg, opts, kind)
            }
            OutputFormat::Npy => {
                let plane: Vec<f32> = raw_opt
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                encode_zarr_npy(&plane, out_w, out_h, opts.return_mask)
            }
            _ => unreachable!(),
        });
    }

    if !matches!(
        fmt,
        OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba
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
            let mb_key = make_zarr_multiband_key(
                store_url,
                validator,
                array_path,
                selection,
                opts.unscale,
                built.lon_wrap_shift,
                opts.nodata,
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
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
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

/// Parameters for [`render_zarr_rect_scalar_plane`].
pub struct ZarrRectScalarParams<'a, Z: ZarrStore> {
    pub store: &'a Z,
    pub caches: &'a ZarrCaches,
    pub sel_var: &'a SelectedVariable<'a>,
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

impl<Z: ZarrStore> std::fmt::Debug for ZarrRectScalarParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrRectScalarParams")
            .field("out_w", &self.out_w)
            .field("out_h", &self.out_h)
            .finish_non_exhaustive()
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

pub async fn render_zarr_rect_scalar_plane<Z: ZarrStore>(
    params: ZarrRectScalarParams<'_, Z>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let caps = ZarrCaps::from_env();
    let ctx = ZarrVarCtx::new(params.store, params.caches, params.sel_var);
    render_zarr_rect_scalar_with_ctx(
        ctx,
        ZarrRectScalarTarget {
            geo: params.geo,
            selection: params.selection,
            dst_crs: params.dst_crs,
            dst_bounds: params.dst_bounds,
            out_w: params.out_w,
            out_h: params.out_h,
            opts: params.opts,
            spec: params.spec,
            mode_override: params.mode_override,
            gpu: params.gpu,
        },
        &caps,
    )
    .await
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
    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);

    let mode = mode_override.unwrap_or(opts.resample);
    let expr_halo = spec.expr.as_ref().map_or(0, ExprProgram::halo_pixels);
    let alg_halo = alg_halo_pixels(spec.alg.as_ref(), step_x);
    let halo = expr_halo + alg_halo;
    let Some(built) = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs,
        dst_bounds,
        geo,
        out_w,
        out_h,
        halo,
        poly_mask: None,
        resample: mode,
    })?
    else {
        return Err(ZarrError::NotFound {
            key: "requested bbox/tile lies outside Zarr dataset bounds".into(),
        });
    };

    let wb = ctx
        .read_window(
            selection,
            (built.wx0, built.wy0, built.wx1, built.wy1),
            16,
            caps,
            opts.nodata,
            opts.unscale,
            gpu,
        )
        .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        ctx.sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    );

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
        prog.eval_plane_with_halo(&[&plane], built.grid_w, built.grid_h, &mut eval_out);
        return Ok((eval_out, spec, alg_halo));
    }

    Ok((plane, spec, alg_halo))
}

/// Parameters for coordinate-based Zarr raster rendering.
pub struct ZarrCoordsRenderParams<'a, Z: ZarrStore> {
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub caches: &'a ZarrCaches,
    pub store_url: &'a str,
    pub validator: &'a str,
    pub store: &'a Z,
    pub sel_var: &'a SelectedVariable<'a>,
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

impl<Z: ZarrStore> std::fmt::Debug for ZarrCoordsRenderParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrCoordsRenderParams")
            .field("store_url", &self.store_url)
            .field("out_w", &self.out_w)
            .field("out_h", &self.out_h)
            .finish_non_exhaustive()
    }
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

#[cfg(test)]
pub(crate) async fn render_zarr_coords_to_bytes_with_path<Z: ZarrStore>(
    params: &ZarrCoordsRenderParams<'_, Z>,
) -> Result<(Bytes, crate::plan::RenderPath), ZarrError> {
    let caps = ZarrCaps::from_env();
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(params.store, params.caches, params.sel_var),
        params.gpu,
        params.stats,
        params.store_url,
        params.validator,
    );
    render_zarr_coords_with_ctx(
        ctx,
        &ZarrCoordsTarget {
            geo: params.geo,
            selection: params.selection,
            dst_crs: params.dst_crs,
            dst_bounds: params.dst_bounds,
            dst_epsg: params.dst_epsg,
            out_w: params.out_w,
            out_h: params.out_h,
            poly_mask: params.poly_mask,
            opts: params.opts,
            spec: params.spec,
            fmt: params.fmt,
        },
        &caps,
    )
    .await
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
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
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
        .read_chunk_window_exact_int64(ctx.var.store, opts.nodata)
        .await?;
        ctx.var.caches.record_exact_int64_window_metrics(&exact_win);
        let plane = built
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
        .read_window(
            selection,
            (built.wx0, built.wy0, built.wx1, built.wy1),
            16,
            caps,
            opts.nodata,
            opts.unscale,
        )
        .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    );

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && let Some(out_dtype) = zarr_wide_f64_dtype(sel_var.meta, opts, spec, selection)
    {
        let vals = built.sample_plane_cpu_f64(&src, opts.resample);
        let eff_nodata = opts.nodata.or_else(|| sel_var.meta.effective_nodata());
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

    if !src.is_complex()
        && let Some(gpu_bytes) = try_render_zarr_gpu(&ZarrGpuRenderParams {
            gpu: ctx.gpu,
            store_url: ctx.store_url,
            validator: ctx.validator,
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
    {
        ctx.record_gpu_dispatch();
        return Ok((gpu_bytes, RenderPath::Gpu));
    }

    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);
    let halo = if poly_mask.is_none() {
        alg_halo_pixels(spec.alg.as_ref(), step_x)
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
        let plane = if halo_built.wx0 >= built.wx0
            && halo_built.wy0 >= built.wy0
            && halo_built.wx1 <= built.wx1
            && halo_built.wy1 <= built.wy1
        {
            halo_built.sample_plane_cpu(&src, mode, effective_cm)
        } else {
            let wb_h = ctx
                .read_window(
                    selection,
                    (halo_built.wx0, halo_built.wy0, halo_built.wx1, halo_built.wy1),
                    16,
                    caps,
                    opts.nodata,
                    opts.unscale,
                )
                .await?;
            let refs_h = wb_h.block_refs();
            let src_h = configure_band_source(
                &wb_h,
                &refs_h,
                sel_var.meta.dtype,
                opts.unscale,
                opts.nodata,
                selection,
            );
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
            ),
            RenderPath::FusedCpu,
        ));
    }

    let plane = built.sample_plane_cpu(&src, mode, effective_cm);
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
        ),
        RenderPath::FusedCpu,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::SampleType;
    use cogzilla_zarr::{ArrayMeta, MemoryStore, ZarrHierarchy, resolve_geo, select_variable};

    fn parse_npy_header_and_body(npy: &[u8]) -> (&str, &[u8]) {
        assert_eq!(&npy[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let hdr = std::str::from_utf8(&npy[10..10 + hlen]).unwrap();
        (hdr, &npy[10 + hlen..])
    }

    fn build_2x2_v3_store(dtype_str: &str, fill_json: &str, raw_chunk: Vec<u8>) -> MemoryStore {
        let mut store = MemoryStore::new();
        store.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.to_vec(),
        );
        let var_json = format!(
            r#"{{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2],
                "data_type": "{dtype_str}",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [2, 2]}}}},
                "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
                "fill_value": {fill_json},
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                "dimension_names": ["y", "x"],
                "attributes": {{"_FillValue": {fill_json}}}
            }}"#
        );
        store.insert("data/zarr.json", var_json.into_bytes());
        store.insert("data/c/0/0", raw_chunk);

        let y_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"],
            "attributes": {"standard_name": "latitude", "units": "degrees_north"}
        }"#;
        store.insert("y/zarr.json", y_json.to_vec());
        store.insert(
            "y/c/0",
            [1.5f64, 0.5f64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );

        let x_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["x"],
            "attributes": {"standard_name": "longitude", "units": "degrees_east"}
        }"#;
        store.insert("x/zarr.json", x_json.to_vec());
        store.insert(
            "x/c/0",
            [0.5f64, 1.5f64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );

        store
    }

    #[tokio::test]
    async fn zarr_uint64_nearest_preview_npy_and_tif_are_bit_exact() {
        let samples: [u64; 4] = [
            9_007_199_254_740_992,
            9_007_199_254_740_993,
            9_007_199_254_740_995,
            u64::MAX,
        ];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let store = build_2x2_v3_store("uint64", "9007199254740992", raw);

        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("data")).unwrap();
        let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
        let dst_crs = CrsModel::from_epsg(4326).unwrap();
        let dst_bounds = [0.0, 0.0, 2.0, 2.0];
        let caches = ZarrCaches::new();
        let selection = ZarrBandSelection::Single(vec![]);
        let spec = ZarrRenderSpec::default();

        for return_mask in [true, false] {
            let opts = ZarrRenderOpts {
                resample: ResampleMode::Nearest,
                return_mask,
                ..ZarrRenderOpts::default()
            };

            // 1. NPY output
            let (npy, _) = render_zarr_coords_to_bytes_with_path(&ZarrCoordsRenderParams {
                gpu: None,
                stats: None,
                caches: &caches,
                store_url: "mem://u64",
                validator: "v1",
                store: &store,
                sel_var: &sel_var,
                geo: &geo,
                selection: &selection,
                dst_crs: &dst_crs,
                dst_bounds,
                dst_epsg: 4326,
                out_w: 2,
                out_h: 2,
                poly_mask: None,
                opts: &opts,
                spec: &spec,
                fmt: OutputFormat::Npy,
            })
            .await
            .unwrap();

            let (hdr, body) = parse_npy_header_and_body(&npy);
            assert!(hdr.contains("'descr': '<u8'"), "unexpected header: {hdr}");
            let expected_shape = if return_mask { "(2, 2, 2)" } else { "(1, 2, 2)" };
            assert!(
                hdr.contains(expected_shape),
                "expected shape {expected_shape}, got {hdr}"
            );
            let words: Vec<u64> = body
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                &words[..4],
                &[0, 9_007_199_254_740_993, 9_007_199_254_740_995, u64::MAX]
            );
            if return_mask {
                assert_eq!(&words[4..8], &[0, u64::MAX, u64::MAX, u64::MAX]);
            }

            // 2. GeoTIFF output
            let (tif, _) = render_zarr_coords_to_bytes_with_path(&ZarrCoordsRenderParams {
                gpu: None,
                stats: None,
                caches: &caches,
                store_url: "mem://u64",
                validator: "v1",
                store: &store,
                sel_var: &sel_var,
                geo: &geo,
                selection: &selection,
                dst_crs: &dst_crs,
                dst_bounds,
                dst_epsg: 4326,
                out_w: 2,
                out_h: 2,
                poly_mask: None,
                opts: &opts,
                spec: &spec,
                fmt: OutputFormat::RawF32,
            })
            .await
            .unwrap();

            let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
            let ifd = &cog.ifds[0];
            assert_eq!(ifd.sample_type, SampleType::Uint64);
            assert_eq!(ifd.samples_per_pixel, 1);
            assert!(ifd.extra_samples.is_empty());
            let (off0, len0) = ifd.tile_byte_range(0, 0, 0).unwrap();
            let s0 = off0 as usize;
            let band0: Vec<u64> = tif[s0..s0 + len0 as usize]
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                band0,
                vec![0, 9_007_199_254_740_993, 9_007_199_254_740_995, u64::MAX]
            );
            if return_mask {
                let mask_ifd = ifd.mask_ifd.as_ref().expect("Uint64 internal mask IFD");
                let moff = mask_ifd.tile_offsets[0] as usize;
                let mlen = mask_ifd.tile_byte_counts[0] as usize;
                let mask = cogzilla_codec::decode_mask_tile_rows(
                    &tif[moff..moff + mlen],
                    &mask_ifd.layout,
                    2,
                )
                .unwrap();
                assert_eq!(mask, vec![0, 255, 255, 255]);
            } else {
                assert!(ifd.mask_ifd.is_none());
            }
        }
    }

    #[tokio::test]
    async fn zarr_int64_nearest_preview_npy_and_tif_are_bit_exact() {
        let samples: [i64; 4] = [
            -9_007_199_254_740_992,
            -9_007_199_254_740_993,
            -9_007_199_254_740_995,
            i64::MAX,
        ];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let store = build_2x2_v3_store("int64", "-9007199254740992", raw);

        let hier = ZarrHierarchy::open(&store).await.unwrap();
        let group = hier.group(None).unwrap();
        let sel_var = select_variable(&hier, None, Some("data")).unwrap();
        let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
        let dst_crs = CrsModel::from_epsg(4326).unwrap();
        let dst_bounds = [0.0, 0.0, 2.0, 2.0];
        let caches = ZarrCaches::new();
        let selection = ZarrBandSelection::Single(vec![]);
        let spec = ZarrRenderSpec::default();
        let opts = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            return_mask: true,
            ..ZarrRenderOpts::default()
        };

        // 1. NPY output
        let (npy, _) = render_zarr_coords_to_bytes_with_path(&ZarrCoordsRenderParams {
            gpu: None,
            stats: None,
            caches: &caches,
            store_url: "mem://i64",
            validator: "v1",
            store: &store,
            sel_var: &sel_var,
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &opts,
            spec: &spec,
            fmt: OutputFormat::Npy,
        })
        .await
        .unwrap();

        let (hdr, body) = parse_npy_header_and_body(&npy);
        assert!(hdr.contains("'descr': '<i8'"), "unexpected header: {hdr}");
        assert!(hdr.contains("(2, 2, 2)"), "unexpected shape: {hdr}");
        let words: Vec<i64> = body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            &words[..4],
            &[0, -9_007_199_254_740_993, -9_007_199_254_740_995, i64::MAX]
        );
        assert_eq!(&words[4..8], &[i64::MIN, i64::MAX, i64::MAX, i64::MAX]);

        // 2. GeoTIFF output
        let (tif, _) = render_zarr_coords_to_bytes_with_path(&ZarrCoordsRenderParams {
            gpu: None,
            stats: None,
            caches: &caches,
            store_url: "mem://i64",
            validator: "v1",
            store: &store,
            sel_var: &sel_var,
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &opts,
            spec: &spec,
            fmt: OutputFormat::RawF32,
        })
        .await
        .unwrap();

        let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
        let ifd = &cog.ifds[0];
        assert_eq!(ifd.sample_type, SampleType::Int64);
        assert_eq!(ifd.samples_per_pixel, 1);
        assert!(ifd.extra_samples.is_empty());
        let (off0, len0) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let s0 = off0 as usize;
        let band0: Vec<i64> = tif[s0..s0 + len0 as usize]
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            band0,
            vec![0, -9_007_199_254_740_993, -9_007_199_254_740_995, i64::MAX]
        );
        let mask_ifd = ifd.mask_ifd.as_ref().expect("Int64 internal mask IFD");
        let moff = mask_ifd.tile_offsets[0] as usize;
        let mlen = mask_ifd.tile_byte_counts[0] as usize;
        let mask = cogzilla_codec::decode_mask_tile_rows(
            &tif[moff..moff + mlen],
            &mask_ifd.layout,
            2,
        )
        .unwrap();
        assert_eq!(mask, vec![0, 255, 255, 255]);
    }

    #[test]
    fn zarr_exact_int64_dtype_guards_non_nearest_and_styled_requests() {
        let meta = ArrayMeta::from_v3(
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2],
                "data_type": "int64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": {"scale_factor": 2.0, "add_offset": 1.0}
            }"#,
        )
        .unwrap();
        let sel = ZarrBandSelection::Single(vec![]);
        let spec = ZarrRenderSpec::default();

        let nearest = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            ..ZarrRenderOpts::default()
        };
        assert_eq!(zarr_exact_int64_dtype(&meta, &nearest, &spec, &sel), Some(SampleType::Int64));

        let bilinear = ZarrRenderOpts {
            resample: ResampleMode::Bilinear,
            ..ZarrRenderOpts::default()
        };
        assert_eq!(zarr_exact_int64_dtype(&meta, &bilinear, &spec, &sel), None);

        let unscaled = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            unscale: true,
            ..ZarrRenderOpts::default()
        };
        assert_eq!(zarr_exact_int64_dtype(&meta, &unscaled, &spec, &sel), None);

        let styled = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            rescale: Some((0.0, 100.0)),
            ..ZarrRenderOpts::default()
        };
        assert_eq!(zarr_exact_int64_dtype(&meta, &styled, &spec, &sel), None);
    }

    #[test]
    fn zarr_gpu_source_key_preserves_temporal_pinned_params_and_freshness_guard() {
        use cogzilla_raster::TemporalOp;
        use cogzilla_zarr::{TemporalParams, TemporalSlice};

        let slices = vec![
            TemporalSlice {
                slice_idx: 0,
                t_val: 0.0,
                is_last: false,
            },
            TemporalSlice {
                slice_idx: 1,
                t_val: 1.0,
                is_last: true,
            },
        ];
        let plan_a = TemporalPlan {
            op: TemporalOp::Mean,
            params: TemporalParams::default(),
            time_axis: 0,
            pinned: vec![(1, 0)],
            slices: slices.clone(),
        };
        let plan_b = TemporalPlan {
            pinned: vec![(1, 2)],
            ..plan_a.clone()
        };
        let sel_a = ZarrBandSelection::Temporal(plan_a);
        let sel_b = ZarrBandSelection::Temporal(plan_b);

        let key_a = build_gpu_source_key(
            "s3://bucket/cube.zarr",
            "icechunk:snap-001|cfg-v1",
            "temp",
            &sel_a,
            true,
            false,
            None,
        );
        let key_b = build_gpu_source_key(
            "s3://bucket/cube.zarr",
            "icechunk:snap-001|cfg-v1",
            "temp",
            &sel_b,
            true,
            false,
            None,
        );
        assert_eq!(key_a.pinned_slices, &[(1, 0)]);
        assert_eq!(key_b.pinned_slices, &[(1, 2)]);
        assert_eq!(key_a.temporal_axis, Some(0));
        assert_eq!(key_a.temporal_op, Some(TemporalOp::Mean));
        assert_eq!(key_a.temporal_params, Some(TemporalParams::default()));
        assert!(key_a.unscale);

        let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = vec![None];
        let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blocks);

        // Mutable Zarr stores lacking immutable snapshot / chunk-level freshness evidence
        // must return None so GPU renders bypass the persistent slab cache.
        for mutable_validator in [
            "",
            "fs:none",
            "fs:zarr.json:100:1",
            "e:\"abc\"#mgen:1",
            "icechunk:",
            "icechunk:|cfg-v1",
        ] {
            assert!(
                make_zarr_slab_key(
                    "file:///tmp/mutable.zarr",
                    mutable_validator,
                    "temp",
                    &sel_a,
                    false,
                    false,
                    None,
                    &src,
                )
                .is_none(),
                "mutable validator {mutable_validator:?} must not produce a SlabKey"
            );
            assert!(
                make_zarr_multiband_key(
                    "file:///tmp/mutable.zarr",
                    mutable_validator,
                    "temp",
                    &sel_a,
                    false,
                    false,
                    None,
                    &src,
                )
                .is_none(),
                "mutable validator {mutable_validator:?} must not produce a MultiBandSlabKey"
            );
        }

        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        {
            let imm = "icechunk:snap-001|cfg-v1";
            let k_a = make_zarr_slab_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_a,
                true,
                false,
                None,
                &src,
            )
            .expect("immutable snapshot produces SlabKey");
            let k_b = make_zarr_slab_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_b,
                true,
                false,
                None,
                &src,
            )
            .expect("immutable snapshot produces SlabKey");
            assert_ne!(
                k_a, k_b,
                "temporal reductions with different plan.pinned must have distinct GPU SlabKeys"
            );

            let mb_a = make_zarr_multiband_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_a,
                true,
                false,
                None,
                &src,
            )
            .expect("immutable snapshot produces MultiBandSlabKey");
            let mb_b = make_zarr_multiband_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_b,
                true,
                false,
                None,
                &src,
            )
            .expect("immutable snapshot produces MultiBandSlabKey");
            assert_ne!(
                mb_a, mb_b,
                "temporal reductions with different plan.pinned must have distinct MultiBandSlabKeys"
            );

            // Different unscale / time_axis / reduction params also produce distinct keys.
            let k_no_unscale = make_zarr_slab_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_a,
                false,
                false,
                None,
                &src,
            )
            .unwrap();
            assert_ne!(k_a, k_no_unscale);

            let sel_axis1 = ZarrBandSelection::Temporal(TemporalPlan {
                op: TemporalOp::Mean,
                params: TemporalParams::default(),
                time_axis: 1,
                pinned: vec![(1, 0)],
                slices: slices.clone(),
            });
            let k_axis1 = make_zarr_slab_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_axis1,
                true,
                false,
                None,
                &src,
            )
            .unwrap();
            assert_ne!(k_a, k_axis1);

            let sel_thresh = ZarrBandSelection::Temporal(TemporalPlan {
                op: TemporalOp::Mean,
                params: TemporalParams {
                    threshold: Some(25.0),
                    ..TemporalParams::default()
                },
                time_axis: 0,
                pinned: vec![(1, 0)],
                slices,
            });
            let k_thresh = make_zarr_slab_key(
                "s3://bucket/cube.zarr",
                imm,
                "temp",
                &sel_thresh,
                true,
                false,
                None,
                &src,
            )
            .unwrap();
            assert_ne!(k_a, k_thresh);
        }
    }

    #[test]
    fn try_build_zarr_render_plan_handles_formats_epsg_and_complex_flag() {
        let opts = ZarrRenderOpts::default();
        let spec = ZarrRenderSpec::default();

        assert!(try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Npy, 3857).is_none());
        assert!(try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Png, 32610).is_none());

        let single = try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Png, 3857).unwrap();
        assert!(matches!(
            single.style,
            crate::plan::RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 255.0), .. }
        ));

        let complex = try_build_zarr_render_plan(&opts, &spec, true, OutputFormat::Png, 4326).unwrap();
        assert!(matches!(
            complex.style,
            crate::plan::RenderStyle::Complex { mode: ComplexMode::Amplitude, .. }
        ));

        // When both a point-wise expression and complex_mode are set, RenderStyle::ExprVm cannot
        // apply complex_mode, so try_build_zarr_render_plan returns None to fall back to render_rect.
        let opts_cm = ZarrRenderOpts {
            complex_mode: Some(ComplexMode::Imag),
            ..ZarrRenderOpts::default()
        };
        let spec_expr = ZarrRenderSpec {
            expr: Some(ExprProgram::compile("b1 * 2").unwrap()),
            ..ZarrRenderSpec::default()
        };
        assert!(
            try_build_zarr_render_plan(&opts_cm, &spec_expr, true, OutputFormat::Png, 3857)
                .is_none()
        );

        // Spatial expressions (e.g. focal_mean) must NOT fall back to per-pixel render_rect
        // where spatial ops evaluate to all-NaN.
        let spec_spatial = ZarrRenderSpec {
            expr: Some(ExprProgram::compile("focal_mean(b1, 3)").unwrap()),
            ..ZarrRenderSpec::default()
        };
        assert!(
            try_build_zarr_render_plan(&opts_cm, &spec_spatial, true, OutputFormat::Png, 3857)
                .is_some()
        );
    }
}
