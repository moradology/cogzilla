//! Zarr selection, temporal reduction, GPU dispatch, and raster encoding pipeline.
//!
//! Pure library module decoupled from HTTP query parsing (`ZarrQuery` / `hyper`) and
//! generic over [`cogzilla_zarr::ZarrStore`]. Uses [`crate::algorithms::resolve_dem_spec`]
//! as the single authoritative DEM algorithm resolver (#848).

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_tiff::geotiff::encode_geotiff_f32_with_options;
use cogzilla_kernel::{
    BandSource, ColormapName, DemAlgorithm, ExprProgram, OutputFormat, ResampleMode,
    SingleBandStyle,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrGeo, ZarrStore};
use cogzilla_zonal::PolygonMask;

use crate::engine_stats::EngineStats;
use crate::gpu::{
    GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult, MultiBandSlabKey, SlabKey,
    ZarrGpuSourceKey,
};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid_coords::{
    BuiltZarrRectCoords, ZarrRectCoordsParams, build_zarr_rect_coords,
};

pub use super::render_encode::{
    ZarrF64EncodeParams, configure_band_source, encode_zarr_f64_plane, encode_zarr_npy,
    encode_zarr_plane_typed, encode_zarr_plane_with_halo_typed, encode_zarr_raw_tif,
    f32_plane_to_le_bytes, resolve_zarr_tif_dtype, zarr_wide_f64_dtype,
};
pub use super::selection::{
    ResolvedTemporalAxis, TemporalPlan, ZarrAlg, ZarrBandSelection, ZarrNonSpatialSliceParams,
    ZarrRenderOpts, ZarrRenderSpec, ZarrSelectionParams, ZarrWindowReadParams, coord_range_hint,
    effective_zarr_nodata, find_coord_meta, read_zarr_window, resolve_non_spatial_slices_parts,
    resolve_temporal_axis_and_slices, resolve_zarr_selection,
};

fn build_gpu_source_key<'a>(
    store_url: &'a str,
    validator: &'a str,
    array_path: &'a str,
    selection: &'a ZarrBandSelection,
    lon_wrap_shift: bool,
) -> ZarrGpuSourceKey<'a> {
    let (pinned_slices, temporal_op, temporal_slices) = match selection {
        ZarrBandSelection::Single(p) => (p.as_slice(), None, &[][..]),
        ZarrBandSelection::Temporal(plan) => (&[][..], Some(plan.op), plan.slices.as_slice()),
    };
    ZarrGpuSourceKey {
        store_url,
        store_validator: validator,
        array_path,
        pinned_slices,
        temporal_op,
        temporal_slices,
        lon_wrap_shift: u32::from(lon_wrap_shift),
    }
}

pub fn make_zarr_slab_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &BandSource<'_>,
) -> Option<SlabKey> {
    let zkey = build_gpu_source_key(store_url, validator, array_path, selection, lon_wrap_shift);
    GpuBackend::zarr_slab_key(&zkey, 0, src)
}

pub fn make_zarr_multiband_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &BandSource<'_>,
) -> Option<MultiBandSlabKey> {
    let zkey = build_gpu_source_key(store_url, validator, array_path, selection, lon_wrap_shift);
    GpuBackend::zarr_multiband_key(&zkey, &[1], std::slice::from_ref(src))
}

fn alg_halo_pixels(alg: Option<&ZarrAlg>, step_x: f64) -> usize {
    match alg {
        Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
            alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
        }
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
    } = *params;
    let gpu = gpu?;
    let coords = built
        .coords
        .as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key(
        store_url,
        validator,
        array_path,
        selection,
        built.lon_wrap_shift,
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
            .abs()
            .max(1e-12);
        let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
            .abs()
            .max(1e-12);
        let eff_alg = alg.resolve_for_pixel_size(0.5 * (dx + dy));
        if matches!(eff_alg, DemAlgorithm::Curvature { .. })
            && CrsModel::from_epsg(dst_epsg).is_ok_and(|c| c.is_geographic())
        {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
            dx = (dx * mx).max(1e-9);
            dy = (dy * my).max(1e-9);
        }
        (eff_alg, dx as f32, dy as f32)
    };

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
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
                    built.lon_wrap_shift,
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
            OutputFormat::RawF32 => encode_geotiff_f32_with_options(
                out_w,
                out_h,
                &raw_opt,
                dst_bounds,
                dst_epsg,
                opts.return_mask,
                opts.tiff_options,
            ),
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
                built.lon_wrap_shift,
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

pub async fn render_zarr_rect_scalar_plane<Z: ZarrStore>(
    params: ZarrRectScalarParams<'_, Z>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let ZarrRectScalarParams {
        store,
        caches,
        sel_var,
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
    } = params;
    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);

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
    })?
    else {
        return Err(ZarrError::NotFound {
            key: "requested bbox/tile lies outside Zarr dataset bounds".into(),
        });
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window(&ZarrWindowReadParams {
        store,
        caches,
        sel_var,
        selection,
        x0: built.wx0,
        y0: built.wy0,
        x1: built.wx1,
        y1: built.wy1,
        max_concurrency: 16,
        caps: &caps,
        nodata: opts.nodata,
        unscale: opts.unscale,
        gpu,
    })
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

    let mode = mode_override.unwrap_or(opts.resample);
    let effective_cm = if matches!(spec.alg, Some(ZarrAlg::Speckle(_))) {
        Some(ComplexMode::Intensity)
    } else {
        opts.complex_mode
    };
    let plane = built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, mode, effective_cm);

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

/// Parameters for [`render_zarr_coords_to_bytes`] and [`render_zarr_coords_to_bytes_with_path`].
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

pub async fn render_zarr_coords_to_bytes<Z: ZarrStore>(
    params: &ZarrCoordsRenderParams<'_, Z>,
) -> Result<Bytes, ZarrError> {
    Ok(render_zarr_coords_to_bytes_with_path(params).await?.0)
}

pub(crate) async fn render_zarr_coords_to_bytes_with_path<Z: ZarrStore>(
    params: &ZarrCoordsRenderParams<'_, Z>,
) -> Result<(Bytes, crate::plan::RenderPath), ZarrError> {
    let ZarrCoordsRenderParams {
        gpu,
        stats,
        caches,
        store_url,
        validator,
        store,
        sel_var,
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
    } = *params;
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
    })?
    else {
        return Err(ZarrError::NotFound {
            key: if poly_mask.is_some() {
                "GeoJSON feature does not intersect Zarr dataset bounds".into()
            } else {
                "requested bbox/tile lies outside Zarr dataset bounds".into()
            },
        });
    };

    let caps = ZarrCaps::from_env();
    let temporal_gpu = gpu.and_then(|g| g.temporal_cube_gpu());
    let wb = read_zarr_window(&ZarrWindowReadParams {
        store,
        caches,
        sel_var,
        selection,
        x0: built.wx0,
        y0: built.wy0,
        x1: built.wx1,
        y1: built.wy1,
        max_concurrency: 16,
        caps: &caps,
        nodata: opts.nodata,
        unscale: opts.unscale,
        gpu: temporal_gpu,
    })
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
        && let Some(out_dtype) = zarr_wide_f64_dtype(sel_var.meta, opts, selection)
    {
        let vals =
            built
                .coords
                .sample_plane_cpu_f64(&src, built.grid_w, built.grid_h, opts.resample);
        return Ok((
            encode_zarr_f64_plane(&ZarrF64EncodeParams {
                vals: &vals,
                out_w,
                out_h,
                dst_bounds,
                dst_epsg,
                out_dtype,
                return_mask: opts.return_mask,
                tiff_options: opts.tiff_options,
                fmt,
            }),
            RenderPath::FusedCpu,
        ));
    }

    if !src.is_complex()
        && let Some(gpu_bytes) = try_render_zarr_gpu(&ZarrGpuRenderParams {
            gpu,
            store_url,
            validator,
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
        })
    {
        if let Some(st) = stats {
            st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        }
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
        })?
    {
        let plane = if halo_built.wx0 >= built.wx0
            && halo_built.wy0 >= built.wy0
            && halo_built.wx1 <= built.wx1
            && halo_built.wy1 <= built.wy1
        {
            halo_built.coords.sample_plane_cpu(
                &src,
                halo_built.grid_w,
                halo_built.grid_h,
                mode,
                effective_cm,
            )
        } else {
            let wb_h = read_zarr_window(&ZarrWindowReadParams {
                store,
                caches,
                sel_var,
                selection,
                x0: halo_built.wx0,
                y0: halo_built.wy0,
                x1: halo_built.wx1,
                y1: halo_built.wy1,
                max_concurrency: 16,
                caps: &caps,
                nodata: opts.nodata,
                unscale: opts.unscale,
                gpu: temporal_gpu,
            })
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
            halo_built.coords.sample_plane_cpu(
                &src_h,
                halo_built.grid_w,
                halo_built.grid_h,
                mode,
                effective_cm,
            )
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

    let plane = built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, mode, effective_cm);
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
