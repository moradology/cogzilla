//! IFD selection and top-level bbox/preview render orchestration.

use std::sync::Arc;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::plan::RenderStyle;
use crate::error::TilerError;

use crate::exact_f64::{ExactF64RenderRequest, render_exact_f64_array_with_ortho};
use super::geom::{BboxGridGeomParams, build_bbox_grid_geom};
use super::grid::validate_multi_cog_grid;
use super::render::{BboxRenderOutput, BboxResolvedRender, render_bbox_with_geom};

/// Zero-overhead borrowed parameter bundle for bbox/preview renders.
#[derive(Debug, Copy, Clone)]
pub struct BboxRenderRequest<'a> {
    /// Target bounding box in `dst_crs` (or WGS84 when `native_preview` is `true`).
    pub bbox: [f64; 4],
    /// Destination coordinate reference system.
    pub dst_crs: &'a cogzilla_proj::CrsModel,
    /// When `true`, render directly in native pixel space without CRS reprojection.
    pub native_preview: bool,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon/line/point mask in `dst_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Band/expression/algorithm rendering style.
    pub style: &'a RenderStyle,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Encoded output format.
    pub format: OutputFormat,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Optional custom colormap lookup table.
    pub custom_lut: Option<&'a CustomColormap>,
    /// Optional color formula applied to RGBA output.
    pub color_formula: Option<&'a ColorFormula>,
    /// Whether to preserve an alpha channel in encoded raster output.
    pub return_mask: bool,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Orthorectification options (RPC00B height / DEM).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Render a single-COG or already-validated same-grid multi-COG bbox directly without
/// dispatching to `stac::multi_asset` mixed-grid compositing.
pub(crate) async fn render_same_grid_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    match Box::pin(render_bbox_core_with_ortho_inner(engine, cogs, *req, None, true)).await? {
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

/// Same as [`render_same_grid_bbox_with_ortho`], but skips per-call working-memory reservation
/// because the parent multi-asset request already reserved the aggregate budget upfront (#1759).
pub(crate) async fn render_same_grid_bbox_preleased<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    match Box::pin(render_bbox_core_with_ortho_inner(engine, cogs, *req, None, false)).await? {
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

/// Reserve aggregate working memory once at the request level for a multi-asset render
/// holding `n_planes` `f32` planes of `(w, h)` pixels (`2×` covers sampled planes + output
/// overlap). Returns `WorkError::TooLarge` immediately if summed demand exceeds the budget limit
/// instead of letting per-asset sub-renders fail with retryable `Busy` (#1759).
pub(crate) fn reserve_multi_asset_planes_working_mem(
    budget: &Arc<cogzilla_raster::WorkingMemoryBudget>,
    w: usize,
    h: usize,
    n_planes: usize,
) -> Result<cogzilla_raster::WorkingMemoryLease, TilerError> {
    let est = cogzilla_raster::checked_working_bytes(&[w, h, n_planes.max(1), 4, 2])
        .ok_or_else(|| TilerError::Work(budget.reject_too_large(u64::MAX)))?;
    if est > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        Ok(budget.try_acquire(est)?)
    } else {
        Ok(cogzilla_raster::WorkingMemoryLease::inert())
    }
}

/// Output band count produced by a [`RenderStyle`] for working-memory estimation (#1759).
pub(crate) fn render_style_output_bands(style: &RenderStyle) -> usize {
    match style {
        RenderStyle::Rgb { .. }
        | RenderStyle::SarRgb { .. }
        | RenderStyle::LuptonRgb { .. }
        | RenderStyle::ExprRgb { .. }
        | RenderStyle::Pansharpen { .. } => 3,
        RenderStyle::MultiBand { bands_1based } => bands_1based.len().max(1),
        RenderStyle::ExprMulti { progs } => progs.len().max(1),
        RenderStyle::Speckle { bands_1based, post, .. } => match post {
            Some(cogzilla_kernel::SpectralExpr::SarRgb) => 3,
            Some(_) => 1,
            None => bands_1based.len().max(1),
        },
        RenderStyle::SingleBand { .. }
        | RenderStyle::Spectral { .. }
        | RenderStyle::ExprVm { .. }
        | RenderStyle::Dem { .. }
        | RenderStyle::Terrain { .. }
        | RenderStyle::Complex { .. }
        | RenderStyle::ComplexCoherence { .. }
        | RenderStyle::Vector { .. } => 1,
    }
}

/// Estimate peak transient working bytes for a bbox render (`None` on `u64` overflow).
pub(crate) fn estimate_bbox_working_bytes(
    width: u32,
    height: u32,
    style: &RenderStyle,
    use_exact_f64: bool,
    return_mask: bool,
) -> Option<u64> {
    let est_w = width.clamp(1, 4096) as usize;
    let est_h = height.clamp(1, 4096) as usize;
    let est_px = est_w.saturating_mul(est_h);
    let est_bands = render_style_output_bands(style);
    let est_elem_bytes: usize = if use_exact_f64 { 8 } else { 4 };
    let render_plane_bytes =
        cogzilla_raster::checked_working_bytes(&[est_px, est_bands, est_elem_bytes])?;
    let mask_bytes = if return_mask { est_px as u64 } else { 0 };
    // Exact f64 path allocates two f64 coordinate maps (`2 * 8 * est_px`) alongside the sample plane.
    let coord_map_bytes = if use_exact_f64 {
        (est_px as u64).checked_mul(16)?
    } else {
        0
    };
    // 2× render planes covers simultaneous rendered slab + encoded output buffer overlap.
    render_plane_bytes
        .checked_mul(2)?
        .checked_add(mask_bytes)?
        .checked_add(coord_map_bytes)
}

pub(super) async fn render_bbox_core_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: BboxRenderRequest<'_>,
    fused_stats: Option<(&StatsOptions, &str)>,
) -> Result<BboxRenderOutput, TilerError> {
    render_bbox_core_with_ortho_inner(engine, cogs, req, fused_stats, true).await
}

async fn render_bbox_core_with_ortho_inner<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    mut req: BboxRenderRequest<'_>,
    fused_stats: Option<(&StatsOptions, &str)>,
    reserve_working_mem: bool,
) -> Result<BboxRenderOutput, TilerError> {
    let BboxRenderRequest {
        ref mut bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        style: bands,
        resample,
        ref mut format,
        nodata_override,
        custom_lut: _,
        color_formula,
        return_mask,
        unscale,
        ortho,
    } = req;
    if cogs.is_empty() || cogs.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "render_bbox supports 1..=16 assets, got {}",
            cogs.len()
        )));
    }
    if !native_preview {
        *bbox = crate::geo::normalize_render_bbox(*bbox, dst_crs)?;
    }
    if !matches!(*format, OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64) {
        match bands {
            RenderStyle::MultiBand { bands_1based } => {
                return Err(TilerError::BadRequest(format!(
                    "unsupported bidx count {} for visual image output (expected 1 or 3 bands; use .tif, .npy, or .f32)",
                    bands_1based.len()
                )));
            }
            RenderStyle::ExprMulti { progs } => {
                return Err(TilerError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                )));
            }
            _ => {}
        }
    }
    // Exact f64 data path for wide sample types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`,
    // including promoted multi-asset integer stacks like `Uint16 + Int16 -> Int32`) on unstyled
    // `.npy` / `.tif` requests (single-COG and multi-COG stacks): bypasses `f32` quantization
    // while leaving the hot 8-bit / f32 render path completely untouched (#619).
    // Compute the exact-f64 condition first so the working-memory reservation uses the exact same
    // predicate that selects `Vec<f64>` planes (#1759).
    let exact_f64_bands: Option<Vec<u16>> = if !cogs.is_empty()
        && !unscale
        && color_formula.is_none()
        && crate::output::select::supports_exact_f64_resample(resample)
        && matches!(*format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        match bands {
            RenderStyle::SingleBand { band_1based, .. } => Some(vec![*band_1based]),
            RenderStyle::Rgb { bands_1based, .. } => Some(bands_1based.to_vec()),
            RenderStyle::MultiBand { bands_1based } => Some(bands_1based.clone()),
            _ => None,
        }
    } else {
        None
    };

    // Reserve peak transient working memory (render planes + mask + encoded output overlap)
    // upfront before bulk tile I/O and allocation (#1755, #1759).
    let _work_lease = if reserve_working_mem {
        let est_working_bytes = estimate_bbox_working_bytes(
            width,
            height,
            bands,
            exact_f64_bands.is_some(),
            return_mask,
        )
        .ok_or_else(|| TilerError::Work(engine.working_mem.reject_too_large(u64::MAX)))?;
        if est_working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            engine.working_mem.try_acquire(est_working_bytes)?
        } else {
            cogzilla_raster::WorkingMemoryLease::inert()
        }
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };

    if let Some(b1) = exact_f64_bands {
        {
            if cogs.len() == 1 {
                let kind = cogs[0].index.full_res().sample_type;
                return render_exact_f64_array_with_ortho(
                    engine,
                    &cogs[0],
                    &ExactF64RenderRequest {
                        bbox: *bbox,
                        dst_crs,
                        native_preview,
                        width,
                        height,
                        poly_mask,
                        bands_1based: &b1,
                        resample,
                        nodata_override,
                        unscale,
                        out_kind: kind,
                        return_mask,
                        as_raw_f64: matches!(*format, OutputFormat::RawF64),
                        allow_empty: false,
                        ortho,
                    },
                )
                .await
                .map(|b| BboxRenderOutput::Bytes(b, crate::plan::RenderPath::FusedCpu));
            }
            let w_us = width.clamp(1, 4096) as usize;
            let h_us = height.clamp(1, 4096) as usize;
            let n_px = w_us * h_us;
            let mut vals = Vec::with_capacity(b1.len() * n_px);
            let mut kind = cogzilla_raster::SampleType::Float64;
            let mut first_kind = true;
            for &band_1 in &b1 {
                let slot = (band_1.saturating_sub(1) as usize).min(cogs.len() - 1);
                let cog = &cogs[slot];
                let st = cog.index.full_res().sample_type;
                if first_kind {
                    kind = st;
                    first_kind = false;
                } else {
                    kind = crate::array_type::wider_type(kind, st);
                }
                let plane_bytes = render_exact_f64_array_with_ortho(
                    engine,
                    cog,
                    &ExactF64RenderRequest {
                        bbox: *bbox,
                        dst_crs,
                        native_preview,
                        width,
                        height,
                        poly_mask,
                        bands_1based: &[1],
                        resample,
                        nodata_override,
                        unscale,
                        out_kind: st,
                        return_mask,
                        as_raw_f64: true,
                        allow_empty: false,
                        ortho,
                    },
                )
                .await?;
                if plane_bytes.len() == n_px * 8 {
                    for &chunk in plane_bytes.as_chunks::<8>().0 {
                        vals.push(f64::from_le_bytes(chunk));
                    }
                } else {
                    vals.resize(vals.len() + n_px, f64::NAN);
                }
            }
            if *format == OutputFormat::RawF64 {
                let mut out = BytesMut::with_capacity(vals.len() * 8);
                for v in vals {
                    out.put_slice(&v.to_le_bytes());
                }
                return Ok(BboxRenderOutput::Bytes(
                    out.freeze(),
                    crate::plan::RenderPath::FusedCpu,
                ));
            }
            let absent = crate::output::select::npy_absent_fill(
                unscale,
                return_mask,
                nodata_override
                    .or(cogs[0].index.nodata_f64)
                    .or_else(|| cogs[0].index.nodata.map(f64::from)),
            );
            let round = crate::array_type::ArrayRule::Data {
                unscale,
                resampled: resample != ResampleMode::Nearest,
            }
            .rounding(kind);
            return Ok(BboxRenderOutput::Bytes(
                cogzilla_kernel::encode_npy_typed_f64_with(
                    &vals,
                    b1.len(),
                    h_us,
                    w_us,
                    kind,
                    absent,
                    return_mask,
                    |v| round.map_or(v, |f| f(v)),
                ),
                crate::plan::RenderPath::FusedCpu,
            ));
        }
    }
    // Never fall through to the RGBA path with `RawF64` / `NpyF64`.
    *format = match *format {
        OutputFormat::RawF64 => OutputFormat::RawF32,
        OutputFormat::NpyF64 => OutputFormat::Npy,
        other => other,
    };
    let bbox = *bbox;
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let primary = &cogs[0];
    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(primary, ortho)?
    } else {
        None
    };

    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = if let Some(ref resolved) = rpc_ctx {
        let crs = engine.get_or_build_crs(primary)?;
        let dlx = (bbox[2] - bbox[0]) / (w as f64);
        let dly = (bbox[3] - bbox[1]) / (h as f64);
        let (target_rx, target_ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        let idx = crate::ortho::select_rpc_ifd(&primary.index, &resolved.model, target_rx, target_ry);
        (crs, idx, dlx, dly, target_rx, target_ry)
    } else {
        super::geom::select_ifd_for_bbox(engine, primary, bbox, dst_crs, native_preview, w, h)?
    };
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    if cogs.len() > 1 && validate_multi_cog_grid(cogs, ifd_idx).is_err() {
        return Err(TilerError::BadRequest(
            "multi-COG assets have heterogeneous grids; mixed-grid compositing requires multi-asset rendering".into(),
        ));
    }
    let geom = build_bbox_grid_geom(
        engine,
        primary,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox,
            dst_crs,
            native_preview,
            w,
            h,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask,
            resample,
            halo_out_px: bands.halo_out_px(),
            ortho,
            rpc_ctx,
        },
    )
    .await?;
    render_bbox_with_geom(
        engine,
        cogs,
        &req,
        BboxResolvedRender {
            w,
            h,
            crs,
            ifd_idx,
            dlx,
            dly,
            geom,
        },
        fused_stats,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::{
        ColormapName, LuptonParams, PansharpenParams, SpeckleAlgorithm, SpectralExpr,
    };

    #[test]
    fn ordinary_tiles_stay_at_or_below_working_mem_reserve_threshold_1759() {
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let four_band = RenderStyle::MultiBand {
            bands_1based: vec![1, 2, 3, 4],
        };
        let t256 = estimate_bbox_working_bytes(256, 256, &rgb, false, false).unwrap();
        let t512_rgb = estimate_bbox_working_bytes(512, 512, &rgb, false, false).unwrap();
        let t512_4b = estimate_bbox_working_bytes(512, 512, &four_band, false, false).unwrap();
        assert!(t256 <= crate::context::WORKING_MEM_RESERVE_THRESHOLD);
        assert!(t512_rgb <= crate::context::WORKING_MEM_RESERVE_THRESHOLD);
        assert!(
            t512_4b <= crate::context::WORKING_MEM_RESERVE_THRESHOLD,
            "512x512 4-band tile ({t512_4b} B) must stay at or below threshold"
        );
    }

    #[test]
    fn estimate_bbox_counts_real_output_bands_and_exact_f64_width_1759() {
        let sar_rgb = RenderStyle::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-25.0; 3],
            rescale_max: [0.0; 3],
        };
        assert_eq!(render_style_output_bands(&sar_rgb), 3);

        let lupton = RenderStyle::LuptonRgb {
            bands_1based: [1, 2, 3],
            params: LuptonParams::default(),
        };
        assert_eq!(render_style_output_bands(&lupton), 3);

        let pan = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        assert_eq!(render_style_output_bands(&pan), 3);

        let speckle_rgb = RenderStyle::Speckle {
            bands_1based: vec![1, 2],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: Some(SpectralExpr::SarRgb),
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(render_style_output_bands(&speckle_rgb), 3);

        let speckle_multi = RenderStyle::Speckle {
            bands_1based: vec![1, 2, 3, 4],
            algorithm: SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(render_style_output_bands(&speckle_multi), 4);

        let four_band = RenderStyle::MultiBand {
            bands_1based: vec![1, 2, 3, 4],
        };
        let f32_est = estimate_bbox_working_bytes(1024, 1024, &four_band, false, false).unwrap();
        let f64_est = estimate_bbox_working_bytes(1024, 1024, &four_band, true, false).unwrap();
        // f32: 1024^2 * 4 * 4 * 2 = 32 MiB
        assert_eq!(f32_est, 32 * 1024 * 1024);
        // f64: 1024^2 * 4 * 8 * 2 (64 MiB) + 1024^2 * 16 (16 MiB coord maps) = 80 MiB
        assert_eq!(f64_est, 80 * 1024 * 1024);
    }
}
