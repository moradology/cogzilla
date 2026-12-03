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
    match Box::pin(render_bbox_core_with_ortho(engine, cogs, *req, None)).await? {
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

pub(super) async fn render_bbox_core_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    mut req: BboxRenderRequest<'_>,
    fused_stats: Option<(&StatsOptions, &str)>,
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
    // Reserve peak transient working memory (render planes + mask + encoded output overlap)
    // upfront before bulk tile I/O and allocation (#1755).
    let est_w = width.clamp(1, 4096) as usize;
    let est_h = height.clamp(1, 4096) as usize;
    let est_px = est_w.saturating_mul(est_h);
    let est_bands: usize = match bands {
        RenderStyle::Rgb { .. } => 3,
        RenderStyle::MultiBand { bands_1based } => bands_1based.len().max(1),
        RenderStyle::ExprMulti { progs } => progs.len().max(1),
        _ => 1,
    };
    let est_elem_bytes: usize = match *format {
        OutputFormat::RawF64 | OutputFormat::NpyF64 => 8,
        _ => 4,
    };
    let render_plane_bytes = cogzilla_raster::checked_working_bytes(&[
        est_px,
        est_bands,
        est_elem_bytes,
    ])
    .ok_or_else(|| {
        TilerError::Work(cogzilla_raster::WorkError::TooLarge {
            needed: u64::MAX,
            limit: engine.working_mem.limit_bytes(),
        })
    })?;
    let mask_bytes = if return_mask { est_px as u64 } else { 0 };
    // 2× render planes covers simultaneous rendered slab + encoded output buffer overlap.
    let est_working_bytes = render_plane_bytes
        .saturating_mul(2)
        .saturating_add(mask_bytes);
    let work_lease = if est_working_bytes >= crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        engine.working_mem.try_acquire(est_working_bytes)?
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };

    // Exact f64 data path for wide sample types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`,
    // including promoted multi-asset integer stacks like `Uint16 + Int16 -> Int32`) on unstyled
    // `.npy` / `.tif` requests (single-COG and multi-COG stacks): bypasses `f32` quantization
    // while leaving the hot 8-bit / f32 render path completely untouched (#619).
    if !cogs.is_empty()
        && !unscale
        && color_formula.is_none()
        && crate::output::select::supports_exact_f64_resample(resample)
        && matches!(*format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        let bands_1based: Option<Vec<u16>> = match bands {
            RenderStyle::SingleBand { band_1based, .. } => Some(vec![*band_1based]),
            RenderStyle::Rgb { bands_1based, .. } => Some(bands_1based.to_vec()),
            RenderStyle::MultiBand { bands_1based } => Some(bands_1based.clone()),
            _ => None,
        };
        if let Some(b1) = bands_1based {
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
                .map(|b| {
                    BboxRenderOutput::Bytes(
                        crate::context::attach_lease_to_bytes(b, work_lease),
                        crate::plan::RenderPath::FusedCpu,
                    )
                });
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
                    crate::context::attach_lease_to_bytes(out.freeze(), work_lease),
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
                crate::context::attach_lease_to_bytes(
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
                    work_lease,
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
    let out = render_bbox_with_geom(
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
    .await?;
    Ok(match out {
        BboxRenderOutput::Bytes(b, path) => {
            BboxRenderOutput::Bytes(crate::context::attach_lease_to_bytes(b, work_lease), path)
        }
        other => other,
    })
}
