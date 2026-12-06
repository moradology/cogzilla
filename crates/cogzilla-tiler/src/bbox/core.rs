//! IFD selection and top-level bbox/preview render orchestration.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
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
    match Box::pin(render_bbox_core_with_ortho_inner(engine, cogs, *req, None, None, true)).await? {
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

/// Render a single-COG or same-grid multi-COG bbox with an optional non-north-up destination
/// affine (`Some(aff)` for south-up/rotated/sheared `GeoBox`, `None` for north-up `bbox`),
/// returning both the encoded bytes and the executed [`ExecutionReceipt`].
pub(crate) async fn render_same_grid_bbox_with_ortho_and_affine<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
) -> Result<(Bytes, ExecutionReceipt), TilerError> {
    match Box::pin(render_bbox_core_with_ortho_inner(
        engine,
        cogs,
        *req,
        dst_affine,
        None,
        true,
    ))
    .await?
    {
        BboxRenderOutput::Bytes(b, receipt) => Ok((b, receipt)),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

/// Same as [`render_same_grid_bbox_with_ortho`], but skips per-call working-memory reservation
/// because the parent multi-asset request already reserved the aggregate budget upfront (#1759).
pub(crate) async fn render_same_grid_bbox_preleased<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
) -> Result<Bytes, TilerError> {
    match Box::pin(render_bbox_core_with_ortho_inner(engine, cogs, *req, dst_affine, None, false))
        .await?
    {
        BboxRenderOutput::Bytes(b, _) => Ok(b),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

/// Guard render features that currently require a north-up or axis-aligned grid when `dst_affine`
/// is a general (south-up, flipped, rotated, or sheared) affine.
pub(crate) fn check_general_affine_render(
    aff: cogzilla_raster::Affine2D,
    req: &BboxRenderRequest<'_>,
    has_wide_dtype: bool,
) -> Result<(), TilerError> {
    let reason = if req.poly_mask.is_some() {
        Some("polygon masking requires a north-up axis-aligned GeoBox")
    } else if matches!(req.style, RenderStyle::Dem { .. }) {
        Some("DEM derivative algorithms require a north-up axis-aligned GeoBox")
    } else if matches!(req.style, RenderStyle::Pansharpen { .. }) {
        Some("pansharpen requires a north-up axis-aligned GeoBox")
    } else if !aff.is_axis_aligned()
        && !matches!(
            req.resample,
            ResampleMode::Nearest
                | ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos
        )
    {
        Some("footprint resampling requires an axis-aligned GeoBox")
    } else if matches!(req.format, OutputFormat::NpyF64) && !req.unscale {
        Some("typed NpyF64 output requires a north-up axis-aligned GeoBox")
    } else if matches!(req.format, OutputFormat::RawF64) && !req.unscale && has_wide_dtype {
        Some("exact f64 wide-dtype output requires a north-up axis-aligned GeoBox")
    } else {
        None
    };
    reason.map_or(Ok(()), |msg| Err(TilerError::NotImplemented(msg.into())))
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
    let est = cogzilla_raster::checked_working_bytes(&[w, h, n_planes.max(1), 4, 2]).ok_or_else(
        || {
            TilerError::Work(budget.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::MultiAssetPlanes,
                u64::MAX,
            ))
        },
    )?;
    if est > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        Ok(budget.try_acquire_at(cogzilla_raster::WorkingMemorySite::MultiAssetPlanes, est)?)
    } else {
        Ok(cogzilla_raster::WorkingMemoryLease::inert())
    }
}

/// Output band count produced by a [`RenderStyle`] for working-memory estimation (#1759).
pub(crate) fn render_style_output_bands(style: &RenderStyle) -> usize {
    style.output_bands().max(1)
}

/// Estimate peak transient working bytes for a bbox render (`None` on `u64` overflow).
#[cfg(test)]
pub(crate) fn estimate_bbox_working_bytes(
    width: u32,
    height: u32,
    style: &RenderStyle,
    use_exact_f64: bool,
    widen_to_f64: bool,
    return_mask: bool,
) -> Option<u64> {
    estimate_bbox_working_bytes_with_mask_width(
        width,
        height,
        style,
        use_exact_f64,
        widen_to_f64,
        if return_mask { 1 } else { 0 },
    )
}

/// Estimate peak transient working bytes with an explicit mask element width in bytes
/// (`0` = no mask, `1` = 8-bit visual mask, `4` = `.npy` f32 mask plane, `8` = `.npy` f64 mask plane).
pub(crate) fn estimate_bbox_working_bytes_with_mask_width(
    width: u32,
    height: u32,
    style: &RenderStyle,
    use_exact_f64: bool,
    widen_to_f64: bool,
    mask_elem_bytes: usize,
) -> Option<u64> {
    let est_w = width.clamp(1, 4096) as usize;
    let est_h = height.clamp(1, 4096) as usize;
    let est_px = est_w.saturating_mul(est_h);
    let est_bands = render_style_output_bands(style);
    let est_elem_bytes: usize = if use_exact_f64 { 8 } else { 4 };
    let render_plane_bytes =
        cogzilla_raster::checked_working_bytes(&[est_px, est_bands, est_elem_bytes])?;
    let mask_bytes = if mask_elem_bytes > 0 {
        cogzilla_raster::checked_working_bytes(&[est_px, mask_elem_bytes])?
    } else {
        0
    };
    // Exact f64 path allocates two f64 coordinate maps (`2 * 8 * est_px`) alongside the sample plane.
    let coord_map_bytes = if use_exact_f64 {
        (est_px as u64).checked_mul(16)?
    } else {
        0
    };
    // 2× render planes covers simultaneous rendered slab + encoded output buffer overlap.
    // When widening f32 compute output to RawF64/NpyF64, the f32 slab (4 B/sample) and
    // widened f64 output (8 B/sample) overlap simultaneously (3× f32 plane bytes).
    let overlap_mult: u64 = if !use_exact_f64 && widen_to_f64 {
        3
    } else {
        2
    };
    render_plane_bytes
        .checked_mul(overlap_mult)?
        .checked_add(mask_bytes)?
        .checked_add(coord_map_bytes)
}

pub(super) async fn render_bbox_core_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: BboxRenderRequest<'_>,
    fused_stats: Option<(&StatsOptions, &str)>,
) -> Result<BboxRenderOutput, TilerError> {
    render_bbox_core_with_ortho_inner(engine, cogs, req, None, fused_stats, true).await
}

async fn render_bbox_core_with_ortho_inner<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    mut req: BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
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
        format,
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
    let _ = crate::output::product::ValidatedProduct::classify(
        bands,
        &crate::plan::TilerOutputFormat::Raster(format),
    )?;
    // Exact f64 data path for wide sample types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`,
    // including promoted multi-asset integer stacks like `Uint16 + Int16 -> Int32`) on unstyled
    // `.npy` / `.tif` requests (single-COG and multi-COG stacks): bypasses `f32` quantization
    // while leaving the hot 8-bit / f32 render path completely untouched (#619).
    // Compute the exact-f64 condition first so the working-memory reservation uses the exact same
    // predicate that selects `Vec<f64>` planes (#1759).
    if let Some(aff) = dst_affine {
        let has_wide = cogs.iter().any(|c| c.index.full_res().sample_type.needs_f64());
        check_general_affine_render(aff, &BboxRenderRequest { bbox: *bbox, ..req }, has_wide)?;
    }
    let exact_f64_bands: Option<&[u16]> = if dst_affine.is_none()
        && !cogs.is_empty()
        && (!unscale || format == OutputFormat::RawF64)
        && color_formula.is_none()
        && crate::output::select::supports_exact_f64_resample(resample)
        && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64)
    {
        bands.direct_band_indices()
    } else {
        None
    };

    let exact = exact_f64_bands.map(|b1| ExactF64RenderRequest {
        bbox: *bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands_1based: b1,
        resample,
        nodata_override,
        unscale,
        out_kind: crate::exact_f64::exact_output_kind(cogs, b1),
        return_mask,
        as_raw_f64: format == OutputFormat::RawF64,
        allow_empty: false,
        ortho,
    });
    // Early bounded bulk-export admission + working-memory reservation upfront before bulk tile
    // I/O and allocation (#1755, #1759).
    let (_bulk_export_permit, _work_lease) = if reserve_working_mem {
        let use_exact_f64 = exact_f64_bands.is_some();
        let widen_to_f64 =
            !use_exact_f64 && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64);
        let mask_elem_bytes = if !return_mask {
            0
        } else {
            match format {
                OutputFormat::Npy => 4,
                OutputFormat::NpyF64 => 8,
                _ => 1,
            }
        };
        let est_working_bytes = estimate_bbox_working_bytes_with_mask_width(
            width,
            height,
            bands,
            use_exact_f64,
            widen_to_f64,
            mask_elem_bytes,
        )
        .and_then(|bytes| {
            if let Some(req) = &exact
                && req.integer_planes()
            {
                let slots = cogzilla_raster::checked_working_bytes(&[
                    width.clamp(1, 4096) as usize,
                    height.clamp(1, 4096) as usize,
                    req.bands_1based.len(),
                    size_of::<Option<i64>>() - 8,
                ])?;
                bytes.checked_add(slots)
            } else {
                Some(bytes)
            }
        })
        .ok_or_else(|| {
            TilerError::Work(engine.working_mem.reject_too_large_at(
                cogzilla_raster::WorkingMemorySite::BboxRender,
                u64::MAX,
            ))
        })?;
        let bulk_permit =
            if width.saturating_mul(height) > crate::context::BULK_EXPORT_PIXEL_THRESHOLD {
                Some(engine.try_acquire_bulk_export_permit(est_working_bytes)?)
            } else {
                None
            };
        let lease = if est_working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            engine.working_mem.try_acquire_at(
                cogzilla_raster::WorkingMemorySite::BboxRender,
                est_working_bytes,
            )?
        } else {
            cogzilla_raster::WorkingMemoryLease::inert()
        };
        (bulk_permit, lease)
    } else {
        (None, cogzilla_raster::WorkingMemoryLease::inert())
    };

    if let Some(exact) = exact {
        let b1 = exact.bands_1based;
        let bytes = if cogs.len() == 1 {
            render_exact_f64_array_with_ortho(engine, &cogs[0], &exact).await?
        } else {
            let slots = b1
                .iter()
                .map(|&band| {
                    crate::plan::stack::Band0::from_1based_slot(band, cogs.len() as u16)
                        .map(|slot| (slot.as_usize(), 1))
                })
                .collect::<Result<Vec<_>, _>>()?;
            crate::exact_f64::render_exact_stack(engine, cogs, &slots, exact, false).await?
        };
        return Ok(BboxRenderOutput::Bytes(bytes, ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted)));
    }
    let bbox = *bbox;
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let primary = &cogs[0];
    let rpc_ctx = if !native_preview {
        let resolved = crate::ortho::resolve_cog_rpc(primary, ortho)?;
        if resolved.is_some() && dst_affine.is_some() {
            return Err(TilerError::NotImplemented(
                "RPC orthorectification requires a north-up axis-aligned GeoBox".into(),
            ));
        }
        resolved
    } else {
        None
    };

    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = super::geom::select_ifd_for_bbox_with_affine(
        engine,
        primary,
        bbox,
        dst_affine,
        dst_crs,
        native_preview,
        w,
        h,
        rpc_ctx.as_ref(),
    )?;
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
            dst_affine,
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
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{
        ColormapName, DemAlgorithm, ExprProgram, LuptonParams, PansharpenParams, SpeckleAlgorithm,
        SpectralExpr,
    };
    use cogzilla_proj::{CrsModel, RpcCoeffs};
    use cogzilla_raster::{ComplexMode, SampleType, WorkingMemoryBudget};
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

    use crate::ortho::OrthoOptions;
    use crate::plan::{ContourExtractSpec, VectorExtractMode};

    #[allow(clippy::too_many_arguments)]
    fn make_typed_cog(
        w: u32,
        h: u32,
        bands: usize,
        kind: SampleType,
        bbox: [f64; 4],
        epsg: u16,
        nodata: Option<f64>,
        values: &[f64],
        options: GeoTiffWriteOptions,
    ) -> Vec<u8> {
        assert_eq!(values.len(), bands * (w as usize) * (h as usize));
        cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .epsg(epsg)
            .nodata(nodata)
            .options(options)
            .build_typed_f64(kind, bands, values)
    }

    fn ramp_values(w: u32, h: u32) -> Vec<f64> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                out.push((y * 100 + x) as f64);
            }
        }
        out
    }

    fn single_style(band_1based: u16) -> RenderStyle {
        RenderStyle::SingleBand {
            band_1based,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
    }

    fn default_req<'a>(
        bbox: [f64; 4],
        dst_crs: &'a CrsModel,
        width: u32,
        height: u32,
        style: &'a RenderStyle,
        format: OutputFormat,
        ortho: &'a OrthoOptions,
    ) -> BboxRenderRequest<'a> {
        BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview: false,
            width,
            height,
            poly_mask: None,
            style,
            resample: ResampleMode::Nearest,
            format,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho,
        }
    }

    fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0, "expected f32-aligned payload");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_f64s(bytes: &[u8]) -> Vec<f64> {
        assert_eq!(bytes.len() % 8, 0, "expected f64-aligned payload");
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn npy_header_str(bytes: &[u8]) -> String {
        assert!(bytes.len() >= 10, "npy too short");
        assert_eq!(&bytes[..6], b"\x93NUMPY", "missing NPY magic");
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        String::from_utf8(bytes[10..10 + header_len].to_vec()).expect("utf8 npy header")
    }

    fn sample_linear_rpc() -> RpcCoeffs {
        let mut line_num_coeff = [0.0; 20];
        let mut line_den_coeff = [0.0; 20];
        let mut samp_num_coeff = [0.0; 20];
        let mut samp_den_coeff = [0.0; 20];
        line_den_coeff[0] = 1.0;
        samp_den_coeff[0] = 1.0;
        line_num_coeff[1] = -1.0;
        samp_num_coeff[2] = 1.0;
        RpcCoeffs {
            err_bias: 0.0,
            err_rand: 0.0,
            line_off: 4.0,
            samp_off: 4.0,
            lat_off: 4.0,
            long_off: 4.0,
            height_off: 100.0,
            line_scale: 4.0,
            samp_scale: 4.0,
            lat_scale: 4.0,
            long_scale: 4.0,
            height_scale: 500.0,
            line_num_coeff,
            line_den_coeff,
            samp_num_coeff,
            samp_den_coeff,
            pixel_is_area: true,
        }
    }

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
        let t256 = estimate_bbox_working_bytes(256, 256, &rgb, false, false, false).unwrap();
        let t512_rgb = estimate_bbox_working_bytes(512, 512, &rgb, false, false, false).unwrap();
        let t512_4b = estimate_bbox_working_bytes(512, 512, &four_band, false, false, false).unwrap();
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
        let f32_est =
            estimate_bbox_working_bytes(1024, 1024, &four_band, false, false, false).unwrap();
        let widen_est =
            estimate_bbox_working_bytes(1024, 1024, &four_band, false, true, false).unwrap();
        let f64_est =
            estimate_bbox_working_bytes(1024, 1024, &four_band, true, false, false).unwrap();
        // f32: 1024^2 * 4 * 4 * 2 = 32 MiB
        assert_eq!(f32_est, 32 * 1024 * 1024);
        // f32->f64 widen: 1024^2 * 4 * 4 * 3 = 48 MiB (16 MiB f32 slab + 32 MiB widened f64 output)
        assert_eq!(widen_est, 48 * 1024 * 1024);
        // f64: 1024^2 * 4 * 8 * 2 (64 MiB) + 1024^2 * 16 (16 MiB coord maps) = 80 MiB
        assert_eq!(f64_est, 80 * 1024 * 1024);
    }

    #[test]
    fn render_style_output_bands_covers_all_variants_and_empty_floors() {
        let p = ExprProgram::compile("b1").unwrap();
        assert_eq!(render_style_output_bands(&single_style(1)), 1);
        assert_eq!(
            render_style_output_bands(&RenderStyle::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            }),
            3
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::ExprRgb {
                progs: [p.clone(), p.clone(), p.clone()],
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            }),
            3
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::MultiBand {
                bands_1based: vec![],
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::MultiBand {
                bands_1based: vec![1, 2, 3, 4, 5],
            }),
            5
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::ExprMulti { progs: vec![] }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::ExprMulti {
                progs: vec![p.clone(), p.clone()],
            }),
            2
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Speckle {
                bands_1based: vec![],
                algorithm: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: None,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Speckle {
                bands_1based: vec![1, 2],
                algorithm: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: Some(SpectralExpr::NormalizedDiff),
                rescale_min: [-1.0; 3],
                rescale_max: [1.0; 3],
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [1, 2, 0, 0],
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::ExprVm {
                prog: p,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Grayscale,
                math: None,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Terrain {
                band_1based: 1,
                algorithm: DemAlgorithm::Terrarium {
                    nodata_height: None,
                },
                math: None,
            }),
            3
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Complex {
                band_1based: 1,
                mode: ComplexMode::Amplitude,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::ComplexCoherence {
                bands_1based: [1, 2],
                window: 3,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            }),
            1
        );
        assert_eq!(
            render_style_output_bands(&RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec::default(),
                mvt_extent: 4096,
                mvt_buffer: 64,
                corner_lattice: false,
            }),
            1
        );
    }

    #[test]
    fn estimate_bbox_working_bytes_accounts_for_npy_f32_and_f64_mask_widths() {
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let px = 4096u64 * 4096;
        // 3 bands × f32 (192 MiB) × 2 overlap = 384 MiB + 1 B/px mask (16 MiB) = 400 MiB
        assert_eq!(
            estimate_bbox_working_bytes_with_mask_width(4096, 4096, &rgb, false, false, 1),
            Some(px * 3 * 4 * 2 + px)
        );
        // .npy f32 mask is 4 B/px (64 MiB) -> 448 MiB total
        assert_eq!(
            estimate_bbox_working_bytes_with_mask_width(4096, 4096, &rgb, false, false, 4),
            Some(px * 3 * 4 * 2 + px * 4)
        );
        // .npy f64 mask is 8 B/px (128 MiB) -> 3× f32 widen + 128 MiB
        assert_eq!(
            estimate_bbox_working_bytes_with_mask_width(4096, 4096, &rgb, false, true, 8),
            Some(px * 3 * 4 * 3 + px * 8)
        );
    }

    #[test]
    fn estimate_bbox_working_bytes_clamps_dims_and_accounts_for_mask_and_exact_f64() {
        let style = single_style(1);
        // 0x0 clamps to 1x1: 1 * 1 * 4 * 2 = 8 B (+1 B for mask)
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, false, false, false),
            Some(8)
        );
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, false, false, true),
            Some(9)
        );
        // Widening f32 -> f64 on 1x1: 1 * 1 * 4 * 3 = 12 B (+1 B for mask)
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, false, true, false),
            Some(12)
        );
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, false, true, true),
            Some(13)
        );
        // Exact f64 on 1x1: 1 * 1 * 8 * 2 + 16 = 32 B (+1 B for mask)
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, true, false, false),
            Some(32)
        );
        assert_eq!(
            estimate_bbox_working_bytes(0, 0, &style, true, false, true),
            Some(33)
        );
        // Dimensions > 4096 clamp to 4096
        assert_eq!(
            estimate_bbox_working_bytes(9999, 8192, &style, false, false, true),
            estimate_bbox_working_bytes(4096, 4096, &style, false, false, true)
        );
    }

    #[test]
    fn reserve_multi_asset_planes_working_mem_threshold_budget_and_overflow() {
        // Below WORKING_MEM_RESERVE_THRESHOLD -> inert lease succeeds even with 1-byte budget
        let tiny_budget = Arc::new(WorkingMemoryBudget::new(1));
        let inert = reserve_multi_asset_planes_working_mem(&tiny_budget, 16, 16, 1)
            .expect("below threshold must return inert lease");
        drop(inert);

        // Above threshold: 1024 * 1024 * 2 * 4 * 2 = 16 MiB
        let est_16m: u64 = 16 * 1024 * 1024;
        assert!(est_16m > crate::context::WORKING_MEM_RESERVE_THRESHOLD);
        let budget = Arc::new(WorkingMemoryBudget::new(est_16m));
        let lease = reserve_multi_asset_planes_working_mem(&budget, 1024, 1024, 2)
            .expect("fits within exact budget");
        // Concurrent acquisition exceeds remaining budget
        let err = reserve_multi_asset_planes_working_mem(&budget, 1024, 1024, 2).unwrap_err();
        assert!(matches!(err, TilerError::Work(_)), "got {err:?}");
        // Dropping lease releases budget
        drop(lease);
        let lease2 = reserve_multi_asset_planes_working_mem(&budget, 1024, 1024, 2)
            .expect("succeeds after prior lease dropped");
        drop(lease2);

        // n_planes == 0 floors to 1 plane (2048 * 1024 * 1 * 4 * 2 = 16 MiB)
        let lease_zero = reserve_multi_asset_planes_working_mem(&budget, 2048, 1024, 0)
            .expect("0 planes floors to 1");
        drop(lease_zero);

        // Overflow returns TilerError::Work
        let err = reserve_multi_asset_planes_working_mem(&budget, usize::MAX, usize::MAX, 2)
            .unwrap_err();
        assert!(matches!(err, TilerError::Work(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn render_bbox_core_rejects_invalid_assets_bboxes_visual_multiband_and_heterogeneous_grids()
    {
        let store = MemoryByteStore::new();
        let cog_a_bytes = make_typed_cog(
            8,
            8,
            1,
            SampleType::Float32,
            [0.0, 0.0, 8.0, 8.0],
            4326,
            None,
            &ramp_values(8, 8),
            GeoTiffWriteOptions::default(),
        );
        let cog_b_bytes = make_typed_cog(
            4,
            4,
            1,
            SampleType::Float32,
            [0.0, 0.0, 8.0, 8.0],
            4326,
            None,
            &ramp_values(4, 4),
            GeoTiffWriteOptions::default(),
        );
        store.insert("mem://a.tif", cog_a_bytes);
        store.insert("mem://b.tif", cog_b_bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_a = ctx.open_cog("mem://a.tif").await.unwrap();
        let cog_b = ctx.open_cog("mem://b.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // 0 assets -> BadRequest
        let req = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let err = render_same_grid_bbox_with_ortho(&ctx, &[], &req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // 17 assets -> BadRequest
        let seventeen: Vec<_> = (0..17).map(|_| cog_a.clone()).collect();
        let err = render_same_grid_bbox_with_ortho(&ctx, &seventeen, &req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // Invalid bboxes when !native_preview
        for bad_bbox in [
            [0.0, 8.0, 8.0, 0.0],
            [0.0, 4.0, 8.0, 4.0],
            [f64::NAN, 0.0, 8.0, 8.0],
            [0.0, 0.0, f64::INFINITY, 8.0],
        ] {
            let bad_req = default_req(
                bad_bbox,
                &CrsModel::Geographic,
                4,
                4,
                &style,
                OutputFormat::RawF32,
                &ortho,
            );
            let err = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog_a), &bad_req)
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(_)),
                "expected BadRequest for {bad_bbox:?}, got {err:?}"
            );
        }

        // Visual format with MultiBand -> BadRequest
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 1],
        };
        for fmt in [
            OutputFormat::Png,
            OutputFormat::Jpeg { quality: 85 },
            OutputFormat::Webp { quality: None },
            OutputFormat::RawRgba,
        ] {
            let visual_req = default_req(
                [0.0, 0.0, 8.0, 8.0],
                &CrsModel::Geographic,
                4,
                4,
                &multi,
                fmt,
                &ortho,
            );
            let err =
                render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog_a), &visual_req)
                    .await
                    .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(_)),
                "expected BadRequest for MultiBand + {fmt:?}, got {err:?}"
            );
        }

        // Visual format with ExprMulti -> BadRequest
        let expr_multi = RenderStyle::ExprMulti {
            progs: vec![
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b1 * 2").unwrap(),
            ],
        };
        let em_req = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            4,
            4,
            &expr_multi,
            OutputFormat::Png,
            &ortho,
        );
        let err = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog_a), &em_req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // Non-visual format (RawF32) with ExprMulti succeeds
        let em_raw_req = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            4,
            4,
            &expr_multi,
            OutputFormat::RawF32,
            &ortho,
        );
        let raw = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog_a), &em_raw_req)
            .await
            .unwrap();
        assert_eq!(raw.len(), 2 * 4 * 4 * 4);

        // Out-of-bounds bbox -> NotFound
        let oob_req = default_req(
            [50.0, 50.0, 60.0, 60.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let err = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog_a), &oob_req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::NotFound(_)), "got {err:?}");

        // Heterogeneous multi-COG grids -> BadRequest
        let err = render_same_grid_bbox_with_ortho(&ctx, &[cog_a, cog_b], &req)
            .await
            .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("heterogeneous")),
            "expected heterogeneous grid BadRequest, got {err:?}"
        );
    }

    #[tokio::test]
    async fn render_same_grid_bbox_enforces_working_mem_while_preleased_bypasses() {
        let store = MemoryByteStore::new();
        let cog_bytes = make_typed_cog(
            8,
            8,
            1,
            SampleType::Float32,
            [0.0, 0.0, 8.0, 8.0],
            4326,
            None,
            &ramp_values(8, 8),
            GeoTiffWriteOptions::default(),
        );
        store.insert("mem://wm.tif", cog_bytes);
        // Tiny budget (1 KiB) rejects any render whose estimated bytes > WORKING_MEM_RESERVE_THRESHOLD.
        let ctx = TilerContext::new(store, 4 * 1024 * 1024)
            .with_working_mem(Arc::new(WorkingMemoryBudget::new(1024)));
        let cog = ctx.open_cog("mem://wm.tif").await.unwrap();
        let style = RenderStyle::MultiBand {
            bands_1based: vec![1, 1, 1, 1],
        };
        let ortho = OrthoOptions::default();
        // 1024x1024 x 4 bands x f32 x 2 = 32 MiB > WORKING_MEM_RESERVE_THRESHOLD
        let req = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            1024,
            1024,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );

        let err = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::Work(_)), "got {err:?}");

        // Preleased skips per-call working-memory reservation and succeeds.
        let bytes = render_same_grid_bbox_preleased(&ctx, std::slice::from_ref(&cog), &req, None)
            .await
            .unwrap();
        assert_eq!(bytes.len(), 4 * 1024 * 1024 * 4);
    }

    #[tokio::test]
    async fn exact_f64_single_cog_preserves_precision_for_raw_f64_and_npy_f64() {
        let store = MemoryByteStore::new();
        // Values that cannot be represented exactly in f32 (24-bit significand)
        let exact_vals = vec![
            16_777_217.0_f64,
            9_007_199_254_740_991.0_f64,
            -123_456_789.125_f64,
            f64::NAN,
        ];
        let cog_bytes = make_typed_cog(
            2,
            2,
            1,
            SampleType::Float64,
            [0.0, 0.0, 2.0, 2.0],
            4326,
            Some(-9999.0),
            &exact_vals,
            GeoTiffWriteOptions::default(),
        );
        store.insert("mem://f64.tif", cog_bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://f64.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // RawF64 preserves exact f64 values and turns nodata into NaN
        let req = default_req(
            [0.0, 0.0, 2.0, 2.0],
            &CrsModel::Geographic,
            2,
            2,
            &style,
            OutputFormat::RawF64,
            &ortho,
        );
        let raw = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &req)
            .await
            .unwrap();
        let vals = decode_f64s(&raw);
        assert_eq!(vals.len(), 4);
        assert_eq!(vals[0], 16_777_217.0_f64);
        assert_eq!(vals[1], 9_007_199_254_740_991.0_f64);
        assert_eq!(vals[2], -123_456_789.125_f64);
        assert!(vals[3].is_nan(), "nodata pixel should be NaN, got {}", vals[3]);

        // NpyF64 emits a valid <f8 NumPy array
        let npy_req = BboxRenderRequest {
            format: OutputFormat::NpyF64,
            ..req
        };
        let npy = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &npy_req)
            .await
            .unwrap();
        let header = npy_header_str(&npy);
        assert!(header.contains("<f8"), "expected <f8 in header: {header}");
    }

    #[tokio::test]
    async fn uint64_value_selecting_reads_and_stacks_preserve_low_bit() {
        use cogzilla_tiff::{
            fixture::GeoTiffBuilder,
            geotiff::{GeoTiffLayout, GeoTiffSample},
        };
        let exact = (1_u64 << 53) + 1;
        let store = MemoryByteStore::new();
        for (uri, value) in [("mem://wide", exact), ("mem://seven", 7)] {
            store.insert(
                uri,
                GeoTiffBuilder::new(1, 1).build_raw(1, GeoTiffSample::U64, GeoTiffLayout::Chunky, |b| {
                    b.extend(value.to_le_bytes())
                }),
            );
        }
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cogs = [ctx.open_cog("mem://wide").await.unwrap(), ctx.open_cog("mem://seven").await.unwrap()];
        let multi = RenderStyle::MultiBand { bands_1based: vec![1, 2] };
        let ortho = OrthoOptions::default();
        let req =
            default_req([0., 0., 1., 1.], &CrsModel::Geographic, 1, 1, &multi, OutputFormat::NpyF64, &ortho);
        let payload = |npy: Bytes| {
            assert!(npy_header_str(&npy).contains("<u8"));
            let start = 10 + u16::from_le_bytes([npy[8], npy[9]]) as usize;
            npy[start..].as_chunks::<8>().0.iter().copied().map(u64::from_le_bytes).collect::<Vec<_>>()
        };
        for mode in [ResampleMode::Nearest, ResampleMode::Min, ResampleMode::Max] {
            let req = BboxRenderRequest { resample: mode, ..req };
            let single = single_style(1);
            assert_eq!(
                payload(
                    render_same_grid_bbox_with_ortho(
                        &ctx,
                        &cogs[..1],
                        &BboxRenderRequest { style: &single, ..req }
                    )
                    .await
                    .unwrap()
                ),
                [exact]
            );
            let same = render_same_grid_bbox_with_ortho(&ctx, &cogs, &req).await.unwrap();
            let mixed = crate::bbox::mixed_grid::render_mixed_grid_bbox_with_ortho(&ctx, &cogs, &req, None)
                .await
                .unwrap();
            assert_eq!(payload(same), [exact, 7]);
            assert_eq!(payload(mixed), [exact, 7]);
        }
    }

    #[tokio::test]
    async fn identity_unscale_preserves_uint32_in_raw_f64() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://u32",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(1, 1).build_typed_f64(
                SampleType::Uint32,
                1,
                &[16777217.],
            ),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cogs = [ctx.open_cog("mem://u32").await.unwrap()];
        let style = single_style(1);
        let ortho = OrthoOptions::default();
        let mut req =
            default_req([0., 0., 1., 1.], &CrsModel::Geographic, 1, 1, &style, OutputFormat::RawF64, &ortho);
        for unscale in [false, true] {
            req.unscale = unscale;
            let bytes = render_same_grid_bbox_with_ortho(&ctx, &cogs, &req).await.unwrap();
            assert_eq!(decode_f64s(&bytes), [16777217.]);
        }
    }

    #[tokio::test]
    async fn averages_use_clipped_and_rotated_pixel_edges() {
        use cogzilla_tiff::fixture::GeoTiffBuilder;
        let store = MemoryByteStore::new();
        store.insert("mem://five", GeoTiffBuilder::new(16, 1).build_f32_const(&[5.]));
        store.insert(
            "mem://rows",
            GeoTiffBuilder::new(6, 6).build_f32_fn(1, |_, _, y| [0., 30., 0., 30., 0., 0.][y as usize]),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let five = ctx.open_cog("mem://five").await.unwrap();
        let rows = ctx.open_cog("mem://rows").await.unwrap();
        let rotated = |aff: cogzilla_raster::Affine2D| {
            let mut index = (*rows.index).clone();
            let ifd = &mut Arc::make_mut(&mut index.ifds)[0];
            ifd.pixel_to_crs = aff;
            ifd.crs_to_pixel = aff.invert().unwrap();
            Arc::new(OpenedCog::from_index(7101, rows.uri.clone(), index))
        };
        let swap = cogzilla_raster::Affine2D { a: 0., b: 1., c: 0., d: 1., e: 0., f: 0. };
        let swapped = rotated(swap);
        // x=col+row, y=row. Only the triangle in row 0 overlaps the raster.
        let shear = rotated(cogzilla_raster::Affine2D { a: 1., b: 1., c: 0., d: 0., e: 1., f: 0. });
        let style = single_style(1);
        let ortho = OrthoOptions::default();
        for (cog, bbox, width, value) in [
            (&five, [-4., 0., 1., 1.], 1, 5.),
            (&five, [-4., 0., 6., 1.], 2, 5.),
            (&swapped, [1., 2., 4., 3.], 1, 20.),
            (&shear, [0., 0., 1., 2.], 1, 0.),
        ] {
            for format in [OutputFormat::RawF32, OutputFormat::RawF64] {
                let req = BboxRenderRequest {
                    resample: ResampleMode::Average,
                    ..default_req(bbox, &CrsModel::Geographic, width, 1, &style, format, &ortho)
                };
                let bytes =
                    render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(cog), &req).await.unwrap();
                let first = if format == OutputFormat::RawF32 {
                    f64::from(decode_f32s(&bytes)[0])
                } else {
                    decode_f64s(&bytes)[0]
                };
                assert_eq!(first, value, "{bbox:?} {format:?}");
            }
        }
    }

    #[tokio::test]
    async fn nearest_rounds_before_compacting_large_source_column() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://long",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(65538, 1)
                .epsg(3857)
                .build_f32_fn(1, |_, col, _| if col == 65536 { 11. } else { 22. }),
        );
        let ctx = TilerContext::new(store, 1024 * 1024);
        let cogs = [ctx.open_cog("mem://long").await.unwrap()];
        let style = single_style(1);
        let ortho = OrthoOptions::default();
        let req = default_req(
            [65536.499, 0., 65537.499, 1.],
            &CrsModel::Epsg3857,
            1,
            1,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        assert_eq!(decode_f32s(&render_same_grid_bbox_with_ortho(&ctx, &cogs, &req).await.unwrap()), [11.]);
    }

    #[tokio::test]
    async fn rpc_samples_isolated_relief_and_pansharpen_uses_requested_height() {
        use cogzilla_tiff::fixture::GeoTiffBuilder;
        let store = MemoryByteStore::new();
        let bbox = [0., 0., 1., 1.];
        let scene = GeoTiffBuilder::new(256, 256).bounds(bbox);
        store.insert(
            "mem://dem",
            scene.clone().build_f32_fn(1, |_, x, y| if (x, y) == (2, 2) { 100. } else { 0. }),
        );
        store.insert(
            "mem://pan",
            scene.build_f32_fn(1, |_, x, _| match x {
                0 => 20.,
                1 => 80.,
                _ => x as f32,
            }),
        );
        store.insert("mem://rgb", GeoTiffBuilder::new(1, 1).build_f32_const(&[10.]));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let rgb = ctx.open_cog("mem://rgb").await.unwrap();
        let pan = ctx.open_cog("mem://pan").await.unwrap();
        let mut index = (*pan.index).clone();
        let mut rpc = sample_linear_rpc();
        (rpc.long_off, rpc.lat_off, rpc.height_off) = (0., 1., 0.);
        (rpc.line_off, rpc.samp_off) = (0., 0.);
        (rpc.long_scale, rpc.lat_scale, rpc.height_scale) = (1., 1., 100.);
        (rpc.line_scale, rpc.samp_scale) = (256., 256.);
        rpc.line_num_coeff[..3].copy_from_slice(&[0., 0., -1.]);
        rpc.samp_num_coeff[..4].copy_from_slice(&[0., 1., 0., 1. / 256.]);
        index.rpc = Some(Box::new(rpc));
        let pan = Arc::new(OpenedCog::from_index(7102, pan.uri.clone(), index));
        let style = single_style(1);
        let ortho = OrthoOptions { dem_url: Some("mem://dem".into()), ..Default::default() };
        let req = default_req(bbox, &CrsModel::Geographic, 256, 256, &style, OutputFormat::RawF32, &ortho);
        let heights = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&pan), &req).await.unwrap();
        assert_eq!(decode_f32s(&heights)[2 * 256 + 2], 3.);
        let sharpen = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Nearest,
            rescale_min: [0.; 3],
            rescale_max: [255.; 3],
        };
        for (height, expected) in [(0., 20.), (100., 80.)] {
            let ortho = OrthoOptions { rpc_height: Some(height), ..Default::default() };
            let req = BboxRenderRequest {
                bbox: [0., 0., 1. / 256., 1. / 256.],
                width: 1,
                height: 1,
                style: &sharpen,
                ortho: &ortho,
                ..req
            };
            let raw = crate::bbox::mixed_grid::render_mixed_grid_bbox_with_ortho(
                &ctx,
                &[rgb.clone(), rgb.clone(), rgb.clone(), pan.clone()],
                &req,
                None,
            )
            .await
            .unwrap();
            assert_eq!(decode_f32s(&raw), [expected; 3]);
        }
    }

    #[tokio::test]
    async fn exact_f64_multi_cog_promotes_sample_types_and_encodes_raw_and_npy() {
        let store = MemoryByteStore::new();
        let u16_vals = vec![0.0, 1000.0, 50_000.0, 65_000.0];
        let i16_vals = vec![-1000.0, 0.0, 1000.0, 32_000.0];
        store.insert(
            "mem://u16.tif",
            make_typed_cog(
                2,
                2,
                1,
                SampleType::Uint16,
                [0.0, 0.0, 2.0, 2.0],
                4326,
                None,
                &u16_vals,
                GeoTiffWriteOptions::default(),
            ),
        );
        store.insert(
            "mem://i16.tif",
            make_typed_cog(
                2,
                2,
                1,
                SampleType::Int16,
                [0.0, 0.0, 2.0, 2.0],
                4326,
                None,
                &i16_vals,
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_u16 = ctx.open_cog("mem://u16.tif").await.unwrap();
        let cog_i16 = ctx.open_cog("mem://i16.tif").await.unwrap();
        let cogs = [cog_u16, cog_i16];
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        let ortho = OrthoOptions::default();

        // RawF64 multi-COG concatenates both planes as little-endian f64
        let raw_req = default_req(
            [0.0, 0.0, 2.0, 2.0],
            &CrsModel::Geographic,
            2,
            2,
            &multi,
            OutputFormat::RawF64,
            &ortho,
        );
        let raw = render_same_grid_bbox_with_ortho(&ctx, &cogs, &raw_req)
            .await
            .unwrap();
        let vals = decode_f64s(&raw);
        assert_eq!(vals.len(), 8);
        assert_eq!(&vals[..4], &u16_vals[..]);
        assert_eq!(&vals[4..], &i16_vals[..]);

        // NpyF64 promotes Uint16 + Int16 -> Int32 (<i4)
        let npy_req = BboxRenderRequest {
            format: OutputFormat::NpyF64,
            ..raw_req
        };
        let npy = render_same_grid_bbox_with_ortho(&ctx, &cogs, &npy_req)
            .await
            .unwrap();
        let header = npy_header_str(&npy);
        assert!(
            header.contains("<i4"),
            "expected promoted Int32 (<i4) dtype, got header: {header}"
        );

        // NpyF64 with return_mask=true and Bilinear resampling (triggers resampled rounding)
        let npy_mask_req = BboxRenderRequest {
            format: OutputFormat::NpyF64,
            resample: ResampleMode::Bilinear,
            return_mask: true,
            ..raw_req
        };
        let npy_mask = render_same_grid_bbox_with_ortho(&ctx, &cogs, &npy_mask_req)
            .await
            .unwrap();
        let mask_header = npy_header_str(&npy_mask);
        assert!(mask_header.contains("<i4"), "got header: {mask_header}");
        assert!(
            mask_header.contains("(3, 2, 2)"),
            "return_mask=true should append mask plane (3, 2, 2), got: {mask_header}"
        );
    }

    #[tokio::test]
    async fn raw_f64_unscale_and_styled_f32_fallbacks() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://fb.tif",
            make_typed_cog(
                4,
                4,
                1,
                SampleType::Float64,
                [0.0, 0.0, 4.0, 4.0],
                4326,
                None,
                &ramp_values(4, 4),
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://fb.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        let expected_vals = ramp_values(4, 4);
        let decode_f64 = |raw: &[u8]| -> Vec<f64> {
            assert_eq!(raw.len(), 4 * 4 * 8);
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect()
        };

        // Direct unscaled RawF64 preserves the source values with the default scale/offset.
        let unscale_req = BboxRenderRequest {
            unscale: true,
            ..default_req(
                [0.0, 0.0, 4.0, 4.0],
                &CrsModel::Geographic,
                4,
                4,
                &style,
                OutputFormat::RawF64,
                &ortho,
            )
        };
        let raw_unscale =
            render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &unscale_req)
                .await
                .unwrap();
        assert_eq!(decode_f64(&raw_unscale), expected_vals);

        // color_formula.is_some() bypasses exact_f64, computes in f32, and widens to true RawF64 (128 bytes)
        let cf = ColorFormula::parse("Gamma RGB 2.0").unwrap();
        let cf_req = BboxRenderRequest {
            color_formula: Some(&cf),
            ..default_req(
                [0.0, 0.0, 4.0, 4.0],
                &CrsModel::Geographic,
                4,
                4,
                &style,
                OutputFormat::RawF64,
                &ortho,
            )
        };
        let raw_cf = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &cf_req)
            .await
            .unwrap();
        assert_eq!(decode_f64(&raw_cf), expected_vals);

        // ExprVm style (`b1 + 1`) bypasses exact_f64, computes in f32, and widens to <f8 NpyF64 and 8B RawF64
        let expr = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + 1").unwrap(),
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let expr_req = default_req(
            [0.0, 0.0, 4.0, 4.0],
            &CrsModel::Geographic,
            4,
            4,
            &expr,
            OutputFormat::NpyF64,
            &ortho,
        );
        let npy = render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &expr_req)
            .await
            .unwrap();
        let header = npy_header_str(&npy);
        assert!(
            header.contains("<f8"),
            "NpyF64 fallback should widen to <f8, got: {header}"
        );

        let expr_raw_req = default_req(
            [0.0, 0.0, 4.0, 4.0],
            &CrsModel::Geographic,
            4,
            4,
            &expr,
            OutputFormat::RawF64,
            &ortho,
        );
        let raw_expr =
            render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &expr_raw_req)
                .await
                .unwrap();
        let expected_plus_one: Vec<f64> = expected_vals.iter().map(|v| v + 1.0).collect();
        assert_eq!(decode_f64(&raw_expr), expected_plus_one);
    }

    #[tokio::test]
    async fn render_bbox_reprojects_between_wgs84_and_epsg3857_and_supports_native_preview() {
        let store = MemoryByteStore::new();
        // Geographic COG covering [0, 0, 10, 10]
        store.insert(
            "mem://geo.tif",
            make_typed_cog(
                10,
                10,
                1,
                SampleType::Float32,
                [0.0, 0.0, 10.0, 10.0],
                4326,
                None,
                &ramp_values(10, 10),
                GeoTiffWriteOptions::default(),
            ),
        );
        // EPSG:3857 COG covering ~[0, 0, 1_113_194.9, 1_118_889.9] (~[0..10 deg])
        let merc_bbox = [0.0, 0.0, 1_113_194.9, 1_118_889.9];
        store.insert(
            "mem://merc.tif",
            make_typed_cog(
                10,
                10,
                1,
                SampleType::Float32,
                merc_bbox,
                3857,
                None,
                &ramp_values(10, 10),
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let geo_cog = ctx.open_cog("mem://geo.tif").await.unwrap();
        let merc_cog = ctx.open_cog("mem://merc.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // Geographic COG -> EPSG:3857 output
        let req_to_merc = default_req(
            [100_000.0, 100_000.0, 1_000_000.0, 1_000_000.0],
            &CrsModel::Epsg3857,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let out_merc = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&geo_cog), &req_to_merc)
                .await
                .unwrap(),
        );
        assert_eq!(out_merc.len(), 16);
        assert!(out_merc.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 909.0));

        // EPSG:3857 COG -> Geographic output
        let req_to_geo = default_req(
            [1.0, 1.0, 9.0, 9.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let out_geo = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&merc_cog), &req_to_geo)
                .await
                .unwrap(),
        );
        assert_eq!(out_geo.len(), 16);
        assert!(out_geo.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 909.0));

        // native_preview=true skips normalize_render_bbox even for degenerate [0, 0, 0, 0] bbox
        let req_native = BboxRenderRequest {
            native_preview: true,
            ..default_req(
                [0.0, 0.0, 0.0, 0.0],
                &CrsModel::Geographic,
                5,
                5,
                &style,
                OutputFormat::RawF32,
                &ortho,
            )
        };
        let out_native = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&geo_cog), &req_native)
                .await
                .unwrap(),
        );
        assert_eq!(out_native.len(), 25);
        assert!(out_native.iter().all(|v| v.is_finite()));
    }

    #[tokio::test]
    async fn render_bbox_resampling_and_overview_ifd_selection() {
        let store = MemoryByteStore::new();
        // 2x2 ramp for Nearest vs Bilinear comparison
        store.insert(
            "mem://2x2.tif",
            make_typed_cog(
                2,
                2,
                1,
                SampleType::Float32,
                [0.0, 0.0, 2.0, 2.0],
                4326,
                None,
                &[0.0, 10.0, 20.0, 30.0],
                GeoTiffWriteOptions::default(),
            ),
        );
        // 64x64 tiled COG with overviews
        let ovr_opts = GeoTiffWriteOptions {
            tile_size: Some(16),
            overviews: true,
            ..GeoTiffWriteOptions::default()
        };
        store.insert(
            "mem://ovr.tif",
            make_typed_cog(
                64,
                64,
                1,
                SampleType::Float32,
                [0.0, 0.0, 64.0, 64.0],
                4326,
                None,
                &ramp_values(64, 64),
                ovr_opts,
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let small = ctx.open_cog("mem://2x2.tif").await.unwrap();
        let ovr = ctx.open_cog("mem://ovr.tif").await.unwrap();
        assert!(
            ovr.index.ifds.len() >= 2,
            "expected overview IFDs, got {}",
            ovr.index.ifds.len()
        );
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // Nearest vs Bilinear on 2x2 upsampled to 4x4
        let req_nn = default_req(
            [0.0, 0.0, 2.0, 2.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let req_bl = BboxRenderRequest {
            resample: ResampleMode::Bilinear,
            ..req_nn
        };
        let nn = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&small), &req_nn)
                .await
                .unwrap(),
        );
        let bl = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&small), &req_bl)
                .await
                .unwrap(),
        );
        assert!(
            nn.iter().all(|v| [0.0, 10.0, 20.0, 30.0].contains(v)),
            "nearest should only return source values: {nn:?}"
        );
        assert!(
            bl.iter().any(|v| ![0.0, 10.0, 20.0, 30.0].contains(v)),
            "bilinear should interpolate intermediate values: {bl:?}"
        );

        // Low-res render of 64x64 COG exercises overview IFD selection
        let req_ovr = default_req(
            [0.0, 0.0, 64.0, 64.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let out_ovr = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&ovr), &req_ovr)
                .await
                .unwrap(),
        );
        assert_eq!(out_ovr.len(), 16);
        assert!(out_ovr.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 6363.0));
    }

    #[tokio::test]
    async fn render_bbox_nodata_override_alpha_formats_color_formula_and_custom_lut() {
        let store = MemoryByteStore::new();
        // Top-left is nodata (NaN -> written as -9999.0), top-right is 10.0, bottom row 100.0 & 200.0
        store.insert(
            "mem://nd.tif",
            make_typed_cog(
                2,
                2,
                1,
                SampleType::Float32,
                [0.0, 0.0, 2.0, 2.0],
                4326,
                Some(-9999.0),
                &[f64::NAN, 10.0, 100.0, 200.0],
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://nd.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // Embedded GDAL_NODATA masks pixel 0
        let req = default_req(
            [0.0, 0.0, 2.0, 2.0],
            &CrsModel::Geographic,
            2,
            2,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let vals = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &req)
                .await
                .unwrap(),
        );
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 10.0);
        assert_eq!(vals[2], 100.0);
        assert_eq!(vals[3], 200.0);

        // nodata_override=Some(10.0) masks pixel 1 (replacing embedded nodata)
        let req_nd = BboxRenderRequest {
            nodata_override: Some(10.0),
            ..req
        };
        let vals_nd = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &req_nd)
                .await
                .unwrap(),
        );
        assert!(vals_nd[1].is_nan(), "nodata_override=10.0 must mask 10.0");
        assert_eq!(vals_nd[2], 100.0);

        // Visual & data formats: PNG (with & without alpha), JPEG, GeoTiff, Npy
        let png_alpha = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest {
                format: OutputFormat::Png,
                return_mask: true,
                ..req
            },
        )
        .await
        .unwrap();
        assert!(png_alpha.starts_with(b"\x89PNG\r\n\x1a\n"));

        let png_no_alpha = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest {
                format: OutputFormat::Png,
                return_mask: false,
                ..req
            },
        )
        .await
        .unwrap();
        assert!(png_no_alpha.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(png_alpha, png_no_alpha, "return_mask should change PNG output");

        #[cfg(any(feature = "full-codecs", feature = "mozjpeg"))]
        {
            let jpeg = render_same_grid_bbox_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                &BboxRenderRequest {
                    format: OutputFormat::Jpeg { quality: 85 },
                    ..req
                },
            )
            .await
            .unwrap();
            assert!(jpeg.starts_with(&[0xFF, 0xD8, 0xFF]));
        }

        let rgba = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest {
                format: OutputFormat::RawRgba,
                return_mask: true,
                ..req
            },
        )
        .await
        .unwrap();
        assert_eq!(rgba.len(), 2 * 2 * 4);
        // Pixel 0 is nodata -> alpha == 0; pixel 1..3 are valid -> alpha == 255
        assert_eq!(rgba[3], 0, "nodata pixel must have alpha=0");
        assert_eq!(rgba[7], 255, "valid pixel must have alpha=255");

        let npy = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest {
                format: OutputFormat::Npy,
                ..req
            },
        )
        .await
        .unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));

        // ColorFormula + CustomColormap on PNG
        let cf = ColorFormula::parse("Gamma RGB 2.0").unwrap();
        let lut = CustomColormap::from_json_str(r#"{"0":[0,0,0,255],"255":[255,0,0,255]}"#, false)
            .unwrap();
        let png_styled = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest {
                format: OutputFormat::Png,
                return_mask: true,
                color_formula: Some(&cf),
                custom_lut: Some(&lut),
                ..req
            },
        )
        .await
        .unwrap();
        assert!(png_styled.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(png_styled, png_alpha);
    }

    #[tokio::test]
    async fn render_bbox_polygon_mask_clips_pixels_and_enforces_work_budget() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://poly.tif",
            make_typed_cog(
                8,
                8,
                1,
                SampleType::Float32,
                [0.0, 0.0, 8.0, 8.0],
                4326,
                None,
                &ramp_values(8, 8),
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://poly.tif").await.unwrap();
        let style = single_style(1);
        let ortho = OrthoOptions::default();

        // Polygon covering only the right half x in [4, 8], y in [0, 8]
        let (poly_right, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[4.0, 0.0], [8.0, 0.0], [8.0, 8.0], [4.0, 8.0], [4.0, 0.0]]]
        }))
        .unwrap();
        let req = BboxRenderRequest {
            poly_mask: Some(&poly_right),
            ..default_req(
                [0.0, 0.0, 8.0, 8.0],
                &CrsModel::Geographic,
                8,
                8,
                &style,
                OutputFormat::RawF32,
                &ortho,
            )
        };
        let vals = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, std::slice::from_ref(&cog), &req)
                .await
                .unwrap(),
        );
        for y in 0..8usize {
            for x in 0..8usize {
                let v = vals[y * 8 + x];
                if x < 4 {
                    assert!(v.is_nan(), "expected NaN outside polygon at ({x}, {y}), got {v}");
                } else {
                    assert!(
                        (v - (y * 100 + x) as f32).abs() < 1e-5,
                        "expected {} inside polygon at ({x}, {y}), got {v}",
                        y * 100 + x
                    );
                }
            }
        }

        // Polygon exceeding work budget (4096 * 4096 * 32 > 256_000_000) fails fast
        let mut ring: Vec<[f64; 2]> = (0..32)
            .map(|i| {
                let a = (i as f64) * std::f64::consts::TAU / 32.0;
                [4.0 + 3.0 * a.cos(), 4.0 + 3.0 * a.sin()]
            })
            .collect();
        ring.push(ring[0]);
        let (heavy_poly, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [ring]
        }))
        .unwrap();
        let heavy_req = BboxRenderRequest {
            poly_mask: Some(&heavy_poly),
            width: 4096,
            height: 4096,
            ..req
        };
        let err = render_same_grid_bbox_preleased(&ctx, std::slice::from_ref(&cog), &heavy_req, None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest from polygon work budget, got {err:?}"
        );
    }

    #[tokio::test]
    async fn render_bbox_core_multi_cog_homogeneous_fused_stats_and_rpc00b() {
        let store = MemoryByteStore::new();
        let b1_vals = vec![10.0; 64];
        let b2_vals = vec![30.0; 64];
        store.insert(
            "mem://b1.tif",
            make_typed_cog(
                8,
                8,
                1,
                SampleType::Float32,
                [0.0, 0.0, 8.0, 8.0],
                4326,
                None,
                &b1_vals,
                GeoTiffWriteOptions::default(),
            ),
        );
        store.insert(
            "mem://b2.tif",
            make_typed_cog(
                8,
                8,
                1,
                SampleType::Float32,
                [0.0, 0.0, 8.0, 8.0],
                4326,
                None,
                &b2_vals,
                GeoTiffWriteOptions::default(),
            ),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog1 = ctx.open_cog("mem://b1.tif").await.unwrap();
        let cog2 = ctx.open_cog("mem://b2.tif").await.unwrap();
        let ortho = OrthoOptions::default();

        // Homogeneous 2-COG Spectral NormalizedDiff: (b2 - b1) / (b2 + b1) = (30 - 10) / 40 = 0.5
        let ndvi = RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [2, 1, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let req_ndvi = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            4,
            4,
            &ndvi,
            OutputFormat::RawF32,
            &ortho,
        );
        let ndvi_vals = decode_f32s(
            &render_same_grid_bbox_with_ortho(&ctx, &[cog1.clone(), cog2.clone()], &req_ndvi)
                .await
                .unwrap(),
        );
        assert_eq!(ndvi_vals.len(), 16);
        assert!(ndvi_vals.iter().all(|v| (*v - 0.5).abs() < 1e-5));

        // Fused stats path via render_bbox_core_with_ortho
        let style = single_style(1);
        let stats_opts = StatsOptions::default();
        let stats_req = default_req(
            [0.0, 0.0, 8.0, 8.0],
            &CrsModel::Geographic,
            4,
            4,
            &style,
            OutputFormat::RawF32,
            &ortho,
        );
        let out = render_bbox_core_with_ortho(
            &ctx,
            std::slice::from_ref(&cog1),
            stats_req,
            Some((&stats_opts, "b1")),
        )
        .await
        .unwrap();
        match out {
            BboxRenderOutput::Stats(val) => {
                assert!(val.is_object(), "expected JSON object stats: {val}");
            }
            BboxRenderOutput::Bytes(raw, _) => {
                let vals = decode_f32s(&raw);
                assert_eq!(vals.len(), 16);
                assert!(vals.iter().all(|v| (*v - 10.0).abs() < 1e-5));
            }
        }

        // RPC00B ortho error on non-RPC COG when rpc_override=Some(true)
        let force_rpc = OrthoOptions {
            rpc_override: Some(true),
            ..OrthoOptions::default()
        };
        let err = render_same_grid_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog1),
            &default_req(
                [0.0, 0.0, 8.0, 8.0],
                &CrsModel::Geographic,
                4,
                4,
                &style,
                OutputFormat::RawF32,
                &force_rpc,
            ),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // RPC00B ortho success on COG with attached RpcCoeffs
        let rpc_cog = ctx.store.with_rpc(&cog1, sample_linear_rpc());
        let rpc_vals = decode_f32s(
            &render_same_grid_bbox_with_ortho(
                &ctx,
                std::slice::from_ref(&rpc_cog),
                &default_req(
                    [1.0, 1.0, 7.0, 7.0],
                    &CrsModel::Geographic,
                    4,
                    4,
                    &style,
                    OutputFormat::RawF32,
                    &force_rpc,
                ),
            )
            .await
            .unwrap(),
        );
        assert_eq!(rpc_vals.len(), 16);
        assert!(rpc_vals.iter().all(|v| (*v - 10.0).abs() < 1e-5));
    }
}
