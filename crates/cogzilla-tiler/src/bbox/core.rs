//! IFD selection and top-level bbox/preview render orchestration.

use std::sync::Arc;

use super::StatsOptions;
use crate::PolygonMask;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormapLookup, OutputFormat, ResampleMode};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::dispatch::{ExecutionReceipt, GpuDecision};
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::geom::{BboxGridGeomParams, build_bbox_grid_geom};
use super::grid::validate_multi_cog_grid;
use super::render::{
    BboxOutputTarget, BboxRenderOutput, BboxResolvedRender, render_bbox_with_geom,
};
use crate::exact_f64::{ExactF64RenderRequest, sample_exact_array_with_expr};

type BboxReservation = (
    Option<crate::context::BulkExportPermit>,
    cogzilla_rt::WorkingMemoryLease,
);

/// Shared only across large CPU stages. A preleased child must finish before
/// returning control to the caller that owns its reservation.
#[derive(Default)]
pub(super) struct BboxAdmission(Option<Arc<BboxReservation>>);

impl BboxAdmission {
    /// Clone an opaque RAII handle keeping the bulk export & working-memory leases alive
    /// across detached `tokio::task::spawn_blocking` workers even if the parent request future
    /// is cancelled mid-scatter (#3356).
    pub(crate) fn guard(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.0
            .as_ref()
            .map(|r| Arc::clone(r) as Arc<dyn std::any::Any + Send + Sync>)
    }

    /// Derive the GPU scheduling class from whether a `BulkExportPermit` was acquired,
    /// the ambient bulk-export scope, or the pixel threshold — independent of whether a
    /// working-memory lifetime guard exists (#3391, #3403).
    pub(crate) fn work_class(&self, pixels: usize) -> crate::gpu_types::GpuWorkClass {
        let has_bulk_permit = self.0.as_ref().is_some_and(|r| r.0.is_some());
        crate::gpu_types::GpuWorkClass::for_render(pixels, has_bulk_permit)
    }

    pub(super) async fn run<S: CogBlockStore, R: cogzilla_io::MaybeSend + 'static>(
        &self,
        engine: &TilerContext<S>,
        job: impl FnOnce(&cogzilla_rt::work::CancelProbe) -> Result<R, TilerError>
        + cogzilla_io::MaybeSend
        + 'static,
    ) -> Result<R, TilerError> {
        if let Some(admission) = self.0.clone() {
            engine
                .run_heavy_cpu_owned(move |probe| {
                    let _admission = admission;
                    job(probe)
                })
                .await
        } else {
            let probe = crate::work::current_cancel_probe();
            engine.run_heavy_cpu(|| job(&probe)).await
        }
    }
}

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
    pub custom_lut: Option<&'a CustomColormapLookup>,
    /// Optional color formula applied to RGBA output.
    pub color_formula: Option<&'a ColorFormula>,
    /// Whether to preserve an alpha channel in encoded raster output.
    pub return_mask: bool,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Keep the fraction of an integer band's `average` instead of rounding it to the band's
    /// type. Set when the samples feed a computation the style does not show, such as one slot
    /// of band math.
    pub fractional_average: bool,
    /// Orthorectification options (RPC00B height / DEM).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

static WGS84: cogzilla_proj::CrsModel = cogzilla_proj::CrsModel::WGS84;
pub(crate) static NO_ORTHO: crate::ortho::OrthoOptions = crate::ortho::OrthoOptions {
    rpc_override: None,
    rpc_height: None,
    dem_url: None,
    rpc_height_offset: 0.0,
};

impl<'a> BboxRenderRequest<'a> {
    /// WGS84 bbox request with bilinear resampling, no mask/nodata/LUT/unscale, and default ortho;
    /// refine with the chainable setters below.
    pub fn new(
        bbox: [f64; 4],
        width: u32,
        height: u32,
        style: &'a RenderStyle,
        format: OutputFormat,
    ) -> Self {
        Self {
            bbox,
            dst_crs: &WGS84,
            native_preview: false,
            width,
            height,
            poly_mask: None,
            style,
            resample: ResampleMode::Bilinear,
            format,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            fractional_average: false,
            ortho: &NO_ORTHO,
        }
    }
    pub fn dst_crs(self, dst_crs: &'a cogzilla_proj::CrsModel) -> Self {
        Self { dst_crs, ..self }
    }
    /// Render in native source pixel space (`bbox` is WGS84 and only sets the extent); CRS and
    /// polygon mask do not apply there and are reset.
    pub fn native_preview(self) -> Self {
        Self {
            native_preview: true,
            dst_crs: &WGS84,
            poly_mask: None,
            ..self
        }
    }
    pub fn poly_mask(self, poly_mask: Option<&'a PolygonMask>) -> Self {
        Self { poly_mask, ..self }
    }
    pub fn resample(self, resample: ResampleMode) -> Self {
        Self { resample, ..self }
    }
    pub fn nodata(self, nodata_override: Option<f64>) -> Self {
        Self {
            nodata_override,
            ..self
        }
    }
    pub fn styling(
        self,
        custom_lut: Option<&'a CustomColormapLookup>,
        color_formula: Option<&'a ColorFormula>,
    ) -> Self {
        Self {
            custom_lut,
            color_formula,
            ..self
        }
    }
    pub fn return_mask(self, return_mask: bool) -> Self {
        Self {
            return_mask,
            ..self
        }
    }
    pub fn unscale(self, unscale: bool) -> Self {
        Self { unscale, ..self }
    }
    pub fn ortho(self, ortho: &'a crate::ortho::OrthoOptions) -> Self {
        Self { ortho, ..self }
    }
}

/// Render a single-COG or already-validated same-grid multi-COG bbox directly without
/// dispatching to `stac::multi_asset` mixed-grid compositing.
pub(crate) async fn render_same_grid_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_scene_bytes(engine, cogs, req, false).await
}

/// Run the same-grid renderer for one of its byte targets.
async fn render_same_grid_bytes<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
    target: BboxOutputTarget,
    reserve_working_mem: bool,
) -> Result<(Bytes, ExecutionReceipt), TilerError> {
    match Box::pin(render_bbox_core_with_ortho_inner(
        engine,
        cogs,
        *req,
        dst_affine,
        target,
        None,
        reserve_working_mem,
    ))
    .await?
    {
        BboxRenderOutput::Bytes(b, receipt) => Ok((b, receipt)),
        BboxRenderOutput::F32Slab(..) => unreachable!("output_target is a byte target"),
    }
}

/// Render a single-COG or same-grid multi-COG bbox directly into a contiguous `(C, H, W)`
/// [`cogzilla_codec::AlignedF32Slab`], eliminating the `OutputFormat::RawF32` byte round-trip.
///
/// `reserve_working_mem` is false when the caller already reserved the aggregate multi-asset
/// budget.
pub(crate) async fn render_same_grid_slab<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
    reserve_working_mem: bool,
) -> Result<(cogzilla_codec::AlignedF32Slab, ExecutionReceipt), TilerError> {
    let raw_req = BboxRenderRequest {
        format: OutputFormat::RawF32,
        ..*req
    };
    match Box::pin(render_bbox_core_with_ortho_inner(
        engine,
        cogs,
        raw_req,
        dst_affine,
        BboxOutputTarget::F32Slab,
        None,
        reserve_working_mem,
    ))
    .await?
    {
        BboxRenderOutput::F32Slab(slab, receipt) => Ok((slab, receipt)),
        BboxRenderOutput::Bytes(..) => unreachable!("output_target is F32Slab"),
    }
}

pub(crate) async fn render_scene_bytes<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    visual_rgb_fold: bool,
) -> Result<Bytes, TilerError> {
    let target = if visual_rgb_fold {
        BboxOutputTarget::MosaicRgb
    } else {
        BboxOutputTarget::Encoded
    };
    let (b, _) = render_same_grid_bytes(engine, cogs, req, None, target, true).await?;
    Ok(b)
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
    let target = BboxOutputTarget::Encoded;
    render_same_grid_bytes(engine, cogs, req, dst_affine, target, true).await
}

/// Same as [`render_same_grid_bbox_with_ortho`], but skips per-call working-memory reservation
/// because the parent multi-asset request already reserved the aggregate budget upfront (#1759).
pub(crate) async fn render_same_grid_bbox_preleased<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
) -> Result<Bytes, TilerError> {
    let target = BboxOutputTarget::Encoded;
    let (b, _) = render_same_grid_bytes(engine, cogs, req, dst_affine, target, false).await?;
    Ok(b)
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

#[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
tokio::task_local! {
    static SCENE_SCRATCH: std::cell::Cell<u64>;
}

#[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) async fn with_scene_scratch<F: std::future::Future>(bytes: u64, render: F) -> F::Output {
    SCENE_SCRATCH
        .scope(std::cell::Cell::new(bytes), render)
        .await
}

/// Discount only scratch prepaid by the enclosing sequential mosaic scene render.
pub(crate) fn uncovered_scene_bytes(bytes: u64) -> u64 {
    #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
    if let Ok(uncovered) = SCENE_SCRATCH.try_with(|credit| {
        let available = credit.get();
        credit.set(available.saturating_sub(bytes));
        bytes.saturating_sub(available)
    }) {
        return uncovered;
    }
    bytes
}

/// Reserve aggregate working memory once at the request level for a multi-asset render
/// holding `n_planes` `f32` planes of `(w, h)` pixels (`2×` covers sampled planes + output
/// overlap). Returns `WorkError::TooLarge` immediately if summed demand exceeds the budget limit
/// instead of letting per-asset sub-renders fail with retryable `Busy` (#1759).
pub(crate) fn reserve_multi_asset_planes_working_mem(
    budget: &Arc<cogzilla_rt::WorkingMemoryBudget>,
    w: usize,
    h: usize,
    n_planes: usize,
) -> Result<cogzilla_rt::WorkingMemoryLease, TilerError> {
    let est =
        cogzilla_rt::checked_working_bytes(&[w, h, n_planes.max(1), 4, 2]).ok_or_else(|| {
            TilerError::Work(
                budget.reject_too_large_at(
                    cogzilla_rt::WorkingMemorySite::MultiAssetPlanes,
                    u64::MAX,
                ),
            )
        })?;
    if est > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        Ok(budget.try_acquire_at(
            cogzilla_rt::WorkingMemorySite::MultiAssetPlanes,
            uncovered_scene_bytes(est),
        )?)
    } else {
        Ok(cogzilla_rt::WorkingMemoryLease::inert())
    }
}

/// Output band count produced by a [`RenderStyle`] for working-memory estimation (#1759).
pub(crate) fn render_style_output_bands(style: &RenderStyle) -> usize {
    style.output_bands().max(1)
}

/// Estimate peak transient working bytes with an explicit mask element width in bytes
/// (`0` = no mask, `1` = 8-bit visual mask, `4` = `.npy` f32 mask plane, `8` = `.npy` f64 mask plane).
#[cfg(test)]
pub(crate) fn estimate_bbox_working_bytes_with_mask_width(
    width: u32,
    height: u32,
    style: &RenderStyle,
    use_exact_f64: bool,
    widen_to_f64: bool,
    mask_elem_bytes: usize,
) -> Option<u64> {
    estimate_bbox_working_bytes_with_coords(
        width,
        height,
        style,
        use_exact_f64,
        use_exact_f64,
        widen_to_f64,
        mask_elem_bytes,
    )
}

/// Representation-aware working-memory estimate (#3398): charges `16 * (W + H)` for separable
/// `ExactCoords::Axes` (64 KiB at 4096²) and `16 * W * H` (256 MiB at 4096²) only when dense
/// per-pixel coordinates are required (rotated/reprojected/masked grids).
pub(crate) fn estimate_bbox_working_bytes_with_coords(
    width: u32,
    height: u32,
    style: &RenderStyle,
    use_exact_f64: bool,
    dense_exact_coords: bool,
    widen_to_f64: bool,
    mask_elem_bytes: usize,
) -> Option<u64> {
    let est_w = width.clamp(1, 4096) as usize;
    let est_h = height.clamp(1, 4096) as usize;
    let est_px = est_w.saturating_mul(est_h);
    let est_bands = render_style_output_bands(style);
    let est_elem_bytes: usize = if use_exact_f64 { 8 } else { 4 };
    let render_plane_bytes =
        cogzilla_rt::checked_working_bytes(&[est_px, est_bands, est_elem_bytes])?;
    let mask_bytes = if mask_elem_bytes > 0 {
        cogzilla_rt::checked_working_bytes(&[est_px, mask_elem_bytes])?
    } else {
        0
    };
    let coord_map_bytes = if use_exact_f64 {
        if dense_exact_coords {
            (est_px as u64).checked_mul(16)?
        } else {
            ((est_w + est_h) as u64).checked_mul(16)?
        }
    } else {
        0
    };
    // 2× render planes covers simultaneous rendered slab + encoded output buffer overlap.
    // When widening f32 compute output to RawF64/NpyF64, the f32 slab (4 B/sample) and
    // widened f64 output (8 B/sample) overlap simultaneously (3× f32 plane bytes).
    let overlap_mult: u64 = if !use_exact_f64 && widen_to_f64 { 3 } else { 2 };
    render_plane_bytes
        .checked_mul(overlap_mult)?
        .checked_add(mask_bytes)?
        .checked_add(coord_map_bytes)
}

#[cfg(feature = "zonal")]
pub(super) async fn render_bbox_core_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: BboxRenderRequest<'_>,
    output_target: BboxOutputTarget,
    fused_stats: Option<(&StatsOptions, &str)>,
) -> Result<BboxRenderOutput, TilerError> {
    render_bbox_core_with_ortho_inner(engine, cogs, req, None, output_target, fused_stats, true)
        .await
}

async fn render_bbox_core_with_ortho_inner<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    mut req: BboxRenderRequest<'_>,
    dst_affine: Option<cogzilla_raster::Affine2D>,
    output_target: BboxOutputTarget,
    fused_stats: Option<(&StatsOptions, &str)>,
    reserve_working_mem: bool,
) -> Result<BboxRenderOutput, TilerError> {
    let BboxRenderRequest {
        ref mut bbox,
        mut dst_crs,
        native_preview,
        width,
        height,
        mut poly_mask,
        style: bands,
        resample,
        format,
        nodata_override,
        custom_lut: _,
        color_formula,
        return_mask,
        unscale,
        fractional_average,
        ortho,
    } = req;
    if cogs.is_empty() || cogs.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "render_bbox supports 1..=16 assets, got {}",
            cogs.len()
        )));
    }
    let nodata_cogs: Vec<Arc<OpenedCog>>;
    let (cogs, nodata_override) = if nodata_override.is_some() {
        let (resolved, eff_nd) = engine.resolve_nodata_views(cogs, nodata_override);
        nodata_cogs = resolved;
        (&nodata_cogs[..], eff_nd)
    } else {
        (cogs, nodata_override)
    };
    if native_preview {
        // CRS and polygon mask do not apply in native preview; ignore setter order.
        dst_crs = &WGS84;
        poly_mask = None;
    } else {
        *bbox = crate::geo::normalize_render_bbox(*bbox, dst_crs)?;
    }
    let _ = crate::output::product::ValidatedProduct::classify(
        bands,
        &crate::plan::TilerOutputFormat::Raster(format),
    )?;
    // Exact f64 data path for wide sample types (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`,
    // including promoted multi-asset integer stacks like `Uint16 + Int16 -> Int32`) on unstyled
    // `.npy` / `.tif` requests, including pointwise expressions on a single wide COG.
    // Compute the exact-f64 condition first so the working-memory reservation uses the exact same
    // predicate that selects `Vec<f64>` planes (#1759).
    if let Some(aff) = dst_affine {
        let has_wide = cogs
            .iter()
            .any(|c| c.index.full_res().sample_type.needs_f64());
        check_general_affine_render(aff, &BboxRenderRequest { bbox: *bbox, ..req }, has_wide)?;
    }
    let expr = bands
        .pointwise_expression()
        .filter(|_| cogs.len() == 1 && cogs[0].index.full_res().sample_type.needs_f64());
    let exact_f64_bands: Option<&[u16]> = if dst_affine.is_none() && color_formula.is_none() {
        crate::exact_f64::select_exact_f64_bands(bands, expr, format, resample, unscale, true)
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
        out_kind: if expr.is_some() {
            cogzilla_raster::SampleType::Float64
        } else {
            crate::exact_f64::exact_output_kind(cogs, b1)
        },
        return_mask,
        as_raw_f64: format == OutputFormat::RawF64,
        allow_empty: false,
        ortho,
    });
    // Early bounded bulk-export admission + working-memory reservation upfront before bulk tile
    // I/O and allocation (#1755, #1759).
    let reservation = if reserve_working_mem {
        let use_exact_f64 = exact_f64_bands.is_some();
        let widen_to_f64 =
            !use_exact_f64 && matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64);
        let mask_elem_bytes = if output_target == BboxOutputTarget::MosaicRgb {
            4
        } else if !return_mask {
            0
        } else {
            match format {
                OutputFormat::Npy => 4,
                OutputFormat::NpyF64 => 8,
                _ => 1,
            }
        };
        let dense_exact_coords = use_exact_f64
            && (dst_affine.is_some()
                || poly_mask.is_some()
                || cogs.iter().any(|c| c.index.rpc.is_some())
                || (!native_preview
                    && cogs
                        .first()
                        .and_then(|c| c.index.epsg())
                        .is_none_or(|epsg| dst_crs.epsg() != Some(u32::from(epsg)))));
        let est_working_bytes = estimate_bbox_working_bytes_with_coords(
            width,
            height,
            bands,
            use_exact_f64,
            dense_exact_coords,
            widen_to_f64,
            mask_elem_bytes,
        )
        .and_then(|bytes| {
            if let Some(req) = &exact
                && expr.is_some()
            {
                // The normal estimate includes the first (output) plane.
                bytes.checked_add(cogzilla_rt::checked_working_bytes(&[
                    width.clamp(1, 4096) as usize,
                    height.clamp(1, 4096) as usize,
                    req.bands_1based.len() - 1,
                    size_of::<f64>(),
                ])?)
            } else if let Some(req) = &exact
                && req.integer_planes()
            {
                let slots = cogzilla_rt::checked_working_bytes(&[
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
            TilerError::Work(
                engine
                    .working_mem
                    .reject_too_large_at(cogzilla_rt::WorkingMemorySite::BboxRender, u64::MAX),
            )
        })?;
        let bulk_permit =
            if width.saturating_mul(height) > crate::context::BULK_EXPORT_PIXEL_THRESHOLD {
                Some(engine.try_acquire_bulk_export_permit(est_working_bytes)?)
            } else {
                None
            };
        let lease = if est_working_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            engine.working_mem.try_acquire_at(
                cogzilla_rt::WorkingMemorySite::BboxRender,
                uncovered_scene_bytes(est_working_bytes),
            )?
        } else {
            cogzilla_rt::WorkingMemoryLease::inert()
        };
        (bulk_permit, lease)
    } else {
        (None, cogzilla_rt::WorkingMemoryLease::inert())
    };

    if let Some(exact) = exact {
        let b1 = exact.bands_1based;
        let bytes = if cogs.len() == 1 {
            let mut samples =
                sample_exact_array_with_expr(engine, &cogs[0], &exact, expr, fractional_average)
                    .await?;
            if return_mask && bands.requires_all_rgb_valid() {
                samples.mask_partial_rgb();
            }
            samples.encode(&exact, Some(&cogs[0].index), bands.output_bands())
        } else {
            let slots = b1
                .iter()
                .map(|&band| {
                    crate::plan::stack::Band0::from_1based_slot(band, cogs.len() as u16)
                        .map(|slot| (slot.as_usize(), 1))
                })
                .collect::<Result<Vec<_>, _>>()?;
            crate::exact_f64::render_exact_stack(
                engine,
                cogs,
                &slots,
                exact,
                false,
                bands,
                fractional_average,
            )
            .await?
        };
        return Ok(BboxRenderOutput::Bytes(
            bytes,
            ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted),
        ));
    }
    let bbox = *bbox;
    // Public bbox renders cap dimensions at 4096; internal preleased child renders
    // (`reserve_working_mem == false`) may carry a bounded halo collar (e.g. HPM pansharpen
    // up to `4096 + 2 * 16 = 4128`) so child stride matches the caller's padded grid (#3396).
    let max_dim = if reserve_working_mem {
        4096
    } else {
        4096 + 2 * 32
    };
    let w = width.clamp(1, max_dim) as usize;
    let h = height.clamp(1, max_dim) as usize;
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

    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        super::geom::select_ifd_for_bbox_with_affine(
            engine,
            primary,
            bbox,
            dst_affine,
            dst_crs,
            resample,
            native_preview,
            w,
            h,
            rpc_ctx.as_ref(),
        )?;
    #[cfg(feature = "zonal")]
    if let Some(pm) = poly_mask {
        pm.check_work_budget(w.saturating_mul(h))?;
    }
    if cogs.len() > 1 && validate_multi_cog_grid(cogs, ifd_idx).is_err() {
        return Err(TilerError::BadRequest(
            "multi-COG assets have heterogeneous grids; mixed-grid compositing requires multi-asset rendering".into(),
        ));
    }
    let admission = if reserve_working_mem && (w * h >= 65_536 || poly_mask.is_some()) {
        BboxAdmission(Some(Arc::new(reservation)))
    } else {
        BboxAdmission::default()
    };
    let geom = build_bbox_grid_geom(
        engine,
        &admission,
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
            // HPM's box low-pass reads PAN `hpm_halo()` px past every edge; fetch those blocks.
            halo_out_px: match bands {
                RenderStyle::Pansharpen { params, .. } => params.hpm_halo(),
                // `Tpi { radius_m }` is a pixel radius only once resolved against this grid.
                RenderStyle::Dem {
                    algorithm, math, ..
                } => {
                    let dem = crate::algorithms::ResolvedDemGrid::from_bbox(
                        *algorithm, bbox, dst_crs, w, h,
                    );
                    dem.algorithm.halo_pixels() as usize
                        + math
                            .as_ref()
                            .map_or(0, crate::shims::ExprProgram::halo_pixels)
                }
                other => other.halo_out_px(),
            },
            ortho,
            rpc_ctx,
        },
    )
    .await?;
    render_bbox_with_geom(
        engine,
        &admission,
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
        output_target,
        fused_stats,
    )
    .await
}

#[cfg(test)]
mod tests;
