//! Exact f64 array extraction over bounding boxes with optional orthorectification.

use std::sync::Arc;

use crate::PolygonMask;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::render::NativeFootprint;
use cogzilla_kernel::{ResampleMode, footprint_cells, nearest_index_f64};
use cogzilla_raster::{NodataFill, SampleType};
use cogzilla_tiff::PlanarConfig;

use crate::bbox::resolved_grid::{TileWindow, fetch_blocks_for_mask_mode};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

/// Canonical entry predicate deciding whether a render request should use the exact `f64`
/// sampling path and returning the 1-based band indices to sample (#3318).
pub(crate) fn select_exact_f64_bands<'a>(
    style: &'a crate::plan::RenderStyle,
    expr: Option<&'a crate::ExprProgram>,
    format: crate::OutputFormat,
    resample: ResampleMode,
    unscale: bool,
    allow_unscaled_raw_f64: bool,
) -> Option<&'a [u16]> {
    if !matches!(
        format,
        crate::OutputFormat::RawF64 | crate::OutputFormat::NpyF64
    ) || (unscale
        && !(allow_unscaled_raw_f64 && format == crate::OutputFormat::RawF64)
        && expr.is_none())
        || !crate::output::select::supports_exact_f64_resample(resample)
    {
        return None;
    }
    style
        .direct_band_indices()
        .or_else(|| expr.map(|p| p.used_bands.as_slice()))
}

/// Borrowed parameter bundle for [`render_exact_f64_array_with_ortho`].
#[derive(Debug, Clone, Copy)]
pub struct ExactF64RenderRequest<'a> {
    /// Target bounding box in `dst_crs` (or native pixel space when `native_preview` is `true`).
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
    /// 1-based band indices to extract.
    pub bands_1based: &'a [u16],
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply scale/offset unscaling.
    pub unscale: bool,
    /// Output sample type used when encoding `.npy` output.
    pub out_kind: cogzilla_raster::SampleType,
    /// Whether to apply embedded alpha/mask bands.
    pub return_mask: bool,
    /// When `true`, emit raw little-endian `f64` planes; otherwise emit `.npy`.
    pub as_raw_f64: bool,
    /// When `true`, return an all-nodata buffer instead of `Empty` if no pixels intersect.
    pub allow_empty: bool,
    /// Orthorectification / RPC options.
    pub ortho: &'a crate::ortho::OrthoOptions,
}

#[allow(clippy::too_many_arguments)]
async fn for_each_band_source<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ifd_idx: usize,
    (c0, c1, r0, r1): (u32, u32, u32, u32),
    hole_cols: Option<(u32, u32)>,
    bands_1based: &[u16],
    return_mask: bool,
    nodata_override: Option<f64>,
    unscale: bool,
    mut on_band: impl FnMut(usize, &cogzilla_kernel::BandSource<'_>),
) -> Result<(), TilerError> {
    let ifd = &cog.index.ifds[ifd_idx];
    let window = TileWindow::from_pixel_bounds(ifd, (c0, c1, r0, r1));
    let planes = match ifd.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => bands_1based.len().max(1),
    };
    window.check_budget(planes, hole_cols, "")?;
    let (tx0, ty0, gw, gh) = (window.tx0, window.ty0, window.grid_w(), window.grid_h());
    let mut run_band = |bi: usize,
                        b0: usize,
                        band_refs: &[Option<&cogzilla_codec::DecodedBand>]| {
        let mut src = cogzilla_kernel::BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            gw,
            gh,
            band_refs,
        )
        .with_nodata_override(nodata_override);
        if unscale {
            src = src
                .with_scale_offset_f64(cog.index.band_scale_f64(b0), cog.index.band_offset_f64(b0));
        }
        on_band(bi, &src);
    };
    match ifd.planar_config {
        PlanarConfig::Chunky => {
            let indices = window.plane_indices(ifd, 0, hole_cols);
            let tiles =
                fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
            for (bi, &b1) in bands_1based.iter().enumerate() {
                let b0 = (b1 - 1) as usize;
                let band_refs: Vec<_> = tiles
                    .iter()
                    .map(|t| t.as_ref().and_then(|dt| dt.bands.get(b0)))
                    .collect();
                run_band(bi, b0, &band_refs);
            }
        }
        PlanarConfig::Planar => {
            for (bi, &b1) in bands_1based.iter().enumerate() {
                let b0 = (b1 - 1) as usize;
                let indices = window.plane_indices(ifd, b0 as u16, hole_cols);
                let tiles =
                    fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &indices, return_mask).await?;
                let band_refs: Vec<_> = tiles
                    .iter()
                    .map(|t| t.as_ref().and_then(|dt| dt.bands.first()))
                    .collect();
                run_band(bi, b0, &band_refs);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sample_integer_band<'a, T: Ord>(
    src: &cogzilla_kernel::BandSource<'a>,
    coords: &crate::bbox::geom::ExactCoords,
    w: usize,
    h: usize,
    cells: impl Fn(usize, f64, f64) -> (std::ops::Range<i32>, std::ops::Range<i32>),
    mode: ResampleMode,
    oblique: Option<crate::geo::PixelFootprint>,
    dst: &mut [Option<T>],
    sample: impl Fn(&cogzilla_kernel::BandSource<'a>, i32, i32) -> Option<T>,
) {
    for py in 0..h {
        let row = coords.row(py, w);
        let row_base = py * w;
        let dst_row = &mut dst[row_base..row_base + w];
        for (px, slot) in dst_row.iter_mut().enumerate() {
            let u = row.u[px];
            let v = row.v[px * row.v_step];
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            *slot = if mode == ResampleMode::Nearest {
                sample(src, nearest_index_f64(u), nearest_index_f64(v))
            } else if let Some(fp) = oblique {
                fp.extrema(u, v, src, mode == ResampleMode::Min, |x, y| {
                    sample(src, x, y)
                })
            } else {
                let (cols, rows) = cells(row_base + px, u, v);
                let cells = rows.flat_map(|y| cols.clone().map(move |x| (x, y)));
                let values = cells.filter_map(|(x, y)| sample(src, x, y));
                if mode == ResampleMode::Min {
                    values.min()
                } else {
                    values.max()
                }
            };
        }
    }
}

fn resolve_exact_nodata<T>(
    return_mask: bool,
    nodata_override: Option<f64>,
    native_nodata: Option<T>,
    nodata_f64: Option<f64>,
    convert: impl Fn(f64) -> Option<T>,
) -> Option<T> {
    if return_mask {
        return None;
    }
    nodata_override.map_or_else(
        || native_nodata.or_else(|| nodata_f64.and_then(&convert)),
        &convert,
    )
}

fn validate_bands(bands_1based: &[u16], samples_per_pixel: u16) -> Result<(), TilerError> {
    for &b in bands_1based {
        if b == 0 || b > samples_per_pixel {
            return Err(TilerError::band_out_of_range(
                usize::from(b),
                usize::from(samples_per_pixel),
            ));
        }
    }
    Ok(())
}

/// Render a wide numeric bbox, preview, feature, or tile without narrowing samples to f32.
pub async fn render_exact_f64_array_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let samples = sample_exact_array(engine, cog, req).await?;
    Ok(samples.encode(req, Some(&cog.index), req.bands_1based.len()))
}

pub(crate) async fn sample_exact_array<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
) -> Result<ExactSamples, TilerError> {
    sample_exact_array_with_expr(engine, cog, req, None, false).await
}

/// Expression inputs are sampled in VM slot order. The first plane becomes
/// the scalar result, so even a many-band expression needs no extra plane.
/// `fractional_average` is [`crate::bbox::BboxRenderRequest::fractional_average`].
pub(crate) async fn sample_exact_array_with_expr<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
    expr: Option<&crate::ExprProgram>,
    fractional_average: bool,
) -> Result<ExactSamples, TilerError> {
    let bands = req.bands_1based.len();
    validate_bands(req.bands_1based, cog.index.full_res().samples_per_pixel)?;
    let kind = cog.index.full_res().sample_type;
    let mut samples = ExactSamples::new(req, bands, kind == req.out_kind);
    sample_exact_into(
        engine,
        cog,
        req,
        ExactPlanes::Samples(&mut samples),
        0,
        expr,
        fractional_average,
    )
    .await?;
    if expr.is_some()
        && let ExactSamples::Float(values) = &mut samples
    {
        values.truncate(values.len() / bands);
    }
    Ok(samples)
}

pub(crate) enum ExactSamples {
    Signed(Vec<Option<i64>>),
    Unsigned(Vec<Option<u64>>),
    Float(Vec<f64>),
}

impl ExactSamples {
    pub(crate) fn mask_partial_rgb(&mut self) {
        fn mask<T: Copy>(values: &mut [T], invalid: impl Fn(T) -> bool, absent: T) {
            let pixels = values.len() / 3;
            let (r, gb) = values.split_at_mut(pixels);
            let (g, b) = gb.split_at_mut(pixels);
            for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
                if invalid(*r) || invalid(*g) || invalid(*b) {
                    (*r, *g, *b) = (absent, absent, absent);
                }
            }
        }
        match self {
            Self::Float(v) => mask(v, |x| !x.is_finite(), f64::NAN),
            Self::Signed(v) => mask(v, |x| x.is_none(), None),
            Self::Unsigned(v) => mask(v, |x| x.is_none(), None),
        }
    }

    fn new(req: &ExactF64RenderRequest<'_>, bands: usize, preserve: bool) -> Self {
        let len = req.width.clamp(1, 4096) as usize * req.height.clamp(1, 4096) as usize * bands;
        match (preserve && req.integer_planes(), req.out_kind) {
            (true, SampleType::Int64) => Self::Signed(vec![None; len]),
            (true, SampleType::Uint64) => Self::Unsigned(vec![None; len]),
            _ => Self::Float(vec![f64::NAN; len]),
        }
    }

    pub(crate) fn encode(
        self,
        req: &ExactF64RenderRequest<'_>,
        fill: Option<&cogzilla_tiff::CogIndex>,
        bands: usize,
    ) -> Bytes {
        self.encode_with_fills(req, fill, bands, None)
    }

    fn encode_with_fills(
        self,
        req: &ExactF64RenderRequest<'_>,
        fill: Option<&cogzilla_tiff::CogIndex>,
        bands: usize,
        per_band: Option<&[f64]>,
    ) -> Bytes {
        let (w, h) = (
            req.width.clamp(1, 4096) as usize,
            req.height.clamp(1, 4096) as usize,
        );
        let mask = req.return_mask;
        let nd = fill.and(req.nodata_override);
        let native_nd = fill.and_then(|index| index.nodata_f64);
        match self {
            Self::Signed(vals) => cogzilla_kernel::encode_npy_exact_i64(
                &vals,
                bands,
                h,
                w,
                resolve_exact_nodata(
                    mask,
                    nd,
                    fill.and_then(|index| index.nodata_i64),
                    native_nd,
                    cogzilla_raster::exact_i64_from_f64,
                ),
                mask,
            ),
            Self::Unsigned(vals) => cogzilla_kernel::encode_npy_exact_u64(
                &vals,
                bands,
                h,
                w,
                resolve_exact_nodata(
                    mask,
                    nd,
                    fill.and_then(|index| index.nodata_u64),
                    native_nd,
                    cogzilla_raster::exact_u64_from_f64,
                ),
                mask,
            ),
            Self::Float(vals) if req.as_raw_f64 => crate::encode::f64_slice_to_le_bytes(&vals),
            Self::Float(vals) => {
                let absent = crate::output::select::npy_absent_fill(
                    req.unscale,
                    mask,
                    nd.or(native_nd)
                        .or_else(|| fill.and_then(|index| index.nodata).map(f64::from)),
                );
                let round = crate::array_type::ArrayRule::Data {
                    unscale: req.unscale,
                    resampled: fill.is_some() && req.resample != ResampleMode::Nearest,
                }
                .rounding(req.out_kind);
                cogzilla_kernel::encode_npy_typed_f64_with(
                    &vals,
                    bands,
                    h,
                    w,
                    req.out_kind,
                    per_band.map_or(NodataFill::Uniform(absent), NodataFill::PerBand),
                    mask,
                    |v| round.map_or(v, |f| f(v)),
                )
            }
        }
    }
}

impl ExactF64RenderRequest<'_> {
    pub(crate) fn integer_planes(&self) -> bool {
        matches!(self.out_kind, SampleType::Uint64 | SampleType::Int64)
            && !self.as_raw_f64
            && !self.unscale
            && matches!(
                self.resample,
                ResampleMode::Nearest | ResampleMode::Min | ResampleMode::Max
            )
    }
}

/// For stacks each logical band selects one asset. A single COG can supply several bands.
pub(crate) fn exact_output_kind(cogs: &[Arc<OpenedCog>], bands: &[u16]) -> SampleType {
    if cogs.len() == 1 {
        return cogs[0].index.full_res().sample_type;
    }
    crate::array_type::wider_type_many(
        bands
            .iter()
            .filter_map(|b| cogs.get(usize::from(b.checked_sub(1)?)))
            .map(|cog| cog.index.full_res().sample_type),
    )
    .unwrap_or(SampleType::Float64)
}

/// Stack in the promoted dtype. Smaller integer planes are exactly representable in f64.
pub(crate) async fn render_exact_stack<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    slots: &[(usize, u16)],
    req: ExactF64RenderRequest<'_>,
    round_each_asset: bool,
    style: &crate::RenderStyle,
    fractional_average: bool,
) -> Result<Bytes, TilerError> {
    let mut stack = sample_exact_stack(
        engine,
        cogs,
        slots,
        req,
        round_each_asset,
        fractional_average,
    )
    .await?;
    if req.return_mask && style.requires_all_rgb_valid() {
        stack.mask_partial_rgb();
    }
    let fill = (!round_each_asset).then_some(cogs[0].index.as_ref());
    if req.return_mask || req.as_raw_f64 || req.unscale {
        return Ok(stack.encode(&req, fill, slots.len()));
    }
    // The selected slots are already in output order, including repeated assets.
    let sources = slots.iter().map(|&(slot, _)| cogs[slot].index.as_ref());
    let nd = req.nodata_override;
    let pixels = req.width.clamp(1, 4096) as usize * req.height.clamp(1, 4096) as usize;
    match &mut stack {
        ExactSamples::Float(_) => {
            let fills: Vec<_> = sources
                .map(|index| {
                    nd.or(index.nodata_f64)
                        .or_else(|| index.nodata.map(f64::from))
                        .unwrap_or(f64::NAN)
                })
                .collect();
            Ok(stack.encode_with_fills(&req, fill, slots.len(), Some(&fills)))
        }
        ExactSamples::Signed(values) => {
            fill_integer_planes(
                values,
                pixels,
                sources.map(|index| {
                    resolve_exact_nodata(
                        false,
                        nd,
                        index.nodata_i64,
                        index.nodata_f64,
                        cogzilla_raster::exact_i64_from_f64,
                    )
                }),
            );
            Ok(stack.encode(&req, None, slots.len()))
        }
        ExactSamples::Unsigned(values) => {
            fill_integer_planes(
                values,
                pixels,
                sources.map(|index| {
                    resolve_exact_nodata(
                        false,
                        nd,
                        index.nodata_u64,
                        index.nodata_f64,
                        cogzilla_raster::exact_u64_from_f64,
                    )
                }),
            );
            Ok(stack.encode(&req, None, slots.len()))
        }
    }
}

// Keep native 64-bit integer sentinels exact, including values beyond 2^53.
fn fill_integer_planes<T: Copy>(
    values: &mut [Option<T>],
    pixels: usize,
    fills: impl Iterator<Item = Option<T>>,
) {
    for (plane, fill) in values.chunks_exact_mut(pixels).zip(fills) {
        if let Some(fill) = fill {
            for value in plane {
                value.get_or_insert(fill);
            }
        }
    }
}

pub(crate) async fn sample_exact_stack<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    slots: &[(usize, u16)],
    req: ExactF64RenderRequest<'_>,
    round_each_asset: bool,
    fractional_average: bool,
) -> Result<ExactSamples, TilerError> {
    for &(slot, band) in slots {
        validate_bands(&[band], cogs[slot].index.full_res().samples_per_pixel)?;
    }
    let mut stack = ExactSamples::new(&req, slots.len(), true);
    let pixels = req.width.clamp(1, 4096) as usize * req.height.clamp(1, 4096) as usize;
    let mut hits = 0;
    for (plane, &(slot, band)) in slots.iter().enumerate() {
        let cog = &cogs[slot];
        let sub = ExactF64RenderRequest {
            bands_1based: &[band],
            ..req
        };
        match sample_exact_into(
            engine,
            cog,
            &sub,
            ExactPlanes::Samples(&mut stack),
            plane,
            None,
            fractional_average,
        )
        .await
        {
            // The stack starts with NaN/None planes. Leave missed slots untouched.
            Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_))
                if hits > 0 || plane + 1 < slots.len() =>
            {
                continue;
            }
            result => result?,
        }
        hits += 1;
        if let ExactSamples::Float(vals) = &mut stack
            && let Some(round) = crate::array_type::SceneRounding::of(
                round_each_asset && !req.as_raw_f64,
                cog.index.full_res().sample_type,
                req.resample,
            )
        {
            round.apply_all(&mut vals[plane * pixels..(plane + 1) * pixels]);
        }
    }
    Ok(stack)
}

/// What [`sample_exact_into`] writes for each requested band.
enum ExactPlanes<'a> {
    Samples(&'a mut ExactSamples),
    /// Whether the source pixel nearest to each output pixel holds a value besides `nodata`.
    #[cfg(feature = "writer")]
    Present {
        out: &'a mut [bool],
        nodata: f64,
    },
}

/// Mark the output pixels, per requested band, whose nearest source pixel holds a value besides
/// `nodata`, be it `NaN`. Decoding turns nodata into `NaN` too, so `cog` must be a view without it.
#[cfg(feature = "writer")]
pub(crate) async fn present_samples<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
    nodata: f64,
) -> Result<Vec<bool>, TilerError> {
    validate_bands(req.bands_1based, cog.index.full_res().samples_per_pixel)?;
    let pixels = req.width.clamp(1, 4096) as usize * req.height.clamp(1, 4096) as usize;
    let mut out = vec![false; pixels * req.bands_1based.len()];
    let planes = ExactPlanes::Present {
        out: &mut out,
        nodata,
    };
    sample_exact_into(engine, cog, req, planes, 0, None, false).await?;
    Ok(out)
}

async fn sample_exact_into<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
    mut out: ExactPlanes<'_>,
    first_plane: usize,
    expr: Option<&crate::ExprProgram>,
    fractional_average: bool,
) -> Result<(), TilerError> {
    let ExactF64RenderRequest {
        mut bbox,
        dst_crs,
        native_preview,
        width,
        height,
        poly_mask,
        bands_1based,
        resample,
        nodata_override,
        unscale,
        out_kind: _,
        return_mask,
        as_raw_f64: _,
        allow_empty,
        ortho,
    } = *req;
    let need_validity = return_mask;
    if !native_preview {
        bbox = crate::geo::normalize_render_bbox(bbox, dst_crs)?;
    }
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(cog, ortho)?
    } else {
        None
    };
    let preview_mode = native_preview.then_some(resample);
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        crate::bbox::select_ifd_for_bbox_with_affine(
            engine,
            cog,
            bbox,
            None,
            dst_crs,
            preview_mode,
            w,
            h,
            rpc_ctx.as_ref(),
        )?;
    let target_res =
        (target_rx.is_finite() && target_ry.is_finite() && target_rx > 0.0 && target_ry > 0.0)
            .then_some((target_rx, target_ry));
    let ifd = &cog.index.ifds[ifd_idx];
    let crate::bbox::geom::FootprintGridParams {
        direct_grid,
        footprint,
        scale_x_f64,
        scale_y_f64,
        integer_average,
    } = crate::bbox::geom::resolve_footprint_grid_params(
        cog,
        ifd,
        &crs,
        dst_crs,
        bbox,
        None,
        dlx,
        dly,
        w,
        h,
        native_preview,
        resample,
        req.poly_mask.is_some(),
        rpc_ctx.as_ref(),
        target_rx,
        target_ry,
    );
    let oblique = footprint.filter(|p| p.oblique());
    let (scale_x, scale_y) = (scale_x_f64 as f32, scale_y_f64 as f32);
    let widen_kernel = cogzilla_kernel::kernel_widens(resample, scale_x, scale_y);
    let is_footprint_mode = resample.is_footprint();
    let integer = ifd.sample_type.storable_range().is_some() && !unscale;
    // GDAL keeps the source type through resampling, whichever way either grid is turned (#3337).
    // Samples that feed a computation keep their fraction.
    let rounds =
        integer && resample == ResampleMode::Average && expr.is_none() && !fractional_average;
    validate_bands(bands_1based, ifd.samples_per_pixel)?;

    let crate::bbox::geom::BboxUvF64Grid {
        coords,
        min_u,
        max_u,
        min_v,
        max_v,
    } = crate::bbox::geom::project_bbox_uv_f64(
        engine,
        cog,
        ifd_idx,
        crate::bbox::geom::ProjectBboxUvF64Params {
            crs: &crs,
            dst_crs,
            bbox,
            dlx,
            dly,
            w,
            h,
            direct_grid,
            scale_x_f64,
            scale_y_f64,
            resample,
            poly_mask,
            rpc_ctx: rpc_ctx.as_ref(),
            ortho,
            target_res,
        },
    )
    .await?;

    let pixels = w * h;
    if !direct_grid && !allow_empty && (!min_u.is_finite() || !min_v.is_finite()) {
        crate::bbox::geom::check_bbox_intersects_cog(
            cog,
            &crs,
            dst_crs,
            bbox,
            rpc_ctx.as_ref(),
            ortho.dem_url.is_some(),
        )?;
    }
    if !min_u.is_finite() || !min_v.is_finite() {
        return Ok(());
    }
    let (c0, c1) = resample.fetch_bounds(min_u, max_u, scale_x_f64, widen_kernel, 0, ifd.width);
    let (r0, r1) = resample.fetch_bounds(min_v, max_v, scale_y_f64, widen_kernel, 0, ifd.height);
    let hole_cols = if !direct_grid && let Some(u_axis) = coords.u_axis() {
        let window = TileWindow::from_pixel_bounds(ifd, (c0, c1, r0, r1));
        crate::bbox::geom::antimeridian_hole_iter(
            u_axis.iter().copied(),
            f64::is_finite,
            (window.tx0, window.tx1),
            ifd.tiles_across,
            ifd.tile_width,
            |u| resample.fetch_bounds(u, u, scale_x_f64, widen_kernel, 0, ifd.width),
        )
    } else {
        None
    };
    for_each_band_source(
        engine,
        cog,
        ifd_idx,
        (c0, c1, r0, r1),
        hole_cols,
        bands_1based,
        need_validity,
        nodata_override,
        unscale,
        |bi, src| {
            let start = (first_plane + bi) * pixels;
            let range = start..start + pixels;
            let cells = |i: usize, u: f64, v: f64| {
                if direct_grid {
                    NativeFootprint::new(src, i, w, h).cells()
                } else {
                    (
                        footprint_cells(u, scale_x_f64, src.ifd_w()),
                        footprint_cells(v, scale_y_f64, src.ifd_h()),
                    )
                }
            };
            match &mut out {
                #[cfg(feature = "writer")]
                ExactPlanes::Present { out: dst, nodata } => {
                    // `Float32` files store the nearest value to their nodata text.
                    let narrow = ifd.sample_type == SampleType::Float32;
                    let nodata = if narrow {
                        f64::from(*nodata as f32)
                    } else {
                        *nodata
                    };
                    for (py, dst_row) in dst[range].chunks_exact_mut(w).enumerate() {
                        let row = coords.row(py, w);
                        for (px, slot) in dst_row.iter_mut().enumerate() {
                            let (u, v) = (row.u[px], row.v[px * row.v_step]);
                            *slot = u.is_finite()
                                && v.is_finite()
                                && src
                                    .stored_f64(nearest_index_f64(u), nearest_index_f64(v))
                                    .is_some_and(|sample| sample != nodata);
                        }
                    }
                }
                ExactPlanes::Samples(ExactSamples::Signed(dst)) => sample_integer_band(
                    src,
                    &coords,
                    w,
                    h,
                    cells,
                    resample,
                    oblique,
                    &mut dst[range],
                    |src, x, y| {
                        if ifd.sample_type == SampleType::Int64 {
                            src.sample_i64_checked(x, y)
                        } else {
                            cogzilla_raster::exact_i64_from_f64(src.sample_f64_checked(x, y))
                        }
                    },
                ),
                ExactPlanes::Samples(ExactSamples::Unsigned(dst)) => sample_integer_band(
                    src,
                    &coords,
                    w,
                    h,
                    cells,
                    resample,
                    oblique,
                    &mut dst[range],
                    |src, x, y| {
                        if ifd.sample_type == SampleType::Uint64 {
                            src.sample_u64_checked(x, y)
                        } else {
                            cogzilla_raster::exact_u64_from_f64(src.sample_f64_checked(x, y))
                        }
                    },
                ),
                ExactPlanes::Samples(ExactSamples::Float(dst)) => {
                    let dst = &mut dst[range];
                    for py in 0..h {
                        let row = coords.row(py, w);
                        let row_base = py * w;
                        let dst_row = &mut dst[row_base..row_base + w];
                        for (px, out_px) in dst_row.iter_mut().enumerate() {
                            let i = row_base + px;
                            let u = row.u[px];
                            let v = row.v[px * row.v_step];
                            *out_px = if src.is_complex() {
                                let (re, im) = if direct_grid && is_footprint_mode {
                                    let fp = NativeFootprint::new(src, i, w, h);
                                    cogzilla_kernel::render::sample_complex_footprint_f64(
                                        src,
                                        fp.weighted_cells(),
                                        resample,
                                    )
                                } else if let Some(fp) = oblique {
                                    cogzilla_kernel::render::sample_complex_footprint_f64(
                                        src,
                                        fp.cells(u, v, src),
                                        resample,
                                    )
                                } else {
                                    cogzilla_kernel::render::sample_complex_pair_f64_scaled(
                                        src,
                                        u,
                                        v,
                                        scale_x_f64,
                                        scale_y_f64,
                                        resample,
                                    )
                                };
                                // `select_exact_f64_bands` only selects non-`Complex` passthrough
                                // styles; explicit `RenderStyle::Complex` modes (including
                                // incoherent power footprints for `Intensity`/`Db` and 2-band
                                // `Coherence`) use the dedicated complex kernel. Raw passthrough
                                // of complex COGs defaults to `Amplitude`.
                                cogzilla_kernel::project_complex_f64(
                                    re,
                                    im,
                                    cogzilla_raster::ComplexMode::Amplitude,
                                )
                            } else if direct_grid && is_footprint_mode {
                                let value = cogzilla_kernel::render::sample_native_footprint(
                                    src, i, w, h, resample, integer,
                                );
                                if rounds { value.round() } else { value }
                            } else if rounds && let Some(average) = &integer_average {
                                average.sample(src, (px, py), (u, v))
                            } else if is_footprint_mode {
                                match oblique {
                                    Some(fp) => fp.sample(src, u, v, resample),
                                    None => cogzilla_kernel::sample_f64_scaled(
                                        src,
                                        u,
                                        v,
                                        scale_x_f64,
                                        scale_y_f64,
                                        resample,
                                    ),
                                }
                            } else if widen_kernel {
                                cogzilla_kernel::sample_f64_kernel_widened(
                                    src, u, v, scale_x, scale_y, resample,
                                )
                            } else {
                                cogzilla_kernel::sample_f64_scaled(
                                    src,
                                    u,
                                    v,
                                    scale_x_f64,
                                    scale_y_f64,
                                    resample,
                                )
                            };
                        }
                    }
                }
            }
        },
    )
    .await?;

    if let Some(prog) = expr
        && let ExactPlanes::Samples(ExactSamples::Float(values)) = out
    {
        let mut slots = vec![0.; bands_1based.len()];
        for py in 0..h {
            let row = coords.row(py, w);
            let row_base = py * w;
            for px in 0..w {
                let i = row_base + px;
                let u = row.u[px];
                let v = row.v[px * row.v_step];
                // A NaN-aware expression can fill nodata within the source, but
                // must never paint outside its extent or the requested polygon.
                if !cogzilla_kernel::BandSource::axis_contains_sample_f64(u, ifd.width as i32)
                    || !cogzilla_kernel::BandSource::axis_contains_sample_f64(v, ifd.height as i32)
                {
                    values[i] = f64::NAN;
                    continue;
                }
                for (b, slot) in slots.iter_mut().enumerate() {
                    *slot = values[b * pixels + i];
                }
                values[i] = prog.eval_f64(&slots);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
