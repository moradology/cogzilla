//! Exact f64 array extraction over bounding boxes with optional orthorectification.

#[cfg(feature = "zonal")]
#[allow(unused_imports)]
use cogzilla_zonal::PolygonMaskCrsExt;
use std::sync::Arc;

use crate::PolygonMask;
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::render::NativeFootprint;
use cogzilla_kernel::{ResampleMode, footprint_cells, nearest_index_f64};
use cogzilla_proj::LonDomain;
use cogzilla_raster::{NodataFill, SampleType};
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

#[inline]
pub(crate) fn decode_mask_for_ifd(
    ifd: &cogzilla_tiff::IfdMeta,
    return_mask: bool,
) -> cogzilla_raster::DecodeMask {
    cogzilla_raster::DecodeMask::from_mask_mode(
        cogzilla_io::ifd_has_alpha_or_mask(ifd),
        return_mask,
    )
}

pub(crate) async fn fetch_blocks_for_mask_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    ifd_idx: usize,
    indices: &[Option<u32>],
    return_mask: bool,
) -> Result<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>, cogzilla_io::IoError> {
    if decode_mask_for_ifd(&cog.index.ifds[ifd_idx], return_mask)
        == cogzilla_raster::DecodeMask::Bypass
    {
        ctx.get_blocks_unmasked(cog, ifd_idx, indices).await
    } else {
        ctx.get_blocks(cog, ifd_idx, indices).await
    }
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
    bands_1based: &[u16],
    return_mask: bool,
    nodata_override: Option<f64>,
    unscale: bool,
    mut on_band: impl FnMut(usize, &cogzilla_kernel::BandSource<'_>),
) -> Result<(), TilerError> {
    let ifd = &cog.index.ifds[ifd_idx];
    let (tx0, tx1) = (c0 / ifd.tile_width, c1 / ifd.tile_width);
    let (ty0, ty1) = (r0 / ifd.tile_height, r1 / ifd.tile_height);
    let (gw, gh) = (tx1 - tx0 + 1, ty1 - ty0 + 1);
    let tile_indices = |plane: u16| -> Vec<Option<u32>> {
        (ty0..=ty1)
            .flat_map(|ty| (tx0..=tx1).map(move |tx| Some(ifd.tile_index(tx, ty, plane) as u32)))
            .collect()
    };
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
            let tiles =
                fetch_blocks_for_mask_mode(engine, cog, ifd_idx, &tile_indices(0), return_mask)
                    .await?;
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
                let tiles = fetch_blocks_for_mask_mode(
                    engine,
                    cog,
                    ifd_idx,
                    &tile_indices(b0 as u16),
                    return_mask,
                )
                .await?;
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

fn sample_integer_band<'a, T: Ord>(
    src: &cogzilla_kernel::BandSource<'a>,
    coords: (&[f64], &[f64]),
    cells: impl Fn(usize) -> (std::ops::Range<i32>, std::ops::Range<i32>),
    mode: ResampleMode,
    oblique: Option<crate::geo::PixelFootprint>,
    dst: &mut [Option<T>],
    sample: impl Fn(&cogzilla_kernel::BandSource<'a>, i32, i32) -> Option<T>,
) {
    for (i, ((&u, &v), slot)) in coords.0.iter().zip(coords.1).zip(dst).enumerate() {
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
            let (cols, rows) = cells(i);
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
    sample_exact_array_with_expr(engine, cog, req, None).await
}

/// Expression inputs are sampled in VM slot order. The first plane becomes
/// the scalar result, so even a many-band expression needs no extra plane.
pub(crate) async fn sample_exact_array_with_expr<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
    expr: Option<&crate::ExprProgram>,
) -> Result<ExactSamples, TilerError> {
    let bands = req.bands_1based.len();
    validate_bands(req.bands_1based, cog.index.full_res().samples_per_pixel)?;
    let kind = cog.index.full_res().sample_type;
    let mut samples = ExactSamples::new(req, bands, kind == req.out_kind);
    sample_exact_into(engine, cog, req, &mut samples, 0, expr).await?;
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
) -> Result<Bytes, TilerError> {
    let mut stack = sample_exact_stack(engine, cogs, slots, req, round_each_asset).await?;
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
        match sample_exact_into(engine, cog, &sub, &mut stack, plane, None).await {
            // The stack starts with NaN/None planes. Leave missed slots untouched.
            Err(TilerError::NotFound(_)) if hits > 0 || plane + 1 < slots.len() => continue,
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

async fn sample_exact_into<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    req: &ExactF64RenderRequest<'_>,
    out: &mut ExactSamples,
    first_plane: usize,
    expr: Option<&crate::ExprProgram>,
) -> Result<(), TilerError> {
    let ExactF64RenderRequest {
        mut bbox,
        dst_crs,
        native_preview,
        width,
        height,
        #[cfg(feature = "zonal")]
        poly_mask,
        #[cfg(not(feature = "zonal"))]
            poly_mask: _,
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
    if !native_preview {
        bbox = crate::geo::normalize_render_bbox(bbox, dst_crs)?;
    }
    let w = width.clamp(1, 4096) as usize;
    let h = height.clamp(1, 4096) as usize;
    let crs = if native_preview && !cog.index.is_georeferenced() {
        cogzilla_proj::CrsModel::WGS84
    } else {
        engine.get_or_build_crs(cog)?
    };
    let dlx = (bbox[2] - bbox[0]) / (w as f64);
    let dly = (bbox[3] - bbox[1]) / (h as f64);
    let rpc_ctx = if !native_preview {
        crate::ortho::resolve_cog_rpc(cog, ortho)?
    } else {
        None
    };
    let mut target_res: Option<(f64, f64)> = None;
    let ifd_idx = if native_preview {
        cog.index
            .select_preview_ifd(w, h, resample == ResampleMode::Nearest)
            .0
    } else if let Some(ref resolved) = rpc_ctx {
        let (rx, ry) = crate::ortho::target_deg_res_for_bbox(dst_crs, bbox, w, h);
        target_res = Some((rx, ry));
        crate::ortho::select_rpc_ifd(&cog.index, &resolved.model, rx, ry)
    } else {
        let cx = 0.5 * (bbox[0] + bbox[2]);
        let cy = 0.5 * (bbox[1] + bbox[3]);
        let (s0x, s0y) = crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::Unwrapped, cx, cy);
        let (s1x, s1y) =
            crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::Unwrapped, cx + dlx, cy);
        let (s2x, s2y) =
            crate::geo::dst_to_src_crs(dst_crs, &crs, LonDomain::Unwrapped, cx, cy + dly);
        let distance = |x: f64, y: f64| {
            let x = if crs.is_geographic() && (x - s0x).abs() > 180.0 {
                cogzilla_proj::unwrap_lon_near(x, s0x)
            } else {
                x
            };
            (x - s0x).hypot(y - s0y)
        };
        let rx = distance(s1x, s1y);
        let ry = distance(s2x, s2y);
        if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            target_res = Some((rx, ry));
            cog.index.select_ifd(rx, ry)
        } else {
            0
        }
    };
    let ifd = &cog.index.ifds[ifd_idx];
    let direct_grid = native_preview
        || (resample.is_footprint()
            && dst_crs == &crs
            && rpc_ctx.is_none()
            && req.poly_mask.is_none()
            && crate::geo::full_grid_bbox(ifd, bbox));
    // Source-pixel footprint of one output pixel, for widened kernels and footprint modes.
    let footprint = (!direct_grid && rpc_ctx.is_none() && resample.is_footprint())
        .then(|| crate::geo::PixelFootprint::for_rotated_ifd(ifd, &crs, dst_crs, bbox, dlx, dly))
        .flatten();
    let oblique = footprint.filter(|p| p.oblique());
    let (scale_x_f64, scale_y_f64) = if direct_grid {
        (ifd.width as f64 / w as f64, ifd.height as f64 / h as f64)
    } else if let Some(fp) = footprint {
        fp.extent()
    } else if let Some((rx, ry)) = target_res {
        let ifd_rx = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
        let ifd_ry = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
        (
            if ifd_rx > 0.0 { rx / ifd_rx } else { 1.0 },
            if ifd_ry > 0.0 { ry / ifd_ry } else { 1.0 },
        )
    } else {
        (1.0, 1.0)
    };
    let (scale_x, scale_y) = (scale_x_f64 as f32, scale_y_f64 as f32);
    let widen_kernel = cogzilla_kernel::kernel_widens(resample, scale_x, scale_y);
    let is_footprint_mode = resample.is_footprint();
    validate_bands(bands_1based, ifd.samples_per_pixel)?;

    let mut us = vec![f64::NAN; w * h];
    let mut vs = vec![f64::NAN; w * h];
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    if direct_grid {
        // Reuse the same centers for block planning and sampling.
        let center = |px, src, dst| {
            if resample == ResampleMode::Nearest {
                f64::from(cogzilla_raster::native_nearest_index(px, src, dst))
            } else {
                (px as f64 + 0.5) * (src as f64 / dst as f64) - 0.5
            }
        };
        for (px, u) in us[..w].iter_mut().enumerate() {
            *u = center(px, ifd.width, w);
        }
        min_u = us[0];
        max_u = us[w - 1];
        for py in 0..h {
            if py != 0 {
                us.copy_within(..w, py * w);
            }
            let v = center(py, ifd.height, h);
            vs[py * w..(py + 1) * w].fill(v);
        }
        min_v = vs[0];
        max_v = vs[w * h - 1];
    } else {
        #[cfg(feature = "zonal")]
        if let Some(pm) = poly_mask {
            pm.check_work_budget(w * h)?;
        }
        #[cfg(not(feature = "zonal"))]
        let touched_mask: Option<Vec<bool>> = None;
        #[cfg(feature = "zonal")]
        let touched_mask: Option<Vec<bool>> =
            poly_mask.map(|pm| pm.rasterize_all_touched_in_crs(w, h, bbox, dst_crs));
        let full = cog.index.full_res();
        let rpc_scale_x = (full.width as f64) / (ifd.width.max(1) as f64);
        let rpc_scale_y = (full.height as f64) / (ifd.height.max(1) as f64);
        let dem = if rpc_ctx.is_some()
            && let Some(ref dem_url) = ortho.dem_url
        {
            let wgs_b = crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox);
            let tres = target_res.unwrap_or((1e-5, 1e-5));
            Some(
                crate::ortho::prefetch_dem_for_wgs84_bounds(
                    engine,
                    dem_url,
                    wgs_b,
                    tres,
                    ortho.rpc_height_offset,
                )
                .await?,
            )
        } else {
            None
        };
        let lon_domain = crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
        let uv_ctx = crate::geo::DstToIfdUvContext {
            dst_crs,
            src_crs: &crs,
            lon_domain,
            crs_to_pixel: &ifd.crs_to_pixel,
            gcp_poly: ifd.gcp_poly.as_deref(),
            rpc_ctx: rpc_ctx.as_ref(),
            dem: dem.as_ref(),
            rpc_scale_x,
            rpc_scale_y,
        };
        let mut record = |idx: usize, u: f64, v: f64| {
            if u.is_finite() && v.is_finite() {
                us[idx] = u;
                vs[idx] = v;
                let overlaps = if is_footprint_mode {
                    !footprint_cells(u, scale_x_f64, ifd.width as i32).is_empty()
                        && !footprint_cells(v, scale_y_f64, ifd.height as i32).is_empty()
                } else {
                    u >= -1.0 && v >= -1.0 && u <= ifd.width as f64 && v <= ifd.height as f64
                };
                if overlaps {
                    min_u = min_u.min(u);
                    max_u = max_u.max(u);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
        };
        // As in bbox::geom, same-CRS projected reads need only the affine.
        // Geographic grids still need longitude wrapping.
        if resample == ResampleMode::Nearest
            && rpc_ctx.is_none()
            && ifd.gcp_poly.is_none()
            && crs == *dst_crs
            && ifd.crs_to_pixel.is_axis_aligned()
        {
            // Subtracting a large affine origin can put an exact interior pixel
            // edge a few ulps below the nearest-neighbor tie (e.g. 15.025°).
            let edge = |value: f64, offset: f64, size: u32| {
                let i = (value + 0.5).round();
                if i > 0.
                    && i < f64::from(size)
                    && (value + 0.5 - i).abs() <= 2. * f64::EPSILON * offset.abs()
                {
                    i - 0.5
                } else {
                    value
                }
            };
            let affine = &ifd.crs_to_pixel;
            let columns: Vec<_> = (0..w)
                .map(|px| {
                    let x = bbox[0] + (px as f64 + 0.5) * dlx;
                    let sx = if crs.is_geographic() {
                        crate::geo::dst_to_src_crs(dst_crs, &crs, lon_domain, x, 0.).0
                    } else {
                        x
                    };
                    edge(affine.a * sx + affine.c - 0.5, affine.c, ifd.width)
                })
                .collect();
            for py in 0..h {
                let y = bbox[3] - (py as f64 + 0.5) * dly;
                let v = edge(affine.e * y + affine.f - 0.5, affine.f, ifd.height);
                for (px, &u) in columns.iter().enumerate() {
                    let idx = py * w + px;
                    if touched_mask.as_ref().is_none_or(|mask| mask[idx]) {
                        record(idx, u, v);
                    }
                }
            }
        } else {
            for py in 0..h {
                let y = bbox[3] - (py as f64 + 0.5) * dly;
                for px in 0..w {
                    if touched_mask.as_ref().is_some_and(|mask| !mask[py * w + px]) {
                        continue;
                    }
                    let x = bbox[0] + (px as f64 + 0.5) * dlx;
                    let (u, v) = crate::geo::project_dst_to_ifd_uv(&uv_ctx, x, y);
                    record(py * w + px, u, v);
                }
            }
        }
    }

    let pixels = w * h;
    if !direct_grid && !allow_empty && (!min_u.is_finite() || !min_v.is_finite()) {
        let full = cog.index.full_res();
        let outside = if let Some(ref resolved) = rpc_ctx {
            ortho.dem_url.is_none()
                && !crate::ortho::wgs84_boxes_intersect(
                    resolved
                        .model
                        .wgs84_bounds(full.width, full.height, resolved.base_height)
                        .to_unwrapped_bounds()
                        .to_array(),
                    crate::ortho::wgs84_bounds_for_dst_bbox(dst_crs, bbox),
                )
        } else {
            !crate::geo::tile_box_intersects_cog(&crs, full, dst_crs, bbox)
        };
        if outside {
            return Err(TilerError::NotFound(format!(
                "bbox [{}, {}, {}, {}] is outside dataset bounds",
                bbox[0], bbox[1], bbox[2], bbox[3]
            )));
        }
    }
    if !min_u.is_finite() || !min_v.is_finite() {
        return Ok(());
    }
    let (c0, c1) = resample.fetch_bounds(min_u, max_u, scale_x_f64, widen_kernel, 0, ifd.width);
    let (r0, r1) = resample.fetch_bounds(min_v, max_v, scale_y_f64, widen_kernel, 0, ifd.height);
    for_each_band_source(
        engine,
        cog,
        ifd_idx,
        (c0, c1, r0, r1),
        bands_1based,
        return_mask,
        nodata_override,
        unscale,
        |bi, src| {
            let start = (first_plane + bi) * pixels;
            let range = start..start + pixels;
            let cells = |i: usize| {
                if direct_grid {
                    NativeFootprint::new(src, i, w, h).cells()
                } else {
                    (
                        footprint_cells(us[i], scale_x_f64, src.ifd_w()),
                        footprint_cells(vs[i], scale_y_f64, src.ifd_h()),
                    )
                }
            };
            match out {
                ExactSamples::Signed(dst) => sample_integer_band(
                    src,
                    (&us, &vs),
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
                ExactSamples::Unsigned(dst) => sample_integer_band(
                    src,
                    (&us, &vs),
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
                ExactSamples::Float(dst) => {
                    let dst = &mut dst[range];
                    for i in 0..pixels {
                        dst[i] = if src.is_complex() {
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
                                    fp.cells(us[i], vs[i], src),
                                    resample,
                                )
                            } else {
                                cogzilla_kernel::render::sample_complex_pair_f64_scaled(
                                    src,
                                    us[i],
                                    vs[i],
                                    scale_x_f64,
                                    scale_y_f64,
                                    resample,
                                )
                            };
                            cogzilla_kernel::project_complex_f64(
                                re,
                                im,
                                cogzilla_raster::ComplexMode::Amplitude,
                            )
                        } else if direct_grid && is_footprint_mode {
                            cogzilla_kernel::render::sample_native_footprint(
                                src,
                                i,
                                w,
                                h,
                                resample,
                                ifd.sample_type.storable_range().is_some() && !unscale,
                            )
                        } else if let Some(fp) = oblique {
                            fp.sample(src, us[i], vs[i], resample)
                        } else if widen_kernel {
                            cogzilla_kernel::sample_f64_kernel_widened(
                                src, us[i], vs[i], scale_x, scale_y, resample,
                            )
                        } else {
                            cogzilla_kernel::sample_f64_scaled(
                                src,
                                us[i],
                                vs[i],
                                scale_x_f64,
                                scale_y_f64,
                                resample,
                            )
                        };
                    }
                }
            }
        },
    )
    .await?;

    if let Some(prog) = expr
        && let ExactSamples::Float(values) = out
    {
        let mut slots = vec![0.; bands_1based.len()];
        for i in 0..pixels {
            // A NaN-aware expression can fill nodata within the source, but
            // must never paint outside its extent or the requested polygon.
            if !cogzilla_kernel::BandSource::axis_contains_sample_f64(us[i], ifd.width as i32)
                || !cogzilla_kernel::BandSource::axis_contains_sample_f64(vs[i], ifd.height as i32)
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
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
