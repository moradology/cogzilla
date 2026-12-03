//! Zarr scalar/RGBA plane encoding (GeoTIFF, NPY, PNG/WebP/JPEG, DEM/Terrain/Speckle).

use bytes::Bytes;
use cogzilla_tiff::geotiff::{
    GeoTiffWriteOptions, encode_geotiff_f32_with_options, encode_geotiff_from_npy_with_options,
    encode_geotiff_rgba_with_options, write_geotiff_typed_f32_chw_with_options,
    write_geotiff_typed_f64_with_nodata_and_options,
};
use cogzilla_kernel::{
    BandSource, ColormapName, DemAlgorithm, DemStencil3x3, OutputFormat, ResampleMode,
    encode_npy_header, encode_npy_typed, encode_npy_typed_f64, encode_terrain_pixel,
    eval_dem_stencil, eval_tpi_windowed,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_zarr::{ArrayMeta, ZarrWindowBlocks};

use crate::encode::encode_rgba_output;

use super::grid_coords::ZarrExactInt64Plane;
use super::selection::{
    ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec,
};

/// Returns `Some(SampleType::Int64 | SampleType::Uint64)` when a Zarr render should take the
/// lossless 64-bit integer nearest-neighbor path (no float rounding above `±2^53`).
pub fn zarr_exact_int64_dtype(
    meta: &ArrayMeta,
    opts: &ZarrRenderOpts,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    if !matches!(meta.dtype, SampleType::Int64 | SampleType::Uint64)
        || opts.resample != ResampleMode::Nearest
        || selection.is_temporal()
        || opts.has_expression
        || opts.has_algorithm
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || opts.has_colormap_override
        || opts.has_color_formula
        || (opts.unscale && meta.scale_offset_f64().is_some())
    {
        return None;
    }
    Some(meta.dtype)
}

/// Parameters for [`encode_zarr_exact_int64_plane`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrExactInt64EncodeParams<'a> {
    pub plane: &'a ZarrExactInt64Plane,
    pub out_w: u32,
    pub out_h: u32,
    pub dst_bounds: [f64; 4],
    pub dst_epsg: u16,
    pub return_mask: bool,
    pub tiff_options: GeoTiffWriteOptions,
    pub fmt: OutputFormat,
}

/// Encode an exact 64-bit integer plane (`<i8` or `<u8`) as `.npy` or planar 64-bit integer
/// GeoTIFF without any `f64` round-trip.
pub fn encode_zarr_exact_int64_plane(params: &ZarrExactInt64EncodeParams<'_>) -> Bytes {
    let ZarrExactInt64EncodeParams {
        plane,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        return_mask,
        tiff_options,
        fmt,
    } = *params;
    if !matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
        return Bytes::new();
    }
    let pixels = (out_w as usize) * (out_h as usize);
    let planes = 1 + usize::from(return_mask);
    let descr = match plane {
        ZarrExactInt64Plane::I64 { .. } => "<i8",
        ZarrExactInt64Plane::U64 { .. } => "<u8",
    };
    let hdr = encode_npy_header(descr, &[planes, out_h as usize, out_w as usize]);
    let mut out = Vec::with_capacity(hdr.len() + planes * pixels * 8);
    out.extend_from_slice(&hdr);
    match plane {
        ZarrExactInt64Plane::I64 { vals, valid } => {
            for (&v, &ok) in vals.iter().zip(valid.iter()).take(pixels) {
                out.extend_from_slice(&(if ok { v } else { 0i64 }).to_le_bytes());
            }
            if return_mask {
                for &ok in valid.iter().take(pixels) {
                    let m = if ok { i64::MAX } else { i64::MIN };
                    out.extend_from_slice(&m.to_le_bytes());
                }
            }
        }
        ZarrExactInt64Plane::U64 { vals, valid } => {
            for (&v, &ok) in vals.iter().zip(valid.iter()).take(pixels) {
                out.extend_from_slice(&(if ok { v } else { 0u64 }).to_le_bytes());
            }
            if return_mask {
                for &ok in valid.iter().take(pixels) {
                    let m = if ok { u64::MAX } else { u64::MIN };
                    out.extend_from_slice(&m.to_le_bytes());
                }
            }
        }
    }
    let npy = Bytes::from(out);
    match fmt {
        OutputFormat::Npy => npy,
        OutputFormat::RawF32 => encode_geotiff_from_npy_with_options(
            &npy,
            dst_bounds,
            dst_epsg,
            return_mask,
            tiff_options,
        )
        .unwrap_or_default(),
        _ => Bytes::new(),
    }
}

pub fn zarr_wide_f64_dtype(
    meta: &ArrayMeta,
    opts: &ZarrRenderOpts,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    let has_cf_unscale =
        opts.unscale && !meta.dtype.is_complex() && meta.scale_offset_f64().is_some();
    if (!meta.dtype.needs_f64() && !has_cf_unscale)
        || selection.is_temporal()
        || opts.has_expression
        || opts.has_algorithm
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || opts.has_colormap_override
        || opts.has_color_formula
    {
        return None;
    }
    if has_cf_unscale {
        Some(SampleType::Float64)
    } else {
        Some(meta.dtype)
    }
}

/// Parameters for [`encode_zarr_f64_plane`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrF64EncodeParams<'a> {
    pub vals: &'a [f64],
    pub out_w: u32,
    pub out_h: u32,
    pub dst_bounds: [f64; 4],
    pub dst_epsg: u16,
    pub out_dtype: SampleType,
    pub nodata: Option<f64>,
    pub return_mask: bool,
    pub tiff_options: GeoTiffWriteOptions,
    pub fmt: OutputFormat,
}

pub fn encode_zarr_f64_plane(params: &ZarrF64EncodeParams<'_>) -> Bytes {
    let ZarrF64EncodeParams {
        vals,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        out_dtype,
        nodata,
        return_mask,
        tiff_options,
        fmt,
    } = *params;
    match fmt {
        OutputFormat::Npy => encode_npy_typed_f64(
            vals,
            1,
            out_h as usize,
            out_w as usize,
            out_dtype,
            nodata,
            return_mask,
        ),
        OutputFormat::RawF32 => write_geotiff_typed_f64_with_nodata_and_options(
            vals,
            1,
            out_dtype,
            nodata,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: out_w,
                height: out_h,
                bbox: dst_bounds,
                epsg: dst_epsg,
                return_mask,
                options: tiff_options,
            },
        ),
        _ => Bytes::new(),
    }
}

/// Construct a [`BandSource`] pointing at decoded Zarr window blocks.
pub fn window_blocks_as_band_source<'a>(
    wb: &'a ZarrWindowBlocks,
    block_refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
) -> BandSource<'a> {
    let mut src = BandSource::new(
        wb.window.ifd_w,
        wb.window.ifd_h,
        wb.window.tile_w,
        wb.window.tile_h,
        wb.window.tx0,
        wb.window.ty0,
        wb.window.grid_w,
        wb.window.grid_h,
        block_refs,
    );
    if let Some((scale, offset)) = wb.scale_offset {
        src = src.with_scale_offset_f64(scale, offset);
    }
    src
}

/// Wrap decoded Zarr window blocks in a [`BandSource`] with CF scale/offset configured.
///
/// Nodata masking (including any request-level `nodata` override) is applied at the Zarr chunk
/// decode boundary by [`read_zarr_window`](super::selection::read_zarr_window), so `BandSource`
/// does not re-mask post-decode (#1250).
pub fn configure_band_source<'a>(
    wb: &'a ZarrWindowBlocks,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    dtype: SampleType,
    unscale: bool,
    nodata: Option<f64>,
    selection: &ZarrBandSelection,
) -> BandSource<'a> {
    let _ = (dtype, nodata);
    let mut src = window_blocks_as_band_source(wb, refs);
    if !selection.is_temporal() && !unscale {
        src = src.without_scale_offset();
    }
    src
}

pub fn f32_plane_to_le_bytes(plane: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.len() * 4);
    for &v in plane {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_zarr_npy(plane: &[f32], out_w: u32, out_h: u32, return_mask: bool) -> Bytes {
    encode_npy_typed(
        plane,
        1,
        out_h as usize,
        out_w as usize,
        SampleType::Float32,
        None,
        return_mask,
    )
}

pub fn resolve_zarr_tif_dtype(
    src_dtype: SampleType,
    opts: &ZarrRenderOpts,
    spec: Option<&ZarrRenderSpec>,
    is_temporal: bool,
) -> SampleType {
    if is_temporal
        || opts.unscale
        || opts.complex_mode.is_some()
        || spec.is_some_and(|s| s.expr.is_some() || s.alg.is_some())
    {
        return SampleType::Float32;
    }
    match src_dtype {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            SampleType::Uint8
        }
        SampleType::Int8 => SampleType::Int8,
        SampleType::Uint12 | SampleType::Uint16 => SampleType::Uint16,
        SampleType::Int16 => SampleType::Int16,
        SampleType::Uint32 => SampleType::Uint32,
        SampleType::Int32 => SampleType::Int32,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64 => SampleType::Float32,
        _ => SampleType::Float32,
    }
}

pub fn encode_zarr_raw_tif(
    raw_f32_le: &[u8],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    kind: SampleType,
) -> Bytes {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (out_w, out_h, raw_f32_le, dst_bounds, dst_epsg, opts, kind);
        return Bytes::new();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
    if kind == SampleType::Float32 && !opts.return_mask {
        return encode_geotiff_f32_with_options(
            out_w,
            out_h,
            raw_f32_le,
            dst_bounds,
            dst_epsg,
            false,
            opts.tiff_options,
        );
    }
    let npix = (out_w as usize) * (out_h as usize);
    let mut alpha = vec![0.0f32; npix];
    for (i, chunk) in raw_f32_le.chunks_exact(4).enumerate().take(npix) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_finite() {
            alpha[i] = 255.0;
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        raw_f32_le,
        kind,
        opts.return_mask.then_some(alpha.as_slice()),
        opts.nodata,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: out_w,
            height: out_h,
            bbox: dst_bounds,
            epsg: dst_epsg,
            return_mask: opts.return_mask,
            options: opts.tiff_options,
        },
    )
    }
}

/// Convert pixel `(dx, dy)` in `dst_epsg` units to physical ground meters when requested.
pub(super) fn zarr_ground_meters_dxy(
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    scale_ground_meters: bool,
    min_clamp: f64,
) -> (f64, f64) {
    let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
        .abs()
        .max(1e-12);
    let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
        .abs()
        .max(1e-12);
    if scale_ground_meters
        && let Ok(dst_model) = CrsModel::from_epsg(dst_epsg)
    {
        let mid_y = 0.5 * (dst_bounds[1] + dst_bounds[3]);
        if dst_model.is_geographic() {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_y);
            dx = (dx * mx).max(min_clamp);
            dy = (dy * my).max(min_clamp);
        } else if matches!(dst_model, CrsModel::Epsg3857) {
            let c = cogzilla_proj::mercator_cos_lat(mid_y);
            dx = (dx * c).max(min_clamp);
            dy = (dy * c).max(min_clamp);
        }
    }
    (dx, dy)
}

fn encode_rgba_for_format(
    rgba: &[u8],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    fmt: OutputFormat,
) -> Bytes {
    let (w, h) = (out_w as usize, out_h as usize);
    match fmt {
        OutputFormat::Npy => {
            let npix = w * h;
            let mut planes = vec![f32::NAN; npix * 3];
            for i in 0..npix {
                if rgba[i * 4 + 3] > 0 {
                    planes[i] = f32::from(rgba[i * 4]);
                    planes[npix + i] = f32::from(rgba[i * 4 + 1]);
                    planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
                }
            }
            encode_npy_typed(&planes, 3, h, w, SampleType::Uint8, None, opts.return_mask)
        }
        OutputFormat::RawF32 => encode_geotiff_rgba_with_options(
            out_w,
            out_h,
            rgba,
            dst_bounds,
            dst_epsg,
            opts.return_mask,
            opts.tiff_options,
        ),
        _ => encode_rgba_output(w, h, rgba, fmt, opts.return_mask),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_plane_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    encode_zarr_plane_with_halo_typed(
        plane,
        out_w,
        out_h,
        0,
        dst_bounds,
        dst_epsg,
        opts,
        spec,
        fmt,
        src_dtype,
        is_temporal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_plane_with_halo_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    halo: usize,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    let w = out_w as usize;
    let h = out_h as usize;
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;

    let (speckle_pre, speckle_rescale): (Option<Vec<f32>>, Option<(f32, f32)>) =
        if let Some(ZarrAlg::Speckle(alg)) = spec.alg {
            let filter_alg = if spec.expr.is_some() && alg.to_db() {
                alg.with_to_db(false)
            } else {
                alg
            };
            let def_r = if alg.to_db() || spec.expr.is_some() {
                (-25.0, 0.0)
            } else {
                (0.0, 0.5)
            };
            (
                Some(cogzilla_kernel::speckle_filter_unpadded(plane, w, h, filter_alg)),
                Some(def_r),
            )
        } else {
            (None, None)
        };
    let linear_plane: &[f32] = speckle_pre.as_deref().unwrap_or(plane);

    let expr_plane: Option<Vec<f32>> = spec.expr.as_ref().map(|prog| {
        linear_plane
            .iter()
            .map(|&v| if v.is_finite() { prog.eval(&[v]) } else { f32::NAN })
            .collect()
    });
    let base_plane: &[f32] = expr_plane.as_deref().unwrap_or(linear_plane);

    if let Some(ZarrAlg::ShadedRelief {
        alg,
        default_rescale,
    }) = spec.alg
    {
        let (rmin, rmax) = opts.rescale.unwrap_or(default_rescale);
        let inv_range = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        let cmap = if opts.colormap_explicit {
            opts.colormap
        } else {
            ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
        };
        let lut_rgb = &cmap.lut().rgb;
        let mut rgba = vec![0u8; w * h * 4];
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rmin,
            inv_range,
            lut_rgb,
            custom: spec.custom_cmap.as_ref(),
            alg,
        };
        if alg.uses_horizon_lighting() {
            let (dx, dy) = zarr_ground_meters_dxy(dst_bounds, dst_epsg, out_w, out_h, true, 1e-6);
            let all_fin = base_plane.iter().all(|v| v.is_finite());
            let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                base_plane,
                cogzilla_kernel::HorizonPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m: dx as f32,
                    dy_m: dy as f32,
                },
                sr_style,
                all_fin,
            );
            for (idx, px) in h_rgba.into_iter().enumerate() {
                rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
            }
        } else {
            for row in 0..h {
                let rg = row + halo;
                let rm = rg.saturating_sub(1);
                let rp = (rg + 1).min(rh.saturating_sub(1));
                for col in 0..w {
                    let cg = col + halo;
                    let cm = cg.saturating_sub(1);
                    let cp = (cg + 1).min(rw.saturating_sub(1));
                    let zc = base_plane[rg * rw + cg];
                    let n = if rg > 0 { base_plane[rm * rw + cg] } else { f32::NAN };
                    let s = if rg + 1 < rh { base_plane[rp * rw + cg] } else { f32::NAN };
                    let west = if cg > 0 { base_plane[rg * rw + cm] } else { f32::NAN };
                    let east = if cg + 1 < rw { base_plane[rg * rw + cp] } else { f32::NAN };
                    let px = cogzilla_kernel::eval_shaded_relief_pixel(
                        [n, west, zc, east, s],
                        sr_style,
                    );
                    let idx = row * w + col;
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                }
            }
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return encode_rgba_for_format(&rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt);
    }

    let (derived_plane, default_rescale, default_cmap): (
        Option<Vec<f32>>,
        (f32, f32),
        Option<ColormapName>,
    ) = match spec.alg {
        Some(ZarrAlg::Speckle(_)) => (None, speckle_rescale.unwrap_or((0.0, 0.5)), None),
        Some(ZarrAlg::DemStencil {
            alg,
            default_rescale,
            default_cmap,
        }) => {
            let (raw_dx, raw_dy) =
                zarr_ground_meters_dxy(dst_bounds, dst_epsg, out_w, out_h, false, 1e-12);
            let alg = alg.resolve_for_pixel_size(0.5 * (raw_dx + raw_dy));
            if let DemAlgorithm::Tpi {
                radius, normalize, ..
            } = alg
                && radius > 1
            {
                let r = usize::from(radius);
                let mut out = if halo == r {
                    eval_tpi_windowed(base_plane, w, h, r)
                } else {
                    let (pad_w, pad_h) = (w + 2 * r, h + 2 * r);
                    let mut padded = vec![f32::NAN; pad_w * pad_h];
                    for row in 0..h {
                        for col in 0..w {
                            padded[(row + r) * pad_w + (col + r)] =
                                base_plane[(row + halo) * rw + (col + halo)];
                        }
                    }
                    eval_tpi_windowed(&padded, w, h, r)
                };
                if normalize {
                    let inv_r =
                        (1.0 / ((radius as f64) * (0.5 * (raw_dx + raw_dy)).max(1e-9))) as f32;
                    for v in &mut out {
                        *v *= inv_r;
                    }
                }
                (Some(out), default_rescale, default_cmap)
            } else {
                let (dx, dy) = zarr_ground_meters_dxy(
                    dst_bounds,
                    dst_epsg,
                    out_w,
                    out_h,
                    alg.uses_ground_meters(),
                    1e-9,
                );
                if alg.is_horizon() {
                    let out = cogzilla_kernel::eval_horizon_plane(
                        base_plane, w, h, halo, dx as f32, dy as f32, alg,
                    );
                    (Some(out), default_rescale, default_cmap)
                } else {
                    let (inv_dx, inv_dy) = ((1.0 / dx) as f32, (1.0 / dy) as f32);
                    let mut out = vec![f32::NAN; w * h];
                    let at = |r: usize, c: usize, ok: bool| -> f32 {
                        if ok { base_plane[r * rw + c] } else { f32::NAN }
                    };
                    for row in 0..h {
                        let rg = row + halo;
                        let rm = rg.saturating_sub(1);
                        let rp = (rg + 1).min(rh.saturating_sub(1));
                        for col in 0..w {
                            let cg = col + halo;
                            let cm = cg.saturating_sub(1);
                            let cp = (cg + 1).min(rw.saturating_sub(1));
                            let stencil = DemStencil3x3::new(
                                at(rm, cm, rg > 0 && cg > 0),
                                at(rm, cg, rg > 0),
                                at(rm, cp, rg > 0 && cg + 1 < rw),
                                at(rg, cm, cg > 0),
                                base_plane[rg * rw + cg],
                                at(rg, cp, cg + 1 < rw),
                                at(rp, cm, rg + 1 < rh && cg > 0),
                                at(rp, cg, rg + 1 < rh),
                                at(rp, cp, rg + 1 < rh && cg + 1 < rw),
                            );
                            out[row * w + col] = eval_dem_stencil(stencil, inv_dx, inv_dy, alg);
                        }
                    }
                    (Some(out), default_rescale, default_cmap)
                }
            }
        }
        Some(ZarrAlg::Ceil) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| if v.is_finite() { v.ceil() } else { f32::NAN })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        Some(ZarrAlg::Floor) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| if v.is_finite() { v.floor() } else { f32::NAN })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        Some(ZarrAlg::Bitonal { threshold }) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| {
                        if v.is_finite() {
                            if v > threshold { 255.0 } else { 0.0 }
                        } else {
                            f32::NAN
                        }
                    })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        _ => {
            if let Some(cm) = opts.complex_mode {
                (
                    None,
                    cm.default_rescale(),
                    (cm == ComplexMode::Phase).then(|| {
                        ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
                    }),
                )
            } else {
                (None, (0.0, 255.0), None)
            }
        }
    };
    let final_plane: &[f32] = derived_plane.as_deref().unwrap_or(base_plane);

    if let Some(ZarrAlg::TerrainRgb(alg)) = spec.alg {
        let mut rgba = vec![0u8; final_plane.len() * 4];
        for (i, &val) in final_plane.iter().enumerate() {
            if val.is_finite() {
                let [r, g, b] = encode_terrain_pixel(alg, val);
                rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        // A `nodata_height` is written as data where there was no sample.
        let fill = cogzilla_kernel::terrain_missing_rgba(alg);
        if fill[3] == 255 {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return encode_rgba_for_format(&rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt);
    }

    let is_styled = opts.rescale.is_some()
        || opts.colormap_explicit
        || spec.custom_cmap.is_some()
        || spec.color_formula.is_some();
    let styled_tif = fmt == OutputFormat::RawF32 && is_styled;
    let styled_npy = fmt == OutputFormat::Npy && is_styled;
    match fmt {
        OutputFormat::Npy if !styled_npy => {
            encode_zarr_npy(final_plane, out_w, out_h, opts.return_mask)
        }
        OutputFormat::RawF32 if !styled_tif => {
            let raw = f32_plane_to_le_bytes(final_plane);
            let kind = resolve_zarr_tif_dtype(src_dtype, opts, Some(spec), is_temporal);
            encode_zarr_raw_tif(&raw, out_w, out_h, dst_bounds, dst_epsg, opts, kind)
        }
        _ => {
            let mut rgba = vec![0u8; final_plane.len() * 4];
            let (rmin, rmax) = opts.rescale.unwrap_or(default_rescale);
            let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
            let mut grey_npy = false;
            if let Some(ref custom) = spec.custom_cmap {
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&custom.lookup(val, rmin, inv));
                    }
                }
                if let Some(ref cf) = spec.color_formula {
                    cf.apply_buffer_in_place(&mut rgba, 4);
                }
            } else {
                let cmap = if !opts.colormap_explicit {
                    default_cmap.unwrap_or(opts.colormap)
                } else {
                    opts.colormap
                };
                grey_npy = cmap == ColormapName::Grayscale;
                let lut = cmap.lut();
                let cf_lut: Option<[u8; 256]> = spec.color_formula.as_ref().map(|cf| {
                    let mut t = [0u8; 256];
                    for (idx, slot) in t.iter_mut().enumerate() {
                        let (r, _, _) = cf.apply_rgb(idx as u8, idx as u8, idx as u8);
                        *slot = r;
                    }
                    t
                });
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        let mut idx = usize::from(crate::style::paint::rescale_byte(val, rmin, rmax));
                        if let Some(ref t) = cf_lut {
                            idx = t[idx] as usize;
                        }
                        let c = lut.rgb[idx];
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
                    }
                }
            }
            if fmt == OutputFormat::Npy && grey_npy {
                let out_planes = 1 + usize::from(opts.return_mask);
                let hdr = encode_npy_header("|u1", &[out_planes, h, w]);
                let mut out = Vec::with_capacity(hdr.len() + out_planes * w * h);
                out.extend_from_slice(&hdr);
                for px in rgba.chunks_exact(4) {
                    out.push(if px[3] > 0 { px[0] } else { 0 });
                }
                if opts.return_mask {
                    for px in rgba.chunks_exact(4) {
                        out.push(if px[3] > 0 { 255 } else { 0 });
                    }
                }
                return Bytes::from(out);
            }
            encode_rgba_for_format(&rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt)
        }
    }
}
