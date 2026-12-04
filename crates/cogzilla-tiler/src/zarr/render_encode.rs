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

use super::grid_coords::{CorePlane, PaddedPlane, WindowLayout, ZarrExactInt64Plane};
use super::selection::{
    ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec,
};

/// Returns `Some(SampleType::Int64 | SampleType::Uint64)` when a Zarr render should take the
/// lossless 64-bit integer nearest-neighbor path (no float rounding above `±2^53`).
pub fn zarr_exact_int64_dtype(
    meta: &ArrayMeta,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    if !matches!(meta.dtype, SampleType::Int64 | SampleType::Uint64)
        || opts.resample != ResampleMode::Nearest
        || selection.is_temporal()
        || spec.expr.is_some()
        || spec.alg.is_some()
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || spec.custom_cmap.is_some()
        || spec.color_formula.is_some()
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
    spec: &ZarrRenderSpec,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    let has_cf_unscale =
        opts.unscale && !meta.dtype.is_complex() && meta.scale_offset_f64().is_some();
    if (!meta.dtype.needs_f64() && !has_cf_unscale)
        || selection.is_temporal()
        || spec.expr.is_some()
        || spec.alg.is_some()
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || spec.custom_cmap.is_some()
        || spec.color_formula.is_some()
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
///
/// Geographic CRSs (e.g. EPSG:4326) always convert degree spacing into meters via
/// WGS84 `meters_per_degree(mid_lat)` so elevation derivatives never divide meters by
/// raw degrees. Web Mercator (`EPSG:3857`) only applies `cos(lat)` scaling when
/// `scale_ground_meters` is `true`, preserving `gdaldem` projection-meter parity for
/// `Slope`, `Hillshade`, etc.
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
    if let Ok(dst_model) = CrsModel::from_epsg(dst_epsg) {
        let mid_y = 0.5 * (dst_bounds[1] + dst_bounds[3]);
        if dst_model.is_geographic() {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_y);
            dx = (dx * mx).max(min_clamp);
            dy = (dy * my).max(min_clamp);
        } else if scale_ground_meters && matches!(dst_model, CrsModel::Epsg3857) {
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

enum ZarrEvaluatedPlane<'a> {
    Rgba(Vec<u8>),
    Scalar {
        plane: std::borrow::Cow<'a, [f32]>,
        default_rescale: (f32, f32),
        default_cmap: Option<ColormapName>,
    },
}

#[allow(clippy::too_many_arguments)]
fn eval_zarr_plane_with_halo<'a>(
    plane: &'a [f32],
    out_w: u32,
    out_h: u32,
    halo: usize,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
) -> ZarrEvaluatedPlane<'a> {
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
            let filtered = if let Ok(layout) = WindowLayout::new(w, h, halo)
                && let Ok(padded) =
                    PaddedPlane::with_halo(plane, layout, filter_alg.halo_pixels())
            {
                let mut core = CorePlane::new_nan(layout);
                cogzilla_kernel::speckle_filter_plane_into(
                    padded.as_slice(),
                    layout.core_w(),
                    layout.core_h(),
                    filter_alg,
                    core.as_mut_slice(),
                );
                core.into_vec()
            } else if halo == 0 {
                cogzilla_kernel::speckle_filter_unpadded(plane, w, h, filter_alg)
            } else {
                vec![f32::NAN; w * h]
            };
            (Some(filtered), Some(def_r))
        } else {
            (None, None)
        };
    let linear_plane: std::borrow::Cow<'a, [f32]> = match speckle_pre {
        Some(v) => std::borrow::Cow::Owned(v),
        None => std::borrow::Cow::Borrowed(plane),
    };

    let base_plane: std::borrow::Cow<'a, [f32]> = if let Some(prog) = spec.expr.as_ref() {
        std::borrow::Cow::Owned(
            linear_plane
                .iter()
                .map(|&v| if v.is_finite() { prog.eval(&[v]) } else { f32::NAN })
                .collect(),
        )
    } else {
        linear_plane
    };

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
                &base_plane,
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
        return ZarrEvaluatedPlane::Rgba(rgba);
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
                    eval_tpi_windowed(&base_plane, w, h, r)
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
                        &base_plane, w, h, halo, dx as f32, dy as f32, alg,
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
    let final_plane: std::borrow::Cow<'a, [f32]> = match derived_plane {
        Some(v) => std::borrow::Cow::Owned(v),
        None => base_plane,
    };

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
        return ZarrEvaluatedPlane::Rgba(rgba);
    }

    ZarrEvaluatedPlane::Scalar {
        plane: final_plane,
        default_rescale,
        default_cmap,
    }
}

/// Encode a sampled Zarr scalar plane (plus optional expression / algorithm) as raw
/// little-endian `f32` bytes (`bands * out_w * out_h * 4` bytes, CHW order) for
/// `TilerOutputFormat::Raster(OutputFormat::RawF32)` and HTTP `.f32`/`.raw`/`.bin` routes.
///
/// Preserves `f32::NAN` for missing/nodata pixels without round-tripping through NPY.
#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_plane_raw_f32(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    halo: usize,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
) -> Bytes {
    match eval_zarr_plane_with_halo(plane, out_w, out_h, halo, dst_bounds, dst_epsg, opts, spec) {
        ZarrEvaluatedPlane::Rgba(rgba) => {
            let npix = (out_w as usize) * (out_h as usize);
            let mut planes = vec![f32::NAN; npix * 3];
            for i in 0..npix {
                if rgba[i * 4 + 3] > 0 {
                    planes[i] = f32::from(rgba[i * 4]);
                    planes[npix + i] = f32::from(rgba[i * 4 + 1]);
                    planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
                }
            }
            Bytes::from(f32_plane_to_le_bytes(&planes))
        }
        ZarrEvaluatedPlane::Scalar { plane, .. } => Bytes::from(f32_plane_to_le_bytes(&plane)),
    }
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
    let (final_plane, default_rescale, default_cmap) = match eval_zarr_plane_with_halo(
        plane, out_w, out_h, halo, dst_bounds, dst_epsg, opts, spec,
    ) {
        ZarrEvaluatedPlane::Rgba(rgba) => {
            return encode_rgba_for_format(&rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt);
        }
        ZarrEvaluatedPlane::Scalar {
            plane,
            default_rescale,
            default_cmap,
        } => (plane, default_rescale, default_cmap),
    };
    let final_plane: &[f32] = &final_plane;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zarr::selection::TemporalPlan;
    use cogzilla_kernel::{ColorFormula, CustomColormap, ExprProgram, SpeckleAlgorithm};
    use cogzilla_raster::{BandData, BlockStats, DecodedBand};
    use cogzilla_zarr::{ChunkWindow, TemporalOp, TemporalParams};

    fn parse_npy(npy: &[u8]) -> (&str, &[u8]) {
        assert!(npy.len() >= 10, "npy too short: {}", npy.len());
        assert_eq!(&npy[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let hdr = std::str::from_utf8(&npy[10..10 + hlen]).expect("valid utf8 npy header");
        (hdr, &npy[10 + hlen..])
    }

    fn make_v3_meta(dtype_str: &str, scale_offset: Option<(f64, f64)>) -> ArrayMeta {
        let attrs = match scale_offset {
            Some((s, o)) => format!(r#"{{"scale_factor": {s}, "add_offset": {o}}}"#),
            None => "{}".to_string(),
        };
        let fill = if dtype_str.starts_with("complex") {
            "[0.0, 0.0]"
        } else {
            "0"
        };
        let json = format!(
            r#"{{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": "{dtype_str}",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [4, 4]}}}},
                "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
                "fill_value": {fill},
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                "attributes": {attrs}
            }}"#
        );
        ArrayMeta::from_v3(json.as_bytes()).expect("valid v3 meta")
    }

    fn dummy_temporal_selection() -> ZarrBandSelection {
        ZarrBandSelection::Temporal(TemporalPlan {
            op: TemporalOp::Mean,
            params: TemporalParams::default(),
            time_axis: 0,
            pinned: Vec::new(),
            slices: Vec::new(),
        })
    }

    #[test]
    fn zarr_exact_int64_dtype_covers_all_guards() {
        let i64_plain = make_v3_meta("int64", None);
        let u64_plain = make_v3_meta("uint64", None);
        let i64_scaled = make_v3_meta("int64", Some((2.0, 1.0)));
        let f32_meta = make_v3_meta("float32", None);
        let single = ZarrBandSelection::Single(vec![]);
        let temporal = dummy_temporal_selection();

        let nearest = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            ..ZarrRenderOpts::default()
        };
        let empty_spec = ZarrRenderSpec::default();
        assert_eq!(
            zarr_exact_int64_dtype(&i64_plain, &nearest, &empty_spec, &single),
            Some(SampleType::Int64)
        );
        assert_eq!(
            zarr_exact_int64_dtype(&u64_plain, &nearest, &empty_spec, &single),
            Some(SampleType::Uint64)
        );
        assert_eq!(zarr_exact_int64_dtype(&f32_meta, &nearest, &empty_spec, &single), None);
        assert_eq!(zarr_exact_int64_dtype(&i64_plain, &nearest, &empty_spec, &temporal), None);

        // unscale with NO scale_offset still allowed; with scale_offset -> None
        let unscale_opts = ZarrRenderOpts {
            unscale: true,
            ..nearest.clone()
        };
        assert_eq!(
            zarr_exact_int64_dtype(&i64_plain, &unscale_opts, &empty_spec, &single),
            Some(SampleType::Int64)
        );
        assert_eq!(
            zarr_exact_int64_dtype(&i64_scaled, &unscale_opts, &empty_spec, &single),
            None
        );

        // Every single disqualifying opts/spec combination returns None
        let opt_cases = [
            ZarrRenderOpts { resample: ResampleMode::Bilinear, ..nearest.clone() },
            ZarrRenderOpts { rescale: Some((0.0, 10.0)), ..nearest.clone() },
            ZarrRenderOpts { colormap_explicit: true, ..nearest.clone() },
        ];
        for opts in &opt_cases {
            assert_eq!(zarr_exact_int64_dtype(&i64_plain, opts, &empty_spec, &single), None);
        }
        let spec_cases = [
            ZarrRenderSpec {
                expr: Some(ZarrRenderSpec::compile_single_band_expr("b1 + 1.0").unwrap()),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                alg: Some(ZarrAlg::Ceil),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                custom_cmap: Some(cogzilla_kernel::CustomColormap::Linear {
                    stops: vec![(0.0, [0, 0, 0, 255])],
                    direct_lookup: false,
                }),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                color_formula: Some(cogzilla_kernel::ColorFormula::parse("gamma RGB 1.5").unwrap()),
                ..ZarrRenderSpec::default()
            },
        ];
        for spec in &spec_cases {
            assert_eq!(zarr_exact_int64_dtype(&i64_plain, &nearest, spec, &single), None);
        }
    }

    #[test]
    fn encode_zarr_exact_int64_plane_preserves_64bit_values_and_masks() {
        let i64_vals = vec![i64::MIN, -9_007_199_254_740_993, 9_007_199_254_740_993, i64::MAX];
        let valid = vec![true, false, true, true];
        let plane_i64 = ZarrExactInt64Plane::I64 {
            vals: i64_vals.clone(),
            valid: valid.clone(),
        };

        // NPY without mask
        let npy_nomask = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
            plane: &plane_i64,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Npy,
        });
        let (hdr, body) = parse_npy(&npy_nomask);
        assert!(hdr.contains("'<i8'"), "hdr={hdr}");
        assert!(hdr.contains("(1, 2, 2)"), "hdr={hdr}");
        let decoded: Vec<i64> = body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded, vec![i64::MIN, 0, 9_007_199_254_740_993, i64::MAX]);

        // NPY with mask
        let npy_mask = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
            plane: &plane_i64,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            return_mask: true,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Npy,
        });
        let (hdr, body) = parse_npy(&npy_mask);
        assert!(hdr.contains("(2, 2, 2)"), "hdr={hdr}");
        let decoded: Vec<i64> = body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            decoded,
            vec![
                i64::MIN,
                0,
                9_007_199_254_740_993,
                i64::MAX,
                i64::MAX,
                i64::MIN,
                i64::MAX,
                i64::MAX,
            ]
        );

        // U64 with mask + GeoTIFF + unsupported PNG
        let plane_u64 = ZarrExactInt64Plane::U64 {
            vals: vec![0, 9_007_199_254_740_995, 42, u64::MAX],
            valid: vec![false, true, true, true],
        };
        let npy_u64 = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
            plane: &plane_u64,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            return_mask: true,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Npy,
        });
        let (hdr_u, body_u) = parse_npy(&npy_u64);
        assert!(hdr_u.contains("'<u8'"), "hdr={hdr_u}");
        let decoded_u: Vec<u64> = body_u
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            decoded_u,
            vec![0, 9_007_199_254_740_995, 42, u64::MAX, u64::MIN, u64::MAX, u64::MAX, u64::MAX]
        );

        let tif = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
            plane: &plane_u64,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::RawF32,
        });
        assert!(tif.len() > 8 && &tif[..2] == b"II");

        let png_empty = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
            plane: &plane_u64,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Png,
        });
        assert!(png_empty.is_empty());
    }

    #[test]
    fn zarr_wide_f64_dtype_and_encode_zarr_f64_plane_handle_wide_cf_unscale_and_formats() {
        let single = ZarrBandSelection::Single(vec![]);
        let temporal = dummy_temporal_selection();
        let default_opts = ZarrRenderOpts::default();
        let empty_spec = ZarrRenderSpec::default();

        let f64_meta = make_v3_meta("float64", None);
        let i32_meta = make_v3_meta("int32", None);
        let f32_meta = make_v3_meta("float32", None);
        let u16_scaled = make_v3_meta("uint16", Some((0.01, -273.15)));
        let cf32_scaled = make_v3_meta("complex64", Some((2.0, 0.0)));

        assert_eq!(
            zarr_wide_f64_dtype(&f64_meta, &default_opts, &empty_spec, &single),
            Some(SampleType::Float64)
        );
        assert_eq!(
            zarr_wide_f64_dtype(&i32_meta, &default_opts, &empty_spec, &single),
            Some(SampleType::Int32)
        );
        assert_eq!(zarr_wide_f64_dtype(&f32_meta, &default_opts, &empty_spec, &single), None);
        assert_eq!(zarr_wide_f64_dtype(&f64_meta, &default_opts, &empty_spec, &temporal), None);

        // CF unscale upgrades narrow non-complex dtype to Float64, but excludes complex
        let unscale_opts = ZarrRenderOpts {
            unscale: true,
            ..default_opts.clone()
        };
        assert_eq!(
            zarr_wide_f64_dtype(&u16_scaled, &unscale_opts, &empty_spec, &single),
            Some(SampleType::Float64)
        );
        assert_eq!(
            zarr_wide_f64_dtype(&cf32_scaled, &unscale_opts, &empty_spec, &single),
            None
        );

        // Disqualifying opts/spec combinations return None
        for opts in [
            ZarrRenderOpts { rescale: Some((0.0, 1.0)), ..default_opts.clone() },
            ZarrRenderOpts { colormap_explicit: true, ..default_opts.clone() },
        ] {
            assert_eq!(zarr_wide_f64_dtype(&f64_meta, &opts, &empty_spec, &single), None);
        }
        for spec in [
            ZarrRenderSpec {
                expr: Some(ZarrRenderSpec::compile_single_band_expr("b1 + 1.0").unwrap()),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                alg: Some(ZarrAlg::Ceil),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                custom_cmap: Some(cogzilla_kernel::CustomColormap::Linear {
                    stops: vec![(0.0, [0, 0, 0, 255])],
                    direct_lookup: false,
                }),
                ..ZarrRenderSpec::default()
            },
            ZarrRenderSpec {
                color_formula: Some(cogzilla_kernel::ColorFormula::parse("gamma RGB 1.5").unwrap()),
                ..ZarrRenderSpec::default()
            },
        ] {
            assert_eq!(zarr_wide_f64_dtype(&f64_meta, &default_opts, &spec, &single), None);
        }

        // encode_zarr_f64_plane: NPY, RawF32 (GeoTIFF), and unsupported Png
        let vals = [1.25_f64, f64::NAN, -3.5, 42.0];
        let npy = encode_zarr_f64_plane(&ZarrF64EncodeParams {
            vals: &vals,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            out_dtype: SampleType::Float64,
            nodata: None,
            return_mask: true,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Npy,
        });
        let (hdr, body) = parse_npy(&npy);
        assert!(hdr.contains("'<f8'"), "hdr={hdr}");
        assert!(hdr.contains("(2, 2, 2)"), "hdr={hdr}");
        assert_eq!(body.len(), 2 * 4 * 8);

        let tif = encode_zarr_f64_plane(&ZarrF64EncodeParams {
            vals: &vals,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            out_dtype: SampleType::Float64,
            nodata: None,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::RawF32,
        });
        assert!(tif.len() > 8 && &tif[..2] == b"II");

        let empty = encode_zarr_f64_plane(&ZarrF64EncodeParams {
            vals: &vals,
            out_w: 2,
            out_h: 2,
            dst_bounds: [0.0, 0.0, 2.0, 2.0],
            dst_epsg: 4326,
            out_dtype: SampleType::Float64,
            nodata: None,
            return_mask: false,
            tiff_options: GeoTiffWriteOptions::default(),
            fmt: OutputFormat::Png,
        });
        assert!(empty.is_empty());
    }

    #[test]
    fn configure_band_source_toggles_scale_offset_by_unscale_and_temporal() {
        let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(4);
        slab.as_mut_slice().copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
        let block = DecodedBand {
            data: BandData::F32(slab),
            width: 2,
            height: 2,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 10.0,
                max: 40.0,
            },
        };
        let wb = ZarrWindowBlocks {
            window: ChunkWindow {
                ifd_w: 2,
                ifd_h: 2,
                tile_w: 2,
                tile_h: 2,
                tx0: 0,
                ty0: 0,
                grid_w: 1,
                grid_h: 1,
            },
            blocks: vec![Some(block)],
            scale_offset: Some((2.0, 5.0)),
        };
        let refs = wb.block_refs();
        let single = ZarrBandSelection::Single(vec![]);
        let temporal = dummy_temporal_selection();

        // window_blocks_as_band_source applies scale_offset: 10 * 2 + 5 = 25
        let raw_src = window_blocks_as_band_source(&wb, &refs);
        assert!((raw_src.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);

        // Single + unscale=false strips scale_offset -> raw 10.0
        let src_no_unscale =
            configure_band_source(&wb, &refs, SampleType::Float32, false, None, &single);
        assert!((src_no_unscale.sample_f64_checked(0, 0) - 10.0).abs() < 1e-9);

        // Single + unscale=true preserves scale_offset -> 25.0
        let src_unscale =
            configure_band_source(&wb, &refs, SampleType::Float32, true, None, &single);
        assert!((src_unscale.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);

        // Temporal + unscale=false preserves scale_offset -> 25.0
        let src_temporal =
            configure_band_source(&wb, &refs, SampleType::Float32, false, None, &temporal);
        assert!((src_temporal.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn f32_plane_to_le_bytes_encode_zarr_npy_and_resolve_zarr_tif_dtype() {
        let plane = [1.0f32, -2.5, f32::NAN, 42.0];
        let le = f32_plane_to_le_bytes(&plane);
        assert_eq!(le.len(), 16);
        assert_eq!(f32::from_le_bytes(le[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(le[4..8].try_into().unwrap()), -2.5);
        assert!(f32::from_le_bytes(le[8..12].try_into().unwrap()).is_nan());
        assert_eq!(f32::from_le_bytes(le[12..16].try_into().unwrap()), 42.0);

        let npy1 = encode_zarr_npy(&plane, 2, 2, false);
        let (h1, b1) = parse_npy(&npy1);
        assert!(h1.contains("'<f4'") && h1.contains("(1, 2, 2)"), "h1={h1}");
        assert_eq!(b1.len(), 16);

        let npy2 = encode_zarr_npy(&plane, 2, 2, true);
        let (h2, b2) = parse_npy(&npy2);
        assert!(h2.contains("(2, 2, 2)"), "h2={h2}");
        assert_eq!(b2.len(), 32);

        // resolve_zarr_tif_dtype mapping table
        let opts = ZarrRenderOpts::default();
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Bool, &opts, None, false), SampleType::Uint8);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint1, &opts, None, false), SampleType::Uint8);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint4, &opts, None, false), SampleType::Uint8);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint8, &opts, None, false), SampleType::Uint8);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Int8, &opts, None, false), SampleType::Int8);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint12, &opts, None, false), SampleType::Uint16);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint16, &opts, None, false), SampleType::Uint16);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Int16, &opts, None, false), SampleType::Int16);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint32, &opts, None, false), SampleType::Uint32);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Int32, &opts, None, false), SampleType::Int32);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Float16, &opts, None, false), SampleType::Float32);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Float64, &opts, None, false), SampleType::Float32);
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint64, &opts, None, false), SampleType::Float32);

        // Temporal, unscale, complex_mode, expr, and alg all promote to Float32
        assert_eq!(resolve_zarr_tif_dtype(SampleType::Uint8, &opts, None, true), SampleType::Float32);
        let unscale_opts = ZarrRenderOpts { unscale: true, ..opts.clone() };
        assert_eq!(
            resolve_zarr_tif_dtype(SampleType::Uint8, &unscale_opts, None, false),
            SampleType::Float32
        );
        let complex_opts = ZarrRenderOpts {
            complex_mode: Some(ComplexMode::Phase),
            ..opts.clone()
        };
        assert_eq!(
            resolve_zarr_tif_dtype(SampleType::Uint8, &complex_opts, None, false),
            SampleType::Float32
        );
        let spec_expr = ZarrRenderSpec {
            expr: Some(ExprProgram::compile("b1 * 2").unwrap()),
            ..ZarrRenderSpec::default()
        };
        assert_eq!(
            resolve_zarr_tif_dtype(SampleType::Uint8, &opts, Some(&spec_expr), false),
            SampleType::Float32
        );
        let spec_alg = ZarrRenderSpec {
            alg: Some(ZarrAlg::Ceil),
            ..ZarrRenderSpec::default()
        };
        assert_eq!(
            resolve_zarr_tif_dtype(SampleType::Uint8, &opts, Some(&spec_alg), false),
            SampleType::Float32
        );
    }

    #[test]
    fn encode_zarr_raw_tif_handles_float_and_typed_with_and_without_mask() {
        let raw = f32_plane_to_le_bytes(&[10.0, f32::NAN, 30.0, 40.0]);
        let opts_nomask = ZarrRenderOpts {
            return_mask: false,
            ..ZarrRenderOpts::default()
        };
        let opts_mask = ZarrRenderOpts {
            return_mask: true,
            ..ZarrRenderOpts::default()
        };

        for (kind, opts) in [
            (SampleType::Float32, &opts_nomask),
            (SampleType::Float32, &opts_mask),
            (SampleType::Uint8, &opts_nomask),
            (SampleType::Int16, &opts_mask),
        ] {
            let tif = encode_zarr_raw_tif(&raw, 2, 2, [0.0, 0.0, 2.0, 2.0], 4326, opts, kind);
            assert!(tif.len() > 8 && &tif[..2] == b"II", "kind={kind:?}");
        }
    }

    #[test]
    fn zarr_ground_meters_dxy_scales_geographic_mercator_and_leaves_utm_in_meters() {
        // Geographic EPSG:4326 always converts degrees to meters (even when scale_ground_meters = false)
        let (dx_eq_false, dy_eq_false) =
            zarr_ground_meters_dxy([0.0, -1.0, 2.0, 1.0], 4326, 2, 2, false, 1e-6);
        let (dx_eq, dy_eq) = zarr_ground_meters_dxy([0.0, -1.0, 2.0, 1.0], 4326, 2, 2, true, 1e-6);
        assert!((dx_eq_false - dx_eq).abs() < 1e-9);
        assert!((dy_eq_false - dy_eq).abs() < 1e-9);

        // Geographic EPSG:4326 at equator vs 60 deg N
        let (dx_60, dy_60) = zarr_ground_meters_dxy([0.0, 59.0, 2.0, 61.0], 4326, 2, 2, false, 1e-6);
        assert!(dx_eq > 100_000.0 && dy_eq > 100_000.0);
        // At 60 deg N, east-west meters/deg is ~0.5 of equator while north-south stays ~equal
        assert!((dx_60 / dx_eq - 0.5).abs() < 0.02);
        assert!((dy_60 / dy_eq - 1.0).abs() < 0.02);

        // EPSG:3857 preserves raw projection meters when scale_ground_meters = false (gdaldem parity),
        // and scales by cos(lat) at mid_y when scale_ground_meters = true.
        let (dx_mhi_raw, dy_mhi_raw) =
            zarr_ground_meters_dxy([0.0, 6_000_000.0, 100.0, 6_000_100.0], 3857, 10, 10, false, 1e-6);
        assert!((dx_mhi_raw - 10.0).abs() < 1e-9);
        assert!((dy_mhi_raw - 10.0).abs() < 1e-9);
        let (dx_m0, _) = zarr_ground_meters_dxy([0.0, 0.0, 100.0, 100.0], 3857, 10, 10, true, 1e-6);
        let (dx_mhi, _) =
            zarr_ground_meters_dxy([0.0, 6_000_000.0, 100.0, 6_000_100.0], 3857, 10, 10, true, 1e-6);
        assert!((dx_m0 - 10.0).abs() < 1e-3);
        assert!(dx_mhi < dx_m0 && dx_mhi > 4.0);

        // Projected UTM (EPSG:32610) is already in meters -> unchanged
        let (dx_utm, dy_utm) =
            zarr_ground_meters_dxy([500_000.0, 4_000_000.0, 500_100.0, 4_000_200.0], 32610, 10, 20, true, 1e-6);
        assert!((dx_utm - 10.0).abs() < 1e-9);
        assert!((dy_utm - 10.0).abs() < 1e-9);

        // Degenerate zero-size bbox respects min_clamp
        let (dx_zero, dy_zero) = zarr_ground_meters_dxy([1.0, 1.0, 1.0, 1.0], 4326, 0, 0, true, 1e-3);
        assert!(dx_zero >= 1e-3 && dy_zero >= 1e-3);
    }

    #[test]
    fn encode_zarr_plane_typed_handles_pointwise_algs_expr_styling_and_formats() {
        let plane = [1.2f32, 3.8, f32::NAN, -0.3];
        let bounds = [0.0, 0.0, 2.0, 2.0];
        let opts = ZarrRenderOpts {
            return_mask: true,
            ..ZarrRenderOpts::default()
        };

        // Ceil via unstyled NPY (return_mask=true: plane 0 preserves NaN for absent float pixels, plane 1 has mask)
        let spec_ceil = ZarrRenderSpec {
            alg: Some(ZarrAlg::Ceil),
            ..ZarrRenderSpec::default()
        };
        let npy_ceil = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &opts, &spec_ceil, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (_, body) = parse_npy(&npy_ceil);
        let vals: Vec<f32> = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 2.0);
        assert_eq!(vals[1], 4.0);
        assert!(vals[2].is_nan());
        assert_eq!(vals[3], 0.0);
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MAX, f32::MIN, f32::MAX]);

        // Floor via unstyled NPY
        let spec_floor = ZarrRenderSpec {
            alg: Some(ZarrAlg::Floor),
            ..ZarrRenderSpec::default()
        };
        let npy_floor = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &opts, &spec_floor, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (_, body) = parse_npy(&npy_floor);
        let vals: Vec<f32> = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 1.0);
        assert_eq!(vals[1], 3.0);
        assert!(vals[2].is_nan());
        assert_eq!(vals[3], -1.0);
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MAX, f32::MIN, f32::MAX]);

        // Bitonal via unstyled NPY
        let spec_bitonal = ZarrRenderSpec {
            alg: Some(ZarrAlg::Bitonal { threshold: 2.0 }),
            ..ZarrRenderSpec::default()
        };
        let npy_bit = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &opts, &spec_bitonal, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (_, body) = parse_npy(&npy_bit);
        let vals: Vec<f32> = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 0.0);
        assert_eq!(vals[1], 255.0);
        assert!(vals[2].is_nan());
        assert_eq!(vals[3], 0.0);
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MAX, f32::MIN, f32::MAX]);

        // Expression b1 * 2 + 1 via unstyled NPY
        let spec_expr = ZarrRenderSpec {
            expr: Some(ExprProgram::compile("b1 * 2 + 1").unwrap()),
            ..ZarrRenderSpec::default()
        };
        let npy_expr = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &opts, &spec_expr, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (_, body) = parse_npy(&npy_expr);
        let vals: Vec<f32> = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!((vals[0] - 3.4).abs() < 1e-5);
        assert!((vals[1] - 8.6).abs() < 1e-5);
        assert!(vals[2].is_nan());
        assert!((vals[3] - 0.4).abs() < 1e-5);
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MAX, f32::MIN, f32::MAX]);

        // Styled Grayscale NPY (with return_mask=true) -> |u1 with shape (2, 2, 2)
        let grey_opts = ZarrRenderOpts {
            rescale: Some((0.0, 4.0)),
            colormap: ColormapName::Grayscale,
            return_mask: true,
            ..ZarrRenderOpts::default()
        };
        let npy_grey = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &grey_opts, &ZarrRenderSpec::default(), OutputFormat::Npy, SampleType::Float32, false,
        );
        let (hdr_g, body_g) = parse_npy(&npy_grey);
        assert!(hdr_g.contains("'|u1'") && hdr_g.contains("(2, 2, 2)"), "hdr={hdr_g}");
        assert_eq!(body_g.len(), 8);
        // Mask plane: pixel 2 (NaN) -> 0, others -> 255
        assert_eq!(&body_g[4..8], &[255, 255, 0, 255]);

        // Styled Viridis NPY -> 3-band RGB (+ optional mask) |u1
        let viridis_opts = ZarrRenderOpts {
            rescale: Some((0.0, 4.0)),
            colormap: ColormapName::Viridis,
            colormap_explicit: true,
            return_mask: false,
            ..ZarrRenderOpts::default()
        };
        let npy_rgb = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &viridis_opts, &ZarrRenderSpec::default(), OutputFormat::Npy, SampleType::Float32, false,
        );
        let (hdr_rgb, body_rgb) = parse_npy(&npy_rgb);
        assert!(hdr_rgb.contains("'|u1'") && hdr_rgb.contains("(3, 2, 2)"), "hdr={hdr_rgb}");
        assert_eq!(body_rgb.len(), 12);

        // Styled PNG with custom colormap + color formula, and styled RGBA GeoTIFF
        let custom_spec = ZarrRenderSpec {
            custom_cmap: Some(
                CustomColormap::from_json_str(r#"{"0":[0,0,0,255],"255":[255,0,0,255]}"#, true)
                    .unwrap(),
            ),
            color_formula: Some(ColorFormula::parse("Gamma RGB 1.2").unwrap()),
            ..ZarrRenderSpec::default()
        };
        let png = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &viridis_opts, &custom_spec, OutputFormat::Png, SampleType::Float32, false,
        );
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let rgba_tif = encode_zarr_plane_typed(
            &plane, 2, 2, bounds, 4326, &viridis_opts, &ZarrRenderSpec::default(), OutputFormat::RawF32, SampleType::Float32, false,
        );
        assert!(rgba_tif.len() > 8 && &rgba_tif[..2] == b"II");

        // ComplexMode::Phase default colormap & rescale -> valid PNG
        let phase_opts = ZarrRenderOpts {
            complex_mode: Some(ComplexMode::Phase),
            ..ZarrRenderOpts::default()
        };
        let phase_png = encode_zarr_plane_typed(
            &[-3.0, 0.0, 1.5, 3.0], 2, 2, bounds, 4326, &phase_opts, &ZarrRenderSpec::default(), OutputFormat::Png, SampleType::CFloat32, false,
        );
        assert!(phase_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn encode_zarr_plane_with_halo_typed_handles_dem_shaded_relief_terrain_and_speckle() {
        let bounds = [0.0, 0.0, 40.0, 40.0];
        let opts = ZarrRenderOpts {
            return_mask: false,
            ..ZarrRenderOpts::default()
        };

        // 4x4 elevation ramp (16 pixels) for halo=0 algorithms
        let elev_4x4: Vec<f32> = (0..16).map(|i| (i as f32) * 10.0).collect();

        // 3x3 DEM stencil (Slope) with halo=0
        let spec_slope = ZarrRenderSpec {
            alg: Some(ZarrAlg::DemStencil {
                alg: DemAlgorithm::Slope { z_factor: 1.0 },
                default_rescale: (0.0, 90.0),
                default_cmap: Some(ColormapName::Viridis),
            }),
            ..ZarrRenderSpec::default()
        };
        let npy_slope = encode_zarr_plane_with_halo_typed(
            &elev_4x4, 4, 4, 0, bounds, 32610, &opts, &spec_slope, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (h_s, b_s) = parse_npy(&npy_slope);
        assert!(h_s.contains("(1, 4, 4)"), "h_s={h_s}");
        assert_eq!(b_s.len(), 16 * 4);

        // Windowed TPI with radius=2, normalize=true, halo=0 (exercises padding branch)
        let spec_tpi = ZarrRenderSpec {
            alg: Some(ZarrAlg::DemStencil {
                alg: DemAlgorithm::Tpi {
                    radius: 2,
                    radius_m: None,
                    normalize: true,
                },
                default_rescale: (-10.0, 10.0),
                default_cmap: None,
            }),
            ..ZarrRenderSpec::default()
        };
        let npy_tpi = encode_zarr_plane_with_halo_typed(
            &elev_4x4, 4, 4, 0, bounds, 32610, &opts, &spec_tpi, OutputFormat::Npy, SampleType::Float32, false,
        );
        let (_, b_tpi) = parse_npy(&npy_tpi);
        assert_eq!(b_tpi.len(), 16 * 4);

        // ShadedRelief (3x3 standard) -> PNG
        let spec_sr = ZarrRenderSpec {
            alg: Some(ZarrAlg::ShadedRelief {
                alg: DemAlgorithm::ShadedRelief {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                    blend_intensity: 0.6,
                    multidirectional: false,
                    cast_shadows: false,
                    ambient_svf: 0.0,
                    shadow_radius: 0,
                    penumbra_deg: 0.53,
                },
                default_rescale: (0.0, 200.0),
            }),
            ..ZarrRenderSpec::default()
        };
        let sr_png = encode_zarr_plane_with_halo_typed(
            &elev_4x4, 4, 4, 0, bounds, 32610, &opts, &spec_sr, OutputFormat::Png, SampleType::Float32, false,
        );
        assert!(sr_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // TerrainRgb with nodata pixel -> PNG
        let mut elev_with_nan = elev_4x4.clone();
        elev_with_nan[0] = f32::NAN;
        let spec_terrain = ZarrRenderSpec {
            alg: Some(ZarrAlg::TerrainRgb(DemAlgorithm::TerrainRgb {
                nodata_height: Some(0.0),
            })),
            ..ZarrRenderSpec::default()
        };
        let terrain_png = encode_zarr_plane_typed(
            &elev_with_nan, 4, 4, bounds, 32610, &opts, &spec_terrain, OutputFormat::Png, SampleType::Float32, false,
        );
        assert!(terrain_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Speckle (Lee) standalone and paired with expr (exercises with_to_db(false) branch)
        let sar_plane: Vec<f32> = (1..=16).map(|i| (i as f32) * 0.05).collect();
        let spec_speckle = ZarrRenderSpec {
            alg: Some(ZarrAlg::Speckle(SpeckleAlgorithm::Lee {
                window: 3,
                looks: 4.0,
                to_db: true,
            })),
            expr: Some(ExprProgram::compile("b1").unwrap()),
            ..ZarrRenderSpec::default()
        };
        let speckle_png = encode_zarr_plane_typed(
            &sar_plane, 4, 4, bounds, 32610, &opts, &spec_speckle, OutputFormat::Png, SampleType::Float32, false,
        );
        assert!(speckle_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn zarr_geographic_dem_slope_scales_degrees_to_meters_at_60n_and_preserves_3857_1823() {
        let w = 8u32;
        let h = 8u32;
        let halo = 1usize;
        let rw = w as usize + 2 * halo;
        let rh = h as usize + 2 * halo;
        let bounds = [9.7, 59.7, 10.3, 60.3];
        let dx_deg = (bounds[2] - bounds[0]) / w as f64;
        let dy_deg = (bounds[3] - bounds[1]) / h as f64;
        let cos60 = 60.0_f64.to_radians().cos();
        let expected_slope = 0.5_f32.atan().to_degrees(); // 26.565°

        let mut east = vec![0.0f32; rw * rh];
        let mut north = vec![0.0f32; rw * rh];
        for r in 0..rh {
            let lat = bounds[3] - (r as f64 - halo as f64 + 0.5) * dy_deg;
            for c in 0..rw {
                let lon = bounds[0] + (c as f64 - halo as f64 + 0.5) * dx_deg;
                east[r * rw + c] = (0.5 * (lon - 10.0) * 111_320.0 * cos60) as f32;
                north[r * rw + c] = (0.5 * (lat - 60.0) * 111_320.0) as f32;
            }
        }

        let opts = ZarrRenderOpts {
            return_mask: false,
            ..ZarrRenderOpts::default()
        };
        let spec = ZarrRenderSpec {
            alg: Some(ZarrAlg::DemStencil {
                alg: DemAlgorithm::Slope { z_factor: 1.0 },
                default_rescale: (0.0, 90.0),
                default_cmap: None,
            }),
            ..ZarrRenderSpec::default()
        };

        let read_center = |raw: &[u8]| -> f32 {
            let idx = (h as usize / 2) * w as usize + (w as usize / 2);
            f32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap())
        };

        let out_east = encode_zarr_plane_raw_f32(
            &east, w, h, halo, bounds, 4326, &opts, &spec,
        );
        let s_east = read_center(&out_east);
        assert!(
            (s_east - expected_slope).abs() < 0.25,
            "Zarr east-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {s_east:.4}°"
        );

        let out_north = encode_zarr_plane_raw_f32(
            &north, w, h, halo, bounds, 4326, &opts, &spec,
        );
        let s_north = read_center(&out_north);
        assert!(
            (s_north - expected_slope).abs() < 0.25,
            "Zarr north-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {s_north:.4}°"
        );

        // Web Mercator EPSG:3857 at 60°N stays in projection meters (26.565°, not 45°)
        let bounds_3857 = [1_111_000.0, 8_397_000.0, 1_115_000.0, 8_401_000.0];
        let dx_3857 = (bounds_3857[2] - bounds_3857[0]) / w as f64;
        let mut east_3857 = vec![0.0f32; rw * rh];
        for r in 0..rh {
            for c in 0..rw {
                let x = bounds_3857[0] + (c as f64 - halo as f64 + 0.5) * dx_3857;
                east_3857[r * rw + c] = (0.5 * (x - bounds_3857[0])) as f32;
            }
        }
        let out_3857 = encode_zarr_plane_raw_f32(
            &east_3857, w, h, halo, bounds_3857, 3857, &opts, &spec,
        );
        let s_3857 = read_center(&out_3857);
        assert!(
            (s_3857 - expected_slope).abs() < 0.25,
            "Zarr EPSG:3857 projection-meter parity slope at 60N: expected ~{expected_slope:.3}°, got {s_3857:.4}°"
        );
    }
}
