//! Zarr scalar/RGBA plane encoding (GeoTIFF, NPY, PNG/WebP/JPEG, DEM/Terrain/Speckle).

use std::borrow::Cow;

use bytes::Bytes;
use cogzilla_kernel::{
    BandSource, ColormapName, DemPlaneGrid, OutputFormat, ResampleMode, encode_npy_typed,
    encode_npy_typed_f64_with, eval_dem_scalar_plane, eval_shaded_relief_plane_rgba,
};
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_tiff::geotiff::{
    GeoTiffWriteOptions, encode_geotiff_from_npy_with_options, encode_geotiff_rgba_with_options,
    write_geotiff_typed_f64_with_nodata_and_options,
};
use cogzilla_zarr::{ArrayMeta, ZarrWindowBlocks};

use crate::encode::encode_rgba_output;
use crate::output::select::{JxlStyling, ScientificJxlKind};

use super::grid_coords::{CorePlane, PaddedPlane, WindowLayout, ZarrExactInt64Plane};
use super::selection::{ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec};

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
    let npy = match plane {
        ZarrExactInt64Plane::I64 { vals, valid } => cogzilla_kernel::encode_npy_exact_i64_masked(
            vals,
            valid,
            out_h as usize,
            out_w as usize,
            None,
            return_mask,
        ),
        ZarrExactInt64Plane::U64 { vals, valid } => cogzilla_kernel::encode_npy_exact_u64_masked(
            vals,
            valid,
            out_h as usize,
            out_w as usize,
            None,
            return_mask,
        ),
    };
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
    let cast_target = match spec.alg {
        Some(ZarrAlg::Cast { target }) => Some(target),
        Some(_) => return None,
        None => None,
    };
    let needs_wide = meta.dtype.needs_f64()
        || (has_cf_unscale && spec.expr.is_none())
        || cast_target.is_some_and(SampleType::needs_f64);
    if !needs_wide
        || selection.is_temporal()
        || spec.expr.as_ref().is_some_and(|p| p.pointwise().is_none())
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || spec.custom_cmap.is_some()
        || spec.color_formula.is_some()
    {
        return None;
    }
    if let Some(target) = cast_target {
        Some(target)
    } else if has_cf_unscale
        || spec.expr.is_some()
        || opts.complex_mode.is_some()
        || meta.dtype.is_complex()
    {
        // Complex input is projected to a real value, amplitude unless the request says otherwise.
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
    // `±Inf` is missing, as in the reader and `float32` masks.
    let mut vals = Cow::Borrowed(vals);
    if vals.iter().any(|v| v.is_infinite()) {
        for v in vals.to_mut() {
            if v.is_infinite() {
                *v = f64::NAN;
            }
        }
    }
    let vals: &[f64] = &vals;
    match fmt {
        OutputFormat::Npy => {
            let round = out_dtype
                .storable_range()
                .map(|_| crate::array_type::round_into(out_dtype));
            encode_npy_typed_f64_with(
                vals,
                1,
                out_h as usize,
                out_w as usize,
                out_dtype,
                nodata,
                return_mask,
                |v| round.map_or(v, |f| f(v)),
            )
        }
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
/// decode boundary by `ZarrVarCtx::read_window`, so `BandSource`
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

/// Whether a Zarr variable requires `f64` sampling to preserve precision (wide dtype or unscaled
/// non-complex CF scale/offset).
#[inline]
#[cfg(feature = "zonal")]
pub(crate) fn zarr_meta_needs_f64(meta: &cogzilla_zarr::ArrayMeta, unscale: bool) -> bool {
    meta.dtype.needs_f64()
        || (unscale && !meta.dtype.is_complex() && meta.scale_offset_f64().is_some())
}

/// Collect `sample(col, row)` over a `[c0..c0+w, r0..r0+h]` pixel window in row-major order.
#[cfg(feature = "zonal")]
#[inline]
pub(crate) fn sample_window<T>(
    (c0, r0): (usize, usize),
    (w, h): (usize, usize),
    sample: impl Fn(i32, i32) -> T,
) -> Vec<T> {
    let mut pixels = Vec::with_capacity(w * h);
    for r in r0..r0 + h {
        for c in c0..c0 + w {
            pixels.push(sample(c as i32, r as i32));
        }
    }
    pixels
}

pub fn f32_plane_to_le_bytes(plane: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.len() * 4);
    for &v in plane {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Float32 `.npy` of a scalar plane. `±Inf` is missing, as in the reader and GeoTIFF masks.
pub fn encode_zarr_npy(plane: &[f32], out_w: u32, out_h: u32, return_mask: bool) -> Bytes {
    let mut plane = Cow::Borrowed(plane);
    if plane.iter().any(|v| v.is_infinite()) {
        for v in plane.to_mut() {
            if v.is_infinite() {
                *v = f32::NAN;
            }
        }
    }
    encode_npy_typed(
        &plane,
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
    if let Some(dtype) = spec.and_then(|s| s.alg.as_ref().and_then(ZarrAlg::output_dtype)) {
        return dtype;
    }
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
        Bytes::new()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::encode::encode_typed_f32_chw_to_geotiff(
            raw_f32_le,
            out_w,
            out_h,
            dst_bounds,
            dst_epsg,
            kind,
            opts.return_mask,
            opts.nodata,
            opts.tiff_options,
        )
    }
}

pub(super) fn encode_rgba_for_format(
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
            crate::encode::rgba_to_npy_u8_with_policy(rgba, w, h, false, opts.return_mask, true)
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
) -> Result<Bytes, cogzilla_zarr::ZarrError> {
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
        plane: Cow<'a, [f32]>,
        default_rescale: (f32, f32),
        default_cmap: Option<ColormapName>,
    },
}

pub(super) fn apply_rgba_formula(mut rgba: Vec<u8>, spec: &ZarrRenderSpec) -> Vec<u8> {
    if let Some(cf) = &spec.color_formula {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
    }
    rgba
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

    let (linear_plane, default_rescale) = if let Some(filter_alg) = spec.speckle_filter() {
        let def_r = if filter_alg.to_db() || spec.expr.is_some() {
            (-25.0, 0.0)
        } else {
            (0.0, 0.5)
        };
        let filtered = if let Ok(layout) = WindowLayout::new(w, h, halo)
            && let Ok(padded) = PaddedPlane::with_halo(plane, layout, filter_alg.halo_pixels())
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
        (Cow::Owned(filtered), def_r)
    } else {
        (Cow::Borrowed(plane), (0.0, 255.0))
    };
    let mut base_plane = linear_plane;
    if let Some(prog) = &spec.expr {
        super::ops::eval_single_band_expr(base_plane.to_mut(), prog);
    }

    match spec.alg {
        Some(ZarrAlg::Speckle(_)) => ZarrEvaluatedPlane::Scalar {
            plane: base_plane,
            default_rescale,
            default_cmap: None,
        },
        Some(ZarrAlg::ShadedRelief {
            alg,
            default_rescale,
        }) => {
            let (rmin, rmax) = opts.rescale.unwrap_or(default_rescale);
            let ramp = cogzilla_raster::RescaleSpec::new(rmin, rmax);
            let cmap = if opts.colormap_explicit {
                opts.colormap
            } else {
                cogzilla_kernel::parse_catalog_name("terrain").unwrap_or(ColormapName::Viridis)
            };
            let lut_rgb = cmap.lut().rgb_table();
            let (dx_m, dy_m) = if alg.uses_horizon_lighting() {
                let g = crate::algorithms::ResolvedDemGrid::from_bbox_epsg(
                    alg,
                    dst_bounds,
                    dst_epsg,
                    out_w as usize,
                    out_h as usize,
                );
                (g.dx_m, g.dy_m)
            } else {
                (1.0, 1.0)
            };
            let sr_style = cogzilla_kernel::ShadedReliefStyle {
                ramp,
                lut_rgb,
                custom: spec.custom_cmap.as_ref(),
                alg,
            };
            let rgba = eval_shaded_relief_plane_rgba(
                &base_plane,
                DemPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m,
                    dy_m,
                },
                sr_style,
            );
            ZarrEvaluatedPlane::Rgba(apply_rgba_formula(rgba, spec))
        }
        Some(ZarrAlg::TerrainRgb(alg)) => {
            let rgba = crate::output::post::PostCompositePicture {
                planes: &[&base_plane],
                alpha: None,
                npix: base_plane.len(),
                paint: crate::output::post::PostPaint::Terrain {
                    algorithm: alg,
                    color_formula: spec.color_formula.as_ref(),
                    defer_nodata_fill: false,
                },
                finish: crate::output::post::PostFinish::Complete,
            }
            .paint_rgba();
            ZarrEvaluatedPlane::Rgba(rgba)
        }
        Some(ZarrAlg::DemStencil {
            alg,
            default_rescale,
            default_cmap,
        }) => {
            let g = crate::algorithms::ResolvedDemGrid::from_bbox_epsg(
                alg,
                dst_bounds,
                dst_epsg,
                out_w as usize,
                out_h as usize,
            );
            let out = eval_dem_scalar_plane(
                &base_plane,
                DemPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m: g.dx_m,
                    dy_m: g.dy_m,
                },
                g.algorithm,
            );
            ZarrEvaluatedPlane::Scalar {
                plane: Cow::Owned(out),
                default_rescale,
                default_cmap,
            }
        }
        Some(ZarrAlg::Cast { target }) => {
            let cast_rescale = target
                .storable_range()
                .map(|(lo, hi)| (lo as f32, hi as f32))
                .unwrap_or(default_rescale);
            ZarrEvaluatedPlane::Scalar {
                plane: Cow::Owned(crate::plan::eval::eval_point_op_f32(
                    &base_plane,
                    crate::plan::eval::PointOp::Cast(target),
                )),
                default_rescale: cast_rescale,
                default_cmap: None,
            }
        }
        Some(ZarrAlg::Ceil | ZarrAlg::Floor | ZarrAlg::Bitonal { .. }) => {
            let op = match spec.alg {
                Some(ZarrAlg::Ceil) => crate::plan::eval::PointOp::WrapCeil,
                Some(ZarrAlg::Floor) => crate::plan::eval::PointOp::WrapFloor,
                Some(ZarrAlg::Bitonal { threshold }) => {
                    crate::plan::eval::PointOp::Bitonal32(threshold)
                }
                _ => unreachable!(),
            };
            ZarrEvaluatedPlane::Scalar {
                plane: Cow::Owned(crate::plan::eval::eval_point_op_f32(&base_plane, op)),
                default_rescale: (0.0, 255.0),
                default_cmap: None,
            }
        }
        Some(ZarrAlg::Identity { .. }) | Some(ZarrAlg::Vector(_)) | None => {
            ZarrEvaluatedPlane::Scalar {
                plane: base_plane,
                default_rescale: opts
                    .complex_mode
                    .map_or(default_rescale, |cm| cm.default_rescale()),
                default_cmap: (opts.complex_mode == Some(ComplexMode::Phase)).then(|| {
                    cogzilla_kernel::parse_catalog_name("twilight").unwrap_or(ColormapName::Viridis)
                }),
            }
        }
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
            let planes = crate::encode::rgba_to_f32_chw(&rgba, (out_w as usize) * (out_h as usize));
            crate::encode::f32_slice_to_le_bytes(&planes)
        }
        ZarrEvaluatedPlane::Scalar { plane, .. } => crate::encode::f32_slice_to_le_bytes(&plane),
    }
}

/// Visual styling of a Zarr render that keeps `.jxl` off the scientific path.
pub fn zarr_jxl_styling(opts: &ZarrRenderOpts, spec: &ZarrRenderSpec) -> JxlStyling {
    JxlStyling {
        has_rescale: opts.rescale.is_some(),
        has_colormap: opts.colormap_explicit || spec.custom_cmap.is_some(),
        has_color_formula: spec.color_formula.is_some(),
        ..JxlStyling::default()
    }
}

/// Return the lossless scientific JPEG-XL representation for an unstyled scientific `.jxl` Zarr
/// render, `None` when it is served as visual 8-bit JXL, or an error for raw sample types wider
/// than `float32` (rather than silently narrowing them).
pub fn zarr_scientific_jxl_kind(
    src_dtype: SampleType,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    is_temporal: bool,
) -> Result<Option<ScientificJxlKind>, cogzilla_zarr::ZarrError> {
    let source = if spec
        .alg
        .as_ref()
        .is_some_and(ZarrAlg::is_non_scientific_jxl)
    {
        crate::output::select::ScientificJxlSource::VisualOnly
    } else if is_temporal
        || opts.unscale
        || opts.complex_mode.is_some()
        || spec.expr.is_some()
        || spec.alg.is_some()
    {
        crate::output::select::ScientificJxlSource::DerivedF32
    } else {
        crate::output::select::ScientificJxlSource::RawSample
    };
    crate::output::select::resolve_scientific_jxl_kind(
        fmt,
        crate::encode::raster_content_type(fmt),
        zarr_jxl_styling(opts, spec),
        source,
        src_dtype,
    )
    .map_err(|e| cogzilla_zarr::ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
fn encode_zarr_scientific_jxl(
    final_plane: &[f32],
    out_w: u32,
    out_h: u32,
    opts: &ZarrRenderOpts,
    jxl_kind: ScientificJxlKind,
) -> Result<Bytes, cogzilla_zarr::ZarrError> {
    use cogzilla_codec::jxl_encode::{AlphaMode, JxlPlanes, JxlQuality, encode_jxl_planes};

    let encoded = if jxl_kind == ScientificJxlKind::Uint16 {
        use crate::output::scientific_jxl::{IntegerDepth, encode_integer_planes};
        encode_integer_planes(
            &[final_plane],
            (out_w, out_h),
            IntegerDepth::U16,
            None,
            opts.return_mask,
            opts.nodata,
        )
    } else {
        encode_jxl_planes(
            JxlPlanes::F32(&[final_plane]),
            out_w,
            out_h,
            AlphaMode::None,
            JxlQuality::Lossless,
        )
    };
    encoded
        .map(Bytes::from)
        .map_err(|e| cogzilla_zarr::ZarrError::InvalidSelection {
            detail: format!("JPEG-XL encode failed: {e}"),
        })
}

#[cfg(not(all(feature = "jxl-encode", not(target_arch = "wasm32"))))]
fn encode_zarr_scientific_jxl(
    _: &[f32],
    _: u32,
    _: u32,
    _: &ZarrRenderOpts,
    _: ScientificJxlKind,
) -> Result<Bytes, cogzilla_zarr::ZarrError> {
    Err(cogzilla_zarr::ZarrError::InvalidSelection {
        detail: "JPEG-XL encoding is not enabled in this build".into(),
    })
}

/// Encode an unstyled Zarr scalar `f32` plane as `.npy`, honoring `ZarrAlg::output_dtype`
/// (shared by both CPU and GPU DEM paths so hillshade emits `uint8` consistently; #3365).
#[inline(never)]
pub(crate) fn encode_zarr_scalar_npy_for_spec(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    spec: &ZarrRenderSpec,
    return_mask: bool,
) -> Bytes {
    match spec.alg.as_ref().and_then(ZarrAlg::output_dtype) {
        Some(dtype) => encode_npy_typed(
            plane,
            1,
            out_h as usize,
            out_w as usize,
            dtype,
            None,
            return_mask,
        ),
        None => encode_zarr_npy(plane, out_w, out_h, return_mask),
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
) -> Result<Bytes, cogzilla_zarr::ZarrError> {
    spec.validate_expr()?;
    let w = out_w as usize;
    let h = out_h as usize;
    let is_styled = opts.rescale.is_some()
        || opts.colormap_explicit
        || spec.custom_cmap.is_some()
        || spec.color_formula.is_some();
    // Preserve exact wide integer cast values (e.g., u32/i32) without rounding through f32 (#3392).
    if halo == 0
        && !is_styled
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && let Some(ZarrAlg::Cast { target }) = spec.alg
        && target.needs_f64()
    {
        let mut base = Cow::Borrowed(plane);
        if let Some(prog) = &spec.expr {
            super::ops::eval_single_band_expr(base.to_mut(), prog);
        }
        let vals: Vec<f64> = base
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    crate::array_type::astype_exact_f64(target, f64::from(v))
                } else {
                    f64::NAN
                }
            })
            .collect();
        return Ok(encode_zarr_f64_plane(&ZarrF64EncodeParams {
            vals: &vals,
            out_w,
            out_h,
            dst_bounds,
            dst_epsg,
            out_dtype: target,
            nodata: None,
            return_mask: opts.return_mask,
            tiff_options: opts.tiff_options,
            fmt,
        }));
    }

    let (final_plane, default_rescale, default_cmap) = match eval_zarr_plane_with_halo(
        plane, out_w, out_h, halo, dst_bounds, dst_epsg, opts, spec,
    ) {
        ZarrEvaluatedPlane::Rgba(rgba) => {
            return Ok(encode_rgba_for_format(
                &rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt,
            ));
        }
        ZarrEvaluatedPlane::Scalar {
            plane,
            default_rescale,
            default_cmap,
        } => (plane, default_rescale, default_cmap),
    };
    let final_plane: &[f32] = &final_plane;

    if let Some(jxl_kind) = zarr_scientific_jxl_kind(src_dtype, opts, spec, fmt, is_temporal)? {
        return encode_zarr_scientific_jxl(final_plane, out_w, out_h, opts, jxl_kind);
    }

    let styled_tif = fmt == OutputFormat::RawF32 && is_styled;
    let styled_npy = fmt == OutputFormat::Npy && is_styled;
    Ok(match fmt {
        OutputFormat::Npy if !styled_npy => {
            encode_zarr_scalar_npy_for_spec(final_plane, out_w, out_h, spec, opts.return_mask)
        }
        OutputFormat::RawF32 if !styled_tif => {
            let raw = f32_plane_to_le_bytes(final_plane);
            let kind = resolve_zarr_tif_dtype(src_dtype, opts, Some(spec), is_temporal);
            encode_zarr_raw_tif(&raw, out_w, out_h, dst_bounds, dst_epsg, opts, kind)
        }
        _ => {
            let cmap = if !opts.colormap_explicit {
                default_cmap.unwrap_or(opts.colormap)
            } else {
                opts.colormap
            };
            let grey_npy = spec.custom_cmap.is_none() && cmap == ColormapName::Grayscale;
            let rgba = crate::output::post::PostCompositePicture {
                planes: &[final_plane],
                alpha: None,
                npix: final_plane.len(),
                paint: crate::output::post::PostPaint::Scalar {
                    rescale: opts.rescale.unwrap_or(default_rescale),
                    colormap: cmap,
                    custom_lut: spec.custom_cmap.as_ref(),
                    color_formula: spec.color_formula.as_ref(),
                    return_mask: opts.return_mask,
                },
                finish: crate::output::post::PostFinish::Complete,
            }
            .paint_rgba();
            if fmt == OutputFormat::Npy && grey_npy {
                return Ok(crate::encode::rgba_to_npy_u8_with_policy(
                    &rgba,
                    w,
                    h,
                    true,
                    opts.return_mask,
                    true,
                ));
            }
            encode_rgba_for_format(&rgba, out_w, out_h, dst_bounds, dst_epsg, opts, fmt)
        }
    })
}

#[cfg(test)]
mod tests;
