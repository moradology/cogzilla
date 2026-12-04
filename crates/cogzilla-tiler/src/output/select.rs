//! Array retyping, band-stack naming, and target-grid selection helpers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::algorithm_math::expression_parts;
use crate::array_type::astype;
use crate::plan::RenderStyle;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use crate::encode::GEOTIFF_CONTENT_TYPE;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use crate::encode::GEOTIFF_CONTENT_TYPE;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use compat::{
    OutputInputs, StacAssetLike, geotiff_render_format, parse_ext_format, reads_type,
    render_output_format, u16_png_render_format, wants_f32_geotiff, wants_u16_png,
    widest_sample_type, wrap_geotiff_fmt, wrap_geotiff_fmt_with_nodata,
};
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use compat::{
    OutputInputs, StacAssetLike, geotiff_render_format, parse_ext_format, reads_type,
    render_output_format, u16_png_render_format, wants_f32_geotiff, wants_u16_png,
    widest_sample_type, wrap_geotiff_fmt, wrap_geotiff_fmt_with_nodata,
};

/// Single source of truth for the `absent` fill value passed to typed `.npy` encoders:
/// - When `return_mask == true`, the explicit mask plane carries validity so absent float pixels
///   stay `NaN` and absent integer pixels stay `0` (`None`).
/// - When `unscale == true`, raw file `nodata` is in unscaled units and must not be written into
///   scaled float output (`None`).
/// - Otherwise (`return_mask == false && !unscale`), absent pixels carry the explicit `nodata`.
#[inline]
pub const fn npy_absent_fill(unscale: bool, return_mask: bool, nodata: Option<f64>) -> Option<f64> {
    if unscale || return_mask {
        None
    } else {
        nodata
    }
}

/// Single source of truth for which [`ResampleMode`] variants are supported natively by the
/// full-precision `f64` sampler (`sample_f64_scaled` / `sample_f64_general`).
#[inline]
pub fn supports_exact_f64_resample(mode: ResampleMode) -> bool {
    matches!(
        mode,
        ResampleMode::Nearest
            | ResampleMode::Bilinear
            | ResampleMode::Cubic
            | ResampleMode::CubicSpline
            | ResampleMode::Lanczos
            | ResampleMode::Gauss
            | ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    )
}

/// Number of non-alpha data bands in a TIFF IFD.
pub fn data_band_count(ifd: &cogzilla_tiff::IfdMeta) -> u16 {
    let spp = ifd.samples_per_pixel.max(1);
    let alpha = cogzilla_codec::alpha_channel_index(spp as usize, &ifd.extra_samples)
        .map_or(0u16, |_| 1u16);
    spp.saturating_sub(alpha).max(1)
}

/// Return the COG whose resolution, CRS, and bounds anchor the output target grid.
///
/// # Panics
///
/// Panics if `cogs` is empty.
pub fn target_grid_cog<'a>(
    cogs: &'a [Arc<cogzilla_io::OpenedCog>],
    bands: &RenderStyle,
) -> &'a Arc<cogzilla_io::OpenedCog> {
    if let RenderStyle::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = bands
        && cogs.len() > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        let pan_slot = usize::from(bands_1based[last_idx].saturating_sub(1)).min(cogs.len() - 1);
        return &cogs[pan_slot];
    }
    &cogs[0]
}

/// Build per-band labels for a multi-asset stack from asset `names`, per-asset band `bands`
/// counts, and per-asset `(expression, selected_bands)` `options`.
pub fn item_stack_names(
    names: &[String],
    bands: &[u16],
    options: &[(Option<String>, Option<Vec<u16>>)],
    as_band: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    for ((name, &count), (own, chosen)) in names.iter().zip(bands).zip(options) {
        if as_band {
            out.push(name.clone());
            continue;
        }
        match own {
            Some(own) => out.extend(expression_parts(own).map(|part| format!("{name}_{part}"))),
            None => {
                let read: Vec<u16> = chosen.clone().unwrap_or_else(|| (1..=count).collect());
                out.extend(read.iter().map(|k| format!("{name}_b{k}")));
            }
        }
    }
    out
}

/// Whether `data` may be an array the renderers wrote in float32: a float32 `.npy`, or a
/// GeoTIFF (Classic or BigTIFF, whose samples [`array_in_its_type`] reads before retyping).
pub fn may_be_f32_array(data: &[u8]) -> bool {
    let npy = data.starts_with(b"\x93NUMPY")
        && data
            .get(10..80)
            .is_some_and(|dict| dict.windows(4).any(|w| w == b"<f4'"));
    npy || data.starts_with(b"II*\0") || data.starts_with(b"II+\0")
}

/// An array the renderers wrote in float32, as `.npy` or as a GeoTIFF, rewritten in `kind`.
///
/// Returns `data` unchanged if `kind` is `None` or if decoding/retyping fails.
pub fn array_in_its_type(
    data: Bytes,
    kind: Option<SampleType>,
    mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    array_in_its_type_rounded(data, kind, mask, None, None, tiff_options)
}

/// [`array_in_its_type`], each value first rounded by `rounding` and put in `kind` as
/// numpy's `astype` puts it ([`crate::array_type::astype`]).
///
/// Returns `data` unchanged if `kind` is `None` or if decoding/retyping fails.
pub fn array_in_its_type_rounded(
    data: Bytes,
    kind: Option<SampleType>,
    mask: bool,
    nodata_fill: Option<f64>,
    rounding: Option<fn(f64) -> f64>,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    let Some(kind) = kind else { return data };
    let prepare = |v: f64| match rounding {
        Some(round) => astype(kind, round(v)),
        None => v,
    };
    let typed = if data.starts_with(b"II*\0") || data.starts_with(b"II+\0") {
        cogzilla_tiff::geotiff::retype_f32_geotiff_with_options(
            &data,
            kind,
            mask,
            nodata_fill,
            prepare,
            tiff_options,
        )
    } else {
        cogzilla_kernel::retype_f32_npy_with(&data, kind, mask, nodata_fill, prepare)
    };
    typed.unwrap_or(data)
}

/// Returns `Some(max_sample)` when `cog` is a single-band unsigned >8-bit (`Uint12` / `Uint16`)
/// TIFF with `PhotometricInterpretation = 0` (`MinIsWhite` / `WhiteIsZero`) and no explicit
/// `ColorMap` palette.
///
/// `<= 8`-bit `MinIsWhite` TIFFs already receive a compact inverted grayscale `color_map` in
/// `cogzilla-tiff`; `Uint12`/`Uint16` skip palette synthesis to avoid a 65,536-entry LUT and
/// instead invert visual grayscale rendering while preserving exact raw numeric reads.
pub(crate) fn miniswhite_visual_max(cog: &cogzilla_io::OpenedCog) -> Option<f32> {
    let full = cog.index.full_res();
    if full.photometric == 0
        && full.samples_per_pixel == 1
        && cog.index.color_map.is_none()
    {
        match full.sample_type {
            SampleType::Uint16 => Some(65_535.0),
            SampleType::Uint12 => Some(4_095.0),
            _ => None,
        }
    } else {
        None
    }
}

/// Invert default single-band grayscale rescale for >8-bit unsigned `MinIsWhite` TIFFs
/// (`PhotometricInterpretation = 0`, `samples_per_pixel = 1`, no explicit `ColorMap`)
/// when rendering visual output with default grayscale styling.
pub(crate) fn apply_miniswhite_visual_rescale(
    cog: &cogzilla_io::OpenedCog,
    rescale: (f32, f32),
    colormap: cogzilla_kernel::ColormapName,
    format: OutputFormat,
    has_custom_lut: bool,
) -> (f32, f32) {
    if !has_custom_lut
        && matches!(colormap, cogzilla_kernel::ColormapName::Grayscale)
        && matches!(
            format,
            OutputFormat::Png
                | OutputFormat::Webp { .. }
                | OutputFormat::Jpeg { .. }
                | OutputFormat::RawRgba
        )
        && rescale == (0.0, 65_535.0)
        && let Some(max_val) = miniswhite_visual_max(cog)
    {
        return (max_val, 0.0);
    }
    rescale
}

#[cfg_attr(not(feature = "server-compat"), allow(dead_code, unreachable_pub))]
mod compat {
    use std::sync::Arc;

    use bytes::Bytes;
    use cogzilla_kernel::{OutputFormat, ResampleMode};
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffWriteOptions, encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
    };

    use super::{data_band_count, miniswhite_visual_max, supports_exact_f64_resample};
    use crate::array_type::wider_type;
    use crate::encode::{GEOTIFF_CONTENT_TYPE, png_of_16_bits};
    use crate::error::TilerError;
    use crate::plan::RenderStyle;

    pub fn parse_ext_format(
        ext: &str,
        webp_quality: Option<f32>,
        jpeg_quality: u8,
    ) -> Result<(OutputFormat, &'static str), TilerError> {
        match ext {
            "png" | "pngraw" => Ok((OutputFormat::Png, "image/png")),
            "tif" | "tiff" => Ok((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)),
            "webp" => Ok((
                OutputFormat::Webp {
                    quality: webp_quality,
                },
                "image/webp",
            )),
            "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")),
            "f32" | "bin" | "raw" => Ok((OutputFormat::RawF32, "application/octet-stream")),
            "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
            "" => Err(TilerError::BadRequest(
                "format must not be empty (use png, webp, jpg, f32, npy, or tif)".into(),
            )),
            other => Err(TilerError::BadRequest(format!(
                "unsupported format '.{other}' (use .png, .webp, .jpg, or .f32)"
            ))),
        }
    }

    /// The type that holds every band of `assets` as read.
    pub fn reads_type<A: StacAssetLike>(assets: &[A]) -> SampleType {
        assets
            .iter()
            .map(StacAssetLike::asset_sample_type)
            .collect::<crate::array_type::DtypeRule>()
            .resolve()
            .unwrap_or(SampleType::Float32)
    }

    /// Format-agnostic interface shared by `Arc<OpenedCog>` and `StacRasterAsset` so STAC
    /// band stacking, scale/offset adjustment, and array typing work once across COGs & Zarr (#715).
    pub trait StacAssetLike: Clone {
        fn asset_band_count(&self) -> u16;
        fn asset_sample_type(&self) -> SampleType;
        fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32);
        fn asset_nodata_f64(&self) -> Option<f64>;
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog>;
    }

    impl StacAssetLike for Arc<cogzilla_io::OpenedCog> {
        fn asset_band_count(&self) -> u16 {
            data_band_count(self.index.full_res())
        }
        fn asset_sample_type(&self) -> SampleType {
            self.index.full_res().sample_type
        }
        fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
            (
                self.index.scales.get(band_0based).copied().unwrap_or(1.0),
                self.index.offsets.get(band_0based).copied().unwrap_or(0.0),
            )
        }
        fn asset_nodata_f64(&self) -> Option<f64> {
            self.index.nodata_f64.or_else(|| self.index.nodata.map(f64::from))
        }
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
            Some(self)
        }
    }

    #[cfg(all(feature = "stac", feature = "native-io", not(target_arch = "wasm32")))]
    impl StacAssetLike for crate::stac::native_assets::NativeStacAsset {
        fn asset_band_count(&self) -> u16 {
            self.band_count()
        }
        fn asset_sample_type(&self) -> SampleType {
            self.sample_type()
        }
        fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
            match self {
                crate::stac::native_assets::NativeStacAsset::Cog(cog) => {
                    cog.asset_scale_offset(band_0based)
                }
                #[cfg(feature = "zarr")]
                crate::stac::native_assets::NativeStacAsset::Zarr(z) => {
                    z.meta.scale_offset().unwrap_or((1.0, 0.0))
                }
                #[cfg(not(feature = "zarr"))]
                crate::stac::native_assets::NativeStacAsset::_Phantom(_, never) => match *never {},
            }
        }
        fn asset_nodata_f64(&self) -> Option<f64> {
            match self {
                crate::stac::native_assets::NativeStacAsset::Cog(cog) => cog.asset_nodata_f64(),
                #[cfg(feature = "zarr")]
                crate::stac::native_assets::NativeStacAsset::Zarr(z) => z.meta.effective_nodata(),
                #[cfg(not(feature = "zarr"))]
                crate::stac::native_assets::NativeStacAsset::_Phantom(_, never) => match *never {},
            }
        }
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
            self.as_cog().map(|c| c.as_ref())
        }
    }

    /// Return the widest `SampleType` across one or more stacked COGs / Zarr assets (matching numpy band stacking).
    pub fn widest_sample_type<A: StacAssetLike>(assets: &[A]) -> SampleType {
        assets
            .iter()
            .map(StacAssetLike::asset_sample_type)
            .reduce(wider_type)
            .unwrap_or(SampleType::Uint8)
    }

    /// Borrowed view of query fields needed for output format selection.
    #[derive(Debug, Clone, Copy)]
    pub struct OutputInputs<'a> {
        pub unscale: bool,
        pub has_rescale: bool,
        pub colormap_explicit: bool,
        pub has_custom_colormap: bool,
        pub has_color_formula: bool,
        pub is_shown: bool,
        pub algorithm: Option<&'a str>,
        pub has_expr_raw: bool,
        pub buffer: f32,
        pub resample: ResampleMode,
        pub reproject: ResampleMode,
        pub return_mask: bool,
        pub has_embedded_palette: bool,
    }

    /// Return true when a `.tif`/`.tiff` request should emit a native IEEE Float32 GeoTIFF
    /// (`SampleFormat=3`, `GDAL_NODATA="nan"`) instead of an 8-bit visual RGB/RGBA GeoTIFF.
    pub fn wants_f32_geotiff(
        ct: &str,
        q: &OutputInputs<'_>,
        source_cog: Option<&cogzilla_io::OpenedCog>,
        bands: &RenderStyle,
        sample_type: SampleType,
    ) -> bool {
        if ct != GEOTIFF_CONTENT_TYPE {
            return false;
        }
        if q.has_rescale || q.colormap_explicit || q.has_custom_colormap || q.has_color_formula {
            return false;
        }
        match bands {
            RenderStyle::Terrain { .. } => false,
            RenderStyle::Dem { algorithm, .. } => {
                if let Some(name) = q.algorithm
                    && let Some(def) = crate::algorithms::lookup_algorithm(name)
                {
                    return !def.out_dtype.is_uint8();
                }
                !matches!(
                    algorithm,
                    cogzilla_kernel::DemAlgorithm::Hillshade { .. }
                        | cogzilla_kernel::DemAlgorithm::MultidirectionalHillshade { .. }
                        | cogzilla_kernel::DemAlgorithm::Contours { .. }
                )
            }
            RenderStyle::SingleBand { .. } => {
                q.unscale
                    || (source_cog.is_none_or(|c| c.index.color_map.is_none())
                        && !matches!(sample_type, SampleType::Uint8))
            }
            RenderStyle::Rgb { .. } | RenderStyle::Pansharpen { .. } => {
                q.unscale || !matches!(sample_type, SampleType::Uint8)
            }
            RenderStyle::ExprVm { .. }
            | RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Speckle { .. }
            | RenderStyle::Complex { .. }
            | RenderStyle::ComplexCoherence { .. }
            | RenderStyle::Spectral { .. }
            | RenderStyle::SarRgb { .. } => true,
            RenderStyle::LuptonRgb { .. } | RenderStyle::Vector { .. } => false,
        }
    }

    pub fn geotiff_render_format(
        fmt: OutputFormat,
        ct: &str,
        q: &OutputInputs<'_>,
        source_cog: Option<&cogzilla_io::OpenedCog>,
        bands: &RenderStyle,
        sample_type: SampleType,
        allow_f64: bool,
    ) -> OutputFormat {
        let can_exact_f64 = allow_f64
            && sample_type.needs_f64()
            && !q.unscale
            && !q.is_shown
            && q.algorithm.is_none()
            && !q.has_expr_raw
            && supports_exact_f64_resample(q.resample)
            && supports_exact_f64_resample(q.reproject)
            && matches!(
                bands,
                RenderStyle::SingleBand { .. }
                    | RenderStyle::Rgb { .. }
                    | RenderStyle::MultiBand { .. }
            );
        if wants_f32_geotiff(ct, q, source_cog, bands, sample_type) {
            if can_exact_f64 {
                if matches!(sample_type, SampleType::Int64 | SampleType::Uint64)
                    && q.resample == ResampleMode::Nearest
                    && q.reproject == ResampleMode::Nearest
                {
                    OutputFormat::NpyF64
                } else {
                    OutputFormat::RawF64
                }
            } else if q.return_mask
                && source_cog.is_some_and(|c| {
                    let full = c.index.full_res();
                    cogzilla_codec::alpha_channel_index(
                        full.samples_per_pixel as usize,
                        &full.extra_samples,
                    )
                    .is_some()
                })
            {
                OutputFormat::Npy
            } else {
                OutputFormat::RawF32
            }
        } else if fmt == OutputFormat::Npy && can_exact_f64 {
            OutputFormat::NpyF64
        } else {
            fmt
        }
    }

    /// Return true when an unrescaled `Uint16` `.png` request should emit a 16-bit PNG
    /// matching TiTiler / GDAL's PNG driver instead of downscaling to 8-bit.
    pub fn wants_u16_png(
        fmt: OutputFormat,
        ct: &str,
        q: &OutputInputs<'_>,
        bands: &RenderStyle,
        sample_type: SampleType,
    ) -> bool {
        fmt == OutputFormat::Png
            && ct == "image/png"
            && matches!(sample_type, SampleType::Uint12 | SampleType::Uint16)
            && !q.unscale
            && !q.has_rescale
            && !q.colormap_explicit
            && !q.has_custom_colormap
            && !q.has_color_formula
            && q.algorithm.is_none()
            && !q.has_expr_raw
            && !q.has_embedded_palette
            && matches!(bands, RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. })
            && (bands.output_bands() + usize::from(q.return_mask)) <= 4
    }

    /// Intermediate render format for 16-bit PNG output: uses [`OutputFormat::Npy`] when
    /// `return_mask` is enabled on a source with an alpha band so continuous 16-bit alpha
    /// (`1..=65534`) is preserved instead of binarized, and [`OutputFormat::RawF32`] otherwise.
    pub fn u16_png_render_format(
        source_cog: Option<&cogzilla_io::OpenedCog>,
        return_mask: bool,
    ) -> OutputFormat {
        let has_alpha = return_mask
            && source_cog.is_some_and(|c| {
                let full = c.index.full_res();
                cogzilla_codec::alpha_channel_index(
                    full.samples_per_pixel as usize,
                    &full.extra_samples,
                )
                .is_some()
            });
        if has_alpha {
            OutputFormat::Npy
        } else {
            OutputFormat::RawF32
        }
    }

    pub fn render_output_format(
        fmt: OutputFormat,
        ct: &str,
        q: &OutputInputs<'_>,
        source_cog: Option<&cogzilla_io::OpenedCog>,
        bands: &RenderStyle,
        sample_type: SampleType,
        allow_f64: bool,
    ) -> OutputFormat {
        if wants_u16_png(fmt, ct, q, bands, sample_type)
            && source_cog.is_none_or(|c| miniswhite_visual_max(c).is_none())
        {
            u16_png_render_format(source_cog, q.return_mask)
        } else {
            geotiff_render_format(fmt, ct, q, source_cog, bands, sample_type, allow_f64)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wrap_geotiff_fmt(
        data: Bytes,
        ct: &'static str,
        fmt: OutputFormat,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        return_mask: bool,
        tiff_options: GeoTiffWriteOptions,
    ) -> Bytes {
        wrap_geotiff_fmt_with_nodata(data, ct, fmt, w, h, bbox, epsg, return_mask, None, tiff_options)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wrap_geotiff_fmt_with_nodata(
        data: Bytes,
        ct: &'static str,
        fmt: OutputFormat,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        return_mask: bool,
        nodata: Option<&str>,
        tiff_options: GeoTiffWriteOptions,
    ) -> Bytes {
        if ct == GEOTIFF_CONTENT_TYPE {
            if matches!(fmt, OutputFormat::NpyF64) {
                cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_nodata_and_options(
                    &data,
                    bbox,
                    epsg,
                    return_mask,
                    nodata,
                    tiff_options,
                )
                .unwrap_or_default()
            } else if matches!(fmt, OutputFormat::RawF64) {
                let n_px = (w as usize).saturating_mul(h as usize).max(1);
                let n_bands = (data.len() / (n_px * 8)).max(1);
                let vals: Vec<f64> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c))
                    .collect();
                cogzilla_tiff::geotiff::write_geotiff_typed_f64_with_options(
                    &vals,
                    n_bands,
                    SampleType::Float64,
                    cogzilla_tiff::geotiff::GeoTiffGridSpec {
                        width: w,
                        height: h,
                        bbox,
                        epsg,
                        return_mask,
                        options: tiff_options,
                    },
                )
            } else if matches!(fmt, OutputFormat::Npy) {
                if let Some(tif) = cogzilla_tiff::geotiff::encode_geotiff_from_f32_npy_with_options(
                    &data,
                    bbox,
                    epsg,
                    return_mask,
                    tiff_options,
                ) {
                    return tif;
                }
                if data.starts_with(b"\x93NUMPY")
                    && let Some(tif) =
                        cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_nodata_and_options(
                            &data,
                            bbox,
                            epsg,
                            return_mask,
                            nodata,
                            tiff_options,
                        )
                {
                    return tif;
                }
                encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            } else if matches!(fmt, OutputFormat::RawF32) {
                encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            } else {
                encode_geotiff_rgba_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            }
        } else if ct == "image/png" && matches!(fmt, OutputFormat::Npy) {
            if data.starts_with(b"\x89PNG") {
                return data;
            }
            if let Some((shape, start)) = cogzilla_raster::f32_npy_shape(&data)
                && let [planes, nh, nw] = shape[..]
                && nh == h as usize
                && nw == w as usize
                && planes >= 1
            {
                let n_px = nh * nw;
                let body = &data[start..];
                if body.len() == planes * n_px * 4 {
                    let vals: Vec<f32> = body
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    let has_alpha_plane = return_mask && planes > 1;
                    let n_bands = planes - usize::from(has_alpha_plane);
                    if n_bands >= 1 && (n_bands + usize::from(return_mask)) <= 4 {
                        let alpha_plane = has_alpha_plane.then(|| &vals[n_bands * n_px..]);
                        return crate::encode::png_of_16_bits_with_alpha(
                            &vals[..n_bands * n_px],
                            n_bands,
                            nw,
                            nh,
                            alpha_plane,
                            return_mask,
                        );
                    }
                }
            }
            // If a fallback path produced RawF32 instead of Npy, encode it directly rather than
            // silently returning a blank 16-bit PNG (skip when buffer starts with NPY magic so a
            // non-f32 NPY header is never misinterpreted as float32 pixels).
            if !data.starts_with(b"\x93NUMPY")
                && let Some(n_px) = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)
                && let Some(row_bytes) = n_px.checked_mul(4)
            {
                let n_bands = data.len() / row_bytes;
                if n_bands >= 1
                    && data.len() == n_bands * row_bytes
                    && (n_bands + usize::from(return_mask)) <= 4
                {
                    let vals: Vec<f32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    return png_of_16_bits(&vals, n_bands, w as usize, h as usize, return_mask);
                }
            }
            debug_assert!(
                false,
                "wrap_geotiff_fmt: unexpected Npy buffer length {} for {}x{} 16-bit PNG",
                data.len(),
                w,
                h
            );
            png_of_16_bits(&[], 1, w.max(1) as usize, h.max(1) as usize, return_mask)
        } else if ct == "image/png" && matches!(fmt, OutputFormat::RawF32) {
            if let Some(n_px) = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)
                && let Some(row_bytes) = n_px.checked_mul(4)
            {
                let n_bands = data.len() / row_bytes;
                if n_bands >= 1
                    && data.len() == n_bands * row_bytes
                    && (n_bands + usize::from(return_mask)) <= 4
                {
                    let vals: Vec<f32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    return png_of_16_bits(&vals, n_bands, w as usize, h as usize, return_mask);
                }
            }
            debug_assert!(
                false,
                "wrap_geotiff_fmt: unexpected RawF32 buffer length {} for {}x{} 16-bit PNG",
                data.len(),
                w,
                h
            );
            png_of_16_bits(&[], 1, w.max(1) as usize, h.max(1) as usize, return_mask)
        } else {
            data
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::ResampleMode;
    use cogzilla_tiff::geotiff::{
        encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
    };
    use crate::error::TilerError;

    #[test]
    fn wide_dtypes_select_exact_f64_for_mode_and_average() {
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        for st in [
            SampleType::Uint32,
            SampleType::Int32,
            SampleType::Float64,
            SampleType::Int64,
            SampleType::Uint64,
        ] {
            for mode in [
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                ResampleMode::Average,
                ResampleMode::Mode,
            ] {
                let inputs = OutputInputs {
                    has_rescale: false,
                    colormap_explicit: false,
                    has_custom_colormap: false,
                    has_color_formula: false,
                    unscale: false,
                    is_shown: false,
                    algorithm: None,
                    has_expr_raw: false,
                    has_embedded_palette: false,
                    buffer: 0.0,
                    resample: mode,
                    reproject: mode,
                    return_mask: false,
                };
                assert_eq!(
                    geotiff_render_format(
                        OutputFormat::Npy,
                        "application/x-binary",
                        &inputs,
                        None,
                        &style,
                        st,
                        true,
                    ),
                    OutputFormat::NpyF64,
                    "npy {st:?} {mode:?}"
                );
                let expected_geotiff_fmt = if matches!(st, SampleType::Int64 | SampleType::Uint64)
                    && mode == ResampleMode::Nearest
                {
                    OutputFormat::NpyF64
                } else {
                    OutputFormat::RawF64
                };
                assert_eq!(
                    geotiff_render_format(
                        OutputFormat::RawF32,
                        GEOTIFF_CONTENT_TYPE,
                        &inputs,
                        None,
                        &style,
                        st,
                        true,
                    ),
                    expected_geotiff_fmt,
                    "geotiff {st:?} {mode:?}"
                );
            }
        }
    }

    #[derive(Clone)]
    struct MockAsset {
        bands: u16,
        sample_type: SampleType,
        nodata: Option<f64>,
    }

    impl StacAssetLike for MockAsset {
        fn asset_band_count(&self) -> u16 {
            self.bands
        }
        fn asset_sample_type(&self) -> SampleType {
            self.sample_type
        }
        fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) {
            (1.0, 0.0)
        }
        fn asset_nodata_f64(&self) -> Option<f64> {
            self.nodata
        }
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
            None
        }
    }

    fn default_inputs() -> OutputInputs<'static> {
        OutputInputs {
            unscale: false,
            has_rescale: false,
            colormap_explicit: false,
            has_custom_colormap: false,
            has_color_formula: false,
            is_shown: false,
            algorithm: None,
            has_expr_raw: false,
            buffer: 0.0,
            resample: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            return_mask: false,
            has_embedded_palette: false,
        }
    }

    #[test]
    fn parse_ext_format_covers_supported_and_rejects_unknown() {
        assert_eq!(parse_ext_format("png", None, 85).unwrap(), (OutputFormat::Png, "image/png"));
        assert_eq!(parse_ext_format("pngraw", None, 85).unwrap(), (OutputFormat::Png, "image/png"));
        let empty_err = parse_ext_format("", None, 85).unwrap_err();
        assert!(matches!(empty_err, TilerError::BadRequest(msg) if msg.contains("empty")));
        assert_eq!(
            parse_ext_format("tif", None, 85).unwrap(),
            (OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)
        );
        assert_eq!(
            parse_ext_format("tiff", None, 85).unwrap(),
            (OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)
        );
        assert_eq!(
            parse_ext_format("webp", Some(80.0), 85).unwrap(),
            (OutputFormat::Webp { quality: Some(80.0) }, "image/webp")
        );
        assert_eq!(
            parse_ext_format("jpg", None, 72).unwrap(),
            (OutputFormat::Jpeg { quality: 72 }, "image/jpeg")
        );
        assert_eq!(
            parse_ext_format("jpeg", None, 90).unwrap(),
            (OutputFormat::Jpeg { quality: 90 }, "image/jpeg")
        );
        for ext in ["f32", "bin", "raw"] {
            assert_eq!(
                parse_ext_format(ext, None, 85).unwrap(),
                (OutputFormat::RawF32, "application/octet-stream")
            );
        }
        assert_eq!(
            parse_ext_format("npy", None, 85).unwrap(),
            (OutputFormat::Npy, "application/x-binary")
        );
        let err = parse_ext_format("bmp", None, 85).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains(".bmp")));
    }

    #[test]
    fn reads_type_and_widest_sample_type_promote_and_default() {
        let empty: [MockAsset; 0] = [];
        assert_eq!(reads_type(&empty), SampleType::Float32);
        assert_eq!(widest_sample_type(&empty), SampleType::Uint8);

        let mixed = [
            MockAsset { bands: 1, sample_type: SampleType::Uint8, nodata: None },
            MockAsset { bands: 1, sample_type: SampleType::Int16, nodata: None },
        ];
        assert_eq!(reads_type(&mixed), SampleType::Int16);
        assert_eq!(widest_sample_type(&mixed), SampleType::Int16);

        let float_mix = [
            MockAsset { bands: 1, sample_type: SampleType::Uint16, nodata: None },
            MockAsset { bands: 1, sample_type: SampleType::Float32, nodata: None },
        ];
        assert_eq!(reads_type(&float_mix), SampleType::Float32);
        assert_eq!(widest_sample_type(&float_mix), SampleType::Float32);
    }

    #[tokio::test]
    async fn data_band_count_excludes_alpha_and_floors_at_one() {
        let rgba = [10u8, 20, 30, 255].repeat(4);
        let tif_rgba = encode_geotiff_rgba_with_options(
            2,
            2,
            &rgba,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            true,
            GeoTiffWriteOptions::default(),
        );
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://rgba.tif", tif_rgba.to_vec());
        let ctx = crate::cog::TilerContext::new(store, 1024 * 1024);
        let cog = ctx.open_cog("mem://rgba.tif").await.unwrap();
        let mut ifd = cog.index.full_res().clone();
        assert_eq!(data_band_count(&ifd), 3);

        ifd.extra_samples.clear();
        ifd.samples_per_pixel = 3;
        assert_eq!(data_band_count(&ifd), 3);

        ifd.samples_per_pixel = 0;
        assert_eq!(data_band_count(&ifd), 1);
    }

    #[test]
    fn wants_f32_geotiff_respects_visual_overrides_and_styles() {
        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let q = default_inputs();
        assert!(!wants_f32_geotiff("image/png", &q, None, &single, SampleType::Float32));
        assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &single, SampleType::Float32));
        assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &single, SampleType::Uint8));

        let q_unscale = OutputInputs { unscale: true, ..q };
        assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_unscale, None, &single, SampleType::Uint8));

        let q_rescale = OutputInputs { has_rescale: true, ..q };
        assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_rescale, None, &single, SampleType::Float32));

        let q_cmap = OutputInputs { colormap_explicit: true, ..q };
        assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q_cmap, None, &single, SampleType::Float32));

        let hillshade = RenderStyle::Dem {
            band_1based: 1,
            math: None,
            algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        assert!(!wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &hillshade, SampleType::Float32));

        let slope = RenderStyle::Dem {
            band_1based: 1,
            math: None,
            algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &slope, SampleType::Float32));

        let multi = RenderStyle::MultiBand { bands_1based: vec![1, 2] };
        assert!(wants_f32_geotiff(GEOTIFF_CONTENT_TYPE, &q, None, &multi, SampleType::Uint8));
    }

    #[test]
    fn wants_u16_png_and_render_output_format_select_raw_f32_for_u16() {
        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 65535.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let q = default_inputs();
        assert!(wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint16));
        assert!(wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint12));
        assert!(!wants_u16_png(OutputFormat::Png, "image/png", &q, &single, SampleType::Uint8));
        assert!(!wants_u16_png(OutputFormat::Png, "image/png", &OutputInputs { has_rescale: true, ..q }, &single, SampleType::Uint16));
        assert!(!wants_u16_png(OutputFormat::Png, "image/png", &OutputInputs { has_embedded_palette: true, ..q }, &single, SampleType::Uint16));

        assert_eq!(
            render_output_format(OutputFormat::Png, "image/png", &q, None, &single, SampleType::Uint16, true),
            OutputFormat::RawF32
        );
        assert_eq!(
            render_output_format(OutputFormat::Png, "image/png", &q, None, &single, SampleType::Uint8, true),
            OutputFormat::Png
        );
    }

    #[test]
    fn wrap_geotiff_fmt_round_trips_rgba_f32_f64_npy_and_16bit_png() {
        let bbox = [-10.0, 40.0, -9.0, 41.0];
        let opts = GeoTiffWriteOptions::default();

        // RawRgba -> GeoTIFF
        let rgba = Bytes::from([255u8, 0, 128, 255].repeat(4));
        let tif_rgba = wrap_geotiff_fmt(rgba, GEOTIFF_CONTENT_TYPE, OutputFormat::RawRgba, 2, 2, bbox, 4326, true, opts);
        assert!(tif_rgba.starts_with(b"II*\0"));

        // RawF32 -> GeoTIFF
        let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, f32::NAN].iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif_f32 = wrap_geotiff_fmt(Bytes::from(f32_bytes.clone()), GEOTIFF_CONTENT_TYPE, OutputFormat::RawF32, 2, 2, bbox, 4326, true, opts);
        assert!(tif_f32.starts_with(b"II*\0"));

        // RawF64 -> GeoTIFF
        let f64_bytes: Vec<u8> = [10.5f64, 20.5, 30.5, 40.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif_f64 = wrap_geotiff_fmt(Bytes::from(f64_bytes), GEOTIFF_CONTENT_TYPE, OutputFormat::RawF64, 2, 2, bbox, 4326, false, opts);
        assert!(tif_f64.starts_with(b"II*\0"));

        // Npy (f32) -> GeoTIFF
        let hdr = cogzilla_kernel::encode_npy_header("<f4", &[1, 2, 2]);
        let mut npy = Vec::with_capacity(hdr.len() + f32_bytes.len());
        npy.extend_from_slice(&hdr);
        npy.extend_from_slice(&f32_bytes);
        let tif_npy = wrap_geotiff_fmt(Bytes::from(npy), GEOTIFF_CONTENT_TYPE, OutputFormat::Npy, 2, 2, bbox, 4326, false, opts);
        assert!(tif_npy.starts_with(b"II*\0"));

        // RawF32 + image/png -> 16-bit PNG
        let u16_f32: Vec<u8> = [0.0f32, 1000.0, 32768.0, 65535.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let png16 = wrap_geotiff_fmt(Bytes::from(u16_f32), "image/png", OutputFormat::RawF32, 2, 2, bbox, 4326, false, opts);
        assert!(png16.starts_with(b"\x89PNG"));

        // Npy + image/png with continuous alpha preserves intermediate 16-bit alpha (#1675)
        let raw_1px: Vec<u8> = [1234.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let alpha_1px = [32768.0f32 * (255.0 / 65535.0)];
        let npy_alpha = cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
            Bytes::from(raw_1px),
            1,
            1,
            1,
            Some(&alpha_1px),
            true,
        );
        let png16_alpha = wrap_geotiff_fmt(npy_alpha, "image/png", OutputFormat::Npy, 1, 1, bbox, 4326, true, opts);
        let expected = crate::encode::png_of_16_bits_with_alpha(&[1234.0], 1, 1, 1, Some(&alpha_1px), true);
        let binary = crate::encode::png_of_16_bits(&[1234.0], 1, 1, 1, true);
        assert!(png16_alpha.starts_with(b"\x89PNG"));
        assert_eq!(png16_alpha[24], 16, "16-bit PNG depth");
        assert_eq!(png16_alpha[25], 4, "Grayscale+Alpha color type");
        assert_eq!(png16_alpha, expected);
        assert_ne!(png16_alpha, binary, "partial alpha must not binarize to 65535");

        // Npy + image/png with RawF32 fallback bytes still encodes a valid 16-bit PNG (not blank)
        let raw_fb: Vec<u8> = [1234.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let png16_fb = wrap_geotiff_fmt(Bytes::from(raw_fb), "image/png", OutputFormat::Npy, 1, 1, bbox, 4326, true, opts);
        assert_eq!(png16_fb, binary);

        // Unified npy_absent_fill single source of truth
        assert_eq!(npy_absent_fill(false, false, Some(-9999.0)), Some(-9999.0));
        assert_eq!(npy_absent_fill(true, false, Some(-9999.0)), None);
        assert_eq!(npy_absent_fill(false, true, Some(-9999.0)), None);

        // Non-GeoTIFF / non-RawF32 passes through untouched
        let raw_pass = Bytes::from_static(b"passthrough");
        assert_eq!(
            wrap_geotiff_fmt(raw_pass.clone(), "image/webp", OutputFormat::Webp { quality: None }, 2, 2, bbox, 4326, false, opts),
            raw_pass
        );
    }

    #[test]
    fn item_stack_names_handles_as_band_own_expr_and_chosen_bands() {
        let names = vec!["red".into(), "nir".into(), "swir".into()];
        let bands = [3u16, 2, 1];
        let opts = [
            (None, Some(vec![2, 1])),
            (Some("b1+b2;b1-b2".into()), None),
            (None, None),
        ];
        assert_eq!(
            item_stack_names(&names, &bands, &opts, false),
            vec!["red_b2", "red_b1", "nir_b1+b2", "nir_b1-b2", "swir_b1"]
        );
        assert_eq!(item_stack_names(&names, &bands, &opts, true), names);
    }

    #[test]
    fn may_be_f32_array_detects_f32_npy_and_tiff_headers_only() {
        let f32_npy = cogzilla_kernel::encode_npy_header("<f4", &[1, 2, 2]);
        let u8_npy = cogzilla_kernel::encode_npy_header("|u1", &[1, 2, 2]);
        assert!(may_be_f32_array(&f32_npy));
        assert!(!may_be_f32_array(&u8_npy));
        assert!(may_be_f32_array(b"II*\0rest"));
        assert!(may_be_f32_array(b"II+\0rest"));
        assert!(!may_be_f32_array(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn array_in_its_type_retypes_npy_and_geotiff_with_nodata_and_rounding() {
        let vals = [1.4f32, 2.6, f32::NAN, 10.2];
        let mask_plane = [255.0f32, 255.0, 0.0, 255.0];
        let hdr = cogzilla_kernel::encode_npy_header("<f4", &[2, 2, 2]);
        let mut npy = Vec::with_capacity(hdr.len() + (vals.len() + mask_plane.len()) * 4);
        npy.extend_from_slice(&hdr);
        for v in vals {
            npy.extend_from_slice(&v.to_le_bytes());
        }
        for m in mask_plane {
            npy.extend_from_slice(&m.to_le_bytes());
        }
        let npy_bytes = Bytes::from(npy);

        // kind = None returns original bytes unchanged
        assert_eq!(array_in_its_type(npy_bytes.clone(), None, true, GeoTiffWriteOptions::default()), npy_bytes);

        // Retype float32 NPY (data + mask) -> uint8 with rounding and mask preservation
        let retyped = array_in_its_type_rounded(
            npy_bytes.clone(),
            Some(SampleType::Uint8),
            true,
            Some(99.0),
            Some(f64::round),
            GeoTiffWriteOptions::default(),
        );
        assert!(retyped.starts_with(b"\x93NUMPY"));
        assert!(retyped.windows(4).any(|w| w == b"|u1'"));
        let tail = &retyped[retyped.len() - 8..];
        assert_eq!(&tail[..4], &[1u8, 3, 0, 10]);
        assert_eq!(&tail[4..], &[255u8, 255, 0, 255]);

        // Retype float32 GeoTIFF -> uint16
        let raw_f32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif_f32 = encode_geotiff_f32_with_options(
            2,
            2,
            &raw_f32,
            [0.0, 0.0, 1.0, 1.0],
            4326,
            false,
            GeoTiffWriteOptions::default(),
        );
        let tif_u16 = array_in_its_type(tif_f32, Some(SampleType::Uint16), false, GeoTiffWriteOptions::default());
        assert!(tif_u16.starts_with(b"II*\0"));
    }
}
