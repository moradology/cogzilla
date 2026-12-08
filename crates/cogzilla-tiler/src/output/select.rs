//! Array retyping, band-stack naming, and target-grid selection helpers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_raster::SampleType;
use crate::shims::GeoTiffWriteOptions;

use crate::algorithm_math::expression_parts;
use crate::array_type::astype;
use crate::plan::RenderStyle;

#[doc(hidden)]
pub use crate::encode::GEOTIFF_CONTENT_TYPE;

#[doc(hidden)]
pub use compat::{
    OutputInputs, ScientificJxlKind, StacAssetLike, default_band_count, geotiff_render_format,
    masked_f32_render_format, parse_ext_format, parse_ext_format_with_quality, reads_type,
    render_output_format, try_wrap_geotiff_fmt_with_nodata, u16_png_render_format,
    validate_lossless_jxl_sample_type, wants_f32_geotiff, wants_scientific_jxl, wants_u16_png,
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
/// On fallback, staged TIFFs keep their sample type and receive the requested encoding.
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
/// On fallback, staged TIFFs keep their sample type and receive the requested encoding.
pub fn array_in_its_type_rounded(
    data: Bytes,
    kind: Option<SampleType>,
    mask: bool,
    nodata_fill: Option<f64>,
    rounding: Option<fn(f64) -> f64>,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    #[cfg(feature = "writer")]
    let fallback = |data| cogzilla_tiff::geotiff::reencode_staged_geotiff_if_needed(data, tiff_options);
    #[cfg(not(feature = "writer"))]
    let fallback = |data| {
        let _ = tiff_options;
        data
    };
    let Some(kind) = kind else { return fallback(data) };
    let prepare = |v: f64| match rounding {
        Some(round) => astype(kind, round(v)),
        None => v,
    };
    let typed = if data.starts_with(b"II*\0") || data.starts_with(b"II+\0") {
        #[cfg(feature = "writer")]
        {
            cogzilla_tiff::geotiff::retype_f32_geotiff_with_options(
                &data,
                kind,
                mask,
                nodata_fill,
                prepare,
                tiff_options,
            )
        }
        #[cfg(not(feature = "writer"))]
        {
            None
        }
    } else {
        cogzilla_kernel::retype_f32_npy_with(&data, kind, mask, nodata_fill, prepare)
    };
    typed.unwrap_or_else(|| fallback(data))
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
                | OutputFormat::Avif { .. }
                | OutputFormat::Jxl { .. }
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

mod compat {
    use std::sync::Arc;

    use bytes::Bytes;
    use cogzilla_kernel::{OutputFormat, ResampleMode};
    use cogzilla_raster::SampleType;
    use crate::shims::GeoTiffWriteOptions;
    #[cfg(feature = "writer")]
    use cogzilla_tiff::geotiff::{
        encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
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
        parse_ext_format_with_quality(ext, webp_quality, jpeg_quality, None, false)
    }

    pub fn parse_ext_format_with_quality(
        ext: &str,
        webp_quality: Option<f32>,
        jpeg_quality: u8,
        jxl_quality: Option<f32>,
        quality_lossless: bool,
    ) -> Result<(OutputFormat, &'static str), TilerError> {
        let _ = jxl_quality;
        match ext {
            "png" | "pngraw" => Ok((OutputFormat::Png, "image/png")),
            "tif" | "tiff" => Ok((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)),
            "webp" => Ok((
                OutputFormat::Webp {
                    quality: if quality_lossless { None } else { webp_quality },
                },
                "image/webp",
            )),
            "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")),
            #[cfg(feature = "avif-encode")]
            "avif" => Ok((
                OutputFormat::Avif {
                    quality: cogzilla_kernel::avif::DEFAULT_AVIF_QUALITY,
                    speed: cogzilla_kernel::avif::DEFAULT_AVIF_SPEED,
                },
                "image/avif",
            )),
            #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
            "jxl" => {
                let eff_q = if quality_lossless { None } else { jxl_quality };
                Ok((
                    OutputFormat::Jxl {
                        quality: eff_q,
                        lossless: quality_lossless || eff_q.is_none(),
                    },
                    "image/jxl",
                ))
            }
            "f32" | "bin" | "raw" => Ok((OutputFormat::RawF32, "application/octet-stream")),
            "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
            "" => Err(TilerError::BadRequest(
                "format must not be empty (use png, webp, jpg, avif, jxl, f32, npy, or tif)".into(),
            )),
            other => Err(TilerError::BadRequest(format!(
                "unsupported format '.{other}' (use .png, .webp, .jpg, .avif, .jxl, or .f32)"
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

    #[cfg(feature = "stac")]
    impl<S: cogzilla_io::ByteStore> StacAssetLike for crate::stac::StacRasterAsset<S> {
        fn asset_band_count(&self) -> u16 {
            self.band_count()
        }
        fn asset_sample_type(&self) -> SampleType {
            self.sample_type()
        }
        fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
            match self {
                crate::stac::StacRasterAsset::Cog(cog) => cog.asset_scale_offset(band_0based),
                #[cfg(feature = "zarr")]
                crate::stac::StacRasterAsset::Zarr(z) => z.meta.scale_offset().unwrap_or((1.0, 0.0)),
                #[cfg(not(feature = "zarr"))]
                crate::stac::StacRasterAsset::_Phantom(_, never) => match *never {},
            }
        }
        fn asset_nodata_f64(&self) -> Option<f64> {
            match self {
                crate::stac::StacRasterAsset::Cog(cog) => cog.asset_nodata_f64(),
                #[cfg(feature = "zarr")]
                crate::stac::StacRasterAsset::Zarr(z) => z.meta.effective_nodata(),
                #[cfg(not(feature = "zarr"))]
                crate::stac::StacRasterAsset::_Phantom(_, never) => match *never {},
            }
        }
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
            self.as_cog().map(|c| c.as_ref())
        }
    }

    /// Use a lone asset's band count, one band per stacked asset, or one for an empty selection.
    pub fn default_band_count<A: StacAssetLike>(assets: &[A]) -> u16 {
        match assets {
            [] => 1,
            [asset] => asset.asset_band_count(),
            stack => stack.len() as u16,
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
        pub resample: ResampleMode,
        pub reproject: ResampleMode,
        pub return_mask: bool,
        pub has_embedded_palette: bool,
        pub accept_negotiated: bool,
    }

    /// Native lossless scientific sample representation for explicit unstyled `.jxl` requests.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ScientificJxlKind {
        Uint16,
        Float32,
    }

    /// Return `Some(ScientificJxlKind)` when an explicit (non-`Accept`-negotiated), unstyled,
    /// lossless `.jxl` request on non-`Uint8` data should emit bit-exact scientific Modular JXL
    /// (`Uint16` or `Float32`) instead of downscaling to visual 8-bit RGB/RGBA.
    pub fn wants_scientific_jxl(
        fmt: OutputFormat,
        ct: &str,
        q: &OutputInputs<'_>,
        source_cog: Option<&cogzilla_io::OpenedCog>,
        bands: &RenderStyle,
        sample_type: SampleType,
    ) -> Option<ScientificJxlKind> {
        if !cfg!(all(feature = "jxl-encode", not(target_arch = "wasm32"))) {
            return None;
        }
        if ct != "image/jxl"
            || q.accept_negotiated
            || q.has_rescale
            || q.colormap_explicit
            || q.has_custom_colormap
            || q.has_color_formula
            || q.is_shown
            || q.has_embedded_palette
            || !matches!(
                fmt,
                OutputFormat::Jxl { lossless: true, .. } | OutputFormat::RawF32 | OutputFormat::Npy
            )
            || source_cog.is_some_and(|c| {
                c.index.color_map.is_some() || miniswhite_visual_max(c).is_some()
            })
        {
            return None;
        }
        match bands {
            RenderStyle::Terrain { .. }
            | RenderStyle::LuptonRgb { .. }
            | RenderStyle::Vector { .. } => None,
            RenderStyle::Dem { algorithm, .. } => {
                let is_u8 = if let Some(name) = q.algorithm
                    && let Some(def) = crate::algorithms::lookup_algorithm(name)
                {
                    def.out_dtype.is_uint8()
                } else {
                    matches!(
                        algorithm,
                        cogzilla_kernel::DemAlgorithm::Hillshade { .. }
                            | cogzilla_kernel::DemAlgorithm::MultidirectionalHillshade { .. }
                            | cogzilla_kernel::DemAlgorithm::Contours { .. }
                    )
                };
                (!is_u8).then_some(ScientificJxlKind::Float32)
            }
            RenderStyle::SingleBand { .. }
            | RenderStyle::Rgb { .. }
            | RenderStyle::Pansharpen { .. }
            | RenderStyle::MultiBand { .. } => {
                if q.unscale {
                    Some(ScientificJxlKind::Float32)
                } else {
                    match sample_type {
                        SampleType::Uint8 => None,
                        SampleType::Bool
                        | SampleType::Uint1
                        | SampleType::Uint4
                        | SampleType::Uint12
                        | SampleType::Uint16 => Some(ScientificJxlKind::Uint16),
                        SampleType::Int8
                        | SampleType::Int16
                        | SampleType::Float16
                        | SampleType::Float32 => Some(ScientificJxlKind::Float32),
                        SampleType::Uint32
                        | SampleType::Int32
                        | SampleType::Uint64
                        | SampleType::Int64
                        | SampleType::Float64
                        | SampleType::CInt16
                        | SampleType::CInt32
                        | SampleType::CFloat32
                        | SampleType::CFloat64 => None,
                    }
                }
            }
            RenderStyle::ExprVm { .. }
            | RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::Speckle { .. }
            | RenderStyle::Complex { .. }
            | RenderStyle::ComplexCoherence { .. }
            | RenderStyle::Spectral { .. }
            | RenderStyle::SarRgb { .. } => Some(ScientificJxlKind::Float32),
        }
    }

    /// Reject explicit (`!q.accept_negotiated`), unstyled, lossless `.jxl` requests on wide raw
    /// `SampleType`s (`Uint32`, `Int32`, `Uint64`, `Int64`, `Float64`, raw complex) instead of
    /// silently narrowing them to `Float32` or 8-bit visual output.
    pub fn validate_lossless_jxl_sample_type(
        fmt: OutputFormat,
        ct: &str,
        q: &OutputInputs<'_>,
        source_cog: Option<&cogzilla_io::OpenedCog>,
        bands: &RenderStyle,
        sample_type: SampleType,
    ) -> Result<(), TilerError> {
        if !cfg!(all(feature = "jxl-encode", not(target_arch = "wasm32"))) {
            return Ok(());
        }
        if ct != "image/jxl"
            || q.accept_negotiated
            || q.unscale
            || q.has_rescale
            || q.colormap_explicit
            || q.has_custom_colormap
            || q.has_color_formula
            || q.is_shown
            || q.has_embedded_palette
            || !matches!(fmt, OutputFormat::Jxl { lossless: true, .. })
            || source_cog.is_some_and(|c| {
                c.index.color_map.is_some() || miniswhite_visual_max(c).is_some()
            })
        {
            return Ok(());
        }
        if matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Rgb { .. }
                | RenderStyle::Pansharpen { .. }
                | RenderStyle::MultiBand { .. }
        ) && matches!(
            sample_type,
            SampleType::Uint32
                | SampleType::Int32
                | SampleType::Uint64
                | SampleType::Int64
                | SampleType::Float64
                | SampleType::CInt16
                | SampleType::CInt32
                | SampleType::CFloat32
                | SampleType::CFloat64
        ) {
            return Err(TilerError::BadRequest(format!(
                "lossless scientific JPEG-XL (.jxl) cannot represent raw `{}` without precision loss; pass `rescale=`/`colormap_name=` or `quality=<1..99>` for visual 8-bit JXL, or use `.tif`/`.npy` for wide numeric output",
                sample_type.numpy_name()
            )));
        }
        Ok(())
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
            } else {
                masked_f32_render_format(source_cog, q.return_mask)
            }
        } else if let Some(jxl_kind) =
            wants_scientific_jxl(fmt, ct, q, source_cog, bands, sample_type)
        {
            match jxl_kind {
                ScientificJxlKind::Uint16 => OutputFormat::Npy,
                ScientificJxlKind::Float32 => masked_f32_render_format(source_cog, q.return_mask),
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

    pub use masked_f32_render_format as u16_png_render_format;

    /// Preserve continuous source alpha in an NPY mask plane when a mask is requested.
    pub fn masked_f32_render_format(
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
            masked_f32_render_format(source_cog, q.return_mask)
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
        let inferred_jxl_kind = (ct == "image/jxl").then_some(match fmt {
            OutputFormat::Npy => ScientificJxlKind::Uint16,
            _ => ScientificJxlKind::Float32,
        });
        try_wrap_geotiff_fmt_with_nodata(
            data,
            ct,
            fmt,
            inferred_jxl_kind,
            w,
            h,
            bbox,
            epsg,
            return_mask,
            nodata,
            tiff_options,
        )
        .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_wrap_geotiff_fmt_with_nodata(
        data: Bytes,
        ct: &'static str,
        fmt: OutputFormat,
        jxl_kind: Option<ScientificJxlKind>,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        return_mask: bool,
        nodata: Option<&str>,
        tiff_options: GeoTiffWriteOptions,
    ) -> Result<Bytes, TilerError> {
        let _ = jxl_kind;
        let out = if ct == GEOTIFF_CONTENT_TYPE {
            #[cfg(not(feature = "writer"))]
            {
                let _ = (data, fmt, w, h, bbox, epsg, return_mask, nodata, tiff_options);
                return Ok(Bytes::new());
            }
            #[cfg(feature = "writer")]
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
                    return Ok(tif);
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
                    return Ok(tif);
                }
                encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            } else if matches!(fmt, OutputFormat::RawF32) {
                encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            } else {
                encode_geotiff_rgba_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
            }
        } else if ct == "image/png" && matches!(fmt, OutputFormat::Npy) {
            if data.starts_with(b"\x89PNG") {
                return Ok(data);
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
                        return Ok(crate::encode::png_of_16_bits_with_alpha(
                            &vals[..n_bands * n_px],
                            n_bands,
                            nw,
                            nh,
                            alpha_plane,
                            return_mask,
                        ));
                    }
                }
            }
            // If a fallback path produced RawF32 instead of Npy, encode it directly rather than
            // silently returning a blank 16-bit PNG (skip when buffer starts with NPY magic so a
            // non-f32 NPY header is never misinterpreted as float32 pixels).
            if !data.starts_with(b"\x93NUMPY")
                && let Some(png) = png16_from_raw_f32(&data, w, h, return_mask)
            {
                return Ok(png);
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
            if let Some(png) = png16_from_raw_f32(&data, w, h, return_mask) {
                return Ok(png);
            }
            debug_assert!(
                false,
                "wrap_geotiff_fmt: unexpected RawF32 buffer length {} for {}x{} 16-bit PNG",
                data.len(),
                w,
                h
            );
            png_of_16_bits(&[], 1, w.max(1) as usize, h.max(1) as usize, return_mask)
        } else if ct == "image/jxl" && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
            #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
            {
                let kind = jxl_kind.ok_or_else(|| {
                    TilerError::Io(cogzilla_codec::CodecError::Jxl(
                        "missing explicit ScientificJxlKind for staged scientific JXL output"
                            .into(),
                    ).into())
                })?;
                return try_encode_scientific_jxl_from_staged(
                    &data,
                    fmt,
                    kind,
                    w,
                    h,
                    return_mask,
                    nodata,
                );
            }
            #[cfg(not(all(feature = "jxl-encode", not(target_arch = "wasm32"))))]
            {
                let _ = (data, fmt, w, h, return_mask, nodata);
                return Err(TilerError::NotImplemented(
                    "JPEG-XL encoding is not enabled in this build".into(),
                ));
            }
        } else {
            data
        };
        Ok(out)
    }

    #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
    fn try_encode_scientific_jxl_from_staged(
        data: &[u8],
        stage_fmt: OutputFormat,
        kind: ScientificJxlKind,
        w: u32,
        h: u32,
        return_mask: bool,
        nodata: Option<&str>,
    ) -> Result<Bytes, TilerError> {
        use cogzilla_codec::CodecError;
        use cogzilla_codec::jxl_encode::{
            JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_planes,
        };

        let jxl_err = |msg: String| TilerError::Io(CodecError::Jxl(msg).into());
        let map_codec = |e: CodecError| TilerError::Io(e.into());

        let n_px = (w as usize)
            .checked_mul(h as usize)
            .filter(|&n| n > 0)
            .ok_or_else(|| jxl_err(format!("invalid scientific JXL dimensions {w}x{h}")))?;
        let nodata_u16 = nodata
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map_or(0u16, |v| v.round().clamp(0.0, 65_535.0) as u16);

        match stage_fmt {
            OutputFormat::Npy => {
                // Strictly parse `.npy` — never guess raw `f32` or emit blank fallback data.
                let Some((shape, start)) = cogzilla_raster::f32_npy_shape(data) else {
                    return Err(jxl_err(
                        "malformed `<f4` NPY staging buffer for scientific JXL".into(),
                    ));
                };
                let [planes, nh, nw] = shape[..] else {
                    return Err(jxl_err(format!(
                        "unexpected NPY staging rank {} for scientific JXL (expected 3D CHW)",
                        shape.len()
                    )));
                };
                let row_bytes = planes
                    .checked_mul(n_px)
                    .and_then(|s| s.checked_mul(4))
                    .ok_or_else(|| {
                        jxl_err("scientific JXL NPY staging buffer size overflow".into())
                    })?;
                let Some(body) = data
                    .get(start..)
                    .filter(|b| nh == h as usize && nw == w as usize && planes >= 1 && b.len() == row_bytes)
                else {
                    return Err(jxl_err(format!(
                        "NPY staging shape {shape:?} / payload length mismatch for {w}x{h} scientific JXL"
                    )));
                };
                let mut vals: Vec<f32> = body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let has_alpha_plane = return_mask && planes >= 2;
                let n_bands = planes - usize::from(has_alpha_plane);
                if n_bands == 0 {
                    return Err(jxl_err(
                        "NPY staging buffer for scientific JXL has zero data bands".into(),
                    ));
                }
                match kind {
                    ScientificJxlKind::Uint16 => {
                        let alpha_src = has_alpha_plane.then(|| &vals[n_bands * n_px..]);
                        try_encode_u16_jxl_from_f32_vals(
                            &vals[..n_bands * n_px],
                            alpha_src,
                            n_bands,
                            w,
                            h,
                            return_mask,
                            nodata_u16,
                        )
                    }
                    ScientificJxlKind::Float32 => {
                        let mut opts = JxlEncodeOptions::lossless();
                        if has_alpha_plane {
                            let (data_vals, alpha_vals) = vals.split_at_mut(n_bands * n_px);
                            let mut any_non_opaque = false;
                            for (i, av) in alpha_vals.iter_mut().enumerate().take(n_px) {
                                let a = if !av.is_finite() || *av <= 0.0 {
                                    0.0f32
                                } else if *av >= 255.0 {
                                    1.0f32
                                } else {
                                    *av / 255.0f32
                                };
                                if a == 0.0 {
                                    for b in 0..n_bands {
                                        data_vals[b * n_px + i] = f32::NAN;
                                    }
                                }
                                if a < 1.0 {
                                    any_non_opaque = true;
                                }
                                *av = a;
                            }
                            let total_planes = if any_non_opaque {
                                opts.has_alpha = true;
                                n_bands + 1
                            } else {
                                n_bands
                            };
                            let refs: Vec<&[f32]> = (0..total_planes)
                                .map(|b| &vals[b * n_px..(b + 1) * n_px])
                                .collect();
                            encode_jxl_planes(
                                JxlPlanes::F32(&refs),
                                w,
                                h,
                                JxlBitDepth::Float32,
                                opts,
                            )
                                .map(Bytes::from)
                                .map_err(map_codec)
                        } else {
                            let refs: Vec<&[f32]> = (0..n_bands)
                                .map(|b| &vals[b * n_px..(b + 1) * n_px])
                                .collect();
                            encode_jxl_planes(
                                JxlPlanes::F32(&refs),
                                w,
                                h,
                                JxlBitDepth::Float32,
                                opts,
                            )
                                .map(Bytes::from)
                                .map_err(map_codec)
                        }
                    }
                }
            }
            OutputFormat::RawF32 => {
                // Strictly interpret `data` as raw little-endian `f32` CHW planes — NEVER sniff
                // `\x93NUMPY` magic, which collides with valid finite `f32` pixels (`0x4D55_4E93`, `0x3F00_5950`).
                let band_bytes = n_px.checked_mul(4).ok_or_else(|| {
                    jxl_err("scientific JXL RawF32 band size overflow".into())
                })?;
                if data.is_empty() || !data.len().is_multiple_of(band_bytes) {
                    return Err(jxl_err(format!(
                        "malformed RawF32 staging buffer length {} for {w}x{h} scientific JXL (expected non-zero multiple of {band_bytes})",
                        data.len()
                    )));
                }
                let n_bands = data.len() / band_bytes;
                let vals: Vec<f32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                match kind {
                    ScientificJxlKind::Float32 => {
                        let refs: Vec<&[f32]> = (0..n_bands)
                            .map(|b| &vals[b * n_px..(b + 1) * n_px])
                            .collect();
                        encode_jxl_planes(
                            JxlPlanes::F32(&refs),
                            w,
                            h,
                            JxlBitDepth::Float32,
                            JxlEncodeOptions::lossless(),
                        )
                            .map(Bytes::from)
                            .map_err(map_codec)
                    }
                    ScientificJxlKind::Uint16 => try_encode_u16_jxl_from_f32_vals(
                        &vals,
                        None,
                        n_bands,
                        w,
                        h,
                        return_mask,
                        nodata_u16,
                    ),
                }
            }
            other => Err(jxl_err(format!(
                "unexpected staging format {other:?} for scientific JXL"
            ))),
        }
    }

    #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
    fn try_encode_u16_jxl_from_f32_vals(
        vals: &[f32],
        alpha_plane: Option<&[f32]>,
        n_bands: usize,
        w: u32,
        h: u32,
        return_mask: bool,
        nodata_u16: u16,
    ) -> Result<Bytes, TilerError> {
        use cogzilla_codec::jxl_encode::{
            JxlBitDepth, JxlEncodeOptions, JxlPlanes, encode_jxl_planes,
        };

        let n_px = (w as usize) * (h as usize);
        let mut u16_planes: Vec<Vec<u16>> = (0..n_bands)
            .map(|_| Vec::with_capacity(n_px))
            .collect();
        let can_attach_alpha = return_mask;
        let mut alpha_u16 = if can_attach_alpha {
            Vec::with_capacity(n_px)
        } else {
            Vec::new()
        };
        let mut any_transparent = false;
        for i in 0..n_px {
            let mut any_valid = false;
            for b in 0..n_bands {
                let v = vals[b * n_px + i];
                if v.is_finite() {
                    any_valid = true;
                }
            }
            let a16 = if !any_valid {
                0u16
            } else if let Some(ap) = alpha_plane {
                let av = ap.get(i).copied().unwrap_or(0.0);
                if !av.is_finite() || av <= 0.0 {
                    0u16
                } else if av >= 255.0 {
                    u16::MAX
                } else {
                    (f64::from(av) * (f64::from(u16::MAX) / 255.0)).round() as u16
                }
            } else {
                u16::MAX
            };
            if a16 < u16::MAX {
                any_transparent = true;
            }
            if can_attach_alpha {
                alpha_u16.push(a16);
            }
            for (b, dst) in u16_planes.iter_mut().enumerate() {
                let v = vals[b * n_px + i];
                let sample = if !v.is_finite() || a16 == 0 {
                    nodata_u16
                } else {
                    v.round().clamp(0.0, 65_535.0) as u16
                };
                dst.push(sample);
            }
        }
        let mut opts = JxlEncodeOptions::lossless();
        if can_attach_alpha && any_transparent {
            u16_planes.push(alpha_u16);
            opts.has_alpha = true;
        }
        let refs: Vec<&[u16]> = u16_planes.iter().map(Vec::as_slice).collect();
        encode_jxl_planes(JxlPlanes::U16(&refs), w, h, JxlBitDepth::Uint16, opts)
            .map(Bytes::from)
            .map_err(|e| TilerError::Io(e.into()))
    }

    fn png16_from_raw_f32(data: &[u8], w: u32, h: u32, return_mask: bool) -> Option<Bytes> {
        let n_px = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)?;
        let row_bytes = n_px.checked_mul(4)?;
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
            return Some(png_of_16_bits(&vals, n_bands, w as usize, h as usize, return_mask));
        }
        None
    }
}

#[cfg(test)]
mod tests;
