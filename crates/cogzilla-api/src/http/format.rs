//! Thin HTTP adapter over [`cogzilla_tiler::output::select`].

use crate::http::array_type;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::has_embedded_palette;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::output::select as core_format;

pub(super) use core_format::target_grid_cog;
pub(super) use core_format::{
    GEOTIFF_CONTENT_TYPE, ScientificJxlKind, StacAssetLike, data_band_count, default_band_count,
    try_wrap_geotiff_fmt, try_wrap_geotiff_fmt_with_nodata, widest_sample_type,
};

fn output_inputs<'a>(
    pq: &'a ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
) -> core_format::OutputInputs<'a> {
    core_format::OutputInputs {
        unscale: pq.unscale,
        has_rescale: !pq.rescale.is_empty(),
        colormap_explicit: pq.colormap_explicit,
        has_custom_colormap: pq.custom_colormap_json.is_some(),
        has_color_formula: pq.color_formula.is_some(),
        is_shown: array_type::shown(pq),
        algorithm: pq.algorithm.as_deref(),
        has_expr_raw: pq.expr_raw.is_some(),
        resample: pq.resample,
        reproject: pq.reproject,
        return_mask: pq.return_mask,
        has_embedded_palette: source_cog.is_some_and(|c| has_embedded_palette(pq, c, bands)),
    }
}

#[cfg(test)]
pub(super) fn wants_f32_geotiff(
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> bool {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_f32_geotiff(ct, &view, source_cog, bands, sample_type)
}

pub(super) fn geotiff_render_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    let view = output_inputs(pq, source_cog, bands);
    core_format::geotiff_render_format(fmt, ct, &view, source_cog, bands, sample_type, allow_f64)
}

pub(super) fn wants_u16_png(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> bool {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_u16_png(fmt, ct, &view, bands, sample_type)
}

pub(super) fn render_output_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    let view = output_inputs(pq, source_cog, bands);
    core_format::render_output_format(fmt, ct, &view, source_cog, bands, sample_type, allow_f64)
}

pub(super) fn wants_scientific_jxl(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
    sample_type: cogzilla_tiler::SampleType,
) -> Result<Option<ScientificJxlKind>, cogzilla_tiler::TilerError> {
    let view = output_inputs(pq, source_cog, bands);
    core_format::wants_scientific_jxl(fmt, ct, &view, source_cog, bands, sample_type)
}

/// What the request asked for, decided once from the path extension, `?format=`, and `Accept`
/// negotiation. `fmt`/`ct` are the parsed request format (`parse_pq_ext_format`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum FormatRequest {
    /// A path extension or a client-supplied `?format=`.
    Explicit { fmt: OutputFormat, ct: &'static str },
    /// `Accept` negotiation picked the format (always a visual image).
    Negotiated { fmt: OutputFormat, ct: &'static str },
    /// No extension, no `?format=`, nothing negotiated: the encoder picks JPEG or PNG.
    Auto,
}

/// Source facts [`FormatRequest::resolve`] needs to pick the rendered format.
pub(super) struct FormatSource<'a> {
    pub(super) pq: &'a ParsedQuery,
    pub(super) source_cog: Option<&'a cogzilla_tiler::OpenedCog>,
    pub(super) style: &'a RenderStyle,
    pub(super) sample_type: cogzilla_tiler::SampleType,
    /// Whether GeoTIFF/NPY staging may widen to `f64`.
    pub(super) allow_f64: bool,
    /// Whether the response is retyped after rendering (typed-array GeoTIFF).
    pub(super) will_retype: bool,
}

/// The output a route renders, resolved against the source before rendering.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum RenderFormat {
    /// Render `RawRgba`; the encoder chooses JPEG or PNG.
    Auto,
    /// Lossless data output: GeoTIFF, `.npy`/raw arrays, or scientific `.jxl`.
    Scientific {
        render_fmt: OutputFormat,
        jxl_kind: Option<ScientificJxlKind>,
        geotiff_opts: cogzilla_tiler::geotiff::GeoTiffWriteOptions,
        ct: &'static str,
    },
    /// Visual image output (including 16-bit PNG).
    Image {
        render_fmt: OutputFormat,
        ct: &'static str,
    },
}

impl FormatRequest {
    /// Whether a request with this path extension is extensionless auto-format.
    pub(super) fn is_auto_request(ext: Option<&str>, pq: &ParsedQuery) -> bool {
        ext.is_none() && pq.format_param.is_none()
    }

    pub(super) fn from_request(
        ext: Option<&str>,
        pq: &ParsedQuery,
        (fmt, ct): (OutputFormat, &'static str),
    ) -> Self {
        if Self::is_auto_request(ext, pq) {
            Self::Auto
        } else if ext.is_none() && pq.negotiation.is_chosen() {
            Self::Negotiated { fmt, ct }
        } else {
            Self::Explicit { fmt, ct }
        }
    }

    pub(super) fn resolve(
        self,
        src: &FormatSource<'_>,
    ) -> Result<RenderFormat, cogzilla_tiler::TilerError> {
        let (Self::Explicit { fmt, ct } | Self::Negotiated { fmt, ct }) = self else {
            return Ok(RenderFormat::Auto);
        };
        let FormatSource {
            pq,
            source_cog,
            style,
            sample_type,
            allow_f64,
            will_retype,
        } = *src;
        // Staging is idempotent: a parsed `.tif`/`.jxl`/`.npy` and one already staged by
        // `build_tile_request_for_tms` (`RawF32`/`Npy`) resolve to the same render format.
        let staged = geotiff_render_format(fmt, ct, pq, source_cog, style, sample_type, allow_f64);
        let jxl_kind = wants_scientific_jxl(staged, ct, pq, source_cog, style, sample_type)?;
        let scientific = ct == GEOTIFF_CONTENT_TYPE
            || jxl_kind.is_some()
            || matches!(
                staged,
                OutputFormat::RawF32
                    | OutputFormat::RawF64
                    | OutputFormat::Npy
                    | OutputFormat::NpyF64
            );
        Ok(if scientific {
            RenderFormat::Scientific {
                render_fmt: staged,
                jxl_kind,
                geotiff_opts: crate::http::array_resolve::geotiff_stage_options(
                    pq,
                    staged,
                    ct,
                    will_retype,
                ),
                ct,
            }
        } else if wants_u16_png(staged, ct, pq, source_cog, style, sample_type) {
            RenderFormat::Image {
                render_fmt: core_format::u16_png_render_format(source_cog, pq.return_mask),
                ct,
            }
        } else {
            RenderFormat::Image {
                render_fmt: staged,
                ct,
            }
        })
    }
}

impl RenderFormat {
    pub(super) fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// The format the renderer produces.
    pub(super) fn render_fmt(&self) -> OutputFormat {
        match self {
            Self::Auto => OutputFormat::RawRgba,
            Self::Scientific { render_fmt, .. } | Self::Image { render_fmt, .. } => *render_fmt,
        }
    }

    /// Encode rendered bytes into an [`cogzilla_tiler::output::finalize::ArrayProduct`] and
    /// HTTP content type so downstream array typing never sniffs output bytes (#3402).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_product(
        &self,
        data: bytes::Bytes,
        out_w: u32,
        out_h: u32,
        bbox: [f64; 4],
        epsg: u16,
        jpeg_quality: u8,
        return_mask: bool,
        nodata: Option<&str>,
    ) -> Result<
        (cogzilla_tiler::output::finalize::ArrayProduct, &'static str),
        cogzilla_tiler::TilerError,
    > {
        use cogzilla_tiler::output::finalize::try_finalize_array_product_with_nodata as finalize;
        match self {
            Self::Auto => finalize(
                data,
                "image/png",
                OutputFormat::RawRgba,
                None,
                true,
                out_w,
                out_h,
                bbox,
                epsg,
                jpeg_quality,
                return_mask,
                nodata,
                Default::default(),
            ),
            Self::Scientific {
                render_fmt,
                jxl_kind,
                geotiff_opts,
                ct,
            } => finalize(
                data,
                ct,
                *render_fmt,
                *jxl_kind,
                false,
                out_w,
                out_h,
                bbox,
                epsg,
                jpeg_quality,
                return_mask,
                nodata,
                *geotiff_opts,
            ),
            Self::Image { render_fmt, ct } => finalize(
                data,
                ct,
                *render_fmt,
                None,
                false,
                out_w,
                out_h,
                bbox,
                epsg,
                jpeg_quality,
                return_mask,
                nodata,
                Default::default(),
            ),
        }
    }
}
