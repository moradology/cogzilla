//! Tile request planning for a tile matrix set (TMS).

use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::TileCoord;
use cogzilla_raster::SampleType;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::encode::GEOTIFF_CONTENT_TYPE;
use crate::error::TilerError;
use crate::output::select::{
    DefaultBands, JxlStyling, OutputInputs, geotiff_render_format, is_unstyled,
    parse_ext_format_with_quality, wants_scientific_jxl,
};
use crate::plan::RenderStyle;
use crate::plan::dims::resolve_resample_for_tms;
use crate::style::resolve::{StyleInputs, build_render_style};

/// Query-level flags controlling whether [`maybe_upgrade_multiband_default`]
/// promotes an unstyled default selection to [`RenderStyle::MultiBand`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MultibandDefaultHints {
    /// Whether the request omitted explicit `bidx` band indices.
    pub bidx_empty: bool,
    /// Whether an `expression` parameter was supplied.
    pub has_expr: bool,
    /// Whether an `algorithm` parameter was supplied.
    pub has_algorithm: bool,
    /// Whether any `rescale` range was supplied.
    pub has_rescale: bool,
    /// Whether a named colormap was explicitly requested.
    pub colormap_explicit: bool,
    /// Whether a custom JSON colormap was supplied.
    pub has_custom_colormap: bool,
    /// Whether a `color_formula` was supplied.
    pub has_color_formula: bool,
}

/// Upgrade an unstyled 2-band or 4+-band default selection to
/// [`RenderStyle::MultiBand`] for raw/array and unstyled GeoTIFF outputs.
pub fn maybe_upgrade_multiband_default(
    bands: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    hints: MultibandDefaultHints,
    default_bands: impl Into<DefaultBands>,
) -> RenderStyle {
    let default_bands = default_bands.into();
    if matches!(
        bands,
        RenderStyle::Complex { .. } | RenderStyle::ComplexCoherence { .. }
    ) {
        return bands;
    }
    if hints.bidx_empty
        && !hints.has_expr
        && !hints.has_algorithm
        && matches!(default_bands.count(), 2 | 4..)
        && (matches!(
            fmt,
            OutputFormat::Npy | OutputFormat::NpyF64 | OutputFormat::RawF32 | OutputFormat::RawF64
        ) || (ct == GEOTIFF_CONTENT_TYPE
            && !hints.has_rescale
            && !hints.colormap_explicit
            && !hints.has_custom_colormap
            && !hints.has_color_formula))
    {
        return RenderStyle::MultiBand {
            bands_1based: default_bands.iter().collect(),
        };
    }
    bands
}

/// Query-level flags controlling whether [`keep_algorithm_bands`] preserves
/// multi-band selections for band-preserving algorithms (`cast`, `ceil`, `floor`).
#[derive(Debug, Clone, Copy)]
pub struct AlgorithmBandHints<'a> {
    /// Explicitly requested 1-based band indices (empty for default bands).
    pub bidx: &'a [u16],
    /// Requested algorithm name, if any.
    pub algorithm: Option<&'a str>,
    /// Whether an `expression` parameter was supplied.
    pub has_expr: bool,
    /// Whether the output is styled for visual display (`shown`).
    pub is_shown: bool,
    /// Whether per-asset expressions were supplied.
    pub has_asset_exprs: bool,
    /// Data bands of the source dataset.
    pub default_bands: DefaultBands,
}

/// Preserve multi-band selections (2 or 4+ bands) when running
/// band-preserving algorithms (`cast`, `ceil`, `floor`) into array/GeoTIFF outputs.
pub fn keep_algorithm_bands(
    bands: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    hints: &AlgorithmBandHints<'_>,
) -> RenderStyle {
    let array =
        matches!(fmt, OutputFormat::Npy | OutputFormat::NpyF64) || ct == GEOTIFF_CONTENT_TYPE;
    let asked = if hints.bidx.is_empty() {
        usize::from(hints.default_bands.count())
    } else {
        hints.bidx.len()
    };
    if matches!(hints.algorithm, Some("cast" | "ceil" | "floor"))
        && !hints.has_expr
        && array
        && !hints.is_shown
        && !hints.has_asset_exprs
        && (asked == 2 || asked >= 4)
    {
        let bands_1based = if hints.bidx.is_empty() {
            hints.default_bands.iter().collect()
        } else {
            hints.bidx.to_vec()
        };
        return RenderStyle::MultiBand { bands_1based };
    }
    bands
}

/// Enforce the same limit for implicit stacks as for explicit selections.
/// Scientific JPEG-XL defaults have a separate channel budget.
pub fn validate_numeric_stack(style: &RenderStyle) -> Result<(), TilerError> {
    if let RenderStyle::MultiBand { bands_1based } = style
        && bands_1based.len() > crate::MAX_BIDX_BANDS
    {
        return Err(TilerError::BadRequest(format!(
            "requested {} bands, maximum is {}. Select fewer bands with bidx",
            bands_1based.len(),
            crate::MAX_BIDX_BANDS
        )));
    }
    Ok(())
}

/// Upgrade unstyled scientific `.jxl` requests ([`cogzilla_kernel::JxlIntent::Scientific`]) with
/// no `bidx` to [`RenderStyle::MultiBand`] across `2` or `4..` bands (including `16+` band
/// hyperspectral/multispectral COGs, up to JPEG-XL's 259-channel limit).
#[allow(clippy::too_many_arguments)]
pub fn upgrade_scientific_jxl_multiband_default(
    bands: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    hints: MultibandDefaultHints,
    alg_hints: &AlgorithmBandHints<'_>,
    sample_type: SampleType,
    return_mask: bool,
) -> Result<RenderStyle, TilerError> {
    if matches!(
        bands,
        RenderStyle::Complex { .. } | RenderStyle::ComplexCoherence { .. }
    ) {
        return Ok(bands);
    }
    let styling = JxlStyling {
        has_rescale: hints.has_rescale,
        has_colormap: hints.colormap_explicit || hints.has_custom_colormap,
        has_color_formula: hints.has_color_formula,
        ..JxlStyling::default()
    };
    let eligible = is_unstyled(fmt, ct, styling)
        && !matches!(sample_type, SampleType::Uint8)
        && hints.bidx_empty
        && !hints.has_expr;
    if !eligible {
        return Ok(bands);
    }
    let allow_alg = !hints.has_algorithm
        || (matches!(alg_hints.algorithm, Some("cast" | "ceil" | "floor"))
            && !alg_hints.is_shown
            && !alg_hints.has_asset_exprs);
    let default_bands = alg_hints.default_bands;
    let count = default_bands.count();
    if allow_alg && matches!(count, 2 | 4..) {
        if usize::from(count) + usize::from(return_mask) > 259 {
            return Err(TilerError::BadRequest(format!(
                "band count {count} (with mask={return_mask}) exceeds JPEG-XL 259-channel limit"
            )));
        }
        return Ok(RenderStyle::MultiBand {
            bands_1based: default_bands.iter().collect(),
        });
    }
    Ok(bands)
}

/// Borrowed inputs for [`build_tile_request_for_tms`].
#[derive(Debug)]
pub struct TileInputs<'a> {
    pub style: StyleInputs<'a>,
    pub format_param: Option<&'a str>,
    pub webp_quality: Option<f32>,
    pub jpeg_quality: u8,
    pub jxl_quality: Option<f32>,
    pub quality_lossless: bool,
    pub accept_negotiated: bool,
    pub pixel_selection: Selection,
    pub has_explicit_tile_size: bool,
    pub tile_size: u32,
    pub buffer: f32,
    pub reproject: ResampleMode,
    pub is_shown: bool,
    pub has_asset_exprs: bool,
    pub has_color_formula: bool,
    pub return_mask: bool,
    /// `colormap_2d=`: the only way two channels may become a visual image.
    pub colormap_2d: Option<cogzilla_kernel::Colormap2dName>,
    /// The route renders vector-field algorithms (`divergence`, `wind_png`, ...) itself.
    pub vector_field: bool,
}

/// Resolved tile coordinate, dimensions, and [`RenderStyle`] produced by [`build_tile_request_for_tms`].
#[derive(Debug, Clone)]
pub struct ResolvedTileRequest {
    pub tile: TileCoord,
    pub tile_size: u32,
    pub style: RenderStyle,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Resolve final tile pixel side from `base_tile_size`, optional `@scale` (`1..=4`),
/// optional explicit `tile_size`, and `max_tile_size` bound.
pub fn resolve_scaled_tile_size(
    base_tile_size: u32,
    scale_opt: Option<u32>,
    explicit_tile_size: Option<u32>,
    max_tile_size: u32,
    tms_id: &str,
) -> Result<u32, TilerError> {
    let tile_size = match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > max_tile_size {
                return Err(TilerError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum ({max_tile_size}) for {tms_id}"
                )));
            }
            sz
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "invalid tile scale @{other}x (expected 1..=4)"
            )));
        }
        None => explicit_tile_size.unwrap_or(base_tile_size),
    };
    if tile_size == 0 || tile_size > max_tile_size {
        return Err(TilerError::BadRequest(format!(
            "tile_size {tile_size} out of allowed range 1..={max_tile_size}"
        )));
    }
    Ok(tile_size)
}

/// Source-independent tile-grid, scale, and buffered-dimension validation for a TMS tile (#3355).
///
/// Returns `(target_epsg, resolved_tile_size)` so callers can reject impossible XYZ coordinates,
/// out-of-range scales, or oversized buffered dimensions before opening datasets or computing
/// automatic stretches.
pub fn validate_tile_grid_for_tms(
    tms_id: &str,
    tile: TileCoord,
    scale_opt: Option<u32>,
    has_explicit_tile_size: bool,
    explicit_tile_size: u32,
    buffer: f32,
) -> Result<(u16, u32), TilerError> {
    let (cols, rows, target_epsg, base_tile_size) =
        if let Some(tms_def) = cogzilla_tms::lookup_tms(tms_id) {
            let Some(m) = tms_def.matrix(tile.z) else {
                return Err(TilerError::OutOfBounds(format!(
                    "zoom level z={} is not defined for tile matrix set '{}'",
                    tile.z, tms_id
                )));
            };
            // GeoKey-width code for resample resolution; non-16-bit codes never match a GeoKey.
            (
                m.matrix_width,
                m.matrix_height,
                u16::try_from(tms_def.epsg).unwrap_or(0),
                m.tile_width,
            )
        } else {
            if tile.z > 30 {
                return Err(TilerError::OutOfBounds(format!(
                    "zoom level z={} exceeds maximum supported zoom (30)",
                    tile.z
                )));
            }
            let rows = 1u64 << (tile.z as u32);
            (rows, rows, 3857u16, 256u32)
        };
    if (tile.x as u64) >= cols || (tile.y as u64) >= rows {
        return Err(TilerError::OutOfBounds(format!(
            "tile coordinate ({}, {}) out of range for {tms_id} z={} (expected x < {cols}, y < {rows})",
            tile.x, tile.y, tile.z
        )));
    }
    let tile_size = match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > 4096 {
                return Err(TilerError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum (4096) for {tms_id}"
                )));
            }
            sz
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "invalid tile scale @{other}x (expected 1..=4)"
            )));
        }
        None => {
            if has_explicit_tile_size {
                explicit_tile_size
            } else {
                base_tile_size
            }
        }
    };
    let buffered_dim = (tile_size as f32 + 2.0 * buffer).round() as u32;
    if buffered_dim > 4096 {
        return Err(TilerError::BadRequest(format!(
            "buffered tile size {buffered_dim} (tile_size={tile_size}, buffer={buffer}) exceeds maximum (4096) for {tms_id}"
        )));
    }
    Ok((target_epsg, tile_size))
}

#[allow(clippy::too_many_arguments)]
pub fn build_tile_request_for_tms<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    q: &TileInputs<'_>,
    default_bands: impl Into<DefaultBands>,
    sample_type: SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str), TilerError> {
    let (_, tile_size) = validate_tile_grid_for_tms(
        tms_id,
        tile,
        scale_opt,
        q.has_explicit_tile_size,
        q.tile_size,
        q.buffer,
    )?;
    let eff_ext = ext_opt.or(q.format_param).unwrap_or("png");
    let (mut format, content_type) = parse_ext_format_with_quality(
        eff_ext,
        q.webp_quality,
        q.jpeg_quality,
        q.jxl_quality,
        q.quality_lossless,
    )?;
    if q.accept_negotiated {
        format = format.visual_jxl();
    }
    let default_bands = default_bands.into();
    let bq = &q.style;
    let changes_layout = q.pixel_selection.by_last_band() || q.pixel_selection == Selection::Count;
    let style = if q.colormap_2d.is_some() {
        build_bivariate_style(bq, default_bands, sample_type)?
    } else if changes_layout {
        crate::style::resolve::build_selection_read_style(
            bq,
            default_bands,
            sample_type,
            q.pixel_selection,
        )?
    } else {
        build_render_style(bq, default_bands, sample_type)?
    };
    let mb_hints = MultibandDefaultHints {
        bidx_empty: bq.bidx.is_empty(),
        has_expr: bq.expr_raw.is_some(),
        has_algorithm: bq.algorithm.is_some(),
        has_rescale: bq.has_any_rescale,
        colormap_explicit: bq.colormap_explicit,
        has_custom_colormap: bq.has_custom_colormap,
        has_color_formula: q.has_color_formula,
    };
    let alg_hints = AlgorithmBandHints {
        bidx: bq.bidx,
        algorithm: bq.algorithm,
        has_expr: bq.expr_raw.is_some(),
        is_shown: q.is_shown,
        has_asset_exprs: q.has_asset_exprs,
        default_bands,
    };
    let style =
        maybe_upgrade_multiband_default(style, format, content_type, mb_hints, default_bands);
    let style = if typed_arrays && !changes_layout {
        keep_algorithm_bands(style, format, content_type, &alg_hints)
    } else {
        style
    };
    validate_numeric_stack(&style)?;
    let style = if !changes_layout {
        upgrade_scientific_jxl_multiband_default(
            style,
            format,
            content_type,
            mb_hints,
            &alg_hints,
            sample_type,
            q.return_mask,
        )?
    } else {
        style
    };
    let fmt_view = OutputInputs {
        unscale: bq.unscale,
        has_rescale: bq.has_any_rescale,
        colormap_explicit: bq.colormap_explicit,
        has_custom_colormap: bq.has_custom_colormap,
        has_color_formula: q.has_color_formula,
        is_shown: q.is_shown,
        algorithm: bq.algorithm,
        has_expr_raw: bq.expr_raw.is_some(),
        resample: bq.resample,
        reproject: q.reproject,
        return_mask: q.return_mask,
        has_embedded_palette: false,
    };
    wants_scientific_jxl(
        format,
        content_type,
        &fmt_view,
        source_cog,
        &style,
        sample_type,
    )?;
    let format = geotiff_render_format(
        format,
        content_type,
        &fmt_view,
        source_cog,
        &style,
        sample_type,
        false,
    );
    if q.colormap_2d.is_some() {
        validate_bivariate_output(format, content_type)?;
    }
    let numeric = matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    );
    let vector_field = bq
        .algorithm
        .and_then(crate::algorithms::vector_field_algorithm)
        .is_some();
    if vector_field && !q.vector_field {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{}' is only supported on /cog, /stac, and /zarr tiles and /zarr/bbox",
            bq.algorithm.unwrap_or_default()
        )));
    }
    if !changes_layout && !numeric && q.colormap_2d.is_none() && !vector_field {
        reject_multiband_visual(&style)?;
    }
    Ok((
        ResolvedTileRequest {
            tile,
            tile_size,
            style,
            resample: resolve_resample_for_tms(tiler, bq.resample, q.reproject, source_cog, tms_id),
            format,
            unscale: bq.unscale,
        },
        content_type,
    ))
}

/// Reject styles whose band count no visual image format can hold.
pub(crate) fn reject_multiband_visual(style: &RenderStyle) -> Result<(), TilerError> {
    match style {
        RenderStyle::MultiBand { .. } => Err(TilerError::BadRequest(
            "multi-band bidx (2 or 4+ bands) is only supported for .tif, .npy, or .f32 output"
                .into(),
        )),
        RenderStyle::ExprMulti { progs } => Err(TilerError::BadRequest(format!(
            "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
            progs.len()
        ))),
        _ => Ok(()),
    }
}

/// Check the resolved format because scientific JXL stages numeric samples.
pub fn validate_bivariate_output(
    format: OutputFormat,
    content_type: &str,
) -> Result<(), TilerError> {
    if content_type == GEOTIFF_CONTENT_TYPE
        || matches!(
            format,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
        )
    {
        return Err(TilerError::BadRequest(
            "colormap_2d requires .png, .webp, or .jpg output".into(),
        ));
    }
    Ok(())
}

/// The two-channel style a `colormap_2d` request reads: two `bidx` bands, two `;`-separated
/// expressions, or both bands of a 2-band source when neither is given.
pub fn build_bivariate_style(
    inputs: &StyleInputs<'_>,
    default_bands: DefaultBands,
    sample_type: SampleType,
) -> Result<RenderStyle, TilerError> {
    if let Ok(ranges) = &inputs.rescale_vals
        && ranges.len() > 2
    {
        return Err(TilerError::BadRequest(format!(
            "colormap_2d takes 1 or 2 rescale ranges, got {}",
            ranges.len()
        )));
    }
    // Resolve the default before validating ranges, exactly as for bidx=1&bidx=2.
    let mut inputs = inputs.clone();
    let pair = default_bands
        .first::<2>()
        .filter(|_| default_bands.count() == 2);
    if let Some(pair) = &pair
        && inputs.bidx.is_empty()
        && inputs.expr_raw.is_none()
    {
        inputs.bidx = pair;
    }
    let style = build_render_style(&inputs, default_bands, sample_type)?;
    match style {
        RenderStyle::MultiBand { ref bands_1based } if bands_1based.len() == 2 => Ok(style),
        RenderStyle::ExprMulti { ref progs } if progs.len() == 2 => Ok(style),
        _ => Err(TilerError::BadRequest(
            "colormap_2d requires exactly 2 channels (bidx=a&bidx=b or expression=a;b)".into(),
        )),
    }
}

#[cfg(test)]
mod tests;
