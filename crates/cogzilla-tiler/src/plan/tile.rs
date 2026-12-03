//! Tile request planning for a tile matrix set (TMS).

use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::TileCoord;
use cogzilla_raster::SampleType;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::encode::GEOTIFF_CONTENT_TYPE;
use crate::error::TilerError;
use crate::output::select::{OutputInputs, geotiff_render_format, parse_ext_format};
use crate::plan::RenderStyle;
use crate::plan::dims::resolve_resample;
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

/// Upgrade an unstyled 2-band or 4..=15-band default selection to
/// [`RenderStyle::MultiBand`] for raw/array and unstyled GeoTIFF outputs.
pub fn maybe_upgrade_multiband_default(
    bands: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    hints: MultibandDefaultHints,
    default_bands: u16,
) -> RenderStyle {
    if matches!(
        bands,
        RenderStyle::Complex { .. } | RenderStyle::ComplexCoherence { .. }
    ) {
        return bands;
    }
    if hints.bidx_empty
        && !hints.has_expr
        && !hints.has_algorithm
        && (default_bands == 2 || (4..=15).contains(&default_bands))
        && (matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
            || (ct == GEOTIFF_CONTENT_TYPE
                && !hints.has_rescale
                && !hints.colormap_explicit
                && !hints.has_custom_colormap
                && !hints.has_color_formula))
    {
        return RenderStyle::MultiBand {
            bands_1based: (1..=default_bands).collect(),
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
    /// Default band count of the source dataset.
    pub default_bands: u16,
}

/// Preserve multi-band selections (2 or 4..=15 bands) when running
/// band-preserving algorithms (`cast`, `ceil`, `floor`) into array/GeoTIFF outputs.
pub fn keep_algorithm_bands(
    bands: RenderStyle,
    fmt: OutputFormat,
    ct: &str,
    hints: &AlgorithmBandHints<'_>,
) -> RenderStyle {
    let array = fmt == OutputFormat::Npy || ct == GEOTIFF_CONTENT_TYPE;
    let asked = if hints.bidx.is_empty() {
        usize::from(hints.default_bands)
    } else {
        hints.bidx.len()
    };
    if matches!(hints.algorithm, Some("cast" | "ceil" | "floor"))
        && !hints.has_expr
        && array
        && !hints.is_shown
        && !hints.has_asset_exprs
        && (asked == 2 || (4..=15).contains(&asked))
    {
        let bands_1based = if hints.bidx.is_empty() {
            (1..=hints.default_bands).collect()
        } else {
            hints.bidx.to_vec()
        };
        return RenderStyle::MultiBand { bands_1based };
    }
    bands
}

/// Borrowed inputs for [`build_tile_request_for_tms`].
#[derive(Debug)]
pub struct TileInputs<'a> {
    pub style: StyleInputs<'a>,
    pub format_param: Option<&'a str>,
    pub webp_quality: Option<f32>,
    pub jpeg_quality: u8,
    pub pixel_selection: Selection,
    pub has_explicit_tile_size: bool,
    pub tile_size: u32,
    pub buffer: f32,
    pub reproject: ResampleMode,
    pub is_shown: bool,
    pub has_asset_exprs: bool,
    pub has_color_formula: bool,
    pub return_mask: bool,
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

#[allow(clippy::too_many_arguments)]
pub fn build_tile_request_for_tms<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    tile: TileCoord,
    scale_opt: Option<u32>,
    ext_opt: Option<&str>,
    q: &TileInputs<'_>,
    default_bands: u16,
    sample_type: SampleType,
    tms_id: &str,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    typed_arrays: bool,
) -> Result<(ResolvedTileRequest, &'static str), TilerError> {
    let (cols, rows, target_epsg, base_tile_size) =
        if let Some(tms_def) = cogzilla_tms::lookup_tms(tms_id) {
            let Some(m) = tms_def.matrix(tile.z) else {
                return Err(TilerError::NotFound(format!(
                    "zoom level z={} is not defined for tile matrix set '{}'",
                    tile.z, tms_id
                )));
            };
            (m.matrix_width, m.matrix_height, tms_def.epsg, m.tile_width)
        } else {
            if tile.z > 30 {
                return Err(TilerError::NotFound(format!(
                    "zoom level z={} exceeds maximum supported zoom (30)",
                    tile.z
                )));
            }
            let rows = 1u64 << (tile.z as u32);
            (rows, rows, 3857u16, 256u32)
        };
    if (tile.x as u64) >= cols || (tile.y as u64) >= rows {
        return Err(TilerError::NotFound(format!(
            "tile coordinate ({}, {}) out of range for {tms_id} z={} (expected x < {cols}, y < {rows})",
            tile.x, tile.y, tile.z
        )));
    }
    let eff_ext = ext_opt.or(q.format_param).unwrap_or("png");
    let (format, content_type) = parse_ext_format(eff_ext, q.webp_quality, q.jpeg_quality)?;
    let eff_default_bands = default_bands;
    let bq = &q.style;
    let style = build_render_style(bq, eff_default_bands, sample_type)?;
    let style = maybe_upgrade_multiband_default(
        style,
        format,
        content_type,
        MultibandDefaultHints {
            bidx_empty: bq.bidx.is_empty(),
            has_expr: bq.expr_raw.is_some(),
            has_algorithm: bq.algorithm.is_some(),
            has_rescale: bq.has_any_rescale,
            colormap_explicit: bq.colormap_explicit,
            has_custom_colormap: bq.has_custom_colormap,
            has_color_formula: q.has_color_formula,
        },
        eff_default_bands,
    );
    let style = if typed_arrays {
        keep_algorithm_bands(
            style,
            format,
            content_type,
            &AlgorithmBandHints {
                bidx: bq.bidx,
                algorithm: bq.algorithm,
                has_expr: bq.expr_raw.is_some(),
                is_shown: q.is_shown,
                has_asset_exprs: q.has_asset_exprs,
                default_bands: eff_default_bands,
            },
        )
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
        buffer: q.buffer,
        resample: bq.resample,
        reproject: q.reproject,
        return_mask: q.return_mask,
        has_embedded_palette: false,
    };
    let format = geotiff_render_format(
        format,
        content_type,
        &fmt_view,
        source_cog,
        &style,
        sample_type,
        false,
    );
    if !matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) {
        match style {
            RenderStyle::MultiBand { ref bands_1based }
                if !(q.pixel_selection.by_last_band()
                    && matches!(bands_1based.len(), 2 | 4)) =>
            {
                return Err(TilerError::BadRequest(
                    "multi-band bidx (2 or 4..=15 bands) is only supported for .tif, .npy, or .f32 output"
                        .into(),
                ));
            }
            RenderStyle::ExprMulti { ref progs }
                if !(q.pixel_selection.by_last_band() && matches!(progs.len(), 2 | 4)) =>
            {
                return Err(TilerError::BadRequest(format!(
                    "unsupported expression count {} for visual image output (expected 1 or 3; use .tif, .npy, or .f32)",
                    progs.len()
                )));
            }
            _ => {}
        }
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
            if q.has_explicit_tile_size {
                q.tile_size
            } else {
                base_tile_size
            }
        }
    };
    let buffered_dim = (tile_size as f32 + 2.0 * q.buffer).round() as u32;
    if buffered_dim > 4096 {
        return Err(TilerError::BadRequest(format!(
            "buffered tile size {buffered_dim} (tile_size={tile_size}, buffer={}) exceeds maximum (4096) for {tms_id}",
            q.buffer
        )));
    }
    Ok((
        ResolvedTileRequest {
            tile,
            tile_size,
            style,
            resample: resolve_resample(tiler, bq.resample, q.reproject, source_cog, target_epsg),
            format,
            unscale: bq.unscale,
        },
        content_type,
    ))
}

#[cfg(test)]
mod tests {
    use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat};

    use super::*;

    fn single_band() -> RenderStyle {
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
    }

    #[test]
    fn maybe_upgrade_multiband_default_covers_all_branches() {
        let base_hints = MultibandDefaultHints {
            bidx_empty: true,
            ..Default::default()
        };

        // 1. Npy and RawF32 upgrade 2-band and 4..=15-band defaults even when styled flags are set.
        for default_bands in [2u16, 4, 15] {
            for fmt in [OutputFormat::Npy, OutputFormat::RawF32] {
                let hints = MultibandDefaultHints {
                    has_rescale: true,
                    colormap_explicit: true,
                    has_custom_colormap: true,
                    has_color_formula: true,
                    ..base_hints
                };
                let got = maybe_upgrade_multiband_default(
                    single_band(),
                    fmt,
                    "application/octet-stream",
                    hints,
                    default_bands,
                );
                assert!(matches!(
                    got,
                    RenderStyle::MultiBand { ref bands_1based }
                        if bands_1based == &(1..=default_bands).collect::<Vec<_>>()
                ));
            }
        }

        // 2. Band counts outside {2} U 4..=15 (e.g. 1, 3, 16) do not upgrade.
        for default_bands in [1u16, 3, 16] {
            let got = maybe_upgrade_multiband_default(
                single_band(),
                OutputFormat::Npy,
                "application/x-npy",
                base_hints,
                default_bands,
            );
            assert!(matches!(got, RenderStyle::SingleBand { .. }));
        }

        // 3. GeoTIFF upgrades only when completely unstyled.
        let got = maybe_upgrade_multiband_default(
            single_band(),
            OutputFormat::Png,
            GEOTIFF_CONTENT_TYPE,
            base_hints,
            4,
        );
        assert!(matches!(
            got,
            RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
        ));

        for blocked in [
            MultibandDefaultHints { has_rescale: true, ..base_hints },
            MultibandDefaultHints { colormap_explicit: true, ..base_hints },
            MultibandDefaultHints { has_custom_colormap: true, ..base_hints },
            MultibandDefaultHints { has_color_formula: true, ..base_hints },
        ] {
            let got = maybe_upgrade_multiband_default(
                single_band(),
                OutputFormat::Png,
                GEOTIFF_CONTENT_TYPE,
                blocked,
                4,
            );
            assert!(matches!(got, RenderStyle::SingleBand { .. }));
        }

        // 4. Non-array visual PNG never upgrades.
        let got = maybe_upgrade_multiband_default(
            single_band(),
            OutputFormat::Png,
            "image/png",
            base_hints,
            4,
        );
        assert!(matches!(got, RenderStyle::SingleBand { .. }));

        // 5. Explicit bidx, expr, or algorithm disables upgrade.
        for blocked in [
            MultibandDefaultHints { bidx_empty: false, ..base_hints },
            MultibandDefaultHints { has_expr: true, ..base_hints },
            MultibandDefaultHints { has_algorithm: true, ..base_hints },
        ] {
            let got = maybe_upgrade_multiband_default(
                single_band(),
                OutputFormat::Npy,
                "application/x-npy",
                blocked,
                4,
            );
            assert!(matches!(got, RenderStyle::SingleBand { .. }));
        }

        // 6. Complex styles are returned untouched.
        let complex = RenderStyle::Complex {
            band_1based: 1,
            mode: ComplexMode::Amplitude,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let got = maybe_upgrade_multiband_default(
            complex,
            OutputFormat::Npy,
            "application/x-npy",
            base_hints,
            4,
        );
        assert!(matches!(got, RenderStyle::Complex { .. }));
    }

    #[test]
    fn keep_algorithm_bands_covers_all_branches() {
        let base = AlgorithmBandHints {
            bidx: &[],
            algorithm: Some("cast"),
            has_expr: false,
            is_shown: false,
            has_asset_exprs: false,
            default_bands: 4,
        };

        // 1. Default bands preserved for cast/ceil/floor into Npy or GeoTIFF.
        for alg in ["cast", "ceil", "floor"] {
            let hints = AlgorithmBandHints { algorithm: Some(alg), ..base };
            let got = keep_algorithm_bands(single_band(), OutputFormat::Npy, "application/x-npy", &hints);
            assert!(matches!(
                got,
                RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
            ));
            let got_tif = keep_algorithm_bands(single_band(), OutputFormat::Png, GEOTIFF_CONTENT_TYPE, &hints);
            assert!(matches!(
                got_tif,
                RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
            ));
        }

        // 2. Explicit bidx is preserved verbatim for 2 or 4..=15 bands.
        let explicit = AlgorithmBandHints { bidx: &[3, 1], default_bands: 3, ..base };
        let got = keep_algorithm_bands(single_band(), OutputFormat::Npy, "application/x-npy", &explicit);
        assert!(matches!(
            got,
            RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[3, 1]
        ));

        // 3. Disqualified by non-matching algorithm, expr, shown, asset_exprs, visual format, or band count.
        for blocked in [
            AlgorithmBandHints { algorithm: Some("hillshade"), ..base },
            AlgorithmBandHints { algorithm: None, ..base },
            AlgorithmBandHints { has_expr: true, ..base },
            AlgorithmBandHints { is_shown: true, ..base },
            AlgorithmBandHints { has_asset_exprs: true, ..base },
            AlgorithmBandHints { default_bands: 3, ..base },
            AlgorithmBandHints { bidx: &[1, 2, 3], ..base },
        ] {
            let got = keep_algorithm_bands(single_band(), OutputFormat::Npy, "application/x-npy", &blocked);
            assert!(matches!(got, RenderStyle::SingleBand { .. }));
        }

        let got_png = keep_algorithm_bands(single_band(), OutputFormat::Png, "image/png", &base);
        assert!(matches!(got_png, RenderStyle::SingleBand { .. }));
    }
}
