//! General-dimension (arbitrary tile size / buffered / custom colormap / color formula)
//! CPU rendering for decoded PMTiles terrain and raster tiles.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, DemPlaneGrid, OutputFormat, ResampleMode,
    ScalarColorizer, apply_continuous_alpha_to_rgba, encode_terrain_plane_rgba,
    eval_dem_scalar_plane, eval_shaded_relief_plane_rgba, sample_general,
    wrap_raw_f32_as_npy_with_mask,
};

use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::plan::RenderStyle;

/// Pure rendering options for general-dimension PMTiles tile rendering.
#[derive(Clone, Copy, Debug)]
pub struct PmTilesGeneralOpts {
    pub resample: ResampleMode,
    pub nodata: Option<f64>,
    pub return_mask: bool,
}

impl Default for PmTilesGeneralOpts {
    fn default() -> Self {
        Self {
            resample: ResampleMode::Bilinear,
            nodata: None,
            return_mask: true,
        }
    }
}

/// Tile-grid geometry for general-sized PMTiles rendering.
#[derive(Debug, Clone, Copy)]
pub struct PmTilesGeneralLayout {
    /// Source tile edge size in pixels.
    pub tile_px: u32,
    /// Unbuffered output tile edge size in pixels.
    pub tile_size: u32,
    /// Final buffered output edge size in pixels.
    pub out_dim: u32,
    /// Border buffer in output pixels.
    pub buffer: f32,
    /// Center-tile X offset in the assembled grid (pixels).
    pub ox: u32,
    /// Center-tile Y offset in the assembled grid (pixels).
    pub oy: u32,
}

/// Output styling and encoding options for general-sized PMTiles rendering.
#[derive(Debug, Clone, Copy)]
pub struct PmTilesGeneralOutput<'a> {
    /// General resampling/nodata/mask options.
    pub opts: PmTilesGeneralOpts,
    /// Encoded output format.
    pub format: OutputFormat,
    /// Optional color formula applied to RGBA output.
    pub color_formula: Option<&'a ColorFormula>,
    /// Optional custom discrete/continuous colormap.
    pub custom_cmap: Option<&'a CustomColormapLookup>,
}

/// Assembled decoded raster tile grid for [`render_pmtiles_general_raster`].
#[derive(Debug, Clone, Copy)]
pub struct PmTilesRasterGrid<'a> {
    /// Decoded source tiles in row-major grid order.
    pub grid_tiles: &'a [Option<Arc<DecodedTile>>],
    /// Assembled grid width in tiles.
    pub grid_w: u32,
    /// Assembled grid height in tiles.
    pub grid_h: u32,
    /// Number of channels per decoded tile.
    pub n_channels: usize,
    /// Optional alpha band source.
    pub alpha_src: Option<&'a cogzilla_kernel::BandSource<'a>>,
    /// Whether the alpha channel has intermediate (non-binary) values.
    pub continuous_alpha: bool,
}

fn sample_general_plane(
    src: &cogzilla_kernel::BandSource<'_>,
    layout: PmTilesGeneralLayout,
    resample: ResampleMode,
    halo: usize,
) -> Vec<f32> {
    let w = layout.out_dim as usize;
    let step = (layout.tile_px as f64) / (layout.tile_size.max(1) as f64);
    let buf = layout.buffer as f64;
    let ox_f = layout.ox as f64 - f64::from(src.origin().col);
    let oy_f = layout.oy as f64 - f64::from(src.origin().row);
    let pad = w + 2 * halo;
    let halo_i = halo as isize;
    let mut out = vec![f32::NAN; pad * pad];
    for py in 0..pad {
        let v = (oy_f + ((py as isize - halo_i) as f64 - buf + 0.5) * step - 0.5) as f32;
        for px in 0..pad {
            let u = (ox_f + ((px as isize - halo_i) as f64 - buf + 0.5) * step - 0.5) as f32;
            out[py * pad + px] = sample_general(src, u, v, resample);
        }
    }
    out
}

fn encode_f32_planes_raw_or_npy(
    planes: &[&[f32]],
    out_dim: u32,
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    let total_floats: usize = planes.iter().map(|p| p.len()).sum();
    let mut raw = Vec::with_capacity(total_floats * 4);
    for plane in planes {
        for &v in *plane {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let raw_b = Bytes::from(raw);
    if matches!(format, OutputFormat::Npy) {
        wrap_raw_f32_as_npy_with_mask(raw_b, planes.len(), out_dim, out_dim, return_mask)
    } else {
        raw_b
    }
}

pub(super) fn finalize_pmtiles_rgba(
    rgba: &mut [u8],
    alpha: Option<&[f32]>,
    color_formula: Option<&ColorFormula>,
    out_dim: usize,
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    if let Some(a) = alpha {
        apply_continuous_alpha_to_rgba(rgba, a);
    }
    if let Some(cf) = color_formula {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
    }
    encode_rgba_output(out_dim, out_dim, rgba, format, return_mask)
}

pub fn render_pmtiles_general_terrain(
    src: &cogzilla_kernel::BandSource<'_>,
    bands: &RenderStyle,
    layout: PmTilesGeneralLayout,
    pixel_size_m: f32,
    out: PmTilesGeneralOutput<'_>,
) -> Result<Bytes, TilerError> {
    let out_dim = layout.out_dim;
    let PmTilesGeneralOutput {
        opts,
        format,
        color_formula,
        custom_cmap,
    } = out;
    let w = out_dim as usize;
    let h = out_dim as usize;

    let (out_plane, default_rescale, default_cmap, is_terrain_rgb_alg) = match bands {
        RenderStyle::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let resolved = algorithm.resolve_for_pixel_size(pixel_size_m as f64);
            let halo = resolved.halo_pixels().max(1) as usize;
            let padded = sample_general_plane(src, layout, opts.resample, halo);
            let d_m = pixel_size_m.max(1e-9);
            let grid = DemPlaneGrid {
                w,
                h,
                halo,
                dx_m: d_m,
                dy_m: d_m,
            };
            if resolved.is_colorized_rgba() {
                let ramp = cogzilla_raster::RescaleSpec::new(rescale.0, rescale.1);
                let lut_rgb = &colormap.lut().rgb_table();
                let sr_style = cogzilla_kernel::ShadedReliefStyle {
                    ramp,
                    lut_rgb,
                    custom: custom_cmap,
                    alg: resolved,
                };
                let mut rgba = eval_shaded_relief_plane_rgba(&padded, grid, sr_style);
                if let Some(cf) = color_formula {
                    cf.apply_rgba(
                        rgba.as_chunks_mut::<4>().0,
                        cogzilla_kernel::color_formula::Transparent::Skip,
                    );
                }
                return Ok(encode_pmtiles_rgba_or_array(
                    w,
                    h,
                    &rgba,
                    format,
                    opts.return_mask,
                ));
            }
            (
                eval_dem_scalar_plane(&padded, grid, resolved),
                *rescale,
                *colormap,
                None,
            )
        }
        RenderStyle::Terrain { algorithm, .. } => (
            sample_general_plane(src, layout, opts.resample, 0),
            (0.0, 255.0),
            ColormapName::Grayscale,
            Some(*algorithm),
        ),
        RenderStyle::SingleBand {
            rescale, colormap, ..
        } => (
            sample_general_plane(src, layout, opts.resample, 0),
            *rescale,
            *colormap,
            None,
        ),
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(TilerError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            let halo = prog.halo_pixels();
            let mut plane = sample_general_plane(src, layout, opts.resample, halo);
            if halo > 0 {
                let mut interior = vec![f32::NAN; w * h];
                let inputs = [plane.as_slice()];
                prog.eval_plane_with_halo(
                    &inputs[..prog.used_bands.len()],
                    w + 2 * halo,
                    h + 2 * halo,
                    &mut interior,
                );
                plane = interior;
            } else {
                for v in &mut plane {
                    *v = if v.is_finite() {
                        prog.eval(&[*v])
                    } else {
                        f32::NAN
                    };
                }
            }
            (plane, *rescale, *colormap, None)
        }
        _ => {
            return Err(TilerError::BadRequest(
                "unsupported multi-band operation on terrain PMTiles".into(),
            ));
        }
    };

    if let Some(alg) = is_terrain_rgb_alg {
        let mut rgba = encode_terrain_plane_rgba(&out_plane, alg);
        if let Some(cf) = color_formula {
            cf.apply_rgba(
                rgba.as_chunks_mut::<4>().0,
                cogzilla_kernel::color_formula::Transparent::Skip,
            );
        }
        return Ok(encode_pmtiles_rgba_or_array(
            w,
            h,
            &rgba,
            format,
            opts.return_mask,
        ));
    }

    if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
        return Ok(encode_f32_planes_raw_or_npy(
            &[&out_plane],
            out_dim,
            format,
            opts.return_mask,
        ));
    }

    let mut rgba = ScalarColorizer::new(default_rescale, default_cmap, custom_cmap, color_formula)
        .with_palette_alpha(opts.return_mask)
        .colorize(&out_plane);
    Ok(finalize_pmtiles_rgba(
        &mut rgba,
        None,
        None,
        w,
        format,
        opts.return_mask,
    ))
}

fn encode_pmtiles_rgba_or_array(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    match format {
        OutputFormat::Npy => {
            let planes = crate::encode::rgba_to_f32_chw(rgba, w * h);
            cogzilla_kernel::encode_npy_typed(
                &planes,
                3,
                h,
                w,
                cogzilla_raster::SampleType::Uint8,
                None,
                return_mask,
            )
        }
        OutputFormat::RawF32 => {
            let planes = crate::encode::rgba_to_f32_chw(rgba, w * h);
            let mut out = Vec::with_capacity(planes.len() * 4);
            for v in planes {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Bytes::from(out)
        }
        _ => encode_rgba_output(w, h, rgba, format, return_mask),
    }
}

pub fn render_pmtiles_general_raster(
    grid: &PmTilesRasterGrid<'_>,
    bands: &RenderStyle,
    layout: PmTilesGeneralLayout,
    out: PmTilesGeneralOutput<'_>,
) -> Result<Bytes, TilerError> {
    let PmTilesRasterGrid {
        grid_tiles,
        grid_w,
        grid_h,
        n_channels,
        alpha_src,
        continuous_alpha,
    } = *grid;
    let out_dim = layout.out_dim;
    let PmTilesGeneralOutput {
        opts,
        format,
        color_formula,
        custom_cmap,
    } = out;
    let w = out_dim as usize;
    let grid_layout = super::dispatch::PmTilesGridLayout {
        tile_px: layout.tile_px,
        tile_size: layout.tile_size,
        buffer: layout.buffer,
        ox: layout.ox,
        oy: layout.oy,
        grid_w,
        grid_h,
    };

    let sample_band = |band_1based: u16| -> Result<Vec<f32>, TilerError> {
        let refs = super::dispatch::channel_refs_1based(grid_tiles, n_channels, band_1based)?;
        let src = grid_layout.band_source(&refs, opts.nodata);
        Ok(sample_general_plane(&src, layout, opts.resample, 0))
    };

    let sample_alpha_plane = || -> Option<Vec<f32>> {
        let a_src = alpha_src.filter(|_| continuous_alpha)?;
        Some(sample_general_plane(a_src, layout, opts.resample, 0))
    };

    match bands {
        RenderStyle::Rgb {
            require_all_valid,
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let mut p0 = sample_band(bands_1based[0])?;
            let mut p1 = sample_band(bands_1based[1])?;
            let mut p2 = sample_band(bands_1based[2])?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                if *require_all_valid && opts.return_mask {
                    for i in 0..p0.len() {
                        if !p0[i].is_finite() || !p1[i].is_finite() || !p2[i].is_finite() {
                            (p0[i], p1[i], p2[i]) = (f32::NAN, f32::NAN, f32::NAN);
                        }
                    }
                }
                return Ok(encode_f32_planes_raw_or_npy(
                    &[&p0, &p1, &p2],
                    out_dim,
                    format,
                    opts.return_mask,
                ));
            }
            let mut rgba = super::dispatch::rescale_rgb_planes_to_rgba(
                [&p0, &p1, &p2],
                *rescale_min,
                *rescale_max,
                true,
            );
            let alpha = sample_alpha_plane();
            Ok(finalize_pmtiles_rgba(
                &mut rgba,
                alpha.as_deref(),
                color_formula,
                w,
                format,
                opts.return_mask,
            ))
        }
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            let p = sample_band(*band_1based)?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                return Ok(encode_f32_planes_raw_or_npy(
                    &[&p],
                    out_dim,
                    format,
                    opts.return_mask,
                ));
            }
            let mut rgba = ScalarColorizer::new(*rescale, *colormap, custom_cmap, color_formula)
                .with_palette_alpha(opts.return_mask)
                .colorize(&p);
            let alpha = sample_alpha_plane();
            Ok(finalize_pmtiles_rgba(
                &mut rgba,
                alpha.as_deref(),
                None,
                w,
                format,
                opts.return_mask,
            ))
        }
        RenderStyle::MultiBand { bands_1based } => {
            let planes: Vec<Vec<f32>> = bands_1based
                .iter()
                .map(|&b| sample_band(b))
                .collect::<Result<_, _>>()?;
            let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
            Ok(encode_f32_planes_raw_or_npy(
                &refs,
                out_dim,
                format,
                opts.return_mask,
            ))
        }
        _ => Err(TilerError::BadRequest(
            "unsupported custom expression/tilesize combination on PMTiles raster tile".into(),
        )),
    }
}

#[cfg(test)]
mod tests;
