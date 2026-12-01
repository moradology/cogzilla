//! General-dimension (arbitrary tile size / buffered / custom colormap / color formula)
//! CPU rendering for decoded PMTiles terrain and raster tiles.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode,
    apply_continuous_alpha_to_rgba, eval_dem_stencil, sample_general,
    wrap_raw_f32_as_npy_with_mask,
};

use crate::cog::BandRequest;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;

/// Pure rendering options for general-dimension PMTiles tile rendering.
#[derive(Clone, Copy, Debug)]
pub struct PmTilesGeneralOpts {
    pub resample: ResampleMode,
    pub nodata: Option<f32>,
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
    pub custom_cmap: Option<&'a CustomColormap>,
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

pub fn render_pmtiles_general_terrain(
    src: &cogzilla_kernel::BandSource<'_>,
    bands: &BandRequest,
    layout: PmTilesGeneralLayout,
    pixel_size_m: f32,
    out: PmTilesGeneralOutput<'_>,
) -> Result<Bytes, TilerError> {
    let PmTilesGeneralLayout { tile_px, tile_size, out_dim, buffer, ox, oy } = layout;
    let PmTilesGeneralOutput { opts, format, color_formula, custom_cmap } = out;
    let w = out_dim as usize;
    let h = out_dim as usize;
    let step = (tile_px as f64) / (tile_size.max(1) as f64);
    let buf = buffer as f64;
    let ox_f = ox as f64;
    let oy_f = oy as f64;

    let sample_at = |px_i: isize, py_i: isize| -> f32 {
        let u = (ox_f + (px_i as f64 - buf + 0.5) * step - 0.5) as f32;
        let v = (oy_f + (py_i as f64 - buf + 0.5) * step - 0.5) as f32;
        sample_general(src, u, v, opts.resample)
    };

    let mut out_plane = vec![f32::NAN; w * h];
    let (default_rescale, default_cmap, is_terrain_rgb_alg) = match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let resolved = algorithm.resolve_for_pixel_size(pixel_size_m as f64);
            let halo = resolved.halo_pixels().max(1) as usize;
            let pad_w = w + 2 * halo;
            let pad_h = h + 2 * halo;
            let mut padded = vec![f32::NAN; pad_w * pad_h];
            for py in 0..pad_h {
                for px in 0..pad_w {
                    padded[py * pad_w + px] =
                        sample_at(px as isize - halo as isize, py as isize - halo as isize);
                }
            }
            if resolved.is_colorized_rgba() {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                let lut_rgb = &colormap.lut().rgb;
                let mut rgba = vec![0u8; w * h * 4];
                let sr_style = cogzilla_kernel::ShadedReliefStyle {
                    min_val: rescale.0,
                    inv_range: inv,
                    lut_rgb,
                    custom: custom_cmap,
                    alg: resolved,
                };
                if resolved.uses_horizon_lighting() {
                    let all_fin = padded.iter().all(|v| v.is_finite());
                    let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                        &padded,
                        cogzilla_kernel::HorizonPlaneGrid {
                            w,
                            h,
                            halo,
                            dx_m: pixel_size_m,
                            dy_m: pixel_size_m,
                        },
                        sr_style,
                        all_fin,
                    );
                    for (i, px_rgba) in h_rgba.into_iter().enumerate() {
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&px_rgba);
                    }
                } else {
                    for py in 0..h {
                        let r0 = (py + halo - 1) * pad_w;
                        let r1 = (py + halo) * pad_w;
                        let r2 = (py + halo + 1) * pad_w;
                        for px in 0..w {
                            let c = px + halo;
                            let px_rgba = cogzilla_kernel::eval_shaded_relief_pixel(
                                [
                                    padded[r0 + c],
                                    padded[r1 + c - 1],
                                    padded[r1 + c],
                                    padded[r1 + c + 1],
                                    padded[r2 + c],
                                ],
                                sr_style,
                            );
                            let i = py * w + px;
                            rgba[i * 4..i * 4 + 4].copy_from_slice(&px_rgba);
                        }
                    }
                }
                if let Some(cf) = color_formula {
                    cf.apply_buffer_in_place(&mut rgba, 4);
                }
                if matches!(format, OutputFormat::Npy) {
                    let npix = w * h;
                    let mut planes = vec![f32::NAN; npix * 3];
                    for i in 0..npix {
                        if rgba[i * 4 + 3] > 0 {
                            planes[i] = f32::from(rgba[i * 4]);
                            planes[npix + i] = f32::from(rgba[i * 4 + 1]);
                            planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
                        }
                    }
                    return Ok(cogzilla_kernel::encode_npy_typed(
                        &planes,
                        3,
                        h,
                        w,
                        cogzilla_raster::SampleType::Uint8,
                        None,
                        opts.return_mask,
                    ));
                }
                return Ok(encode_rgba_output(w, h, &rgba, format, opts.return_mask));
            } else if let cogzilla_raster::DemAlgorithm::Tpi {
                radius, normalize, ..
            } = resolved
                && radius > 1
            {
                let mut plane = cogzilla_kernel::eval_tpi_windowed(&padded, w, h, halo);
                if normalize {
                    let inv_r = 1.0 / ((radius as f32) * pixel_size_m.max(1e-9));
                    for v in &mut plane {
                        *v *= inv_r;
                    }
                }
                out_plane = plane;
            } else if resolved.is_horizon() {
                out_plane = cogzilla_kernel::eval_horizon_plane(
                    &padded,
                    w,
                    h,
                    halo,
                    pixel_size_m,
                    pixel_size_m,
                    resolved,
                );
            } else {
                let inv_d = 1.0 / pixel_size_m.max(1e-9);
                for py in 0..h {
                    let r0 = (py + halo - 1) * pad_w;
                    let r1 = (py + halo) * pad_w;
                    let r2 = (py + halo + 1) * pad_w;
                    for px in 0..w {
                        let stencil = cogzilla_kernel::DemStencil3x3::from_ring(
                            &padded,
                            r0,
                            r1,
                            r2,
                            px + halo,
                        );
                        out_plane[py * w + px] = eval_dem_stencil(stencil, inv_d, inv_d, resolved);
                    }
                }
            }
            (*rescale, *colormap, None)
        }
        BandRequest::Terrain { algorithm, .. } => {
            for py in 0..h {
                for px in 0..w {
                    out_plane[py * w + px] = sample_at(px as isize, py as isize);
                }
            }
            ((0.0, 255.0), ColormapName::Grayscale, Some(*algorithm))
        }
        BandRequest::Single {
            rescale, colormap, ..
        } => {
            for py in 0..h {
                for px in 0..w {
                    out_plane[py * w + px] = sample_at(px as isize, py as isize);
                }
            }
            (*rescale, *colormap, None)
        }
        BandRequest::CustomExpr {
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
            for py in 0..h {
                for px in 0..w {
                    let v = sample_at(px as isize, py as isize);
                    out_plane[py * w + px] = if v.is_finite() {
                        prog.eval(&[v])
                    } else {
                        f32::NAN
                    };
                }
            }
            (*rescale, *colormap, None)
        }
        _ => {
            return Err(TilerError::BadRequest(
                "unsupported multi-band operation on terrain PMTiles".into(),
            ));
        }
    };

    if matches!(format, OutputFormat::Npy) {
        return Ok(wrap_raw_f32_as_npy_with_mask(
            Bytes::from(
                out_plane
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            1,
            out_dim,
            out_dim,
            opts.return_mask,
        ));
    }
    if matches!(format, OutputFormat::RawF32) {
        let mut raw = Vec::with_capacity(out_plane.len() * 4);
        for v in &out_plane {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        return Ok(Bytes::from(raw));
    }

    let mut rgba = vec![0u8; w * h * 4];
    if let Some(alg) = is_terrain_rgb_alg {
        for (i, &val) in out_plane.iter().enumerate() {
            if val.is_finite() {
                let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(alg, val);
                rgba[i * 4] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = 255;
            }
        }
        // A `nodata_height` is written as data where there was no sample.
        let fill = cogzilla_kernel::terrain_missing_rgba(alg);
        if fill[3] == 255 {
            crate::encode::fill_clear_pixels(&mut rgba, fill);
        }
    } else {
        let (rmin, rmax) = default_rescale;
        let denom = cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        if let Some(custom) = custom_cmap {
            let inv_range = 255.0 / denom;
            for (i, &val) in out_plane.iter().enumerate() {
                if val.is_finite() {
                    let c = custom.lookup(val, rmin, inv_range);
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                }
            }
        } else {
            let lut = default_cmap.lut();
            for (i, &val) in out_plane.iter().enumerate() {
                if val.is_finite() {
                    let idx = (((val - rmin) / denom) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as usize;
                    let c = lut.rgb[idx];
                    rgba[i * 4] = c[0];
                    rgba[i * 4 + 1] = c[1];
                    rgba[i * 4 + 2] = c[2];
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
    }
    if let Some(cf) = color_formula {
        cf.apply_buffer_in_place(&mut rgba, 4);
    }
    Ok(encode_rgba_output(w, h, &rgba, format, opts.return_mask))
}

pub fn render_pmtiles_general_raster(
    grid: &PmTilesRasterGrid<'_>,
    bands: &BandRequest,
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
    let PmTilesGeneralLayout { tile_px, tile_size, out_dim, buffer, ox, oy } = layout;
    let PmTilesGeneralOutput { opts, format, color_formula, custom_cmap } = out;
    let w = out_dim as usize;
    let h = out_dim as usize;
    let step = (tile_px as f64) / (tile_size.max(1) as f64);
    let buf = buffer as f64;
    let ox_f = ox as f64;
    let oy_f = oy as f64;

    let sample_band = |b0: usize| -> Result<Vec<f32>, TilerError> {
        if b0 >= n_channels {
            return Err(TilerError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        let refs: Vec<Option<&DecodedBand>> = grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect();
        let src = cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            &refs,
        )
        .with_nodata_override(opts.nodata);
        let mut out = vec![f32::NAN; w * h];
        for py in 0..h {
            let v = (oy_f + (py as f64 - buf + 0.5) * step - 0.5) as f32;
            for px in 0..w {
                let u = (ox_f + (px as f64 - buf + 0.5) * step - 0.5) as f32;
                out[py * w + px] = sample_general(&src, u, v, opts.resample);
            }
        }
        Ok(out)
    };

    let sample_alpha_plane = || -> Option<Vec<f32>> {
        let a_src = alpha_src?;
        if !continuous_alpha {
            return None;
        }
        let mut out = vec![f32::NAN; w * h];
        for py in 0..h {
            let v = (oy_f + (py as f64 - buf + 0.5) * step - 0.5) as f32;
            for px in 0..w {
                let u = (ox_f + (px as f64 - buf + 0.5) * step - 0.5) as f32;
                out[py * w + px] = sample_general(a_src, u, v, opts.resample);
            }
        }
        Some(out)
    };

    match bands {
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let p0 = sample_band(bands_1based[0].saturating_sub(1) as usize)?;
            let p1 = sample_band(bands_1based[1].saturating_sub(1) as usize)?;
            let p2 = sample_band(bands_1based[2].saturating_sub(1) as usize)?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                let mut raw = Vec::with_capacity(w * h * 12);
                for p in [&p0, &p1, &p2] {
                    for &v in p {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let raw_b = Bytes::from(raw);
                return Ok(if matches!(format, OutputFormat::Npy) {
                    wrap_raw_f32_as_npy_with_mask(raw_b, 3, out_dim, out_dim, opts.return_mask)
                } else {
                    raw_b
                });
            }
            let mut rgba = vec![0u8; w * h * 4];
            let d0 = cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]);
            let d1 = cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]);
            let d2 = cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]);
            for i in 0..(w * h) {
                let (v0, v1, v2) = (p0[i], p1[i], p2[i]);
                if v0.is_finite() && v1.is_finite() && v2.is_finite() {
                    rgba[i * 4] =
                        (((v0 - rescale_min[0]) / d0) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] =
                        (((v1 - rescale_min[1]) / d1) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] =
                        (((v2 - rescale_min[2]) / d2) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = 255;
                }
            }
            if let Some(a) = sample_alpha_plane() {
                apply_continuous_alpha_to_rgba(&mut rgba, &a);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, opts.return_mask))
        }
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let p = sample_band(band_1based.saturating_sub(1) as usize)?;
            if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
                let raw_b = Bytes::from(p.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
                return Ok(if matches!(format, OutputFormat::Npy) {
                    wrap_raw_f32_as_npy_with_mask(raw_b, 1, out_dim, out_dim, opts.return_mask)
                } else {
                    raw_b
                });
            }
            let mut rgba = vec![0u8; w * h * 4];
            let denom = cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
            if let Some(custom) = custom_cmap {
                let inv_r = 255.0 / denom;
                for (i, &val) in p.iter().enumerate() {
                    if val.is_finite() {
                        let c = custom.lookup(val, rescale.0, inv_r);
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                    }
                }
            } else {
                let lut = colormap.lut();
                for (i, &val) in p.iter().enumerate() {
                    if val.is_finite() {
                        let idx = (((val - rescale.0) / denom) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as usize;
                        let c = lut.rgb[idx];
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
            if let Some(a) = sample_alpha_plane() {
                apply_continuous_alpha_to_rgba(&mut rgba, &a);
            }
            if let Some(cf) = color_formula {
                cf.apply_buffer_in_place(&mut rgba, 4);
            }
            Ok(encode_rgba_output(w, h, &rgba, format, opts.return_mask))
        }
        BandRequest::MultiBand { bands_1based } => {
            let mut raw = Vec::with_capacity(w * h * bands_1based.len() * 4);
            for &b in bands_1based {
                let p = sample_band(b.saturating_sub(1) as usize)?;
                for v in p {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let raw_b = Bytes::from(raw);
            Ok(if matches!(format, OutputFormat::Npy) {
                wrap_raw_f32_as_npy_with_mask(
                    raw_b,
                    bands_1based.len(),
                    out_dim,
                    out_dim,
                    opts.return_mask,
                )
            } else {
                raw_b
            })
        }
        _ => Err(TilerError::BadRequest(
            "unsupported custom expression/tilesize combination on PMTiles raster tile".into(),
        )),
    }
}
