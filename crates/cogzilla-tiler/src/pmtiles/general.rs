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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats};
    use cogzilla_kernel::{BandSource, ExprProgram};
    use cogzilla_raster::DemAlgorithm;

    fn make_f32_band(w: u32, h: u32, vals: &[f32]) -> DecodedBand {
        assert_eq!(vals.len(), (w * h) as usize);
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        let all_nodata = vals.iter().all(|v| !v.is_finite());
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata,
                no_nodata: vals.iter().all(|v| v.is_finite()),
                min: vals.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min),
                max: vals
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::NEG_INFINITY, f32::max),
            },
        }
    }

    fn make_u8_band(w: u32, h: u32, vals: Vec<u8>) -> DecodedBand {
        assert_eq!(vals.len(), (w * h) as usize);
        let min = vals.iter().copied().min().unwrap_or(0) as f32;
        let max = vals.iter().copied().max().unwrap_or(0) as f32;
        DecodedBand {
            data: BandData::U8 {
                data: vals.into_boxed_slice(),
                nodata: None,
            },
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min,
                max,
            },
        }
    }

    fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn general_opts_default_matches_expected_settings() {
        let opts = PmTilesGeneralOpts::default();
        assert_eq!(opts.resample, ResampleMode::Bilinear);
        assert_eq!(opts.nodata, None);
        assert!(opts.return_mask);
    }

    #[test]
    fn terrain_single_band_raw_f32_and_npy_and_buffer_sampling() {
        // 2x2 grid of 4x4 tiles: tile (0,0)=10, (1,0)=20, (0,1)=30, (1,1)=40.
        let t00 = make_f32_band(4, 4, &[10.0; 16]);
        let t10 = make_f32_band(4, 4, &[20.0; 16]);
        let t01 = make_f32_band(4, 4, &[30.0; 16]);
        let t11 = make_f32_band(4, 4, &[40.0; 16]);
        let refs = [Some(&t00), Some(&t10), Some(&t01), Some(&t11)];
        let src = BandSource::new(8, 8, 4, 4, 0, 0, 2, 2, &refs);

        // Render bottom-right tile (ox=4, oy=4) with a 1px border buffer -> out_dim=6.
        let layout = PmTilesGeneralLayout {
            tile_px: 4,
            tile_size: 4,
            out_dim: 6,
            buffer: 1.0,
            ox: 4,
            oy: 4,
        };
        let bands = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 50.0),
            colormap: ColormapName::Grayscale,
        };
        let opts = PmTilesGeneralOpts {
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
        };

        let raw = render_pmtiles_general_terrain(
            &src,
            &bands,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("render raw f32");
        let vals = bytes_to_f32_vec(&raw);
        assert_eq!(vals.len(), 36);
        // Top-left buffered corner samples from (0,0) = 10.0
        assert_eq!(vals[0], 10.0);
        // Top border samples from (1,0) = 20.0
        assert_eq!(vals[1], 20.0);
        // Left border samples from (0,1) = 30.0
        assert_eq!(vals[6], 30.0);
        // Interior center samples from (1,1) = 40.0
        assert_eq!(vals[7], 40.0);
        // Out-of-bounds right/bottom border is NaN
        assert!(vals[5].is_nan());
        assert!(vals[35].is_nan());

        // NPY output carries valid NUMPY magic header for both return_mask settings.
        for return_mask in [true, false] {
            let npy = render_pmtiles_general_terrain(
                &src,
                &bands,
                layout,
                10.0,
                PmTilesGeneralOutput {
                    opts: PmTilesGeneralOpts { return_mask, ..opts },
                    format: OutputFormat::Npy,
                    color_formula: None,
                    custom_cmap: None,
                },
            )
            .expect("render npy");
            assert!(npy.starts_with(b"\x93NUMPY"));
        }
    }

    #[test]
    fn terrain_single_band_rgba_lut_custom_cmap_and_color_formula() {
        let band = make_f32_band(2, 2, &[0.0, 50.0, 100.0, f32::NAN]);
        let refs = [Some(&band)];
        let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &refs);
        let layout = PmTilesGeneralLayout {
            tile_px: 2,
            tile_size: 2,
            out_dim: 2,
            buffer: 0.0,
            ox: 0,
            oy: 0,
        };
        let bands = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let opts = PmTilesGeneralOpts {
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
        };

        // Built-in grayscale LUT: 0 -> 0, 50 -> 128, 100 -> 255, NaN -> transparent.
        let rgba = render_pmtiles_general_terrain(
            &src,
            &bands,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("grayscale rgba");
        assert_eq!(rgba.len(), 16);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[128, 128, 128, 255]);
        assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
        assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);

        // Custom colormap + ColorFormula
        let custom = CustomColormap::Intervals {
            intervals: vec![
                (0.0, 25.0, [10, 20, 30, 255]),
                (25.0, 75.0, [100, 150, 200, 255]),
                (75.0, 150.0, [240, 240, 240, 255]),
            ],
            direct_lookup: true,
        };
        let rgba_custom = render_pmtiles_general_terrain(
            &src,
            &bands,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: Some(&custom),
            },
        )
        .expect("custom cmap rgba");
        assert_eq!(&rgba_custom[0..4], &[10, 20, 30, 255]);
        assert_eq!(&rgba_custom[4..8], &[100, 150, 200, 255]);
        assert_eq!(&rgba_custom[8..12], &[240, 240, 240, 255]);
        assert_eq!(&rgba_custom[12..16], &[0, 0, 0, 0]);

        let cf = ColorFormula::parse("Gamma RGB 2.0").expect("valid formula");
        let rgba_cf = render_pmtiles_general_terrain(
            &src,
            &bands,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: Some(&cf),
                custom_cmap: None,
            },
        )
        .expect("color formula rgba");
        // Gamma 2.0 brightens mid-gray (128 -> ~180) while preserving endpoints & transparency.
        assert!(rgba_cf[4] > rgba[4], "gamma 2.0 should brighten midtones");
        assert_eq!(&rgba_cf[12..16], &[0, 0, 0, 0]);
    }

    #[test]
    fn terrain_rgb_encoding_handles_finite_and_nodata_fill() {
        let band = make_f32_band(2, 2, &[0.0, 1000.0, -50.0, f32::NAN]);
        let refs = [Some(&band)];
        let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &refs);
        let layout = PmTilesGeneralLayout {
            tile_px: 2,
            tile_size: 2,
            out_dim: 2,
            buffer: 0.0,
            ox: 0,
            oy: 0,
        };
        let opts = PmTilesGeneralOpts {
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
        };

        // Terrarium without nodata_height leaves NaN transparent.
        let alg_clear = DemAlgorithm::Terrarium {
            nodata_height: None,
        };
        let out_clear = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Terrain {
                band_1based: 1,
                algorithm: alg_clear,
                math: None,
            },
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("terrarium clear");
        let exp0 = cogzilla_kernel::encode_terrain_pixel(alg_clear, 0.0);
        let exp1 = cogzilla_kernel::encode_terrain_pixel(alg_clear, 1000.0);
        assert_eq!(&out_clear[0..4], &[exp0[0], exp0[1], exp0[2], 255]);
        assert_eq!(&out_clear[4..8], &[exp1[0], exp1[1], exp1[2], 255]);
        assert_eq!(&out_clear[12..16], &[0, 0, 0, 0]);

        // Terrarium with nodata_height fills NaN pixels with opaque encoded height.
        let alg_fill = DemAlgorithm::Terrarium {
            nodata_height: Some(0.0),
        };
        let out_fill = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Terrain {
                band_1based: 1,
                algorithm: alg_fill,
                math: None,
            },
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("terrarium fill");
        assert_eq!(&out_fill[12..16], &[exp0[0], exp0[1], exp0[2], 255]);
    }

    #[test]
    fn terrain_dem_algorithms_cover_stencil_tpi_horizon_and_shaded_relief() {
        // 8x8 linear slope in X: z(x, y) = x * 10.0 (45-degree slope when pixel_size_m = 10.0).
        let mut elev = Vec::with_capacity(64);
        for _y in 0..8 {
            for x in 0..8 {
                elev.push(x as f32 * 10.0);
            }
        }
        let band = make_f32_band(8, 8, &elev);
        let refs = [Some(&band)];
        let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &refs);
        // Render inner 4x4 region so 1-2px halos have finite neighbors.
        let layout = PmTilesGeneralLayout {
            tile_px: 4,
            tile_size: 4,
            out_dim: 4,
            buffer: 0.0,
            ox: 2,
            oy: 2,
        };
        let opts = PmTilesGeneralOpts {
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
        };

        // 1. 3x3 stencil: Slope should be ~45 deg for dz/dx = 10/10 = 1.
        let slope_bytes = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("slope raw f32");
        let slope_vals = bytes_to_f32_vec(&slope_bytes);
        assert_eq!(slope_vals.len(), 16);
        for &v in &slope_vals {
            assert!((v - 45.0).abs() < 1e-2, "expected ~45 deg slope, got {v}");
        }

        // 2. Windowed TPI (radius > 1, normalize = true): linear ramp has TPI == 0.
        let tpi_bytes = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Tpi {
                    radius: 2,
                    radius_m: None,
                    normalize: true,
                },
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("windowed tpi raw f32");
        let tpi_vals = bytes_to_f32_vec(&tpi_bytes);
        assert_eq!(tpi_vals.len(), 16);
        for &v in &tpi_vals {
            assert!(v.abs() < 1e-4, "expected ~0 TPI on linear ramp, got {v}");
        }

        // 3. Horizon DEM (SVF): all values in [0, 1].
        let svf_bytes = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Svf {
                    radius: 2,
                    directions: 4,
                    z_factor: 1.0,
                },
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("svf raw f32");
        let svf_vals = bytes_to_f32_vec(&svf_bytes);
        assert_eq!(svf_vals.len(), 16);
        assert!(svf_vals.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));

        // 4. Colorized RGBA DEM (ShadedRelief): both non-horizon & horizon lighting, RGBA + NPY.
        let sr_plain = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 1,
                penumbra_deg: 0.0,
            },
            rescale: (0.0, 100.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let cf = ColorFormula::parse("Gamma RGB 1.2").expect("formula");
        let sr_rgba = render_pmtiles_general_terrain(
            &src,
            &sr_plain,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: Some(&cf),
                custom_cmap: None,
            },
        )
        .expect("shaded relief rgba");
        assert_eq!(sr_rgba.len(), 16 * 4);
        assert!(sr_rgba.chunks_exact(4).all(|px| px[3] == 255));

        let sr_npy = render_pmtiles_general_terrain(
            &src,
            &sr_plain,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::Npy,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("shaded relief npy");
        assert!(sr_npy.starts_with(b"\x93NUMPY"));

        let sr_horizon = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: true,
                ambient_svf: 0.2,
                shadow_radius: 2,
                penumbra_deg: 0.5,
            },
            rescale: (0.0, 100.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let sr_h_rgba = render_pmtiles_general_terrain(
            &src,
            &sr_horizon,
            layout,
            10.0,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("shaded relief horizon rgba");
        assert_eq!(sr_h_rgba.len(), 16 * 4);
        assert!(sr_h_rgba.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn terrain_custom_expr_evaluates_and_rejects_invalid_bands_and_multiband_requests() {
        let band = make_f32_band(2, 2, &[1.0, 2.0, 3.0, f32::NAN]);
        let refs = [Some(&band)];
        let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &refs);
        let layout = PmTilesGeneralLayout {
            tile_px: 2,
            tile_size: 2,
            out_dim: 2,
            buffer: 0.0,
            ox: 0,
            oy: 0,
        };
        let out = PmTilesGeneralOutput {
            opts: PmTilesGeneralOpts {
                resample: ResampleMode::Nearest,
                nodata: None,
                return_mask: true,
            },
            format: OutputFormat::RawF32,
            color_formula: None,
            custom_cmap: None,
        };

        // Valid 1-band expression
        let prog = ExprProgram::compile("b1 * 2.0 + 10.0").expect("compile expr");
        let bytes = render_pmtiles_general_terrain(
            &src,
            &BandRequest::CustomExpr {
                prog,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            layout,
            10.0,
            out,
        )
        .expect("custom expr");
        let vals = bytes_to_f32_vec(&bytes);
        assert_eq!(vals[0], 12.0);
        assert_eq!(vals[1], 14.0);
        assert_eq!(vals[2], 16.0);
        assert!(vals[3].is_nan());

        // Expression referencing band b2 must fail with BadRequest
        let bad_prog = ExprProgram::compile("b1 + b2").expect("compile b2 expr");
        let err = render_pmtiles_general_terrain(
            &src,
            &BandRequest::CustomExpr {
                prog: bad_prog,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            layout,
            10.0,
            out,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("band b2")));

        // Multi-band request on terrain must fail with BadRequest
        let err_rgb = render_pmtiles_general_terrain(
            &src,
            &BandRequest::Rgb {
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            layout,
            10.0,
            out,
        )
        .unwrap_err();
        assert!(matches!(err_rgb, TilerError::BadRequest(_)));
    }

    #[test]
    fn raster_rgb_single_multiband_alpha_and_error_paths() {
        // 2x2 RGBA tile (4 channels)
        let r = make_u8_band(2, 2, vec![10, 20, 30, 40]);
        let g = make_u8_band(2, 2, vec![50, 60, 70, 80]);
        let b = make_u8_band(2, 2, vec![90, 100, 110, 120]);
        let a = make_u8_band(2, 2, vec![255, 128, 64, 0]);
        let tile = Arc::new(DecodedTile {
            bands: vec![r, g, b, a],
        });
        let grid_tiles = [Some(Arc::clone(&tile))];
        let alpha_refs = [tile.bands.get(3)];
        let alpha_src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &alpha_refs);

        let grid = PmTilesRasterGrid {
            grid_tiles: &grid_tiles,
            grid_w: 1,
            grid_h: 1,
            n_channels: 4,
            alpha_src: Some(&alpha_src),
            continuous_alpha: true,
        };
        let layout = PmTilesGeneralLayout {
            tile_px: 2,
            tile_size: 2,
            out_dim: 2,
            buffer: 0.0,
            ox: 0,
            oy: 0,
        };
        let opts = PmTilesGeneralOpts {
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: true,
        };

        // 1. RGB -> RawRgba with continuous alpha
        let rgb_req = BandRequest::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        };
        let rgba = render_pmtiles_general_raster(
            &grid,
            &rgb_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("rgb rgba");
        assert_eq!(&rgba[0..4], &[10, 50, 90, 255]);
        assert_eq!(&rgba[4..8], &[20, 60, 100, 128]);
        assert_eq!(&rgba[8..12], &[30, 70, 110, 64]);
        assert_eq!(&rgba[12..16], &[40, 80, 120, 0]);

        // 2. RGB -> RawF32 & NPY (3 planar bands)
        let rgb_f32 = render_pmtiles_general_raster(
            &grid,
            &rgb_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("rgb f32");
        assert_eq!(
            bytes_to_f32_vec(&rgb_f32),
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0]
        );
        let rgb_npy = render_pmtiles_general_raster(
            &grid,
            &rgb_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::Npy,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("rgb npy");
        assert!(rgb_npy.starts_with(b"\x93NUMPY"));

        // 3. Single band -> RawRgba with custom colormap, continuous alpha, and color formula
        let custom = CustomColormap::Intervals {
            intervals: vec![(0.0, 255.0, [100, 100, 100, 255])],
            direct_lookup: true,
        };
        let cf = ColorFormula::parse("Gamma RGB 2.0").expect("formula");
        let single_req = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let single_rgba = render_pmtiles_general_raster(
            &grid,
            &single_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: Some(&cf),
                custom_cmap: Some(&custom),
            },
        )
        .expect("single rgba");
        assert!(single_rgba[0] > 100, "gamma 2.0 should brighten 100");
        assert_eq!(single_rgba[7], 128, "continuous alpha should be applied");
        assert_eq!(single_rgba[15], 0);

        // Single band -> RawF32 & NPY
        let single_f32 = render_pmtiles_general_raster(
            &grid,
            &single_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("single f32");
        assert_eq!(bytes_to_f32_vec(&single_f32), vec![10.0, 20.0, 30.0, 40.0]);
        let single_npy = render_pmtiles_general_raster(
            &grid,
            &single_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::Npy,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("single npy");
        assert!(single_npy.starts_with(b"\x93NUMPY"));

        // 4. MultiBand -> RawF32 & NPY
        let mb_req = BandRequest::MultiBand {
            bands_1based: vec![1, 3],
        };
        let mb_f32 = render_pmtiles_general_raster(
            &grid,
            &mb_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("multiband f32");
        assert_eq!(
            bytes_to_f32_vec(&mb_f32),
            vec![10.0, 20.0, 30.0, 40.0, 90.0, 100.0, 110.0, 120.0]
        );
        let mb_npy = render_pmtiles_general_raster(
            &grid,
            &mb_req,
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::Npy,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("multiband npy");
        assert!(mb_npy.starts_with(b"\x93NUMPY"));

        // 5. Nodata override masks matching value
        let masked_f32 = render_pmtiles_general_raster(
            &grid,
            &single_req,
            layout,
            PmTilesGeneralOutput {
                opts: PmTilesGeneralOpts {
                    nodata: Some(20.0),
                    ..opts
                },
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .expect("nodata override f32");
        let masked_vals = bytes_to_f32_vec(&masked_f32);
        assert_eq!(masked_vals[0], 10.0);
        assert!(masked_vals[1].is_nan());

        // 6. Out-of-range band index -> BadRequest
        let oob = render_pmtiles_general_raster(
            &grid,
            &BandRequest::Single {
                band_1based: 5,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawF32,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .unwrap_err();
        assert!(matches!(oob, TilerError::BadRequest(ref m) if m.contains("out of range")));

        // 7. Unsupported BandRequest variant -> BadRequest
        let prog = ExprProgram::compile("b1 + 1.0").expect("compile");
        let unsupported = render_pmtiles_general_raster(
            &grid,
            &BandRequest::CustomExpr {
                prog,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            layout,
            PmTilesGeneralOutput {
                opts,
                format: OutputFormat::RawRgba,
                color_formula: None,
                custom_cmap: None,
            },
        )
        .unwrap_err();
        assert!(matches!(unsupported, TilerError::BadRequest(_)));
    }
}
