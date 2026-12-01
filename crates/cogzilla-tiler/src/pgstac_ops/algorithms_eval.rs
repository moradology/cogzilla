//! Evaluation of [`BandAlgorithm`] over `f64` raster planes.

use cogzilla_kernel::{ColormapName, DemAlgorithm, PansharpenMethod, PansharpenParams};

use crate::error::TilerError;

use super::algorithms::BandAlgorithm;

impl BandAlgorithm {
    /// Apply the algorithm to `bands` (`width` x `height` planes) and return the resulting
    /// planes and their band descriptions.
    pub fn apply(
        &self,
        bands: Vec<Vec<f64>>,
        whole: bool,
        width: usize,
        pixel: (f64, f64),
    ) -> Result<(Vec<Vec<f64>>, Vec<String>), TilerError> {
        let n = bands.len();
        let len = bands.first().map_or(0, Vec::len);
        let height = len.checked_div(width).unwrap_or(0);
        let across = |f: &dyn Fn(&mut Vec<f64>) -> f64| -> Vec<f64> {
            let mut values = Vec::with_capacity(n);
            (0..len)
                .map(|i| {
                    values.clear();
                    values.extend(bands.iter().map(|b| b[i]).filter(|v| !v.is_nan()));
                    if values.is_empty() { f64::NAN } else { f(&mut values) }
                })
                .collect()
        };
        let one = |plane: Vec<f64>, name: &str| Ok((vec![plane], vec![name.to_string()]));
        let rgb_names = |a: &str, b: &str, c: &str| vec![a.into(), b.into(), c.into()];
        let byte = |v: f64| if v.is_nan() { v } else { (v.trunc() as i64).rem_euclid(256) as f64 };
        let luma = |i: usize| bands[0][i] * 0.299 + bands[1][i] * 0.587 + bands[2][i] * 0.114;

        match self {
            Self::Min => one(across(&|v| v.iter().copied().fold(f64::INFINITY, f64::min)), "min"),
            Self::Max => one(across(&|v| v.iter().copied().fold(f64::NEG_INFINITY, f64::max)), "max"),
            Self::Sum => one(across(&|v| v.iter().sum()), "sum"),
            Self::Mean => one(across(&|v| v.iter().sum::<f64>() / v.len() as f64), "mean"),
            Self::Median => one(
                across(&|v| {
                    v.sort_by(f64::total_cmp);
                    let m = v.len() / 2;
                    if v.len() % 2 == 1 { v[m] } else { (v[m - 1] + v[m]) / 2.0 }
                }),
                "median",
            ),
            Self::Std | Self::Var => {
                let var = across(&|v| {
                    if v.len() < 2 {
                        return f64::NAN;
                    }
                    let mean = v.iter().sum::<f64>() / v.len() as f64;
                    v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (v.len() - 1) as f64
                });
                match self {
                    Self::Std => one(var.into_iter().map(f64::sqrt).collect(), "std"),
                    _ => one(var, "var"),
                }
            }
            Self::Grayscale => {
                if n < 3 {
                    return Err(TilerError::BadRequest(format!(
                        "Cannot apply `grayscale` algorithm on image with {n} bands."
                    )));
                }
                one((0..len).map(|i| if whole { luma(i).trunc() } else { luma(i) }).collect(), "grayscale")
            }
            Self::Bitonal | Self::BitonalThreshold { .. } => {
                let threshold = match self {
                    Self::BitonalThreshold { threshold } => *threshold,
                    _ => crate::algorithms::DEFAULT_BITONAL_THRESHOLD,
                };
                let source: Vec<f64> = match n {
                    1 => bands[0].clone(),
                    3.. => (0..len).map(luma).collect(),
                    _ => {
                        return Err(TilerError::BadRequest(format!(
                            "Cannot apply `bitonal` algorithm on image with {n} bands."
                        )));
                    }
                };
                one(
                    source
                        .into_iter()
                        .map(|v| if v.is_nan() { v } else if v > threshold { 255.0 } else { 0.0 })
                        .collect(),
                    "bitonal",
                )
            }
            Self::Cast | Self::Ceil | Self::Floor => {
                let round = |v: f64| match self {
                    Self::Ceil => v.ceil(),
                    Self::Floor => v.floor(),
                    _ => v,
                };
                Ok((bands.into_iter().map(|b| b.into_iter().map(|v| byte(round(v))).collect()).collect(), Vec::new()))
            }
            Self::Terrarium => {
                let data: Vec<f64> = bands[0].iter().map(|v| (v + 32768.0).clamp(0.0, 65535.0)).collect();
                let planes = vec![
                    data.iter().map(|d| byte(d / 256.0)).collect(),
                    data.iter().map(|d| byte(d % 256.0)).collect(),
                    data.iter().map(|d| byte((d * 256.0) % 256.0)).collect(),
                ];
                Ok((planes, rgb_names("terrarium_r", "terrarium_g", "terrarium_b")))
            }
            Self::TerrainRgb { interval, baseval } => {
                let data: Vec<f64> = bands[0].iter().map(|v| ((v - baseval) / interval).round_ties_even()).collect();
                let (lo, hi) = data
                    .iter()
                    .filter(|v| !v.is_nan())
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
                if hi - lo > 256f64.powi(3) {
                    return Err(TilerError::BadRequest(format!("Data of {} larger than 256 ** 3", hi - lo)));
                }
                let part = |shift: u32| data.iter().map(|d| if d.is_nan() { *d } else { f64::from(((*d as i32) >> shift) & 0xFF) }).collect();
                Ok((vec![part(16), part(8), part(0)], rgb_names("terrain_r", "terrain_g", "terrain_b")))
            }
            Self::Hillshade { azimuth, altitude, buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let (az, alt) = ((360.0 - azimuth).to_radians(), altitude.to_radians());
                let shaded = down
                    .iter()
                    .zip(&across)
                    .map(|(x, y)| {
                        let (x, y) = (x * z, y * z);
                        let slope = std::f64::consts::FRAC_PI_2 - (x * x + y * y).sqrt().atan();
                        let shade = alt.sin() * slope.sin() + alt.cos() * slope.cos() * (az - (-x).atan2(y)).cos();
                        let v = 255.0 * (shade + 1.0) / 2.0;
                        if v < 0.0 { 0.0 } else { v.trunc() }
                    })
                    .collect();
                one(crop(shaded, width, height, *buffer), "hillshade")
            }
            Self::MultidirectionalHillshade { altitude, buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let (sin_alt, cos_alt) = (altitude.to_radians().sin(), altitude.to_radians().cos());
                let shaded = down
                    .iter()
                    .zip(&across)
                    .map(|(gy, gx)| {
                        let (nx, ny) = (-gx * z, gy * z);
                        let r_sq = nx * nx + ny * ny;
                        if !r_sq.is_finite() {
                            return f64::NAN;
                        }
                        let weighted_p = if r_sq > 1e-24 {
                            let s2 = std::f64::consts::FRAC_1_SQRT_2;
                            let inv = 1.0 / r_sq;
                            let ps = [-s2 * (nx + ny), -nx, s2 * (ny - nx), ny];
                            0.5 * ps.iter().map(|&p| (1.0 - p * p * inv) * p).sum::<f64>()
                        } else {
                            0.0
                        };
                        let dot = (weighted_p * cos_alt + sin_alt) / (r_sq + 1.0).sqrt();
                        (dot * 127.5 + 127.5).clamp(0.0, 255.0).trunc()
                    })
                    .collect();
                one(crop(shaded, width, height, *buffer), "multidirectional_hillshade")
            }
            Self::ShadedRelief {
                azimuth, altitude, buffer, z, blend_intensity, multidirectional,
                minz, maxz, cast_shadows, ambient_svf, shadow_radius, penumbra_deg,
            } => {
                if width < 2 || height < 2 {
                    return Err(TilerError::BadRequest(
                        "Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into(),
                    ));
                }
                let lut = &ColormapName::from_str_opt("terrain")
                    .ok_or_else(|| TilerError::BadRequest("no terrain colour map".into()))?
                    .lut()
                    .rgb;
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*minz as f32, *maxz as f32);
                let alg = DemAlgorithm::ShadedRelief {
                    azimuth_deg: (*azimuth as f32 - 90.0).rem_euclid(360.0),
                    altitude_deg: *altitude as f32,
                    z_factor: *z as f32,
                    blend_intensity: *blend_intensity as f32,
                    multidirectional: *multidirectional,
                    cast_shadows: *cast_shadows,
                    ambient_svf: *ambient_svf as f32,
                    shadow_radius: (*shadow_radius).clamp(8, 64) as u8,
                    penumbra_deg: *penumbra_deg as f32,
                };
                let plane = &bands[0];
                let sr_style = cogzilla_kernel::ShadedReliefStyle {
                    min_val: *minz as f32,
                    inv_range: inv,
                    lut_rgb: lut,
                    custom: None,
                    alg,
                };
                let rgba: Vec<[u8; 4]> = if alg.uses_horizon_lighting() {
                    let r = alg.halo_pixels().max(1) as usize;
                    let padded = pad_f64_to_f32(plane, width, height, r);
                    cogzilla_kernel::eval_shaded_relief_horizon_plane(
                        &padded,
                        cogzilla_kernel::HorizonPlaneGrid {
                            w: width,
                            h: height,
                            halo: r,
                            dx_m: pixel.0.abs().max(1e-9) as f32,
                            dy_m: pixel.1.abs().max(1e-9) as f32,
                        },
                        sr_style,
                        false,
                    )
                } else {
                    let at = |r: isize, c: isize| -> f32 {
                        if r >= 0 && r < height as isize && c >= 0 && c < width as isize {
                            plane[r as usize * width + c as usize] as f32
                        } else {
                            f32::NAN
                        }
                    };
                    (0..height as isize)
                        .flat_map(|r| (0..width as isize).map(move |c| {
                            cogzilla_kernel::eval_shaded_relief_pixel(
                                [at(r - 1, c), at(r, c - 1), at(r, c), at(r, c + 1), at(r + 1, c)],
                                sr_style,
                            )
                        }))
                        .collect()
                };
                let mut out = [Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len)];
                for px in rgba {
                    let vals = if px[3] == 0 { [f64::NAN; 3] } else { [px[0], px[1], px[2]].map(f64::from) };
                    for (dst, v) in out.iter_mut().zip(vals) {
                        dst.push(v);
                    }
                }
                let planes = out.into_iter().map(|p| crop(p, width, height, *buffer)).collect();
                Ok((planes, rgb_names("shaded_relief_r", "shaded_relief_g", "shaded_relief_b")))
            }
            Self::Slope { buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let slope = down
                    .iter()
                    .zip(&across)
                    .map(|(y, x)| {
                        let (dx, dy) = (x * z / pixel.0, y * z / pixel.1);
                        f64::from((dx * dx + dy * dy).sqrt().atan().to_degrees() as f32)
                    })
                    .collect();
                one(crop(slope, width, height, *buffer), "slope")
            }
            Self::Aspect { buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let aspect = down
                    .iter()
                    .zip(&across)
                    .map(|(y, x)| {
                        let (dx, dy) = (x * z / pixel.0, y * z / pixel.1);
                        if !dx.is_finite() || !dy.is_finite() || (dx.abs() < 1e-12 && dy.abs() < 1e-12) {
                            f64::NAN
                        } else {
                            f64::from((-dx).atan2(dy).to_degrees().rem_euclid(360.0) as f32)
                        }
                    })
                    .collect();
                one(crop(aspect, width, height, *buffer), "aspect")
            }
            Self::Curvature { kind, buffer, z } => {
                let inv_dx = (1.0 / pixel.0.abs().max(1e-9)) as f32;
                let inv_dy = (1.0 / pixel.1.abs().max(1e-9)) as f32;
                let alg = cogzilla_raster::DemAlgorithm::Curvature { kind: *kind, z_factor: *z as f32 };
                one(crop(eval_dem_3x3_f64(&bands[0], width, height, inv_dx, inv_dy, alg), width, height, *buffer), "curvature")
            }
            Self::Tri | Self::TriNormalized | Self::Roughness | Self::RoughnessNormalized => {
                let inv_dx = (1.0 / pixel.0.abs().max(1e-9)) as f32;
                let inv_dy = (1.0 / pixel.1.abs().max(1e-9)) as f32;
                let (alg, label) = match self {
                    Self::Tri => (cogzilla_raster::DemAlgorithm::Tri { normalize: false }, "tri"),
                    Self::TriNormalized => (cogzilla_raster::DemAlgorithm::Tri { normalize: true }, "tri"),
                    Self::Roughness => (cogzilla_raster::DemAlgorithm::Roughness { normalize: false }, "roughness"),
                    Self::RoughnessNormalized => {
                        (cogzilla_raster::DemAlgorithm::Roughness { normalize: true }, "roughness")
                    }
                    _ => unreachable!(),
                };
                one(eval_dem_3x3_f64(&bands[0], width, height, inv_dx, inv_dy, alg), label)
            }
            Self::Tpi { radius } | Self::TpiScaled { radius, .. } => {
                let (radius_m, normalize) = match self {
                    Self::TpiScaled { radius_m, normalize, .. } => (*radius_m, *normalize),
                    _ => (None, false),
                };
                let px_size = 0.5 * (pixel.0.abs() + pixel.1.abs());
                let resolved = cogzilla_raster::DemAlgorithm::Tpi {
                    radius: (*radius).clamp(1, 32) as u8,
                    radius_m,
                    normalize,
                }
                .resolve_for_pixel_size(px_size);
                let resolved_r = match resolved {
                    cogzilla_raster::DemAlgorithm::Tpi { radius, .. } => usize::from(radius),
                    _ => 1,
                };
                if resolved_r <= 1 {
                    let inv_dx = (1.0 / pixel.0.abs().max(1e-9)) as f32;
                    let inv_dy = (1.0 / pixel.1.abs().max(1e-9)) as f32;
                    one(eval_dem_3x3_f64(&bands[0], width, height, inv_dx, inv_dy, resolved), "tpi")
                } else {
                    let padded = pad_f64_to_f32(&bands[0], width, height, resolved_r);
                    let mut plane = cogzilla_kernel::eval_tpi_windowed(&padded, width, height, resolved_r);
                    if normalize {
                        let inv_r = 1.0 / ((resolved_r as f32) * (px_size.max(1e-9) as f32));
                        for v in &mut plane {
                            *v *= inv_r;
                        }
                    }
                    one(f32_plane_to_f64(plane), "tpi")
                }
            }
            Self::Svf { .. } | Self::Openness { .. } | Self::Shadows { .. } => {
                let (r, alg, label) = match self {
                    Self::Svf { radius, directions, z } => {
                        let r = (*radius).clamp(8, 64);
                        (r, cogzilla_raster::DemAlgorithm::Svf { radius: r as u8, directions: (*directions).clamp(4, 32) as u8, z_factor: *z as f32 }, "svf")
                    }
                    Self::Openness { kind, radius, directions, z } => {
                        let r = (*radius).clamp(8, 64);
                        (r, cogzilla_raster::DemAlgorithm::Openness { kind: *kind, radius: r as u8, directions: (*directions).clamp(4, 32) as u8, z_factor: *z as f32 }, "openness")
                    }
                    Self::Shadows { azimuth, altitude, radius, z, penumbra_deg } => {
                        let r = (*radius).clamp(8, 64);
                        (r, cogzilla_raster::DemAlgorithm::Shadows { azimuth_deg: *azimuth as f32, altitude_deg: *altitude as f32, radius: r as u8, z_factor: *z as f32, penumbra_deg: *penumbra_deg as f32 }, "shadows")
                    }
                    _ => unreachable!(),
                };
                let padded = pad_f64_to_f32(&bands[0], width, height, r);
                let out_f32 = cogzilla_kernel::eval_horizon_plane(
                    &padded, width, height, r, pixel.0.abs().max(1e-9) as f32, pixel.1.abs().max(1e-9) as f32, alg,
                );
                one(f32_plane_to_f64(out_f32), label)
            }
            Self::Contours { increment, thickness, minz, maxz } => {
                if n != 1 {
                    return Err(TilerError::BadRequest("Source data must be 1 band".into()));
                }
                if !minz.is_finite() || !maxz.is_finite() || minz >= maxz {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour bounds: minz ({minz}) must be finite and < maxz ({maxz})"
                    )));
                }
                let lut = &ColormapName::from_str_opt("terrain")
                    .ok_or_else(|| TilerError::BadRequest("no terrain colour map".into()))?
                    .lut()
                    .rgb;
                let mut out: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(len)).collect();
                for v in &bands[0] {
                    let rgb = if v.is_nan() {
                        [f64::NAN; 3]
                    } else if v.rem_euclid(*increment) < *thickness {
                        [0.0; 3]
                    } else {
                        let at = ((v.clamp(*minz, *maxz) - minz) / (maxz - minz) * 254.0 + 1.0).trunc();
                        lut[(at as i64).rem_euclid(256) as usize].map(f64::from)
                    };
                    for (band, value) in out.iter_mut().zip(rgb) {
                        band.push(value);
                    }
                }
                Ok((out, rgb_names("contours_r", "contours_g", "contours_b")))
            }
            Self::Speckle(alg) => {
                let buf = alg.halo_pixels();
                let out = bands
                    .into_iter()
                    .map(|band| cogzilla_kernel::speckle_filter_plane_f64_cropped(&band, width, height, buf, *alg))
                    .collect();
                Ok((out, Vec::new()))
            }
            Self::LuptonRgb { q, stretch, minimum } => {
                if n < 3 {
                    return Err(TilerError::BadRequest(format!(
                        "Cannot apply `lupton_rgb` algorithm on image with {n} bands (requires 3)."
                    )));
                }
                let p = cogzilla_kernel::LuptonParams { q: *q, stretch: *stretch, minimum: *minimum };
                let mut out: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(len)).collect();
                for i in 0..len {
                    let (r, g, b) = (bands[0][i], bands[1][i], bands[2][i]);
                    let vals = if r.is_nan() && g.is_nan() && b.is_nan() {
                        [f64::NAN; 3]
                    } else {
                        cogzilla_kernel::lupton_rgb_f32(
                            if r.is_nan() { 0.0 } else { r as f32 },
                            if g.is_nan() { 0.0 } else { g as f32 },
                            if b.is_nan() { 0.0 } else { b as f32 },
                            &p,
                        ).map(f64::from)
                    };
                    for (band, v) in out.iter_mut().zip(vals) {
                        band.push(v);
                    }
                }
                Ok((out, rgb_names("lupton_r", "lupton_g", "lupton_b")))
            }
            Self::Pansharpen { method, weights, hpm_ratio } => {
                if n != 4 && n != 5 {
                    return Err(TilerError::BadRequest(format!("pansharpen requires 4 or 5 bands (got {n})")));
                }
                let has_nir = n == 5;
                let mut params = PansharpenParams::from_weights(*method, weights.as_deref(), has_nir)
                    .map_err(TilerError::BadRequest)?;
                if let Some(r) = *hpm_ratio {
                    params = params.with_hpm_ratio(r);
                }
                let names = rgb_names("pansharpen_r", "pansharpen_g", "pansharpen_b");
                if *method == PansharpenMethod::Hpm {
                    let halo = params.hpm_halo();
                    let (out_w, out_h) = (width.saturating_sub(2 * halo), height.saturating_sub(2 * halo));
                    let crop_f32 = |band: Vec<f64>| crop(band, width, height, halo).into_iter().map(|v| v as f32).collect::<Vec<_>>();
                    let mut it = bands.into_iter();
                    let (Some(r), Some(g), Some(b)) = (it.next(), it.next(), it.next()) else {
                        return Err(TilerError::BadRequest(format!("pansharpen requires 4 or 5 bands (got {n})")));
                    };
                    let (r_ms, g_ms, b_ms) = (crop_f32(r), crop_f32(g), crop_f32(b));
                    let nir_ms = if has_nir {
                        let Some(nir) = it.next() else {
                            return Err(TilerError::BadRequest(format!("pansharpen requires 5 bands (got {n})")));
                        };
                        Some(crop_f32(nir))
                    } else {
                        None
                    };
                    let Some(pan) = it.next() else {
                        return Err(TilerError::BadRequest(format!("pansharpen requires 4 or 5 bands (got {n})")));
                    };
                    let pan_pad: Vec<f32> = pan.into_iter().map(|v| v as f32).collect();
                    let (mut ro, mut go, mut bo) = (vec![f32::NAN; out_w * out_h], vec![f32::NAN; out_w * out_h], vec![f32::NAN; out_w * out_h]);
                    cogzilla_kernel::pansharpen_hpm_strip(
                        [&r_ms, &g_ms, &b_ms],
                        nir_ms.as_deref(),
                        &pan_pad,
                        (out_w, out_h, halo),
                        &params,
                        [&mut ro, &mut go, &mut bo],
                    );
                    return Ok((vec![f32_plane_to_f64(ro), f32_plane_to_f64(go), f32_plane_to_f64(bo)], names));
                }
                let (mut r_out, mut g_out, mut b_out) = (vec![f64::NAN; len], vec![f64::NAN; len], vec![f64::NAN; len]);
                for i in 0..len {
                    let nir = has_nir.then(|| bands[3][i] as f32);
                    let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                        bands[0][i] as f32, bands[1][i] as f32, bands[2][i] as f32, nir, bands[n - 1][i] as f32, &params,
                    );
                    (r_out[i], g_out[i], b_out[i]) = (f64::from(ro), f64::from(go), f64::from(bo));
                }
                Ok((vec![r_out, g_out, b_out], names))
            }
        }
    }
}

/// numpy's `gradient` of a `width` x `height` plane, down the rows and then across the columns.
pub fn gradient(plane: &[f64], width: usize, height: usize) -> Result<(Vec<f64>, Vec<f64>), TilerError> {
    if width < 2 || height < 2 {
        return Err(TilerError::BadRequest(
            "Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into(),
        ));
    }
    let at = |r: usize, c: usize| plane[r * width + c];
    let (mut down, mut across) = (vec![0.0; width * height], vec![0.0; width * height]);
    for r in 0..height {
        for c in 0..width {
            down[r * width + c] = match r {
                0 => at(1, c) - at(0, c),
                _ if r == height - 1 => at(r, c) - at(r - 1, c),
                _ => (at(r + 1, c) - at(r - 1, c)) / 2.0,
            };
            across[r * width + c] = match c {
                0 => at(r, 1) - at(r, 0),
                _ if c == width - 1 => at(r, c) - at(r, c - 1),
                _ => (at(r, c + 1) - at(r, c - 1)) / 2.0,
            };
        }
    }
    Ok((down, across))
}

/// A plane with `buffer` pixels taken off every side.
pub fn crop(plane: Vec<f64>, width: usize, height: usize, buffer: usize) -> Vec<f64> {
    if buffer == 0 {
        return plane;
    }
    let (w, h) = (width.saturating_sub(2 * buffer), height.saturating_sub(2 * buffer));
    (0..h).flat_map(|r| plane[(r + buffer) * width + buffer..][..w].to_vec()).collect()
}

fn pad_f64_to_f32(src: &[f64], width: usize, height: usize, r: usize) -> Vec<f32> {
    let (rw, rh) = (width + 2 * r, height + 2 * r);
    let mut padded = vec![f32::NAN; rw * rh];
    for py in 0..height {
        for px in 0..width {
            padded[(py + r) * rw + (px + r)] = src[py * width + px] as f32;
        }
    }
    padded
}

fn f32_plane_to_f64(src: Vec<f32>) -> Vec<f64> {
    src.into_iter().map(|v| if v.is_nan() { f64::NAN } else { f64::from(v) }).collect()
}

fn eval_dem_3x3_f64(
    src: &[f64],
    width: usize,
    height: usize,
    inv_dx: f32,
    inv_dy: f32,
    alg: cogzilla_raster::DemAlgorithm,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; width * height];
    let at = |rr: usize, cc: usize, ok: bool| if ok { src[rr * width + cc] as f32 } else { f32::NAN };
    for r in 0..height {
        let (rm, rp) = (r.saturating_sub(1), (r + 1).min(height.saturating_sub(1)));
        for c in 0..width {
            let (cm, cp) = (c.saturating_sub(1), (c + 1).min(width.saturating_sub(1)));
            let stencil = cogzilla_kernel::DemStencil3x3::new(
                at(rm, cm, r > 0 && c > 0), at(rm, c, r > 0), at(rm, cp, r > 0 && c + 1 < width),
                at(r, cm, c > 0), src[r * width + c] as f32, at(r, cp, c + 1 < width),
                at(rp, cm, r + 1 < height && c > 0), at(rp, c, r + 1 < height), at(rp, cp, r + 1 < height && c + 1 < width),
            );
            let v = cogzilla_kernel::eval_dem_stencil(stencil, inv_dx, inv_dy, alg);
            out[r * width + c] = if v.is_nan() { f64::NAN } else { f64::from(v) };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contours_rejects_invalid_minz_maxz_without_panicking() {
        for (minz, maxz) in [
            (500.0, 500.0),
            (1000.0, 500.0),
            (f64::NAN, 100.0),
            (0.0, f64::NAN),
            (f64::NEG_INFINITY, 100.0),
            (0.0, f64::INFINITY),
        ] {
            let alg = BandAlgorithm::Contours {
                increment: 35.0,
                thickness: 1.0,
                minz,
                maxz,
            };
            let err = alg.apply(vec![vec![100.0, 200.0]], false, 2, (1.0, 1.0)).unwrap_err();
            assert!(err.to_string().contains("invalid contour bounds"), "unexpected err: {err}");
        }

        let def = crate::algorithms::lookup_algorithm("contours").unwrap();
        let bad = serde_json::json!({"minz": 500, "maxz": 500});
        assert!(BandAlgorithm::from_checked_params(def, bad.as_object().unwrap()).is_err());
        let inv = serde_json::json!({"minz": 800, "maxz": 100});
        assert!(BandAlgorithm::from_checked_params(def, inv.as_object().unwrap()).is_err());
        let nan = serde_json::json!({"minz": "NaN", "maxz": 100});
        assert!(BandAlgorithm::from_checked_params(def, nan.as_object().unwrap()).is_err());
    }

    #[test]
    fn slope_and_aspect_pair_non_square_pixel_axes_correctly_919() {
        // Pure X-ramp (dz/dcol = 10, dz/drow = 0) with non-square pixel (dx = 2.0, dy = 10.0).
        // True dz/dx = 10 / 2 = 5.0 -> slope = atan(5.0) ~= 78.69 deg, aspect = 270 deg (West).
        let x_ramp = vec![
            0.0, 10.0, 20.0,
            0.0, 10.0, 20.0,
            0.0, 10.0, 20.0,
        ];
        let (sx, _) = BandAlgorithm::Slope { buffer: 0, z: 1.0 }
            .apply(vec![x_ramp.clone()], false, 3, (2.0, 10.0))
            .unwrap();
        let (ax, _) = BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
            .apply(vec![x_ramp], false, 3, (2.0, 10.0))
            .unwrap();
        let kernel_sx = cogzilla_kernel::eval_dem_stencil(
            cogzilla_kernel::DemStencil3x3::cross(10.0, 0.0, 10.0, 20.0, 10.0),
            0.5,
            0.1,
            cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
        );
        assert!(
            (sx[0][4] - f64::from(kernel_sx)).abs() < 1e-4,
            "X-ramp non-square slope mismatch: got {}, expected {}",
            sx[0][4],
            kernel_sx
        );
        assert!((ax[0][4] - 270.0).abs() < 1e-4, "X-ramp aspect got {}", ax[0][4]);

        // Pure Y-ramp (dz/dcol = 0, dz/drow = 10) with non-square pixel (dx = 2.0, dy = 10.0).
        // True dz/dy = 10 / 10 = 1.0 -> slope = atan(1.0) = 45.0 deg, aspect = 0 deg (North).
        let y_ramp = vec![
            0.0, 0.0, 0.0,
            10.0, 10.0, 10.0,
            20.0, 20.0, 20.0,
        ];
        let (sy, _) = BandAlgorithm::Slope { buffer: 0, z: 1.0 }
            .apply(vec![y_ramp.clone()], false, 3, (2.0, 10.0))
            .unwrap();
        let (ay, _) = BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
            .apply(vec![y_ramp], false, 3, (2.0, 10.0))
            .unwrap();
        assert!((sy[0][4] - 45.0).abs() < 1e-4, "Y-ramp non-square slope got {}", sy[0][4]);
        assert!(ay[0][4].abs() < 1e-4, "Y-ramp aspect got {}", ay[0][4]);
    }

    #[test]
    fn bitonal_honors_custom_threshold_and_first_3_of_n_bands_919() {
        let def = crate::algorithms::lookup_algorithm("bitonal").unwrap();
        let custom = serde_json::json!({"threshold": 10.0});
        let alg = BandAlgorithm::from_checked_params(def, custom.as_object().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(alg, BandAlgorithm::BitonalThreshold { threshold: 10.0 });

        // 1 band with custom threshold (strict >)
        let (out, names) = alg.apply(vec![vec![9.9, 10.0, 10.1, f64::NAN]], false, 4, (1.0, 1.0)).unwrap();
        assert_eq!(names, ["bitonal"]);
        assert_eq!(out[0][..3], [0.0, 0.0, 255.0]);
        assert!(out[0][3].is_nan());

        // 4 bands (RGBA) -> uses first 3 bands luma, ignoring band 4
        let (out4, _) = alg
            .apply(
                vec![vec![5.0, 20.0], vec![5.0, 20.0], vec![5.0, 20.0], vec![999.0, 0.0]],
                false,
                2,
                (1.0, 1.0),
            )
            .unwrap();
        assert_eq!(out4[0], [0.0, 255.0]);

        // 2 bands -> error
        assert!(alg.apply(vec![vec![1.0], vec![2.0]], false, 1, (1.0, 1.0)).is_err());
    }

    #[test]
    fn tri_roughness_tpi_honor_normalize_and_radius_m_and_terrarium_names_919() {
        let spike = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
        let pixel = (10.0, 10.0);

        let tri_def = crate::algorithms::lookup_algorithm("tri").unwrap();
        let norm_json = serde_json::json!({"normalize": true});
        let tri_norm = BandAlgorithm::from_checked_params(tri_def, norm_json.as_object().unwrap())
            .unwrap()
            .unwrap();
        let (tri_raw, _) = BandAlgorithm::Tri.apply(vec![spike.clone()], false, 3, pixel).unwrap();
        let (tri_n, _) = tri_norm.apply(vec![spike.clone()], false, 3, pixel).unwrap();
        assert!((tri_n[0][4] - tri_raw[0][4] / 10.0).abs() < 1e-5);

        let rough_def = crate::algorithms::lookup_algorithm("roughness").unwrap();
        let rough_norm = BandAlgorithm::from_checked_params(rough_def, norm_json.as_object().unwrap())
            .unwrap()
            .unwrap();
        let (r_raw, _) = BandAlgorithm::Roughness.apply(vec![spike.clone()], false, 3, pixel).unwrap();
        let (r_n, _) = rough_norm.apply(vec![spike.clone()], false, 3, pixel).unwrap();
        assert!((r_n[0][4] - r_raw[0][4] / 10.0).abs() < 1e-5);

        let tpi_def = crate::algorithms::lookup_algorithm("tpi").unwrap();
        let tpi_norm = BandAlgorithm::from_checked_params(tpi_def, norm_json.as_object().unwrap())
            .unwrap()
            .unwrap();
        let (t_raw, _) = BandAlgorithm::Tpi { radius: 1 }.apply(vec![spike.clone()], false, 3, pixel).unwrap();
        let (t_n, _) = tpi_norm.apply(vec![spike], false, 3, pixel).unwrap();
        assert!((t_n[0][4] - t_raw[0][4] / 10.0).abs() < 1e-5);

        // Multi-scale TPI with radius_m and normalize
        let grid_5x5: Vec<f64> = (0..25).map(|i| if i == 12 { 50.0 } else { 10.0 }).collect();
        let tpi_rm_json = serde_json::json!({"radius_m": 20.0, "normalize": true});
        let tpi_rm = BandAlgorithm::from_checked_params(tpi_def, tpi_rm_json.as_object().unwrap())
            .unwrap()
            .unwrap();
        let (t_ms_raw, _) = BandAlgorithm::Tpi { radius: 2 }.apply(vec![grid_5x5.clone()], false, 5, pixel).unwrap();
        let (t_ms_norm, _) = tpi_rm.apply(vec![grid_5x5], false, 5, pixel).unwrap();
        // radius_m = 20m at dx = 10m -> resolved radius = 2, normalized by (2 * 10) = 20.0
        assert!((t_ms_norm[0][12] - t_ms_raw[0][12] / 20.0).abs() < 1e-5);

        // Terrarium band descriptions spelling fix
        let (_, terr_names) = BandAlgorithm::Terrarium.apply(vec![vec![100.0]], false, 1, (1.0, 1.0)).unwrap();
        assert_eq!(terr_names, ["terrarium_r", "terrarium_g", "terrarium_b"]);
    }
}
