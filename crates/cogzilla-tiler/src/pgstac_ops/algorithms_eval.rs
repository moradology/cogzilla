//! Evaluation of [`BandAlgorithm`] over `f64` raster planes.

use cogzilla_kernel::{DemAlgorithm, PansharpenMethod, PansharpenParams};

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
                    if values.is_empty() {
                        f64::NAN
                    } else {
                        f(&mut values)
                    }
                })
                .collect()
        };
        let one = |plane: Vec<f64>, name: &str| Ok((vec![plane], vec![name.to_string()]));
        let rgb_names = |a: &str, b: &str, c: &str| vec![a.into(), b.into(), c.into()];
        let byte = |v: f64| {
            if v.is_nan() {
                v
            } else {
                (v.trunc() as i64).rem_euclid(256) as f64
            }
        };
        let luma = |i: usize| bands[0][i] * 0.299 + bands[1][i] * 0.587 + bands[2][i] * 0.114;

        match self {
            Self::Min => one(
                across(&|v| v.iter().copied().fold(f64::INFINITY, f64::min)),
                "min",
            ),
            Self::Max => one(
                across(&|v| v.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                "max",
            ),
            Self::Sum => one(across(&|v| v.iter().sum()), "sum"),
            Self::Mean => one(across(&|v| v.iter().sum::<f64>() / v.len() as f64), "mean"),
            Self::Median => one(
                across(&|v| {
                    v.sort_by(f64::total_cmp);
                    let m = v.len() / 2;
                    if v.len() % 2 == 1 {
                        v[m]
                    } else {
                        (v[m - 1] + v[m]) / 2.0
                    }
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
                one(
                    (0..len)
                        .map(|i| if whole { luma(i).trunc() } else { luma(i) })
                        .collect(),
                    "grayscale",
                )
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
                        .map(|v| {
                            if v.is_nan() {
                                v
                            } else if v > threshold {
                                255.0
                            } else {
                                0.0
                            }
                        })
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
                Ok((
                    bands
                        .into_iter()
                        .map(|b| b.into_iter().map(|v| byte(round(v))).collect())
                        .collect(),
                    Vec::new(),
                ))
            }
            Self::Terrarium => {
                let data: Vec<f64> = bands[0]
                    .iter()
                    .map(|v| (v + 32768.0).clamp(0.0, 65535.0))
                    .collect();
                let planes = vec![
                    data.iter().map(|d| byte(d / 256.0)).collect(),
                    data.iter().map(|d| byte(d % 256.0)).collect(),
                    data.iter().map(|d| byte((d * 256.0) % 256.0)).collect(),
                ];
                Ok((
                    planes,
                    rgb_names("terrarium_r", "terrarium_g", "terrarium_b"),
                ))
            }
            Self::TerrainRgb { interval, baseval } => {
                let data: Vec<f64> = bands[0]
                    .iter()
                    .map(|v| ((v - baseval) / interval).round_ties_even())
                    .collect();
                let (lo, hi) = data
                    .iter()
                    .filter(|v| !v.is_nan())
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                        (l.min(*v), h.max(*v))
                    });
                if hi - lo > 256f64.powi(3) {
                    return Err(TilerError::BadRequest(format!(
                        "Data of {} larger than 256 ** 3",
                        hi - lo
                    )));
                }
                let part = |shift: u32| {
                    data.iter()
                        .map(|d| {
                            if d.is_nan() {
                                *d
                            } else {
                                f64::from(((*d as i32) >> shift) & 0xFF)
                            }
                        })
                        .collect()
                };
                Ok((
                    vec![part(16), part(8), part(0)],
                    rgb_names("terrain_r", "terrain_g", "terrain_b"),
                ))
            }
            Self::Hillshade {
                azimuth,
                altitude,
                buffer,
                z,
            } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let (az, alt) = ((360.0 - azimuth).to_radians(), altitude.to_radians());
                let shaded = down
                    .iter()
                    .zip(&across)
                    .map(|(x, y)| {
                        let (x, y) = (x * z, y * z);
                        let slope = std::f64::consts::FRAC_PI_2 - (x * x + y * y).sqrt().atan();
                        let shade = alt.sin() * slope.sin()
                            + alt.cos() * slope.cos() * (az - (-x).atan2(y)).cos();
                        let v = 255.0 * (shade + 1.0) / 2.0;
                        if v < 0.0 { 0.0 } else { v.trunc() }
                    })
                    .collect();
                one(crop(shaded, width, height, *buffer), "hillshade")
            }
            Self::MultidirectionalHillshade {
                altitude,
                buffer,
                z,
            } => {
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
                one(
                    crop(shaded, width, height, *buffer),
                    "multidirectional_hillshade",
                )
            }
            Self::ShadedRelief {
                azimuth,
                altitude,
                buffer,
                z,
                blend_intensity,
                multidirectional,
                minz,
                maxz,
                cast_shadows,
                ambient_svf,
                shadow_radius,
                penumbra_deg,
            } => {
                if width < 2 || height < 2 {
                    return Err(TilerError::BadRequest(
                        "Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into(),
                    ));
                }
                let lut = &cogzilla_kernel::parse_catalog_name("terrain")
                    .ok_or_else(|| TilerError::BadRequest("no terrain colour map".into()))?
                    .lut()
                    .rgb();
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
                let sr_style = cogzilla_kernel::ShadedReliefStyle {
                    min_val: *minz as f32,
                    inv_range: inv,
                    lut_rgb: lut,
                    custom: None,
                    alg,
                };
                let (padded, halo) = if alg.uses_horizon_lighting() {
                    let r = alg.halo_pixels().max(1) as usize;
                    (pad_f64_to_f32(&bands[0], width, height, r), r)
                } else {
                    (bands[0].iter().map(|&v| v as f32).collect(), 0)
                };
                let rgba = cogzilla_kernel::eval_shaded_relief_plane(
                    &padded,
                    cogzilla_kernel::DemPlaneGrid {
                        w: width,
                        h: height,
                        halo,
                        dx_m: pixel.0.abs().max(1e-9) as f32,
                        dy_m: pixel.1.abs().max(1e-9) as f32,
                    },
                    sr_style,
                );
                let mut out = [
                    Vec::with_capacity(len),
                    Vec::with_capacity(len),
                    Vec::with_capacity(len),
                ];
                for px in rgba {
                    let vals = if px[3] == 0 {
                        [f64::NAN; 3]
                    } else {
                        [px[0], px[1], px[2]].map(f64::from)
                    };
                    for (dst, v) in out.iter_mut().zip(vals) {
                        dst.push(v);
                    }
                }
                let planes = out
                    .into_iter()
                    .map(|p| crop(p, width, height, *buffer))
                    .collect();
                Ok((
                    planes,
                    rgb_names("shaded_relief_r", "shaded_relief_g", "shaded_relief_b"),
                ))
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
                        if !dx.is_finite()
                            || !dy.is_finite()
                            || (dx.abs() < 1e-12 && dy.abs() < 1e-12)
                        {
                            f64::NAN
                        } else {
                            f64::from((-dx).atan2(dy).to_degrees().rem_euclid(360.0) as f32)
                        }
                    })
                    .collect();
                one(crop(aspect, width, height, *buffer), "aspect")
            }
            Self::Curvature { .. }
            | Self::Tri
            | Self::TriNormalized
            | Self::Roughness
            | Self::RoughnessNormalized
            | Self::Tpi { .. }
            | Self::TpiScaled { .. }
            | Self::Svf { .. }
            | Self::Openness { .. }
            | Self::Shadows { .. } => {
                let Some((algorithm, buffer, name)) = self.as_kernel_dem() else {
                    unreachable!()
                };
                let halo = if algorithm.is_horizon() {
                    algorithm.halo_pixels() as usize
                } else {
                    0
                };
                let plane = eval_dem_f64(&bands[0], width, height, pixel, halo, algorithm);
                one(crop(plane, width, height, buffer), name)
            }
            Self::Contours {
                increment,
                thickness,
                minz,
                maxz,
            } => {
                if n != 1 {
                    return Err(TilerError::BadRequest("Source data must be 1 band".into()));
                }
                if !minz.is_finite() || !maxz.is_finite() || minz >= maxz {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour bounds: minz ({minz}) must be finite and < maxz ({maxz})"
                    )));
                }
                let lut = &cogzilla_kernel::parse_catalog_name("terrain")
                    .ok_or_else(|| TilerError::BadRequest("no terrain colour map".into()))?
                    .lut()
                    .rgb();
                let mut out: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(len)).collect();
                for v in &bands[0] {
                    let rgb = if v.is_nan() {
                        [f64::NAN; 3]
                    } else if v.rem_euclid(*increment) < *thickness {
                        [0.0; 3]
                    } else {
                        let at =
                            ((v.clamp(*minz, *maxz) - minz) / (maxz - minz) * 254.0 + 1.0).trunc();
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
                    .map(|band| {
                        cogzilla_kernel::speckle_filter_plane_f64_cropped(
                            &band, width, height, buf, *alg,
                        )
                    })
                    .collect();
                Ok((out, Vec::new()))
            }
            Self::LuptonRgb {
                q,
                stretch,
                minimum,
            } => {
                if n < 3 {
                    return Err(TilerError::BadRequest(format!(
                        "Cannot apply `lupton_rgb` algorithm on image with {n} bands (requires 3)."
                    )));
                }
                let p = cogzilla_kernel::LuptonParams {
                    q: *q,
                    stretch: *stretch,
                    minimum: *minimum,
                };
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
                        )
                        .map(f64::from)
                    };
                    for (band, v) in out.iter_mut().zip(vals) {
                        band.push(v);
                    }
                }
                Ok((out, rgb_names("lupton_r", "lupton_g", "lupton_b")))
            }
            Self::Pansharpen {
                method,
                weights,
                hpm_ratio,
            } => {
                if n != 4 && n != 5 {
                    return Err(TilerError::BadRequest(format!(
                        "pansharpen requires 4 or 5 bands (got {n})"
                    )));
                }
                let has_nir = n == 5;
                let mut params =
                    PansharpenParams::from_weights(*method, weights.as_deref(), has_nir)
                        .map_err(TilerError::BadRequest)?;
                if let Some(r) = *hpm_ratio {
                    params = params.with_hpm_ratio(r);
                }
                let names = rgb_names("pansharpen_r", "pansharpen_g", "pansharpen_b");
                if *method == PansharpenMethod::Hpm {
                    let halo = params.hpm_halo();
                    let (out_w, out_h) = (
                        width.saturating_sub(2 * halo),
                        height.saturating_sub(2 * halo),
                    );
                    let crop_f32 = |band: Vec<f64>| {
                        crop(band, width, height, halo)
                            .into_iter()
                            .map(|v| v as f32)
                            .collect::<Vec<_>>()
                    };
                    let mut it = bands.into_iter();
                    let (Some(r), Some(g), Some(b)) = (it.next(), it.next(), it.next()) else {
                        return Err(TilerError::BadRequest(format!(
                            "pansharpen requires 4 or 5 bands (got {n})"
                        )));
                    };
                    let (r_ms, g_ms, b_ms) = (crop_f32(r), crop_f32(g), crop_f32(b));
                    let nir_ms = if has_nir {
                        let Some(nir) = it.next() else {
                            return Err(TilerError::BadRequest(format!(
                                "pansharpen requires 5 bands (got {n})"
                            )));
                        };
                        Some(crop_f32(nir))
                    } else {
                        None
                    };
                    let Some(pan) = it.next() else {
                        return Err(TilerError::BadRequest(format!(
                            "pansharpen requires 4 or 5 bands (got {n})"
                        )));
                    };
                    let pan_pad: Vec<f32> = pan.into_iter().map(|v| v as f32).collect();
                    let (mut ro, mut go, mut bo) = (
                        vec![f32::NAN; out_w * out_h],
                        vec![f32::NAN; out_w * out_h],
                        vec![f32::NAN; out_w * out_h],
                    );
                    cogzilla_kernel::pansharpen_hpm_strip(
                        [&r_ms, &g_ms, &b_ms],
                        nir_ms.as_deref(),
                        &pan_pad,
                        (out_w, out_h, halo),
                        &params,
                        [&mut ro, &mut go, &mut bo],
                    );
                    return Ok((
                        vec![
                            f32_plane_to_f64(ro),
                            f32_plane_to_f64(go),
                            f32_plane_to_f64(bo),
                        ],
                        names,
                    ));
                }
                let (mut r_out, mut g_out, mut b_out) = (
                    vec![f64::NAN; len],
                    vec![f64::NAN; len],
                    vec![f64::NAN; len],
                );
                for i in 0..len {
                    let nir = has_nir.then(|| bands[3][i] as f32);
                    let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                        bands[0][i] as f32,
                        bands[1][i] as f32,
                        bands[2][i] as f32,
                        nir,
                        bands[n - 1][i] as f32,
                        &params,
                    );
                    (r_out[i], g_out[i], b_out[i]) = (f64::from(ro), f64::from(go), f64::from(bo));
                }
                Ok((vec![r_out, g_out, b_out], names))
            }
        }
    }
}

/// numpy's `gradient` of a `width` x `height` plane, down the rows and then across the columns.
pub fn gradient(
    plane: &[f64],
    width: usize,
    height: usize,
) -> Result<(Vec<f64>, Vec<f64>), TilerError> {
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
    let (w, h) = (
        width.saturating_sub(2 * buffer),
        height.saturating_sub(2 * buffer),
    );
    (0..h)
        .flat_map(|r| plane[(r + buffer) * width + buffer..][..w].to_vec())
        .collect()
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
    src.into_iter()
        .map(|v| if v.is_nan() { f64::NAN } else { f64::from(v) })
        .collect()
}

fn eval_dem_f64(
    src: &[f64],
    width: usize,
    height: usize,
    pixel: (f64, f64),
    halo: usize,
    alg: cogzilla_raster::DemAlgorithm,
) -> Vec<f64> {
    let padded = if halo > 0 {
        pad_f64_to_f32(src, width, height, halo)
    } else {
        src.iter().map(|&v| v as f32).collect()
    };
    let out_f32 = cogzilla_kernel::eval_dem_scalar_plane(
        &padded,
        cogzilla_kernel::DemPlaneGrid {
            w: width,
            h: height,
            halo,
            dx_m: pixel.0.abs().max(1e-9) as f32,
            dy_m: pixel.1.abs().max(1e-9) as f32,
        },
        alg,
    );
    f32_plane_to_f64(out_f32)
}

#[cfg(test)]
mod tests;
