use super::*;

/// What one feature's statistics need besides the feature.
/// One of rio-tiler's algorithms (titiler's `titiler.core.algorithm`) as it is applied to a
/// mosaic's bands for statistics, a pixel without a value being NaN in every band. Across the
/// bands, as numpy's masked arrays work them: `min`, `max`, `sum`, `mean`, `median`, and
/// `std` and `var` with one degree of freedom less, over the values a pixel has.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum BandAlgorithm {
    Min,
    Max,
    Sum,
    Mean,
    Median,
    Std,
    Var,
    /// ITU-R 601-2 luma of the first three bands, in the bands' own type.
    Grayscale,
    /// 255 where the luma (or the one band) is above 127, else 0; titiler takes no threshold.
    Bitonal,
    /// To bytes, the way numpy's `astype("uint8")` wraps: after `ceil` or `floor`, or as they are.
    Cast,
    Ceil,
    Floor,
    /// Mapzen's Terrarium encoding of the first band.
    Terrarium,
    /// Mapbox's Terrain-RGB encoding of the first band.
    TerrainRgb { interval: f64, baseval: f64 },
    /// titiler's hillshade of the first band: numpy's gradient in the grid's own pixels, as
    /// bytes. It looks at a pixel's neighbours, so the grid is read `buffer` pixels larger
    /// on every side and that border taken off after.
    Hillshade { azimuth: f64, altitude: f64, buffer: usize, z: f64 },
    /// 4-azimuth weighted multidirectional hillshade (`225°`, `270°`, `315°`, `360°`).
    MultidirectionalHillshade { altitude: f64, buffer: usize, z: f64 },
    /// Hypsometric terrain colormap fused with OKLab hillshade lightness modulation (3 RGB bands).
    ShadedRelief {
        azimuth: f64,
        altitude: f64,
        buffer: usize,
        z: f64,
        blend_intensity: f64,
        multidirectional: bool,
        minz: f64,
        maxz: f64,
        cast_shadows: bool,
        ambient_svf: f64,
        shadow_radius: usize,
        penumbra_deg: f64,
    },
    /// Degrees of slope of the first band, the gradient over the grid's pixel size, as float32.
    Slope { buffer: usize, z: f64 },
    /// Compass aspect in degrees `[0, 360)` of the first band, as float32 (NaN where flat).
    Aspect { buffer: usize, z: f64 },
    /// Surface curvature (`mean`, `profile`, `planform`, `tangential`, `gaussian`) in `m^-1`.
    Curvature {
        kind: cogzilla_raster::CurvatureKind,
        buffer: usize,
        z: f64,
    },
    /// Terrain Ruggedness Index (Riley 1999 / gdaldem TRI).
    Tri,
    /// Terrain roughness (`max_9 - min_9`).
    Roughness,
    /// Multi-scale Topographic Position Index (`z_c - mean(neighbors)` over radius `1..=32`).
    Tpi { radius: usize },
    /// Zaksek et al. (2011) horizontal-plane Sky-View Factor in `[0, 1]`.
    Svf { radius: usize, directions: usize, z: f64 },
    /// Yokoyama et al. (2002) positive/negative topographic openness in `[0°, 180°]`.
    Openness {
        kind: cogzilla_raster::OpennessKind,
        radius: usize,
        directions: usize,
        z: f64,
    },
    /// Ray-marched solar cast shadows in `[0, 1]` (`0=umbra, 1=sunlit`).
    Shadows {
        azimuth: f64,
        altitude: f64,
        radius: usize,
        z: f64,
        penumbra_deg: f64,
    },
    /// The first band rescaled from `minz..maxz` to 1..255 and coloured with `terrain`, black
    /// where `height % increment < thickness`.
    Contours { increment: f64, thickness: f64, minz: f64, maxz: f64 },
    /// Windowed SAR multiplicative speckle filter (`lee`, `gamma_map`) on buffered grid.
    Speckle(cogzilla_kernel::SpeckleAlgorithm),
    /// Lupton (2004) intensity-coupled `asinh` highlight-preserving 3-band RGB stretch.
    LuptonRgb { q: f32, stretch: f32, minimum: [f32; 3] },
    /// Multi-resolution pansharpening over `[R, G, B, PAN]` (`4` bands) or `[R, G, B, NIR, PAN]` (`5` bands).
    Pansharpen {
        method: cogzilla_kernel::PansharpenMethod,
        weights: Option<Vec<f32>>,
        hpm_ratio: Option<f32>,
    },
}

impl BandAlgorithm {
    /// The algorithm of that name with its `algorithm_params`, derived exhaustively from
    /// [`cogzilla_tiler::algorithms::ALGORITHMS`]. Returns `Ok(None)` only for an unknown name or
    /// `normalizedIndex` (handled as band math `(b2 - b1) / (b2 + b1)` by the caller), and an
    /// error when a parameter is outside TiTiler's pydantic bounds.
    pub(super) fn parse(name: &str, params: Option<&str>) -> Result<Option<Self>, String> {
        use cogzilla_tiler::algorithms::AlgorithmId;
        let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(name) else {
            return Ok(None);
        };
        let params: Value = params.and_then(|p| serde_json::from_str(p).ok()).unwrap_or(Value::Null);
        let empty = serde_json::Map::new();
        let params = params.as_object().unwrap_or(&empty);
        // TiTiler's models' checks, shared with every route that applies an algorithm; what
        // they take is then read as pydantic's lax mode reads it.
        crate::http::algorithm_params::check(def.name, params)?;
        let number = |key: &str, default: f64| crate::http::algorithm_params::number(params, key).unwrap_or(default);
        Ok(Some(match def.id {
            AlgorithmId::Min => Self::Min,
            AlgorithmId::Max => Self::Max,
            AlgorithmId::Sum => Self::Sum,
            AlgorithmId::Mean => Self::Mean,
            AlgorithmId::Median => Self::Median,
            AlgorithmId::Std => Self::Std,
            AlgorithmId::Var => Self::Var,
            AlgorithmId::Grayscale => Self::Grayscale,
            AlgorithmId::Bitonal => Self::Bitonal,
            AlgorithmId::Cast => Self::Cast,
            AlgorithmId::Ceil => Self::Ceil,
            AlgorithmId::Floor => Self::Floor,
            AlgorithmId::Terrarium => Self::Terrarium,
            AlgorithmId::TerrainRgb => {
                Self::TerrainRgb { interval: number("interval", 0.1), baseval: number("baseval", -10000.0) }
            }
            AlgorithmId::Hillshade => Self::Hillshade {
                azimuth: number("azimuth", 45.0),
                altitude: number("angle_altitude", 45.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::MultidirectionalHillshade => Self::MultidirectionalHillshade {
                altitude: number("altitude", 30.0).clamp(0.0, 90.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::ShadedRelief => Self::ShadedRelief {
                azimuth: number("azimuth", 45.0),
                altitude: number("angle_altitude", 45.0).clamp(-90.0, 90.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
                blend_intensity: number("blend_intensity", 0.6).clamp(0.0, 1.0),
                multidirectional: crate::http::algorithm_params::boolean(params, "multidirectional").unwrap_or(false),
                minz: number("minz", 0.0),
                maxz: number("maxz", 4000.0),
                cast_shadows: crate::http::algorithm_params::boolean(params, "cast_shadows").unwrap_or(false),
                ambient_svf: number("ambient_svf", 0.0).clamp(0.0, 1.0),
                shadow_radius: (number("shadow_radius", 32.0) as usize).clamp(8, 64),
                penumbra_deg: number("penumbra_deg", 0.53).clamp(0.0, 10.0),
            },
            AlgorithmId::Slope => Self::Slope {
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Aspect => Self::Aspect {
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Curvature => {
                let kind_str = crate::http::algorithm_params::string(params, "kind").unwrap_or("mean");
                let kind = cogzilla_raster::CurvatureKind::from_str_opt(kind_str)
                    .ok_or_else(|| format!("unknown curvature kind '{kind_str}'"))?;
                Self::Curvature {
                    kind,
                    buffer: number("buffer", 3.0) as usize,
                    z: number("z_exaggeration", 1.0),
                }
            }
            AlgorithmId::Tri => Self::Tri,
            AlgorithmId::Roughness => Self::Roughness,
            AlgorithmId::Tpi => Self::Tpi {
                radius: (number("radius", 1.0) as usize).clamp(1, 32),
            },
            AlgorithmId::Svf => Self::Svf {
                radius: (number("radius", 32.0) as usize).clamp(8, 64),
                directions: (number("directions", 8.0) as usize).clamp(4, 32),
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Openness => {
                let kind_str = crate::http::algorithm_params::string(params, "kind").unwrap_or("positive");
                let kind = cogzilla_raster::OpennessKind::from_str_opt(kind_str)
                    .ok_or_else(|| format!("unknown openness kind '{kind_str}'"))?;
                Self::Openness {
                    kind,
                    radius: (number("radius", 32.0) as usize).clamp(8, 64),
                    directions: (number("directions", 8.0) as usize).clamp(4, 32),
                    z: number("z_exaggeration", 1.0),
                }
            }
            AlgorithmId::Shadows => Self::Shadows {
                azimuth: number("azimuth", 315.0),
                altitude: crate::http::algorithm_params::number(params, "altitude")
                    .or_else(|| crate::http::algorithm_params::number(params, "angle_altitude"))
                    .unwrap_or(25.0)
                    .clamp(0.0, 90.0),
                radius: (number("radius", 32.0) as usize).clamp(8, 64),
                z: number("z_exaggeration", 1.0),
                penumbra_deg: number("penumbra_deg", 0.53).clamp(0.0, 10.0),
            },
            AlgorithmId::Contours => Self::Contours {
                increment: number("increment", 35.0),
                thickness: number("thickness", 1.0),
                minz: number("minz", -12000.0),
                maxz: number("maxz", 8000.0),
            },
            AlgorithmId::LuptonRgb => {
                let q = crate::http::algorithm_params::number(params, "q")
                    .or_else(|| crate::http::algorithm_params::number(params, "Q"))
                    .unwrap_or(8.0) as f32;
                let stretch = number("stretch", 0.5) as f32;
                let minimum = crate::http::algorithm_params::float3(params, "minimum")
                    .or_else(|| crate::http::algorithm_params::float3(params, "min"))
                    .unwrap_or([0.0; 3]);
                Self::LuptonRgb { q, stretch, minimum }
            }
            AlgorithmId::Pansharpen => {
                let method_str = crate::http::algorithm_params::string(params, "method").unwrap_or("brovey");
                let method = cogzilla_kernel::PansharpenMethod::from_str_opt(method_str)
                    .ok_or_else(|| format!("unknown pansharpen method '{method_str}'"))?;
                let weights = crate::http::algorithm_params::float_list(params, "weights");
                let hpm_ratio = if let Some(r) = crate::http::algorithm_params::number(params, "ratio") {
                    Some(r as f32)
                } else if let Some(s) = crate::http::algorithm_params::number(params, "sigma") {
                    let box_r = (1.732_050_8 * (s as f32) - 0.5).round().clamp(1.0, 16.0);
                    Some((box_r * 2.0).clamp(1.0, 32.0))
                } else {
                    None
                };
                Self::Pansharpen { method, weights, hpm_ratio }
            }
            // Handled out-of-band as `(b2 - b1) / (b2 + b1)` band math when `expression` is absent.
            AlgorithmId::NormalizedIndex => return Ok(None),
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let window = number("window", 7.0).clamp(3.0, 15.0) as u8;
                let looks = number("looks", 1.0).max(0.25) as f32;
                let to_db = crate::http::algorithm_params::boolean(params, "to_db").unwrap_or(false);
                Self::Speckle(
                    def.id
                        .to_speckle_algorithm(window, looks, to_db)
                        .expect("speckle AlgorithmId"),
                )
            }
            AlgorithmId::Isobands | AlgorithmId::Polygonize => {
                return Err(format!(
                    "algorithm '{}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)",
                    def.name
                ));
            }
        }))
    }

    /// The pixels read around the grid on every side, and taken off after.
    pub(super) fn buffer(&self) -> usize {
        match self {
            Self::Hillshade { buffer, .. }
            | Self::MultidirectionalHillshade { buffer, .. }
            | Self::ShadedRelief { buffer, .. }
            | Self::Slope { buffer, .. }
            | Self::Aspect { buffer, .. }
            | Self::Curvature { buffer, .. } => *buffer,
            Self::Speckle(alg) => alg.halo_pixels(),
            Self::Pansharpen { method: cogzilla_kernel::PansharpenMethod::Hpm, hpm_ratio, .. } => {
                let p = cogzilla_kernel::PansharpenParams::default()
                    .with_hpm_ratio(hpm_ratio.unwrap_or(2.0));
                cogzilla_kernel::PansharpenParams {
                    method: cogzilla_kernel::PansharpenMethod::Hpm,
                    ..p
                }
                .hpm_halo()
            }
            _ => 0,
        }
    }

    /// Whether a pixel's value comes from its neighbours too (`hillshade`, `slope`, `aspect`, `curvature`, `tri`, `roughness`, `tpi`, `lee`, `gamma_map`, ...).
    pub(super) fn looks_around(&self) -> bool {
        matches!(
            self,
            Self::Hillshade { .. }
                | Self::MultidirectionalHillshade { .. }
                | Self::ShadedRelief { .. }
                | Self::Slope { .. }
                | Self::Aspect { .. }
                | Self::Curvature { .. }
                | Self::Tri
                | Self::Roughness
                | Self::Tpi { .. }
                | Self::Svf { .. }
                | Self::Openness { .. }
                | Self::Shadows { .. }
                | Self::Speckle(_)
                | Self::Pansharpen { method: cogzilla_kernel::PansharpenMethod::Hpm, .. }
        )
    }

    /// Whether the algorithm operates in physical ground metres rather than raw CRS units.
    pub(super) fn uses_ground_meters(&self) -> bool {
        match self {
            Self::Curvature { .. }
            | Self::Svf { .. }
            | Self::Openness { .. }
            | Self::Shadows { .. } => true,
            Self::ShadedRelief {
                cast_shadows,
                ambient_svf,
                ..
            } => *cast_shadows || *ambient_svf > 0.0,
            _ => false,
        }
    }

    /// Whether the values are float32, as rio-tiler's statistics then count them.
    pub(super) fn float32(&self) -> bool {
        matches!(
            self,
            Self::Slope { .. }
                | Self::Aspect { .. }
                | Self::Curvature { .. }
                | Self::Tri
                | Self::Roughness
                | Self::Tpi { .. }
                | Self::Svf { .. }
                | Self::Openness { .. }
                | Self::Shadows { .. }
                | Self::Speckle(_)
        )
    }

    /// The bands after the algorithm, and their descriptions. `whole` says the bands hold
    /// their rasters' whole numbers, which `grayscale` brings its result back to.
    /// `width` is the grid's, and `pixel` the size of its pixels across and down.
    pub(super) fn apply(&self, bands: Vec<Vec<f64>>, whole: bool, width: usize, pixel: (f64, f64)) -> Result<(Vec<Vec<f64>>, Vec<String>), String> {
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
        let byte = |v: f64| if v.is_nan() { v } else { (v.trunc() as i64).rem_euclid(256) as f64 };
        // numpy: `a[0] * 299 / 1000 + a[1] * 587 / 1000 + a[2] * 114 / 1000`.
        let luma = |i: usize| bands[0][i] * 299.0 / 1000.0 + bands[1][i] * 587.0 / 1000.0 + bands[2][i] * 114.0 / 1000.0;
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
                    return Err(format!("Cannot apply `grayscale` algorithm on image with {n} bands."));
                }
                one((0..len).map(|i| if whole { luma(i).trunc() } else { luma(i) }).collect(), "grayscale")
            }
            Self::Bitonal => {
                let source: Vec<f64> = match n {
                    3 => (0..len).map(luma).collect(),
                    1 => bands[0].clone(),
                    _ => return Err(format!("Cannot apply `bitonal` algorithm on image with {n} bands.")),
                };
                one(source.into_iter().map(|v| if v.is_nan() { v } else if v > 127.0 { 255.0 } else { 0.0 }).collect(), "bitonal")
            }
            Self::Cast | Self::Ceil | Self::Floor => {
                let round = |v: f64| match self {
                    Self::Ceil => v.ceil(),
                    Self::Floor => v.floor(),
                    _ => v,
                };
                let out = bands.into_iter().map(|b| b.into_iter().map(|v| byte(round(v))).collect()).collect();
                Ok((out, Vec::new()))
            }
            Self::Terrarium => {
                let data: Vec<f64> = bands[0].iter().map(|v| (v + 32768.0).clamp(0.0, 65535.0)).collect();
                let r = data.iter().map(|d| byte(d / 256.0)).collect();
                let g = data.iter().map(|d| byte(d % 256.0)).collect();
                let b = data.iter().map(|d| byte((d * 256.0) % 256.0)).collect();
                Ok((vec![r, g, b], ["terranium_r", "terranium_g", "terranium_b"].map(String::from).to_vec()))
            }
            Self::TerrainRgb { interval, baseval } => {
                // numpy's `around` rounds half to even.
                let data: Vec<f64> = bands[0].iter().map(|v| ((v - baseval) / interval).round_ties_even()).collect();
                let (lo, hi) = data.iter().filter(|v| !v.is_nan()).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
                if hi - lo > 256f64.powi(3) {
                    return Err(format!("Data of {} larger than 256 ** 3", hi - lo));
                }
                let part = |shift: u32| data.iter().map(|d| if d.is_nan() { *d } else { f64::from(((*d as i32) >> shift) & 0xFF) }).collect();
                Ok((vec![part(16), part(8), part(0)], ["terrain_r", "terrain_g", "terrain_b"].map(String::from).to_vec()))
            }
            Self::Hillshade { azimuth, altitude, buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let (azimuth, altitude) = ((360.0 - azimuth).to_radians(), altitude.to_radians());
                let shaded: Vec<f64> = down
                    .iter()
                    .zip(&across)
                    .map(|(x, y)| {
                        let (x, y) = (x * z, y * z);
                        let slope = std::f64::consts::FRAC_PI_2 - (x * x + y * y).sqrt().atan();
                        let aspect = (-x).atan2(y);
                        let shade = altitude.sin() * slope.sin() + altitude.cos() * slope.cos() * (azimuth - aspect).cos();
                        let v = 255.0 * (shade + 1.0) / 2.0;
                        if v < 0.0 { 0.0 } else { v.trunc() }
                    })
                    .collect();
                one(crop(shaded, width, height, *buffer), "hillshade")
            }
            Self::MultidirectionalHillshade { altitude, buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let alt = altitude.to_radians();
                let (sin_alt, cos_alt) = (alt.sin(), alt.cos());
                let shaded: Vec<f64> = down
                    .iter()
                    .zip(&across)
                    .map(|(gy, gx)| {
                        let nx = -gx * z;
                        let ny = gy * z;
                        let r_sq = nx * nx + ny * ny;
                        if !r_sq.is_finite() {
                            return f64::NAN;
                        }
                        let weighted_p = if r_sq > 1e-24 {
                            let s2 = std::f64::consts::FRAC_1_SQRT_2;
                            let inv_r_sq = 1.0 / r_sq;
                            let p0 = -s2 * (nx + ny);
                            let p1 = -nx;
                            let p2 = s2 * (ny - nx);
                            let p3 = ny;
                            let w0 = 1.0 - p0 * p0 * inv_r_sq;
                            let w1 = 1.0 - p1 * p1 * inv_r_sq;
                            let w2 = 1.0 - p2 * p2 * inv_r_sq;
                            let w3 = 1.0 - p3 * p3 * inv_r_sq;
                            0.5 * (w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3)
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
                    return Err("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into());
                }
                let lut = &ColormapName::from_str_opt("terrain").ok_or("no terrain colour map")?.lut().rgb;
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(*minz as f32, *maxz as f32);
                let alg = cogzilla_kernel::DemAlgorithm::ShadedRelief {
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
                let mut r_plane = Vec::with_capacity(len);
                let mut g_plane = Vec::with_capacity(len);
                let mut b_plane = Vec::with_capacity(len);
                if alg.uses_horizon_lighting() {
                    let r = alg.halo_pixels().max(1) as usize;
                    let padded = pad_f64_to_f32(plane, width, height, r);
                    let dx_m = pixel.0.abs().max(1e-9) as f32;
                    let dy_m = pixel.1.abs().max(1e-9) as f32;
                    let rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                        &padded,
                        width,
                        height,
                        r,
                        dx_m,
                        dy_m,
                        *minz as f32,
                        inv,
                        lut,
                        None,
                        alg,
                        false,
                    );
                    for px in rgba {
                        if px[3] == 0 {
                            r_plane.push(f64::NAN);
                            g_plane.push(f64::NAN);
                            b_plane.push(f64::NAN);
                        } else {
                            r_plane.push(f64::from(px[0]));
                            g_plane.push(f64::from(px[1]));
                            b_plane.push(f64::from(px[2]));
                        }
                    }
                } else {
                    let at_opt = |r: isize, c: isize| -> f32 {
                        if r >= 0 && r < height as isize && c >= 0 && c < width as isize {
                            plane[r as usize * width + c as usize] as f32
                        } else {
                            f32::NAN
                        }
                    };
                    for r in 0..height as isize {
                        for c in 0..width as isize {
                            let px = cogzilla_kernel::eval_shaded_relief_pixel(
                                at_opt(r - 1, c),
                                at_opt(r, c - 1),
                                at_opt(r, c),
                                at_opt(r, c + 1),
                                at_opt(r + 1, c),
                                *minz as f32,
                                inv,
                                lut,
                                None,
                                alg,
                            );
                            if px[3] == 0 {
                                r_plane.push(f64::NAN);
                                g_plane.push(f64::NAN);
                                b_plane.push(f64::NAN);
                            } else {
                                r_plane.push(f64::from(px[0]));
                                g_plane.push(f64::from(px[1]));
                                b_plane.push(f64::from(px[2]));
                            }
                        }
                    }
                }
                Ok((
                    vec![
                        crop(r_plane, width, height, *buffer),
                        crop(g_plane, width, height, *buffer),
                        crop(b_plane, width, height, *buffer),
                    ],
                    ["shaded_relief_r", "shaded_relief_g", "shaded_relief_b"].map(String::from).to_vec(),
                ))
            }
            Self::Slope { buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let slope: Vec<f64> = down
                    .iter()
                    .zip(&across)
                    .map(|(x, y)| {
                        let (dx, dy) = (x * z / pixel.0, y * z / pixel.1);
                        f64::from((dx * dx + dy * dy).sqrt().atan().to_degrees() as f32)
                    })
                    .collect();
                one(crop(slope, width, height, *buffer), "slope")
            }
            Self::Aspect { buffer, z } => {
                let (down, across) = gradient(&bands[0], width, height)?;
                let aspect: Vec<f64> = down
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
                let curv = eval_dem_3x3_f64(
                    &bands[0],
                    width,
                    height,
                    inv_dx,
                    inv_dy,
                    cogzilla_raster::DemAlgorithm::Curvature {
                        kind: *kind,
                        z_factor: *z as f32,
                    },
                );
                one(crop(curv, width, height, *buffer), "curvature")
            }
            Self::Tri | Self::Roughness | Self::Tpi { radius: 1 } => {
                let (alg, label) = match self {
                    Self::Tri => (cogzilla_raster::DemAlgorithm::Tri { normalize: false }, "tri"),
                    Self::Roughness => (
                        cogzilla_raster::DemAlgorithm::Roughness { normalize: false },
                        "roughness",
                    ),
                    _ => (
                        cogzilla_raster::DemAlgorithm::Tpi {
                            radius: 1,
                            radius_m: None,
                            normalize: false,
                        },
                        "tpi",
                    ),
                };
                one(eval_dem_3x3_f64(&bands[0], width, height, 1.0, 1.0, alg), label)
            }
            Self::Tpi { radius } => {
                let r = *radius;
                let padded = pad_f64_to_f32(&bands[0], width, height, r);
                let out_f32 = cogzilla_kernel::eval_tpi_windowed(&padded, width, height, r);
                one(f32_plane_to_f64(out_f32), "tpi")
            }
            Self::Svf { radius, directions, z } => {
                let r = (*radius).clamp(8, 64);
                one(
                    eval_horizon_f64(
                        &bands[0],
                        width,
                        height,
                        r,
                        pixel,
                        cogzilla_raster::DemAlgorithm::Svf {
                            radius: r as u8,
                            directions: (*directions).clamp(4, 32) as u8,
                            z_factor: *z as f32,
                        },
                    ),
                    "svf",
                )
            }
            Self::Openness { kind, radius, directions, z } => {
                let r = (*radius).clamp(8, 64);
                one(
                    eval_horizon_f64(
                        &bands[0],
                        width,
                        height,
                        r,
                        pixel,
                        cogzilla_raster::DemAlgorithm::Openness {
                            kind: *kind,
                            radius: r as u8,
                            directions: (*directions).clamp(4, 32) as u8,
                            z_factor: *z as f32,
                        },
                    ),
                    "openness",
                )
            }
            Self::Shadows { azimuth, altitude, radius, z, penumbra_deg } => {
                let r = (*radius).clamp(8, 64);
                one(
                    eval_horizon_f64(
                        &bands[0],
                        width,
                        height,
                        r,
                        pixel,
                        cogzilla_raster::DemAlgorithm::Shadows {
                            azimuth_deg: *azimuth as f32,
                            altitude_deg: *altitude as f32,
                            radius: r as u8,
                            z_factor: *z as f32,
                            penumbra_deg: *penumbra_deg as f32,
                        },
                    ),
                    "shadows",
                )
            }
            Self::Contours { increment, thickness, minz, maxz } => {
                if n != 1 {
                    // rio-tiler's `apply_cmap`.
                    return Err("Source data must be 1 band".into());
                }
                let lut = &ColormapName::from_str_opt("terrain").ok_or("no terrain colour map")?.lut().rgb;
                let mut out: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(len)).collect();
                for v in &bands[0] {
                    let rgb = if v.is_nan() {
                        [f64::NAN; 3]
                    } else if v.rem_euclid(*increment) < *thickness {
                        [0.0; 3]
                    } else {
                        // rio-tiler's linear_rescale, then `astype("uint8")`.
                        let at = ((v.clamp(*minz, *maxz) - minz) / (maxz - minz) * 254.0 + 1.0).trunc();
                        let c = lut[(at as i64).rem_euclid(256) as usize];
                        c.map(f64::from)
                    };
                    for (band, value) in out.iter_mut().zip(rgb) {
                        band.push(value);
                    }
                }
                Ok((out, ["contours_r", "contours_g", "contours_b"].map(String::from).to_vec()))
            }
            Self::Speckle(alg) => {
                let buf = alg.halo_pixels();
                let out: Vec<Vec<f64>> = bands
                    .into_iter()
                    .map(|band| {
                        cogzilla_kernel::speckle_filter_plane_f64_cropped(
                            &band, width, height, buf, *alg,
                        )
                    })
                    .collect();
                Ok((out, Vec::new()))
            }
            Self::LuptonRgb { q, stretch, minimum } => {
                if n < 3 {
                    return Err(format!("Cannot apply `lupton_rgb` algorithm on image with {n} bands (requires 3)."));
                }
                let p = cogzilla_kernel::LuptonParams {
                    q: *q,
                    stretch: *stretch,
                    minimum: *minimum,
                };
                let mut out: Vec<Vec<f64>> = (0..3).map(|_| Vec::with_capacity(len)).collect();
                for i in 0..len {
                    let (r, g, b) = (bands[0][i], bands[1][i], bands[2][i]);
                    if r.is_nan() && g.is_nan() && b.is_nan() {
                        for band in &mut out {
                            band.push(f64::NAN);
                        }
                    } else {
                        let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_f32(
                            if r.is_nan() { 0.0 } else { r as f32 },
                            if g.is_nan() { 0.0 } else { g as f32 },
                            if b.is_nan() { 0.0 } else { b as f32 },
                            &p,
                        );
                        out[0].push(f64::from(ru));
                        out[1].push(f64::from(gu));
                        out[2].push(f64::from(bu));
                    }
                }
                Ok((out, ["lupton_r", "lupton_g", "lupton_b"].map(String::from).to_vec()))
            }
            Self::Pansharpen { method, weights, hpm_ratio } => {
                if n != 4 && n != 5 {
                    return Err(format!("pansharpen requires 4 or 5 bands (got {n})"));
                }
                let has_nir = n == 5;
                let mut params = cogzilla_kernel::PansharpenParams::from_weights(*method, weights.as_deref(), has_nir)?;
                if let Some(r) = *hpm_ratio {
                    params = params.with_hpm_ratio(r);
                }
                if *method == cogzilla_kernel::PansharpenMethod::Hpm {
                    let halo = params.hpm_halo();
                    let out_w = width.saturating_sub(2 * halo);
                    let out_h = height.saturating_sub(2 * halo);
                    let crop_f32 = |band: &[f64]| -> Vec<f32> {
                        let mut out = Vec::with_capacity(out_w * out_h);
                        for y in halo..halo + out_h {
                            let row = y * width;
                            for x in halo..halo + out_w {
                                out.push(band[row + x] as f32);
                            }
                        }
                        out
                    };
                    let r_ms = crop_f32(&bands[0]);
                    let g_ms = crop_f32(&bands[1]);
                    let b_ms = crop_f32(&bands[2]);
                    let nir_ms = has_nir.then(|| crop_f32(&bands[3]));
                    let pan_pad: Vec<f32> = bands[n - 1].iter().map(|&v| v as f32).collect();
                    let out_len = out_w * out_h;
                    let (mut ro, mut go, mut bo) = (
                        vec![f32::NAN; out_len],
                        vec![f32::NAN; out_len],
                        vec![f32::NAN; out_len],
                    );
                    cogzilla_kernel::pansharpen_hpm_strip(
                        &r_ms,
                        &g_ms,
                        &b_ms,
                        nir_ms.as_deref(),
                        &pan_pad,
                        out_w,
                        out_h,
                        halo,
                        &params,
                        &mut ro,
                        &mut go,
                        &mut bo,
                    );
                    return Ok((
                        vec![
                            ro.into_iter().map(f64::from).collect(),
                            go.into_iter().map(f64::from).collect(),
                            bo.into_iter().map(f64::from).collect(),
                        ],
                        ["pansharpen_r", "pansharpen_g", "pansharpen_b"].map(String::from).to_vec(),
                    ));
                }
                let mut r_out = vec![f64::NAN; len];
                let mut g_out = vec![f64::NAN; len];
                let mut b_out = vec![f64::NAN; len];
                for i in 0..len {
                    let nir = if has_nir { Some(bands[3][i] as f32) } else { None };
                    let pan = bands[n - 1][i] as f32;
                    let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                        bands[0][i] as f32,
                        bands[1][i] as f32,
                        bands[2][i] as f32,
                        nir,
                        pan,
                        &params,
                    );
                    r_out[i] = f64::from(ro);
                    g_out[i] = f64::from(go);
                    b_out[i] = f64::from(bo);
                }
                Ok((
                    vec![r_out, g_out, b_out],
                    ["pansharpen_r", "pansharpen_g", "pansharpen_b"].map(String::from).to_vec(),
                ))
            }
        }
    }
}

/// numpy's `gradient` of a `width` x `height` plane, down the rows and then across the
/// columns: half the difference of the two neighbours inside, the difference with the one
/// neighbour on an edge. A neighbour without a value leaves none, as numpy's masked arrays do.
pub(super) fn gradient(plane: &[f64], width: usize, height: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if width < 2 || height < 2 {
        return Err("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into());
    }
    let at = |r: usize, c: usize| plane[r * width + c];
    let mut down = vec![0.0; width * height];
    let mut across = vec![0.0; width * height];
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
pub(super) fn crop(plane: Vec<f64>, width: usize, height: usize, buffer: usize) -> Vec<f64> {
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
        let rm = r.saturating_sub(1);
        let rp = (r + 1).min(height.saturating_sub(1));
        for c in 0..width {
            let cm = c.saturating_sub(1);
            let cp = (c + 1).min(width.saturating_sub(1));
            let stencil = cogzilla_kernel::DemStencil3x3::new(
                at(rm, cm, r > 0 && c > 0),
                at(rm, c, r > 0),
                at(rm, cp, r > 0 && c + 1 < width),
                at(r, cm, c > 0),
                src[r * width + c] as f32,
                at(r, cp, c + 1 < width),
                at(rp, cm, r + 1 < height && c > 0),
                at(rp, c, r + 1 < height),
                at(rp, cp, r + 1 < height && c + 1 < width),
            );
            let v = cogzilla_kernel::eval_dem_stencil(stencil, inv_dx, inv_dy, alg);
            out[r * width + c] = if v.is_nan() { f64::NAN } else { f64::from(v) };
        }
    }
    out
}

fn eval_horizon_f64(
    src: &[f64],
    width: usize,
    height: usize,
    r: usize,
    pixel: (f64, f64),
    alg: cogzilla_raster::DemAlgorithm,
) -> Vec<f64> {
    let padded = pad_f64_to_f32(src, width, height, r);
    let out_f32 = cogzilla_kernel::eval_horizon_plane(
        &padded,
        width,
        height,
        r,
        pixel.0.abs().max(1e-9) as f32,
        pixel.1.abs().max(1e-9) as f32,
        alg,
    );
    f32_plane_to_f64(out_f32)
}

