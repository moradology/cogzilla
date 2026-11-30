//! Pure [`RenderStyle`] builder and algorithm-over-expression composition.

use std::sync::OnceLock;

use cogzilla_io::SyncMap;
use cogzilla_kernel::{ColormapName, ExprProgram, ResampleMode, SpectralExpr};
use cogzilla_raster::{ComplexMode, SampleType};

use crate::algorithms::{AlgorithmId, AlgorithmKind, DemParams, lookup_algorithm, resolve_dem_spec};
use crate::array_type::ArrayRule;
use crate::error::TilerError;
use crate::helpers::default_rescale_for_dtype;
use crate::plan::RenderStyle;
use crate::stac::server_helpers::expression_parts;

use super::{algorithm_math, algorithm_params};

/// Maximum number of cached compiled [`ExprProgram`] entries per budget tier.
const MAX_EXPR_CACHE_ENTRIES: usize = 512;

static EXPR_DEFAULT_CACHE: OnceLock<SyncMap<String, ExprProgram>> = OnceLock::new();
static EXPR_BUDGET_CACHE: OnceLock<SyncMap<(usize, String), ExprProgram>> = OnceLock::new();

/// Compile `expr` with `max_ops`, reusing a bounded process-wide cache of compiled
/// [`ExprProgram`]s so repeated tile requests skip lexing, parsing, and VM lowering.
fn compile_expr_cached(expr: &str, max_ops: usize) -> Result<ExprProgram, TilerError> {
    let effective_max_ops = max_ops.max(ExprProgram::MAX_OPS);
    if effective_max_ops == ExprProgram::MAX_OPS {
        let cache = EXPR_DEFAULT_CACHE.get_or_init(SyncMap::new);
        if let Some(prog) = cache.get_cloned(expr) {
            return Ok(prog);
        }
        let prog = ExprProgram::compile(expr).map_err(TilerError::BadRequest)?;
        if cache.len() >= MAX_EXPR_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(expr.to_owned(), prog.clone());
        return Ok(prog);
    }
    let cache = EXPR_BUDGET_CACHE.get_or_init(SyncMap::new);
    let key = (effective_max_ops, expr.to_owned());
    if let Some(prog) = cache.get_cloned(&key) {
        return Ok(prog);
    }
    let prog = ExprProgram::compile_with_limit(expr, effective_max_ops)
        .map_err(TilerError::BadRequest)?;
    if cache.len() >= MAX_EXPR_CACHE_ENTRIES {
        cache.clear();
    }
    cache.insert(key, prog.clone());
    Ok(prog)
}

/// Query parameters consumed by [`build_band_request`] and [`compose_algorithm_over_expression`].
#[derive(Debug, Clone)]
pub struct BandQuery {
    pub bidx: Vec<u16>,
    pub expr_raw: Option<String>,
    pub expr_op_budget: usize,
    pub algorithm: Option<String>,
    pub algorithm_params: Option<serde_json::Map<String, serde_json::Value>>,
    pub cast_dtype: Option<String>,
    pub threshold: f32,
    pub unscale: bool,
    pub band_math_type: Option<SampleType>,
    pub complex_mode: Option<ComplexMode>,
    pub complex_mode_error: Option<String>,
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub colormap_name_set: bool,
    pub has_custom_colormap: bool,
    pub rescale_vals: Result<Vec<(f32, f32)>, String>,
    pub has_any_rescale: bool,
    pub dem_params: DemParams,
    pub speckle_window: u8,
    pub speckle_looks: f32,
    pub speckle_to_db: bool,
    pub resample: ResampleMode,
    pub has_explicit_resampling: bool,
}

/// Result of composing a band-math `algorithm` over an `expression` (used by both
/// `build_band_request` and `ParsedQuery` adapters).
#[derive(Debug, Clone)]
pub struct ComposedAlgorithmExpr {
    pub expr_raw: String,
    pub expr_op_budget: usize,
    pub default_rescale: Option<(f32, f32)>,
}

/// The type of band math's outputs as numpy types them.
pub fn band_math_output_type(
    band_math_type: Option<SampleType>,
    unscale: bool,
    parts: &[(String, String)],
    read: Option<SampleType>,
) -> Option<SampleType> {
    band_math_type.or_else(|| {
        ArrayRule::Math { unscale }
            .kind_with_exprs(&[read?], Some(parts.iter().map(|(_, text)| text)))
    })
}

/// Compose a band-math `algorithm` over `expr` outputs, returning the rewritten expression,
/// op budget, and default picture rescale range.
#[allow(clippy::too_many_arguments)]
pub fn compose_algorithm_over_expression(
    algorithm: Option<&str>,
    expr_raw: Option<&str>,
    band_math_type: Option<SampleType>,
    unscale: bool,
    cast_dtype: Option<&str>,
    threshold: f32,
    read: Option<SampleType>,
) -> Result<Option<ComposedAlgorithmExpr>, TilerError> {
    let (Some(alg), Some(expr)) = (algorithm, expr_raw) else {
        return Ok(None);
    };
    if SpectralExpr::from_str_opt(expr).is_some() {
        return Ok(None);
    }
    let parts: Vec<(String, String)> = expression_parts(expr)
        .map(|p| (p.to_string(), p.to_string()))
        .collect();
    let typed = band_math_output_type(band_math_type, unscale, &parts, read);
    let Some(composed_math) =
        algorithm_math::over_results(alg, typed, cast_dtype, threshold, &parts)?
    else {
        return Ok(None);
    };
    let lower = alg.to_ascii_lowercase();
    let source = default_rescale_for_dtype(typed.unwrap_or(SampleType::Float32), true);
    let range = match lower.as_str() {
        "cast" | "ceil" | "floor" => algorithm_math::integer_band(&lower, 1, None, cast_dtype)
            .1
            .or(Some(source)),
        "normalizedindex" => Some((-1.0, 1.0)),
        "bitonal" => Some((0.0, 255.0)),
        "sum" => Some((source.0, source.1 * parts.len() as f32)),
        _ => Some(source),
    };
    let joined = composed_math
        .outputs
        .into_iter()
        .map(|(_, text)| text)
        .collect::<Vec<_>>()
        .join(";");
    Ok(Some(ComposedAlgorithmExpr {
        expr_raw: joined,
        expr_op_budget: composed_math.max_ops,
        default_rescale: range,
    }))
}

pub fn build_render_style(
    pq: &BandQuery,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<RenderStyle, TilerError> {
    if let Some(ref err) = pq.complex_mode_error {
        return Err(TilerError::BadRequest(err.clone()));
    }
    if let Some(composed) = compose_algorithm_over_expression(
        pq.algorithm.as_deref(),
        pq.expr_raw.as_deref(),
        pq.band_math_type,
        pq.unscale,
        pq.cast_dtype.as_deref(),
        pq.threshold,
        Some(sample_type),
    )? {
        let mut next = pq.clone();
        next.expr_raw = Some(composed.expr_raw);
        next.expr_op_budget = composed.expr_op_budget;
        next.algorithm = None;
        if !next.has_any_rescale
            && let Some(range) = composed.default_rescale
        {
            next.rescale_vals = Ok(vec![range]);
            next.has_any_rescale = true;
        }
        return build_render_style(&next, default_bands, sample_type);
    }
    let rescale_vals = pq
        .rescale_vals
        .as_ref()
        .map_err(|e| TilerError::BadRequest(e.clone()))?;
    if let Some(def) = pq.algorithm.as_deref().and_then(lookup_algorithm) {
        let band_1based = pq.bidx.first().copied().unwrap_or(1);
        let dem_math = match pq
            .expr_raw
            .as_deref()
            .filter(|_| def.kind == AlgorithmKind::Dem)
            .filter(|expr| SpectralExpr::from_str_opt(expr).is_none())
            .and_then(|expr| expression_parts(expr).next())
        {
            Some(first) => {
                let prog = compile_expr_cached(first, ExprProgram::MAX_OPS)?;
                if prog.used_bands.is_empty() {
                    return Err(TilerError::BadRequest(format!(
                        "a terrain algorithm's expression must read a band: '{first}'"
                    )));
                }
                if prog.halo_pixels() > 0 {
                    return Err(TilerError::BadRequest(format!(
                        "spatial operator '{}' in expression cannot be combined with terrain/DEM algorithm '{}'",
                        prog.first_spatial_op_name().unwrap_or("focal"),
                        def.name
                    )));
                }
                Some(prog)
            }
            None => None,
        };
        if let Some((algorithm, defaults)) = resolve_dem_spec(def.id, &pq.dem_params) {
            if defaults.is_direct_terrain {
                return Ok(RenderStyle::Terrain {
                    band_1based,
                    algorithm,
                    math: dem_math,
                });
            }
            let rescale = rescale_vals.first().copied().unwrap_or(defaults.rescale);
            let colormap = if pq.colormap_explicit {
                pq.colormap
            } else {
                defaults.colormap.unwrap_or(pq.colormap)
            };
            return Ok(RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math: dem_math,
            });
        }
        match def.id {
            AlgorithmId::Hillshade
            | AlgorithmId::MultidirectionalHillshade
            | AlgorithmId::ShadedRelief
            | AlgorithmId::Slope
            | AlgorithmId::Aspect
            | AlgorithmId::Curvature
            | AlgorithmId::Tri
            | AlgorithmId::Roughness
            | AlgorithmId::Tpi
            | AlgorithmId::Svf
            | AlgorithmId::Openness
            | AlgorithmId::Shadows
            | AlgorithmId::Terrarium
            | AlgorithmId::TerrainRgb
            | AlgorithmId::Contours => {
                unreachable!("all DEM/terrain algorithms are resolved by resolve_dem_spec above")
            }
            AlgorithmId::Isobands | AlgorithmId::Polygonize => {
                return Err(TilerError::BadRequest(format!(
                    "algorithm '{}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)",
                    def.name
                )));
            }
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let algorithm = def
                    .id
                    .to_speckle_algorithm(pq.speckle_window, pq.speckle_looks, pq.speckle_to_db)
                    .expect("speckle AlgorithmId");
                let post = match pq.expr_raw.as_deref() {
                    Some(raw) => {
                        let Some(preset) = SpectralExpr::from_str_opt(raw) else {
                            return Err(TilerError::BadRequest(format!(
                                "algorithm '{}' composes with spectral presets (db, sar_rgb, ...), got '{raw}'",
                                def.name
                            )));
                        };
                        Some(preset)
                    }
                    None => None,
                };
                let bands_1based: Vec<u16> = match post {
                    Some(SpectralExpr::Db) => vec![pq.bidx.first().copied().unwrap_or(1)],
                    Some(SpectralExpr::SarRgb) => {
                        if pq.bidx.len() >= 2 {
                            vec![pq.bidx[0], pq.bidx[1]]
                        } else {
                            vec![1, 2]
                        }
                    }
                    Some(other) => {
                        let need = other.required_bands();
                        if pq.bidx.len() >= need {
                            pq.bidx[..need].to_vec()
                        } else {
                            (1..=need as u16).collect()
                        }
                    }
                    None => {
                        if !pq.bidx.is_empty() {
                            pq.bidx.clone()
                        } else {
                            vec![1]
                        }
                    }
                };
                let (rescale_min, rescale_max) = if matches!(post, Some(SpectralExpr::SarRgb)) {
                    match rescale_vals.len() {
                        0 => ([-20.0, -25.0, 0.0], [0.0, -5.0, 15.0]),
                        1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                        3 => (
                            [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                            [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                        ),
                        n => {
                            return Err(TilerError::BadRequest(format!(
                                "expected 1 or 3 rescale pairs for 3-band SAR RGB output, got {n}"
                            )));
                        }
                    }
                } else if matches!(post, Some(SpectralExpr::Db)) || pq.speckle_to_db {
                    let r = rescale_vals.first().copied().unwrap_or((-25.0, 0.0));
                    ([r.0; 3], [r.1; 3])
                } else if matches!(post, Some(SpectralExpr::Evi)) {
                    let r = rescale_vals.first().copied().unwrap_or((-0.2, 0.8));
                    ([r.0; 3], [r.1; 3])
                } else if post.is_some() {
                    let r = rescale_vals.first().copied().unwrap_or((-1.0, 1.0));
                    ([r.0; 3], [r.1; 3])
                } else if bands_1based.len() == 3 {
                    let dr = default_rescale_for_dtype(sample_type, true);
                    match rescale_vals.len() {
                        0 => ([dr.0; 3], [dr.1; 3]),
                        1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                        3 => (
                            [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                            [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                        ),
                        _ => ([dr.0; 3], [dr.1; 3]),
                    }
                } else {
                    let r = rescale_vals.first().copied().unwrap_or((0.0, 0.5));
                    ([r.0; 3], [r.1; 3])
                };
                return Ok(RenderStyle::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                    rescale_min,
                    rescale_max,
                    colormap: pq.colormap,
                });
            }
            AlgorithmId::LuptonRgb => {
                let bands: [u16; 3] = if pq.bidx.is_empty() {
                    if default_bands < 3 {
                        return Err(TilerError::BadRequest(format!(
                            "lupton_rgb requires 3 bands (dataset provides {default_bands})"
                        )));
                    }
                    [1, 2, 3]
                } else if pq.bidx.len() < 3 {
                    return Err(TilerError::BadRequest(format!(
                        "lupton_rgb requires 3 bands, got {}",
                        pq.bidx.len()
                    )));
                } else {
                    [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
                };
                let empty_map = serde_json::Map::new();
                let params_map = pq.algorithm_params.as_ref().unwrap_or(&empty_map);
                let q = algorithm_params::number(params_map, "q")
                    .or_else(|| algorithm_params::number(params_map, "Q"))
                    .unwrap_or(8.0) as f32;
                let stretch = algorithm_params::number(params_map, "stretch").unwrap_or(0.5) as f32;
                let minimum = algorithm_params::float3(params_map, "minimum")
                    .or_else(|| algorithm_params::float3(params_map, "min"))
                    .unwrap_or([0.0; 3]);
                return Ok(RenderStyle::LuptonRgb {
                    bands_1based: bands,
                    params: cogzilla_kernel::LuptonParams {
                        q,
                        stretch,
                        minimum,
                    },
                });
            }
            AlgorithmId::Pansharpen => {
                let bands: Vec<u16> = if !pq.bidx.is_empty() {
                    pq.bidx.clone()
                } else {
                    (1..=default_bands).collect()
                };
                if bands.len() != 4 && bands.len() != 5 {
                    return Err(TilerError::BadRequest(format!(
                        "algorithm 'pansharpen' requires 4 ([R, G, B, PAN]) or 5 ([R, G, B, NIR, PAN]) bands (got {})",
                        bands.len()
                    )));
                }
                let has_nir = bands.len() == 5;
                let mut bands_1based = [0u16; 5];
                bands_1based[..bands.len()].copy_from_slice(&bands);
                let empty_params = serde_json::Map::new();
                let params_map = pq.algorithm_params.as_ref().unwrap_or(&empty_params);
                let method_str = algorithm_params::string(params_map, "method").unwrap_or("brovey");
                let method = cogzilla_kernel::PansharpenMethod::from_str_opt(method_str)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "unknown pansharpen method '{method_str}' (expected 'brovey', 'ihs', 'weighted', or 'hpm')"
                        ))
                    })?;
                let weights = algorithm_params::float_list(params_map, "weights");
                let mut params = cogzilla_kernel::PansharpenParams::from_weights(
                    method,
                    weights.as_deref(),
                    has_nir,
                )
                .map_err(TilerError::BadRequest)?;
                if let Some(ratio) = algorithm_params::number(params_map, "ratio") {
                    params = params.with_hpm_ratio(ratio as f32);
                } else if let Some(sigma) = algorithm_params::number(params_map, "sigma") {
                    params = params.with_hpm_sigma(sigma as f32);
                }
                let ms_resample = if pq.has_explicit_resampling {
                    pq.resample
                } else {
                    ResampleMode::Bilinear
                };
                let (rmin, rmax) = match rescale_vals.len() {
                    0 => {
                        let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                        ([lo; 3], [hi; 3])
                    }
                    1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                    3 => (
                        [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                        [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                    ),
                    n => {
                        return Err(TilerError::BadRequest(format!(
                            "rescale count ({n}) does not match output band count (3); expected 1 or 3 rescale ranges"
                        )));
                    }
                };
                return Ok(RenderStyle::Pansharpen {
                    bands_1based,
                    band_count: bands.len() as u8,
                    params,
                    ms_resample,
                    rescale_min: rmin,
                    rescale_max: rmax,
                });
            }
            AlgorithmId::NormalizedIndex
            | AlgorithmId::Cast
            | AlgorithmId::Ceil
            | AlgorithmId::Floor
            | AlgorithmId::Min
            | AlgorithmId::Max
            | AlgorithmId::Median
            | AlgorithmId::Mean
            | AlgorithmId::Std
            | AlgorithmId::Var
            | AlgorithmId::Sum
            | AlgorithmId::Grayscale
            | AlgorithmId::Bitonal => {
                let alg_lower = def.name.to_ascii_lowercase();
                let alg = alg_lower.as_str();
                let bands: Vec<u16> = if !pq.bidx.is_empty() {
                    pq.bidx.clone()
                } else {
                    (1..=default_bands.clamp(1, 16)).collect()
                };
                let whole = algorithm_math::whole_numbers(sample_type, pq.unscale);
                let source_range = default_rescale_for_dtype(sample_type, true);
                if matches!(
                    def.id,
                    AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor
                ) && bands.len() >= 3
                {
                    let one = |b: u16| -> Result<(ExprProgram, (f32, f32)), TilerError> {
                        let (expr, range) =
                            algorithm_math::integer_band(alg, b, whole, pq.cast_dtype.as_deref());
                        Ok((
                            compile_expr_cached(&expr, ExprProgram::MAX_OPS)?,
                            range.unwrap_or(source_range),
                        ))
                    };
                    let ((p0, dr), (p1, _), (p2, _)) =
                        (one(bands[0])?, one(bands[1])?, one(bands[2])?);
                    let r0 = rescale_vals.first().copied().unwrap_or(dr);
                    let r1 = rescale_vals.get(1).copied().unwrap_or(r0);
                    let r2 = rescale_vals.get(2).copied().unwrap_or(r0);
                    return Ok(RenderStyle::ExprRgb {
                        progs: [p0, p1, p2],
                        rescale_min: [r0.0, r1.0, r2.0],
                        rescale_max: [r0.1, r1.1, r2.1],
                    });
                }
                let expr_str = algorithm_math::band_math(
                    alg,
                    &bands,
                    whole,
                    pq.cast_dtype.as_deref(),
                    pq.threshold,
                )
                .map_err(TilerError::BadRequest)?;
                let default_rescale = match def.id {
                    AlgorithmId::NormalizedIndex => (-1.0, 1.0),
                    AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                        algorithm_math::integer_band(alg, bands[0], whole, pq.cast_dtype.as_deref())
                            .1
                            .unwrap_or(source_range)
                    }
                    AlgorithmId::Bitonal => (0.0, 255.0),
                    AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
                    _ => source_range,
                };
                let prog = compile_expr_cached(&expr_str, ExprProgram::MAX_OPS)?;
                let rescale = rescale_vals.first().copied().unwrap_or(default_rescale);
                return Ok(RenderStyle::ExprVm {
                    prog,
                    rescale,
                    colormap: pq.colormap,
                });
            }
        }
    }
    if let Some(raw_expr) = &pq.expr_raw {
        if let Some(preset) = SpectralExpr::from_str_opt(raw_expr) {
            if preset == SpectralExpr::SarRgb {
                let bs = if pq.bidx.len() >= 2 {
                    [pq.bidx[0], pq.bidx[1]]
                } else {
                    [1, 2]
                };
                let (rmin, rmax) = match rescale_vals.len() {
                    0 => ([-20.0, -25.0, 0.0], [0.0, -5.0, 15.0]),
                    1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                    3 => (
                        [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                        [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                    ),
                    n => {
                        return Err(TilerError::BadRequest(format!(
                            "expected 1 or 3 rescale pairs for 3-band SAR RGB output, got {n}"
                        )));
                    }
                };
                return Ok(RenderStyle::SarRgb {
                    bands_1based: bs,
                    rescale_min: rmin,
                    rescale_max: rmax,
                });
            }
            let n = preset.required_bands();
            if (!pq.bidx.is_empty() && pq.bidx.len() < n)
                || (pq.bidx.is_empty() && (default_bands as usize) < n)
            {
                let have = if pq.bidx.is_empty() {
                    default_bands as usize
                } else {
                    pq.bidx.len()
                };
                return Err(TilerError::BadRequest(format!(
                    "spectral expression '{raw_expr}' requires {n} bands, got {have}"
                )));
            }
            let mut bs = [1u16; 4];
            for (i, slot) in bs.iter_mut().take(n).enumerate() {
                *slot = pq.bidx.get(i).copied().unwrap_or((i + 1) as u16);
            }
            let rescale = rescale_vals
                .first()
                .copied()
                .unwrap_or_else(|| preset.default_rescale());
            return Ok(RenderStyle::Spectral {
                expr: preset,
                bands_1based: bs,
                rescale,
                colormap: pq.colormap,
            });
        }
        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(TilerError::BadRequest("empty expression".into()));
        }
        if parts.len() == 3 {
            if pq.colormap_explicit || pq.has_custom_colormap {
                return Err(TilerError::BadRequest(
                    "colormap cannot be applied to 3-band RGB output".into(),
                ));
            }
            let compile = |p: &str| compile_expr_cached(p, pq.expr_op_budget);
            let (p0, p1, p2) = (compile(parts[0])?, compile(parts[1])?, compile(parts[2])?);
            let (rmin, rmax) = match rescale_vals.len() {
                0 => {
                    let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                    ([lo; 3], [hi; 3])
                }
                1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
                3 => (
                    [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                    [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
                ),
                n => {
                    return Err(TilerError::BadRequest(format!(
                        "rescale count ({n}) does not match band count (3); expected 1 or 3 rescale ranges"
                    )));
                }
            };
            return Ok(RenderStyle::ExprRgb {
                progs: [p0, p1, p2],
                rescale_min: rmin,
                rescale_max: rmax,
            });
        } else if parts.len() != 1 {
            if parts.len() > 15 {
                return Err(TilerError::BadRequest(format!(
                    "multi-band tile expression count ({}) exceeds maximum of 15",
                    parts.len()
                )));
            }
            if pq.colormap_explicit || pq.has_custom_colormap {
                return Err(TilerError::BadRequest(
                    "colormap cannot be applied to multi-band expression output".into(),
                ));
            }
            let mut progs = Vec::with_capacity(parts.len());
            for p in &parts {
                progs.push(compile_expr_cached(p, pq.expr_op_budget)?);
            }
            return Ok(RenderStyle::ExprMulti { progs });
        }
        if rescale_vals.len() > 1 {
            return Err(TilerError::BadRequest(format!(
                "rescale count ({}) does not match band count (1); expected 1 rescale range",
                rescale_vals.len()
            )));
        }
        let prog = compile_expr_cached(parts[0], pq.expr_op_budget)?;
        let rescale = rescale_vals.first().copied().unwrap_or((-1.0, 1.0));
        return Ok(RenderStyle::ExprVm {
            prog,
            rescale,
            colormap: pq.colormap,
        });
    }

    if sample_type.is_complex() {
        let mode = pq.complex_mode.unwrap_or(ComplexMode::Amplitude);
        if mode == ComplexMode::Coherence {
            let bs = if pq.bidx.len() == 2 {
                [pq.bidx[0], pq.bidx[1]]
            } else if pq.bidx.is_empty() && default_bands >= 2 {
                [1, 2]
            } else {
                return Err(TilerError::BadRequest(format!(
                    "complex_mode=coherence requires exactly 2 complex bands (pass ?bidx=1,2; got {} bands)",
                    if pq.bidx.is_empty() {
                        default_bands as usize
                    } else {
                        pq.bidx.len()
                    }
                )));
            };
            if rescale_vals.len() > 1 {
                return Err(TilerError::BadRequest(format!(
                    "expected 1 rescale pair for complex coherence output, got {}",
                    rescale_vals.len()
                )));
            }
            let rescale = rescale_vals.first().copied().unwrap_or((0.0, 1.0));
            return Ok(RenderStyle::ComplexCoherence {
                bands_1based: bs,
                window: pq.speckle_window,
                rescale,
                colormap: pq.colormap,
            });
        }
        if pq.bidx.len() <= 1 {
            if rescale_vals.len() > 1 {
                return Err(TilerError::BadRequest(format!(
                    "expected 1 rescale pair for complex-band output, got {}",
                    rescale_vals.len()
                )));
            }
            let band_1based = pq.bidx.first().copied().unwrap_or(1);
            let rescale = rescale_vals
                .first()
                .copied()
                .unwrap_or_else(|| mode.default_rescale());
            let colormap = if mode == ComplexMode::Phase
                && !pq.colormap_explicit
                && !pq.colormap_name_set
                && !pq.has_custom_colormap
            {
                ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
            } else {
                pq.colormap
            };
            return Ok(RenderStyle::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            });
        }
    } else if pq.complex_mode.is_some() {
        return Err(TilerError::BadRequest(format!(
            "complex_mode is only supported on complex-valued rasters (got {sample_type:?})"
        )));
    }

    if !pq.bidx.is_empty() && pq.bidx.len() != 1 && pq.bidx.len() != 3 {
        if pq.bidx.len() > 15 {
            return Err(TilerError::BadRequest(format!(
                "bidx count {} exceeds maximum of 15 bands",
                pq.bidx.len()
            )));
        }
        return Ok(RenderStyle::MultiBand {
            bands_1based: pq.bidx.clone(),
        });
    }

    if pq.bidx.len() == 3 || (pq.bidx.is_empty() && default_bands >= 3) {
        if pq.colormap_explicit || pq.has_custom_colormap {
            return Err(TilerError::BadRequest(
                "colormap cannot be applied to 3-band RGB output".into(),
            ));
        }
        let bs = if pq.bidx.len() == 3 {
            [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
        } else {
            [1, 2, 3]
        };
        let (rmin, rmax) = match rescale_vals.len() {
            0 => {
                let (lo, hi) = default_rescale_for_dtype(sample_type, false);
                ([lo; 3], [hi; 3])
            }
            1 => ([rescale_vals[0].0; 3], [rescale_vals[0].1; 3]),
            3 => (
                [rescale_vals[0].0, rescale_vals[1].0, rescale_vals[2].0],
                [rescale_vals[0].1, rescale_vals[1].1, rescale_vals[2].1],
            ),
            n => {
                return Err(TilerError::BadRequest(format!(
                    "rescale count ({n}) does not match band count (3); expected 1 or 3 rescale ranges"
                )));
            }
        };
        Ok(RenderStyle::Rgb {
            bands_1based: bs,
            rescale_min: rmin,
            rescale_max: rmax,
        })
    } else {
        if rescale_vals.len() > 1 {
            return Err(TilerError::BadRequest(format!(
                "expected 1 rescale pair for single-band output, got {}",
                rescale_vals.len()
            )));
        }
        let b = pq.bidx.first().copied().unwrap_or(1);
        let default_range = default_rescale_for_dtype(sample_type, true);
        let rescale = rescale_vals.first().copied().unwrap_or(default_range);
        Ok(RenderStyle::SingleBand {
            band_1based: b,
            rescale,
            colormap: pq.colormap,
        })
    }
}

/// Legacy compatibility conversion from [`RenderStyle`] to [`crate::cog::BandRequest`].
pub fn render_style_to_band_request(
    style: &RenderStyle,
) -> Result<crate::cog::BandRequest, TilerError> {
    crate::cog_reader::render_style_to_band_request(style)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_cache_returns_identical_program_and_respects_budget() {
        let expr = "(b1 - b2) / (b1 + b2)";
        let first = compile_expr_cached(expr, ExprProgram::MAX_OPS).unwrap();
        let second = compile_expr_cached(expr, ExprProgram::MAX_OPS).unwrap();
        assert_eq!(first.ops, second.ops);
        assert_eq!(first.used_bands, second.used_bands);
        assert_eq!(first.max_depth, second.max_depth);

        let high_budget = compile_expr_cached(expr, ExprProgram::MAX_OPS * 2).unwrap();
        assert_eq!(first.ops, high_budget.ops);

        assert!(compile_expr_cached("((b1 +", ExprProgram::MAX_OPS).is_err());
    }
}
