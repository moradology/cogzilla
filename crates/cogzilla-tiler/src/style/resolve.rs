//! Pure [`RenderStyle`] builder and algorithm-over-expression composition.

use std::borrow::{Borrow, Cow};
use std::hash::Hash;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_io::SyncMap;
use cogzilla_kernel::{ColormapName, ExprProgram, ResampleMode, SpectralExpr};
use cogzilla_raster::{ComplexMode, SampleType};

use crate::algorithms::{AlgorithmId, AlgorithmKind, DemParams, lookup_algorithm, resolve_dem_spec};
use crate::array_type::ArrayRule;
use crate::error::TilerError;
use crate::array_type::default_rescale_for_dtype;
use crate::plan::RenderStyle;
use crate::algorithm_math::expression_parts;

use crate::algorithm_math;
use crate::algorithms::params as algorithm_params;

/// Maximum number of cached compiled [`ExprProgram`] entries per budget tier.
const MAX_EXPR_CACHE_ENTRIES: usize = 512;

struct CachedExpr {
    prog: ExprProgram,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache of compiled [`ExprProgram`]s backed by [`SyncMap`].
///
/// Hot-path lookups update per-entry recency via an atomic relaxed store (no write lock on
/// `DashMap`), and inserts at capacity evict only the least-recently-used entry.
struct BoundedExprCache<K> {
    map: SyncMap<K, CachedExpr>,
    clock: AtomicU64,
    cap: usize,
}

impl<K: Eq + Hash + Clone> BoundedExprCache<K> {
    fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    fn get<Q>(&self, key: &Q) -> Option<ExprProgram>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            entry.prog.clone()
        })
    }

    fn insert(&self, key: K, prog: ExprProgram) {
        while self.map.len() >= self.cap && !self.map.contains_key(&key) {
            let Some(oldest) = self
                .map
                .find_min_by_key(|v| v.stamp.load(Ordering::Relaxed))
            else {
                break;
            };
            self.map.remove(&oldest);
        }
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedExpr {
                prog,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(key)
    }
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
static EXPR_DEFAULT_CACHE: OnceLock<BoundedExprCache<String>> = OnceLock::new();
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
static EXPR_BUDGET_CACHE: OnceLock<BoundedExprCache<(usize, String)>> = OnceLock::new();

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
thread_local! {
    static EXPR_DEFAULT_CACHE: BoundedExprCache<String> = BoundedExprCache::new(MAX_EXPR_CACHE_ENTRIES);
    static EXPR_BUDGET_CACHE: BoundedExprCache<(usize, String)> = BoundedExprCache::new(MAX_EXPR_CACHE_ENTRIES);
}

#[inline]
fn with_default_expr_cache<R>(f: impl FnOnce(&BoundedExprCache<String>) -> R) -> R {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    {
        EXPR_DEFAULT_CACHE.with(f)
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    {
        let cache = EXPR_DEFAULT_CACHE.get_or_init(|| BoundedExprCache::new(MAX_EXPR_CACHE_ENTRIES));
        f(cache)
    }
}

#[inline]
fn with_budget_expr_cache<R>(f: impl FnOnce(&BoundedExprCache<(usize, String)>) -> R) -> R {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    {
        EXPR_BUDGET_CACHE.with(f)
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    {
        let cache = EXPR_BUDGET_CACHE.get_or_init(|| BoundedExprCache::new(MAX_EXPR_CACHE_ENTRIES));
        f(cache)
    }
}

/// Match a trivial single-band reference expression: whitespace-trimmed `b<N>` where `<N>` is a
/// positive 1-based integer (`>= 1`) with no leading zeros, operators, internal whitespace, or
/// function calls. Case-sensitive (`b1` matches; `B1` does not).
fn parse_trivial_band_ref(expr: &str) -> Option<usize> {
    let rest = expr.trim().strip_prefix('b')?;
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = rest.parse::<u16>().ok()?;
    (n >= 1).then_some(usize::from(n))
}

/// Resolve a spectral preset name (`ndvi`, `ndwi`, `sar_rgb`, `db`, etc.), trimming
/// surrounding whitespace so all callers match presets consistently.
fn resolve_expression_preset(raw: &str) -> Option<SpectralExpr> {
    SpectralExpr::from_str_opt(raw.trim())
}

/// Split a `;`-delimited multi-output expression into trimmed, non-empty sub-expressions,
/// rejecting empty inputs or expressions exceeding `max_outputs`.
fn split_expression_outputs(raw: &str, max_outputs: usize) -> Result<Vec<&str>, TilerError> {
    let parts: Vec<&str> = expression_parts(raw).collect();
    if parts.is_empty() {
        return Err(TilerError::BadRequest("empty expression".into()));
    }
    if parts.len() > max_outputs {
        return Err(TilerError::BadRequest(format!(
            "multi-band tile expression count ({}) exceeds maximum of {max_outputs}",
            parts.len()
        )));
    }
    Ok(parts)
}

/// Compile `expr` with `max_ops`, reusing a bounded process-wide LRU cache of compiled
/// [`ExprProgram`]s so repeated tile requests skip lexing, parsing, and VM lowering.
fn compile_expr_cached(expr: &str, max_ops: usize) -> Result<ExprProgram, TilerError> {
    let effective_max_ops = max_ops.max(ExprProgram::MAX_OPS);
    if effective_max_ops == ExprProgram::MAX_OPS {
        return with_default_expr_cache(|cache| {
            if let Some(prog) = cache.get(expr) {
                return Ok(prog);
            }
            let prog = ExprProgram::compile(expr).map_err(TilerError::BadRequest)?;
            cache.insert(expr.to_owned(), prog.clone());
            Ok(prog)
        });
    }
    with_budget_expr_cache(|cache| {
        let key = (effective_max_ops, expr.to_owned());
        if let Some(prog) = cache.get(&key) {
            return Ok(prog);
        }
        let prog = ExprProgram::compile_with_limit(expr, effective_max_ops)
            .map_err(TilerError::BadRequest)?;
        cache.insert(key, prog.clone());
        Ok(prog)
    })
}

#[derive(Debug, Clone)]
enum RescalePairsInner {
    Inline { buf: [(f32, f32); 4], len: u8 },
    Heap(Vec<(f32, f32)>),
}

/// Stack-buffered rescale range list (up to 4 pairs inline, spilling to `Vec` only for >4).
/// Avoids per-tile heap allocations for the common 0-, 1-, and 3-band rescale cases.
#[derive(Debug, Clone)]
pub struct RescalePairs(RescalePairsInner);

impl RescalePairs {
    pub const fn new() -> Self {
        Self::empty()
    }

    pub const fn empty() -> Self {
        Self(RescalePairsInner::Inline {
            buf: [(0.0, 0.0); 4],
            len: 0,
        })
    }

    pub const fn one(pair: (f32, f32)) -> Self {
        Self(RescalePairsInner::Inline {
            buf: [pair, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
            len: 1,
        })
    }

    pub fn push(&mut self, pair: (f32, f32)) {
        match &mut self.0 {
            RescalePairsInner::Inline { buf, len } if (*len as usize) < buf.len() => {
                buf[*len as usize] = pair;
                *len += 1;
            }
            RescalePairsInner::Inline { buf, len } => {
                let mut v = Vec::with_capacity(*len as usize + 1);
                v.extend_from_slice(&buf[..*len as usize]);
                v.push(pair);
                self.0 = RescalePairsInner::Heap(v);
            }
            RescalePairsInner::Heap(v) => v.push(pair),
        }
    }

    pub fn try_from_iter<E>(
        iter: impl IntoIterator<Item = Result<(f32, f32), E>>,
    ) -> Result<Self, E> {
        let mut out = Self::empty();
        for item in iter {
            out.push(item?);
        }
        Ok(out)
    }

    pub fn as_slice(&self) -> &[(f32, f32)] {
        match &self.0 {
            RescalePairsInner::Inline { buf, len } => &buf[..*len as usize],
            RescalePairsInner::Heap(v) => v.as_slice(),
        }
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            RescalePairsInner::Inline { len, .. } => *len as usize,
            RescalePairsInner::Heap(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for RescalePairs {
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for RescalePairs {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[(f32, f32)]> for RescalePairs {
    fn eq(&self, other: &[(f32, f32)]) -> bool {
        self.as_slice() == other
    }
}

impl std::ops::Deref for RescalePairs {
    type Target = [(f32, f32)];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Borrowed query parameters consumed by [`build_render_style`] and [`compose_algorithm_over_expression`].
#[derive(Debug, Clone)]
pub struct StyleInputs<'a> {
    pub bidx: &'a [u16],
    pub expr_raw: Option<&'a str>,
    pub expr_op_budget: usize,
    pub algorithm: Option<&'a str>,
    pub algorithm_params: Option<&'a serde_json::Map<String, serde_json::Value>>,
    pub cast_dtype: Option<&'a str>,
    pub threshold: f32,
    pub unscale: bool,
    pub band_math_type: Option<SampleType>,
    pub complex_mode: Option<ComplexMode>,
    pub complex_mode_error: Option<&'a str>,
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub colormap_name_set: bool,
    pub has_custom_colormap: bool,
    pub rescale_vals: Result<RescalePairs, Cow<'a, str>>,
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
pub(crate) fn band_math_output_type(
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
    if resolve_expression_preset(expr).is_some() {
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
    pq: &StyleInputs<'_>,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<RenderStyle, TilerError> {
    if let Some(err) = pq.complex_mode_error {
        return Err(TilerError::BadRequest(err.to_owned()));
    }
    if let Some(composed) = compose_algorithm_over_expression(
        pq.algorithm,
        pq.expr_raw,
        pq.band_math_type,
        pq.unscale,
        pq.cast_dtype,
        pq.threshold,
        Some(sample_type),
    )? {
        let mut next = pq.clone();
        next.expr_raw = Some(composed.expr_raw.as_str());
        next.expr_op_budget = composed.expr_op_budget;
        next.algorithm = None;
        if !next.has_any_rescale
            && let Some(range) = composed.default_rescale
        {
            next.rescale_vals = Ok(RescalePairs::one(range));
            next.has_any_rescale = true;
        }
        return build_render_style(&next, default_bands, sample_type);
    }
    let rescale_vals = pq
        .rescale_vals
        .as_deref()
        .map_err(|e| TilerError::BadRequest(e.as_ref().to_owned()))?;
    if let Some(def) = pq.algorithm.and_then(lookup_algorithm) {
        let band_1based = pq.bidx.first().copied().unwrap_or(1);
        let dem_math = match pq
            .expr_raw
            .filter(|_| def.kind == AlgorithmKind::Dem)
            .filter(|expr| resolve_expression_preset(expr).is_none())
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
            if let cogzilla_raster::DemAlgorithm::Contours { minz, maxz, .. } = algorithm
                && (!minz.is_finite() || !maxz.is_finite() || minz >= maxz)
            {
                return Err(TilerError::BadRequest(format!(
                    "invalid contour bounds: minz ({minz}) must be finite and < maxz ({maxz})"
                )));
            }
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
                let Some(algorithm) = def
                    .id
                    .to_speckle_algorithm(pq.speckle_window, pq.speckle_looks, pq.speckle_to_db)
                else {
                    return Err(TilerError::BadRequest(format!(
                        "invalid speckle algorithm '{}'",
                        def.name
                    )));
                };
                let post = match pq.expr_raw {
                    Some(raw) => {
                        let Some(preset) = resolve_expression_preset(raw) else {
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
                            pq.bidx.to_vec()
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
                let params_map = pq.algorithm_params.unwrap_or(&empty_map);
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
                    pq.bidx.to_vec()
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
                let params_map = pq.algorithm_params.unwrap_or(&empty_params);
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
                    pq.bidx.to_vec()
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
                            algorithm_math::integer_band(alg, b, whole, pq.cast_dtype);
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
                    pq.cast_dtype,
                    pq.threshold,
                )
                .map_err(TilerError::BadRequest)?;
                let default_rescale = match def.id {
                    AlgorithmId::NormalizedIndex => (-1.0, 1.0),
                    AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                        algorithm_math::integer_band(alg, bands[0], whole, pq.cast_dtype)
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
    if let Some(raw_expr) = pq.expr_raw {
        if let Some(preset) = resolve_expression_preset(raw_expr) {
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
        let parts = split_expression_outputs(raw_expr, 15)?;
        if parts.len() == 3 {
            if pq.colormap_explicit || pq.has_custom_colormap {
                return Err(TilerError::BadRequest(
                    "colormap cannot be applied to 3-band RGB output".into(),
                ));
            }
            // Direct-band RGB fast path for trivial `bR;bG;bB` expressions.
            // Keep `ExprRgb` for unrescaled, unscaled Uint8 requests so `wants_f32_geotiff`
            // preserves exact GeoTIFF dtype semantics (`RawF32` -> `Int32` retype).
            let can_direct_rgb = !sample_type.is_complex()
                && (pq.has_any_rescale
                    || !rescale_vals.is_empty()
                    || pq.unscale
                    || !matches!(sample_type, SampleType::Uint8));
            let trivial_rgb = if can_direct_rgb
                && let (Some(b0), Some(b1), Some(b2)) = (
                    parse_trivial_band_ref(parts[0]),
                    parse_trivial_band_ref(parts[1]),
                    parse_trivial_band_ref(parts[2]),
                )
                && b0 <= usize::from(default_bands)
                && b1 <= usize::from(default_bands)
                && b2 <= usize::from(default_bands)
            {
                Some([b0 as u16, b1 as u16, b2 as u16])
            } else {
                None
            };
            let progs = if trivial_rgb.is_none() {
                let compile = |p: &str| compile_expr_cached(p, pq.expr_op_budget);
                Some([compile(parts[0])?, compile(parts[1])?, compile(parts[2])?])
            } else {
                None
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
            if let Some(bands_1based) = trivial_rgb {
                return Ok(RenderStyle::Rgb {
                    bands_1based,
                    rescale_min: rmin,
                    rescale_max: rmax,
                });
            }
            let Some(progs) = progs else {
                return Err(TilerError::BadRequest(
                    "internal error: expression programs missing for non-trivial RGB".into(),
                ));
            };
            return Ok(RenderStyle::ExprRgb {
                progs,
                rescale_min: rmin,
                rescale_max: rmax,
            });
        } else if parts.len() != 1 {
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
        let rescale = rescale_vals.first().copied().unwrap_or((-1.0, 1.0));
        // Direct-band fast path for trivial `bN` expressions.
        // Keep `ExprVm` for unstyled, unscaled Uint8 requests so `wants_f32_geotiff`
        // (Uint8 GeoTIFF -> RawF32 -> Int32) and `has_embedded_palette` remain 100% exact.
        let can_direct_single = !sample_type.is_complex()
            && (pq.has_any_rescale
                || !rescale_vals.is_empty()
                || pq.colormap_explicit
                || pq.has_custom_colormap
                || pq.unscale
                || !matches!(sample_type, SampleType::Uint8));
        if can_direct_single
            && let Some(b) = parse_trivial_band_ref(parts[0])
            && b <= usize::from(default_bands)
        {
            return Ok(RenderStyle::SingleBand {
                band_1based: b as u16,
                rescale,
                colormap: pq.colormap,
            });
        }
        let prog = compile_expr_cached(parts[0], pq.expr_op_budget)?;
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
                    "complex_mode=coherence requires exactly 2 complex bands (select 2 bands via 'bidx'; got {} bands)",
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
        if (pq.colormap_explicit || pq.has_custom_colormap) && pq.bidx.len() != 2 {
            return Err(TilerError::BadRequest(
                "colormap cannot be applied to multi-band output".into(),
            ));
        }
        return Ok(RenderStyle::MultiBand {
            bands_1based: pq.bidx.to_vec(),
        });
    }

    if pq.bidx.is_empty() && default_bands == 2 && (pq.colormap_explicit || pq.has_custom_colormap) {
        return Err(TilerError::BadRequest(
            "colormap cannot be applied to 2-band output without bidx or expression".into(),
        ));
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

/// Legacy compatibility conversion from [`RenderStyle`] to [`crate::BandRequest`].
pub fn render_style_to_band_request(
    style: &RenderStyle,
) -> Result<crate::BandRequest, TilerError> {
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

    fn base_query() -> StyleInputs<'static> {
        StyleInputs {
            bidx: &[],
            expr_raw: None,
            expr_op_budget: ExprProgram::MAX_OPS,
            algorithm: None,
            algorithm_params: None,
            cast_dtype: None,
            threshold: 0.0,
            unscale: false,
            band_math_type: None,
            complex_mode: None,
            complex_mode_error: None,
            colormap: ColormapName::Grayscale,
            colormap_explicit: false,
            colormap_name_set: false,
            has_custom_colormap: false,
            rescale_vals: Ok(RescalePairs::empty()),
            has_any_rescale: false,
            dem_params: DemParams {
                azimuth: 315.0,
                azimuth_param: None,
                altitude: None,
                z_factor: 1.0,
                blend_intensity: 0.6,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 32,
                penumbra_deg: 0.53,
                curvature_kind: cogzilla_kernel::CurvatureKind::Mean,
                dem_normalize: false,
                radius: None,
                tpi_radius_m: None,
                directions: 8,
                openness_kind: cogzilla_kernel::OpennessKind::Positive,
                minz_opt: None,
                maxz_opt: None,
                contour_increment: 10.0,
                contour_thickness: 1,
                contour_minz: 0.0,
                contour_maxz: 1000.0,
                nodata_height: None,
            },
            speckle_window: 5,
            speckle_looks: 1.0,
            speckle_to_db: false,
            resample: ResampleMode::Nearest,
            has_explicit_resampling: false,
        }
    }

    #[test]
    fn parse_trivial_band_ref_accepts_and_rejects_strictly() {
        assert_eq!(parse_trivial_band_ref("b1"), Some(1));
        assert_eq!(parse_trivial_band_ref(" b3 "), Some(3));
        assert_eq!(parse_trivial_band_ref("\tb12\n"), Some(12));
        assert_eq!(parse_trivial_band_ref("b65535"), Some(65535));

        for rejected in [
            "",
            "   ",
            "b",
            "b0",
            "b01",
            "b00",
            "b1+1",
            "b1*2",
            "b1;b2",
            "b 1",
            "sin(b1)",
            "B1",
            "B12",
            "(b1)",
            "-b1",
            "b65536",
            "1",
        ] {
            assert_eq!(
                parse_trivial_band_ref(rejected),
                None,
                "expected None for {rejected:?}"
            );
        }
    }

    #[test]
    fn build_render_style_routes_trivial_exprs_and_preserves_semantics() {
        // 1. Single trivial `b1` on Float32 -> SingleBand with ExprVm default rescale (-1, 1).
        let mut q = base_query();
        q.expr_raw = Some(" b2 ");
        match build_render_style(&q, 4, SampleType::Float32).unwrap() {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                assert_eq!(band_1based, 2);
                assert_eq!(rescale, (-1.0, 1.0));
                assert_eq!(colormap, ColormapName::Grayscale);
            }
            other => panic!("expected SingleBand, got {other:?}"),
        }

        // 2. Single trivial `b1` on Uint8 with explicit rescale -> SingleBand.
        let mut q_u8_rescaled = base_query();
        q_u8_rescaled.expr_raw = Some("b1");
        q_u8_rescaled.rescale_vals = Ok(RescalePairs::one((0.0, 255.0)));
        q_u8_rescaled.has_any_rescale = true;
        q_u8_rescaled.colormap = ColormapName::Viridis;
        q_u8_rescaled.colormap_explicit = true;
        match build_render_style(&q_u8_rescaled, 3, SampleType::Uint8).unwrap() {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                assert_eq!(band_1based, 1);
                assert_eq!(rescale, (0.0, 255.0));
                assert_eq!(colormap, ColormapName::Viridis);
            }
            other => panic!("expected SingleBand, got {other:?}"),
        }

        // 3. Unrescaled, unstyled, unscaled Uint8 `b1` stays ExprVm so GeoTIFF dtype & embedded
        //    palette semantics remain 100% exact.
        let mut q_u8_raw = base_query();
        q_u8_raw.expr_raw = Some("b1");
        assert!(matches!(
            build_render_style(&q_u8_raw, 3, SampleType::Uint8).unwrap(),
            RenderStyle::ExprVm { .. }
        ));

        // 4. Trivial RGB `b4;b3;b2` on Uint16 -> Rgb.
        let mut q_rgb = base_query();
        q_rgb.expr_raw = Some("b4; b3 ;b2");
        match build_render_style(&q_rgb, 4, SampleType::Uint16).unwrap() {
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                assert_eq!(bands_1based, [4, 3, 2]);
                assert_eq!(rescale_min, [0.0; 3]);
                assert_eq!(rescale_max, [65535.0; 3]);
            }
            other => panic!("expected Rgb, got {other:?}"),
        }

        // 5. Trivial RGB `b3;b2;b1` on Uint8 with rescale -> Rgb.
        let mut q_rgb_u8 = base_query();
        q_rgb_u8.expr_raw = Some("b3;b2;b1");
        let mut rgb_rescales = RescalePairs::empty();
        rgb_rescales.push((0.0, 100.0));
        rgb_rescales.push((10.0, 200.0));
        rgb_rescales.push((20.0, 255.0));
        q_rgb_u8.rescale_vals = Ok(rgb_rescales);
        q_rgb_u8.has_any_rescale = true;
        match build_render_style(&q_rgb_u8, 3, SampleType::Uint8).unwrap() {
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                assert_eq!(bands_1based, [3, 2, 1]);
                assert_eq!(rescale_min, [0.0, 10.0, 20.0]);
                assert_eq!(rescale_max, [100.0, 200.0, 255.0]);
            }
            other => panic!("expected Rgb, got {other:?}"),
        }

        // 6. Out-of-range band ref falls back to ExprVm / ExprRgb.
        let mut q_oob = base_query();
        q_oob.expr_raw = Some("b5");
        assert!(matches!(
            build_render_style(&q_oob, 3, SampleType::Float32).unwrap(),
            RenderStyle::ExprVm { .. }
        ));

        // 7. Real math expressions stay on ExprVm / ExprRgb.
        let mut q_ndvi = base_query();
        q_ndvi.expr_raw = Some("(b2-b1)/(b2+b1)");
        assert!(matches!(
            build_render_style(&q_ndvi, 4, SampleType::Uint16).unwrap(),
            RenderStyle::ExprVm { .. }
        ));

        let mut q_rgb_math = base_query();
        q_rgb_math.expr_raw = Some("b4*1.0;b3;b2");
        assert!(matches!(
            build_render_style(&q_rgb_math, 4, SampleType::Uint16).unwrap(),
            RenderStyle::ExprRgb { .. }
        ));
    }

    #[tokio::test]
    async fn direct_band_fast_path_is_bit_identical_to_expr_vm() {
        use std::sync::Arc;

        use cogzilla_io::{MemoryByteStore, OpenedCog};
        use cogzilla_kernel::OutputFormat;
        use cogzilla_proj::CrsModel;
        use cogzilla_raster::Affine2D;
        use cogzilla_tiff::{
            ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig, Predictor,
        };

        use crate::bbox::render_crs_bbox_style_with_ortho;
        use crate::cog::TilerContext;
        use crate::ortho::OrthoOptions;

        // Build a tiny 8x8 4-band Uint16 COG with non-trivial per-band values & scale/offset.
        let (w, h, spp) = (8u32, 8u32, 4u16);
        let mut raw_bytes = Vec::with_capacity((w * h * u32::from(spp) * 2) as usize);
        for y in 0..h {
            for x in 0..w {
                for b in 0..spp {
                    let v: u16 = 100 + (x as u16) * 130 + (y as u16) * 210 + b * 700;
                    raw_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let pixel_to_crs = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -10.0,
            f: 80.0,
        };
        let ifd = IfdMeta {
            width: w,
            height: h,
            tile_width: w,
            tile_height: h,
            tiles_across: 1,
            tiles_down: 1,
            sample_type: SampleType::Uint16,
            samples_per_pixel: spp,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: cogzilla_tiff::BlockLayout {
                tile_width: w,
                tile_height: h,
                sample_type: SampleType::Uint16,
                samples_per_pixel: spp,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs,
            crs_to_pixel: pixel_to_crs.invert().unwrap(),
            gcp_poly: None,
            tile_offsets: vec![0u64].into_boxed_slice(),
            tile_byte_counts: vec![raw_bytes.len() as u32].into_boxed_slice(),
        };
        let geo_keys = GeoKeys {
            projected_cs_type: Some(3857),
            ..GeoKeys::default()
        };
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            geo_keys,
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: vec![0.5, 0.25, 1.0, 2.0],
            offsets: vec![10.0, -5.0, 0.0, 3.0],
            scales_f64: vec![0.5, 0.25, 1.0, 2.0],
            offsets_f64: vec![10.0, -5.0, 0.0, 3.0],
            band_metadata: vec![Vec::new(); 4],
            band_descriptions: vec![String::new(); 4],
            color_map: None,
            ifds: vec![ifd].into(),
        };
        let store = MemoryByteStore::new();
        store.insert("mem://trivial_expr.tif", raw_bytes);
        let cog = Arc::new(OpenedCog::from_index(1, "mem://trivial_expr.tif", index));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let bbox = [0.0, 0.0, 80.0, 80.0];
        let crs = CrsModel::Epsg3857;

        let ortho = OrthoOptions::default();

        // Compare SingleBand vs ExprVm("b1") across RawRgba and RawF32, unscale=false and true.
        let single_direct = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 4000.0),
            colormap: ColormapName::Viridis,
        };
        let single_vm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1").unwrap(),
            rescale: (0.0, 4000.0),
            colormap: ColormapName::Viridis,
        };
        for fmt in [OutputFormat::RawRgba, OutputFormat::RawF32] {
            for unscale in [false, true] {
                let mut direct = single_direct.clone();
                if unscale && fmt == OutputFormat::RawRgba {
                    crate::plan::dims::apply_unscale_cogs(
                        &mut direct,
                        std::slice::from_ref(&cog),
                        None,
                    );
                }
                let a = render_crs_bbox_style_with_ortho(
                    &ctx,
                    std::slice::from_ref(&cog),
                    bbox,
                    &crs,
                    8,
                    8,
                    None,
                    &direct,
                    ResampleMode::Nearest,
                    fmt,
                    None,
                    None,
                    None,
                    true,
                    unscale,
                    &ortho,
                )
                .await
                .unwrap();
                let b = render_crs_bbox_style_with_ortho(
                    &ctx,
                    std::slice::from_ref(&cog),
                    bbox,
                    &crs,
                    8,
                    8,
                    None,
                    &single_vm,
                    ResampleMode::Nearest,
                    fmt,
                    None,
                    None,
                    None,
                    true,
                    unscale,
                    &ortho,
                )
                .await
                .unwrap();
                assert_eq!(a, b, "SingleBand vs ExprVm mismatch for {fmt:?} unscale={unscale}");
            }
        }

        // Compare Rgb([4, 3, 2]) vs ExprRgb(["b4", "b3", "b2"]) across RawRgba and RawF32.
        let rgb_direct = RenderStyle::Rgb {
            bands_1based: [4, 3, 2],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [6000.0, 4000.0, 4000.0],
        };
        let rgb_vm = RenderStyle::ExprRgb {
            progs: [
                ExprProgram::compile("b4").unwrap(),
                ExprProgram::compile("b3").unwrap(),
                ExprProgram::compile("b2").unwrap(),
            ],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [6000.0, 4000.0, 4000.0],
        };
        for fmt in [OutputFormat::RawRgba, OutputFormat::RawF32] {
            for unscale in [false, true] {
                let mut direct = rgb_direct.clone();
                if unscale && fmt == OutputFormat::RawRgba {
                    crate::plan::dims::apply_unscale_cogs(
                        &mut direct,
                        std::slice::from_ref(&cog),
                        None,
                    );
                }
                let a = render_crs_bbox_style_with_ortho(
                    &ctx,
                    std::slice::from_ref(&cog),
                    bbox,
                    &crs,
                    8,
                    8,
                    None,
                    &direct,
                    ResampleMode::Nearest,
                    fmt,
                    None,
                    None,
                    None,
                    true,
                    unscale,
                    &ortho,
                )
                .await
                .unwrap();
                let b = render_crs_bbox_style_with_ortho(
                    &ctx,
                    std::slice::from_ref(&cog),
                    bbox,
                    &crs,
                    8,
                    8,
                    None,
                    &rgb_vm,
                    ResampleMode::Nearest,
                    fmt,
                    None,
                    None,
                    None,
                    true,
                    unscale,
                    &ortho,
                )
                .await
                .unwrap();
                assert_eq!(a, b, "Rgb vs ExprRgb mismatch for {fmt:?} unscale={unscale}");
            }
        }
    }

    #[test]
    fn split_expression_outputs_and_resolve_preset() {
        assert_eq!(
            split_expression_outputs("b1;b2;b3", 15).unwrap(),
            vec!["b1", "b2", "b3"]
        );
        assert_eq!(
            split_expression_outputs(" (b2-b1)/(b2+b1) ; ; b3*2 ; ", 15).unwrap(),
            vec!["(b2-b1)/(b2+b1)", "b3*2"]
        );
        assert!(split_expression_outputs("  ; ; ", 15).is_err());
        assert!(split_expression_outputs("b1;b2;b3;b4", 3).is_err());

        assert_eq!(
            resolve_expression_preset("  NDVI  "),
            Some(SpectralExpr::NormalizedDiff)
        );
        assert_eq!(resolve_expression_preset("sar_rgb"), Some(SpectralExpr::SarRgb));
        assert_eq!(resolve_expression_preset("b1 + b2"), None);
    }

    #[test]
    fn expr_cache_evicts_lru_without_clear_all_storm() {
        let cache: BoundedExprCache<String> = BoundedExprCache::new(MAX_EXPR_CACHE_ENTRIES);
        for i in 0..MAX_EXPR_CACHE_ENTRIES {
            let expr = format!("b1 + {i}");
            let prog = ExprProgram::compile(&expr).unwrap();
            cache.insert(expr, prog);
        }
        assert_eq!(cache.len(), MAX_EXPR_CACHE_ENTRIES);

        // Touch the oldest entry (`b1 + 0`) so `b1 + 1` becomes the least-recently-used entry.
        assert!(cache.get("b1 + 0").is_some());

        // Inserting the 513th distinct expression must evict only `b1 + 1`, keeping 512 entries warm.
        let expr_512 = format!("b1 + {MAX_EXPR_CACHE_ENTRIES}");
        let prog_512 = ExprProgram::compile(&expr_512).unwrap();
        cache.insert(expr_512.clone(), prog_512);

        assert_eq!(cache.len(), MAX_EXPR_CACHE_ENTRIES);
        assert!(cache.contains_key("b1 + 0"), "recently touched entry must stay warm");
        assert!(!cache.contains_key("b1 + 1"), "least-recently-used entry must be evicted");
        assert!(cache.contains_key(&expr_512), "newly inserted entry must be cached");
        for i in 2..MAX_EXPR_CACHE_ENTRIES {
            assert!(
                cache.contains_key(&format!("b1 + {i}")),
                "warm entry b1 + {i} must not be cleared"
            );
        }

        // Also exercise compile_expr_cached end-to-end across 513 distinct expressions.
        for i in 0..=MAX_EXPR_CACHE_ENTRIES {
            compile_expr_cached(&format!("b1 * 1 + {i}"), ExprProgram::MAX_OPS).unwrap();
        }
        let default_cache = EXPR_DEFAULT_CACHE.get().expect("default cache initialized");
        assert_eq!(default_cache.len(), MAX_EXPR_CACHE_ENTRIES);
    }

    #[test]
    fn rescale_pairs_inline_to_heap_spill_and_equality() {
        let mut pairs = RescalePairs::new();
        assert!(pairs.is_empty());
        assert_eq!(pairs.len(), 0);
        assert_eq!(pairs, RescalePairs::default());
        assert_eq!(pairs, RescalePairs::empty());
        assert_eq!(pairs.as_slice(), &[]);
        assert!(matches!(pairs.0, RescalePairsInner::Inline { len: 0, .. }));

        let sample = [
            (0.0, 1.0),
            (10.0, 20.0),
            (-1.0, 1.0),
            (100.0, 255.0),
            (2.0, 4.0),
            (5.0, 10.0),
        ];

        for (idx, &pair) in sample.iter().enumerate() {
            pairs.push(pair);
            let expected_len = idx + 1;
            assert_eq!(pairs.len(), expected_len);
            assert!(!pairs.is_empty());
            assert_eq!(pairs.as_slice(), &sample[..expected_len]);
            assert_eq!(&*pairs, &sample[..expected_len]);
            if expected_len <= 4 {
                assert!(matches!(
                    pairs.0,
                    RescalePairsInner::Inline { len, .. } if len as usize == expected_len
                ));
            } else {
                assert!(matches!(pairs.0, RescalePairsInner::Heap(_)));
            }
        }

        let one = RescalePairs::one((0.0, 1.0));
        assert_eq!(one.len(), 1);
        assert_eq!(one.as_slice(), &[(0.0, 1.0)]);

        let from_iter =
            RescalePairs::try_from_iter(sample.iter().copied().map(Ok::<_, ()>)).unwrap();
        assert_eq!(from_iter, pairs);
        assert_eq!(from_iter.as_slice(), &sample[..]);
        assert!(from_iter == sample[..]);
    }
}
