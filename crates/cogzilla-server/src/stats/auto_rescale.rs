//! Zero-extra-RTT overview-backed quantile resolver for `rescale=auto` / `rescale=p<lo>,p<hi>` (#730).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::{ExprProgram, OutputFormat, SpectralExpr};
use cogzilla_raster::SampleType;
use cogzilla_zarr::{
    MultiscalePyramid, SelectedVariable, ZarrCaps, ZarrError, ZarrHierarchy,
    read_strided_chunk_sample_for_band_with_caps,
};
use dashmap::DashMap;
use tokio::sync::OnceCell;

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::engine::{EngineError, TileEngine};
use crate::http::query::{ParsedQuery, RescaleSpec};

/// Maximum number of finite values retained per sorted quantile sketch (`65,536 * 8 B = 512 KiB`).
const MAX_SKETCH_SAMPLES: usize = 65_536;
/// Maximum number of source tiles/chunks sampled when estimating quantiles on a cold miss.
const MAX_SAMPLE_BLOCKS: usize = 16;
/// Maximum number of cached quantile sketches kept in memory per server instance.
const MAX_CACHED_SKETCHES: usize = 4096;

struct CachedSketch {
    sorted: Arc<Vec<f64>>,
    stamp: AtomicU64,
}

type InflightCell = Arc<OnceCell<Result<Arc<Vec<f64>>, String>>>;

struct InflightGuard<'a> {
    map: &'a DashMap<String, InflightCell, ahash::RandomState>,
    key: String,
    cell: InflightCell,
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.map
            .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.cell));
    }
}

/// Process-wide singleflight cache mapping `(dataset_validator, band_or_expr, unscale, nodata)`
/// to a sorted finite `f64` sketch (`<= 65,536` values).
pub struct AutoRescaleCache {
    sketches: DashMap<String, CachedSketch, ahash::RandomState>,
    inflight: DashMap<String, InflightCell, ahash::RandomState>,
    clock: AtomicU64,
}

impl Default for AutoRescaleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoRescaleCache {
    pub fn new() -> Self {
        Self {
            sketches: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            clock: AtomicU64::new(0),
        }
    }

    pub fn clear(&self) {
        self.sketches.clear();
        self.inflight.clear();
    }

    pub fn get_cached(&self, key: &str) -> Option<Arc<Vec<f64>>> {
        let entry = self.sketches.get(key)?;
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        entry.stamp.store(ts, Ordering::Relaxed);
        Some(Arc::clone(&entry.sorted))
    }

    fn insert_bounded(&self, key: String, sorted: Arc<Vec<f64>>) {
        if self.sketches.len() >= MAX_CACHED_SKETCHES && !self.sketches.contains_key(&key) {
            let mut oldest_key: Option<String> = None;
            let mut oldest_stamp = u64::MAX;
            for entry in &self.sketches {
                let s = entry.value().stamp.load(Ordering::Relaxed);
                if s < oldest_stamp {
                    oldest_stamp = s;
                    oldest_key = Some(entry.key().clone());
                }
            }
            if let Some(k) = oldest_key {
                self.sketches.remove(&k);
            }
        }
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.sketches.insert(
            key,
            CachedSketch {
                sorted,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    /// Fetch or compute a sorted sample sketch with per-key async singleflight coalescing.
    pub async fn get_or_sample<F, Fut>(
        &self,
        key: String,
        sample_fn: F,
    ) -> Result<Arc<Vec<f64>>, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Vec<f64>, EngineError>>,
    {
        loop {
            if let Some(hit) = self.get_cached(&key) {
                return Ok(hit);
            }

            let (cell, is_owner) = {
                use dashmap::mapref::entry::Entry;
                match self.inflight.entry(key.clone()) {
                    Entry::Occupied(occ) => (Arc::clone(occ.get()), false),
                    Entry::Vacant(vac) => {
                        let c = Arc::new(OnceCell::new());
                        vac.insert(Arc::clone(&c));
                        (c, true)
                    }
                }
            };

            if is_owner {
                let _guard = InflightGuard {
                    map: &self.inflight,
                    key: key.clone(),
                    cell: Arc::clone(&cell),
                };
                let res = sample_fn().await;
                return match res {
                    Ok(mut vals) => {
                        vals.retain(|v| v.is_finite());
                        vals.sort_by(f64::total_cmp);
                        let arc = Arc::new(vals);
                        self.insert_bounded(key, Arc::clone(&arc));
                        let _ = cell.set(Ok(Arc::clone(&arc)));
                        Ok(arc)
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        let _ = cell.set(Err(msg));
                        Err(e)
                    }
                };
            } else {
                let mut backoff_ms = 1u64;
                loop {
                    if let Some(res) = cell.get() {
                        return match res {
                            Ok(arc) => Ok(Arc::clone(arc)),
                            Err(msg) => Err(EngineError::BadGateway(msg.clone())),
                        };
                    }
                    if let Some(hit) = self.get_cached(&key) {
                        return Ok(hit);
                    }
                    // If the owner task was cancelled (dropped mid-fetch) or the cache was cleared,
                    // `InflightGuard` removed `cell` without populating it; retry ownership.
                    if self.inflight.get(&key).is_none_or(|c| !Arc::ptr_eq(c.value(), &cell)) {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                    backoff_ms = (backoff_ms * 2).min(16);
                }
            }
        }
    }
}

/// Linear-interpolated quantile (`numpy.nanpercentile` / Hyndman-Fan type 7) on a sorted non-empty
/// slice of finite values.
pub fn quantile_from_sorted(sorted: &[f64], p_pct: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (p_pct.clamp(0.0, 100.0) / 100.0) * ((sorted.len() - 1) as f64);
    let lo_idx = (pos.floor() as usize).min(sorted.len() - 1);
    let hi_idx = (pos.ceil() as usize).min(sorted.len() - 1);
    let frac = pos - (lo_idx as f64);
    sorted[lo_idx] + frac * (sorted[hi_idx] - sorted[lo_idx])
}

#[inline]
fn f64_to_finite_f32(v: f64) -> f32 {
    v.clamp(f32::MIN as f64, f32::MAX as f64) as f32
}

#[inline]
fn range_from_sketch(
    sorted: &[f64],
    p_lo: f32,
    p_hi: f32,
    fallback: (f32, f32),
) -> (f32, f32) {
    if sorted.is_empty() {
        return fallback;
    }
    let lo = f64_to_finite_f32(quantile_from_sorted(sorted, f64::from(p_lo)));
    let hi = f64_to_finite_f32(quantile_from_sorted(sorted, f64::from(p_hi)));
    if lo.is_finite() && hi.is_finite() {
        (lo, hi)
    } else {
        fallback
    }
}

fn cog_validator_tag(cog: &OpenedCog) -> String {
    if let Some(v) = cog.remote_validator() {
        format!(
            "{}:{}:{}",
            cog.source_id,
            v.etag.as_deref().unwrap_or(""),
            v.last_modified.as_deref().unwrap_or("")
        )
    } else {
        cog.source_id.to_string()
    }
}

fn format_resolved_etag(specs: &[RescaleSpec], tag: &str) -> String {
    let mut s = format!("ar:{tag}:");
    for (i, r) in specs.iter().enumerate() {
        if i > 0 {
            s.push(';');
        }
        if let RescaleSpec::Numeric(a, b) = *r {
            s.push_str(&format!("{:08x},{:08x}", a.to_bits(), b.to_bits()));
        }
    }
    s
}

#[inline]
fn band_scale_offset(cog: &OpenedCog, band_1based: u16) -> (f64, f64) {
    let i = usize::from(band_1based.saturating_sub(1));
    let sc = cog.index.scales.get(i).copied().unwrap_or(1.0) as f64;
    let off = cog.index.offsets.get(i).copied().unwrap_or(0.0) as f64;
    (sc, off)
}

#[inline]
fn apply_unscale_val(v: f64, unscale: bool, scale: f64, offset: f64) -> f64 {
    if !unscale || !v.is_finite() {
        v
    } else {
        v * scale + offset
    }
}

/// What a single output channel needs from source COGs for percentile estimation.
#[derive(Clone)]
enum AutoChannel {
    Band {
        /// 1-based stack band index (into `cogs` if `cogs.len() > 1`, else into `cogs[0]`).
        stack_band_1based: u16,
        fallback: (f32, f32),
        cache_tag: String,
    },
    Spectral1 {
        expr: SpectralExpr,
        band_1based: u16,
        fallback: (f32, f32),
    },
    Spectral2 {
        expr: SpectralExpr,
        bands: [u16; 2],
        fallback: (f32, f32),
    },
    Spectral3 {
        expr: SpectralExpr,
        bands: [u16; 3],
        fallback: (f32, f32),
    },
    SarRgb {
        bands: [u16; 2],
        /// 0 = VV dB, 1 = VH dB, 2 = VV - VH dB
        component: u8,
        fallback: (f32, f32),
    },
    Expr {
        raw: String,
        prog: ExprProgram,
        fallback: (f32, f32),
    },
}

impl AutoChannel {
    fn fallback(&self) -> (f32, f32) {
        match self {
            Self::Band { fallback, .. }
            | Self::Spectral1 { fallback, .. }
            | Self::Spectral2 { fallback, .. }
            | Self::Spectral3 { fallback, .. }
            | Self::SarRgb { fallback, .. }
            | Self::Expr { fallback, .. } => *fallback,
        }
    }

    fn needed_stack_bands(&self) -> Vec<u16> {
        match self {
            Self::Band { stack_band_1based, .. } => vec![*stack_band_1based],
            Self::Spectral1 { band_1based, .. } => vec![*band_1based],
            Self::Spectral2 { bands, .. } | Self::SarRgb { bands, .. } => bands.to_vec(),
            Self::Spectral3 { bands, .. } => bands.to_vec(),
            Self::Expr { prog, .. } => prog.used_bands.clone(),
        }
    }

    fn cache_key(&self, stack_sig: &str, unscale: bool, nodata: Option<f32>) -> String {
        let nd_bits = nodata.map_or(0u32, f32::to_bits);
        let desc = match self {
            Self::Band { cache_tag, .. } => cache_tag.clone(),
            Self::Spectral1 { expr, band_1based, .. } => format!("sp1:{expr:?}:b{band_1based}"),
            Self::Spectral2 { expr, bands, .. } => format!("sp2:{expr:?}:{}:{}", bands[0], bands[1]),
            Self::Spectral3 { expr, bands, .. } => {
                format!("sp3:{expr:?}:{}:{}:{}", bands[0], bands[1], bands[2])
            }
            Self::SarRgb { bands, component, .. } => {
                format!("sarrgb:{}:{}:{component}", bands[0], bands[1])
            }
            Self::Expr { raw, .. } => format!("expr:{raw}"),
        };
        format!("cog:{stack_sig}:{desc}:u{}:nd{nd_bits:08x}", u8::from(unscale))
    }
}

/// Map a 1-based stack band index to `(cog_slot, actual_band_1based_in_that_cog)`.
#[inline]
fn resolve_stack_slot(
    stack_band_1based: u16,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<(usize, u16), EngineError> {
    if cogs.len() > 1 {
        let slot = usize::from(stack_band_1based.saturating_sub(1));
        if stack_band_1based == 0 || slot >= cogs.len() {
            return Err(EngineError::BadRequest(format!(
                "band {stack_band_1based} out of range (dataset has {} bands)",
                cogs.len()
            )));
        }
        let actual_band = slot_bands
            .and_then(|s| s.get(slot).copied())
            .unwrap_or(1);
        let max_b = cogs[slot].index.full_res().samples_per_pixel;
        if actual_band == 0 || actual_band > max_b {
            return Err(EngineError::BadRequest(format!(
                "band {actual_band} out of range (dataset has {max_b} bands)"
            )));
        }
        Ok((slot, actual_band))
    } else {
        let max_b = cogs[0].index.full_res().samples_per_pixel;
        if stack_band_1based == 0 || stack_band_1based > max_b {
            return Err(EngineError::BadRequest(format!(
                "band {stack_band_1based} out of range (dataset has {max_b} bands)"
            )));
        }
        Ok((0, stack_band_1based))
    }
}

fn default_for_sample(st: SampleType, single: bool) -> (f32, f32) {
    crate::http::default_rescale_for_dtype(st, single)
}

fn build_auto_channels(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    default_bands: u16,
    sample_type: SampleType,
    _fmt: OutputFormat,
    _ct: &str,
) -> Result<(Vec<AutoChannel>, bool), EngineError> {
    if let Some(composed) = crate::http::algorithm_over_expression(pq, Some(sample_type))? {
        return build_auto_channels(&composed, cogs, default_bands, sample_type, _fmt, _ct);
    }
    if let Some(def) = pq.algorithm.as_deref().and_then(lookup_algorithm) {
        if def.kind == AlgorithmKind::Dem {
            return Err(EngineError::BadRequest(format!(
                "rescale=auto / percentile rescale is not supported with terrain/DEM algorithm '{}'",
                def.name
            )));
        }
        let alg_lower = def.name.to_ascii_lowercase();
        let alg = alg_lower.as_str();
        let bands: Vec<u16> = if !pq.bidx.is_empty() {
            pq.bidx.clone()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let whole = crate::http::algorithm_math::whole_numbers(sample_type, pq.unscale);
        let source_range = default_for_sample(sample_type, true);
        if matches!(def.id, AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor)
            && bands.len() >= 3
        {
            let mut ch = Vec::with_capacity(3);
            for &b in &bands[..3] {
                let (expr, range) = crate::http::algorithm_math::integer_band(
                    alg,
                    b,
                    whole,
                    pq.cast_dtype.as_deref(),
                );
                let prog = ExprProgram::compile(&expr).map_err(EngineError::BadRequest)?;
                ch.push(AutoChannel::Expr {
                    raw: expr,
                    prog,
                    fallback: range.unwrap_or(source_range),
                });
            }
            return Ok((ch, true));
        }
        let expr_str = crate::http::algorithm_math::band_math(
            alg,
            &bands,
            whole,
            pq.cast_dtype.as_deref(),
            pq.threshold,
        )
        .map_err(EngineError::BadRequest)?;
        let fallback = match def.id {
            AlgorithmId::NormalizedIndex => (-1.0, 1.0),
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                crate::http::algorithm_math::integer_band(
                    alg,
                    bands[0],
                    whole,
                    pq.cast_dtype.as_deref(),
                )
                .1
                .unwrap_or(source_range)
            }
            AlgorithmId::Bitonal => (0.0, 255.0),
            AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
            _ => source_range,
        };
        let prog = ExprProgram::compile(&expr_str).map_err(EngineError::BadRequest)?;
        return Ok((
            vec![AutoChannel::Expr {
                raw: expr_str,
                prog,
                fallback,
            }],
            false,
        ));
    }

    if let Some(raw_expr) = &pq.expr_raw {
        if let Some(preset) = SpectralExpr::from_str_opt(raw_expr) {
            return match preset {
                SpectralExpr::Db => {
                    let b = pq.bidx.first().copied().unwrap_or(1);
                    Ok((
                        vec![AutoChannel::Spectral1 {
                            expr: preset,
                            band_1based: b,
                            fallback: (-25.0, 0.0),
                        }],
                        false,
                    ))
                }
                SpectralExpr::SarRgb => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 0,
                                fallback: (-20.0, 0.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 1,
                                fallback: (-25.0, -5.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 2,
                                fallback: (0.0, 15.0),
                            },
                        ],
                        true,
                    ))
                }
                SpectralExpr::Evi => {
                    let bs = if pq.bidx.len() >= 3 {
                        [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
                    } else {
                        [1, 2, 3]
                    };
                    Ok((
                        vec![AutoChannel::Spectral3 {
                            expr: preset,
                            bands: bs,
                            fallback: (-0.2, 0.8),
                        }],
                        false,
                    ))
                }
                _ => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![AutoChannel::Spectral2 {
                            expr: preset,
                            bands: bs,
                            fallback: (-1.0, 1.0),
                        }],
                        false,
                    ))
                }
            };
        }

        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(EngineError::BadRequest("empty expression".into()));
        }
        let multi_default = if parts.len() == 3 {
            default_for_sample(sample_type, false)
        } else {
            (-1.0, 1.0)
        };
        let mut ch = Vec::with_capacity(parts.len());
        for p in parts {
            let prog = ExprProgram::compile_with_limit(p, pq.expr_op_budget)
                .map_err(EngineError::BadRequest)?;
            ch.push(AutoChannel::Expr {
                raw: p.to_string(),
                prog,
                fallback: multi_default,
            });
        }
        let is_three = ch.len() == 3;
        return Ok((ch, is_three));
    }

    if !pq.bidx.is_empty() && pq.bidx.len() != 1 && pq.bidx.len() != 3 {
        let fallback = default_for_sample(sample_type, false);
        let ch = pq
            .bidx
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, false));
    }

    if pq.bidx.len() == 3 || (pq.bidx.is_empty() && default_bands >= 3) {
        let bs = if pq.bidx.len() == 3 {
            [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
        } else {
            [1, 2, 3]
        };
        let fallback = default_for_sample(sample_type, false);
        let ch = bs
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, true));
    }

    let b = pq.bidx.first().copied().unwrap_or(1);
    let fallback = default_for_sample(sample_type, true);
    let _ = cogs;
    Ok((
        vec![AutoChannel::Band {
            stack_band_1based: b,
            fallback,
            cache_tag: format!("b{b}"),
        }],
        false,
    ))
}

fn sample_single_cog_band_values(
    cog: &OpenedCog,
    sample: &CoarseBlockSample,
    actual_band: u16,
    unscale: bool,
) -> Vec<f64> {
    let ifd = &cog.index.ifds[sample.ifd_idx];
    let tile_w = ifd.tile_width as usize;
    let mut total_px = 0usize;
    for pos in 0..sample.tile_coords.len() {
        if let Some(band) = sample.band_at(pos, actual_band) {
            total_px += (band.width as usize) * (band.height as usize);
        }
    }
    if total_px == 0 {
        return Vec::new();
    }
    let stride = (total_px / MAX_SKETCH_SAMPLES).max(1);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for pos in 0..sample.tile_coords.len() {
        let Some(band) = sample.band_at(pos, actual_band) else {
            continue;
        };
        if band.stats.all_nodata {
            counter += (band.width as usize) * (band.height as usize);
            continue;
        }
        let vw = band.width as usize;
        let vh = band.height as usize;
        let row_stride = if tile_w > 0 && vh * tile_w <= band.data.len() {
            tile_w
        } else {
            vw
        };
        for ly in 0..vh {
            let row_base = ly * row_stride;
            for lx in 0..vw {
                let idx = counter;
                counter += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                let raw = band.data.get_f64(row_base + lx);
                let val = apply_unscale_val(raw, unscale, sc, off);
                if val.is_finite() {
                    out.push(val);
                    if out.len() >= MAX_SKETCH_SAMPLES {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Sample a single value at integer overview pixel `(col, row)` from `CoarseBlockSample`.
fn sample_at_cog_px(
    cog: &OpenedCog,
    sample: &CoarseBlockSample,
    actual_band: u16,
    col_f: f64,
    row_f: f64,
    unscale: bool,
) -> Option<f64> {
    if !col_f.is_finite() || !row_f.is_finite() || col_f < 0.0 || row_f < 0.0 {
        return None;
    }
    let ifd = &cog.index.ifds[sample.ifd_idx];
    let col = col_f.floor() as u32;
    let row = row_f.floor() as u32;
    if col >= ifd.width || row >= ifd.height {
        return None;
    }
    let tx = col / ifd.tile_width.max(1);
    let ty = row / ifd.tile_height.max(1);
    let lx = (col % ifd.tile_width.max(1)) as usize;
    let ly = (row % ifd.tile_height.max(1)) as usize;
    let pos = sample.tile_coords.iter().position(|&(x, y)| x == tx && y == ty)?;
    let band = sample.band_at(pos, actual_band)?;
    if band.stats.all_nodata || lx >= band.width as usize || ly >= band.height as usize {
        return None;
    }
    let tile_w = ifd.tile_width as usize;
    let vh = band.height as usize;
    let row_stride = if tile_w > 0 && vh * tile_w <= band.data.len() {
        tile_w
    } else {
        band.width as usize
    };
    let raw = band.data.get_f64(ly * row_stride + lx);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let val = apply_unscale_val(raw, unscale, sc, off);
    val.is_finite().then_some(val)
}

fn eval_channel_from_band_vals(ch: &AutoChannel, stack_vals: &[Option<f64>]) -> Option<f64> {
    let get = |b1: u16| -> Option<f64> {
        let v = stack_vals.get(usize::from(b1.saturating_sub(1))).copied().flatten()?;
        v.is_finite().then_some(v)
    };
    let out = match ch {
        AutoChannel::Band { stack_band_1based, .. } => return get(*stack_band_1based),
        AutoChannel::Spectral1 { expr, band_1based, .. } => {
            f64::from(expr.eval1(get(*band_1based)? as f32))
        }
        AutoChannel::Spectral2 { expr, bands, .. } => {
            f64::from(expr.eval2(get(bands[0])? as f32, get(bands[1])? as f32))
        }
        AutoChannel::Spectral3 { expr, bands, .. } => f64::from(expr.eval3(
            get(bands[0])? as f32,
            get(bands[1])? as f32,
            get(bands[2])? as f32,
        )),
        AutoChannel::SarRgb { bands, component, .. } => {
            let p0 = get(bands[0])? as f32;
            let p1 = get(bands[1])? as f32;
            if p0 <= 0.0 || p1 <= 0.0 {
                return None;
            }
            let vv = 10.0 * p0.log10();
            let vh = 10.0 * p1.log10();
            match component {
                0 => f64::from(vv),
                1 => f64::from(vh),
                _ => f64::from(vv - vh),
            }
        }
        AutoChannel::Expr { prog, .. } => {
            let allow_missing = prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where);
            let max_b = prog.used_bands.iter().copied().max().unwrap_or(0) as usize;
            let mut args = vec![f32::NAN; max_b];
            let mut any_valid = false;
            for &b in &prog.used_bands {
                match get(b) {
                    Some(v) => {
                        args[usize::from(b - 1)] = v as f32;
                        any_valid = true;
                    }
                    None if allow_missing => {
                        args[usize::from(b - 1)] = f32::NAN;
                    }
                    None => return None,
                }
            }
            if !any_valid && !prog.used_bands.is_empty() {
                return None;
            }
            f64::from(prog.eval(&args))
        }
    };
    out.is_finite().then_some(out)
}

fn sample_channel_from_preloaded(
    ch: &AutoChannel,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    preloaded: &[CoarseBlockSample],
    unscale: bool,
) -> Result<Vec<f64>, EngineError> {
    if let AutoChannel::Band { stack_band_1based, .. } = ch {
        let (slot, actual_band) = resolve_stack_slot(*stack_band_1based, cogs, slot_bands)?;
        return Ok(sample_single_cog_band_values(
            &cogs[slot],
            &preloaded[slot],
            actual_band,
            unscale,
        ));
    }

    let needed = ch.needed_stack_bands();
    let mut band_map: Vec<(u16, usize, u16)> = Vec::with_capacity(needed.len());
    for b in needed {
        let (slot, actual_b) = resolve_stack_slot(b, cogs, slot_bands)?;
        band_map.push((b, slot, actual_b));
    }

    // Use the first referenced COG's coarsest sample as the driving pixel grid.
    let ref_slot = band_map.first().map_or(0, |&(_, s, _)| s);
    let ref_cog = &cogs[ref_slot];
    let ref_sample = &preloaded[ref_slot];
    let ref_ifd = &ref_cog.index.ifds[ref_sample.ifd_idx];
    let ref_tile_w = ref_ifd.tile_width as usize;

    let mut total_px = 0usize;
    let first_actual = band_map.first().map_or(1, |&(_, _, ab)| ab);
    for pos in 0..ref_sample.tile_coords.len() {
        if let Some(band) = ref_sample.band_at(pos, first_actual) {
            total_px += (band.width as usize) * (band.height as usize);
        }
    }
    if total_px == 0 {
        return Ok(Vec::new());
    }
    let stride = (total_px / MAX_SKETCH_SAMPLES).max(1);

    let same_grid_all = band_map.iter().all(|&(_, s, _)| {
        let s_ifd = &cogs[s].index.ifds[preloaded[s].ifd_idx];
        s_ifd.width == ref_ifd.width
            && s_ifd.height == ref_ifd.height
            && s_ifd.tile_width == ref_ifd.tile_width
            && s_ifd.tile_height == ref_ifd.tile_height
            && preloaded[s].tile_coords == ref_sample.tile_coords
            && crate::engine::multi_cog::geo_keys_match(
                &cogs[s].index.geo_keys,
                &ref_cog.index.geo_keys,
            )
            && crate::engine::multi_cog::affines_match(&s_ifd.pixel_to_crs, &ref_ifd.pixel_to_crs)
    });

    // For heterogeneous grids/CRSes, build CrsModel projections for exact geographic pairing
    // instead of pairing raw normalized (u_norm, v_norm) pixel coordinates.
    let mut slot_crs_models: Vec<Option<(cogzilla_proj::CrsModel, bool)>> = vec![None; cogs.len()];
    if !same_grid_all {
        let ref_crs = cogzilla_proj::CrsModel::from_geo_keys(&ref_cog.index.geo_keys)
            .map_err(|_| {
                EngineError::BadRequest(
                    "rescale=auto requires valid CRS georeferencing across heterogeneous-grid assets; supply numeric rescale=min,max".into(),
                )
            })?;
        slot_crs_models[ref_slot] = Some((ref_crs, true));
        for &(_, slot, _) in &band_map {
            if slot_crs_models[slot].is_none() {
                let same_crs = crate::engine::multi_cog::geo_keys_match(
                    &cogs[slot].index.geo_keys,
                    &ref_cog.index.geo_keys,
                );
                let s_crs = cogzilla_proj::CrsModel::from_geo_keys(&cogs[slot].index.geo_keys)
                    .map_err(|_| {
                        EngineError::BadRequest(
                            "rescale=auto requires valid CRS georeferencing across heterogeneous-grid assets; supply numeric rescale=min,max".into(),
                        )
                    })?;
                slot_crs_models[slot] = Some((s_crs, same_crs));
            }
        }
    }

    let allow_missing = matches!(
        ch,
        AutoChannel::Expr { prog, .. } if prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where)
    );
    let max_stack_b = band_map.iter().map(|&(sb, _, _)| sb).max().unwrap_or(0) as usize;
    let mut stack_vals = vec![None; max_stack_b];
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for (pos, &(tx, ty)) in ref_sample.tile_coords.iter().enumerate() {
        let Some(ref_band) = ref_sample.band_at(pos, first_actual) else {
            continue;
        };
        let vw = ref_band.width as usize;
        let vh = ref_band.height as usize;
        if ref_band.stats.all_nodata {
            counter += vw * vh;
            continue;
        }
        let row_stride = if ref_tile_w > 0 && vh * ref_tile_w <= ref_band.data.len() {
            ref_tile_w
        } else {
            vw
        };
        for ly in 0..vh {
            let row_base = ly * row_stride;
            for lx in 0..vw {
                let idx = counter;
                counter += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                stack_vals.fill(None);
                let mut ok = true;
                if same_grid_all {
                    for &(sb, slot, actual_b) in &band_map {
                        let Some(band) = preloaded[slot].band_at(pos, actual_b) else {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        };
                        let raw = band.data.get_f64(row_base + lx);
                        let (sc, off) = band_scale_offset(&cogs[slot], actual_b);
                        let val = apply_unscale_val(raw, unscale, sc, off);
                        if !val.is_finite() {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        }
                        stack_vals[usize::from(sb - 1)] = Some(val);
                    }
                } else {
                    let g_col = (tx * ref_ifd.tile_width) as f64 + (lx as f64) + 0.5;
                    let g_row = (ty * ref_ifd.tile_height) as f64 + (ly as f64) + 0.5;
                    let (rx, ry) = ref_ifd.pixel_to_crs.forward(g_col, g_row);
                    let ref_crs = &slot_crs_models[ref_slot].as_ref().unwrap().0;
                    let mut lonlat_cached: Option<(f64, f64)> = None;
                    for &(sb, slot, actual_b) in &band_map {
                        let (slot_crs, same_crs) = slot_crs_models[slot].as_ref().unwrap();
                        let (sx, sy) = if *same_crs {
                            (rx, ry)
                        } else {
                            let (lon, lat) = match lonlat_cached {
                                Some(ll) => ll,
                                None => {
                                    let ll = ref_crs.to_lonlat_deg(rx, ry);
                                    lonlat_cached = Some(ll);
                                    ll
                                }
                            };
                            if !lon.is_finite() || !lat.is_finite() {
                                if allow_missing {
                                    continue;
                                }
                                ok = false;
                                break;
                            }
                            slot_crs.from_lonlat_deg(lon, lat)
                        };
                        let slot_ifd = &cogs[slot].index.ifds[preloaded[slot].ifd_idx];
                        let (scol, srow) = slot_ifd.crs_to_pixel.forward(sx, sy);
                        let Some(val) = sample_at_cog_px(
                            &cogs[slot],
                            &preloaded[slot],
                            actual_b,
                            scol,
                            srow,
                            unscale,
                        ) else {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        };
                        stack_vals[usize::from(sb - 1)] = Some(val);
                    }
                }
                if ok && let Some(v) = eval_channel_from_band_vals(ch, &stack_vals) {
                    out.push(v);
                    if out.len() >= MAX_SKETCH_SAMPLES {
                        return Ok(out);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Resolve any `RescaleSpec::Percentile` entries in `pq.rescale` using cached overview quantile
/// sketches (`AutoRescaleCache`) before [`crate::http::build_band_request`] runs.
///
/// Returns `Ok(Some(etag_salt))` if percentiles were resolved (so callers can fold the resolved
/// numeric bounds and source validator into the response `ETag` while keeping warm `TileCache`
/// keys path+query based), or `Ok(None)` immediately when no percentile rescale was requested.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_cog_rescale(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<Option<String>, EngineError> {
    if !pq.has_percentile_rescale() {
        return Ok(None);
    }
    if cogs.is_empty() {
        return Err(EngineError::BadRequest("no dataset URL provided".into()));
    }
    if pq.rescale.len() > 1 && pq.rescale.iter().any(RescaleSpec::is_percentile) {
        // Each slot validates normally below.
    }

    let (mut channels, is_three_band) =
        build_auto_channels(pq, cogs, default_bands, sample_type, fmt, ct)?;

    // Single `rescale=auto` on 3-band RGB / multi-band output expands to independent per-band
    // stretches `[p_lo_b, p_hi_b]`, matching #730's resolved multi-band RGB semantics.
    let target_specs: Vec<RescaleSpec> = if pq.rescale.len() == 1 && channels.len() > 1 {
        if pq.rescale[0].is_percentile() {
            vec![pq.rescale[0]; channels.len()]
        } else {
            return Ok(None);
        }
    } else if pq.rescale.len() == channels.len() {
        pq.rescale.clone()
    } else if channels.len() == 3 && pq.rescale.len() > 1 {
        return Err(EngineError::BadRequest(format!(
            "rescale count ({}) does not match band count (3); expected 1 or 3 rescale ranges",
            pq.rescale.len()
        )));
    } else if channels.len() == 1 && pq.rescale.len() > 1 {
        return Err(EngineError::BadRequest(format!(
            "expected 1 rescale pair for single-band output, got {}",
            pq.rescale.len()
        )));
    } else {
        // e.g. MultiBand / CustomExprMulti with partial count: resolve matching prefix.
        let n = pq.rescale.len().min(channels.len());
        channels.truncate(n);
        pq.rescale[..n].to_vec()
    };

    // Build stable dataset stack signature covering all referenced COGs + `slot_bands`.
    let mut stack_sig = String::new();
    for (idx, cog) in cogs.iter().enumerate() {
        if idx > 0 {
            stack_sig.push(',');
        }
        stack_sig.push_str(&cog_validator_tag(cog));
        if let Some(sb) = slot_bands.and_then(|s| s.get(idx)) {
            stack_sig.push_str(&format!(".s{sb}"));
        }
    }

    // Check which percentile channels are misses in `engine.auto_rescale_cache` first.
    let mut keys: Vec<Option<String>> = vec![None; channels.len()];
    let mut cached_sketches: Vec<Option<Arc<Vec<f64>>>> = vec![None; channels.len()];
    let mut per_cog_bands: Vec<Vec<u16>> = vec![Vec::new(); cogs.len()];
    let mut any_miss = false;

    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        if !spec.is_percentile() {
            continue;
        }
        let k = ch.cache_key(&stack_sig, pq.unscale, pq.nodata);
        if let Some(hit) = engine.auto_rescale_cache.get_cached(&k) {
            cached_sketches[i] = Some(hit);
        } else {
            any_miss = true;
            for stack_b in ch.needed_stack_bands() {
                let (slot, actual_b) = resolve_stack_slot(stack_b, cogs, slot_bands)?;
                per_cog_bands[slot].push(actual_b);
            }
        }
        keys[i] = Some(k);
    }

    // Fetch all uncached overview blocks in at most one coalesced batch per COG!
    let preloaded: Option<Arc<Vec<CoarseBlockSample>>> = if any_miss {
        let mut loaded = Vec::with_capacity(cogs.len());
        for (slot, cog) in cogs.iter().enumerate() {
            if per_cog_bands[slot].is_empty() {
                loaded.push(CoarseBlockSample {
                    ifd_idx: 0,
                    tile_coords: Vec::new(),
                    planar: false,
                    planes: Vec::new(),
                    tiles: Vec::new(),
                });
            } else {
                let s = engine
                    .store
                    .sample_coarse_blocks(cog, &per_cog_bands[slot], MAX_SAMPLE_BLOCKS, true)
                    .await?;
                loaded.push(s);
            }
        }
        Some(Arc::new(loaded))
    } else {
        None
    };

    let mut resolved = Vec::with_capacity(channels.len());
    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        match *spec {
            RescaleSpec::Numeric(a, b) => resolved.push(RescaleSpec::Numeric(a, b)),
            RescaleSpec::Percentile(p_lo, p_hi) => {
                let sketch = if let Some(hit) = cached_sketches[i].take() {
                    hit
                } else {
                    let key = keys[i].take().expect("key set for percentile channel");
                    let pre = Arc::clone(preloaded.as_ref().expect("preloaded for miss"));
                    let ch_clone = ch.clone();
                    let cogs_vec = cogs.to_vec();
                    let slot_vec = slot_bands.map(|s| s.to_vec());
                    let unscale = pq.unscale;
                    engine
                        .auto_rescale_cache
                        .get_or_sample(key, || async move {
                            sample_channel_from_preloaded(
                                &ch_clone,
                                &cogs_vec,
                                slot_vec.as_deref(),
                                &pre,
                                unscale,
                            )
                        })
                        .await?
                };
                let (lo, hi) =
                    range_from_sketch(&sketch, p_lo, p_hi, ch.fallback());
                resolved.push(RescaleSpec::Numeric(lo, hi));
            }
        }
    }

    let _ = is_three_band;
    let etag_salt = format_resolved_etag(&resolved, &stack_sig);
    pq.rescale = resolved;
    Ok(Some(etag_salt))
}

/// Resolve an optional Zarr `RescaleSpec::Percentile` against the coarsest `multiscales` pyramid
/// level (or a strided `<= 16`-chunk sample when no `multiscales` pyramid exists / `?group=` is
/// explicitly pinned).
///
/// Returns `Ok(Some(etag_salt))` when a percentile was resolved, or `Ok(None)` if numeric/absent.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_zarr_rescale(
    engine: &TileEngine,
    store: &crate::http::zarr::ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &SelectedVariable<'_>,
    group_path: Option<&str>,
    variable: Option<&str>,
    band_idx: Option<u64>,
    rescale: &mut Option<RescaleSpec>,
    expression: Option<&str>,
    algorithm: Option<&str>,
    threshold: f32,
    unscale: bool,
    nodata: Option<f32>,
    validator: &str,
) -> Result<Option<String>, ZarrError> {
    let Some(RescaleSpec::Percentile(p_lo, p_hi)) = *rescale else {
        return Ok(None);
    };
    let zarr_alg_id = if let Some(alg_name) = algorithm {
        if let Some(def) = lookup_algorithm(alg_name) {
            if def.kind == AlgorithmKind::Dem {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{}'",
                        def.name
                    ),
                });
            }
            Some(def.id)
        } else {
            None
        }
    } else {
        None
    };
    let expr_prog: Option<ExprProgram> = if let Some(raw) = expression {
        Some(
            ExprProgram::compile(raw.trim()).map_err(|detail| ZarrError::InvalidSelection {
                detail,
            })?,
        )
    } else {
        None
    };

    // Prefer coarsest multiscale pyramid level when no explicit `?group=` was pinned.
    let mut sample_group = group_path.map(str::to_string);
    let mut sample_var_name = variable.map(str::to_string);
    if group_path.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(hierarchy, &root_g, variable)
        && let Some(coarsest) = pyr.levels.last()
    {
        sample_group = Some(coarsest.group_path.clone());
        sample_var_name = Some(coarsest.variable.clone());
    }

    let target_var = cogzilla_zarr::select_variable(
        hierarchy,
        sample_group.as_deref(),
        sample_var_name.as_deref(),
    )
    .unwrap_or_else(|_| sel_var.clone());

    let alg_key = algorithm.unwrap_or("");
    let key = format!(
        "zarr:{validator}:{}:{}:b{}:u{}:nd{:08x}:ex{}:alg{alg_key}:th{:08x}",
        sample_group.as_deref().unwrap_or(""),
        target_var.name,
        band_idx.unwrap_or(0),
        u8::from(unscale),
        nodata.map_or(0u32, f32::to_bits),
        expression.unwrap_or(""),
        threshold.to_bits(),
    );

    let caps = ZarrCaps::from_env();
    let sample_prefix = target_var.store_prefix.clone();
    let sample_meta = target_var.meta.clone();
    let expr_for_sample = expr_prog.clone();

    let sketch = engine
        .auto_rescale_cache
        .get_or_sample(key, || async move {
            let sampled = read_strided_chunk_sample_for_band_with_caps(
                store,
                &sample_prefix,
                &sample_meta,
                band_idx,
                MAX_SAMPLE_BLOCKS,
                16,
                &caps,
            )
            .await
            .map_err(|e| match e {
                ZarrError::NotFound { key } => EngineError::NotFound(key),
                ZarrError::UpstreamRefused { .. } => {
                    EngineError::Io(cogzilla_io::IoError::Forbidden(e.to_string()))
                }
                ZarrError::UpstreamTimeout { .. } => {
                    EngineError::RequestTimeout(e.to_string())
                }
                ZarrError::UpstreamError { .. } | ZarrError::MissingChunk { .. } => {
                    EngineError::BadGateway(e.to_string())
                }
                other => EngineError::BadRequest(other.to_string()),
            })?;

            let tile_w = sampled.tile_w as usize;
            let (sc, off) = sampled
                .scale_offset
                .map_or((1.0, 0.0), |(s, o)| (s as f64, o as f64));
            let nd_f64 = nodata.and_then(|v| if v.is_nan() { None } else { Some(v as f64) });
            let mut total_px = 0usize;
            for b in sampled.blocks.iter().flatten() {
                total_px += (b.width as usize) * (b.height as usize);
            }
            if total_px == 0 {
                return Ok(Vec::new());
            }
            let stride = (total_px / MAX_SKETCH_SAMPLES).max(1);
            let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
            let mut counter = 0usize;
            for b in sampled.blocks.iter().flatten() {
                let vw = b.width as usize;
                let vh = b.height as usize;
                let row_stride = if tile_w > 0 && vh * tile_w <= b.data.len() {
                    tile_w
                } else {
                    vw
                };
                for ly in 0..vh {
                    let row_base = ly * row_stride;
                    for lx in 0..vw {
                        let idx = counter;
                        counter += 1;
                        if !idx.is_multiple_of(stride) {
                            continue;
                        }
                        let raw = b.data.get_f64(row_base + lx);
                        if !raw.is_finite() {
                            continue;
                        }
                        if let Some(nd) = nd_f64
                            && (raw - nd).abs() < 1e-6
                        {
                            continue;
                        }
                        let val = apply_unscale_val(raw, unscale, sc, off);
                        let mut final_v = if let Some(ref prog) = expr_for_sample {
                            f64::from(prog.eval(&[val as f32]))
                        } else {
                            val
                        };
                        if final_v.is_finite() {
                            final_v = match zarr_alg_id {
                                Some(AlgorithmId::Ceil) => final_v.ceil(),
                                Some(AlgorithmId::Floor) => final_v.floor(),
                                Some(AlgorithmId::Bitonal) => {
                                    if final_v >= f64::from(threshold) { 255.0 } else { 0.0 }
                                }
                                _ => final_v,
                            };
                        }
                        if final_v.is_finite() {
                            out.push(final_v);
                            if out.len() >= MAX_SKETCH_SAMPLES {
                                return Ok(out);
                            }
                        }
                    }
                }
            }
            Ok(out)
        })
        .await
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;

    let fallback = if expression.is_some() {
        (-1.0, 1.0)
    } else {
        default_for_sample(sel_var.meta.dtype, true)
    };
    let (lo, hi) = range_from_sketch(&sketch, p_lo, p_hi, fallback);
    let resolved = RescaleSpec::Numeric(lo, hi);
    *rescale = Some(resolved);
    Ok(Some(format_resolved_etag(&[resolved], validator)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_from_sorted_matches_linear_interpolation() {
        let vals = [0.0, 10.0, 20.0, 30.0, 40.0];
        assert!((quantile_from_sorted(&vals, 0.0) - 0.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 25.0) - 10.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 50.0) - 20.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 100.0) - 40.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 12.5) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn quantile_empty_sketch_uses_fallback() {
        let (lo, hi) = range_from_sketch(&[], 2.0, 98.0, (0.0, 65535.0));
        assert_eq!((lo, hi), (0.0, 65535.0));
    }

    #[tokio::test]
    async fn singleflight_16_way_coalesces_to_one_sample_call() {
        let cache = Arc::new(AutoRescaleCache::new());
        let calls = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let c = Arc::clone(&cache);
            let n = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                c.get_or_sample("k1".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                    Ok(vec![100.0, 0.0, 50.0, f64::NAN])
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let sk = h.await.unwrap();
            assert_eq!(&*sk, &[0.0, 50.0, 100.0]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
