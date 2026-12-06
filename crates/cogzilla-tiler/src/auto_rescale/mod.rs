//! Overview-backed percentile rescale cache and quantile sketch utilities.
//!
//! Computes and caches sorted finite `f64` quantile sketches from coarse overview
//! blocks so percentile-based rescaling avoids repeated overview reads.
//! Store-generic and `wasm32`-clean: singleflight coalescing uses `tokio::sync::Notify` on
//! `native-io` and runs inline on `wasm32` / `!native-io`.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

#[cfg(all(feature = "zarr", feature = "server-compat"))]
use cogzilla_zarr::{
    MultiscalePyramid, SelectedVariable, ZarrCaps, ZarrError, ZarrHierarchy, ZarrStore,
    read_strided_chunk_sample_with_nodata,
};
#[cfg(all(feature = "zarr", feature = "server-compat"))]
use cogzilla_kernel::ExprProgram;

#[cfg(all(feature = "zarr", feature = "server-compat"))]
use crate::algorithms::{AlgorithmId, lookup_algorithm};
use crate::error::TilerError;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::BroadcastClaim;
use cogzilla_io::{BroadcastFlight, ByteBudget, StampedMapEvictTarget, SyncMap};

/// Maximum number of finite values retained per sorted quantile sketch (`65,536 * 8 B = 512 KiB`).
pub const MAX_SKETCH_SAMPLES: usize = 65_536;
/// Maximum number of source tiles/chunks sampled when estimating quantiles on a cold miss.
pub const MAX_SAMPLE_BLOCKS: usize = 16;
/// Maximum number of cached quantile sketches kept in memory per instance.
const MAX_CACHED_SKETCHES: usize = 4096;
/// Maximum number of recently evicted source IDs remembered so an in-flight sample cannot
/// publish an orphaned sketch after [`AutoRescaleCache::evict_sources`] runs.
const MAX_EVICTED_SOURCES: usize = 256;

struct CachedSketch {
    sorted: Arc<Vec<f64>>,
    /// `OpenedCog::source_id` of every source the sketch was sampled from.
    source_ids: Box<[u64]>,
    stamp: AtomicU64,
}

fn sort_finite_sketch(mut vals: Vec<f64>) -> Arc<Vec<f64>> {
    vals.retain(|v| v.is_finite());
    vals.sort_by(f64::total_cmp);
    Arc::new(vals)
}

/// Process-wide singleflight cache mapping `(dataset_validator, band_or_expr, unscale, nodata)`
/// to a sorted finite `f64` sketch (`<= 65,536` values).
pub struct AutoRescaleCache {
    sketches: SyncMap<String, CachedSketch>,
    flights: Arc<BroadcastFlight<String, Vec<f64>, TilerError>>,
    /// Bounded ring of recently evicted source IDs so an in-flight sample cannot publish an
    /// orphaned sketch after [`Self::evict_sources`] runs. Lock order: `flights` -> `evicted_sources`
    /// -> `sketches`.
    evicted_sources: std::sync::Mutex<VecDeque<u64>>,
    budget: ByteBudget,
}

impl std::fmt::Debug for AutoRescaleCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutoRescaleCache")
            .field("sketches_len", &self.sketches.len())
            .finish_non_exhaustive()
    }
}

impl Default for AutoRescaleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoRescaleCache {
    pub fn new() -> Self {
        Self::with_capacity(MAX_CACHED_SKETCHES)
    }

    fn with_capacity(max_sketches: usize) -> Self {
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let flights = Arc::new(BroadcastFlight::new());
        Self {
            sketches: SyncMap::new(),
            flights,
            evicted_sources: std::sync::Mutex::new(VecDeque::new()),
            budget: ByteBudget::new(max_sketches.max(1) as u64),
        }
    }

    pub fn clear(&self) {
        self.flights.clear(false, || {
            self.evicted_sources
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.sketches.clear();
        });
    }

    fn insert_checked_locked(
        &self,
        key: String,
        sorted: Arc<Vec<f64>>,
        source_ids: &[u64],
    ) -> bool {
        if !source_ids.is_empty() {
            let evicted = self
                .evicted_sources
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if source_ids.iter().any(|id| evicted.contains(id)) {
                return false;
            }
        }
        let ts = self.budget.touch();
        self.sketches.insert(
            key,
            CachedSketch {
                sorted,
                source_ids: source_ids.into(),
                stamp: AtomicU64::new(ts),
            },
        );
        true
    }

    fn evict_if_over_budget(&self) {
        if (self.sketches.len() as u64) > self.budget.max_bytes() {
            let target = StampedMapEvictTarget::count_bounded(&self.sketches, |e| &e.stamp);
            self.budget.evict_to_budget(&target);
        }
    }

    /// Evict only cached rescale sketches whose key references any URI in `uris` (#1224).
    pub fn evict_uris(&self, uris: &[&str]) {
        if uris.is_empty() {
            return;
        }
        self.sketches
            .retain(|k, _| !uris.iter().any(|u| k.contains(u)));
    }

    /// Evict cached rescale sketches sampled from any source in `source_ids`.
    pub fn evict_sources(&self, source_ids: &[u64]) {
        if source_ids.is_empty() {
            return;
        }
        self.flights.exclusive(|| {
            let mut evicted = self
                .evicted_sources
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &id in source_ids {
                if let Some(pos) = evicted.iter().position(|&existing| existing == id) {
                    evicted.remove(pos);
                } else if evicted.len() >= MAX_EVICTED_SOURCES {
                    evicted.pop_front();
                }
                evicted.push_back(id);
            }
            self.sketches
                .retain(|_, v| !v.source_ids.iter().any(|id| source_ids.contains(id)));
        });
    }

    /// Number of cached sketches.
    pub fn len(&self) -> usize {
        self.sketches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sketches.is_empty()
    }

    pub fn get_cached(&self, key: &str) -> Option<Arc<Vec<f64>>> {
        self.sketches.with_value(key, |entry| {
            self.budget.touch_hit(&entry.stamp);
            Arc::clone(&entry.sorted)
        })
    }

    /// Return cached sketch for `key` or coalesce concurrent callers so `sample_fn` executes once.
    pub async fn get_or_sample<F, Fut>(
        &self,
        key: String,
        sample_fn: F,
    ) -> Result<Arc<Vec<f64>>, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Vec<f64>, TilerError>>,
    {
        self.get_or_sample_from(key, &[], sample_fn).await
    }

    /// [`Self::get_or_sample`], recording the sources sampled so [`Self::evict_sources`] can
    /// find the sketch.
    pub async fn get_or_sample_from<F, Fut>(
        &self,
        key: String,
        source_ids: &[u64],
        sample_fn: F,
    ) -> Result<Arc<Vec<f64>>, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Vec<f64>, TilerError>>,
    {
        self.get_or_sample_at_epoch(key, source_ids, self.flights.epoch(), sample_fn).await
    }

    async fn get_or_sample_at_epoch<F, Fut>(
        &self,
        key: String,
        source_ids: &[u64],
        start_epoch: u64,
        sample_fn: F,
    ) -> Result<Arc<Vec<f64>>, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Vec<f64>, TilerError>>,
    {
        if let Some(hit) = self.get_cached(&key) {
            return Ok(hit);
        }

        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            loop {
                if let Some(hit) = self.get_cached(&key) {
                    return Ok(hit);
                }
                let cell = match self.flights.claim(key.clone(), || self.get_cached(&key)) {
                    BroadcastClaim::Hit(hit) => return Ok(hit),
                    BroadcastClaim::Wait(cell) => {
                        if let Some(res) = self
                            .flights
                            .wait(&key, &cell, cogzilla_io::track_upstream_wait)
                            .await
                        {
                            return res.map_err(TilerError::Shared);
                        }
                        continue;
                    }
                    BroadcastClaim::Owner(cell) => cell,
                };
                let guard = self.flights.guard(key.clone(), cell);
                // A clear before this claim detached the sample from this flight.
                if self.flights.epoch() != start_epoch {
                    drop(guard);
                    return sample_fn().await.map(sort_finite_sketch);
                }
                return match sample_fn().await {
                    Ok(vals) => {
                        let arc = sort_finite_sketch(vals);
                        let inserted = guard
                            .finish(Ok(Arc::clone(&arc)), |s| {
                                self.insert_checked_locked(key, Arc::clone(s), source_ids)
                            })
                            .unwrap_or(false);
                        if inserted {
                            self.evict_if_over_budget();
                        }
                        Ok(arc)
                    }
                    Err(e) => {
                        let shared = Arc::new(e);
                        guard.finish(Err(Arc::clone(&shared)), |_| {});
                        Err(TilerError::Shared(shared))
                    }
                };
            }
        }

        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let arc = sort_finite_sketch(sample_fn().await?);
            let mut inserted = false;
            self.flights.if_epoch(start_epoch, || {
                inserted = self.insert_checked_locked(key, Arc::clone(&arc), source_ids);
            });
            if inserted {
                self.evict_if_over_budget();
            }
            Ok(arc)
        }
    }
}

/// Linear-interpolated quantile (`numpy.nanpercentile` / Hyndman-Fan type 7) on a sorted non-empty
/// slice of finite values, with percentile `p_pct` in `[0.0, 100.0]`.
#[inline]
pub fn quantile_from_sorted(sorted: &[f64], p_pct: f64) -> f64 {
    cogzilla_zonal::quantile_linear_type7(sorted, p_pct / 100.0)
}

#[inline]
fn f64_to_finite_f32(v: f64) -> f32 {
    v.clamp(f32::MIN as f64, f32::MAX as f64) as f32
}

#[inline]
pub(crate) fn apply_unscale_val(raw: f64, unscale: bool, scale: f64, offset: f64) -> f64 {
    if unscale { raw * scale + offset } else { raw }
}

/// Encode `Option<f64>` nodata into an unambiguous cache-key fragment so `None` and `Some(0.0)`
/// never collide.
#[inline]
pub(crate) fn nodata_key_fragment(nodata: Option<f64>) -> String {
    match nodata {
        None => "none".to_string(),
        Some(v) => format!("some:{:016x}", v.to_bits()),
    }
}

#[cfg(all(feature = "zarr", any(feature = "server-compat", test)))]
#[allow(clippy::too_many_arguments)]
fn zarr_rescale_cache_key(
    validator: &str,
    sample_group: Option<&str>,
    var_name: &str,
    band_idx: Option<u64>,
    unscale: bool,
    nodata: Option<f64>,
    expression: Option<&str>,
    algorithm: Option<&str>,
    threshold: f32,
) -> String {
    let alg_key = algorithm.unwrap_or("");
    format!(
        "zarr:{validator}:{}:{}:b{}:u{}:nd{}:ex{}:alg{alg_key}:th{:08x}",
        sample_group.unwrap_or(""),
        var_name,
        band_idx.unwrap_or(0),
        u8::from(unscale),
        nodata_key_fragment(nodata),
        expression.unwrap_or(""),
        threshold.to_bits(),
    )
}

/// Compute a safe, non-degenerate `(lo, hi)` f32 rescale range from a sorted quantile sketch,
/// falling back to `fallback` when the sketch has zero finite samples.
pub fn range_from_sketch(
    sorted: &[f64],
    p_lo: f64,
    p_hi: f64,
    fallback: (f32, f32),
) -> (f32, f32) {
    if sorted.is_empty() {
        return fallback;
    }
    let lo = quantile_from_sorted(sorted, p_lo);
    let hi = quantile_from_sorted(sorted, p_hi);
    if !lo.is_finite() || !hi.is_finite() {
        return fallback;
    }
    let (mut lo_f, mut hi_f) = (f64_to_finite_f32(lo), f64_to_finite_f32(hi));
    if lo_f == hi_f {
        lo_f = f64_to_finite_f32(sorted[0]);
        hi_f = f64_to_finite_f32(sorted[sorted.len() - 1]);
        if lo_f == hi_f {
            let eps = (lo_f.abs() * 1e-3).max(1.0);
            lo_f -= eps;
            hi_f += eps;
            if !lo_f.is_finite() || !hi_f.is_finite() {
                return fallback;
            }
        }
    }
    (lo_f, hi_f)
}

/// Store-generic Zarr percentile rescale resolver accepting `&dyn ZarrStore` (zero back-edges to
/// `cogzilla-server`). Returns `(lo, hi, etag_salt)`.
#[cfg(all(feature = "zarr", feature = "server-compat"))]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn resolve_zarr_rescale(
    cache: &AutoRescaleCache,
    store: &dyn ZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &SelectedVariable<'_>,
    group_path: Option<&str>,
    variable: Option<&str>,
    band_idx: Option<u64>,
    p_lo: f64,
    p_hi: f64,
    expression: Option<&str>,
    algorithm: Option<&str>,
    threshold: f32,
    unscale: bool,
    nodata: Option<f64>,
    validator: &str,
) -> Result<(f32, f32, String), ZarrError> {
    let zarr_alg_id = if let Some(alg_name) = algorithm {
        if let Some(def) = lookup_algorithm(alg_name) {
            if def.rejects_percentile_rescale() {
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

    let key = zarr_rescale_cache_key(
        validator,
        sample_group.as_deref(),
        &target_var.name,
        band_idx,
        unscale,
        nodata,
        expression,
        algorithm,
        threshold,
    );

    let caps = ZarrCaps::from_env();
    let sample_prefix = target_var.store_prefix.clone();
    let sample_meta = target_var.meta.clone();
    let expr_for_sample = expr_prog.clone();

    let sketch = cache
        .get_or_sample(key, || async move {
            let sampled = read_strided_chunk_sample_with_nodata(
                store,
                &sample_prefix,
                &sample_meta,
                band_idx,
                crate::zarr::effective_zarr_nodata(sample_meta.dtype, nodata),
                MAX_SAMPLE_BLOCKS,
                16,
                &caps,
            )
            .await
            .map_err(|e| match e {
                ZarrError::NotFound { key } => TilerError::NotFound(key),
                ZarrError::OutOfBounds { detail } => TilerError::NotFound(detail),
                ZarrError::Forbidden(_) | ZarrError::UpstreamRefused { .. } => {
                    TilerError::Io(cogzilla_io::IoError::Forbidden(e.to_string()))
                }
                ZarrError::UpstreamTimeout { .. } => TilerError::RequestTimeout(e.to_string()),
                ZarrError::UpstreamError { .. } | ZarrError::MissingChunk { .. } => {
                    TilerError::BadGateway(e.to_string())
                }
                other => TilerError::BadRequest(other.to_string()),
            })?;

            let tile_w = sampled.tile_w as usize;
            let (sc, off) = sampled.scale_offset.unwrap_or((1.0, 0.0));
            let mut total_px = 0usize;
            for b in sampled.blocks.iter().flatten() {
                total_px += (b.width as usize) * (b.height as usize);
            }
            if total_px == 0 {
                return Ok(Vec::new());
            }
            let stride = total_px.div_ceil(MAX_SKETCH_SAMPLES);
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
                                    if final_v > f64::from(threshold) {
                                        255.0
                                    } else {
                                        0.0
                                    }
                                }
                                _ => final_v,
                            };
                        }
                        if final_v.is_finite() {
                            out.push(final_v);
                        }
                    }
                }
            }
            Ok(out)
        })
        .await
        .map_err(|e| tiler_err_to_zarr(&e))?;

    let fallback = (0.0f32, 1000.0f32);
    let (lo, hi) = range_from_sketch(&sketch, p_lo, p_hi, fallback);
    let etag_salt = format!(
        "aresc:{validator}:{:08x},{:08x}",
        lo.to_bits(),
        hi.to_bits()
    );
    Ok((lo, hi, etag_salt))
}

#[cfg(all(feature = "zarr", feature = "server-compat"))]
fn tiler_err_to_zarr(e: &TilerError) -> ZarrError {
    match e {
        TilerError::Shared(inner) => tiler_err_to_zarr(inner),
        TilerError::NotFound(k) => ZarrError::NotFound { key: k.clone() },
        TilerError::RequestTimeout(detail) => ZarrError::UpstreamTimeout {
            key: String::new(),
            detail: detail.clone(),
        },
        TilerError::BadGateway(detail) => ZarrError::UpstreamError {
            key: String::new(),
            detail: detail.clone(),
        },
        TilerError::Io(cogzilla_io::IoError::Forbidden(msg)) => ZarrError::Forbidden(msg.clone()),
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    }
}

pub mod cog;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod resolve;
pub use self::cog::{
    AutoChannel, cog_validator_tag, resolve_stack_slot, sample_channel_from_preloaded,
};
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use self::resolve::{AutoChannelQuery, RescaleInput, resolve_cog_rescale_core};

#[cfg(test)]
mod key_tests {
    use super::*;

    #[test]
    fn nodata_key_fragment_separates_none_and_some_zero() {
        let none_frag = nodata_key_fragment(None);
        let zero_frag = nodata_key_fragment(Some(0.0));
        let neg_zero_frag = nodata_key_fragment(Some(-0.0));
        let one_frag = nodata_key_fragment(Some(1.0));
        assert_ne!(none_frag, zero_frag);
        assert_ne!(none_frag, neg_zero_frag);
        assert_ne!(zero_frag, one_frag);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn zarr_cache_key_separates_none_and_some_zero_nodata() {
        let k_none = zarr_rescale_cache_key(
            "etag-1",
            Some("0"),
            "temp",
            Some(0),
            false,
            None,
            None,
            None,
            0.0,
        );
        let k_zero = zarr_rescale_cache_key(
            "etag-1",
            Some("0"),
            "temp",
            Some(0),
            false,
            Some(0.0),
            None,
            None,
            0.0,
        );
        assert_ne!(k_none, k_zero);
    }

    #[cfg(feature = "server-compat")]
    #[tokio::test]
    async fn zarr_sketch_preserves_near_nodata_and_samples_late_chunks() {
        let tiny = 2.0_f32.powi(-22);
        for six_chunks in [false, true] {
            let size = if six_chunks { 128 } else { 2 };
            let count = if six_chunks { 6 } else { 1 };
            let mut b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2().consolidated(true)
                .array_meta("temp", &[size, count * size], &[size, size], "<f4", &["y", "x"],
                    serde_json::json!(null), serde_json::json!({}));
            for i in 0..count {
                let vals = if six_chunks {
                    vec![if i < 4 { 0.0 } else { 100.0 }; 128 * 128]
                } else {
                    vec![0.0, tiny, 1.0, 2.0]
                };
                b = b.chunk("temp", &[0, i as usize], vals.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
            }
            let store = b.build_memory();
            let hierarchy = ZarrHierarchy::open(&store).await.unwrap();
            let var = cogzilla_zarr::select_variable(&hierarchy, None, Some("temp")).unwrap();
            let (lo, hi, _) = resolve_zarr_rescale(&AutoRescaleCache::new(), &store, &hierarchy,
                &var, None, Some("temp"), None, 0.0, if six_chunks { 98.0 } else { 100.0 },
                None, None, 0.0, false, (!six_chunks).then_some(0.0), "test").await.unwrap();
            assert_eq!((lo, hi), if six_chunks { (0.0, 100.0) } else { (tiny, 2.0) });
        }
    }

    #[test]
    fn tiny_distinct_f32_percentiles_are_preserved() {
        let hi = 2.0_f32.powi(-24);
        assert_eq!(range_from_sketch(&[0.0, hi.into()], 0.0, 100.0, (-1.0, 1.0)), (0.0, hi));
    }

    #[test]
    fn range_from_sketch_widens_when_f64_spread_collapses_in_f32() {
        let sorted = [16_777_216.0_f64, 16_777_217.0_f64];
        let (lo, hi) = range_from_sketch(&sorted, 2.0, 98.0, (0.0, 1.0));
        assert!(lo.is_finite() && hi.is_finite());
        assert!(hi > lo, "expected non-degenerate range, got ({lo}, {hi})");
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[tokio::test]
    async fn singleflight_waiters_preserve_leader_error_class_not_bad_gateway() {
        let cache = Arc::new(AutoRescaleCache::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let n = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                c.get_or_sample("bad_band_key".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    Err(TilerError::BadRequest("band index out of range".into()))
                })
                .await
            }));
        }

        for h in handles {
            let err = h.await.unwrap().expect_err("expected BadRequest error");
            match err {
                TilerError::Shared(inner) => match inner.as_ref() {
                    TilerError::BadRequest(msg) => assert_eq!(msg, "band index out of range"),
                    other => panic!("expected BadRequest inside Shared, got {other:?}"),
                },
                other => panic!("expected Shared(BadRequest), got {other:?}"),
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn clear_during_inflight_sample_does_not_poison_cache() {
        let cache = Arc::new(AutoRescaleCache::new());
        let started = Arc::new(tokio::sync::Notify::new());
        let proceed = Arc::new(tokio::sync::Notify::new());

        let c1 = Arc::clone(&cache);
        let s1 = Arc::clone(&started);
        let p1 = Arc::clone(&proceed);
        let h1 = tokio::spawn(async move {
            c1.get_or_sample("epoch_key".into(), || async move {
                s1.notify_one();
                p1.notified().await;
                Ok(vec![1.0, 2.0, 3.0])
            })
            .await
            .unwrap()
        });

        started.notified().await;
        cache.clear();
        proceed.notify_one();

        let v1 = h1.await.unwrap();
        assert_eq!(v1.as_slice(), &[1.0, 2.0, 3.0]);

        // Subsequent call must NOT observe the pre-clear stale sketch.
        let v2 = cache
            .get_or_sample("epoch_key".into(), || async move {
                Ok(vec![10.0, 20.0, 30.0])
            })
            .await
            .unwrap();
        assert_eq!(v2.as_slice(), &[10.0, 20.0, 30.0]);
    }

    #[tokio::test]
    async fn pre_clear_v1_cannot_overwrite_post_clear_v2_1663() {
        let cache = Arc::new(AutoRescaleCache::new());
        let started_v1 = Arc::new(tokio::sync::Notify::new());
        let release_v1 = Arc::new(tokio::sync::Notify::new());

        let c1 = Arc::clone(&cache);
        let s1 = Arc::clone(&started_v1);
        let r1 = Arc::clone(&release_v1);
        let h1 = tokio::spawn(async move {
            c1.get_or_sample("race_key".into(), || async move {
                s1.notify_one();
                r1.notified().await;
                Ok(vec![1.0, 2.0])
            })
            .await
            .unwrap()
        });

        started_v1.notified().await;
        // Clear, admit and publish v2 BEFORE releasing v1.
        cache.clear();
        let v2 = cache
            .get_or_sample("race_key".into(), || async move { Ok(vec![20.0, 30.0]) })
            .await
            .unwrap();
        assert_eq!(v2.as_slice(), &[20.0, 30.0]);

        // Release v1 last: v1 returns its own result, but must NOT overwrite v2.
        release_v1.notify_one();
        assert_eq!(h1.await.unwrap().as_slice(), &[1.0, 2.0]);
        assert_eq!(
            cache.get_cached("race_key").unwrap().as_slice(),
            &[20.0, 30.0]
        );
    }

    #[tokio::test]
    async fn evict_sources_during_inflight_sample_does_not_reinsert_orphan() {
        let cache = Arc::new(AutoRescaleCache::new());
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());

        let c1 = Arc::clone(&cache);
        let s1 = Arc::clone(&started);
        let r1 = Arc::clone(&release);
        let h1 = tokio::spawn(async move {
            c1.get_or_sample_from("src_42_key".into(), &[42], || async move {
                s1.notify_one();
                r1.notified().await;
                Ok(vec![1.0, 2.0, 3.0])
            })
            .await
            .unwrap()
        });

        started.notified().await;
        cache.evict_sources(&[42]);
        release.notify_one();

        let v1 = h1.await.unwrap();
        assert_eq!(v1.as_slice(), &[1.0, 2.0, 3.0]);
        assert!(
            cache.get_cached("src_42_key").is_none(),
            "in-flight sample for evicted source must not be published into the cache"
        );
        assert!(cache.is_empty());

        let v2 = cache
            .get_or_sample_from("src_43_key".into(), &[43], || async move {
                Ok(vec![10.0, 20.0])
            })
            .await
            .unwrap();
        assert_eq!(v2.as_slice(), &[10.0, 20.0]);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn byte_budget_evicts_cold_sketches_and_preserves_hot_sketches() {
        let cache = AutoRescaleCache::with_capacity(4);
        for name in ["s_a", "s_b", "s_c", "s_d"] {
            cache.insert_checked_locked(name.into(), Arc::new(vec![1.0, 2.0]), &[]);
            cache.evict_if_over_budget();
        }
        assert_eq!(cache.len(), 4);

        // Touch s_a so s_b becomes the coldest sketch.
        assert!(cache.get_cached("s_a").is_some());

        // Inserting s_e past capacity evicts cold s_b while preserving hot s_a and new s_e.
        cache.insert_checked_locked("s_e".into(), Arc::new(vec![3.0, 4.0]), &[]);
        cache.evict_if_over_budget();
        assert!(cache.len() <= 4);
        assert!(cache.get_cached("s_b").is_none());
        assert!(cache.get_cached("s_a").is_some());
        assert!(cache.get_cached("s_e").is_some());
    }
}
