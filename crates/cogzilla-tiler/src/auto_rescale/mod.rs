//! Overview-backed percentile rescale cache and quantile sketch utilities.
//!
//! Computes and caches sorted finite `f64` quantile sketches from coarse overview
//! blocks so percentile-based rescaling avoids repeated overview reads.
//! Store-generic and `wasm32`-clean: singleflight coalescing uses `tokio::sync::Notify` on
//! `native-io` and runs inline on `wasm32` / `!native-io`.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(all(feature = "zarr", feature = "server-compat"))]
use cogzilla_zarr::{
    MultiscalePyramid, SelectedVariable, ZarrCaps, ZarrError, ZarrHierarchy, ZarrStore,
    read_strided_chunk_sample_for_band_with_caps,
};
#[cfg(all(feature = "zarr", feature = "server-compat"))]
use cogzilla_kernel::ExprProgram;

#[cfg(all(feature = "zarr", feature = "server-compat"))]
use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::error::TilerError;
use cogzilla_io::{ByteBudget, StampedMapEvictTarget, SyncMap};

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

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type SketchResult = Result<Arc<Vec<f64>>, Arc<TilerError>>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct InFlightSlot {
    notify: tokio::sync::Notify,
    result: std::sync::Mutex<Option<SketchResult>>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type InflightCell = Arc<InFlightSlot>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct InflightGuard<'a> {
    map: &'a SyncMap<String, InflightCell>,
    key: String,
    cell: InflightCell,
    completed: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl InflightGuard<'_> {
    fn complete(mut self, res: Result<Arc<Vec<f64>>, Arc<TilerError>>) {
        self.completed = true;
        {
            let mut lock = self.cell.result.lock().unwrap_or_else(|e| e.into_inner());
            *lock = Some(res);
        }
        self.map
            .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.cell));
        self.cell.notify.notify_waiters();
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.map
                .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.cell));
            self.cell.notify.notify_waiters();
        }
    }
}

/// Process-wide singleflight cache mapping `(dataset_validator, band_or_expr, unscale, nodata)`
/// to a sorted finite `f64` sketch (`<= 65,536` values).
pub struct AutoRescaleCache {
    sketches: SyncMap<String, CachedSketch>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inflight: SyncMap<String, InflightCell>,
    clear_epoch: AtomicU64,
    /// Serializes miss-path epoch-checked publication (read lock) against `clear()` and
    /// `evict_sources()` (write lock) without touching the warm `get_cached` hit path (#1663).
    /// Stores a bounded ring of recently evicted source IDs so an in-flight sample cannot
    /// publish an orphaned sketch after `evict_sources()` runs.
    publish_lock: std::sync::RwLock<VecDeque<u64>>,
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
        Self {
            sketches: SyncMap::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inflight: SyncMap::new(),
            clear_epoch: AtomicU64::new(0),
            publish_lock: std::sync::RwLock::new(VecDeque::new()),
            budget: ByteBudget::new(max_sketches.max(1) as u64),
        }
    }

    pub fn clear(&self) {
        let mut evicted = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        evicted.clear();
        self.sketches.clear();
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inflight.clear();
    }

    fn insert_if_epoch(
        &self,
        start_epoch: u64,
        key: String,
        sorted: Arc<Vec<f64>>,
        source_ids: &[u64],
    ) -> bool {
        let evicted = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        if self.clear_epoch.load(Ordering::Acquire) != start_epoch {
            return false;
        }
        if !source_ids.is_empty() && source_ids.iter().any(|id| evicted.contains(id)) {
            return false;
        }
        self.insert_bounded(key, sorted, source_ids);
        true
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
        let mut evicted = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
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

    fn insert_bounded(&self, key: String, sorted: Arc<Vec<f64>>, source_ids: &[u64]) {
        let ts = self.budget.touch();
        self.sketches.insert(
            key,
            CachedSketch {
                sorted,
                source_ids: source_ids.into(),
                stamp: AtomicU64::new(ts),
            },
        );
        if (self.sketches.len() as u64) > self.budget.max_bytes() {
            let target = StampedMapEvictTarget::count_bounded(&self.sketches, |e| &e.stamp);
            self.budget.evict_to_budget(&target);
        }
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
        if let Some(hit) = self.get_cached(&key) {
            return Ok(hit);
        }

        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            let mut sample_fn = Some(sample_fn);
            loop {
                if let Some(hit) = self.get_cached(&key) {
                    return Ok(hit);
                }
                // Bind flight admission and `start_epoch` under `publish_lock.read()` so `clear()`
                // (which holds `publish_lock.write()`) can never intervene between admitting the
                // flight and snapshotting its epoch (#1663).
                let (cell, is_owner, start_epoch) = {
                    let _pub_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
                    let epoch = self.clear_epoch.load(Ordering::Acquire);
                    let (cell, is_owner) = self.inflight.entry_or_insert_with(
                        key.clone(),
                        || {
                            Arc::new(InFlightSlot {
                                notify: tokio::sync::Notify::new(),
                                result: std::sync::Mutex::new(None),
                            })
                        },
                        |cell, inserted| (Arc::clone(cell), inserted),
                    );
                    (cell, is_owner, epoch)
                };
                if is_owner {
                    let guard = InflightGuard {
                        map: &self.inflight,
                        key: key.clone(),
                        cell: Arc::clone(&cell),
                        completed: false,
                    };
                    let Some(f) = sample_fn.take() else {
                        return Err(TilerError::BadRequest(
                            "internal error: singleflight owner executed more than once".into(),
                        ));
                    };
                    let res = f().await;
                    return match res {
                        Ok(mut vals) => {
                            vals.retain(|v| v.is_finite());
                            vals.sort_by(f64::total_cmp);
                            let arc = Arc::new(vals);
                            self.insert_if_epoch(start_epoch, key, Arc::clone(&arc), source_ids);
                            guard.complete(Ok(Arc::clone(&arc)));
                            Ok(arc)
                        }
                        Err(e) => {
                            let shared = Arc::new(e);
                            guard.complete(Err(Arc::clone(&shared)));
                            Err(TilerError::Shared(shared))
                        }
                    };
                } else {
                    let notified = cell.notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();

                    if let Some(res) = cell.result.lock().unwrap_or_else(|e| e.into_inner()).clone()
                    {
                        return res.map_err(TilerError::Shared);
                    }
                    let still_same = self
                        .inflight
                        .with_value(&key, |c| Arc::ptr_eq(c, &cell))
                        .unwrap_or(false);
                    if still_same {
                        let _upstream_wait = cogzilla_io::track_upstream_wait();
                        notified.await;
                    }
                    if let Some(res) = cell.result.lock().unwrap_or_else(|e| e.into_inner()).clone()
                    {
                        return res.map_err(TilerError::Shared);
                    }
                    // Owner cancelled or cache cleared before result: retry.
                }
            }
        }

        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let start_epoch = self.clear_epoch.load(Ordering::Acquire);
            let mut vals = sample_fn().await?;
            vals.retain(|v| v.is_finite());
            vals.sort_by(f64::total_cmp);
            let arc = Arc::new(vals);
            self.insert_if_epoch(start_epoch, key, Arc::clone(&arc), source_ids);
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
    if (hi_f - lo_f).abs() < 1e-6 {
        let min_v = sorted[0];
        let max_v = sorted[sorted.len() - 1];
        if (max_v - min_v).abs() > 1e-6 {
            lo_f = f64_to_finite_f32(min_v);
            hi_f = f64_to_finite_f32(max_v);
        }
        if (hi_f - lo_f).abs() < 1e-6 {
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
            let nd_f64 = nodata.filter(|v| !v.is_nan());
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
    use std::sync::atomic::AtomicUsize;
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
            cache.insert_bounded(name.into(), Arc::new(vec![1.0, 2.0]), &[]);
        }
        assert_eq!(cache.len(), 4);

        // Touch s_a so s_b becomes the coldest sketch.
        assert!(cache.get_cached("s_a").is_some());

        // Inserting s_e past capacity evicts cold s_b while preserving hot s_a and new s_e.
        cache.insert_bounded("s_e".into(), Arc::new(vec![3.0, 4.0]), &[]);
        assert!(cache.len() <= 4);
        assert!(cache.get_cached("s_b").is_none());
        assert!(cache.get_cached("s_a").is_some());
        assert!(cache.get_cached("s_e").is_some());
    }
}
