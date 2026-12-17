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

#[cfg(feature = "zarr")]
use crate::zarr::{ZarrAlg, ZarrRenderSpec};
#[cfg(feature = "zarr")]
use cogzilla_zarr::{
    ChunkWindow, MultiscalePyramid, SelectedVariable, SparseChunksRequest, ZarrCaps, ZarrError,
    ZarrHierarchy, ZarrStore,
};

use crate::error::TilerError;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::BroadcastClaim;
use cogzilla_io::{BroadcastFlight, EntryBudget, StampedMapEvictTarget, SyncMap};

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
    budget: EntryBudget,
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
            budget: EntryBudget::new(max_sketches.max(1) as u64),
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
    ) -> Option<u64> {
        if !source_ids.is_empty() {
            let evicted = self
                .evicted_sources
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if source_ids.iter().any(|id| evicted.contains(id)) {
                return None;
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
        Some(ts)
    }

    fn evict_if_over_budget(&self, stamp: u64) {
        let target = StampedMapEvictTarget::count_bounded(&self.sketches, |e| &e.stamp);
        self.budget
            .evict_after_insert(&target, || self.sketches.len() as u64, stamp);
    }

    /// Evict only cached rescale sketches whose key references any URI in `uris` (#1224).
    pub fn evict_uris(&self, uris: &[&str]) {
        if uris.is_empty() {
            return;
        }
        self.flights.detach_where(
            true,
            |k| uris.iter().any(|u| k.contains(u)),
            || {
                self.sketches
                    .retain(|k, _| !uris.iter().any(|u| k.contains(u)));
            },
        );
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
        self.get_or_sample_at_epoch(key, source_ids, self.flights.epoch(), sample_fn)
            .await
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
                            .flatten();
                        if let Some(stamp) = inserted {
                            self.evict_if_over_budget(stamp);
                        }
                        Ok(arc)
                    }
                    // Dropping the unpublished guard lets a live waiter take over.
                    Err(e) if e.kind() == crate::ErrorKind::Cancelled => Err(e),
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
            let mut inserted = None;
            self.flights.if_epoch(start_epoch, || {
                inserted = self.insert_checked_locked(key, Arc::clone(&arc), source_ids);
            });
            if let Some(stamp) = inserted {
                self.evict_if_over_budget(stamp);
            }
            Ok(arc)
        }
    }
}

/// Linear-interpolated quantile (`numpy.nanpercentile` / Hyndman-Fan type 7) on a sorted non-empty
/// slice of finite values, with percentile `p_pct` in `[0.0, 100.0]`.
///
/// Delegates to [`cogzilla_raster::quantile_linear_type7_percent`] (the 0–100 companion to
/// [`cogzilla_raster::quantile_linear_type7`], which takes a 0–1 probability).
#[inline]
pub fn quantile_from_sorted(sorted: &[f64], p_pct: f64) -> f64 {
    cogzilla_raster::quantile_linear_type7_percent(sorted, p_pct)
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

#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
fn zarr_rescale_cache_key(
    validator: &str,
    sample_group: Option<&str>,
    var_name: &str,
    band_idx: Option<u64>,
    unscale: bool,
    nodata: Option<cogzilla_raster::ScalarValue>,
    expression: Option<&str>,
    spec: &ZarrRenderSpec,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> String {
    let alg_key = match &spec.alg {
        Some(ZarrAlg::Speckle(alg)) => format!(
            "{}:{}:{:08x}:{}",
            alg.name(),
            alg.window(),
            alg.looks().to_bits(),
            alg.to_db()
        ),
        Some(ZarrAlg::Bitonal { threshold }) => format!("bitonal:{:08x}", threshold.to_bits()),
        Some(ZarrAlg::Ceil) => "ceil".into(),
        Some(ZarrAlg::Floor) => "floor".into(),
        Some(ZarrAlg::Cast { target }) => format!("cast:{}", target.numpy_name()),
        _ => String::new(),
    };
    let nodata_frag = nodata.map_or_else(
        || "-".into(),
        |v| {
            let (tag, bits) = v.cache_key_bits();
            format!("{tag}.{bits:016x}")
        },
    );
    let group = sample_group.unwrap_or("");
    let expr = expression.unwrap_or("");
    format!(
        "zarr:{}/{validator}:{}/{group}:{}/{var_name}:b{}:u{}:nd{nodata_frag}:ex{}/{expr}:alg{alg_key}:cx{}",
        validator.len(),
        group.len(),
        var_name.len(),
        band_idx.unwrap_or(0),
        u8::from(unscale),
        expr.len(),
        complex_mode.map_or("", cogzilla_raster::ComplexMode::as_str),
    )
}

/// Read sample `idx` of a block as `f64`. Complex bands are projected with `complex_mode`
/// (default magnitude when `None`) so the sketch matches what the renderer displays.
#[cfg(feature = "zarr")]
fn sample_block_value(
    data: &cogzilla_raster::BandData,
    idx: usize,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
) -> f64 {
    if let Some(mode) = complex_mode {
        if let Some((re, im)) = data.as_complex_f32() {
            return match (re.get(idx), im.get(idx)) {
                (Some(&r), Some(&i)) => {
                    cogzilla_kernel::project_complex_f64(f64::from(r), f64::from(i), mode)
                }
                _ => f64::NAN,
            };
        }
        if let Some((re, im)) = data.as_complex_f64() {
            return match (re.get(idx), im.get(idx)) {
                (Some(&r), Some(&i)) => cogzilla_kernel::project_complex_f64(r, i, mode),
                _ => f64::NAN,
            };
        }
    }
    data.get_f64(idx)
}

/// Compute a safe, non-degenerate `(lo, hi)` f32 rescale range from a sorted quantile sketch,
/// falling back to `fallback` when the sketch has zero finite samples.
pub fn range_from_sketch(sorted: &[f64], p_lo: f64, p_hi: f64, fallback: (f32, f32)) -> (f32, f32) {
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

/// Assemble the clipped halo, leaving absent chunks masked. Expose only
/// coordinates relative to the sampled chunk so halo pixels never count twice.
#[cfg(feature = "zarr")]
fn filter_sample_chunk(
    sampled: &cogzilla_zarr::ZarrSparseChunks,
    (tx, ty): (u32, u32),
    xs: std::ops::Range<u32>,
    ys: std::ops::Range<u32>,
    alg: crate::SpeckleAlgorithm,
    source: impl Fn(&cogzilla_codec::DecodedBand, usize, usize) -> f64,
) -> impl Fn(usize, usize) -> f64 {
    let width = xs.len();
    let height = ys.len();
    let offset = (ty * sampled.tile_h - ys.start) as usize * width
        + (tx * sampled.tile_w - xs.start) as usize;
    let mut plane = vec![f32::NAN; width * height];
    for (row, y) in ys.enumerate() {
        for cx in xs.start / sampled.tile_w..xs.end.div_ceil(sampled.tile_w) {
            let Some(block) = sampled
                .chunks
                .get(&(cx, y / sampled.tile_h))
                .and_then(Option::as_ref)
            else {
                continue;
            };
            let left = cx * sampled.tile_w;
            let right = left.saturating_add(block.width).min(xs.end);
            for x in xs.start.max(left)..right {
                plane[row * width + (x - xs.start) as usize] =
                    source(block, (x - left) as usize, (y % sampled.tile_h) as usize) as f32;
            }
        }
    }
    let filtered = cogzilla_kernel::speckle_filter_unpadded(&plane, width, height, alg);
    move |x, y| f64::from(filtered[offset + y * width + x])
}

/// Store-generic Zarr percentile rescale resolver accepting `&dyn ZarrStore` (zero back-edges to
/// `cogzilla-server`). Returns `(lo, hi, etag_salt)`.
#[cfg(feature = "zarr")]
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
    spec: &ZarrRenderSpec,
    unscale: bool,
    nodata: Option<f64>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    validator: &str,
) -> Result<(f32, f32, String), ZarrError> {
    resolve_zarr_rescale_with_caps(
        cache,
        store,
        hierarchy,
        sel_var,
        group_path,
        variable,
        band_idx,
        p_lo,
        p_hi,
        expression,
        spec,
        unscale,
        nodata.map(cogzilla_raster::ScalarValue::F64),
        complex_mode,
        validator,
        ZarrCaps::from_env(),
    )
    .await
}

/// Scalar-precision variant of [`resolve_zarr_rescale`] preserving 64-bit integer nodata
/// overrides above `2^53` (#3321).
#[cfg(feature = "zarr")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn resolve_zarr_rescale_scalar(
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
    spec: &ZarrRenderSpec,
    unscale: bool,
    nodata: Option<cogzilla_raster::ScalarValue>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    validator: &str,
) -> Result<(f32, f32, String), ZarrError> {
    resolve_zarr_rescale_with_caps(
        cache,
        store,
        hierarchy,
        sel_var,
        group_path,
        variable,
        band_idx,
        p_lo,
        p_hi,
        expression,
        spec,
        unscale,
        nodata,
        complex_mode,
        validator,
        ZarrCaps::from_env(),
    )
    .await
}

#[cfg(feature = "zarr")]
#[allow(clippy::too_many_arguments)]
async fn resolve_zarr_rescale_with_caps(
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
    spec: &ZarrRenderSpec,
    unscale: bool,
    nodata: Option<cogzilla_raster::ScalarValue>,
    complex_mode: Option<cogzilla_raster::ComplexMode>,
    validator: &str,
    caps: ZarrCaps,
) -> Result<(f32, f32, String), ZarrError> {
    if matches!(
        spec.alg,
        Some(ZarrAlg::DemStencil { .. } | ZarrAlg::ShadedRelief { .. } | ZarrAlg::TerrainRgb(_))
    ) {
        return Err(ZarrError::InvalidSelection {
            detail: "rescale=auto / percentile rescale is not supported with DEM algorithms".into(),
        });
    }
    let speckle = spec.speckle_filter();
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
        spec,
        complex_mode,
    );

    let sample_prefix = target_var.store_prefix.clone();
    let sample_meta = target_var.meta.clone();

    let sketch = cache
        .get_or_sample(key, || async move {
            let cancel_probe = crate::work::current_cancel_probe();
            let grid = ChunkWindow::from_pixel_window(&sample_meta, 0, 0, 1, 1)
                .map_err(crate::zarr::store_adapter::zarr_err_to_tiler_err)?;
            let centers = grid.strided_sample_coords(MAX_SAMPLE_BLOCKS);
            let pad = speckle.map_or(0, |alg| alg.halo_pixels() as u32);
            let bounds = |tx: u32, ty: u32| {
                let x = tx * grid.tile_w;
                let y = ty * grid.tile_h;
                let right = x
                    .saturating_add(grid.tile_w)
                    .saturating_add(pad)
                    .min(grid.ifd_w);
                let bottom = y
                    .saturating_add(grid.tile_h)
                    .saturating_add(pad)
                    .min(grid.ifd_h);
                (x.saturating_sub(pad)..right, y.saturating_sub(pad)..bottom)
            };
            let read = async |coords: &[(u32, u32)]| {
                SparseChunksRequest::new(&sample_prefix, &sample_meta, coords)
                    .with_band(band_idx)
                    .with_nodata_scalar(crate::zarr::effective_zarr_nodata_scalar(
                        sample_meta.dtype,
                        nodata,
                    ))
                    .with_concurrency(16)
                    .with_caps(caps)
                    .with_probe(cancel_probe.clone())
                    .read_sparse_chunks(store)
                    .await
            };
            // Keep a single sketch stride across requests. Count only center pixels,
            // including clipped edges, before decoding any halos.
            let total_px = centers
                .iter()
                .map(|&(tx, ty)| {
                    let (w, h) = grid.valid_chunk_dims(tx, ty);
                    (w as usize).saturating_mul(h as usize)
                })
                .fold(0usize, usize::saturating_add);
            let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
            let mut counter = 0usize;
            let batch_size = if speckle.is_some() {
                1
            } else {
                MAX_SAMPLE_BLOCKS
            };
            for batch in centers.chunks(batch_size) {
                let mut coords = Vec::new();
                if speckle.is_some() {
                    let (tx, ty) = batch[0];
                    let (xs, ys) = bounds(tx, ty);
                    for cy in ys.start / grid.tile_h..ys.end.div_ceil(grid.tile_h) {
                        for cx in xs.start / grid.tile_w..xs.end.div_ceil(grid.tile_w) {
                            coords.push((cx, cy));
                        }
                    }
                }
                let sampled = match read(if coords.is_empty() { batch } else { &coords }).await {
                    // Let the reader account for promoted dtypes and sharded chunks.
                    // Missing neighbors remain masked in the filter plane.
                    Err(ZarrError::CapExceeded { .. }) if coords.len() > 1 => read(batch).await,
                    result => result,
                }
                .map_err(crate::zarr::store_adapter::zarr_err_to_tiler_err)?;
                let (sc, off) = sampled.scale_offset.unwrap_or((1.0, 0.0));
                let chunk = |coord| sampled.chunks.get(&coord).and_then(Option::as_ref);
                let pixels = if speckle.is_some() {
                    total_px
                } else {
                    batch
                        .iter()
                        .copied()
                        .filter_map(chunk)
                        .map(|b| b.width as usize * b.height as usize)
                        .sum()
                };
                let stride = pixels.div_ceil(MAX_SKETCH_SAMPLES).max(1);
                let source = |b: &cogzilla_codec::DecodedBand, x: usize, y: usize| {
                    let row_stride = cog::row_stride(b, grid.tile_w as usize);
                    let raw = sample_block_value(&b.data, y * row_stride + x, complex_mode);
                    if b.data.is_complex() || !raw.is_finite() {
                        raw
                    } else {
                        apply_unscale_val(raw, unscale, sc, off)
                    }
                };
                for &(tx, ty) in batch {
                    let Some(b) = chunk((tx, ty)) else { continue };
                    let vw = b.width as usize;
                    let vh = b.height as usize;
                    let filtered = speckle.map(|alg| {
                        let (xs, ys) = bounds(tx, ty);
                        filter_sample_chunk(&sampled, (tx, ty), xs, ys, alg, source)
                    });
                    for ly in 0..vh {
                        for lx in 0..vw {
                            let idx = counter;
                            counter += 1;
                            if !idx.is_multiple_of(stride) {
                                continue;
                            }
                            let val = match &filtered {
                                Some(filtered) => filtered(lx, ly),
                                None => source(b, lx, ly),
                            };
                            if !val.is_finite() {
                                continue;
                            }
                            let mut final_v = if let Some(prog) = &spec.expr {
                                f64::from(prog.eval(&[val as f32]))
                            } else {
                                val
                            };
                            if final_v.is_finite() {
                                final_v = match spec.alg {
                                    Some(ZarrAlg::Ceil) => f64::from((final_v.ceil() as i64) as u8),
                                    Some(ZarrAlg::Floor) => {
                                        f64::from((final_v.floor() as i64) as u8)
                                    }
                                    Some(ZarrAlg::Cast { target }) => {
                                        crate::array_type::astype_exact_f64(target, final_v)
                                    }
                                    Some(ZarrAlg::Bitonal { threshold }) => {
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

#[cfg(feature = "zarr")]
fn tiler_err_to_zarr(e: &TilerError) -> ZarrError {
    match e {
        TilerError::Shared(inner) => tiler_err_to_zarr(inner),
        TilerError::Work(work) => ZarrError::Work(work.clone()),
        TilerError::NotFound(k) => ZarrError::NotFound { key: k.clone() },
        TilerError::OutOfBounds(detail) => ZarrError::OutOfBounds {
            detail: detail.clone(),
        },
        TilerError::RequestTimeout(detail) => ZarrError::UpstreamTimeout {
            key: String::new(),
            detail: detail.clone(),
        },
        TilerError::Upstream(detail) => ZarrError::UpstreamError {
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
#[doc(hidden)]
pub mod resolve;
pub use self::cog::{
    AutoChannel, cog_validator_tag, resolve_stack_slot, sample_channel_from_preloaded,
};
#[doc(hidden)]
pub use self::resolve::{AutoChannelQuery, RescaleInput, resolve_cog_rescale_core};

#[cfg(test)]
mod key_tests;

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests;
