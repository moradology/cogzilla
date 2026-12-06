//! Owned working-memory admission lease helpers and bounded batch retry utilities (SM-4, #1967).
//!
//! Bundling [`cogzilla_raster::WorkingMemoryLease`] with the admitted job `J` guarantees the
//! lease stays held until `J` finishes executing (e.g. across `run_heavy_cpu` boundaries) and
//! cannot be dropped prematurely before computation starts.

use std::future::Future;
use std::sync::Arc;

use cogzilla_io::{MaybeSend, MaybeSync};
use cogzilla_raster::{
    WorkError, WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite, checked_working_bytes,
};
use cogzilla_tiff::{IfdMeta, PlanarConfig};

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
/// Task-local request cancellation shared by native HTTP handlers and their workers.
pub mod cancellation {
    use super::Future;
    use cogzilla_raster::work::{CancelProbe, CancelTrigger};

    enum Scope {
        Owner(CancelTrigger),
        Worker(CancelProbe),
    }

    tokio::task_local! { static SCOPE: Scope; }

    /// The enclosing request or worker probe, or an inert probe for standalone callers.
    pub fn current_probe() -> CancelProbe {
        SCOPE.try_with(|scope| match scope {
            Scope::Owner(owner) => owner.probe(),
            Scope::Worker(probe) => probe.clone(),
        }).unwrap_or_default()
    }

    /// Cancel on future drop, returning the armed trigger on normal completion.
    pub async fn request<F: Future>(f: F) -> (F::Output, CancelTrigger) {
        let mut future = std::pin::pin!(SCOPE.scope(Scope::Owner(CancelTrigger::default()), f));
        let value = future.as_mut().await;
        let Some(Scope::Owner(owner)) = future.take_value() else {
            unreachable!("request scope owns the trigger")
        };
        (value, owner)
    }

    /// Poll a streaming response under the same scope as its original handler.
    pub fn with_probe<R>(probe: CancelProbe, f: impl FnOnce() -> R) -> R {
        SCOPE.sync_scope(Scope::Worker(probe), f)
    }

    pub(super) async fn worker<F: Future>(probe: CancelProbe, f: F) -> F::Output {
        SCOPE.scope(Scope::Worker(probe), f).await
    }
}

pub(crate) fn current_cancel_probe() -> cogzilla_raster::work::CancelProbe {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    { cancellation::current_probe() }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    { Default::default() }
}

/// A job payload `J` paired with the [`WorkingMemoryLease`] that admitted it.
#[derive(Debug)]
pub(crate) struct Admitted<J> {
    job: J,
    lease: WorkingMemoryLease,
}

impl<J> Admitted<J> {
    /// Pair an already-reserved [`WorkingMemoryLease`] with `job`.
    #[inline]
    pub(crate) fn with_lease(job: J, lease: WorkingMemoryLease) -> Self {
        Self { job, lease }
    }

    /// Split into `(job, lease)` so callers passing `job` by value can bind `_lease` to the
    /// exact scope of execution.
    #[inline]
    pub(crate) fn into_parts(self) -> (J, WorkingMemoryLease) {
        (self.job, self.lease)
    }
}

/// Acquire (`>= WORKING_MEM_RESERVE_THRESHOLD`), grow, or shrink `lease` to `target_bytes`.
pub(crate) fn resize_lease(
    budget: &Arc<WorkingMemoryBudget>,
    lease: &mut WorkingMemoryLease,
    site: WorkingMemorySite,
    target_bytes: u64,
) -> Result<(), WorkError> {
    let current = lease.bytes();
    if current == 0 {
        if target_bytes >= crate::context::WORKING_MEM_RESERVE_THRESHOLD {
            *lease = budget.try_acquire_at(site, target_bytes)?;
        }
    } else if target_bytes > current {
        lease.try_grow_to(target_bytes)?;
    } else if target_bytes < current {
        lease.shrink_to(target_bytes);
    }
    Ok(())
}

/// Like [`resize_lease`], translating `None` (checked arithmetic overflow) into `WorkError::TooLarge`.
pub(crate) fn resize_lease_checked(
    budget: &Arc<WorkingMemoryBudget>,
    lease: &mut WorkingMemoryLease,
    site: WorkingMemorySite,
    target_bytes: Option<u64>,
) -> Result<(), WorkError> {
    let bytes = target_bytes.ok_or_else(|| budget.reject_too_large_at(site, u64::MAX))?;
    resize_lease(budget, lease, site, bytes)
}

/// Acquire a fresh [`WorkingMemoryLease`] for a checked byte estimate (returning an inert lease
/// below [`crate::context::WORKING_MEM_RESERVE_THRESHOLD`]).
pub(crate) fn acquire_lease_checked(
    budget: &Arc<WorkingMemoryBudget>,
    site: WorkingMemorySite,
    target_bytes: Option<u64>,
) -> Result<WorkingMemoryLease, WorkError> {
    let mut lease = WorkingMemoryLease::inert();
    resize_lease_checked(budget, &mut lease, site, target_bytes)?;
    Ok(lease)
}

/// Peak transient bytes for `rasterize_exact_coverage(win_w, win_h)`:
/// `24 * win_w * win_h + 8 * win_h` (`cov` output + scanline scratch).
pub(crate) fn exact_coverage_burn_bytes(win_w: usize, win_h: usize) -> Option<u64> {
    let n = checked_working_bytes(&[win_w, win_h])?;
    n.checked_mul(24)?.checked_add((win_h as u64).checked_mul(8)?)
}

/// Peak CPU weighted-stats reducer scratch bytes (`2 * 24 = 48` B/covered pixel when
/// area/length-weighted, or `2 * 16 = 32` B/covered pixel otherwise).
pub(crate) fn exact_cpu_reducer_scratch_bytes(
    covered_px: usize,
    area_weighted: bool,
) -> Option<u64> {
    checked_working_bytes(&[covered_px, if area_weighted { 48 } else { 32 }])
}

/// Peak transient bytes for exact coverage + CPU weighted reduction over `(win_w, win_h)`:
/// `max(exact_coverage_burn_bytes, 16*N retained coverage and area/length + exact_cpu_reducer_scratch_bytes)`.
pub(crate) fn exact_zonal_eval_bytes(
    win_w: usize,
    win_h: usize,
    area_weighted: bool,
) -> Option<u64> {
    let n_px = win_w.checked_mul(win_h)?;
    let burn = exact_coverage_burn_bytes(win_w, win_h)?;
    let geometry_retained = checked_working_bytes(&[n_px, 16])?;
    let reducer = exact_cpu_reducer_scratch_bytes(n_px, area_weighted)?;
    Some(burn.max(geometry_retained.checked_add(reducer)?))
}

/// Exact grid evaluation with all rendered f32 band planes retained.
pub(crate) fn exact_grid_stats_bytes(
    width: usize,
    height: usize,
    bands: usize,
    area_weighted: bool,
) -> Option<u64> {
    checked_working_bytes(&[width, height, bands, 4])?
        .checked_add(exact_zonal_eval_bytes(width, height, area_weighted)?)
}

/// Decoded source-block working bytes for `n_blocks` tiles/strips of `ifd` at native sample width.
pub(crate) fn ifd_decoded_blocks_bytes(ifd: &IfdMeta, n_blocks: usize) -> Option<u64> {
    let tile_px = (ifd.tile_width as usize).checked_mul(ifd.tile_height as usize)?;
    let tile_bands = if matches!(ifd.planar_config, PlanarConfig::Planar) {
        1
    } else {
        (ifd.samples_per_pixel as usize).max(1)
    };
    let sample_bytes = ifd.sample_type.bytes_per_sample().max(1);
    checked_working_bytes(&[n_blocks, tile_px, tile_bands, sample_bytes])
}

/// Run `n` indexed async items with bounded `concurrency`, returning results in input order.
/// On an `is_busy` error concurrency drops to the number of items still running (#1755) and
/// the item is requeued, at most twice. An item still busy after that waits until every other
/// item has finished, then gets one attempt on its own, so an item that fits alone never fails
/// because a sibling held memory.
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub async fn run_batch_with_busy_fallback<T, E, F, Fut, B, J>(
    n: usize,
    concurrency: usize,
    run: F,
    is_busy: B,
    on_join_err: J,
) -> Result<Vec<T>, E>
where
    T: MaybeSend + 'static,
    E: MaybeSend + 'static,
    F: Fn(usize) -> Fut + MaybeSend + MaybeSync + 'static,
    Fut: Future<Output = Result<T, E>> + MaybeSend + 'static,
    B: Fn(&E) -> bool + MaybeSend + MaybeSync + 'static,
    J: Fn(String) -> E,
{
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    if n > 1 && concurrency > 1 {
        const MAX_BUSY_RETRIES: u8 = 2;
        let run = Arc::new(run);
        let probe = cancellation::current_probe();
        let mut slots: Vec<Option<T>> = std::iter::repeat_with(|| None).take(n).collect();
        let mut pending: std::collections::VecDeque<(usize, u8)> = (0..n).map(|i| (i, 0)).collect();
        let mut cap = concurrency.min(n);
        let mut deferred = Vec::new();
        let mut set = tokio::task::JoinSet::new();
        while !pending.is_empty() || !set.is_empty() {
            while set.len() < cap
                && let Some((i, retries)) = pending.pop_front()
            {
                let run = Arc::clone(&run);
                set.spawn(cancellation::worker(probe.clone(), async move { (i, retries, run(i).await) }));
            }
            let Some(joined) = set.join_next().await else {
                break;
            };
            let (i, retries, res) = joined.map_err(|e| on_join_err(e.to_string()))?;
            match res {
                Ok(val) => slots[i] = Some(val),
                Err(err) if is_busy(&err) => {
                    cap = set.len().max(1);
                    if retries < MAX_BUSY_RETRIES && !set.is_empty() {
                        pending.push_front((i, retries + 1));
                    } else {
                        deferred.push(i);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        deferred.sort_unstable();
        for i in deferred {
            let run = Arc::clone(&run);
            set.spawn(cancellation::worker(probe.clone(), async move { (i, 0, run(i).await) }));
            if let Some(joined) = set.join_next().await {
                slots[i] = Some(joined.map_err(|e| on_join_err(e.to_string()))?.2?);
            }
        }
        return slots
            .into_iter()
            .map(|s| s.ok_or_else(|| on_join_err("batch slot missing after worker completion".into())))
            .collect();
    }

    let _ = (concurrency, &is_busy, &on_join_err);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(run(i).await?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
