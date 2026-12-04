//! Owned working-memory admission lease helpers and bounded batch retry utilities (SM-4, #1967).
//!
//! Bundling [`cogzilla_raster::WorkingMemoryLease`] with the admitted job `J` guarantees the
//! lease stays held until `J` finishes executing (e.g. across `run_heavy_cpu` boundaries) and
//! cannot be dropped prematurely before computation starts.

use std::future::Future;
use std::sync::Arc;

use cogzilla_io::{MaybeSend, MaybeSync};
use cogzilla_raster::{WorkError, WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite};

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

/// Resize `lease` to `target_bytes` against `budget` using unified admission semantics:
///
/// - When `budget` is `None`, returns `Ok(())` and leaves `lease` untouched.
/// - When `lease.bytes() == 0` (inert/unadmitted), acquires only if
///   `target_bytes >= WORKING_MEM_RESERVE_THRESHOLD` via `try_acquire_at` (never calling
///   `try_grow_to` on an inert lease).
/// - When `lease.bytes() > 0` (already admitted):
///   - `target_bytes > lease.bytes()` grows in place via `try_grow_to` (reserving only the delta
///     and preserving the prior charge on `Busy` / `TooLarge`).
///   - `target_bytes < lease.bytes()` shrinks in place via `shrink_to` to the exact retained
///     `target_bytes`, even below `WORKING_MEM_RESERVE_THRESHOLD`.
pub(crate) fn resize_lease(
    budget: Option<&Arc<WorkingMemoryBudget>>,
    lease: &mut WorkingMemoryLease,
    site: WorkingMemorySite,
    target_bytes: u64,
) -> Result<(), WorkError> {
    let Some(budget) = budget else {
        return Ok(());
    };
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

/// Run `n` indexed async items with bounded `concurrency`, returning results in input order.
///
/// On native targets with `native-io` and `concurrency > 1` (and `n > 1`), spawns up to
/// `concurrency.min(n)` workers. On the first item failing with an error for which
/// `is_busy(&err)` returns `true`, workers stop claiming fresh indices while non-busy errors
/// propagate immediately. Once all in-flight parallel workers drain (releasing their
/// working-memory leases), deferred `Busy` and remaining untouched indices are executed
/// sequentially one at a time in ascending index order (still inside the `JoinSet` for panic
/// isolation); a `Busy` during the serial pass propagates directly.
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
    if n == 0 {
        return Ok(Vec::new());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    if n > 1 && concurrency > 1 {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let run = Arc::new(run);
        let is_busy = Arc::new(is_busy);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let stop_parallel = Arc::new(AtomicBool::new(false));
        let workers = concurrency.min(n);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..workers {
            let run_c = Arc::clone(&run);
            let is_busy_c = Arc::clone(&is_busy);
            let next_c = Arc::clone(&next_idx);
            let stop_c = Arc::clone(&stop_parallel);
            set.spawn(async move {
                let mut local = Vec::new();
                loop {
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    let i = next_c.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    match run_c(i).await {
                        Ok(val) => local.push((i, val)),
                        Err(err) if is_busy_c(&err) => {
                            stop_c.store(true, Ordering::Release);
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                Ok::<_, E>(local)
            });
        }

        let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
        while let Some(joined) = set.join_next().await {
            let worker_res = joined.map_err(|e| on_join_err(e.to_string()))??;
            for (i, val) in worker_res {
                slots[i] = Some(val);
            }
        }
        if stop_parallel.load(Ordering::Acquire) {
            let mut serial_set = tokio::task::JoinSet::new();
            for (i, slot) in slots.iter_mut().enumerate() {
                if slot.is_some() {
                    continue;
                }
                let run_c = Arc::clone(&run);
                serial_set.spawn(async move { run_c(i).await });
                let Some(joined) = serial_set.join_next().await else {
                    return Err(on_join_err(
                        "serial retry task missing from join set".into(),
                    ));
                };
                *slot = Some(joined.map_err(|e| on_join_err(e.to_string()))??);
            }
        }
        return slots
            .into_iter()
            .map(|slot| {
                slot.ok_or_else(|| {
                    on_join_err("batch slot missing after worker completion".into())
                })
            })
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
mod tests {
    use std::sync::Arc;

    use cogzilla_raster::{WorkError, WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite};

    use super::{Admitted, resize_lease};
    use crate::context::WORKING_MEM_RESERVE_THRESHOLD;

    #[test]
    fn admitted_retains_working_memory_lease_until_job_drops() {
        let budget = Arc::new(WorkingMemoryBudget::new(1024));
        let lease = budget.try_acquire(600).unwrap();
        let admitted = Admitted::with_lease(vec![1u8; 64], lease);
        assert_eq!(budget.live_bytes(), 600);

        // Moving `admitted` across a closure boundary keeps the lease live until `into_parts` drops.
        let len = {
            let (payload, _lease) = admitted.into_parts();
            assert_eq!(budget.live_bytes(), 600);
            payload.len()
        };
        assert_eq!(len, 64);
        assert_eq!(budget.live_bytes(), 0);
    }

    #[test]
    fn resize_lease_handles_threshold_subthreshold_shrink_and_failed_growth() {
        let thr = WORKING_MEM_RESERVE_THRESHOLD;
        let budget = Arc::new(WorkingMemoryBudget::new(thr * 2));
        let site = WorkingMemorySite::NativeZonal;
        let mut lease = WorkingMemoryLease::inert();

        // None budget leaves lease inert.
        resize_lease(None, &mut lease, site, thr * 4).unwrap();
        assert_eq!(lease.bytes(), 0);

        // Below threshold stays inert; exact threshold equality acquires.
        resize_lease(Some(&budget), &mut lease, site, thr - 1).unwrap();
        assert_eq!(lease.bytes(), 0);
        assert_eq!(budget.live_bytes(), 0);

        resize_lease(Some(&budget), &mut lease, site, thr).unwrap();
        assert_eq!(lease.bytes(), thr);
        assert_eq!(budget.live_bytes(), thr);

        // Grow in place, then shrink below threshold: sub-threshold retained bytes stay charged.
        let peak = thr + thr / 2;
        let retained = thr / 2;
        resize_lease(Some(&budget), &mut lease, site, peak).unwrap();
        assert_eq!(lease.bytes(), peak);
        assert_eq!(budget.live_bytes(), peak);

        resize_lease(Some(&budget), &mut lease, site, retained).unwrap();
        assert_eq!(lease.bytes(), retained);
        assert_eq!(budget.live_bytes(), retained);

        // Failed growth (TooLarge and Busy) preserves the existing charge.
        assert!(matches!(
            resize_lease(Some(&budget), &mut lease, site, thr * 3),
            Err(WorkError::TooLarge { .. })
        ));
        assert_eq!(lease.bytes(), retained);
        assert_eq!(budget.live_bytes(), retained);

        let _other = budget.try_acquire(thr).unwrap();
        assert!(matches!(
            resize_lease(Some(&budget), &mut lease, site, thr + 1),
            Err(WorkError::Busy { .. })
        ));
        assert_eq!(lease.bytes(), retained);
        assert_eq!(budget.live_bytes(), retained + thr);
    }
}
