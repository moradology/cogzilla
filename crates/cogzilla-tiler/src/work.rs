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
                set.spawn(async move { (i, retries, run(i).await) });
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
            set.spawn(async move { (i, 0, run(i).await) });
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
mod tests {
    use std::sync::Arc;

    use cogzilla_raster::{WorkError, WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite};

    use super::{Admitted, resize_lease};
    use crate::context::WORKING_MEM_RESERVE_THRESHOLD;

    #[test]
    fn admitted_retains_working_memory_lease_until_job_drops() {
        let thr = WORKING_MEM_RESERVE_THRESHOLD;
        let budget = Arc::new(WorkingMemoryBudget::new(thr * 2));
        let site = WorkingMemorySite::NativeZonal;
        let mut lease = WorkingMemoryLease::inert();
        resize_lease(&budget, &mut lease, site, thr - 1).unwrap();
        assert_eq!(lease.bytes(), 0);
        resize_lease(&budget, &mut lease, site, thr).unwrap();
        resize_lease(&budget, &mut lease, site, thr + thr / 2).unwrap();
        resize_lease(&budget, &mut lease, site, thr / 2).unwrap();
        assert_eq!((lease.bytes(), budget.live_bytes()), (thr / 2, thr / 2));
        assert!(matches!(
            resize_lease(&budget, &mut lease, site, thr * 3),
            Err(WorkError::TooLarge { .. })
        ));
        let _other = budget.try_acquire(thr).unwrap();
        assert!(matches!(
            resize_lease(&budget, &mut lease, site, thr + 1),
            Err(WorkError::Busy { .. })
        ));
        assert_eq!((lease.bytes(), budget.live_bytes()), (thr / 2, thr / 2 + thr));
        drop(_other);

        let admitted = Admitted::with_lease(vec![1u8; 64], lease);
        let len = {
            let (payload, _lease) = admitted.into_parts();
            assert_eq!(budget.live_bytes(), thr / 2);
            payload.len()
        };
        assert_eq!((len, budget.live_bytes()), (64, 0));
    }

    /// An item that fits alone must not fail because a long-running sibling held memory
    /// through its throttled retries; results stay in input order.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn busy_item_waits_for_siblings_to_drain() {
        let budget = Arc::new(WorkingMemoryBudget::new(40));
        let jobs: [(u64, u64); 4] = [(20, 60), (8, 5), (8, 10), (21, 1)];
        let b = Arc::clone(&budget);
        let out = super::run_batch_with_busy_fallback(
            jobs.len(),
            4,
            move |i| {
                let b = Arc::clone(&b);
                async move {
                    let (bytes, ms) = jobs[i];
                    let _lease = b.try_acquire(bytes)?;
                    tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
                    Ok::<_, WorkError>(i)
                }
            },
            |e| matches!(e, WorkError::Busy { .. }),
            |_| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(out, vec![0, 1, 2, 3]);
    }
}
