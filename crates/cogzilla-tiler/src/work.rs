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

/// Run `n` indexed async items with bounded `concurrency` in input order, falling back to
/// sequential panic-isolated execution for remaining items after any `is_busy` error drains.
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
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let state = Arc::new((run, is_busy, AtomicUsize::new(0), AtomicBool::new(false)));
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..concurrency.min(n) {
            let st = Arc::clone(&state);
            set.spawn(async move {
                let mut local = Vec::new();
                while !st.3.load(Ordering::Acquire) {
                    let i = st.2.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    match (st.0)(i).await {
                        Ok(val) => local.push((i, val)),
                        Err(err) if (st.1)(&err) => {
                            st.3.store(true, Ordering::Release);
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                Ok::<_, E>(local)
            });
        }

        let mut slots: Vec<Option<T>> = std::iter::repeat_with(|| None).take(n).collect();
        while let Some(joined) = set.join_next().await {
            for (i, val) in joined.map_err(|e| on_join_err(e.to_string()))?? {
                slots[i] = Some(val);
            }
        }
        if state.3.load(Ordering::Acquire) {
            let mut serial = tokio::task::JoinSet::new();
            for (i, slot) in slots.iter_mut().enumerate().filter(|(_, s)| s.is_none()) {
                let st = Arc::clone(&state);
                serial.spawn(async move { (st.0)(i).await });
                if let Some(joined) = serial.join_next().await {
                    *slot = Some(joined.map_err(|e| on_join_err(e.to_string()))??);
                }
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
}
