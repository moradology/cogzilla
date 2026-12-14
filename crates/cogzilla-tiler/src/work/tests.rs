use std::sync::Arc;

use cogzilla_rt::{WorkError, WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite};

use super::{Admitted, acquire_lease_checked, resize_lease, resize_lease_checked};
use crate::context::WORKING_MEM_RESERVE_THRESHOLD;

#[test]
fn admitted_retains_working_memory_lease_until_job_drops() {
    let thr = WORKING_MEM_RESERVE_THRESHOLD;
    let budget = Arc::new(WorkingMemoryBudget::new(thr * 2));
    let site = WorkingMemorySite::NativeZonal;
    // Exact-threshold (`== 8 MiB`) must acquire a real lease and contend under `Busy`,
    // while `None` (overflow) translates to `TooLarge`.
    assert!(matches!(
        acquire_lease_checked(&budget, site, None),
        Err(WorkError::TooLarge { .. })
    ));
    let exact = acquire_lease_checked(&budget, site, Some(thr)).unwrap();
    assert_eq!((exact.bytes(), budget.live_bytes()), (thr, thr));
    let _occupy = budget.try_acquire(thr).unwrap();
    assert!(matches!(
        acquire_lease_checked(&budget, site, Some(thr)),
        Err(WorkError::Busy { .. })
    ));
    drop((exact, _occupy));

    let mut lease = WorkingMemoryLease::inert();
    resize_lease_checked(&budget, &mut lease, site, Some(thr - 1)).unwrap();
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
    assert_eq!(
        (lease.bytes(), budget.live_bytes()),
        (thr / 2, thr / 2 + thr)
    );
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
