use super::*;
use std::thread;

#[test]
fn budget_acquire_grow_shrink_split_and_drop_invariants() {
    let budget = Arc::new(WorkingMemoryBudget::new(1000));
    assert_eq!(budget.limit_bytes(), 1000);
    assert_eq!(budget.live_bytes(), 0);
    assert_eq!(budget.available_bytes(), 1000);

    // Zero-byte lease does not touch live_bytes, but can still grow against the budget.
    let mut lease = budget.try_acquire(0).unwrap();
    assert_eq!(lease.bytes(), 0);
    assert_eq!(budget.live_bytes(), 0);

    lease.try_grow_to(400).unwrap();
    assert_eq!(lease.bytes(), 400);
    assert_eq!(budget.live_bytes(), 400);
    assert_eq!(budget.peak_bytes(), 400);

    // Growing beyond total limit returns TooLarge and preserves existing 400 B lease.
    let err = lease.try_grow_to(1001).unwrap_err();
    assert_eq!(
        err,
        WorkError::TooLarge {
            needed: 1001,
            limit: 1000
        }
    );
    assert_eq!(lease.bytes(), 400);
    assert_eq!(budget.live_bytes(), 400);

    // Second lease consumes remaining 600 B.
    let lease2 = budget.try_acquire(600).unwrap();
    assert_eq!(budget.live_bytes(), 1000);
    assert_eq!(budget.peak_bytes(), 1000);

    // Further reservation returns Busy with available == 0.
    let busy = budget.try_acquire(1).unwrap_err();
    assert_eq!(
        busy,
        WorkError::Busy {
            needed: 1,
            available: 0,
            limit: 1000
        }
    );

    // Split off transfers credit without changing live_bytes.
    let child = lease.split_off(150);
    assert_eq!(lease.bytes(), 250);
    assert_eq!(child.bytes(), 150);
    assert_eq!(budget.live_bytes(), 1000);

    // Shrink returns freed bytes immediately.
    lease.shrink_to(100);
    assert_eq!(lease.bytes(), 100);
    assert_eq!(budget.live_bytes(), 850);

    drop(child);
    assert_eq!(budget.live_bytes(), 700);
    drop(lease);
    assert_eq!(budget.live_bytes(), 600);
    drop(lease2);
    assert_eq!(budget.live_bytes(), 0);

    let snap = budget.snapshot();
    assert_eq!(snap.limit_bytes, 1000);
    assert_eq!(snap.live_bytes, 0);
    assert_eq!(snap.peak_bytes, 1000);
    assert_eq!(snap.rejected_busy, 1);
    assert_eq!(snap.rejected_too_large, 1);
}

#[test]
fn budget_concurrent_reservations_never_exceed_limit_or_leak() {
    let budget = Arc::new(WorkingMemoryBudget::new(1024));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let b = Arc::clone(&budget);
        handles.push(thread::spawn(move || {
            for _ in 0..2000 {
                if let Ok(mut lease) = b.try_acquire(128) {
                    assert!(b.live_bytes() <= 1024);
                    let _ = lease.try_grow_to(256);
                    assert!(b.live_bytes() <= 1024);
                    let part = lease.split_off(64);
                    lease.shrink_to(32);
                    drop(part);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(budget.live_bytes(), 0);
    assert!(budget.peak_bytes() <= 1024);
}

#[test]
fn reject_too_large_bumps_counter() {
    let budget = WorkingMemoryBudget::new(1024);
    assert_eq!(budget.snapshot().rejected_too_large, 0);
    let err = budget.reject_too_large(u64::MAX);
    assert_eq!(
        err,
        WorkError::TooLarge {
            needed: u64::MAX,
            limit: 1024,
        }
    );
    assert_eq!(budget.snapshot().rejected_too_large, 1);
}

#[test]
fn checked_working_bytes_handles_normal_and_overflow() {
    assert_eq!(checked_working_bytes(&[4096, 4096, 4]), Some(67_108_864));
    assert_eq!(checked_working_bytes(&[usize::MAX, 2]), None);
}

#[test]
fn per_site_denials_track_busy_too_large_growth_and_match_aggregates() {
    let budget = Arc::new(WorkingMemoryBudget::new(1024));

    // Zero-byte and successful reservations must not increment denials.
    let _z = budget
        .try_acquire_at(WorkingMemorySite::BboxRender, 0)
        .unwrap();
    let mut lease = budget
        .try_acquire_at(WorkingMemorySite::BboxRender, 700)
        .unwrap();
    assert_eq!(
        budget.denial_snapshot(),
        WorkingMemoryDenialSnapshot::default()
    );

    // Busy denial on tagged site.
    assert!(matches!(
        budget.try_acquire_at(WorkingMemorySite::NativeZonal, 500),
        Err(WorkError::Busy { .. })
    ));
    // TooLarge denial on tagged site (direct + overflow helper).
    assert!(matches!(
        budget.try_acquire_at(WorkingMemorySite::Pansharpen, 2048),
        Err(WorkError::TooLarge { .. })
    ));
    let _ = budget.reject_too_large_at(WorkingMemorySite::MixedGridBbox, u64::MAX);
    // Failed lease growth uses Unspecified.
    assert!(matches!(
        lease.try_grow_to(2048),
        Err(WorkError::TooLarge { .. })
    ));

    let snap = budget.snapshot();
    let denials = budget.denial_snapshot();
    assert_eq!(
        denials.sites[WorkingMemorySite::NativeZonal.index()].busy,
        1
    );
    assert_eq!(
        denials.sites[WorkingMemorySite::Pansharpen.index()].too_large,
        1
    );
    assert_eq!(
        denials.sites[WorkingMemorySite::MixedGridBbox.index()].too_large,
        1
    );
    assert_eq!(
        denials.sites[WorkingMemorySite::Unspecified.index()].too_large,
        1
    );

    let sum_busy: u64 = denials.sites.iter().map(|s| s.busy).sum();
    let sum_too_large: u64 = denials.sites.iter().map(|s| s.too_large).sum();
    assert_eq!(sum_busy, snap.rejected_busy);
    assert_eq!(sum_too_large, snap.rejected_too_large);
    drop(lease);
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn reclaimer_evicts_idle_leases_before_returning_busy() {
    let budget = Arc::new(WorkingMemoryBudget::new(1024));
    let idle = Arc::new(std::sync::Mutex::new(vec![
        budget.try_acquire_optional(192).unwrap(),
        budget.try_acquire_optional(192).unwrap(),
    ]));
    let idle_for_cb = Arc::clone(&idle);
    let reclaimer: Arc<dyn Fn() -> usize + Send + Sync> = Arc::new(move || {
        let mut g = idle_for_cb.lock().unwrap();
        let freed: usize = g.iter().map(|l| l.bytes() as usize).sum();
        g.clear();
        freed
    });
    budget.register_reclaimer(Arc::clone(&reclaimer));
    // Duplicate registration must be a no-op.
    budget.register_reclaimer(reclaimer);

    // 768 + 384 > 1024, so NativeZonal must trigger the reclaimer and succeed with 0 busy denials.
    let zonal = budget
        .try_acquire_at(WorkingMemorySite::NativeZonal, 768)
        .expect("reclaimer should free idle optional leases before Busy");
    assert_eq!(budget.snapshot().rejected_busy, 0);
    assert_eq!(budget.live_bytes(), 768);
    assert!(idle.lock().unwrap().is_empty());
    drop(zonal);
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn busy_burst_duration_recorded_on_release_and_resets_when_idle() {
    let budget = Arc::new(WorkingMemoryBudget::new(100));
    let lease = budget.try_acquire(100).unwrap();
    assert!(!budget.snapshot().busy_active);

    budget.try_acquire(1).unwrap_err();
    thread::sleep(std::time::Duration::from_millis(5));
    budget.try_acquire(1).unwrap_err();
    let open = budget.snapshot();
    assert!(open.busy_active);
    assert_eq!((open.rejected_busy, open.busy_bursts), (2, 0));

    drop(lease);
    let closed = budget.snapshot();
    assert!(!closed.busy_active);
    assert_eq!(closed.busy_bursts, 1);
    assert!(closed.busy_burst_total_ns >= 5_000_000);
    assert_eq!(closed.busy_burst_max_ns, closed.busy_burst_total_ns);

    // Idle acquire/release does not open or close bursts.
    drop(budget.try_acquire(10).unwrap());
    assert_eq!(budget.snapshot().busy_bursts, 1);
}

#[test]
fn busy_burst_closes_only_when_rejected_request_would_fit() {
    let budget = Arc::new(WorkingMemoryBudget::new(100));
    let big = budget.try_acquire(60).unwrap();
    let mut small = budget.try_acquire(39).unwrap();
    budget.try_acquire(50).unwrap_err();
    assert!(budget.snapshot().busy_active);

    // A small acquire/release during an open 50-byte burst must not close it.
    let tiny = budget.try_acquire(1).unwrap();
    assert!(budget.snapshot().busy_active);
    drop(tiny);
    assert!(budget.snapshot().busy_active);

    // A 1-byte shrink still leaves headroom well below 50 bytes.
    small.shrink_to(38);
    let s = budget.snapshot();
    assert!(s.busy_active);
    assert_eq!(s.busy_bursts, 0);

    // Dropping the 60-byte lease leaves 38 live: 38 + 50 <= 100.
    drop(big);
    let s = budget.snapshot();
    assert!(!s.busy_active);
    assert_eq!(s.busy_bursts, 1);
}

#[test]
fn busy_burst_unlimited_overflow_stays_open_until_headroom_fits() {
    let budget = Arc::new(WorkingMemoryBudget::unlimited());
    let held = budget.try_acquire(10).unwrap();
    assert!(matches!(
        budget.try_acquire(u64::MAX),
        Err(WorkError::Busy { .. })
    ));
    assert!(budget.snapshot().busy_active);
    drop(held);
    let s = budget.snapshot();
    assert!(!s.busy_active);
    assert_eq!(s.busy_bursts, 1);
}

#[test]
fn busy_burst_keeps_first_opener_threshold_and_ignores_stale_closer() {
    let budget = Arc::new(WorkingMemoryBudget::new(100));
    let a = budget.try_acquire(60).unwrap();
    let b = budget.try_acquire(30).unwrap();
    // First rejection opens with needed=50; second rejection with needed=20 must not overwrite it.
    budget.try_acquire(50).unwrap_err();
    budget.try_acquire(20).unwrap_err();
    drop(b); // live=60, headroom=40 (< 50): still open.
    assert!(budget.snapshot().busy_active);
    drop(a); // live=0: closes burst 1.
    assert_eq!(budget.snapshot().busy_bursts, 1);

    // Open burst 2 with needed=50 while live=80; a stale close check must not close it.
    let c = budget.try_acquire(80).unwrap();
    budget.try_acquire(50).unwrap_err();
    budget.maybe_close_busy_burst();
    assert!(budget.snapshot().busy_active);
    assert_eq!(budget.snapshot().busy_bursts, 1);
    drop(c);
    assert!(!budget.snapshot().busy_active);
    assert_eq!(budget.snapshot().busy_bursts, 2);
}
