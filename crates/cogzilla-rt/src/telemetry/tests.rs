use super::*;

#[test]
fn inclusive_bounds_overflow_and_cumulative_counts() {
    const BOUNDS: [u64; 4] = [1, 4, 16, 64];
    let h = AtomicHistogram::<4>::new();
    h.observe(&BOUNDS, 0);
    h.observe(&BOUNDS, 1);
    h.observe(&BOUNDS, 4);
    h.observe(&BOUNDS, 5);
    h.observe(&BOUNDS, 64);
    h.observe(&BOUNDS, 65);

    let snap = h.snapshot();
    assert_eq!(snap.bins, [2, 1, 1, 1]);
    assert_eq!(snap.overflow, 1);
    assert_eq!(snap.total_count(), 6);
    assert_eq!(snap.cumulative_bins(), [2, 3, 4, 5]);
    assert_eq!(snap.sum, 1 + 4 + 5 + 64 + 65);
}
