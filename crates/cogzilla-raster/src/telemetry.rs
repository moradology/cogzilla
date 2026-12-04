//! Lock-free fixed-bucket histogram recorder for Prometheus telemetry across cogzilla crates.

use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free fixed-bucket histogram storing exclusive bin counts, an overflow bin, and an integer
/// sum (microseconds for durations, raw counts for sizes).
///
/// All updates use `Ordering::Relaxed` atomics and take zero locks. Cumulative Prometheus buckets
/// (`le="..."`, `le="+Inf"`, `_sum`, `_count`) are derived at scrape time from [`HistogramSnapshot`].
#[derive(Debug)]
pub struct AtomicHistogram<const N: usize> {
    bins: [AtomicU64; N],
    overflow: AtomicU64,
    sum: AtomicU64,
}

impl<const N: usize> Default for AtomicHistogram<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> AtomicHistogram<N> {
    /// Create a zeroed histogram.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bins: [const { AtomicU64::new(0) }; N],
            overflow: AtomicU64::new(0),
            sum: AtomicU64::new(0),
        }
    }

    /// Record a single integer `value` against sorted inclusive upper `bounds`.
    ///
    /// Values `<= bounds[i]` increment the first matching exclusive bin `i`; values strictly
    /// greater than `bounds[N - 1]` increment `overflow`.
    #[inline]
    pub fn observe(&self, bounds: &[u64; N], value: u64) {
        let mut idx = N;
        for (i, &b) in bounds.iter().enumerate() {
            if value <= b {
                idx = i;
                break;
            }
        }
        if idx < N {
            self.bins[idx].fetch_add(1, Ordering::Relaxed);
        } else {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
        self.sum.fetch_add(value, Ordering::Relaxed);
    }

    /// Copy the current exclusive bins, overflow bin, and sum.
    #[must_use]
    pub fn snapshot(&self) -> HistogramSnapshot<N> {
        let mut bins = [0u64; N];
        for (dst, src) in bins.iter_mut().zip(self.bins.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        HistogramSnapshot {
            bins,
            overflow: self.overflow.load(Ordering::Relaxed),
            sum: self.sum.load(Ordering::Relaxed),
        }
    }
}

/// Point-in-time copy of an [`AtomicHistogram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistogramSnapshot<const N: usize> {
    /// Exclusive counts for each finite upper bound.
    pub bins: [u64; N],
    /// Count of observations strictly greater than the largest finite upper bound.
    pub overflow: u64,
    /// Sum of observed integer values.
    pub sum: u64,
}

impl<const N: usize> Default for HistogramSnapshot<N> {
    fn default() -> Self {
        Self {
            bins: [0u64; N],
            overflow: 0,
            sum: 0,
        }
    }
}

impl<const N: usize> HistogramSnapshot<N> {
    /// Total observation count across all finite bins plus overflow (`+Inf`).
    #[must_use]
    pub fn total_count(&self) -> u64 {
        let mut total = self.overflow;
        for &c in &self.bins {
            total = total.saturating_add(c);
        }
        total
    }

    /// Cumulative bucket counts for each finite upper bound (monotonically non-decreasing).
    #[must_use]
    pub fn cumulative_bins(&self) -> [u64; N] {
        let mut out = [0u64; N];
        let mut acc = 0u64;
        for (dst, &c) in out.iter_mut().zip(self.bins.iter()) {
            acc = acc.saturating_add(c);
            *dst = acc;
        }
        out
    }
}

/// Convert a [`std::time::Duration`] into saturated integer microseconds (`u64`).
#[inline]
#[must_use]
pub fn duration_to_us(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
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
}
