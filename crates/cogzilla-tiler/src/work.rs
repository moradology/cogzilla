//! Owned working-memory admission lease paired with its job payload (SM-4).
//!
//! Bundling [`cogzilla_raster::WorkingMemoryLease`] with the admitted job `J` guarantees the
//! lease stays held until `J` finishes executing (e.g. across `run_heavy_cpu` boundaries) and
//! cannot be dropped prematurely before computation starts.

use cogzilla_raster::WorkingMemoryLease;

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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_raster::WorkingMemoryBudget;

    use super::Admitted;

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
}
