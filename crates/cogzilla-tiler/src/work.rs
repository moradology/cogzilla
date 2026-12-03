//! Owned and partitioned working-memory admission leases (SM-4: `Admitted<J>`).
//!
//! Wraps [`cogzilla_raster::WorkingMemoryLease`] alongside the admitted job payload `J` so the
//! lease cannot be dropped prematurely before `J` finishes executing (e.g. inside
//! `run_heavy_cpu` closures), and provides verified child-credit partitioning so concurrent
//! sub-jobs can never double-spend the same credit.

#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use cogzilla_raster::WorkingMemoryBudget;
use cogzilla_raster::WorkingMemoryLease;

#[cfg(test)]
use crate::error::TilerError;

/// A job payload `J` paired with the [`WorkingMemoryLease`] that admitted it.
///
/// The lease stays held for the full lifetime of `Admitted<J>` and is automatically returned to
/// the backing [`WorkingMemoryBudget`] when `Admitted<J>` drops (or transferred onto escaping
/// `Bytes` via [`Self::attach_to_bytes`]).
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

    /// Acquire a lease from `budget` when `est_bytes > threshold`, or attach an inert lease
    /// otherwise, and bundle it with `job`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn acquire(
        budget: &Arc<WorkingMemoryBudget>,
        est_bytes: u64,
        threshold: u64,
        job: J,
    ) -> Result<Self, TilerError> {
        let lease = if est_bytes > threshold {
            budget.try_acquire(est_bytes)?
        } else {
            WorkingMemoryLease::inert()
        };
        Ok(Self { job, lease })
    }

    /// Split into `(job, lease)` so callers passing `job` by value can bind `_lease` to the
    /// exact scope of execution.
    #[inline]
    pub(crate) fn into_parts(self) -> (J, WorkingMemoryLease) {
        (self.job, self.lease)
    }

    /// Bytes currently reserved by this admission lease.
    #[cfg(test)]
    #[inline]
    pub(crate) fn lease_bytes(&self) -> u64 {
        self.lease.bytes()
    }

    /// Carve out `child_bytes` of already-reserved credit into an independent child [`Admitted`]
    /// without touching global budget atomics.
    ///
    /// Unlike raw [`WorkingMemoryLease::split_off`] (which silently caps at remaining bytes),
    /// this checks that `self.lease` actually covers `child_bytes` so concurrent child jobs can
    /// never silently double-spend the parent's reservation.
    #[cfg(test)]
    pub(crate) fn try_partition_child<C>(
        &mut self,
        child_bytes: u64,
        child_job: C,
    ) -> Result<Admitted<C>, TilerError> {
        if child_bytes > 0 && self.lease.bytes() < child_bytes {
            return Err(TilerError::BadRequest(format!(
                "insufficient parent working-memory credit for child job: requested {child_bytes} bytes, available {} bytes",
                self.lease.bytes()
            )));
        }
        let child_lease = self.lease.split_off(child_bytes);
        Ok(Admitted {
            job: child_job,
            lease: child_lease,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_raster::WorkingMemoryBudget;

    use super::Admitted;

    #[test]
    fn admitted_retains_lease_until_drop_and_partitions_child_credit_strictly() {
        let budget = Arc::new(WorkingMemoryBudget::new(1024));
        let mut parent = Admitted::acquire(&budget, 600, 0, "parent").unwrap();
        assert_eq!(budget.live_bytes(), 600);
        assert_eq!(parent.lease_bytes(), 600);

        // Partition 250 bytes to child 1 -> parent drops to 350, global stays 600.
        let child1 = parent.try_partition_child(250, "child1").unwrap();
        assert_eq!(child1.lease_bytes(), 250);
        assert_eq!(parent.lease_bytes(), 350);
        assert_eq!(budget.live_bytes(), 600);

        // Attempting to partition 400 bytes fails strictly (no silent cap to 350!).
        assert!(parent.try_partition_child(400, "too_big").is_err());
        assert_eq!(parent.lease_bytes(), 350);
        assert_eq!(budget.live_bytes(), 600);

        // Dropping parent returns only parent's 350 bytes; child1's 250 remain reserved.
        drop(parent);
        assert_eq!(budget.live_bytes(), 250);

        // Dropping child1 returns the remaining 250 bytes.
        drop(child1);
        assert_eq!(budget.live_bytes(), 0);
    }
}
