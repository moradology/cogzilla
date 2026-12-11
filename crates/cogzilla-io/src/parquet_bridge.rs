//! Adapters between `cogzilla-rt` request primitives and the external `parqour` crate.
//!
//! `parqour` is workspace-independent and carries its own memory-pool, cancellation and
//! error-kind vocabulary. These helpers let the shared process-wide `cogzilla_rt` budget and the
//! per-request cancel flag drive parquet decoding, and map parquet failures back into
//! `cogzilla-rt` terms.

use std::sync::Arc;

use parqour::{MemoryError, MemoryPool, MemoryReservation, ParquetError};

/// Map a `parqour` memory admission failure onto the equivalent `cogzilla-rt` error.
///
/// `parqour` does not report the free headroom of a transient denial, so
/// [`cogzilla_rt::WorkError::Busy::available`] is `0`.
pub fn memory_error(err: MemoryError) -> cogzilla_rt::WorkError {
    if err.transient {
        cogzilla_rt::WorkError::Busy {
            needed: err.needed,
            available: 0,
            limit: err.limit,
        }
    } else {
        cogzilla_rt::WorkError::TooLarge {
            needed: err.needed,
            limit: err.limit,
        }
    }
}

/// The `cogzilla-rt` work error behind a parquet failure: memory admission denials and
/// cancellation. `None` for every other (data / format) error.
pub fn work_error(err: &ParquetError) -> Option<cogzilla_rt::WorkError> {
    match err {
        ParquetError::Memory(m) => Some(memory_error(*m)),
        ParquetError::Cancelled => Some(cogzilla_rt::WorkError::Cancelled),
        _ => None,
    }
}

/// Map a `cogzilla-rt` admission failure onto a `parqour` [`MemoryError`].
fn to_memory_error(err: cogzilla_rt::WorkError, needed: u64) -> MemoryError {
    match err {
        cogzilla_rt::WorkError::TooLarge { needed, limit } => MemoryError::too_large(needed, limit),
        cogzilla_rt::WorkError::Busy { needed, limit, .. } => MemoryError::busy(needed, limit),
        // Admission never reports cancellation; treat it as a transient denial.
        cogzilla_rt::WorkError::Cancelled => MemoryError::busy(needed, 0),
    }
}

/// Convert a `cogzilla-rt` cancellation check into a [`ParquetError`].
pub fn check_cancelled(probe: &cogzilla_rt::work::CancelProbe) -> Result<(), ParquetError> {
    probe.check().map_err(|_| ParquetError::Cancelled)
}

/// Classify a [`parqour::ErrorKind`] as the shared [`cogzilla_rt::ErrorKind`].
pub fn error_kind(kind: parqour::ErrorKind) -> cogzilla_rt::ErrorKind {
    use cogzilla_rt::ErrorKind as K;
    match kind {
        parqour::ErrorKind::Cancelled => K::Cancelled,
        parqour::ErrorKind::NotFound => K::NotFound,
        parqour::ErrorKind::InvalidInput => K::InvalidInput,
        parqour::ErrorKind::Unsupported => K::Unsupported,
        // Transient admission denials surface as `cogzilla_rt::WorkError::Busy` via
        // [`work_error`]; as a bare kind they are a (retryable) limit.
        parqour::ErrorKind::LimitExceeded | parqour::ErrorKind::Busy => K::LimitExceeded,
        parqour::ErrorKind::Corrupt => K::Corrupt,
        // `parqour::ErrorKind` is `#[non_exhaustive]`.
        _ => K::Internal,
    }
}

/// A request's cancel probe as the `parqour` cancel callback
/// ([`parqour::DecodeOptions::cancel`]): returns `true` once the request is cancelled.
pub fn cancel_fn(probe: cogzilla_rt::work::CancelProbe) -> impl Fn() -> bool + Send + Sync {
    move || probe.check().is_err()
}

/// Stack-allocated [`MemoryPool`] returned by [`memory_pool`], avoiding heap boxing per row group.
#[derive(Debug, Clone)]
pub enum BridgeMemoryPool {
    /// Enforce the shared `cogzilla-rt` working-memory budget.
    Bounded(RtMemoryPool),
    /// No configured budget: admit every reservation.
    Unbounded,
}

impl MemoryPool for BridgeMemoryPool {
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        match self {
            Self::Bounded(pool) => pool.try_reserve(bytes),
            Self::Unbounded => parqour::Unbounded.try_reserve(bytes),
        }
    }
}

/// The memory pool `parqour` admits decode memory against: the shared `cogzilla-rt`
/// budget, or [`parqour::Unbounded`] when no budget is configured.
pub fn memory_pool(budget: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>) -> BridgeMemoryPool {
    match budget {
        Some(b) => BridgeMemoryPool::Bounded(RtMemoryPool(Arc::clone(b))),
        None => BridgeMemoryPool::Unbounded,
    }
}

/// A shared `cogzilla-rt` working-memory budget as a `parqour` [`MemoryPool`].
#[derive(Debug, Clone)]
pub struct RtMemoryPool(pub Arc<cogzilla_rt::WorkingMemoryBudget>);

#[derive(Debug)]
struct RtReservation(cogzilla_rt::WorkingMemoryLease);

impl MemoryPool for RtMemoryPool {
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        self.0
            .try_acquire(bytes)
            .map(|lease| Box::new(RtReservation(lease)) as Box<dyn MemoryReservation>)
            .map_err(|e| to_memory_error(e, bytes))
    }
}

impl MemoryReservation for RtReservation {
    fn try_grow(&mut self, additional: u64) -> Result<(), MemoryError> {
        let target = self.0.bytes().saturating_add(additional);
        self.0
            .try_grow_to(target)
            .map_err(|e| to_memory_error(e, target))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_pool_admits_grows_releases_and_classifies_denials() {
        let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(100));
        let pool = memory_pool(Some(&budget));
        let mut r = pool.try_reserve(40).unwrap();
        assert_eq!(budget.live_bytes(), 40);
        r.try_grow(20).unwrap();
        assert_eq!(budget.live_bytes(), 60);
        let busy = pool.try_reserve(50).err().unwrap();
        assert!(busy.transient);
        assert!(matches!(
            work_error(&ParquetError::Memory(busy)),
            Some(cogzilla_rt::WorkError::Busy {
                needed: 50,
                limit: 100,
                ..
            })
        ));
        let too_large = pool.try_reserve(500).err().unwrap();
        assert!(!too_large.transient);
        assert_eq!(
            memory_error(too_large),
            cogzilla_rt::WorkError::TooLarge {
                needed: 500,
                limit: 100
            }
        );
        drop(r);
        assert_eq!(budget.live_bytes(), 0);
        assert!(memory_pool(None).try_reserve(u64::MAX).is_ok());
        assert_eq!(
            work_error(&ParquetError::Cancelled),
            Some(cogzilla_rt::WorkError::Cancelled)
        );
    }
}
