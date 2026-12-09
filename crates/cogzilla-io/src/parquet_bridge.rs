//! Adapters between `cogzilla-rt` request primitives and the external `mini-parquet` crate.
//!
//! `mini-parquet` is workspace-independent and carries its own cancellation, working-memory and
//! error-kind vocabulary. These helpers let the shared process-wide `cogzilla_rt` budget and the
//! per-request cancel flag drive parquet decoding, and map parquet failures back into
//! `cogzilla-rt` terms.

use std::sync::Arc;

use mini_parquet::work as mp;

/// Map a `mini-parquet` work error onto the equivalent `cogzilla-rt` error.
pub fn work_error(err: mp::WorkError) -> cogzilla_rt::WorkError {
    match err {
        mp::WorkError::TooLarge { needed, limit } => cogzilla_rt::WorkError::TooLarge { needed, limit },
        mp::WorkError::Busy {
            needed,
            available,
            limit,
        } => cogzilla_rt::WorkError::Busy {
            needed,
            available,
            limit,
        },
        // `mp::WorkError` is `#[non_exhaustive]`; any future variant is an abort of the work.
        _ => cogzilla_rt::WorkError::Cancelled,
    }
}

/// Map a `cogzilla-rt` work error onto the equivalent `mini-parquet` error.
pub fn to_parquet_work_error(err: cogzilla_rt::WorkError) -> mp::WorkError {
    match err {
        cogzilla_rt::WorkError::Cancelled => mp::WorkError::Cancelled,
        cogzilla_rt::WorkError::TooLarge { needed, limit } => mp::WorkError::TooLarge { needed, limit },
        cogzilla_rt::WorkError::Busy {
            needed,
            available,
            limit,
        } => mp::WorkError::Busy {
            needed,
            available,
            limit,
        },
    }
}

/// Convert a `cogzilla-rt` cancellation check into a [`mini_parquet::ParquetError`].
pub fn check_cancelled(probe: &cogzilla_rt::work::CancelProbe) -> Result<(), mini_parquet::ParquetError> {
    probe
        .check()
        .map_err(|e| mini_parquet::ParquetError::Work(to_parquet_work_error(e)))
}

/// Classify a [`mini_parquet::ErrorKind`] as the shared [`cogzilla_rt::ErrorKind`].
pub fn error_kind(kind: mini_parquet::ErrorKind) -> cogzilla_rt::ErrorKind {
    use cogzilla_rt::ErrorKind as K;
    match kind {
        mini_parquet::ErrorKind::Cancelled => K::Cancelled,
        mini_parquet::ErrorKind::NotFound => K::NotFound,
        mini_parquet::ErrorKind::Unsupported => K::Unsupported,
        mini_parquet::ErrorKind::LimitExceeded => K::LimitExceeded,
        mini_parquet::ErrorKind::Corrupt => K::Corrupt,
        // `mini_parquet::ErrorKind` is `#[non_exhaustive]`.
        _ => K::Internal,
    }
}

/// Wrap a request's cancel probe so `mini-parquet` polls the same flag.
pub fn cancel_probe(probe: cogzilla_rt::work::CancelProbe) -> mp::CancelProbe {
    mp::CancelProbe::from_fn(move || probe.check().is_err())
}

/// Wrap a shared `cogzilla-rt` budget so `mini-parquet` admits its decode memory against it.
///
/// `None` (no budget configured) maps to `None`, which disables admission in `mini-parquet`.
pub fn working_memory(
    budget: Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>,
) -> Option<Arc<mp::WorkingMemoryBudget>> {
    budget.map(|b| {
        Arc::new(mp::WorkingMemoryBudget::from_backend(Arc::new(RtBackend(
            Arc::clone(b),
        ))))
    })
}

#[derive(Debug)]
struct RtBackend(Arc<cogzilla_rt::WorkingMemoryBudget>);

#[derive(Debug)]
struct RtGrant(cogzilla_rt::WorkingMemoryLease);

impl mp::MemoryBackend for RtBackend {
    fn try_acquire(&self, bytes: u64) -> Result<Box<dyn mp::MemoryGrant>, mp::WorkError> {
        self.0
            .try_acquire(bytes)
            .map(|lease| Box::new(RtGrant(lease)) as Box<dyn mp::MemoryGrant>)
            .map_err(to_parquet_work_error)
    }
}

impl mp::MemoryGrant for RtGrant {
    fn try_grow_to(&mut self, target_bytes: u64) -> Result<(), mp::WorkError> {
        self.0.try_grow_to(target_bytes).map_err(to_parquet_work_error)
    }
}
