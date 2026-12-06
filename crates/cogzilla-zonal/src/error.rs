//! Typed error model for `cogzilla-zonal`.

pub use cogzilla_io::ErrorKind;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ZonalError {
    #[error("invalid zonal input: {0}")]
    BadRequest(String),
    #[error("singular affine transform")]
    SingularTransform,
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),
    #[error("invalid class id {value} (expected 0..{num_classes})")]
    InvalidClassId { value: String, num_classes: usize },
    #[error("unsupported geometry {kind} for burn mode {mode}")]
    UnsupportedGeometry { kind: &'static str, mode: &'static str },
    #[error("burned label tensor size {requested_bytes} bytes exceeds cap {max_bytes} bytes")]
    AllocationLimitExceeded { requested_bytes: usize, max_bytes: usize },
    #[error("I/O error: {0}")]
    Io(#[from] cogzilla_io::IoError),
}

impl ZonalError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::BadRequest(_)
            | Self::SingularTransform
            | Self::InvalidGeometry(_)
            | Self::InvalidClassId { .. } => ErrorKind::InvalidInput,
            Self::UnsupportedGeometry { .. } => ErrorKind::Unsupported,
            Self::AllocationLimitExceeded { .. } => ErrorKind::LimitExceeded,
            Self::Io(err) => err.kind(),
        }
    }
}

#[cfg(test)]
mod tests;
