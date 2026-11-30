//! Typed error model for `cogzilla-zonal`.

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
