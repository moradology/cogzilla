//! Typed error model for `cogzilla-zonal`: the `exactcover` error plus a bridge to the
//! workspace-wide [`ErrorKind`].

pub use cogzilla_rt::ErrorKind;
pub use exactcover::Error as ZonalError;

/// Classify a [`ZonalError`] with the workspace-wide [`ErrorKind`].
pub trait ZonalErrorExt {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    fn error_kind(&self) -> ErrorKind;
}

impl ZonalErrorExt for ZonalError {
    fn error_kind(&self) -> ErrorKind {
        match self {
            // Oversized label buffers and coverage windows are resource limits.
            ZonalError::AllocationLimitExceeded { .. } | ZonalError::WindowTooLarge { .. } => {
                ErrorKind::LimitExceeded
            }
            // Geometry complexity caps are a property of the caller's geometry: Cogzilla has
            // always answered them as invalid input (HTTP 400), although the engine classifies
            // them as limits.
            ZonalError::GeometryTooComplex { .. }
            | ZonalError::InvalidInput(_)
            | ZonalError::InvalidGeometry(_)
            | ZonalError::SingularTransform
            | ZonalError::LengthMismatch { .. }
            | ZonalError::InvalidMeasure { .. }
            | ZonalError::WindowMismatch { .. }
            | ZonalError::InvalidClassId { .. }
            | ZonalError::UnsupportedGeometry { .. } => ErrorKind::InvalidInput,
            // exactcover::Error is non-exhaustive. Avoid blaming callers for unknown errors.
            _ => ErrorKind::Internal,
        }
    }
}
