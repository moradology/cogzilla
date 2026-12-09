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
        match self.kind() {
            exactcover::ErrorKind::LimitExceeded => ErrorKind::LimitExceeded,
            // `exactcover::ErrorKind` is `#[non_exhaustive]`; anything else is a caller-input
            // problem.
            _ => ErrorKind::InvalidInput,
        }
    }
}
