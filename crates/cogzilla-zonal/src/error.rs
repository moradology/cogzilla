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
mod tests {
    use super::*;
    use cogzilla_io::IoError;

    #[test]
    fn zonal_error_kind_classifies_every_variant() {
        assert_eq!(
            ZonalError::BadRequest("bad".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(ZonalError::SingularTransform.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            ZonalError::InvalidGeometry("unclosed ring".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ZonalError::InvalidClassId {
                value: "99".into(),
                num_classes: 10,
            }
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ZonalError::UnsupportedGeometry {
                kind: "Point",
                mode: "FractionalCoverage",
            }
            .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            ZonalError::AllocationLimitExceeded {
                requested_bytes: 2048,
                max_bytes: 1024,
            }
            .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            ZonalError::Io(IoError::Forbidden("https://blocked".into())).kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            ZonalError::Io(IoError::HttpStatus {
                status: 404,
                url: "https://ex/zones.fgb".into(),
            })
            .kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            ZonalError::Io(IoError::UpstreamTimeout("5s".into())).kind(),
            ErrorKind::Timeout
        );
    }
}
