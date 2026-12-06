use std::collections::HashSet;

use super::*;

#[test]
fn gpu_error_kind_classifies_every_variant() {
    assert_eq!(
        GpuError::NoAdapter {
            requested_index: None,
        }
        .kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        GpuError::NoAdapter {
            requested_index: Some(2),
        }
        .kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        GpuError::InvalidDimensions("zero dst dims".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        GpuError::Unsupported("unsupported DEM algorithm".into()).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        GpuError::BufferMap("channel dropped".into()).kind(),
        ErrorKind::Internal
    );
    assert_eq!(
        GpuError::DeviceLost("device destroyed".into()).kind(),
        ErrorKind::Internal
    );
    assert_eq!(
        GpuError::DeviceError("validation error".into()).kind(),
        ErrorKind::Internal
    );

    // Verify all 11 uniform workspace ErrorKind variants exist and are distinct.
    let all_kinds = HashSet::from([
        ErrorKind::InvalidInput,
        ErrorKind::NotFound,
        ErrorKind::OutOfBounds,
        ErrorKind::Forbidden,
        ErrorKind::Unsupported,
        ErrorKind::LimitExceeded,
        ErrorKind::Upstream,
        ErrorKind::Timeout,
        ErrorKind::Corrupt,
        ErrorKind::Io,
        ErrorKind::Internal,
    ]);
    assert_eq!(all_kinds.len(), 11);
}
