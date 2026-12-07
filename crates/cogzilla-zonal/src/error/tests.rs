use super::*;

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
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ZonalError::AllocationLimitExceeded {
            requested_bytes: 2048,
            max_bytes: 1024,
        }
        .kind(),
        ErrorKind::LimitExceeded
    );
}
