use super::*;
use crate::ErrorKind as K;
use cogzilla_kernel::vector::Resource;

#[test]
fn isoline_bridge_preserves_variant_and_kind() {
    use ExtractionError as E;
    for source in [
        E::NonFiniteLevel { index: 0 },
        E::UnsortedBreaks { index: 1 },
    ] {
        let err = TilerError::from(VectorError::from(source.clone()));
        assert_eq!(err.kind(), K::InvalidInput);
        assert!(matches!(err, TilerError::BadRequest(msg) if msg == source.to_string()));
    }
    for resource in [Resource::Vertices, Resource::Edges] {
        let source = E::LimitExceeded { resource, limit: 9 };
        let err = TilerError::from(VectorError::from(source.clone()));
        assert_eq!(err.kind(), K::LimitExceeded);
        assert!(matches!(err, TilerError::LimitExceeded(msg) if msg == source.to_string()));
    }
    let source = E::Topology("unclosed");
    let err = TilerError::from(VectorError::from(source.clone()));
    assert_eq!(err.kind(), K::Internal);
    assert!(matches!(err, TilerError::Internal(msg) if msg == source.to_string()));
}

#[test]
fn extraction_caps_survive_all_three_grid_operations() {
    let grid = ContourGrid::from_pixel_centers_values([0., 0., 2., 2.], 2, 2, vec![0., 1., 0., 1.])
        .unwrap();
    for source in [
        grid.try_contours(&[0.5], 1).unwrap_err(),
        grid.try_isobands(&[0., 1.], 1).unwrap_err(),
        grid.try_polygonize(1).unwrap_err(),
    ] {
        let err = TilerError::from(source);
        assert_eq!(err.kind(), K::LimitExceeded);
        assert!(matches!(err, TilerError::LimitExceeded(_)));
    }
}
