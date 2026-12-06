use super::normalize_geographic_lon;

#[test]
fn normalize_geographic_lon_is_symmetric_across_two_turns() {
    assert_eq!(normalize_geographic_lon(179.5), Some(179.5));
    assert_eq!(normalize_geographic_lon(180.5), Some(-179.5));
    assert_eq!(normalize_geographic_lon(-180.5), Some(179.5));
    assert_eq!(normalize_geographic_lon(181.5), Some(-178.5));
    assert_eq!(normalize_geographic_lon(-540.5), Some(179.5));
    assert_eq!(normalize_geographic_lon(540.5), Some(-179.5));
    assert_eq!(normalize_geographic_lon(180.0), Some(180.0));
    assert_eq!(normalize_geographic_lon(-180.0), Some(-180.0));
    assert_eq!(normalize_geographic_lon(720.0), Some(0.0));
    assert_eq!(normalize_geographic_lon(-720.0), Some(0.0));
    assert_eq!(normalize_geographic_lon(900.5), None);
    assert_eq!(normalize_geographic_lon(-900.5), None);
    assert_eq!(normalize_geographic_lon(f64::NAN), None);
}
