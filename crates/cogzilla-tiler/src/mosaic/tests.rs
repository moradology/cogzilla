use super::lookup_wgs84;
use std::future::ready;

#[tokio::test]
async fn single_lookup_preserves_extra_catalog_scenes() {
    let scenes = lookup_wgs84([-10., -5., 10., 5.], false, Some(2), |_| {
        ready(Ok(vec!["first", "redundant", "last"]))
    })
    .await
    .unwrap();
    assert_eq!(scenes, ["first", "redundant", "last"]);
}

#[tokio::test]
async fn lookup_clamps_finite_latitudes() {
    let bounds = lookup_wgs84([-10., -95., 10., 95.], false, None, |bbox| {
        ready(Ok(vec![bbox]))
    })
    .await
    .unwrap();
    assert_eq!(bounds, [[-10., -90., 10., 90.]]);
}

#[tokio::test]
async fn lookup_rejects_nonfinite_latitudes() {
    for lat in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for bbox in [[-10., lat, 10., 5.], [-10., -5., 10., lat]] {
            assert!(
                lookup_wgs84(bbox, false, None, |_| ready(Ok(vec![()])))
                    .await
                    .is_err(),
                "{bbox:?}"
            );
        }
    }
}
