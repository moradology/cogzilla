use super::stac_allowed_methods;

#[test]
fn stac_allowed_methods_get_post_head_routes() {
    assert_eq!(
        stac_allowed_methods(&["statistics"]),
        Some("GET, POST, HEAD")
    );
}

#[test]
fn stac_allowed_methods_post_only_routes() {
    for route in [
        &["feature"][..],
        &["feature.png"][..],
        &["feature", "256x256.png"][..],
        &["points"][..],
        &["profile"][..],
    ] {
        assert_eq!(stac_allowed_methods(route), Some("POST"), "route={route:?}");
    }
}

#[test]
fn stac_allowed_methods_get_head_routes() {
    for route in [
        &["info"][..],
        &["info.geojson"][..],
        &["bounds"][..],
        &["assets"][..],
        &["asset_statistics"][..],
        &["tiles"][..],
        &["tiles", "WebMercatorQuad"][..],
        &["tiles", "WebMercatorQuad", "1", "2", "3"][..],
        &["contours"][..],
        &["point", "1.0,2.0"][..],
        &["preview"][..],
        &["preview", "256x256.png"][..],
        &["bbox", "0,0,1,1"][..],
        &["bbox", "0,0,1,1", "256x256.png"][..],
        &["map"][..],
        &["viewer"][..],
        &["renders"][..],
        &["renders", "rgb"][..],
        &["tilejson.json"][..],
        &["WebMercatorQuad", "tilejson.json"][..],
        &["map.html"][..],
        &["WebMercatorQuad", "map.html"][..],
        &["WMTSCapabilities.xml"][..],
        &["WebMercatorQuad", "WMTSCapabilities.xml"][..],
    ] {
        assert_eq!(
            stac_allowed_methods(route),
            Some("GET, HEAD"),
            "route={route:?}"
        );
    }
}

#[test]
fn stac_allowed_methods_unknown_routes() {
    for route in [
        &[][..],
        &["unknown"][..],
        &["statistics", "extra"][..],
        &["feature", "256x256.png", "extra"][..],
        &["featurex"][..],
        &["points", "extra"][..],
        &["profile", "extra"][..],
        &["point"][..],
        &["point", "1,2", "extra"][..],
        &["renders", "rgb", "extra"][..],
        &["a", "b", "tilejson.json"][..],
    ] {
        assert_eq!(stac_allowed_methods(route), None, "route={route:?}");
    }
}
