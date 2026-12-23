use super::*;

#[test]
fn wms_online_resource_strips_protocol_params_and_keeps_dataset_params() {
    let kept = wms_online_resource_at(
        "https://tiles.example.com/",
        "/cog/wms",
        "SERVICE=WMS&Request=GetCapabilities&VERSION=1.3.0&url=s3%3A%2F%2Fb%2Fa.tif&bidx=1&FORMAT=image/png&rescale=0,255",
    );
    assert_eq!(
        kept,
        "https://tiles.example.com/cog/wms?url=s3%3A%2F%2Fb%2Fa.tif&bidx=1&rescale=0,255&"
    );

    let empty = wms_online_resource_at(
        "tiles.example.com",
        "/cog/wms",
        "SERVICE=WMS&REQUEST=GetMap&LAYERS=cog",
    );
    assert_eq!(empty, "http://tiles.example.com/cog/wms?");
}

#[test]
fn negotiate_wms_version_follows_ogc_rules_and_rejects_malformed() {
    assert_eq!(negotiate_wms_version(None).unwrap(), WmsVersion::V1_3_0);
    assert_eq!(negotiate_wms_version(Some("")).unwrap(), WmsVersion::V1_3_0);
    assert_eq!(
        negotiate_wms_version(Some("  ")).unwrap(),
        WmsVersion::V1_3_0
    );
    assert_eq!(
        negotiate_wms_version(Some("1.3.0")).unwrap(),
        WmsVersion::V1_3_0
    );
    assert_eq!(
        negotiate_wms_version(Some("2.0.0")).unwrap(),
        WmsVersion::V1_3_0
    );
    assert_eq!(
        negotiate_wms_version(Some("1.1.1")).unwrap(),
        WmsVersion::V1_1_1
    );
    assert_eq!(
        negotiate_wms_version(Some("1.2.9")).unwrap(),
        WmsVersion::V1_1_1
    );
    assert_eq!(
        negotiate_wms_version(Some("0.9.0")).unwrap(),
        WmsVersion::V1_1_1
    );

    assert!(negotiate_wms_version(Some("abc")).is_err());
    assert!(negotiate_wms_version(Some("1.2.3.4")).is_err());
    assert!(negotiate_wms_version(Some("1..0")).is_err());
}

#[test]
fn wms_layer_crs_and_axis_order_helpers() {
    let native = Some(WmsNativeCrs {
        epsg: 32610,
        bounds: [400_000.0, 4_000_000.0, 500_000.0, 4_100_000.0],
        latitude_first: false,
    });
    let v130 = wms_layer_crs(native, WmsVersion::V1_3_0);
    assert_eq!(v130[0], "CRS:84");
    assert_eq!(v130[1], "EPSG:4326");
    assert_eq!(v130[2], "EPSG:3857");
    assert!(v130.contains(&"EPSG:32610".to_string()));
    // No duplicates even if native is 4326.
    let dup_check = wms_layer_crs(
        Some(WmsNativeCrs {
            epsg: 4326,
            bounds: [0.0, 0.0, 1.0, 1.0],
            latitude_first: true,
        }),
        WmsVersion::V1_1_1,
    );
    assert!(!dup_check.contains(&"CRS:84".to_string()));
    assert_eq!(dup_check.iter().filter(|c| *c == "EPSG:4326").count(), 1);
}

#[test]
fn projected_axis_order_uses_epsg_definitions() {
    for epsg in [3006, 2180, 31467, 3844, 3301, 3035] {
        assert!(wms_projected_crs_is_northing_first(epsg), "EPSG:{epsg}");
    }
    for epsg in [3857, 32632, 4326] {
        assert!(!wms_projected_crs_is_northing_first(epsg), "EPSG:{epsg}");
    }
}

#[test]
fn build_wms_capabilities_renders_v130_v111_and_nan_fallback() {
    let native = Some(WmsNativeCrs {
        epsg: 4269,
        bounds: [-120.0, 35.0, -119.0, 36.0],
        latitude_first: true,
    });

    let xml130 = build_wms_capabilities(
        "https://example.com",
        "url=a.tif&bidx=1&SERVICE=WMS",
        [-120.0, 35.0, -119.0, 36.0],
        native,
        WmsVersion::V1_3_0,
    );
    assert!(xml130.contains("<WMS_Capabilities version=\"1.3.0\""));
    assert!(xml130.contains("<CRS>CRS:84</CRS>"));
    assert!(xml130.contains("url=a.tif&amp;bidx=1&amp;"));
    // WMS 1.3.0 swaps EPSG:4326 and latitude-first native CRS axes.
    assert!(xml130.contains(
        "<BoundingBox CRS=\"EPSG:4326\" minx=\"35\" miny=\"-120\" maxx=\"36\" maxy=\"-119\"/>"
    ));
    assert!(xml130.contains(
        "<BoundingBox CRS=\"EPSG:4269\" minx=\"35\" miny=\"-120\" maxx=\"36\" maxy=\"-119\"/>"
    ));

    let xml111 = build_wms_capabilities(
        "https://example.com",
        "url=a.tif",
        [f64::NAN, 0.0, 1.0, 1.0],
        native,
        WmsVersion::V1_1_1,
    );
    assert!(xml111.contains("<WMT_MS_Capabilities version=\"1.1.1\">"));
    assert!(xml111.contains("<SRS>EPSG:4326</SRS>"));
    // Non-finite bounds fall back to global WGS84 extent.
    assert!(
        xml111.contains("<LatLonBoundingBox minx=\"-180\" miny=\"-90\" maxx=\"180\" maxy=\"90\"/>")
    );
    // WMS 1.1.1 keeps lon/easting first even when latitude_first is true.
    assert!(xml111.contains(
        "<BoundingBox SRS=\"EPSG:4269\" minx=\"-120\" miny=\"35\" maxx=\"-119\" maxy=\"36\"/>"
    ));
}

#[test]
fn validate_wms_layers_accepts_cog_and_rejects_missing_or_unknown() {
    assert!(validate_wms_layers(Some("cog")).is_ok());
    assert!(validate_wms_layers(Some(" cog , cog ")).is_ok());
    assert!(
        validate_wms_layers(None)
            .unwrap_err()
            .contains("requires LAYERS")
    );
    assert!(
        validate_wms_layers(Some("   "))
            .unwrap_err()
            .contains("requires LAYERS")
    );
    assert!(
        validate_wms_layers(Some("dem"))
            .unwrap_err()
            .contains("unknown WMS layer 'dem'")
    );
    assert!(
        validate_wms_layers(Some("cog,extra"))
            .unwrap_err()
            .contains("unknown WMS layer 'extra'")
    );
}

#[test]
fn build_wms_service_exception_escapes_xml_and_sets_content_type() {
    let (xml111, ct111) = build_wms_service_exception(
        Some("LayerNotDefined"),
        "bad <layer> & 'name'",
        WmsVersion::V1_1_1,
    );
    assert_eq!(ct111, "application/vnd.ogc.se_xml");
    assert!(xml111.contains("version=\"1.1.1\""));
    assert!(xml111.contains("code=\"LayerNotDefined\""));
    assert!(xml111.contains("bad &lt;layer&gt; &amp;"));

    let (xml130, ct130) = build_wms_service_exception(None, "oops", WmsVersion::V1_3_0);
    assert_eq!(ct130, "text/xml");
    assert!(xml130.contains("version=\"1.3.0\""));
    assert!(xml130.contains("<ServiceException>oops</ServiceException>"));
}

#[test]
fn parse_wms_format_handles_mime_types_parameters_and_invalid_values() {
    assert_eq!(
        parse_wms_format(None, None, 85).unwrap(),
        (OutputFormat::Png, "image/png")
    );
    assert_eq!(
        parse_wms_format(Some("image/png; mode=8bit"), None, 85).unwrap(),
        (OutputFormat::Png, "image/png")
    );
    assert_eq!(
        parse_wms_format(Some("IMAGE/JPEG"), None, 80).unwrap(),
        (OutputFormat::Jpeg { quality: 80 }, "image/jpeg")
    );
    assert_eq!(
        parse_wms_format(Some("image/webp"), Some(75.0), 85).unwrap(),
        (
            OutputFormat::Webp {
                quality: Some(75.0)
            },
            "image/webp"
        )
    );
    let (tif_fmt, tif_ct) = parse_wms_format(Some("image/geotiff"), None, 85).unwrap();
    assert_eq!(tif_fmt, OutputFormat::RawRgba);
    assert!(tif_ct.contains("tiff"));

    assert!(parse_wms_format(Some("image/gif"), None, 85).is_err());
}
