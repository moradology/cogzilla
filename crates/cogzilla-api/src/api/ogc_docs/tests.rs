use super::*;

#[test]
fn media_type_normalizes_jpeg() {
    assert_eq!(wmts_media_type("jpg"), "image/jpeg");
    assert_eq!(wmts_media_type("JPEG"), "image/jpeg");
    assert_eq!(wmts_media_type("webp"), "image/webp");
    assert_eq!(wmts_media_type("tif"), "image/tiff; application=geotiff");
    assert_eq!(wmts_media_type("png"), "image/png");
}

#[test]
fn wmts_builder_escapes_and_handles_antimeridian() {
    let layer = WmtsLayerSpec {
        title: "Temp <A&B>",
        identifier: "temp&1",
        style_id: "default",
        style_title: None,
        bounds: [170.0, -10.0, -170.0, 10.0],
        tms_id: "WebMercatorQuad",
        minzoom: 1,
        maxzoom: 2,
        media_type: wmts_media_type("jpg"),
        tile_template:
            "http://host/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpg?a=1&b=2".into(),
    };
    let xml = build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: "Svc & Co",
        capabilities_url: "http://host/WMTSCapabilities.xml?a=1&b=2",
        tile_base_url: "http://host/tiles/WebMercatorQuad",
        tile_scale: 2,
        use_epsg: true,
        layers: &[layer],
    });
    assert!(xml.contains("<ows:Title>Temp &lt;A&amp;B&gt;</ows:Title>"));
    assert!(xml.contains("<ows:Identifier>temp&amp;1</ows:Identifier>"));
    assert!(xml.contains("<Format>image/jpeg</Format>"));
    assert!(xml.contains("<TileWidth>512</TileWidth>"));
    assert!(xml.contains("<ows:SupportedCRS>EPSG:3857</ows:SupportedCRS>"));
    // Antimeridian at z=1 spans both columns 0..=1.
    assert!(xml.contains("<MinTileCol>0</MinTileCol>"));
    assert!(xml.contains("<MaxTileCol>1</MaxTileCol>"));
    assert_eq!(xml.matches("<TileMatrix>").count(), 4); // 2 in limits + 2 defs
}

#[test]
fn tilejson_3_builder_emits_spec_fields() {
    let tj = build_tilejson_3(TileJsonSpec {
        name: Some("layer"),
        version: "1.0.0",
        tiles: vec!["http://host/tiles/{z}/{x}/{y}".into()],
        minzoom: 2,
        maxzoom: 10,
        bounds: [10.0, 20.0, 30.0, 40.0],
        center: None,
        extras: Vec::new(),
    });
    assert_eq!(tj["tilejson"], "3.0.0");
    assert_eq!(tj["name"], "layer");
    assert_eq!(tj["center"], json!([20.0, 30.0, 2]));
}

#[test]
fn media_type_all_variants_and_metadata_edge_cases() {
    assert_eq!(wmts_media_type("tiff"), "image/tiff; application=geotiff");
    assert_eq!(wmts_media_type("mvt"), "application/vnd.mapbox-vector-tile");
    assert_eq!(wmts_media_type("PBF"), "application/vnd.mapbox-vector-tile");
    assert_eq!(wmts_media_type("geojson"), "application/geo+json");
    assert_eq!(wmts_media_type("npy"), "application/x-binary");
    assert_eq!(wmts_media_type("f32"), "application/octet-stream");
    assert_eq!(wmts_media_type("bin"), "application/octet-stream");
    assert_eq!(wmts_media_type("raw"), "application/octet-stream");
    assert_eq!(wmts_media_type("unknown"), "image/png");

    // TileJSON omits "name" when None
    let tj_anon = build_tilejson_3(TileJsonSpec {
        name: None,
        version: "2.0.0",
        tiles: vec!["http://host/{z}/{x}/{y}.png".into()],
        minzoom: 0,
        maxzoom: 5,
        bounds: [-180.0, -85.0, 180.0, 85.0],
        center: Some([1.0, 2.0, 3.5]),
        extras: vec![("vector_layers", json!([{"id": "roads"}]))],
    });
    assert_eq!(tj_anon["center"], json!([1.0, 2.0, 3.5]));
    assert_eq!(tj_anon["vector_layers"], json!([{"id": "roads"}]));
    assert!(tj_anon.get("name").is_none());
    assert_eq!(tj_anon["scheme"], "xyz");

    // WMTS with use_epsg=false, style_title=Some, clamped tile_scale=0 -> 1, and inverted-axis TMS
    let laea_layer = WmtsLayerSpec {
        title: "Europe",
        identifier: "eu",
        style_id: "default",
        style_title: Some("Default <Style>"),
        bounds: [-10.0, 35.0, 30.0, 65.0],
        tms_id: "EuropeanETRS89_LAEAQuad",
        minzoom: 0,
        maxzoom: 1,
        media_type: wmts_media_type("png"),
        tile_template: "http://host/tiles/eu/{TileMatrix}/{TileCol}/{TileRow}.png".into(),
    };
    let xml = build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: "EU Service",
        capabilities_url: "http://host/wmts",
        tile_base_url: "http://host/tiles",
        tile_scale: 0, // clamped to 1
        use_epsg: false,
        layers: &[laea_layer],
    });
    assert!(xml.contains("<ows:Title>Default &lt;Style&gt;</ows:Title>"));
    assert!(xml.contains("<TileWidth>256</TileWidth>"));
    assert!(xml.contains("http://www.opengis.net/def/crs/EPSG/0/3035"));
    // Verify inverted-axis TopLeftCorner emits (origin_y, origin_x) instead of (origin_x, origin_y).
    let laea_m0 = TmsDef::by_id("EuropeanETRS89_LAEAQuad")
        .unwrap()
        .matrix(0)
        .unwrap();
    assert!(
        xml.contains(&format!(
            "<TopLeftCorner>{} {}</TopLeftCorner>",
            laea_m0.origin_y, laea_m0.origin_x
        )),
        "inverted-axis TMS must emit (origin_y, origin_x) in TopLeftCorner"
    );
}

#[test]
fn ogc_tileset_doc_omits_none_fields_and_preserves_empty_limits() {
    let minimal = build_ogc_tileset_doc(OgcTilesetSpec {
        title: "T".into(),
        crs: "http://example/crs",
        bounds: [-10.0, 20.0, 30.0, 40.0],
        bbox_crs: CRS84_URI,
        id: None,
        tile_matrix_set_id: None,
        tile_matrix_set_uri: None,
        access_constraints: None,
        limits: None,
        links: vec![],
    });
    for absent in [
        "id",
        "tileMatrixSetId",
        "tileMatrixSetURI",
        "accessConstraints",
        "tileMatrixSetLimits",
    ] {
        assert!(minimal.get(absent).is_none(), "unexpected {absent}");
    }

    let with_empty_limits = build_ogc_tileset_doc(OgcTilesetSpec {
        title: "T".into(),
        crs: "http://example/crs",
        bounds: [-10.0, 20.0, 30.0, 40.0],
        bbox_crs: CRS84_URI,
        id: Some("T"),
        tile_matrix_set_id: Some("T"),
        tile_matrix_set_uri: Some("http://example/tms/T".into()),
        access_constraints: Some("unclassified"),
        limits: Some(vec![]),
        links: vec![],
    });
    assert_eq!(with_empty_limits["tileMatrixSetLimits"], json!([]));
    assert_eq!(
        (
            &with_empty_limits["id"],
            &with_empty_limits["tileMatrixSetId"]
        ),
        (&json!("T"), &json!("T"))
    );
}
