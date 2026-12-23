use super::*;
use crate::http::query::parse_query;
use http_body_util::BodyExt;
use hyper::header::CONTENT_TYPE;

fn valid_getmap_130<'a>() -> GetMapParams<'a> {
    GetMapParams {
        is_wms_130: true,
        layers: Some(WMS_COG_LAYER),
        styles: Some(""),
        crs: Some("EPSG:4326"),
        bbox: Some("10,20,30,40"),
        width: Some("256"),
        height: Some("128"),
        format: Some("image/png"),
        transparent: None,
        bgcolor: None,
        webp_quality: None,
        jpeg_quality: 85,
        jxl_quality: None,
        quality_lossless: false,
    }
}

#[test]
fn parse_bgcolor_accepts_valid_hex_and_rejects_malformed() {
    assert_eq!(parse_bgcolor("0xFFFFFF"), Some([255, 255, 255]));
    assert_eq!(parse_bgcolor("0x000000"), Some([0, 0, 0]));
    assert_eq!(parse_bgcolor("0x1a2B3c"), Some([0x1a, 0x2b, 0x3c]));
    // WMS 1.3.0 §7.3.3.10 requires lowercase "0x" and 6 hex digits.
    for bad in [
        "0XFFFFFF",
        "FFFFFF",
        "#FFFFFF",
        "0xFFF",
        "0xFFFFFFF",
        "0xGGGGGG",
        " 0xFFFFFF",
        "",
    ] {
        assert_eq!(parse_bgcolor(bad), None, "expected {bad:?} to be rejected");
    }
}

#[test]
fn lay_on_background_blends_transparent_semi_transparent_and_skips_opaque() {
    // Empty slice is a no-op.
    let mut empty: Vec<u8> = Vec::new();
    lay_on_background(&mut empty, [10, 20, 30]);
    assert!(empty.is_empty());

    // Fully opaque buffer takes fast path without modification.
    let mut opaque = vec![10, 20, 30, 255, 40, 50, 60, 255];
    let orig = opaque.clone();
    lay_on_background(&mut opaque, [255, 255, 255]);
    assert_eq!(opaque, orig);

    // Mix of opaque, fully transparent, and semi-transparent pixels.
    let mut mixed = vec![
        100, 150, 200, 255, // stays unchanged
        50, 60, 70, 0, // replaced by bg
        255, 0, 100, 128, // alpha-blended over bg
    ];
    lay_on_background(&mut mixed, [10, 200, 20]);
    assert_eq!(&mixed[0..4], &[100, 150, 200, 255]);
    assert_eq!(&mixed[4..8], &[10, 200, 20, 255]);
    // (v * 128 + bg * 127 + 127) / 255
    let exp_r = ((255 * 128 + 10 * 127 + 127) / 255) as u8;
    let exp_g = ((200 * 127 + 127) / 255) as u8;
    let exp_b = ((100 * 128 + 20 * 127 + 127) / 255) as u8;
    assert_eq!(&mixed[8..12], &[exp_r, exp_g, exp_b, 255]);
}

#[test]
fn fault_text_and_wms_fault_report_versions() {
    assert_eq!(fault_text(&"invalid request: bad bbox"), "bad bbox");
    assert_eq!(fault_text(&"plain error"), "plain error");

    let WmsOutcome::ServiceException(xml130, ct130) =
        WmsFault::coded("InvalidCRS", "bad crs").report(WmsVersion::V1_3_0)
    else {
        panic!("expected ServiceException");
    };
    assert_eq!(ct130, "text/xml");
    assert!(xml130.contains("code=\"InvalidCRS\""));
    assert!(xml130.contains("bad crs"));

    let WmsOutcome::ServiceException(xml111, ct111) =
        WmsFault::uncoded("missing version").report(WmsVersion::V1_1_1)
    else {
        panic!("expected ServiceException");
    };
    assert_eq!(ct111, "application/vnd.ogc.se_xml");
    assert!(!xml111.contains("code="));
    assert!(xml111.contains("missing version"));
}

fn unwrap_ok<T>(res: Result<T, WmsFault>) -> T {
    match res {
        Ok(v) => v,
        Err(f) => panic!("unexpected WmsFault({:?}): {}", f.code, f.message),
    }
}

#[test]
fn feature_info_text_formats_integers_floats_nulls_and_missing_values() {
    let doc = serde_json::json!({ "values": [42.0, null, 3.5] });
    assert_eq!(feature_info_text(&doc, SampleType::Uint8), "42,nan,3.5");
    assert_eq!(feature_info_text(&doc, SampleType::Int16), "42,nan,3.5");
    assert_eq!(feature_info_text(&doc, SampleType::Float32), "42.0,nan,3.5");
    assert_eq!(feature_info_text(&doc, SampleType::Float64), "42.0,nan,3.5");

    assert_eq!(
        feature_info_text(&serde_json::json!({}), SampleType::Uint8),
        ""
    );
    assert_eq!(
        feature_info_text(
            &serde_json::json!({ "values": "not-array" }),
            SampleType::Float32
        ),
        ""
    );
}

#[test]
fn parse_getmap_request_handles_130_and_111_axis_order_and_crs84() {
    // WMS 1.3.0 + EPSG:4326 swaps (lat, lon) -> (lon, lat).
    let req130 = unwrap_ok(parse_getmap_request(&valid_getmap_130()));
    assert_eq!(req130.bbox, [20.0, 10.0, 40.0, 30.0]);
    assert!(!req130.is_crs84);
    assert_eq!(req130.dst_epsg, 4326);
    assert_eq!(req130.out_w, 256);
    assert_eq!(req130.out_h, 128);
    assert_eq!(req130.bgcolor, WMS_DEFAULT_BGCOLOR);
    assert_eq!(req130.transparent, None);

    // WMS 1.3.0 + CRS:84 keeps (lon, lat) order.
    let mut crs84 = valid_getmap_130();
    crs84.crs = Some("CRS:84");
    crs84.bbox = Some("-10,20,30,40");
    let req_crs84 = unwrap_ok(parse_getmap_request(&crs84));
    assert!(req_crs84.is_crs84);
    assert_eq!(req_crs84.bbox, [-10.0, 20.0, 30.0, 40.0]);

    // WMS 1.1.1 + EPSG:4326 keeps (lon, lat) order.
    let mut wms111 = valid_getmap_130();
    wms111.is_wms_130 = false;
    wms111.bbox = Some("-10,20,30,40");
    let req111 = unwrap_ok(parse_getmap_request(&wms111));
    assert_eq!(req111.bbox, [-10.0, 20.0, 30.0, 40.0]);

    // WMS 1.3.0 + EPSG:3857 (easting-first projected) does not swap.
    let mut merc = valid_getmap_130();
    merc.crs = Some("EPSG:3857");
    merc.bbox = Some("100,200,300,400");
    let req_merc = unwrap_ok(parse_getmap_request(&merc));
    assert_eq!(req_merc.bbox, [100.0, 200.0, 300.0, 400.0]);
    assert_eq!(req_merc.dst_epsg, 3857);
}

#[test]
fn parse_getmap_request_validates_errors_and_boundary_conditions() {
    // Unknown layer -> LayerNotDefined.
    let mut p = valid_getmap_130();
    p.layers = Some("nope");
    assert_eq!(
        parse_getmap_request(&p).err().unwrap().code,
        Some("LayerNotDefined")
    );

    // Missing STYLES -> uncoded; named style -> StyleNotDefined; whitespace-only commas -> ok.
    let mut p = valid_getmap_130();
    p.styles = None;
    assert_eq!(parse_getmap_request(&p).err().unwrap().code, None);
    p.styles = Some("fancy");
    assert_eq!(
        parse_getmap_request(&p).err().unwrap().code,
        Some("StyleNotDefined")
    );
    p.styles = Some(" , ");
    assert!(parse_getmap_request(&p).is_ok());

    // CRS / SRS missing and invalid codes differ between 1.3.0 and 1.1.1.
    let mut p = valid_getmap_130();
    p.crs = Some("   ");
    assert!(
        parse_getmap_request(&p)
            .err()
            .unwrap()
            .message
            .contains("CRS")
    );
    p.crs = Some("EPSG:999999");
    assert_eq!(
        parse_getmap_request(&p).err().unwrap().code,
        Some("InvalidCRS")
    );
    p.is_wms_130 = false;
    assert_eq!(
        parse_getmap_request(&p).err().unwrap().code,
        Some("InvalidSRS")
    );
    p.crs = None;
    assert!(
        parse_getmap_request(&p)
            .err()
            .unwrap()
            .message
            .contains("SRS")
    );

    // BBOX missing, malformed, degenerate, inverted.
    for bad_bbox in [
        None,
        Some("1,2,3"),
        Some("10,10,10,20"),
        Some("20,10,10,20"),
        Some("0,20,10,10"),
    ] {
        let mut p = valid_getmap_130();
        p.bbox = bad_bbox;
        assert!(
            parse_getmap_request(&p).is_err(),
            "expected bbox {bad_bbox:?} to fail"
        );
    }

    // WIDTH / HEIGHT bounds: 1 and 4096 valid; 0, 4097, non-numeric rejected.
    let mut p = valid_getmap_130();
    p.width = Some("1");
    p.height = Some("4096");
    assert!(parse_getmap_request(&p).is_ok());
    for bad_dim in [None, Some("0"), Some("4097"), Some("-5"), Some("abc")] {
        let mut p = valid_getmap_130();
        p.width = bad_dim;
        assert!(parse_getmap_request(&p).is_err());
    }

    // FORMAT missing -> uncoded; unsupported -> InvalidFormat.
    let mut p = valid_getmap_130();
    p.format = Some("  ");
    assert_eq!(parse_getmap_request(&p).err().unwrap().code, None);
    p.format = Some("image/bmp");
    assert_eq!(
        parse_getmap_request(&p).err().unwrap().code,
        Some("InvalidFormat")
    );

    // TRANSPARENT and BGCOLOR parsing.
    let mut p = valid_getmap_130();
    p.transparent = Some("TRUE");
    p.bgcolor = Some("0x112233");
    let ok = unwrap_ok(parse_getmap_request(&p));
    assert_eq!(ok.transparent, Some(true));
    assert_eq!(ok.bgcolor, [0x11, 0x22, 0x33]);

    p.transparent = Some("maybe");
    assert!(parse_getmap_request(&p).is_err());
    p.transparent = Some("FALSE");
    p.bgcolor = Some("0X112233");
    assert!(parse_getmap_request(&p).is_err());
}

#[test]
fn parse_feature_info_request_validates_130_and_111_params_and_bounds() {
    let supported_fmt = WMS_INFO_FORMATS[0];
    // Valid 1.3.0 at boundary corners (0, 0) and (width-1, height-1).
    let pt = unwrap_ok(parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some(WMS_COG_LAYER),
        info_format: Some(supported_fmt),
        column: ("I", Some("0")),
        row: ("J", Some("9")),
        width: 10,
        height: 10,
    }));
    assert_eq!((pt.column, pt.row, pt.info_format), (0, 9, supported_fmt));

    // Valid 1.1.1 with omitted INFO_FORMAT defaults to WMS_INFO_FORMATS[0].
    let pt111 = unwrap_ok(parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: false,
        query_layers: Some(WMS_COG_LAYER),
        info_format: None,
        column: ("X", Some("9")),
        row: ("Y", Some("0")),
        width: 10,
        height: 10,
    }));
    assert_eq!(
        (pt111.column, pt111.row, pt111.info_format),
        (9, 0, supported_fmt)
    );

    // Missing INFO_FORMAT is rejected in 1.3.0.
    let err = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some(WMS_COG_LAYER),
        info_format: None,
        column: ("I", Some("0")),
        row: ("J", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err.code, None);

    // Unsupported INFO_FORMAT -> InvalidFormat.
    let err = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some(WMS_COG_LAYER),
        info_format: Some("application/xml"),
        column: ("I", Some("0")),
        row: ("J", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err.code, Some("InvalidFormat"));

    // Out-of-bounds I/J: coded InvalidPoint in 1.3.0, uncoded in 1.1.1.
    let err130 = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some(WMS_COG_LAYER),
        info_format: Some(supported_fmt),
        column: ("I", Some("10")),
        row: ("J", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err130.code, Some("InvalidPoint"));

    let err111 = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: false,
        query_layers: Some(WMS_COG_LAYER),
        info_format: None,
        column: ("X", Some("10")),
        row: ("Y", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err111.code, None);

    // Unknown QUERY_LAYERS -> LayerNotDefined; empty QUERY_LAYERS -> uncoded.
    let err_layer = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some("missing"),
        info_format: Some(supported_fmt),
        column: ("I", Some("0")),
        row: ("J", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err_layer.code, Some("LayerNotDefined"));

    let err_empty = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some("   "),
        info_format: Some(supported_fmt),
        column: ("I", Some("0")),
        row: ("J", Some("0")),
        width: 10,
        height: 10,
    })
    .err()
    .unwrap();
    assert_eq!(err_empty.code, None);
}

#[tokio::test]
async fn handle_cog_wms_validation_errors_return_service_exceptions_without_opening_dataset() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // Missing REQUEST -> 400 text/xml (1.3.0 default).
    let pq = parse_query(Some("SERVICE=WMS"));
    let resp = handle_cog_wms(&engine, "http://localhost", "SERVICE=WMS", &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(std::str::from_utf8(&body).unwrap().contains("REQUEST"));

    // Unsupported REQUEST with SRS (and no CRS) -> 400 application/vnd.ogc.se_xml (1.1.1).
    let q = "REQUEST=GetLegendGraphic&SRS=EPSG:4326";
    let pq = parse_query(Some(q));
    let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/vnd.ogc.se_xml"
    );

    // GetCapabilities without SERVICE=WMS -> 400.
    let q = "REQUEST=GetCapabilities&VERSION=1.3.0";
    let pq = parse_query(Some(q));
    let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(std::str::from_utf8(&body).unwrap().contains("SERVICE=WMS"));

    // GetMap without VERSION uses 1.1.1 exception MIME type when SRS is supplied.
    let q = "REQUEST=GetMap&SRS=EPSG:4326";
    let pq = parse_query(Some(q));
    let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/vnd.ogc.se_xml"
    );
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(std::str::from_utf8(&body).unwrap().contains("VERSION"));

    // GetFeatureInfo with out-of-range I fails before opening any dataset with InvalidPoint.
    let q = "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=16&HEIGHT=16&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT=text/html&I=16&J=0";
    let pq = parse_query(Some(q));
    let resp = handle_cog_wms(&engine, "http://localhost", q, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("code=\"InvalidPoint\"")
    );
}

use crate::http::test_support::TempTestFile;

struct TempTif;
impl TempTif {
    fn create(
        epsg: u16,
        bounds: [f64; 4],
        bands: usize,
        sample_type: SampleType,
        values: &[f64],
        w: u32,
        h: u32,
    ) -> TempTestFile {
        TempTestFile::write_geotiff("wms", epsg, bounds, bands, sample_type, values, w, h)
    }
}

#[test]
fn parse_getmap_request_swaps_northing_first_projected_crs_and_accepts_crs84_variants() {
    // WMS 1.3.0 + EPSG:3035 (ETRS89-LAEA, northing-first) swaps (northing, easting) -> (easting, northing).
    assert!(wms_projected_crs_is_northing_first(3035));
    let mut laea130 = valid_getmap_130();
    laea130.crs = Some("EPSG:3035");
    laea130.bbox = Some("2000000,3000000,2500000,3500000");
    let req130 = unwrap_ok(parse_getmap_request(&laea130));
    assert_eq!(req130.bbox, [3000000.0, 2000000.0, 3500000.0, 2500000.0]);
    assert_eq!(req130.dst_epsg, 3035);

    // WMS 1.1.1 + EPSG:3035 keeps (easting, northing) order.
    let mut laea111 = laea130;
    laea111.is_wms_130 = false;
    let req111 = unwrap_ok(parse_getmap_request(&laea111));
    assert_eq!(req111.bbox, [2000000.0, 3000000.0, 2500000.0, 3500000.0]);

    // CRS84 URI/URN/short variants all set is_crs84 and preserve (lon, lat) in 1.3.0.
    for crs84_name in [
        "crs84",
        "OGC:CRS84",
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
    ] {
        let mut p = valid_getmap_130();
        p.crs = Some(crs84_name);
        p.bbox = Some("-5,10,5,20");
        let req = unwrap_ok(parse_getmap_request(&p));
        assert!(req.is_crs84, "expected is_crs84 for {crs84_name}");
        assert_eq!(req.bbox, [-5.0, 10.0, 5.0, 20.0]);
    }

    // Invalid HEIGHT values and 5-element BBOX are rejected.
    for bad_h in [None, Some("0"), Some("4097"), Some("abc")] {
        let mut p = valid_getmap_130();
        p.height = bad_h;
        assert!(
            parse_getmap_request(&p).is_err(),
            "expected height {bad_h:?} to fail"
        );
    }
    let mut p = valid_getmap_130();
    p.bbox = Some("1,2,3,4,5");
    assert!(parse_getmap_request(&p).is_err());
}

#[test]
fn parse_feature_info_request_rejects_missing_or_non_numeric_coords_and_none_layers() {
    let fmt = WMS_INFO_FORMATS[0];

    // QUERY_LAYERS = None -> uncoded fault.
    let err = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: None,
        info_format: Some(fmt),
        column: ("I", Some("0")),
        row: ("J", Some("0")),
        width: 8,
        height: 8,
    })
    .err()
    .unwrap();
    assert_eq!(err.code, None);
    assert!(err.message.contains("QUERY_LAYERS"));

    // Missing I or J -> uncoded fault naming the missing axis.
    let err_i = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: true,
        query_layers: Some(WMS_COG_LAYER),
        info_format: Some(fmt),
        column: ("I", None),
        row: ("J", Some("0")),
        width: 8,
        height: 8,
    })
    .err()
    .unwrap();
    assert_eq!(err_i.code, None);
    assert!(err_i.message.contains("requires I"));

    let err_j = parse_feature_info_request(&FeatureInfoParams {
        is_wms_130: false,
        query_layers: Some(WMS_COG_LAYER),
        info_format: None,
        column: ("X", Some("0")),
        row: ("Y", None),
        width: 8,
        height: 8,
    })
    .err()
    .unwrap();
    assert_eq!(err_j.code, None);
    assert!(err_j.message.contains("requires Y"));

    // Non-numeric and negative J -> InvalidPoint in 1.3.0, uncoded in 1.1.1.
    for bad in ["abc", "-1", "8"] {
        let err130 = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: true,
            query_layers: Some(WMS_COG_LAYER),
            info_format: Some(fmt),
            column: ("I", Some("0")),
            row: ("J", Some(bad)),
            width: 8,
            height: 8,
        })
        .err()
        .unwrap();
        assert_eq!(err130.code, Some("InvalidPoint"));

        let err111 = parse_feature_info_request(&FeatureInfoParams {
            is_wms_130: false,
            query_layers: Some(WMS_COG_LAYER),
            info_format: None,
            column: ("X", Some("0")),
            row: ("Y", Some(bad)),
            width: 8,
            height: 8,
        })
        .err()
        .unwrap();
        assert_eq!(err111.code, None);
    }
}

#[test]
fn feature_info_text_handles_float16_complex_and_large_integers() {
    let doc = serde_json::json!({ "values": [7.0, -2.5, 1.0e16] });
    assert_eq!(
        feature_info_text(&doc, SampleType::Float16),
        "7.0,-2.5,10000000000000000.0"
    );
    assert_eq!(
        feature_info_text(&doc, SampleType::CFloat32),
        "7.0,-2.5,10000000000000000.0"
    );
    assert_eq!(
        feature_info_text(&doc, SampleType::CFloat64),
        "7.0,-2.5,10000000000000000.0"
    );
    // For integer sample types, >= 9.0e15 falls back to float formatting.
    assert_eq!(
        feature_info_text(&doc, SampleType::Int32),
        "7,-2.5,10000000000000000.0"
    );
}

#[tokio::test]
async fn wms_native_crs_and_check_crs_is_offered_cover_geographic_and_projected() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // Geographic EPSG:4326 -> latitude_first = true.
    let tif_4326 = TempTif::create(
        4326,
        [-10.0, -5.0, 10.0, 5.0],
        1,
        SampleType::Uint8,
        &[10.0; 16],
        4,
        4,
    );
    let cog_4326 = open_query_urls(&engine, &[tif_4326.url()], None)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let native_4326 = wms_native_crs(&cog_4326).unwrap();
    assert_eq!(native_4326.epsg, 4326);
    assert!(native_4326.latitude_first);
    assert_eq!(native_4326.bounds, [-10.0, -5.0, 10.0, 5.0]);

    // Case-insensitive + whitespace-trimmed CRS matching.
    assert!(check_crs_is_offered(" epsg:4326 ", &cog_4326, WmsVersion::V1_3_0).is_ok());
    assert!(check_crs_is_offered("CRS:84", &cog_4326, WmsVersion::V1_3_0).is_ok());
    // CRS:84 is not offered in WMS 1.1.1 -> InvalidSRS.
    let err_crs84_111 = check_crs_is_offered("CRS:84", &cog_4326, WmsVersion::V1_1_1).unwrap_err();
    assert_eq!(err_crs84_111.code, Some("InvalidSRS"));
    // Unoffered UTM zone -> InvalidCRS in 1.3.0, InvalidSRS in 1.1.1.
    let err_utm_130 =
        check_crs_is_offered("EPSG:32610", &cog_4326, WmsVersion::V1_3_0).unwrap_err();
    assert_eq!(err_utm_130.code, Some("InvalidCRS"));
    let err_utm_111 =
        check_crs_is_offered("EPSG:32610", &cog_4326, WmsVersion::V1_1_1).unwrap_err();
    assert_eq!(err_utm_111.code, Some("InvalidSRS"));

    // Easting-first projected EPSG:32610 -> latitude_first = false, and EPSG:32610 is offered for it.
    let tif_utm = TempTif::create(
        32610,
        [500_000.0, 4_100_000.0, 504_000.0, 4_104_000.0],
        1,
        SampleType::Uint8,
        &[20.0; 16],
        4,
        4,
    );
    let cog_utm = open_query_urls(&engine, &[tif_utm.url()], None)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let native_utm = wms_native_crs(&cog_utm).unwrap();
    assert_eq!(native_utm.epsg, 32610);
    assert!(!native_utm.latitude_first);
    assert!(check_crs_is_offered("EPSG:32610", &cog_utm, WmsVersion::V1_3_0).is_ok());
    assert!(check_crs_is_offered("EPSG:32610", &cog_utm, WmsVersion::V1_1_1).is_ok());

    // Northing-first projected EPSG:3035 -> latitude_first = true.
    let tif_3035 = TempTif::create(
        3035,
        [3_000_000.0, 2_000_000.0, 3_004_000.0, 2_004_000.0],
        1,
        SampleType::Uint8,
        &[30.0; 16],
        4,
        4,
    );
    let cog_3035 = open_query_urls(&engine, &[tif_3035.url()], None)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let native_3035 = wms_native_crs(&cog_3035).unwrap();
    assert_eq!(native_3035.epsg, 3035);
    assert!(native_3035.latitude_first);
}

#[tokio::test]
async fn handle_cog_wms_getcapabilities_supports_130_111_wmtver_formats_and_etag() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create(
        4326,
        [-10.0, -5.0, 10.0, 5.0],
        1,
        SampleType::Uint8,
        &[42.0; 16],
        4,
        4,
    );
    let url = tif.url();

    // 1.3.0 default content type is text/xml.
    let q130 = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&url={url}");
    let pq = parse_query(Some(&q130));
    let resp = handle_cog_wms(&engine, "http://example.test", &q130, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");
    let xml = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(xml.contains("<WMS_Capabilities"));
    assert!(xml.contains("<Name>cog</Name>"));

    // Wildcard If-None-Match returns 304 Not Modified.
    let resp_304 = handle_cog_wms(&engine, "http://example.test", &q130, &pq, Some("*")).await;
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

    // 1.3.0 FORMAT=application/xml -> application/xml; unsupported FORMAT -> text/xml fallback.
    let q_app_xml = format!(
        "REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&FORMAT=application/xml&url={url}"
    );
    let pq = parse_query(Some(&q_app_xml));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_app_xml, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "application/xml");

    let q_fallback =
        format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&FORMAT=text/plain&url={url}");
    let pq = parse_query(Some(&q_fallback));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_fallback, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");

    // 1.1.1 returns application/vnd.ogc.wms_xml with WMT_MS_Capabilities.
    let q111 = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.1.1&url={url}");
    let pq = parse_query(Some(&q111));
    let resp = handle_cog_wms(&engine, "http://example.test", &q111, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/vnd.ogc.wms_xml"
    );
    let xml111 = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(xml111.contains("<WMT_MS_Capabilities"));

    // WMS 1.0.0 deprecated form REQUEST=capabilities + WMTVER=1.1.1 without SERVICE=WMS.
    let q100 = format!("REQUEST=capabilities&WMTVER=1.1.1&url={url}");
    let pq = parse_query(Some(&q100));
    let resp = handle_cog_wms(&engine, "http://example.test", &q100, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/vnd.ogc.wms_xml"
    );

    // VERSION takes precedence over WMTVER when both are supplied.
    let q_both =
        format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=1.3.0&WMTVER=1.1.1&url={url}");
    let pq = parse_query(Some(&q_both));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_both, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "text/xml");

    // Invalid VERSION returns 400 ServiceException.
    let q_bad_ver = format!("REQUEST=GetCapabilities&SERVICE=WMS&VERSION=bad&url={url}");
    let pq = parse_query(Some(&q_bad_ver));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_bad_ver, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn handle_cog_wms_getmap_renders_png_geotiff_opaque_transparent_and_blank_oob() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create(
        4326,
        [0.0, 0.0, 10.0, 10.0],
        1,
        SampleType::Uint8,
        &[120.0; 16],
        4,
        4,
    );
    let url = tif.url();

    // 1.3.0 opaque PNG with custom BGCOLOR and geo headers.
    let q_png = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&BGCOLOR=0x112233&url={url}"
    );
    let pq = parse_query(Some(&q_png));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_png, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(resp.headers().get("content-bbox").unwrap(), "0,0,10,10");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 1.3.0 transparent PNG.
    let q_trans = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&TRANSPARENT=TRUE&url={url}"
    );
    let pq = parse_query(Some(&q_trans));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_trans, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");

    // 1.3.0 GeoTIFF returns exact MIME type "image/tiff" (WMS 1.3.0 §6.10).
    let q_tiff = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/tiff&url={url}"
    );
    let pq = parse_query(Some(&q_tiff));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_tiff, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/tiff");
    let tiff_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(tiff_bytes.starts_with(b"II*\0") || tiff_bytes.starts_with(b"MM\0*"));

    // WMS 1.1.1 deprecated REQUEST=map with SRS=EPSG:4326.
    let q_111 = format!(
        "REQUEST=map&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
    );
    let pq = parse_query(Some(&q_111));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_111, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");

    // Out-of-bounds BBOX returns a 200 blank PNG and a 200 blank GeoTIFF.
    let q_oob_png = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
    );
    let pq = parse_query(Some(&q_oob_png));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_png, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
    let oob_png = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(oob_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let q_oob_tiff = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=4&HEIGHT=4&FORMAT=image/tiff&url={url}"
    );
    let pq = parse_query(Some(&q_oob_tiff));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_tiff, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/tiff");

    // Unoffered CRS returns 400 with InvalidCRS (1.3.0) or InvalidSRS (1.1.1).
    let q_unoffered = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=EPSG:32610&BBOX=500000,4100000,504000,4104000&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
    );
    let pq = parse_query(Some(&q_unoffered));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_unoffered, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("code=\"InvalidCRS\"")
    );

    // Invalid VERSION on GetMap returns 400 ServiceException.
    let q_bad_ver = format!(
        "REQUEST=GetMap&VERSION=nope&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=8&HEIGHT=8&FORMAT=image/png&url={url}"
    );
    let pq = parse_query(Some(&q_bad_ver));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_bad_ver, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn handle_cog_wms_getfeatureinfo_returns_pixel_values_expressions_and_oob_nans() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create(
        4326,
        [0.0, 0.0, 10.0, 10.0],
        1,
        SampleType::Uint8,
        &[42.0; 16],
        4,
        4,
    );
    let url = tif.url();
    let info_fmt = WMS_INFO_FORMATS[0];

    // 1.3.0 GetFeatureInfo inside dataset bounds returns exact pixel value.
    let q130 = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&url={url}"
    );
    let pq = parse_query(Some(&q130));
    let resp = handle_cog_wms(&engine, "http://example.test", &q130, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), info_fmt);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(body, "42");

    // 1.1.1 GetFeatureInfo with omitted INFO_FORMAT defaults to WMS_INFO_FORMATS[0].
    let q111 = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&X=1&Y=1&url={url}"
    );
    let pq = parse_query(Some(&q111));
    let resp = handle_cog_wms(&engine, "http://example.test", &q111, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), info_fmt);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(body, "42");

    // Expression with two bands formats as Float64.
    let q_expr = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=0,0,10,10&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&expression=b1;b1*2&url={url}"
    );
    let pq = parse_query(Some(&q_expr));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_expr, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(body, "42.0,84.0");

    // Outside dataset bounds returns "nan" for 1-band and "nan,nan" for 2-part expression.
    let q_oob = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=50,50,60,60&WIDTH=4&HEIGHT=4&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT={info_fmt}&I=1&J=1&url={url}"
    );
    let pq = parse_query(Some(&q_oob));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_oob, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(body, "nan");

    let q_oob_expr = format!("{q_oob}&expression=b1;b1*2");
    let pq = parse_query(Some(&q_oob_expr));
    let resp = handle_cog_wms(&engine, "http://example.test", &q_oob_expr, &pq, None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(body, "nan,nan");
}

#[tokio::test]
async fn wms_sweref99_tm_native_axis_order() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let tif = TempTif::create(
        3006,
        [500000.0, 6600000.0, 500040.0, 6600040.0],
        1,
        SampleType::Uint8,
        &[42.0; 16],
        4,
        4,
    );
    let url = tif.url();
    let request = async |query: String| {
        let pq = parse_query(Some(&query));
        let resp = handle_cog_wms(&engine, "http://example.test", &query, &pq, None).await;
        assert_eq!(resp.status(), StatusCode::OK, "{query}");
        resp.into_body().collect().await.unwrap().to_bytes()
    };
    for (version, key, pixel, [a, b, c, d]) in [
        (
            "1.3.0",
            "CRS",
            "I=1&J=1",
            [6600000, 500000, 6600040, 500040],
        ),
        (
            "1.1.1",
            "SRS",
            "X=1&Y=1",
            [500000, 6600000, 500040, 6600040],
        ),
    ] {
        let common = format!("SERVICE=WMS&VERSION={version}&url={url}");
        let xml = request(format!("{common}&REQUEST=GetCapabilities")).await;
        let bbox = format!(
            r#"<BoundingBox {key}="EPSG:3006" minx="{a}" miny="{b}" maxx="{c}" maxy="{d}"/>"#
        );
        assert!(std::str::from_utf8(&xml).unwrap().contains(&bbox), "{bbox}");

        let map = format!(
            "{common}&LAYERS=cog&STYLES=&{key}=EPSG:3006&BBOX={a},{b},{c},{d}&WIDTH=4&HEIGHT=4&FORMAT=image/png&TRANSPARENT=TRUE"
        );
        let png = request(format!("{map}&REQUEST=GetMap")).await;
        let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        assert_eq!((w, h), (4, 4));
        assert_eq!(rgba, [42, 42, 42, 255].repeat(16));

        let info = request(format!(
            "{map}&REQUEST=GetFeatureInfo&QUERY_LAYERS=cog&INFO_FORMAT={}&{pixel}",
            WMS_INFO_FORMATS[0]
        ))
        .await;
        assert_eq!(info, "42");
    }
}

#[tokio::test]
async fn route_wms_keeps_partial_headers_and_blanks_only_out_of_coverage() {
    use crate::http::test_support::send_req;
    use hyper::Method;

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let bounds = [-10.0, -10.0, 10.0, 10.0];
    let tif = TempTif::create(4326, bounds, 1, SampleType::Uint8, &[120.0; 16], 4, 4);
    let missing = TempTestFile::reserve("wms_missing", "tif").path_str();
    let mosaic = serde_json::json!({
        "mosaicjson": "0.0.2", "version": "1.0.0", "minzoom": 0, "maxzoom": 4,
        "quadkey_zoom": 0, "bounds": bounds,
        "tiles": { "": [&missing, tif.path_str()] }
    });
    let mut clean = mosaic.clone();
    clean["tiles"][""] = serde_json::json!([tif.path_str()]);
    let clean_file = TempTestFile::write_json("wms_clean", &clean);
    let item = TempTestFile::write_json(
        "wms_item",
        &serde_json::json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "i", "bbox": bounds,
            "geometry": null, "properties": {}, "links": [],
            "assets": { "data": {
                "href": tif.path_str(), "type": "image/tiff; application=geotiff",
                "roles": ["data"]
            } }
        }),
    );
    for (name, doc) in [("holes", &mosaic), ("clean", &clean)] {
        let catalog =
            cogzilla_catalog::catalog::MosaicJsonCatalog::from_json_str(&doc.to_string()).unwrap();
        engine.register_catalog(name, Arc::new(catalog));
    }
    let get = |base: &str, extra: &str| {
        let uri = format!(
            "{base}SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=CRS:84&WIDTH=8&HEIGHT=8&FORMAT=image/png&{extra}"
        );
        let engine = Arc::clone(&engine);
        async move { send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await }
    };

    // #3470: an opaque map with a hole says so, as the transparent one does.
    let hit = "LAYERS=holes&BBOX=-10,-10,10,10";
    let (_, clear, _) = get("/mosaic/holes/wms?", &format!("{hit}&TRANSPARENT=TRUE")).await;
    let (st, opaque, _) = get("/mosaic/holes/wms?", hit).await;
    assert_eq!(st, StatusCode::OK);
    for name in [
        "cache-control",
        "x-failed-assets",
        "x-assets",
        "content-bbox",
        "content-crs",
    ] {
        assert!(clear.contains_key(name), "{name}");
        assert_eq!(opaque.get(name), clear.get(name), "{name}");
    }
    assert_eq!(opaque["cache-control"], "no-store");
    assert!(
        opaque["x-failed-assets"]
            .to_str()
            .unwrap()
            .contains(&missing)
    );
    assert!(!opaque.contains_key("etag"));

    // #3470: a missing catalog is missing, whatever it is called.
    let (st, _, _) = get(
        "/mosaic/outside-2024/wms?",
        "LAYERS=outside-2024&BBOX=0,0,1,1",
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // A box off an existing layer is still a blank map.
    for (base, layer) in [
        ("/mosaic/clean/wms?".to_string(), "clean"),
        (
            format!("/mosaicjson/wms?url={}&", clean_file.url()),
            "mosaicjson",
        ),
        (format!("/stac/wms?url={}&assets=data&", item.url()), "stac"),
        (format!("/cog/wms?url={}&", tif.url()), "cog"),
    ] {
        let (st, _, body) = get(&base, &format!("LAYERS={layer}&BBOX=50,50,60,60")).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{base}: {}",
            String::from_utf8_lossy(&body)
        );
        let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
        assert_eq!(rgba, [255; 4].repeat(64), "{base}");
    }

    // So is a box where the mosaic index selects no scene at all.
    let mut sparse = clean.clone();
    sparse["quadkey_zoom"] = 2.into();
    sparse["tiles"] = serde_json::json!({ "12": [tif.path_str()] });
    let sparse = TempTestFile::write_json("wms_sparse", &sparse);
    let base = format!("/mosaicjson/wms?url={}&", sparse.url());
    let (st, _, _) = get(&base, "LAYERS=mosaicjson&BBOX=-100,-50,-90,-40").await;
    assert_eq!(st, StatusCode::OK);
}
