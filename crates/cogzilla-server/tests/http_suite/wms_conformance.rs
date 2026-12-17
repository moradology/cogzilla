//! `GET /cog/wms` against the text of OGC 06-042 (WMS 1.3.0) and OGC 01-068r3 (WMS 1.1.1).
//! Each test quotes the sentence it holds the server to.

use crate::common;
use std::sync::Arc;

use cogzilla_server::TileEngine;
use common::{GeoTiffBuilder, TempDir, TestResp, decode_png_rgba, get, get_hdrs, test_engine};
use hyper::StatusCode;
use zune_jpeg::zune_core::bytestream::ZCursor;

/// A 512 x 512, 30 m, three-band float32 COG in EPSG:32610 with its corner at
/// (500000, 4211440): longitudes -123 to about -122.82, latitudes about 37.91 to 38.05.
fn fixture() -> (TempDir, String) {
    let temp = TempDir::new("wms_conformance");
    let path = temp.join("utm10n.tif");
    let mut tile = Vec::with_capacity(256 * 256 * 3 * 4);
    for y in 0..256u32 {
        for x in 0..256u32 {
            for value in [0.1 + x as f32 / 512.0, 0.1 + y as f32 / 512.0, 0.5] {
                tile.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    GeoTiffBuilder::new(512, 512)
        .bands(3)
        .bps(32)
        .sample_format(3)
        .photometric(2)
        .tiled(256, 256)
        .geo_projected(32610, 500_000.0, 4_211_440.0, 30.0)
        .nodata("NaN")
        .repeated_tile(tile, 4)
        .write(&path);
    (temp, path.to_string_lossy().into_owned())
}

/// A box inside the fixture, longitude first and latitude first.
const LON_LAT: &str = "-122.98,37.93,-122.86,38.03";
const LAT_LON: &str = "37.93,-122.98,38.03,-122.86";

async fn wms(engine: &Arc<TileEngine>, url: &str, query: &str) -> TestResp {
    get(
        engine,
        &format!("/cog/wms?url={url}&bidx=1&rescale=0,1&{query}"),
    )
    .await
}

fn text(response: &TestResp) -> String {
    String::from_utf8_lossy(&response.body).into_owned()
}

/// The value of `name="..."` in the first start tag `<element ...>` of `xml`.
fn attribute(xml: &str, element: &str, name: &str) -> Option<String> {
    let tag = xml
        .split(&format!("<{element}"))
        .skip(1)
        .find(|rest| rest.starts_with([' ', '>', '\n']))?;
    let tag = &tag[..tag.find('>')?];
    let start = tag.find(&format!("{name}=\""))? + name.len() + 2;
    Some(tag[start..start + tag[start..].find('"')?].to_string())
}

/// Checks that `response` is a service exception report of `version` with `code`, sent with
/// the MIME type that version prescribes, and returns its message.
#[track_caller]
fn assert_exception(response: &TestResp, version: &str, code: Option<&str>) -> String {
    let xml = text(response);
    assert_eq!(response.status, StatusCode::BAD_REQUEST, "{xml}");
    assert_eq!(
        attribute(&xml, "ServiceExceptionReport", "version").as_deref(),
        Some(version),
        "{xml}"
    );
    assert_eq!(
        attribute(&xml, "ServiceException", "code").as_deref(),
        code,
        "{xml}"
    );
    let message = xml
        .split("<ServiceException")
        .nth(2)
        .and_then(|rest| rest.split_once('>'))
        .expect("message")
        .1;
    message[..message.find("</ServiceException>").expect("closed")].to_string()
}

fn is_png(response: &TestResp) -> bool {
    response.status == StatusCode::OK && response.body.starts_with(b"\x89PNG\r\n\x1a\n")
}

// WMS 1.3.0 §6.2.4: "The VERSION parameter is mandatory in requests other than
// GetCapabilities." Table 8 lists VERSION=1.3.0 as M; WMS 1.1.1 Table 8 lists
// VERSION=version as R. §6.11: "Upon receiving a request that is invalid according to this
// International Standard, the server shall issue a service exception report."
// WMS 1.1.1 §7.2.3.1: "In WMS version 1.0.0, the name of this parameter was \"WMTVER\" ...
// a post-1.0.0 server should accept either form without issuing a Service Exception."
#[tokio::test]
async fn getmap_without_version_is_a_service_exception() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let map = "REQUEST=GetMap&LAYERS=cog&STYLES=&WIDTH=64&HEIGHT=48&FORMAT=image/png";

    let missing = wms(&engine, &url, &format!("{map}&CRS=CRS:84&BBOX={LON_LAT}")).await;
    assert!(assert_exception(&missing, "1.3.0", None).contains("VERSION"));
    let missing_111 = wms(
        &engine,
        &url,
        &format!("{map}&SRS=EPSG:4326&BBOX={LON_LAT}"),
    )
    .await;
    assert!(assert_exception(&missing_111, "1.1.1", None).contains("VERSION"));
    let empty = wms(
        &engine,
        &url,
        &format!("{map}&VERSION=&CRS=CRS:84&BBOX={LON_LAT}"),
    )
    .await;
    assert!(assert_exception(&empty, "1.3.0", None).contains("VERSION"));
    let not_a_version = wms(
        &engine,
        &url,
        &format!("{map}&VERSION=latest&CRS=CRS:84&BBOX={LON_LAT}"),
    )
    .await;
    assert!(assert_exception(&not_a_version, "1.3.0", None).contains("latest"));

    // With it, in either spelling, the same requests are maps, and the same map.
    let v130 = wms(
        &engine,
        &url,
        &format!("{map}&VERSION=1.3.0&CRS=CRS:84&BBOX={LON_LAT}"),
    )
    .await;
    assert!(is_png(&v130), "{}", text(&v130));
    let v111 = wms(
        &engine,
        &url,
        &format!("{map}&VERSION=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}"),
    )
    .await;
    assert!(is_png(&v111), "{}", text(&v111));
    let wmtver = wms(
        &engine,
        &url,
        &format!("{map}&WMTVER=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}"),
    )
    .await;
    assert!(is_png(&wmtver), "{}", text(&wmtver));
    let lat_first = wms(
        &engine,
        &url,
        &format!("{map}&VERSION=1.3.0&CRS=EPSG:4326&BBOX={LAT_LON}"),
    )
    .await;
    assert!(is_png(&lat_first), "{}", text(&lat_first));
    assert_eq!(v130.body, v111.body);
    assert_eq!(v130.body, wmtver.body);
    assert_eq!(v130.body, lat_first.body);
}

// WMS 1.3.0 §7.2.3.1: "Every server shall support the default text/xml format defined in
// Annex A. Support for other formats is optional. ... If the request specifies a format not
// supported by the server, the server shall respond with the default text/xml format."
// §6.10: "the Content-type header of the response shall be exactly the MIME type given in
// the valid request." WMS 1.1.1 has no FORMAT on GetCapabilities (Table 4) and one MIME
// type for the document (§6.5.3 Table 3, §6.6).
#[tokio::test]
async fn getcapabilities_content_type_follows_format() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    for (query, content_type) in [
        ("VERSION=1.3.0", "text/xml"),
        ("", "text/xml"),
        ("VERSION=1.3.0&FORMAT=text/xml", "text/xml"),
        ("VERSION=1.3.0&FORMAT=application/xml", "application/xml"),
        ("VERSION=1.3.0&format=application/xml", "application/xml"),
        ("VERSION=1.3.0&FORMAT=text/html", "text/xml"),
        ("VERSION=1.3.0&FORMAT=image/png", "text/xml"),
        ("VERSION=1.1.1", "application/vnd.ogc.wms_xml"),
        (
            "VERSION=1.1.1&FORMAT=text/xml",
            "application/vnd.ogc.wms_xml",
        ),
    ] {
        let response = wms(
            &engine,
            &url,
            &format!("SERVICE=WMS&REQUEST=GetCapabilities&{query}"),
        )
        .await;
        assert_eq!(
            response.status,
            StatusCode::OK,
            "{query}: {}",
            text(&response)
        );
        assert_eq!(response.content_type(), Some(content_type), "{query}");
    }
    // Every format the 1.3.0 document lists for GetCapabilities is one of those served.
    let document = text(
        &wms(
            &engine,
            &url,
            "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0",
        )
        .await,
    );
    let listed = document
        .split("<GetCapabilities>")
        .nth(1)
        .unwrap()
        .split("</GetCapabilities>")
        .next()
        .unwrap();
    let formats: Vec<&str> = listed
        .split("<Format>")
        .skip(1)
        .map(|rest| &rest[..rest.find('<').unwrap()])
        .collect();
    assert_eq!(formats, ["text/xml", "application/xml"]);
}

// WMS 1.3.0 §7.2.4.1: "The XML document shall contain a root element named
// WMS_Capabilities in the \"http://www.opengis.net/wms\" namespace. This element shall
// contain an XML Schema instance schemaLocation attribute that binds the
// \"http://www.opengis.net/wms\" namespace to the schema in E.1." Annex E.1: "The schema
// may also be found on-line at <http://schemas.opengis.net/wms/1.3.0/>."
#[tokio::test]
async fn capabilities_1_3_0_root_binds_its_namespace_to_the_schema() {
    let (_temp, url) = fixture();
    let document = text(
        &wms(
            &test_engine(),
            &url,
            "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0",
        )
        .await,
    );
    assert!(
        document.contains("<WMS_Capabilities version=\"1.3.0\"")
            && !document.contains("REQUEST=GetCapabilities"),
        "{document}"
    );
    let root = |name: &str| attribute(&document, "WMS_Capabilities", name);
    assert_eq!(root("version").as_deref(), Some("1.3.0"));
    assert_eq!(root("xmlns").as_deref(), Some("http://www.opengis.net/wms"));
    assert_eq!(
        root("xmlns:xsi").as_deref(),
        Some("http://www.w3.org/2001/XMLSchema-instance")
    );
    assert_eq!(
        root("xsi:schemaLocation").as_deref(),
        Some(
            "http://www.opengis.net/wms http://schemas.opengis.net/wms/1.3.0/capabilities_1_3_0.xsd"
        )
    );
}

// The same box is the same map however it is spelled: EPSG:4326 in 1.3.0 reads its BBOX
// latitude first, CRS:84 (1.3.0) and EPSG:4326 as SRS (1.1.1) read it longitude first.
#[tokio::test]
async fn the_same_box_in_every_axis_order_and_spelling_is_the_same_map() {
    let (temp, utm_url) = fixture();
    // A geographic 3-band u8 source takes the no-warp path; no bidx or rescale.
    let rgb: Vec<u8> = (0..128 * 128u32)
        .flat_map(|i| {
            [
                (i % 128 * 2) as u8,
                (i / 128 * 2) as u8,
                (i % 128 + i / 128) as u8,
            ]
        })
        .collect();
    let rgb_path = temp.join("rgb4326.tif");
    GeoTiffBuilder::new(128, 128)
        .bands(3)
        .photometric(2)
        .geo_4326_bbox([-122.9, 37.5, -122.4, 37.9])
        .pixels_u8(&rgb)
        .write(&rgb_path);
    let engine = test_engine();
    for (url, extra, lon_lat, lat_lon) in [
        (utm_url, "&bidx=1&rescale=0,1", LON_LAT, LAT_LON),
        (
            rgb_path.to_string_lossy().into_owned(),
            "",
            "-122.8,37.6,-122.5,37.8",
            "37.6,-122.8,37.8,-122.5",
        ),
    ] {
        let map = async |query: String| {
            let uri = format!(
                "/cog/wms?url={url}{extra}&SERVICE=WMS&REQUEST=GetMap&LAYERS=cog&STYLES=&WIDTH=64&HEIGHT=64&FORMAT=image/png&{query}"
            );
            get(&engine, &uri).await
        };
        let lat_lon = map(format!("VERSION=1.3.0&CRS=EPSG:4326&BBOX={lat_lon}")).await;
        let crs84 = map(format!("VERSION=1.3.0&CRS=CRS:84&BBOX={lon_lat}")).await;
        let v111 = map(format!("VERSION=1.1.1&SRS=EPSG:4326&BBOX={lon_lat}")).await;
        for response in [&lat_lon, &crs84, &v111] {
            assert!(is_png(response), "{url}: {}", text(response));
        }
        assert_eq!(lat_lon.body, crs84.body, "{url}");
        assert_eq!(v111.body, crs84.body, "{url}");
    }
}

// WMS 1.1.1 §7.1.4: the response "shall be valid according to the XML Document Type
// Definition (DTD) in Annex A.1 of this document", and "A server's Capabilities XML may
// reference an exact copy of the DTD in Annex A.1 instead of the master copy at the URL
// stated in the Annex. The DTD copy shall be located at a fully-qualified and accessible
// URL to permit XML validating software to retrieve it." XML 1.0 §2.8: "An XML document is
// valid if it has an associated document type declaration and if the document complies with
// the constraints expressed in it." The master copy's host no longer answers; the copy
// referenced is the one OGC serves.
#[tokio::test]
async fn capabilities_1_1_1_declares_its_document_type() {
    let (_temp, url) = fixture();
    let document = text(
        &wms(
            &test_engine(),
            &url,
            "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.1.1",
        )
        .await,
    );
    let mut lines = document.lines();
    assert_eq!(
        lines.next(),
        Some(r#"<?xml version="1.0" encoding="UTF-8"?>"#)
    );
    assert_eq!(
        lines.next(),
        Some(
            r#"<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://schemas.opengis.net/wms/1.1.1/capabilities_1_1_1.dtd">"#
        )
    );
    assert_eq!(
        lines.next(),
        Some(r#"<WMT_MS_Capabilities version="1.1.1">"#)
    );
    // The 1.3.0 document is described by a schema and has no document type declaration.
    let v130 = text(
        &wms(
            &test_engine(),
            &url,
            "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0",
        )
        .await,
    );
    assert!(!v130.contains("<!DOCTYPE"));
}

// WMS 1.3.0 §6.11: "Upon receiving a request that is invalid according to this International
// Standard, the server shall issue a service exception report." Annex E.2: "the MIME type of
// the returned XML shall be \"text/xml\"". §7.3.3.5: "If a request contains a CRS not offered
// by a particular server, the server shall throw a service exception (code = \"InvalidCRS\")."
// §7.3.3.7: "If the request specifies a format not supported by the server, the server shall
// issue a service exception (code = \"InvalidFormat\")."
// WMS 1.1.1 §6.7: "Service Exception Reports shall be valid according to the Service Exception
// DTD in Annex A.3 ... Errors shall be reported using Service Exception XML, whose MIME type is
// \"application/vnd.ogc.se_xml\"". Its codes (Annex A.3) include InvalidSRS and InvalidFormat.
#[tokio::test]
async fn invalid_requests_are_service_exception_reports() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let map_130 = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png"
    );
    let map_111 = format!(
        "REQUEST=GetMap&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png"
    );
    assert!(is_png(&wms(&engine, &url, &map_130).await));
    assert!(is_png(&wms(&engine, &url, &map_111).await));

    // (label, query, version of the report, code)
    let without = |query: &str, name: &str| {
        query
            .split('&')
            .filter(|pair| !pair.starts_with(&format!("{name}=")))
            .collect::<Vec<_>>()
            .join("&")
    };
    let with =
        |query: &str, name: &str, value: &str| format!("{}&{name}={value}", without(query, name));
    let cases: Vec<(&str, String, &str, Option<&str>)> = vec![
        ("no REQUEST", "SERVICE=WMS".into(), "1.3.0", None),
        (
            "no REQUEST, 1.1.1",
            "SERVICE=WMS&VERSION=1.1.1".into(),
            "1.1.1",
            None,
        ),
        (
            "unknown REQUEST",
            "SERVICE=WMS&VERSION=1.3.0&REQUEST=Frobnicate".into(),
            "1.3.0",
            None,
        ),
        (
            "unknown REQUEST, 1.1.1",
            "SERVICE=WMS&VERSION=1.1.1&REQUEST=Frobnicate".into(),
            "1.1.1",
            None,
        ),
        (
            "GetCapabilities VERSION",
            "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=abc".into(),
            "1.3.0",
            None,
        ),
        (
            "CRS",
            with(&map_130, "CRS", "EPSG:99999"),
            "1.3.0",
            Some("InvalidCRS"),
        ),
        (
            "SRS",
            with(&map_111, "SRS", "EPSG:99999"),
            "1.1.1",
            Some("InvalidSRS"),
        ),
        (
            "FORMAT",
            with(&map_130, "FORMAT", "image/gif"),
            "1.3.0",
            Some("InvalidFormat"),
        ),
        (
            "FORMAT, 1.1.1",
            with(&map_111, "FORMAT", "image/gif"),
            "1.1.1",
            Some("InvalidFormat"),
        ),
        ("no BBOX", without(&map_130, "BBOX"), "1.3.0", None),
        ("no BBOX, 1.1.1", without(&map_111, "BBOX"), "1.1.1", None),
        (
            "BBOX of three",
            with(&map_130, "BBOX", "-122.98,37.93,-122.86"),
            "1.3.0",
            None,
        ),
        (
            "BBOX not numbers",
            with(&map_130, "BBOX", "a,b,c,d"),
            "1.3.0",
            None,
        ),
        ("no WIDTH", without(&map_130, "WIDTH"), "1.3.0", None),
        ("no HEIGHT", without(&map_111, "HEIGHT"), "1.1.1", None),
        ("WIDTH=0", with(&map_130, "WIDTH", "0"), "1.3.0", None),
        (
            "WIDTH over the limit",
            with(&map_130, "WIDTH", "5000"),
            "1.3.0",
            None,
        ),
        (
            "HEIGHT not a number",
            with(&map_130, "HEIGHT", "tall"),
            "1.3.0",
            None,
        ),
        (
            "TRANSPARENT",
            with(&map_130, "TRANSPARENT", "maybe"),
            "1.3.0",
            None,
        ),
        (
            "TRANSPARENT, 1.1.1",
            with(&map_111, "TRANSPARENT", "maybe"),
            "1.1.1",
            None,
        ),
        (
            "LAYERS",
            with(&map_130, "LAYERS", "nope"),
            "1.3.0",
            Some("LayerNotDefined"),
        ),
        (
            "LAYERS, 1.1.1",
            with(&map_111, "LAYERS", "nope"),
            "1.1.1",
            Some("LayerNotDefined"),
        ),
    ];
    for (label, query, version, code) in cases {
        let response = wms(&engine, &url, &query).await;
        let xml = text(&response);
        assert!(xml.starts_with("<?xml"), "{label}: {xml}");
        let message = assert_exception(&response, version, code);
        assert!(!message.trim().is_empty(), "{label}: {xml}");
        let content_type = response.content_type();
        if version == "1.3.0" {
            assert_eq!(content_type, Some("text/xml"), "{label}");
            assert_eq!(
                attribute(&xml, "ServiceExceptionReport", "xmlns").as_deref(),
                Some("http://www.opengis.net/ogc"),
                "{label}"
            );
            assert_eq!(
                attribute(&xml, "ServiceExceptionReport", "xsi:schemaLocation").as_deref(),
                Some(
                    "http://www.opengis.net/ogc http://schemas.opengis.net/wms/1.3.0/exceptions_1_3_0.xsd"
                ),
                "{label}"
            );
        } else {
            assert_eq!(content_type, Some("application/vnd.ogc.se_xml"), "{label}");
            assert!(
                xml.contains(r#"<!DOCTYPE ServiceExceptionReport SYSTEM "http://schemas.opengis.net/wms/1.1.1/exception_1_1_1.dtd">"#),
                "{label}: {xml}"
            );
        }
    }
}

// WMS 1.3.0 Table 8 marks LAYERS, STYLES, CRS, BBOX, WIDTH, HEIGHT and FORMAT "M"; WMS 1.1.1
// Table 8 marks LAYERS, STYLES, SRS, BBOX, WIDTH, HEIGHT and FORMAT "R". Table 3 (1.3.0) and
// Table 4 (1.1.1) do the same for SERVICE=WMS in GetCapabilities.
// §7.3.3.4: "A server shall throw a service exception (code = StyleNotDefined) if an
// unadvertised Style is requested. A client may request the default Style using a null value
// (as in \"STYLES=\")."
// §7.3.3.7: "The mandatory FORMAT parameter states the desired format of the map. ... There is
// no default format."
// §7.3.3.6: "If a request contains an invalid BBOX (e.g. one whose minimum X is greater than
// or equal to the maximum X, or whose minimum Y is greater than or equal to the maximum Y) the
// server shall throw a service exception."
#[tokio::test]
async fn mandatory_parameters_are_mandatory() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let map_130 = format!(
        "REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png"
    );
    let map_111 = format!(
        "REQUEST=GetMap&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png"
    );
    assert!(is_png(&wms(&engine, &url, &map_130).await));
    assert!(is_png(&wms(&engine, &url, &map_111).await));

    let without = |query: &str, name: &str| {
        query
            .split('&')
            .filter(|pair| !pair.starts_with(&format!("{name}=")))
            .collect::<Vec<_>>()
            .join("&")
    };
    let with =
        |query: &str, name: &str, value: &str| format!("{}&{name}={value}", without(query, name));
    // (query, version of the report, code, a word the message has)
    let cases: Vec<(String, &str, Option<&str>, &str)> = vec![
        (without(&map_130, "STYLES"), "1.3.0", None, "STYLES"),
        (without(&map_111, "STYLES"), "1.1.1", None, "STYLES"),
        (
            with(&map_130, "STYLES", "fancy"),
            "1.3.0",
            Some("StyleNotDefined"),
            "fancy",
        ),
        (
            with(&map_111, "STYLES", "fancy"),
            "1.1.1",
            Some("StyleNotDefined"),
            "fancy",
        ),
        (without(&map_130, "CRS"), "1.3.0", None, "CRS"),
        (without(&map_111, "SRS"), "1.1.1", None, "SRS"),
        // Each version has its own name for the parameter; the other's does not stand in.
        (
            with(&without(&map_130, "CRS"), "SRS", "EPSG:4326"),
            "1.3.0",
            None,
            "CRS",
        ),
        (
            with(&without(&map_111, "SRS"), "CRS", "CRS:84"),
            "1.1.1",
            None,
            "SRS",
        ),
        (without(&map_130, "FORMAT"), "1.3.0", None, "FORMAT"),
        (without(&map_111, "FORMAT"), "1.1.1", None, "FORMAT"),
        (with(&map_130, "FORMAT", ""), "1.3.0", None, "FORMAT"),
        (
            without(&map_130, "LAYERS"),
            "1.3.0",
            Some("LayerNotDefined"),
            "LAYERS",
        ),
        (without(&map_130, "BBOX"), "1.3.0", None, "BBOX"),
        (without(&map_130, "WIDTH"), "1.3.0", None, "WIDTH"),
        (without(&map_130, "HEIGHT"), "1.3.0", None, "HEIGHT"),
        (
            with(&map_130, "BBOX", "-122.86,37.93,-122.98,38.03"),
            "1.3.0",
            None,
            "BBOX",
        ),
        (
            with(&map_130, "BBOX", "-122.98,38.03,-122.86,37.93"),
            "1.3.0",
            None,
            "BBOX",
        ),
        (
            with(&map_130, "BBOX", "-122.98,37.93,-122.98,38.03"),
            "1.3.0",
            None,
            "BBOX",
        ),
        (
            with(&map_111, "BBOX", "-122.86,37.93,-122.98,38.03"),
            "1.1.1",
            None,
            "BBOX",
        ),
        (
            "REQUEST=GetCapabilities".to_string(),
            "1.3.0",
            None,
            "SERVICE",
        ),
        (
            "REQUEST=GetCapabilities&VERSION=1.1.1".to_string(),
            "1.1.1",
            None,
            "SERVICE",
        ),
        (
            "REQUEST=GetCapabilities&SERVICE=WFS".to_string(),
            "1.3.0",
            None,
            "SERVICE",
        ),
    ];
    for (query, version, code, word) in cases {
        let message = assert_exception(&wms(&engine, &url, &query).await, version, code);
        assert!(message.contains(word), "{query}: {message}");
    }

    // The default style may be spelled with the commas of a list, and parameter names are not
    // case sensitive (§6.8.1: "Parameter names shall not be case sensitive").
    let listed = wms(&engine, &url, &with(&map_130, "STYLES", ",")).await;
    assert!(is_png(&listed), "{}", text(&listed));
    let lower = map_130
        .replace("REQUEST", "request")
        .replace("VERSION", "version")
        .replace("LAYERS", "layers")
        .replace("STYLES", "styles")
        .replace("CRS=", "crs=")
        .replace("BBOX", "bbox")
        .replace("WIDTH", "width")
        .replace("HEIGHT", "height")
        .replace("FORMAT", "format");
    let lower = wms(&engine, &url, &lower).await;
    assert!(is_png(&lower), "{}", text(&lower));
    assert_eq!(lower.body, wms(&engine, &url, &map_130).await.body);
    let capabilities = wms(&engine, &url, "service=WMS&request=GetCapabilities").await;
    assert_eq!(
        capabilities.status,
        StatusCode::OK,
        "{}",
        text(&capabilities)
    );
}

// WMS 1.3.0 §6.10: "The return value of a valid Service request shall correspond to the type
// requested in the FORMAT parameter. In an HTTP environment, the Content-type header of the
// response shall be exactly the MIME type given in the valid request." WMS 1.1.1 §6.6 says the
// same. §7.3.3.7: "Supported values for a GetMap request on a WMS server are listed in one or
// more <Request><GetMap><Format> elements of its service metadata."
#[tokio::test]
async fn getmap_content_type_is_exactly_the_requested_format() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    for (version, crs) in [("1.3.0", "CRS=CRS:84"), ("1.1.1", "SRS=EPSG:4326")] {
        let document = text(
            &wms(
                &engine,
                &url,
                &format!("SERVICE=WMS&REQUEST=GetCapabilities&VERSION={version}"),
            )
            .await,
        );
        let listed = document
            .split("<GetMap>")
            .nth(1)
            .unwrap()
            .split("</GetMap>")
            .next()
            .unwrap();
        let formats: Vec<&str> = listed
            .split("<Format>")
            .skip(1)
            .map(|f| f.split("</Format>").next().unwrap())
            .collect();
        let mut expected = vec!["image/png", "image/jpeg", "image/webp"];
        if cfg!(feature = "avif-encode") {
            expected.push("image/avif");
        }
        if cogzilla_tiler::JXL_ENCODE_ENABLED {
            expected.push("image/jxl");
        }
        expected.push("image/tiff");
        assert_eq!(formats, expected, "{version}");
        for format in formats {
            let query = format!(
                "REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs}&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT={format}"
            );
            let response = wms(&engine, &url, &query).await;
            assert_eq!(
                response.status,
                StatusCode::OK,
                "{version} {format}: {}",
                text(&response)
            );
            assert_eq!(response.content_type(), Some(format), "{version} {format}");
        }
    }
}

// WMS 1.1.1 §7.1.3.3: "In WMS version 1.0.0, the value of this parameter was \"capabilities\".
// That value is now deprecated, but for backwards compatibility a post-1.0.0 server shall
// accept either form without issuing a Service Exception." §7.2.3.2: "In WMS version 1.0.0,
// the value of this parameter was \"map\". That value is now deprecated, but for backwards
// compatibility a post-1.0.0 server should accept either form without issuing a Service
// Exception." §6.1.4: "If the client request is for a version lower than any of those known to
// the server, then the server shall send the lowest version it knows."
#[tokio::test]
async fn wms_1_0_0_request_names_are_accepted() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let named = wms(
        &engine,
        &url,
        "SERVICE=WMS&VERSION=1.1.1&REQUEST=GetCapabilities",
    )
    .await;
    assert_eq!(named.status, StatusCode::OK, "{}", text(&named));
    for query in [
        "WMTVER=1.0.0&REQUEST=capabilities",
        "SERVICE=WMS&VERSION=1.1.1&REQUEST=capabilities",
    ] {
        let response = wms(&engine, &url, query).await;
        assert_eq!(
            response.status,
            StatusCode::OK,
            "{query}: {}",
            text(&response)
        );
        assert_eq!(
            response.content_type(),
            Some("application/vnd.ogc.wms_xml"),
            "{query}"
        );
        assert_eq!(
            attribute(&text(&response), "WMT_MS_Capabilities", "version").as_deref(),
            Some("1.1.1"),
            "{query}"
        );
    }

    let map = format!(
        "LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png"
    );
    let named = wms(
        &engine,
        &url,
        &format!("VERSION=1.1.1&REQUEST=GetMap&{map}"),
    )
    .await;
    assert!(is_png(&named), "{}", text(&named));
    for version in ["WMTVER=1.0.0", "VERSION=1.1.1"] {
        let response = wms(&engine, &url, &format!("{version}&REQUEST=map&{map}")).await;
        assert!(is_png(&response), "{version}: {}", text(&response));
        assert_eq!(response.body, named.body, "{version}");
    }
}

/// A box whose west half lies outside the fixture and whose east half lies inside it.
const HALF_OUTSIDE: &str = "-123.10,37.93,-122.90,38.03";

/// `(x, y)` of an RGBA picture `width` pixels wide.
fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    rgba[at..at + 4].try_into().unwrap()
}

fn decode_jpeg_rgb(jpeg: &[u8]) -> Vec<u8> {
    let options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .jpeg_set_out_colorspace(zune_jpeg::zune_core::colorspace::ColorSpace::RGB);
    zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(jpeg), options)
        .decode()
        .expect("a JPEG")
}

/// Whether a WebP file says it has an alpha channel (the VP8X flag, or the VP8L header bit).
fn webp_has_alpha(webp: &[u8]) -> bool {
    assert_eq!((&webp[..4], &webp[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
    match &webp[12..16] {
        b"VP8X" => webp[20] & 0x10 != 0,
        b"VP8L" => webp[24] & 0x10 != 0,
        _ => false,
    }
}

// WMS 1.3.0 §7.3.3.9 (WMS 1.1.1 §7.2.3.9 has the same): "TRANSPARENT can take on two values,
// \"TRUE\" or \"FALSE\". The default value is FALSE if this parameter is absent from the
// request. ... When TRANSPARENT is set to TRUE and the FORMAT parameter contains a Picture
// format (e.g. image/gif), then a WMS shall return (when permitted by the requested format) a
// result where all of the pixels not representing features or data values in that Layer are set
// to a transparent value. ... If the picture format does not support transparency, then the
// server shall respond with a non-transparent image ... When TRANSPARENT is set to FALSE,
// non-data pixels shall be set to the value of BGCOLOR (see 7.3.3.10)." §7.3.3.10: "The default
// value is 0xFFFFFF (corresponding to the colour white)".
#[tokio::test]
async fn transparent_defaults_to_false_and_the_background_is_opaque() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    const WHITE: [u8; 4] = [255, 255, 255, 255];
    for (version, crs) in [("1.3.0", "CRS=CRS:84"), ("1.1.1", "SRS=EPSG:4326")] {
        let map = |format: &str, more: &str| {
            let query = format!(
                "REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs}&BBOX={HALF_OUTSIDE}&WIDTH=64&HEIGHT=32&FORMAT={format}{more}"
            );
            let (engine, url) = (Arc::clone(&engine), url.clone());
            async move {
                let response =
                    get(&engine, &format!("/cog/wms?url={url}&rescale=0,1&{query}")).await;
                assert_eq!(
                    response.status,
                    StatusCode::OK,
                    "{query}: {}",
                    text(&response)
                );
                response.body
            }
        };

        // PNG: opaque by default, white where the layer has no data, the data unchanged.
        let default = map("image/png", "").await;
        let opaque = map("image/png", "&TRANSPARENT=FALSE").await;
        let clear = map("image/png", "&TRANSPARENT=TRUE").await;
        assert_eq!(default, opaque, "{version}: the default is FALSE");
        let (width, height, default) = decode_png_rgba(&default);
        let (_, _, clear) = decode_png_rgba(&clear);
        assert_eq!((width, height), (64, 32));
        assert!(
            default.chunks_exact(4).all(|p| p[3] == 255),
            "{version}: opaque everywhere"
        );
        for y in [0, 16, 31] {
            assert_eq!(
                pixel(&default, 64, 4, y),
                WHITE,
                "{version}: no data at (4, {y})"
            );
            assert_eq!(
                pixel(&clear, 64, 4, y)[3],
                0,
                "{version}: transparent at (4, {y}) when asked"
            );
            let data = pixel(&clear, 64, 60, y);
            assert_eq!(data[3], 255, "{version}: data at (60, {y})");
            assert_ne!(data, WHITE);
            assert_eq!(
                pixel(&default, 64, 60, y),
                data,
                "{version}: the data pixel is the same"
            );
        }

        // JPEG has no transparency: TRANSPARENT=TRUE is not an error, and the default is white.
        let default = decode_jpeg_rgb(&map("image/jpeg", "").await);
        assert_eq!(default.len(), 64 * 32 * 3);
        let at = (16 * 64 + 4) * 3;
        assert!(
            default[at..at + 3].iter().all(|&v| v >= 250),
            "{version}: {:?}",
            &default[at..at + 3]
        );
        assert_eq!(
            decode_jpeg_rgb(&map("image/jpeg", "&TRANSPARENT=TRUE").await).len(),
            64 * 32 * 3
        );

        // WebP: no alpha channel by default, one when asked.
        assert!(!webp_has_alpha(&map("image/webp", "").await), "{version}");
        assert!(
            webp_has_alpha(&map("image/webp", "&TRANSPARENT=TRUE").await),
            "{version}"
        );
    }
}

// A request that says TRANSPARENT=TRUE is drawn as `/cog/bbox` draws the same box with its
// mask: the change of the default leaves it alone.
#[tokio::test]
async fn transparent_true_is_the_map_of_the_bbox_route() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    for bbox in [LON_LAT, HALF_OUTSIDE] {
        for (format, extension) in [
            ("image/png", "png"),
            ("image/webp", "webp"),
            ("image/jpeg", "jpg"),
        ] {
            let map = get(&engine, &format!(
                "/cog/wms?url={url}&rescale=0,1&REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX={bbox}&WIDTH=64&HEIGHT=32&FORMAT={format}&TRANSPARENT=TRUE"
            )).await;
            let part = get(
                &engine,
                &format!(
                    "/cog/bbox/{bbox}/64x32.{extension}?url={url}&rescale=0,1&return_mask=true"
                ),
            )
            .await;
            assert_eq!(
                (map.status, part.status),
                (StatusCode::OK, StatusCode::OK),
                "{bbox} {format}"
            );
            assert_eq!(map.body, part.body, "{bbox} {format}");
        }
    }
}

/// Samples per pixel, bits per sample, sample format and the pixel bytes of an uncompressed,
/// single-strip, pixel-interleaved TIFF.
fn tiff_pixels(tiff: &[u8]) -> (usize, usize, usize, &[u8]) {
    assert_eq!(&tiff[..4], b"II*\0");
    let u16_at = |at: usize| u16::from_le_bytes([tiff[at], tiff[at + 1]]) as usize;
    let u32_at = |at: usize| u32::from_le_bytes(tiff[at..at + 4].try_into().unwrap()) as usize;
    let ifd = u32_at(4);
    let mut tags = std::collections::HashMap::new();
    for entry in 0..u16_at(ifd) {
        let at = ifd + 2 + entry * 12;
        let (kind, count) = (u16_at(at + 2), u32_at(at + 4));
        // The first value: inline when the values fit in four bytes, else at the offset.
        let first = match (kind, count) {
            (3, 1 | 2) => u16_at(at + 8),
            (3, _) => u16_at(u32_at(at + 8)),
            _ => u32_at(at + 8),
        };
        tags.insert(u16_at(at), (count, first));
    }
    assert_eq!(tags[&259].1, 1, "uncompressed");
    assert_eq!(tags[&273].0, 1, "one strip");
    let samples = tags.get(&277).map_or(1, |tag| tag.1);
    assert!(
        samples == 1 || tags.get(&284).is_none_or(|tag| tag.1 == 1),
        "pixel-interleaved"
    );
    let (offset, bytes) = (tags[&273].1, tags[&279].1);
    (
        samples,
        tags[&258].1,
        tags.get(&339).map_or(1, |tag| tag.1),
        &tiff[offset..offset + bytes],
    )
}

// WMS 1.3.0 §7.3.3.10 (WMS 1.1.1 §7.2.3.10): "The general format of BGCOLOR is a hexadecimal
// encoding of an RGB value where two hexadecimal characters are used for each of red, green,
// and blue colour values. ... The format is 0xRRGGBB; either upper or lower case characters are
// allowed for RR, GG, and BB values. The \"0x\" prefix shall have a lower case \"x\". The
// default value is 0xFFFFFF ... When FORMAT is a picture format, a WMS shall set the background
// pixels to the colour specified by BGCOLOR." §6.11 makes a request that breaks the format
// invalid, and a service exception report the answer.
#[tokio::test]
async fn bgcolor_is_the_background_of_an_opaque_map() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    for (version, crs) in [("1.3.0", "CRS=CRS:84"), ("1.1.1", "SRS=EPSG:4326")] {
        let request = |format: &str, more: &str| {
            let query = format!(
                "REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs}&BBOX={HALF_OUTSIDE}&WIDTH=64&HEIGHT=32&FORMAT={format}{more}"
            );
            let (engine, url) = (Arc::clone(&engine), url.clone());
            async move { get(&engine, &format!("/cog/wms?url={url}&rescale=0,1&{query}")).await }
        };
        let map = |format: &'static str, more: &'static str| {
            let response = request(format, more);
            async move {
                let response = response.await;
                assert_eq!(
                    response.status,
                    StatusCode::OK,
                    "{format}{more}: {}",
                    text(&response)
                );
                response.body
            }
        };

        let (_, _, data) = decode_png_rgba(&map("image/png", "&TRANSPARENT=TRUE").await);
        for (value, colour) in [
            ("0xFF8000", [0xFF, 0x80, 0x00]),
            ("0x1a2B3c", [0x1A, 0x2B, 0x3C]),
            ("0x000000", [0, 0, 0]),
        ] {
            let more: &'static str = format!("&BGCOLOR={value}").leak();
            // PNG, and the same with TRANSPARENT=FALSE spelled out.
            let png = map("image/png", more).await;
            assert_eq!(
                png,
                map("image/png", format!("{more}&TRANSPARENT=FALSE").leak()).await
            );
            let (_, _, png) = decode_png_rgba(&png);
            assert_eq!(
                pixel(&png, 64, 4, 16),
                [colour[0], colour[1], colour[2], 255],
                "{version} {value}"
            );
            assert_eq!(
                pixel(&png, 64, 60, 16),
                pixel(&data, 64, 60, 16),
                "{version} {value}: data pixel"
            );
            // JPEG, within what its compression does to a flat colour.
            let jpeg = decode_jpeg_rgb(&map("image/jpeg", more).await);
            let at = (16 * 64 + 4) * 3;
            for (got, want) in jpeg[at..at + 3].iter().zip(colour) {
                assert!(
                    got.abs_diff(want) <= 6,
                    "{version} {value}: {:?}",
                    &jpeg[at..at + 3]
                );
            }
            // The 8-bit GeoTIFF of a styled request: three samples, no alpha, the colour.
            let tiff = map("image/tiff", more).await;
            let (samples, bits, format, pixels) = tiff_pixels(&tiff);
            assert_eq!(
                (samples, bits, format, pixels.len()),
                (3, 8, 1, 64 * 32 * 3),
                "{version} {value}"
            );
            assert_eq!(pixels[at..at + 3], colour, "{version} {value}");
        }
        // WebP: the colour changes the file, and only where there is no data.
        assert_ne!(
            map("image/webp", "&BGCOLOR=0xFF0000").await,
            map("image/webp", "&BGCOLOR=0x00FF00").await
        );
        // A transparent map has no background to colour.
        assert_eq!(
            map("image/png", "&TRANSPARENT=TRUE&BGCOLOR=0xFF0000").await,
            map("image/png", "&TRANSPARENT=TRUE").await
        );

        for value in [
            "red",
            "FF0000",
            "%23FF0000",
            "0XFF0000",
            "0xFFF",
            "0xFF00000",
            "0xGG0000",
            "",
            "0x+F0000",
        ] {
            let response = request("image/png", &format!("&BGCOLOR={value}")).await;
            assert!(
                assert_exception(&response, version, None).contains("BGCOLOR"),
                "{version} {value}"
            );
        }
    }
}

// A GeoTIFF of sample values is not a picture with colours (§6.6: picture formats "constitute
// a rectangular pixel array"; §7.3.3.10: BGCOLOR is "a hexadecimal encoding of an RGB value").
// It keeps its nodata whatever TRANSPARENT and BGCOLOR say.
#[tokio::test]
async fn a_geotiff_of_sample_values_keeps_its_nodata() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let map = |more: &'static str| {
        let (engine, url) = (Arc::clone(&engine), url.clone());
        async move {
            let response = get(&engine, &format!(
                "/cog/wms?url={url}&bidx=1&REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX={HALF_OUTSIDE}&WIDTH=64&HEIGHT=32&FORMAT=image/tiff{more}"
            )).await;
            assert_eq!(
                response.status,
                StatusCode::OK,
                "{more}: {}",
                text(&response)
            );
            response.body
        }
    };
    let default = map("").await;
    let (samples, bits, format, pixels) = tiff_pixels(&default);
    assert_eq!((bits, format), (32, 3), "float32");
    let value = |x: usize| {
        f32::from_le_bytes(
            pixels[(16 * 64 + x) * 4 * samples..][..4]
                .try_into()
                .unwrap(),
        )
    };
    assert!(
        value(4).is_nan() && value(60) > 0.0,
        "{} {}",
        value(4),
        value(60)
    );
    assert_eq!(default, map("&TRANSPARENT=TRUE").await);
    assert_eq!(default, map("&BGCOLOR=0xFF0000").await);
}

// WMS 1.3.0 §7.3.3.6: "If a request contains a BBOX whose area does not overlap at all with the
// <BoundingBox> element in the service metadata for the requested layer, the server shall
// return empty content (that is, a blank map or an graphic element file with no elements) for
// that map. Any features that are partly or entirely contained in the Bounding Box shall be
// returned in the appropriate format." WMS 1.1.1 §6.5.6 says the same with "should".
#[tokio::test]
async fn a_bbox_outside_the_layer_is_a_blank_map() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    const OUTSIDE: &str = "10,10,11,11";
    for (version, crs) in [("1.3.0", "CRS=CRS:84"), ("1.1.1", "SRS=EPSG:4326")] {
        let map = |style: &'static str,
                   bbox: &'static str,
                   format: &'static str,
                   more: &'static str| {
            let (engine, url) = (Arc::clone(&engine), url.clone());
            async move {
                let query = format!(
                    "REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{crs}&BBOX={bbox}&WIDTH=64&HEIGHT=32&FORMAT={format}{more}"
                );
                let response = get(&engine, &format!("/cog/wms?url={url}&{style}&{query}")).await;
                assert_eq!(
                    response.status,
                    StatusCode::OK,
                    "{version} {format}{more}: {}",
                    text(&response)
                );
                assert_eq!(
                    response.content_type(),
                    Some(format),
                    "{version} {format}{more}"
                );
                response.body
            }
        };

        // PNG: white, the BGCOLOR, or transparent, at the requested size.
        for (more, colour) in [
            ("", [255, 255, 255, 255]),
            ("&BGCOLOR=0x336699", [0x33, 0x66, 0x99, 255]),
            ("&TRANSPARENT=TRUE", [0, 0, 0, 0]),
        ] {
            let (width, height, rgba) =
                decode_png_rgba(&map("rescale=0,1", OUTSIDE, "image/png", more).await);
            assert_eq!((width, height), (64, 32), "{version}{more}");
            assert!(
                rgba.chunks_exact(4).all(|p| p == colour),
                "{version}{more}: {:?}",
                &rgba[..4]
            );
        }
        // JPEG: the background colour, which a flat picture keeps exactly or nearly so.
        let jpeg =
            decode_jpeg_rgb(&map("rescale=0,1", OUTSIDE, "image/jpeg", "&BGCOLOR=0x336699").await);
        assert_eq!(jpeg.len(), 64 * 32 * 3);
        assert!(jpeg.chunks_exact(3).all(|p| {
            p.iter()
                .zip([0x33u8, 0x66, 0x99])
                .all(|(got, want)| got.abs_diff(want) <= 3)
        }));
        // "If the picture format does not support transparency, then the server shall respond
        // with a non-transparent image" (§7.3.3.9): a JPEG all the same, here a grey one.
        let jpeg =
            decode_jpeg_rgb(&map("rescale=0,1", OUTSIDE, "image/jpeg", "&TRANSPARENT=TRUE").await);
        assert!(
            jpeg.len() == 64 * 32 || jpeg.len() == 64 * 32 * 3,
            "{version}: {}",
            jpeg.len()
        );
        // WebP: opaque, or with an alpha channel.
        assert!(!webp_has_alpha(
            &map("rescale=0,1", OUTSIDE, "image/webp", "").await
        ));
        assert!(webp_has_alpha(
            &map("rescale=0,1", OUTSIDE, "image/webp", "&TRANSPARENT=TRUE").await
        ));
        // The 8-bit GeoTIFF of a styled request: the colour in every pixel.
        let tiff = map("rescale=0,1", OUTSIDE, "image/tiff", "&BGCOLOR=0x336699").await;
        let (samples, bits, format, pixels) = tiff_pixels(&tiff);
        assert_eq!(
            (samples, bits, format, pixels.len()),
            (3, 8, 1, 64 * 32 * 3),
            "{version}"
        );
        assert!(
            pixels.chunks_exact(3).all(|p| p == [0x33, 0x66, 0x99]),
            "{version}"
        );
        // The GeoTIFF of sample values: laid out as the one of a box that overlaps, all no data.
        let blank = map("bidx=1", OUTSIDE, "image/tiff", "").await;
        let partly = map("bidx=1", HALF_OUTSIDE, "image/tiff", "").await;
        let (samples, bits, format, pixels) = tiff_pixels(&blank);
        let (partly_samples, partly_bits, partly_format, partly_pixels) = tiff_pixels(&partly);
        assert_eq!(
            (samples, bits, format, pixels.len()),
            (
                partly_samples,
                partly_bits,
                partly_format,
                partly_pixels.len()
            ),
            "{version}"
        );
        assert_eq!((bits, format), (32, 3), "{version}: float32");
        assert!(
            pixels
                .chunks_exact(4 * samples)
                .all(|p| f32::from_le_bytes(p[..4].try_into().unwrap()).is_nan()),
            "{version}"
        );
    }
}

// WMS 1.3.0 §7.3.3.5: "The value of the CRS parameter in a request to a particular server shall
// be one of the values defined in that server's service metadata in a <CRS> element defined or
// inherited by the requested layer. ... A WMS server is not required to support all possible
// CRSs, but it shall advertise in its service metadata those CRSs which it does offer and shall
// accept requests for all advertised CRSs. If a request contains a CRS not offered by a
// particular server, the server shall throw a service exception (code = \"InvalidCRS\")."
// WMS 1.1.1 §7.2.3.5:
// "The value of the SRS parameter shall be one of the values defined in the character data
// section of an <SRS> element defined or inherited by the requested layer"; Annex A.3 gives
// InvalidSRS: "Request contains an SRS not offered by the server for one or more of the Layers
// in the request."
// The list is curated: CRS:84 (1.3.0), EPSG:4326, EPSG:3857, the dataset's own and the reference
// system of every TileMatrixSet the server ships, each once and named EPSG:<code>. §7.2.4.6.8:
// "a Layer may support CRSs for which it does not provide a BoundingBox", so the bounding
// boxes stay those of CRS:84, EPSG:4326, EPSG:3857 and the dataset's own. §6.7.4: "The order
// in which ordinates in each pair are listed shall be as defined by the Layer CRS; x
// corresponds to the first axis in the Layer CRS and y to the second." §7.3.3.6: "If the
// Bounding Box values are not defined for the given CRS ... the server should return empty
// content for areas outside the valid range of the CRS."
#[tokio::test]
async fn getmap_serves_the_listed_reference_systems_and_no_other() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    // The TileMatrixSet reference systems, in the order of the registry, without the two the
    // list already has; EPSG:32610 is the fixture's own.
    const CURATED: [&str; 11] = [
        "EPSG:4326",
        "EPSG:3857",
        "EPSG:32610",
        "EPSG:3978",
        "EPSG:3035",
        "EPSG:5482",
        "EPSG:2193",
        "EPSG:5042",
        "EPSG:5041",
        "EPSG:32631",
        "EPSG:3395",
    ];
    // The ones whose first axis is northing (or latitude): WMS 1.3.0 reads their BBOX that way.
    const NORTHING_FIRST: [&str; 4] = ["EPSG:4326", "EPSG:3035", "EPSG:5482", "EPSG:2193"];
    // The fixture lies outside the range of UTM zone 31: `/cog/bounds` cannot state its extent
    // there, and a map there is blank.
    const LAYER_OUTSIDE: [&str; 1] = ["EPSG:32631"];
    for (version, element, parameter, code) in [
        ("1.3.0", "CRS", "CRS", "InvalidCRS"),
        ("1.1.1", "SRS", "SRS", "InvalidSRS"),
    ] {
        let document = text(
            &wms(
                &engine,
                &url,
                &format!("SERVICE=WMS&REQUEST=GetCapabilities&VERSION={version}"),
            )
            .await,
        );
        let offered: Vec<&str> = document
            .split(&format!("<{element}>"))
            .skip(1)
            .map(|rest| rest.split(&format!("</{element}>")).next().unwrap())
            .collect();
        let mut listed: Vec<&str> = if version == "1.3.0" {
            vec!["CRS:84"]
        } else {
            Vec::new()
        };
        listed.extend(CURATED);
        assert_eq!(offered, listed, "{version}");
        let boxed: Vec<&str> = document
            .split(&format!("<BoundingBox {element}=\""))
            .skip(1)
            .map(|rest| rest.split('"').next().unwrap())
            .collect();
        assert_eq!(
            boxed,
            listed[..listed.len() - 8],
            "{version}: one bounding box each for the first four"
        );
        let map = |crs: &str, bbox: &str| {
            let query = format!(
                "REQUEST=GetMap&VERSION={version}&LAYERS=cog&STYLES=&{parameter}={crs}&BBOX={bbox}&WIDTH=64&HEIGHT=64&FORMAT=image/png"
            );
            let (engine, url) = (Arc::clone(&engine), url.clone());
            async move { wms(&engine, &url, &query).await }
        };
        let data_pixels = |response: &TestResp| {
            let (width, height, rgba) = decode_png_rgba(&response.body);
            assert_eq!((width, height), (64, 64));
            rgba.chunks_exact(4)
                .filter(|p| p[..3] != [255, 255, 255])
                .count()
        };
        for crs in &offered {
            // Where the document gives a bounding box, the map over it is full of data.
            if let Some(tag) = document
                .split(&format!("<BoundingBox {element}=\"{crs}\""))
                .nth(1)
            {
                let tag = format!("<BoundingBox{}>", &tag[..tag.find('>').unwrap()]);
                let side = |name: &str| attribute(&tag, "BoundingBox", name).unwrap();
                let bbox = format!(
                    "{},{},{},{}",
                    side("minx"),
                    side("miny"),
                    side("maxx"),
                    side("maxy")
                );
                let response = map(crs, &bbox).await;
                assert!(
                    is_png(&response),
                    "{version} {crs} {bbox}: {}",
                    text(&response)
                );
                assert!(
                    data_pixels(&response) > 64 * 64 / 2,
                    "{version} {crs}: over its BoundingBox"
                );
            }
            // Every listed one is served over the extent `/cog/bounds` states in it (east
            // first), in the axis order of the version. The extent of a rotated footprint is
            // partly empty, so a third of the map is asked to hold data.
            let name = if *crs == "CRS:84" { "EPSG:4326" } else { crs };
            let bounds = get(&engine, &format!("/cog/bounds?url={url}&crs={name}")).await;
            if LAYER_OUTSIDE.contains(crs) {
                assert_eq!(
                    bounds.status,
                    StatusCode::BAD_REQUEST,
                    "{crs}: {}",
                    text(&bounds)
                );
                let response = map(crs, "300000,5000000,400000,5100000").await;
                assert!(is_png(&response), "{version} {crs}: {}", text(&response));
                assert_eq!(data_pixels(&response), 0, "{version} {crs}: a blank map");
                continue;
            }
            assert_eq!(bounds.status, StatusCode::OK, "{crs}: {}", text(&bounds));
            let b: Vec<f64> = bounds.json()["bounds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let northing_first = version == "1.3.0" && NORTHING_FIRST.contains(crs);
            let bbox = if northing_first {
                format!("{},{},{},{}", b[1], b[0], b[3], b[2])
            } else {
                format!("{},{},{},{}", b[0], b[1], b[2], b[3])
            };
            let response = map(crs, &bbox).await;
            assert!(
                is_png(&response),
                "{version} {crs} {bbox}: {}",
                text(&response)
            );
            let data = data_pixels(&response);
            assert!(
                data > 64 * 64 / 3,
                "{version} {crs} {bbox}: {data} pixels of data"
            );
            // The other axis order names another place: nothing of the layer is there.
            if NORTHING_FIRST.contains(crs) && *crs != "EPSG:4326" {
                let other = if northing_first {
                    format!("{},{},{},{}", b[0], b[1], b[2], b[3])
                } else {
                    format!("{},{},{},{}", b[1], b[0], b[3], b[2])
                };
                let response = map(crs, &other).await;
                assert!(
                    is_png(&response),
                    "{version} {crs} {other}: {}",
                    text(&response)
                );
                assert_eq!(data_pixels(&response), 0, "{version} {crs} {other}");
            }
        }
        // Any other is refused, whether or not the server could have drawn it: another UTM
        // zone, a national grid, another spelling of a listed one.
        let mut others = vec![
            "EPSG:32611",
            "EPSG:32632",
            "EPSG:4258",
            "EPSG:900913",
            "EPSG:2154",
            "urn:ogc:def:crs:EPSG::4326",
            "OGC:CRS84",
        ];
        if version == "1.1.1" {
            others.push("CRS:84");
        }
        for crs in others {
            let message = assert_exception(&map(crs, LON_LAT).await, version, Some(code));
            assert!(message.contains(crs), "{version} {crs}: {message}");
        }
    }
}

// WMS 1.3.0 §7.4 (WMS 1.1.1 §7.3). §7.4.1: "It is only supported for those Layers for which the
// attribute queryable=\"1\" (true) has been defined or inherited." Table 9: VERSION, REQUEST,
// the map request part, QUERY_LAYERS, INFO_FORMAT, I and J are "M" (in WMS 1.1.1 INFO_FORMAT
// is "O", and the point is X and Y). §7.4.3.5: "Supported values for a GetFeatureInfo request
// on a WMS server are listed as MIME types in one or more <Request><FeatureInfo><Format>
// elements of its service metadata. ... the MIME type shall be set on the returned object
// using the Content-type entity header." §7.4.3.7: "The point (I,J) represents the centre of
// the indicated pixel." §7.4.4: "The nature of the response is at the discretion of the service
// provider, but it shall pertain to the feature(s) nearest to (I,J)."
#[tokio::test]
async fn getfeatureinfo_answers_with_the_values_of_the_point_route() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    for version in ["1.3.0", "1.1.1"] {
        let document = text(
            &wms(
                &engine,
                &url,
                &format!("SERVICE=WMS&REQUEST=GetCapabilities&VERSION={version}"),
            )
            .await,
        );
        let listed = document
            .split("<GetFeatureInfo>")
            .nth(1)
            .expect("advertised")
            .split("</GetFeatureInfo>")
            .next()
            .unwrap();
        let formats: Vec<&str> = listed
            .split("<Format>")
            .skip(1)
            .map(|f| f.split("</Format>").next().unwrap())
            .collect();
        assert_eq!(
            formats,
            [
                "text/html",
                "text/plain",
                "application/json",
                "application/geo+json"
            ],
            "{version}"
        );
        assert!(listed.contains("<Get>"), "{version}");
        assert_eq!(
            attribute(&document, "Layer", "queryable").as_deref(),
            Some("1"),
            "{version}"
        );
    }

    // The values `/cog/point` gives for a point, as GetFeatureInfo writes them.
    let point = |coordinates: String, more: &'static str| {
        let (engine, url) = (Arc::clone(&engine), url.clone());
        async move {
            let response = get(
                &engine,
                &format!("/cog/point/{coordinates}?url={url}{more}"),
            )
            .await;
            assert_eq!(
                response.status,
                StatusCode::OK,
                "{coordinates}: {}",
                text(&response)
            );
            let values: Vec<f32> = response.json()["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(values.len(), 3);
            values
        }
    };
    // The answer's numbers; the fixture is float32, and each is the shortest text of one.
    let numbers = |body: &str| -> Vec<f32> {
        body.split(',')
            .map(|v| {
                assert!(v.contains('.'), "{body}");
                v.parse().expect("a number")
            })
            .collect()
    };
    let info = |query: String| {
        let (engine, url) = (Arc::clone(&engine), url.clone());
        async move {
            get(&engine, &format!("/cog/wms?url={url}&REQUEST=GetFeatureInfo&LAYERS=cog&STYLES=&QUERY_LAYERS=cog&{query}")).await
        }
    };
    let (west, south, east, north) = (-122.98, 37.93, -122.86, 38.03);
    let mut answers = std::collections::HashSet::new();
    for (column, row) in [(0u32, 0u32), (40, 10), (63, 47), (17, 30)] {
        let lon = west + (f64::from(column) + 0.5) * (east - west) / 64.0;
        let lat = north - (f64::from(row) + 0.5) * (north - south) / 48.0;
        let expected = point(format!("{lon},{lat}"), "").await;
        for query in [
            format!(
                "VERSION=1.3.0&CRS=CRS:84&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png&INFO_FORMAT=text/html&I={column}&J={row}"
            ),
            format!(
                "VERSION=1.3.0&CRS=EPSG:4326&BBOX={LAT_LON}&WIDTH=64&HEIGHT=48&FORMAT=image/png&INFO_FORMAT=text/html&I={column}&J={row}&FEATURE_COUNT=many"
            ),
            format!(
                "VERSION=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png&INFO_FORMAT=text/html&X={column}&Y={row}"
            ),
            // INFO_FORMAT is optional in WMS 1.1.1.
            format!(
                "VERSION=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png&X={column}&Y={row}&FEATURE_COUNT=5"
            ),
        ] {
            let response = info(query.clone()).await;
            assert_eq!(
                response.status,
                StatusCode::OK,
                "{query}: {}",
                text(&response)
            );
            assert_eq!(response.content_type(), Some("text/html"), "{query}");
            assert_eq!(numbers(&text(&response)), expected, "{query}");
        }
        answers.insert(format!("{expected:?}"));
    }
    assert!(answers.len() > 1, "the points differ: {answers:?}");

    // In the dataset's own projected CRS, against `/cog/point` with `coord_crs`.
    let (x0, y0, x1, y1) = (503_000.0, 4_200_000.0, 509_000.0, 4_206_000.0);
    let (x, y) = (x0 + 20.5 * (x1 - x0) / 60.0, y1 - 7.5 * (y1 - y0) / 60.0);
    let expected = point(format!("{x},{y}"), "&coord_crs=EPSG:32610").await;
    let projected = info(format!(
        "VERSION=1.3.0&CRS=EPSG:32610&BBOX={x0},{y0},{x1},{y1}&WIDTH=60&HEIGHT=60&FORMAT=image/png&INFO_FORMAT=text/html&I=20&J=7"
    )).await;
    assert_eq!(
        (projected.status, numbers(&text(&projected))),
        (StatusCode::OK, expected)
    );

    // A pixel of the map where the layer has nothing: every band reads nan.
    let nothing = info(format!(
        "VERSION=1.3.0&CRS=CRS:84&BBOX={HALF_OUTSIDE}&WIDTH=64&HEIGHT=32&FORMAT=image/png&INFO_FORMAT=text/html&I=2&J=16"
    )).await;
    assert_eq!(
        (
            nothing.status,
            nothing.content_type(),
            text(&nothing).as_str()
        ),
        (StatusCode::OK, Some("text/html"), "nan,nan,nan")
    );
}

// WMS 1.3.0 §7.4.3.4: "If any layer in the QUERY_LAYERS parameter is not defined in the service
// metadata of the WMS, the server shall issue a service exception (code = LayerNotDefined)."
// §7.4.3.5: "If the request specifies a format not supported by the server, the server shall
// issue a service exception (code = InvalidFormat)." §7.4.3.7: "the value of I shall be between
// 0 and the maximum value of the i axis; the value of J shall be between 0 and the maximum
// value of the j axis ... If the value of I or of J is invalid, the server shall issue a
// service exception (code = InvalidPoint)." §7.4.4: "The server shall return a response
// according to the requested INFO_FORMAT if the request is valid, or issue a service exception
// otherwise." WMS 1.1.1 Annex A.3 has LayerNotDefined and InvalidFormat and no InvalidPoint.
#[tokio::test]
async fn an_invalid_getfeatureinfo_is_a_service_exception() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let info_130 = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT=text/html&I=5&J=6"
    );
    let info_111 = format!(
        "REQUEST=GetFeatureInfo&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX={LON_LAT}&WIDTH=64&HEIGHT=48&FORMAT=image/png&QUERY_LAYERS=cog&INFO_FORMAT=text/html&X=5&Y=6"
    );
    for valid in [&info_130, &info_111] {
        let response = wms(&engine, &url, valid).await;
        assert_eq!(response.status, StatusCode::OK, "{}", text(&response));
    }
    let without = |query: &str, name: &str| {
        query
            .split('&')
            .filter(|pair| !pair.starts_with(&format!("{name}=")))
            .collect::<Vec<_>>()
            .join("&")
    };
    let with =
        |query: &str, name: &str, value: &str| format!("{}&{name}={value}", without(query, name));
    // (query, version of the report, code, a word the message has)
    let cases: Vec<(String, &str, Option<&str>, &str)> = vec![
        (without(&info_130, "VERSION"), "1.3.0", None, "VERSION"),
        (
            without(&info_130, "QUERY_LAYERS"),
            "1.3.0",
            None,
            "QUERY_LAYERS",
        ),
        (
            with(&info_130, "QUERY_LAYERS", ""),
            "1.3.0",
            None,
            "QUERY_LAYERS",
        ),
        (
            with(&info_130, "QUERY_LAYERS", "roads"),
            "1.3.0",
            Some("LayerNotDefined"),
            "roads",
        ),
        (
            with(&info_130, "QUERY_LAYERS", "cog,roads"),
            "1.3.0",
            Some("LayerNotDefined"),
            "roads",
        ),
        (
            with(&info_111, "QUERY_LAYERS", "roads"),
            "1.1.1",
            Some("LayerNotDefined"),
            "roads",
        ),
        (
            without(&info_130, "INFO_FORMAT"),
            "1.3.0",
            None,
            "INFO_FORMAT",
        ),
        (
            with(&info_130, "INFO_FORMAT", "text/xml"),
            "1.3.0",
            Some("InvalidFormat"),
            "text/xml",
        ),
        (
            with(&info_111, "INFO_FORMAT", "application/vnd.ogc.gml"),
            "1.1.1",
            Some("InvalidFormat"),
            "gml",
        ),
        (without(&info_130, "I"), "1.3.0", None, "I"),
        (without(&info_130, "J"), "1.3.0", None, "J"),
        // WMS 1.3.0 names the point I and J; X and Y do not stand in, nor I and J in 1.1.1.
        (
            format!("{}&X=5&Y=6", without(&without(&info_130, "I"), "J")),
            "1.3.0",
            None,
            "I",
        ),
        (
            format!("{}&I=5&J=6", without(&without(&info_111, "X"), "Y")),
            "1.1.1",
            None,
            "X",
        ),
        (
            with(&info_130, "I", "64"),
            "1.3.0",
            Some("InvalidPoint"),
            "I",
        ),
        (
            with(&info_130, "J", "48"),
            "1.3.0",
            Some("InvalidPoint"),
            "J",
        ),
        (
            with(&info_130, "I", "-1"),
            "1.3.0",
            Some("InvalidPoint"),
            "I",
        ),
        (
            with(&info_130, "J", "2.5"),
            "1.3.0",
            Some("InvalidPoint"),
            "J",
        ),
        (
            with(&info_130, "I", "left"),
            "1.3.0",
            Some("InvalidPoint"),
            "I",
        ),
        (with(&info_111, "X", "64"), "1.1.1", None, "X"),
        (with(&info_111, "Y", "-3"), "1.1.1", None, "Y"),
        // The map request part is checked as GetMap checks it.
        (
            without(&info_130, "LAYERS"),
            "1.3.0",
            Some("LayerNotDefined"),
            "LAYERS",
        ),
        (without(&info_130, "BBOX"), "1.3.0", None, "BBOX"),
        (without(&info_130, "WIDTH"), "1.3.0", None, "WIDTH"),
        (without(&info_130, "CRS"), "1.3.0", None, "CRS"),
        (
            with(&info_130, "CRS", "EPSG:32611"),
            "1.3.0",
            Some("InvalidCRS"),
            "EPSG:32611",
        ),
        (
            with(&info_111, "SRS", "EPSG:32611"),
            "1.1.1",
            Some("InvalidSRS"),
            "EPSG:32611",
        ),
        (
            with(&info_130, "STYLES", "fancy"),
            "1.3.0",
            Some("StyleNotDefined"),
            "fancy",
        ),
    ];
    for (query, version, code, word) in cases {
        let message = assert_exception(&wms(&engine, &url, &query).await, version, code);
        assert!(message.contains(word), "{query}: {message}");
    }
}

/// A 4-D Zarr v3 store `[time=2, level=2, lat=8, lon=8]` over lon 10..12, lat 20..22 whose
/// value is `1000 t + 100 level + 10 row + col + 1`, and a STAC item and a registered mosaic of
/// a COG over the same box.
async fn multiroute_fixture(engine: &Arc<TileEngine>) -> (TempDir, String, String) {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    use serde_json::json;
    let temp = TempDir::new("wms_multiroute");
    let zarr = temp.join("cube.zarr");
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + f64::from(c) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - f64::from(r) * 0.25).collect();
    let mut px = Vec::new();
    for v in 0..256u32 {
        let (t, l, r, c) = (v / 128, (v / 64) % 2, (v / 8) % 8, v % 8);
        px.extend_from_slice(&((t * 1000 + l * 100 + r * 10 + c + 1) as f32).to_le_bytes());
    }
    ZarrFixtureBuilder::v3()
        .coord_f64("lon", &lons, json!({}))
        .coord_f64("lat", &lats, json!({}))
        .coord_f64("time", &[0.0, 1.0], json!({}))
        .coord_f64("level", &[500.0, 850.0], json!({}))
        .array_meta(
            "temp",
            &[2, 2, 8, 8],
            &[2, 2, 8, 8],
            "float32",
            &["time", "level", "lat", "lon"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0, 0, 0], px)
        .write_to_dir(&zarr);
    let tif = temp.join("scene.tif");
    let grid = common::Grid4326 {
        width: 16,
        height: 16,
        origin_lon: 10.0,
        origin_lat: 22.0,
        px_w: 0.125,
        px_h: 0.125,
    };
    common::write_f32_cog_4326(&tif, grid, |x, y| (x + y) as f32);
    let item = temp.join("item.json");
    common::write_stac_item_json(&item, "scene", [10.0, 20.0, 12.0, 22.0], &[("data", &tif)]);
    let feature = json!({"type": "Feature", "bbox": [10.0, 20.0, 12.0, 22.0],
        "geometry": {"type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]]},
        "properties": {"datetime": "2024-01-01T00:00:00Z"}, "assets": {"data": {"href": tif.to_string_lossy()}}});
    let (status, body) = common::post_json(
        engine,
        "/mosaic/register",
        &json!({"name": "scenes", "catalog": {"type": "FeatureCollection", "features": [feature]}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    (
        temp,
        zarr.to_string_lossy().into_owned(),
        item.to_string_lossy().into_owned(),
    )
}

// The same WMS service on every route family: capabilities whose OnlineResource is the route's
// own path, a map from the route's renderer, and GetFeatureInfo in JSON.
#[tokio::test]
async fn wms_is_served_on_stac_zarr_and_mosaic_routes() {
    let engine = test_engine();
    let (_temp, zarr, item) = multiroute_fixture(&engine).await;
    let routes = [
        ("/stac/wms", "stac", format!("url={item}&assets=data")),
        (
            "/zarr/wms",
            "zarr",
            format!("url={zarr}&variable=temp&sel=time=0&sel=level=500"),
        ),
        ("/mosaic/scenes/wms", "scenes", "assets=data".to_string()),
    ];
    let bbox = "BBOX=20.5,10.5,21.5,11.5&CRS=EPSG:4326&WIDTH=8&HEIGHT=8";
    for (path, layer, dataset) in &routes {
        let caps = get(
            &engine,
            &format!("{path}?{dataset}&SERVICE=WMS&REQUEST=GetCapabilities"),
        )
        .await;
        let xml = text(&caps);
        assert_eq!(caps.status, StatusCode::OK, "{path}: {xml}");
        assert!(
            xml.contains(&format!("<Name>{layer}</Name>")),
            "{path}: {xml}"
        );
        let href = attribute(&xml, "OnlineResource", "xlink:href").unwrap();
        assert!(
            href.contains(&format!("{path}?")) && !href.contains("REQUEST"),
            "{path}: {href}"
        );

        let map = get(&engine, &format!("{path}?{dataset}&VERSION=1.3.0&REQUEST=GetMap&LAYERS={layer}&STYLES=&{bbox}&FORMAT=image/png&rescale=0,2000")).await;
        assert!(is_png(&map), "{path}: {}", text(&map));
        let (w, h, rgba) = decode_png_rgba(&map.body);
        assert_eq!((w, h), (8, 8));
        assert!(
            rgba.chunks(4).all(|p| p[3] == 255),
            "{path}: an opaque map by default"
        );

        let info = get(&engine, &format!("{path}?{dataset}&VERSION=1.3.0&REQUEST=GetFeatureInfo&LAYERS={layer}&QUERY_LAYERS={layer}&STYLES=&{bbox}&FORMAT=image/png&INFO_FORMAT=application/json&I=0&J=0")).await;
        assert_eq!(info.status, StatusCode::OK, "{path}: {}", text(&info));
        assert_eq!(info.content_type(), Some("application/json"));
        let doc = info.json();
        assert_eq!(doc["type"], "FeatureCollection");
        assert_eq!(doc["features"][0]["geometry"]["type"], "Point");
        assert!(
            doc["features"][0]["properties"]
                .to_string()
                .contains("\"values\""),
            "{path}: {doc}"
        );

        // Bad requests are WMS reports before any dataset is looked up.
        let missing = get(&engine, &format!("{path}?VERSION=1.3.0&REQUEST=GetMap")).await;
        assert_exception(&missing, "1.3.0", Some("LayerNotDefined"));
    }
}

// WMS 1.3.0 Annex C: TIME and ELEVATION select a slice of the Zarr cube (as sel=), and a value
// naming more than one slice is an InvalidDimensionValue report.
#[tokio::test]
async fn zarr_wms_time_and_elevation_select_one_slice() {
    let engine = test_engine();
    let (_temp, zarr, _) = multiroute_fixture(&engine).await;
    // The pixel (I=0, J=0) of an 8 x 8 map over the cube is row 0, column 0.
    let info = |dims: &str| {
        let engine = Arc::clone(&engine);
        let uri = format!(
            "/zarr/wms?url={zarr}&variable=temp&elevation_dim=level&{dims}&VERSION=1.3.0&REQUEST=GetFeatureInfo&LAYERS=zarr&QUERY_LAYERS=zarr&STYLES=&CRS=CRS:84&BBOX=10,20,12,22&WIDTH=8&HEIGHT=8&FORMAT=image/png&INFO_FORMAT=text/plain&I=0&J=0"
        );
        async move { get(&engine, &uri).await }
    };
    for (dims, value) in [
        ("TIME=0&ELEVATION=500", "1"),
        ("TIME=1&ELEVATION=500", "1001"),
        ("TIME=1&ELEVATION=850", "1101"),
    ] {
        let response = info(dims).await;
        assert_eq!(
            response.status,
            StatusCode::OK,
            "{dims}: {}",
            text(&response)
        );
        assert_eq!(text(&response), value, "{dims}");
    }
    for dims in ["TIME=0/1&ELEVATION=500", "TIME=0&ELEVATION=500,850"] {
        let message = assert_exception(&info(dims).await, "1.3.0", Some("InvalidDimensionValue"));
        assert!(message.contains("one slice"), "{message}");
    }
}

// OGC API - Coverages: a 2-D subset of a COG as GeoTIFF or PNG, its domain set and range type.
#[tokio::test]
async fn cog_coverage_subsets_and_describes_the_grid() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let subset = "subset=Lon(-122.98:-122.86),Lat(37.93:38.03)";
    let tif = get(&engine, &format!("/cog/coverage?url={url}&{subset}")).await;
    assert_eq!(tif.status, StatusCode::OK, "{}", text(&tif));
    assert!(
        tif.body.starts_with(b"II*\0") || tif.body.starts_with(b"II+\0"),
        "a GeoTIFF"
    );
    let png = get(&engine, &format!("/cog/coverage?url={url}&subset=x(-122.98:-122.86),y(37.93:38.03)&f=png&bidx=1&rescale=0,1")).await;
    assert!(is_png(&png), "{}", text(&png));
    // Without `f=`, `Accept` picks the representation, so the response varies on it; `f=` does not.
    let vary = |r: &TestResp| {
        r.headers
            .get_all("vary")
            .iter()
            .any(|v| v.to_str().unwrap().contains("Accept"))
    };
    assert!(vary(&tif));
    assert!(!vary(&png));
    let by_accept = get_hdrs(
        &engine,
        &format!("/cog/coverage?url={url}&{subset}&bidx=1&rescale=0,1"),
        &[("accept", "image/png")],
    )
    .await;
    assert!(
        is_png(&by_accept) && vary(&by_accept),
        "{}",
        text(&by_accept)
    );
    assert_eq!(
        get(&engine, &format!("/cog/coverage?url={url}&subset=x(1)"))
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    // One axis in EPSG:3857 metres: the other spans the coverage in the same CRS.
    let one_axis = get(&engine, &format!("/cog/coverage?url={url}&subset-crs=EPSG:3857&subset=x(-13690070:-13676712)&f=png&bidx=1&rescale=0,1")).await;
    assert!(is_png(&one_axis), "{}", text(&one_axis));
    let (w, h, _) = decode_png_rgba(&one_axis.body);
    assert!(
        h > w,
        "a narrow strip spanning the full height, got {w}x{h}"
    );
    for bbox in [
        "-122.98,bad,-122.86,38.03",
        "-122.98,37.93,-122.86",
        "-122.98,37.93,-122.86,38.03,1",
    ] {
        assert_eq!(
            get(&engine, &format!("/cog/coverage?url={url}&bbox={bbox}"))
                .await
                .status,
            StatusCode::BAD_REQUEST,
            "{bbox}"
        );
    }

    let domain = get(&engine, &format!("/cog/coverage/domainset?url={url}"))
        .await
        .json();
    assert_eq!(domain["type"], "DomainSet");
    // The source grid: EPSG:32610 metres from the corner at (500000, 4211440), 30 m a pixel.
    assert_eq!(
        domain["generalGrid"]["srsName"],
        "http://www.opengis.net/def/crs/EPSG/0/32610"
    );
    assert_eq!(
        domain["generalGrid"]["axisLabels"],
        serde_json::json!(["E", "N"])
    );
    assert_eq!(domain["generalGrid"]["axis"][0]["lowerBound"], 500_000.0);
    assert_eq!(domain["generalGrid"]["axis"][0]["resolution"], 30.0);
    assert_eq!(
        domain["generalGrid"]["gridLimits"]["axis"][0]["upperBound"],
        511.0
    );
    let range = get(&engine, &format!("/cog/coverage/rangetype?url={url}"))
        .await
        .json();
    assert_eq!(range["type"], "DataRecord");
    assert_eq!(range["field"].as_array().map(Vec::len), Some(3), "{range}");
    assert_eq!(
        range["field"][0]["encodingInfo"]["dataType"],
        "http://www.opengis.net/def/dataType/OGC/0/float32"
    );
}

// The route adapter: GetFeatureInfo GeoJSON in WGS84 whatever the request CRS (RFC 7946 §4),
// an opaque map composited on BGCOLOR even when the caller turned the mask off, a trailing
// slash, the CRS checked before the dataset, and TIME/ELEVATION dimension names and conflicts.
#[tokio::test]
async fn route_wms_reports_wgs84_points_bgcolor_and_bad_dimensions() {
    let engine = test_engine();
    let (_temp, zarr, _) = multiroute_fixture(&engine).await;
    let dataset = format!("url={zarr}&variable=temp&sel=time=0&sel=level=500");
    let info = "VERSION=1.3.0&REQUEST=GetFeatureInfo&LAYERS=zarr&QUERY_LAYERS=zarr&STYLES=&CRS=EPSG:3857&BBOX=1168854,2332357,1280174,2451599&WIDTH=8&HEIGHT=8&FORMAT=image/png&INFO_FORMAT=application/json&I=4&J=4";
    let doc = get(&engine, &format!("/zarr/wms?{dataset}&{info}"))
        .await
        .json();
    let [lon, lat] = [0, 1].map(|i| {
        doc["features"][0]["geometry"]["coordinates"][i]
            .as_f64()
            .unwrap()
    });
    assert!(
        (10.5..11.5).contains(&lon) && (20.5..21.5).contains(&lat),
        "{doc}"
    );

    // Half the box is off the cube; those pixels take BGCOLOR.
    let map = get(&engine, &format!("/zarr/wms/?{dataset}&VERSION=1.3.0&REQUEST=GetMap&LAYERS=zarr&STYLES=&CRS=CRS:84&BBOX=11,21,13,23&WIDTH=8&HEIGHT=8&FORMAT=image/png&TRANSPARENT=FALSE&BGCOLOR=0xFF0000&return_mask=false&rescale=0,2000")).await;
    assert!(is_png(&map), "{}", text(&map));
    let (_, _, rgba) = decode_png_rgba(&map.body);
    assert_eq!(
        &rgba[(7 * 8 + 7) * 4..][..4],
        &[255, 0, 0, 255],
        "the off-cube corner is the background"
    );
    assert!(rgba.chunks(4).all(|p| p[3] == 255));

    // Invalid return_mask on an opaque map must still be rejected rather than silently stripped.
    let bad_mask = get(&engine, &format!("/zarr/wms?{dataset}&VERSION=1.3.0&REQUEST=GetMap&LAYERS=zarr&STYLES=&CRS=CRS:84&BBOX=10,20,12,22&WIDTH=8&HEIGHT=8&FORMAT=image/png&TRANSPARENT=FALSE&return_mask=maybe")).await;
    assert!(
        bad_mask.status.is_client_error(),
        "expected 4xx for return_mask=maybe, got {}",
        bad_mask.status
    );

    let unoffered = get(&engine, "/zarr/wms?url=/no/such.zarr&variable=temp&VERSION=1.3.0&REQUEST=GetMap&LAYERS=zarr&STYLES=&CRS=EPSG:32611&BBOX=0,0,1,1&WIDTH=8&HEIGHT=8&FORMAT=image/png").await;
    assert_exception(&unoffered, "1.3.0", Some("InvalidCRS"));

    let getmap = "VERSION=1.3.0&REQUEST=GetMap&LAYERS=zarr&STYLES=&CRS=CRS:84&BBOX=10,20,12,22&WIDTH=8&HEIGHT=8&FORMAT=image/png";
    for (more, word) in [
        (
            "&sel=level=500&elevation_dim=le%20vel&ELEVATION=500",
            "elevation_dim",
        ),
        ("&sel=level=500&time_dim=&TIME=0", "time_dim"),
        ("&sel=time=1&sel=level=500&TIME=0", "conflicts"),
    ] {
        let response = get(
            &engine,
            &format!("/zarr/wms?url={zarr}&variable=temp{more}&{getmap}"),
        )
        .await;
        let message = assert_exception(&response, "1.3.0", Some("InvalidDimensionValue"));
        assert!(message.contains(word), "{more}: {message}");
    }
    #[cfg(feature = "pgstac")]
    {
        let search = get(
            &engine,
            &format!("/searches/abc/wms?{getmap}&LAYERS=abc&TIME=2024-01-01"),
        )
        .await;
        assert!(assert_exception(&search, "1.3.0", Some("InvalidDimensionValue")).contains("TIME"));
    }
}

// The COG WMS: a GetFeatureInfo point asked in EPSG:3857 is written in WGS84 degrees.
#[tokio::test]
async fn cog_wms_feature_info_point_is_wgs84() {
    let (_temp, url) = fixture();
    let engine = test_engine();
    let query = "VERSION=1.3.0&REQUEST=GetFeatureInfo&LAYERS=cog&QUERY_LAYERS=cog&STYLES=&CRS=EPSG:3857&BBOX=-13690070,4569541,-13676712,4583664&WIDTH=8&HEIGHT=8&FORMAT=image/png&INFO_FORMAT=application/json&I=4&J=4";
    let doc = wms(&engine, &url, query).await.json();
    let [lon, lat] = [0, 1].map(|i| {
        doc["features"][0]["geometry"]["coordinates"][i]
            .as_f64()
            .unwrap()
    });
    assert!(
        (-122.98..-122.86).contains(&lon) && (37.93..38.03).contains(&lat),
        "{doc}"
    );
}
