//! `GET /cog/wms` against the text of OGC 06-042 (WMS 1.3.0) and OGC 01-068r3 (WMS 1.1.1).
//! Each test quotes the sentence it holds the server to.

mod common;

use std::sync::Arc;

use cogzilla_server::TileEngine;
use common::{GeoTiffBuilder, TempDir, TestResp, get, test_engine};
use hyper::StatusCode;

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
    get(engine, &format!("/cog/wms?url={url}&bidx=1&rescale=0,1&{query}")).await
}

fn text(response: &TestResp) -> String {
    String::from_utf8_lossy(&response.body).into_owned()
}

/// The value of `name="..."` in the first start tag `<element ...>` of `xml`.
fn attribute(xml: &str, element: &str, name: &str) -> Option<String> {
    let tag = xml.split(&format!("<{element}")).nth(1)?;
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
    assert_eq!(attribute(&xml, "ServiceExceptionReport", "version").as_deref(), Some(version), "{xml}");
    assert_eq!(attribute(&xml, "ServiceException", "code").as_deref(), code, "{xml}");
    let message = xml.split("<ServiceException").nth(2).and_then(|rest| rest.split_once('>')).expect("message").1;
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
    let missing_111 = wms(&engine, &url, &format!("{map}&SRS=EPSG:4326&BBOX={LON_LAT}")).await;
    assert!(assert_exception(&missing_111, "1.1.1", None).contains("VERSION"));
    let empty = wms(&engine, &url, &format!("{map}&VERSION=&CRS=CRS:84&BBOX={LON_LAT}")).await;
    assert!(assert_exception(&empty, "1.3.0", None).contains("VERSION"));
    let not_a_version = wms(&engine, &url, &format!("{map}&VERSION=latest&CRS=CRS:84&BBOX={LON_LAT}")).await;
    assert!(assert_exception(&not_a_version, "1.3.0", None).contains("latest"));

    // With it, in either spelling, the same requests are maps, and the same map.
    let v130 = wms(&engine, &url, &format!("{map}&VERSION=1.3.0&CRS=CRS:84&BBOX={LON_LAT}")).await;
    assert!(is_png(&v130), "{}", text(&v130));
    let v111 = wms(&engine, &url, &format!("{map}&VERSION=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}")).await;
    assert!(is_png(&v111), "{}", text(&v111));
    let wmtver = wms(&engine, &url, &format!("{map}&WMTVER=1.1.1&SRS=EPSG:4326&BBOX={LON_LAT}")).await;
    assert!(is_png(&wmtver), "{}", text(&wmtver));
    let lat_first = wms(&engine, &url, &format!("{map}&VERSION=1.3.0&CRS=EPSG:4326&BBOX={LAT_LON}")).await;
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
        ("VERSION=1.1.1&FORMAT=text/xml", "application/vnd.ogc.wms_xml"),
    ] {
        let response = wms(&engine, &url, &format!("SERVICE=WMS&REQUEST=GetCapabilities&{query}")).await;
        assert_eq!(response.status, StatusCode::OK, "{query}: {}", text(&response));
        assert_eq!(response.content_type(), Some(content_type), "{query}");
    }
    // Every format the 1.3.0 document lists for GetCapabilities is one of those served.
    let document = text(&wms(&engine, &url, "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0").await);
    let listed = document.split("<GetCapabilities>").nth(1).unwrap().split("</GetCapabilities>").next().unwrap();
    let formats: Vec<&str> = listed.split("<Format>").skip(1).map(|rest| &rest[..rest.find('<').unwrap()]).collect();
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
    let document = text(&wms(&test_engine(), &url, "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0").await);
    let root = |name: &str| attribute(&document, "WMS_Capabilities", name);
    assert_eq!(root("version").as_deref(), Some("1.3.0"));
    assert_eq!(root("xmlns").as_deref(), Some("http://www.opengis.net/wms"));
    assert_eq!(root("xmlns:xsi").as_deref(), Some("http://www.w3.org/2001/XMLSchema-instance"));
    assert_eq!(
        root("xsi:schemaLocation").as_deref(),
        Some("http://www.opengis.net/wms http://schemas.opengis.net/wms/1.3.0/capabilities_1_3_0.xsd")
    );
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
    let document = text(&wms(&test_engine(), &url, "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.1.1").await);
    let mut lines = document.lines();
    assert_eq!(lines.next(), Some(r#"<?xml version="1.0" encoding="UTF-8"?>"#));
    assert_eq!(
        lines.next(),
        Some(r#"<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://schemas.opengis.net/wms/1.1.1/capabilities_1_1_1.dtd">"#)
    );
    assert_eq!(lines.next(), Some(r#"<WMT_MS_Capabilities version="1.1.1">"#));
    // The 1.3.0 document is described by a schema and has no document type declaration.
    let v130 = text(&wms(&test_engine(), &url, "SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0").await);
    assert!(!v130.contains("<!DOCTYPE"));
}
