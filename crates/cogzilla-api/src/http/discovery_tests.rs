//! Exercise the actual links emitted by each discovery document, including
//! viewer -> TileJSON -> tile, through the normal HTTP router.
use super::test_support::{TempTestFile, send_req};
use crate::engine::TileEngine;
use bytes::Bytes;
use cogzilla_pmtiles::{PmTilesBuilder, TileType};
use cogzilla_tiler::{OutputFormat, SampleType};
use hyper::{Method, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;

fn world_cog() -> TempTestFile {
    let w = 20_037_508.342_789_244;
    TempTestFile::write_geotiff(
        "discovery",
        3857,
        [-w, -w, w, w],
        1,
        SampleType::Float32,
        &(0..256).map(f64::from).collect::<Vec<_>>(),
        16,
        16,
    )
}

async fn get(engine: &Arc<TileEngine>, uri: &str, mime: &str) -> Bytes {
    let (status, h, b) = send_req(
        engine,
        Method::GET,
        uri,
        &[("host", "tiles.test")],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "GET {uri}: {}",
        String::from_utf8_lossy(&b[..b.len().min(400)])
    );
    assert_eq!(h["content-type"], mime, "GET {uri}");
    assert!(!b.is_empty(), "{uri}");
    b
}

async fn execute(engine: &Arc<TileEngine>, href: &str, coords: &str, mime: &str) {
    assert!(
        href.starts_with("http://tiles.test/") && href.contains(coords),
        "{href}"
    );
    for key in ["minzoom=", "maxzoom=", "tile_format=", "tile_scale="] {
        assert!(!href.contains(key), "{href}");
    }
    let uri = href.replace(coords, "0/0/0");
    let b = get(engine, &uri, mime).await;
    match mime {
        "image/png" => {
            assert!(b.starts_with(b"\x89PNG"));
            if uri.contains("@2x") {
                assert_eq!(u32::from_be_bytes(b[16..20].try_into().unwrap()), 512);
            }
        }
        "image/jpeg" => assert!(b.starts_with(&[255, 216])),
        "image/webp" => assert_eq!(&b[8..12], b"WEBP"),
        "application/x-binary" => assert!(b.starts_with(b"\x93NUMPY")),
        "application/geo+json" => assert_eq!(
            serde_json::from_slice::<Value>(&b).unwrap()["type"],
            "FeatureCollection"
        ),
        _ => {}
    }
}

async fn round_trip(engine: &Arc<TileEngine>, family: &str, query: &str, mime: &str) {
    let q = format!("{query}&minzoom=0&maxzoom=0");
    let base = format!("/{family}/WebMercatorQuad");
    let html = get(
        engine,
        &format!("{base}/map.html?{q}"),
        "text/html; charset=utf-8",
    )
    .await;
    let html = std::str::from_utf8(&html).unwrap();
    for marker in [
        "tj.tiles",
        "tj.minzoom",
        "tj.maxzoom",
        "tj.tileSize",
        "OpenStreetMap contributors",
        ".catch(",
        "!r.ok",
    ] {
        assert!(html.contains(marker), "{marker}");
    }
    let url: String = serde_json::from_str(
        html.split_once("fetch(")
            .unwrap()
            .1
            .split_once(").then")
            .unwrap()
            .0,
    )
    .unwrap();
    let tj: Value = serde_json::from_slice(&get(engine, &url, "application/json").await).unwrap();
    assert_eq!((&tj["minzoom"], &tj["maxzoom"]), (&json!(0), &json!(0)));
    if q.contains("tile_scale=2") {
        assert_eq!(tj["tileSize"], 512);
    }
    for tile in tj["tiles"].as_array().unwrap() {
        execute(engine, tile.as_str().unwrap(), "{z}/{x}/{y}", mime).await;
    }
    let list: Value = serde_json::from_slice(
        &get(engine, &format!("/{family}/tiles?{q}"), "application/json").await,
    )
    .unwrap();
    let entry = list["tilesets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ts| ts["id"] == "WebMercatorQuad")
        .unwrap();
    let link = |doc: &Value, rel: &str| {
        doc["links"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["rel"] == rel)
            .unwrap()
            .clone()
    };
    let path = link(entry, "self");
    let doc: Value = serde_json::from_slice(
        &get(engine, path["href"].as_str().unwrap(), "application/json").await,
    )
    .unwrap();
    let scheme = link(&doc, "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme");
    get(engine, scheme["href"].as_str().unwrap(), "application/json").await;
    for ts in [entry, &doc] {
        let item = link(ts, "item");
        assert_eq!(item["type"], mime);
        assert_eq!(item["templated"], true);
        execute(
            engine,
            item["href"].as_str().unwrap(),
            "{tileMatrix}/{tileCol}/{tileRow}",
            mime,
        )
        .await;
    }
    let xml = get(
        engine,
        &format!("{base}/WMTSCapabilities.xml?{q}"),
        "application/xml",
    )
    .await;
    let xml = std::str::from_utf8(&xml).unwrap();
    assert!(!xml.contains('\u{1}'));
    assert!(xml.contains(&format!("<Format>{mime}</Format>")));
    let resource = xml.split_once("<ResourceURL ").unwrap().1;
    assert!(resource.starts_with(&format!("format=\"{mime}\"")));
    let href = resource
        .split_once("template=\"")
        .unwrap()
        .1
        .split('"')
        .next()
        .unwrap()
        .replace("&amp;", "&");
    execute(engine, &href, "{TileMatrix}/{TileCol}/{TileRow}", mime).await;
}

#[tokio::test]
async fn discovery_links_execute_for_all_families() {
    let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));
    let cog = world_cog();
    let bbox = [-180., -85., 180., 85.];
    let item = TempTestFile::write_json(
        "item",
        &json!({
            "type":"Feature", "stac_version":"1.0.0","id":"demo","bbox":bbox,
            "properties":{"datetime":"2025-01-01T00:00:00Z"},
            "assets":{"data":{"href":cog.url(),"type":"image/tiff; application=geotiff"}}
        }),
    );
    let mosaic = TempTestFile::write_json(
        "mosaic",
        &json!({
            "mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":1,"quadkey_zoom":0,
            "bounds":bbox,"tiles":{"":[cog.url()]}
        }),
    );
    let dir = tempfile::tempdir().unwrap();
    let zarr = super::zarr::test_fixtures::write_geo_zarr_v3_grid(
        dir.path(),
        &[-45., 45.],
        &[45., -45.],
        &[1., 2., 3., 4.],
    );
    let mut pm = PmTilesBuilder::new(TileType::Png);
    pm.add_tile(
        0,
        0,
        0,
        cogzilla_tiler::encode_rgba_output(
            256,
            256,
            &vec![255; 256 * 256 * 4],
            OutputFormat::Png,
            true,
        )
        .to_vec(),
    )
    .unwrap();
    let png = TempTestFile::write_bytes("raster", "pmtiles", &pm.build().unwrap());
    for (family, source) in [
        ("cog", cog.url()),
        ("stac", format!("{}&assets=data", item.url())),
        ("mosaicjson", mosaic.url()),
        ("zarr", format!("{zarr}&variable=band")),
        ("pmtiles", png.url()),
    ] {
        round_trip(
            &engine,
            family,
            &format!("url={source}&tile_scale=2&tile_format=png"),
            "image/png",
        )
        .await;
    }
    let mut pm = PmTilesBuilder::new(TileType::Mvt)
        .with_metadata(json!({"name":"a\u{1}&b","vector_layers":[{"id":"a","fields":{}}]}));
    pm.add_tile(0, 0, 0, vec![0x1a, 5, 10, 1, 97, 120, 2])
        .unwrap();
    let mvt = TempTestFile::write_bytes("vector", "pmtiles", &pm.build().unwrap());
    for suffix in ["", "&tile_format=pbf"] {
        round_trip(
            &engine,
            "pmtiles",
            &format!("url={}{suffix}", mvt.url()),
            "application/vnd.mapbox-vector-tile",
        )
        .await;
    }
}

#[tokio::test]
async fn discovery_raster_encoders_and_vector_extractors() {
    let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));
    let cog = world_cog();
    for (ext, mime) in [
        ("jpg", "image/jpeg"),
        ("webp", "image/webp"),
        ("tif", "image/tiff; application=geotiff"),
        ("npy", "application/x-binary"),
        ("f32", "application/octet-stream"),
        ("jxl", "image/jxl"),
        ("avif", "image/avif"),
        ("mvt", "application/vnd.mapbox-vector-tile"),
        ("pbf", "application/vnd.mapbox-vector-tile"),
        ("geojson", "application/geo+json"),
    ] {
        if (ext == "jxl" && !cogzilla_tiler::JXL_ENCODE_ENABLED)
            || (ext == "avif" && !cfg!(feature = "avif-encode"))
        {
            continue;
        }
        let extra = if ext == "pbf" {
            "&algorithm=contours&increment=50"
        } else {
            ""
        };
        round_trip(
            &engine,
            "cog",
            &format!("url={}&tilesize=32&tile_format={ext}{extra}", cog.url()),
            mime,
        )
        .await;
    }
}

#[tokio::test]
async fn coverage_types_and_subset_coordinate_systems() {
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let cog = world_cog();
    let dir = tempfile::tempdir().unwrap();
    let zarr = super::zarr::test_fixtures::write_geo_zarr_v3_grid(
        dir.path(),
        &[-5., 5.],
        &[5., -5.],
        &[1., 2., 3., 4.],
    );
    for (family, src) in [
        ("cog", cog.url()),
        ("zarr", format!("{zarr}&variable=band")),
    ] {
        let uri = format!("/{family}/coverage?url={src}&bbox=-10,-10,10,10&width=16&height=16");
        for (accept, expected, magic) in [
            ("image/tiff", "image/tiff; application=geotiff", &b"II"[..]),
            (
                "image/tiff; application=geotiff",
                "image/tiff; application=geotiff",
                b"II",
            ),
            ("image/png", "image/png", b"\x89PNG"),
            ("application/x-binary", "application/x-binary", b"\x93NUMPY"),
            ("application/x-npy", "application/x-npy", b"\x93NUMPY"),
        ] {
            let (s, h, b) = send_req(
                &engine,
                Method::GET,
                &uri,
                &[("accept", "text/plain"), ("accept", accept)],
                Bytes::new(),
            )
            .await;
            assert_eq!(
                s,
                StatusCode::OK,
                "{uri} {accept} {}",
                String::from_utf8_lossy(&b)
            );
            assert_eq!(h["content-type"], expected, "{family}");
            assert!(b.starts_with(magic));
            assert_eq!(h.get_all("vary").iter().count(), 1);
            let vary = h["vary"]
                .to_str()
                .unwrap()
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>();
            assert!(vary.contains(&"Accept") && vary.contains(&"Host"), "{h:?}");
            if accept != "image/png" {
                assert!(vary.contains(&"Accept-Encoding"));
            }
        }
    }

    let source = format!("url={}&width=8&height=8", cog.url());
    let reference = get(
        &engine,
        &format!("/cog/bbox/0,0,10000000,10000000.npy?{source}&coord_crs=EPSG:3857"),
        "application/x-binary",
    )
    .await;
    for params in [
        "subset=E(0:10000000),N(0:10000000)",
        "subset=x(0:10000000),y(0:10000000)&subset-crs=EPSG:3857&bbox-crs=EPSG:4326",
        "bbox=0,0,10000000,10000000&bbox-crs=EPSG:3857&subset-crs=EPSG:4326",
    ] {
        let b = get(
            &engine,
            &format!("/cog/coverage?{source}&{params}&f=npy"),
            "application/x-binary",
        )
        .await;
        assert_eq!(b, reference, "{params}");
    }
    for params in [
        "subset=Lon(-inf:inf)",
        "subset=Lat(0:inf)",
        "subset=E(NaN:42)",
        "bbox=0,0,1,1&subset=x(0:1)",
    ] {
        let (s, _, _) = send_req(
            &engine,
            Method::GET,
            &format!("/cog/coverage?{source}&{params}"),
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{params}");
    }
    let nad = TempTestFile::write_geotiff(
        "nad83",
        4269,
        [-100., 36., -99., 37.],
        1,
        SampleType::Float32,
        &[1.; 16],
        4,
        4,
    );
    for (file, axes, unit) in [(&nad, ["Lon", "Lat"], "deg"), (&cog, ["E", "N"], "m")] {
        let domain: Value = serde_json::from_slice(
            &get(
                &engine,
                &format!("/cog/coverage/domainset?url={}", file.url()),
                "application/json",
            )
            .await,
        )
        .unwrap();
        let grid = &domain["generalGrid"];
        assert_eq!(grid["axisLabels"], json!(axes), "{domain}");
        assert!(
            grid["axis"]
                .as_array()
                .unwrap()
                .iter()
                .all(|a| a["uomLabel"] == unit)
        );
    }
}

#[tokio::test]
async fn viewer_validation_and_render_parameters() {
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    for family in ["cog", "stac", "mosaicjson"] {
        let (s, _, _) = send_req(
            &engine,
            Method::GET,
            &format!("/{family}/Bogus/map.html"),
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{family}");
        let html = get(
            &engine,
            &format!("/{family}/map.html"),
            "text/html; charset=utf-8",
        )
        .await;
        assert!(
            std::str::from_utf8(&html)
                .unwrap()
                .contains("tilejson.json\")"),
            "{family}"
        );
    }
    for param in [
        "decode_times=bad",
        "show_times=bad",
        "show_times",
        "decode_times=",
    ] {
        let (s, _, b) = send_req(
            &engine,
            Method::GET,
            &format!("/zarr/info?{param}"),
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{param}");
        assert!(String::from_utf8_lossy(&b).contains("boolean"));
    }
    for family in ["cog", "zarr"] {
        for increment in ["1e-50", "1e50"] {
            let (s, _, b) = send_req(
                &engine,
                Method::GET,
                &format!("/{family}/tiles/0/0/0.png?algorithm=contours&increment={increment}"),
                &[],
                Bytes::new(),
            )
            .await;
            assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
            assert!(String::from_utf8_lossy(&b).contains("increment"));
        }
    }
    let cog = world_cog();
    let base = format!(
        "/cog/tiles/0/0/0.png?url={}&algorithm=shaded_relief",
        cog.url()
    );
    let scalar = get(
        &engine,
        &format!("{base}&minz=%31%30%30&maxz=500"),
        "image/png",
    )
    .await;
    let object = get(
        &engine,
        &format!("{base}&algorithm_params=%7B%22minz%22:100,%22maxz%22:500%7D"),
        "image/png",
    )
    .await;
    assert_eq!(scalar, object);
    assert_ne!(scalar, get(&engine, &base, "image/png").await);
    let body = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[-45.,-45.],[45.,-45.],[45.,45.],[-45.,45.],[-45.,-45.]]]}}).to_string();
    let (s, h, b) = send_req(
        &engine,
        Method::POST,
        &format!("/cog/statistics?url={}", cog.url()),
        &[
            ("content-type", "application/geo+json"),
            ("accept", "text/plain"),
            ("accept", "application/x-ndjson"),
        ],
        body,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert_eq!(h["content-type"], "application/x-ndjson");
}

#[cfg(feature = "pgstac")]
#[tokio::test]
async fn cached_openapi_matches_the_merged_document_on_both_routes() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let mut spec: Value = serde_json::from_slice(&crate::openapi::openapi_json_bytes()).unwrap();
    let Value::Object(extra) = super::pgstac::openapi_paths() else {
        panic!("expected pgSTAC paths");
    };
    spec["paths"].as_object_mut().unwrap().extend(extra);
    let expected = spec.to_string();
    for (uri, ct) in [
        ("/openapi.json", "application/json"),
        ("/api", "application/vnd.oai.openapi+json;version=3.1"),
    ] {
        let bytes = get(&engine, uri, ct).await;
        assert!(
            bytes == expected.as_bytes(),
            "OpenAPI bytes changed at {uri}"
        );
    }
}
