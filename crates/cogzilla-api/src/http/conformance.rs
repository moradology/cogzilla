//! Offline parameterized cross-route HTTP conformance matrix (#3308).
//!
//! Exercises shared semantic invariants across `{COG, STAC, MosaicJSON, Zarr}` without
//! external network or PostgreSQL dependencies, and enforces non-vacuous execution counters
//! per source family so no source adapter can silently drift or disappear from the matrix.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::SampleType;
use hyper::{Method, StatusCode};
use serde_json::json;

use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, send_req};
use crate::http::zarr::test_fixtures::write_geo_zarr_v3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceFamily {
    Cog,
    Stac,
    MosaicJson,
    Zarr,
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(Default::default()))
}

fn make_stac_item(cog_url: &str, bbox: [f64; 4]) -> TempTestFile {
    let [w, s, e, n] = bbox;
    TempTestFile::write_json(
        "conformance_stac",
        &json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "conformance-item",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
            },
            "bbox": [w, s, e, n],
            "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "links": [],
            "assets": {
                "data": {
                    "href": cog_url,
                    "type": "image/tiff; application=geotiff"
                }
            }
        }),
    )
}

fn make_mosaicjson(urls: &[String], bbox: [f64; 4]) -> TempTestFile {
    TempTestFile::write_json(
        "conformance_mosaic",
        &json!({
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 18,
            "quadkey_zoom": 0,
            "bounds": bbox,
            "tiles": { "": urls }
        }),
    )
}

fn percent_encode_param(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[tokio::test]
async fn cross_route_source_family_matrix_3308() {
    let engine = test_engine();
    let bbox = [0.0, 0.0, 10.0, 10.0];
    let vals: Vec<f64> = (0..16).map(|i| 10.0 + i as f64).collect();
    let cog = TempTestFile::write_geotiff(
        "conformance_cog",
        4326,
        bbox,
        1,
        SampleType::Float32,
        &vals,
        4,
        4,
    );
    let stac = make_stac_item(&cog.url(), bbox);
    let mosaic = make_mosaicjson(&[cog.url()], bbox);

    let zarr_dir =
        std::env::temp_dir().join(format!("cogzilla_conformance_zarr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&zarr_dir);
    std::fs::create_dir_all(&zarr_dir).expect("create zarr temp dir");
    let zarr_vals: [f32; 16] = std::array::from_fn(|i| 10.0 + i as f32);
    let zarr_url = write_geo_zarr_v3(&zarr_dir, &zarr_vals);

    let cog_enc = percent_encode_param(&cog.url());
    let stac_enc = percent_encode_param(&stac.url());
    let mosaic_enc = percent_encode_param(&mosaic.url());
    let zarr_enc = percent_encode_param(&zarr_url);

    let cases: &[(SourceFamily, &str, String)] = &[
        // Info across all 4 source families
        (
            SourceFamily::Cog,
            "info",
            format!("/cog/info?url={cog_enc}"),
        ),
        (
            SourceFamily::Stac,
            "info",
            format!("/stac/info?url={stac_enc}&assets=data"),
        ),
        (
            SourceFamily::MosaicJson,
            "info",
            format!("/mosaicjson/info?url={mosaic_enc}"),
        ),
        (
            SourceFamily::Zarr,
            "info",
            format!("/zarr/info?url={zarr_enc}&variable=band"),
        ),
        // Bbox NPY (return_mask=true & return_mask=false) across all 4 source families
        (
            SourceFamily::Cog,
            "bbox_mask",
            format!("/cog/bbox/0,0,4,4/4x4.npy?url={cog_enc}&return_mask=true"),
        ),
        (
            SourceFamily::Cog,
            "bbox_nomask",
            format!("/cog/bbox/0,0,4,4/4x4.npy?url={cog_enc}&return_mask=false"),
        ),
        (
            SourceFamily::Stac,
            "bbox_mask",
            format!("/stac/bbox/0,0,4,4/4x4.npy?url={stac_enc}&assets=data&return_mask=true"),
        ),
        (
            SourceFamily::Stac,
            "bbox_nomask",
            format!("/stac/bbox/0,0,4,4/4x4.npy?url={stac_enc}&assets=data&return_mask=false"),
        ),
        (
            SourceFamily::MosaicJson,
            "bbox_mask",
            format!("/mosaicjson/bbox/0,0,4,4/4x4.npy?url={mosaic_enc}&return_mask=true"),
        ),
        (
            SourceFamily::MosaicJson,
            "bbox_nomask",
            format!("/mosaicjson/bbox/0,0,4,4/4x4.npy?url={mosaic_enc}&return_mask=false"),
        ),
        (
            SourceFamily::Zarr,
            "bbox_mask",
            format!("/zarr/bbox/0,0,4,4/4x4.npy?url={zarr_enc}&variable=band&return_mask=true"),
        ),
        (
            SourceFamily::Zarr,
            "bbox_nomask",
            format!("/zarr/bbox/0,0,4,4/4x4.npy?url={zarr_enc}&variable=band&return_mask=false"),
        ),
        // Point readout across all 4 source families
        (
            SourceFamily::Cog,
            "point",
            format!("/cog/point/2,2?url={cog_enc}"),
        ),
        (
            SourceFamily::Stac,
            "point",
            format!("/stac/point/2,2?url={stac_enc}&assets=data"),
        ),
        (
            SourceFamily::MosaicJson,
            "point",
            format!("/mosaicjson/point/2,2?url={mosaic_enc}"),
        ),
        (
            SourceFamily::Zarr,
            "point",
            format!("/zarr/point/2,2?url={zarr_enc}&variable=band"),
        ),
    ];

    let mut executed = [0usize; 4];
    for (family, route, uri) in cases {
        let (status, _, body) = send_req(&engine, Method::GET, uri, &[], Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "source {family:?} {route} failed ({uri}): {}",
            String::from_utf8_lossy(&body)
        );
        if *route == "bbox_mask" || *route == "bbox_nomask" {
            assert_eq!(
                &body[..6],
                b"\x93NUMPY",
                "source {family:?} {route} must return valid NPY"
            );
            let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
            let hdr = std::str::from_utf8(&body[10..10 + hdr_len]).expect("utf8 npy header");
            let want_shape = if *route == "bbox_mask" {
                "(2, 4, 4)"
            } else {
                "(1, 4, 4)"
            };
            assert!(
                hdr.contains(want_shape),
                "source {family:?} {route} expected shape {want_shape}, got {hdr}"
            );
        } else if *route == "point" {
            let doc: serde_json::Value = serde_json::from_slice(&body)
                .unwrap_or_else(|e| panic!("source {family:?} point invalid JSON: {e}"));
            let first = doc["values"]
                .as_array()
                .or_else(|| doc["assets"].as_array()?.first()?["values"].as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_f64());
            assert!(
                first.is_some_and(|v| (10.0..=25.0).contains(&v)),
                "source {family:?} point expected sample in [10, 25], got {doc}"
            );
        }
        let idx = match family {
            SourceFamily::Cog => 0,
            SourceFamily::Stac => 1,
            SourceFamily::MosaicJson => 2,
            SourceFamily::Zarr => 3,
        };
        executed[idx] += 1;
    }

    // Non-vacuous execution gate: every source family must execute all 4 matrix routes.
    assert!(
        executed.iter().all(|&n| n == 4),
        "all 4 source families must execute 4 routes in conformance matrix, got {executed:?}"
    );

    let _ = std::fs::remove_dir_all(&zarr_dir);
}

#[tokio::test]
async fn mosaicjson_mean_terrarium_composites_elevations_before_rgb_encoding_3294() {
    let engine = test_engine();
    let bbox = [0.0, 0.0, 10.0, 10.0];
    // Scene A = 200.0 m, Scene B = 468.72 m -> true mean = 334.36 m (crosses 256 m red channel boundary).
    let scene_a = TempTestFile::write_geotiff(
        "conformance_dem_a",
        4326,
        bbox,
        1,
        SampleType::Float32,
        &[200.0; 16],
        4,
        4,
    );
    let scene_b = TempTestFile::write_geotiff(
        "conformance_dem_b",
        4326,
        bbox,
        1,
        SampleType::Float32,
        &[468.72; 16],
        4,
        4,
    );
    let mosaic = make_mosaicjson(&[scene_a.url(), scene_b.url()], bbox);

    let uri_npy = format!(
        "/mosaicjson/bbox/0,0,10,10/4x4.npy?url={}&algorithm=terrarium&pixel_selection=mean",
        percent_encode_param(&mosaic.url())
    );
    let (status, _, body) = send_req(&engine, Method::GET, &uri_npy, &[], Bytes::new()).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "mosaicjson mean terrarium .npy failed: {}",
        String::from_utf8_lossy(&body)
    );
    // Parse NPY v1.0 header to read exact UInt8 [R, G, B, mask] bands (4, 4, 4) = 64 bytes.
    assert_eq!(&body[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
    let payload = &body[10 + hdr_len..];
    let px = 4 * 4;
    assert_eq!(payload.len(), 4 * px, "expected 4x4x4 u8 terrarium NPY");
    let (r, g, b) = (payload[0], payload[px], payload[2 * px]);
    // 334.36 m -> (334.36 + 32768) = 33102.36 -> R=129, G=78, B=92/93 (NOT 128, 129, 92!).
    let decoded_m = (f64::from(r) * 256.0 + f64::from(g) + f64::from(b) / 256.0) - 32768.0;
    assert!(
        (decoded_m - 334.36).abs() < 0.05,
        "expected ~334.36 m from post-composite terrarium (#3294), got {decoded_m:.2} m (RGB=[{r},{g},{b}])"
    );

    // Also verify PNG returns 200 with valid PNG signature.
    let uri_png = format!(
        "/mosaicjson/bbox/0,0,10,10/4x4.png?url={}&algorithm=terrarium&pixel_selection=mean",
        percent_encode_param(&mosaic.url())
    );
    let (status_png, _, body_png) =
        send_req(&engine, Method::GET, &uri_png, &[], Bytes::new()).await;
    assert_eq!(status_png, StatusCode::OK);
    assert_eq!(&body_png[..8], b"\x89PNG\r\n\x1a\n");
}

#[tokio::test]
async fn zarr_bbox_algorithms_emit_uint8_and_support_cast_and_reductions_3297() {
    let engine = test_engine();
    let zarr_dir = std::env::temp_dir().join(format!(
        "cogzilla_conformance_zarr_alg_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&zarr_dir);
    std::fs::create_dir_all(&zarr_dir).expect("create zarr temp dir");
    let zarr_vals: [f32; 16] = [843.04_f32; 16];
    let zarr_url = write_geo_zarr_v3(&zarr_dir, &zarr_vals);
    let enc_url = percent_encode_param(&zarr_url);

    // #3297: floor/ceil/cast emit uint8 |u1 with NumPy wrapping (843.04 -> floor=75, ceil=76, cast=75).
    for (alg, expected) in [("floor", 75u8), ("ceil", 76u8), ("cast", 75u8)] {
        let uri = format!("/zarr/bbox/0,0,4,4/4x4.npy?url={enc_url}&variable=band&algorithm={alg}");
        let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "zarr algorithm={alg} failed: {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(&body[..6], b"\x93NUMPY");
        let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
        let hdr = std::str::from_utf8(&body[10..10 + hdr_len]).expect("utf8 npy header");
        assert!(
            hdr.contains("|u1"),
            "algorithm={alg} must emit uint8: {hdr}"
        );
        let payload = &body[10 + hdr_len..];
        assert_eq!(
            payload[0], expected,
            "algorithm={alg} wrapped value mismatch"
        );
    }

    // #3297: min/max/mean/sum are accepted on single-band Zarr (200 OK).
    for alg in ["min", "max", "mean", "sum"] {
        let uri = format!("/zarr/bbox/0,0,4,4/4x4.npy?url={enc_url}&variable=band&algorithm={alg}");
        let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "zarr algorithm={alg} failed: {}",
            String::from_utf8_lossy(&body)
        );
    }

    let _ = std::fs::remove_dir_all(&zarr_dir);
}

#[tokio::test]
async fn cross_route_dtype_dst_crs_and_max_size_matrix_3308() {
    let engine = test_engine();
    let bbox = [0.0, 0.0, 10.0, 10.0];
    let vals: Vec<f64> = (0..16).map(|i| 10.0 + i as f64).collect();
    let mut executed = 0usize;

    for (tag, dtype, npy_descr) in [
        ("u8", SampleType::Uint8, "|u1"),
        ("i16", SampleType::Int16, "<i2"),
        ("f32", SampleType::Float32, "<f4"),
        ("f64", SampleType::Float64, "<f8"),
    ] {
        let cog = TempTestFile::write_geotiff(
            &format!("conformance_{tag}"),
            4326,
            bbox,
            1,
            dtype,
            &vals,
            4,
            4,
        );
        let stac = make_stac_item(&cog.url(), bbox);
        let mosaic = make_mosaicjson(&[cog.url()], bbox);
        let cog_enc = percent_encode_param(&cog.url());
        let stac_enc = percent_encode_param(&stac.url());
        let mosaic_enc = percent_encode_param(&mosaic.url());

        for (label, uri) in [
            (
                "cog",
                format!("/cog/bbox/0,0,10,10.npy?url={cog_enc}&dst_crs=EPSG:3857&max_size=2"),
            ),
            (
                "stac",
                format!(
                    "/stac/bbox/0,0,10,10.npy?url={stac_enc}&assets=data&dst_crs=EPSG:3857&max_size=2"
                ),
            ),
            (
                "mosaic",
                format!(
                    "/mosaicjson/bbox/0,0,10,10.npy?url={mosaic_enc}&dst_crs=EPSG:3857&max_size=2"
                ),
            ),
        ] {
            let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{label} {tag} dst_crs+max_size failed: {}",
                String::from_utf8_lossy(&body)
            );
            assert_eq!(&body[..6], b"\x93NUMPY");
            let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
            let hdr = std::str::from_utf8(&body[10..10 + hdr_len]).expect("utf8 npy header");
            assert!(
                hdr.contains("(2, 2, 2)"),
                "{label} {tag} expected max_size=2 shape (2, 2, 2), got {hdr}"
            );
            // COG & STAC preserve native dtype on NPY; MosaicJSON normalizes to f32/native.
            if label != "mosaic" {
                assert!(
                    hdr.contains(npy_descr),
                    "{label} {tag} expected dtype {npy_descr}, got {hdr}"
                );
            }
            executed += 1;
        }
    }
    assert_eq!(executed, 12, "all 4 dtypes x 3 raster routes must execute");
}
