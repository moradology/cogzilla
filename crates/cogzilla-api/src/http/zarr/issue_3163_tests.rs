//! #3163: exotic Zarr dtypes (`complex128`, `float16`, `int64`, `uint64`) over HTTP.

use super::test_fixtures::{TempDirGuard, make_temp_dir};
use super::tests::{zarr_get, zarr_req};
use bytes::Bytes;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;

/// Pixel centers of the 2×2 fixture are at `x, y ∈ {0.5, 1.5}`.
const POLYGON: &str =
    r#"{"type":"Polygon","coordinates":[[[0.0,0.0],[2.0,0.0],[2.0,2.0],[0.0,2.0],[0.0,0.0]]]}"#;

fn store(format: ZarrFixtureBuilder, dtype: &str, chunk: Vec<u8>) -> (TempDirGuard, String) {
    store_with(format, dtype, chunk, json!({}))
}

fn store_with(
    format: ZarrFixtureBuilder,
    dtype: &str,
    chunk: Vec<u8>,
    attrs: Value,
) -> (TempDirGuard, String) {
    let dir = make_temp_dir("issue_3163");
    format
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}))
        .coord_f64("x", &[0.5, 1.5], json!({}))
        .coord_f64("y", &[1.5, 0.5], json!({}))
        .array_meta(
            "band",
            &[2, 2],
            &[2, 2],
            dtype,
            &["y", "x"],
            Value::Null,
            attrs,
        )
        .chunk("band", &[0, 0], chunk)
        .write_to_dir(&dir.0);
    let url = dir.0.to_string_lossy().to_string();
    (dir, url)
}

fn complex_le(re: f64, im: f64) -> Vec<u8> {
    [re.to_le_bytes(), im.to_le_bytes()].concat().repeat(4)
}

fn complex128(re: f64, im: f64) -> (TempDirGuard, String) {
    store(ZarrFixtureBuilder::v3(), "complex128", complex_le(re, im))
}

fn engine() -> Arc<crate::TileEngine> {
    Arc::new(crate::TileEngine::new(4 * 1024 * 1024))
}

async fn get_ok(engine: &Arc<crate::TileEngine>, uri: &str) -> Bytes {
    let (status, _, body) = zarr_get(engine, uri).await;
    let msg = String::from_utf8_lossy(&body);
    assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
    body
}

async fn post_ok(engine: &Arc<crate::TileEngine>, uri: &str, body: &'static str) -> Value {
    let body = Bytes::from_static(body.as_bytes());
    let (status, _, body) = zarr_req(engine, Method::POST, uri, None, body).await;
    let msg = String::from_utf8_lossy(&body);
    assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
    serde_json::from_slice(&body).unwrap()
}

/// `(descr, values)` of every plane of an `.npy`, the mask plane last.
fn npy(bytes: &[u8]) -> (String, Vec<f64>) {
    let header = cogzilla_raster::parse_npy_header(bytes).unwrap();
    let descr = header.descr.to_string();
    let start = bytes.iter().position(|&b| b == b'\n').unwrap() + 1;
    let body = &bytes[start..];
    let values = match descr.as_str() {
        "<f4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect(),
        "<f8" => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect(),
        other => panic!("unexpected dtype {other}"),
    };
    (descr, values)
}

/// Read a GeoTIFF response back through `/cog/preview.npy`.
async fn tif_as_npy(engine: &Arc<crate::TileEngine>, tif: &[u8]) -> (String, Vec<f64>) {
    let dir = make_temp_dir("issue_3163_tif");
    let path = dir.0.join("out.tif");
    std::fs::write(&path, tif).unwrap();
    let uri = format!("/cog/preview.npy?url={}&resampling=nearest", path.display());
    npy(&get_ok(engine, &uri).await)
}

/// The stats object of `b1`, wherever the response nests it.
fn b1(doc: &Value) -> &Value {
    [
        "/b1",
        "/properties/statistics/b1",
        "/features/0/properties/statistics/b1",
    ]
    .iter()
    .find_map(|p| doc.pointer(p))
    .unwrap_or_else(|| panic!("no b1 in {doc}"))
}

const ARRAY_ROUTES: [&str; 3] = [
    "/zarr/bbox/0,0,2,2/2x2",
    "/zarr/preview/2x2",
    "/zarr/tiles/WebMercatorQuad/8/128/127",
];

fn alphas(rgba: &[u8]) -> Vec<bool> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[3] == 255)
        .collect()
}

#[tokio::test]
async fn complex128_arrays_honor_complex_mode() {
    let engine = engine();
    let (_dir, url) = complex128(3.0, 4.0);
    let v2_be = [3.0_f64.to_be_bytes(), 4.0_f64.to_be_bytes()]
        .concat()
        .repeat(4);
    let (_dir2, url_v2) = store(ZarrFixtureBuilder::v2(), ">c16", v2_be);
    for url in [&url, &url_v2] {
        for (query, want) in [
            ("", 5.0),
            ("&complex_mode=amplitude", 5.0),
            ("&complex_mode=imag", 4.0),
            ("&complex_mode=real", 3.0),
            ("&complex_mode=intensity", 25.0),
        ] {
            for route in ARRAY_ROUTES {
                let q = format!("url={url}&variable=band&resampling=nearest{query}");
                let (descr, values) = npy(&get_ok(&engine, &format!("{route}.npy?{q}")).await);
                assert_eq!(descr, "<f8", "{route} {query}");
                assert_eq!(values[0], want, "{route} {query}");
                let tif = get_ok(&engine, &format!("{route}.tif?{q}")).await;
                let (_, values) = tif_as_npy(&engine, &tif).await;
                assert_eq!(values[0], want, "{route} tif {query}");
            }
        }
    }
}

#[tokio::test]
async fn complex128_db_of_zero_is_masked() {
    let engine = engine();
    let (_dir, url) = complex128(0.0, 0.0);
    let q = format!("url={url}&variable=band&resampling=nearest&complex_mode=db");
    for route in ARRAY_ROUTES {
        let (_, values) = npy(&get_ok(&engine, &format!("{route}.npy?{q}")).await);
        let n = values.len() / 2;
        assert!(values[0].is_nan(), "{route}");
        assert!(values[n] < 0.0, "{route} mask");
    }
    let doc: Value =
        serde_json::from_slice(&get_ok(&engine, &format!("/zarr/statistics?{q}")).await).unwrap();
    assert_eq!(b1(&doc)["valid_pixels"], 0, "{doc}");
    let doc = post_ok(&engine, &format!("/zarr/statistics?{q}"), POLYGON).await;
    assert_eq!(b1(&doc)["valid_pixels"].as_f64(), Some(0.0), "{doc}");
}

#[tokio::test]
async fn statistics_honor_complex_mode_in_f64() {
    let engine = engine();
    let (_c64, url64) = store(
        ZarrFixtureBuilder::v3(),
        "complex64",
        [3.0_f32.to_le_bytes(), 4.0_f32.to_le_bytes()]
            .concat()
            .repeat(4),
    );
    let (_c128, url128) = complex128(3.0, 4.0);
    let (_wide, wide) = complex128(1e40, 4.0);
    let cases = [
        (&url64, "", 5.0),
        (&url64, "&complex_mode=imag", 4.0),
        (&url64, "&complex_mode=intensity", 25.0),
        (&url128, "", 5.0),
        (&url128, "&complex_mode=imag", 4.0),
        (&url128, "&complex_mode=intensity", 25.0),
        (&url128, "&complex_mode=imag&expression=b1*2", 8.0),
        (&wide, "&complex_mode=imag", 4.0),
        (&wide, "&complex_mode=db", 800.0),
    ];
    for (url, query, want) in cases {
        let uri = format!("/zarr/statistics?url={url}&variable=band{query}");
        let whole: Value = serde_json::from_slice(&get_ok(&engine, &uri).await).unwrap();
        assert_eq!(
            b1(&whole)["mean"].as_f64(),
            Some(want),
            "GET {query}: {whole}"
        );
        for grid in ["", "&width=2&height=2&resampling=nearest"] {
            let doc = post_ok(&engine, &format!("{uri}{grid}"), POLYGON).await;
            let mean = b1(&doc)["mean"].as_f64().unwrap();
            assert!((mean - want).abs() < 1e-9, "POST {query}{grid}: {doc}");
        }
    }
    let uri = format!("/zarr/statistics?url={url128}&variable=band&complex_mode=nope");
    assert_eq!(
        zarr_get(&engine, &uri).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn complex128_point_samples_stay_in_f64() {
    let engine = engine();
    for (re, im, mode, want) in [
        (1e40, 4.0, "imag", 4.0),
        (1e40, 4.0, "db", 800.0),
        (1e-60, 0.0, "db", -1200.0),
    ] {
        let (_dir, url) = complex128(re, im);
        let q = format!("url={url}&variable=band&complex_mode={mode}");
        let doc: Value =
            serde_json::from_slice(&get_ok(&engine, &format!("/zarr/point/0.5,1.5?{q}")).await)
                .unwrap();
        assert_eq!(doc["values"][0].as_f64(), Some(want), "{mode}: {doc}");
        let doc: Value = serde_json::from_slice(
            &get_ok(&engine, &format!("/zarr/point/0.5,1.5?{q}&expression=b1*2")).await,
        )
        .unwrap();
        assert_eq!(doc["values"][0].as_f64(), Some(want * 2.0), "{mode}: {doc}");

        let points = r#"{"type":"MultiPoint","coordinates":[[0.5,1.5]]}"#;
        let doc = post_ok(
            &engine,
            &format!("/zarr/points?{q}&resampling=nearest"),
            points,
        )
        .await;
        assert_eq!(
            doc["values"][0][0].as_f64(),
            Some(want),
            "points {mode}: {doc}"
        );
        let line = r#"{"type":"LineString","coordinates":[[0.5,1.5],[1.5,1.5]]}"#;
        let doc = post_ok(
            &engine,
            &format!("/zarr/profile?{q}&resampling=nearest"),
            line,
        )
        .await;
        assert_eq!(
            doc["values"][0][0].as_f64(),
            Some(want),
            "profile {mode}: {doc}"
        );
    }
}

#[tokio::test]
async fn infinities_are_masked_in_every_array_and_image() {
    let engine = engine();
    // half::f16 bits of [+Inf, -Inf, NaN, 1].
    let f16: Vec<u8> = [0x7C00_u16, 0xFC00, 0x7E00, 0x3C00]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f64s: Vec<u8> = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for (dtype, chunk) in [("float16", f16), ("float64", f64s)] {
        let (_dir, url) = store(ZarrFixtureBuilder::v3(), dtype, chunk);
        let q = format!("url={url}&variable=band&resampling=nearest");
        for route in &ARRAY_ROUTES[..2] {
            let (_, values) = npy(&get_ok(&engine, &format!("{route}.npy?{q}")).await);
            let (data, mask) = values.split_at(4);
            assert!(
                data[..3].iter().all(|v| v.is_nan()),
                "{dtype} {route}: {data:?}"
            );
            assert_eq!(data[3], 1.0, "{dtype} {route}");
            assert_eq!(
                mask.iter().map(|&m| m > 0.0).collect::<Vec<_>>(),
                [false, false, false, true],
                "{dtype} {route}"
            );
            let tif = get_ok(&engine, &format!("{route}.tif?{q}")).await;
            let (_, values) = tif_as_npy(&engine, &tif).await;
            assert_eq!(
                values[4..].iter().map(|&m| m > 0.0).collect::<Vec<_>>(),
                [false, false, false, true],
                "{dtype} {route} tif"
            );
            let png = get_ok(&engine, &format!("{route}.png?{q}&rescale=0,2")).await;
            let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
            assert_eq!(
                alphas(&rgba),
                [false, false, false, true],
                "{dtype} {route} png"
            );
        }
        let reader = engine
            .tiler
            .open_zarr(&url, Some("band"), None, &Default::default())
            .await
            .unwrap();
        let geobox = cogzilla_tiler::GeoBox::from_bbox(
            [0.0, 0.0, 2.0, 2.0],
            cogzilla_tiler::CrsModel::WGS84,
            2,
            2,
        )
        .unwrap();
        let raster =
            cogzilla_tiler::DatasetReader::read(reader.as_ref(), &geobox, &Default::default())
                .await
                .unwrap();
        let mask = raster.mask().to_alpha_vec(4);
        assert_eq!(
            mask.iter().map(|&m| m > 0).collect::<Vec<_>>(),
            [false, false, false, true],
            "{dtype} reader"
        );
        // The 256×256 tile: its `.npy`, `.tif` and PNG show the same pixels.
        let tile = ARRAY_ROUTES[2];
        let (_, values) = npy(&get_ok(&engine, &format!("{tile}.npy?{q}")).await);
        let (data, mask) = values.split_at(256 * 256);
        assert!(data.iter().all(|v| !v.is_infinite()), "{dtype} tile");
        let tif = get_ok(&engine, &format!("{tile}.tif?{q}")).await;
        let (_, tif) = tif_as_npy(&engine, &tif).await;
        let (tif_data, tif_mask) = tif.split_at(256 * 256);
        for (&v, &m) in tif_data.iter().zip(tif_mask) {
            assert!(!v.is_infinite(), "{dtype} tile tif");
            assert_eq!(v == 1.0, m > 0.0, "{dtype} tile tif");
        }
        let png = get_ok(&engine, &format!("{tile}.png?{q}&rescale=0,2")).await;
        let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        assert_eq!((w, h), (256, 256));
        for ((&v, &m), px) in data.iter().zip(mask).zip(rgba.as_chunks::<4>().0) {
            assert_eq!(v == 1.0, m > 0.0, "{dtype} tile npy");
            assert_eq!(v == 1.0, px[3] == 255, "{dtype} tile png");
        }
    }
}

#[tokio::test]
async fn int64_statistics_keep_values_above_2_pow_53() {
    let engine = engine();
    let base = 1_u64 << 53;
    let chunk: Vec<u8> = [base, base + 1, base, base + 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let want = json!({ (base.to_string()): 2, ((base + 1).to_string()): 2 });
    for dtype in ["int64", "uint64"] {
        let (_dir, url) = store(ZarrFixtureBuilder::v3(), dtype, chunk.clone());
        let uri = format!("/zarr/statistics?url={url}&variable=band&categorical=true");
        let whole: Value = serde_json::from_slice(&get_ok(&engine, &uri).await).unwrap();
        let polygon = post_ok(&engine, &uri, POLYGON).await;
        let grid = format!("{uri}&width=2&height=2&resampling=nearest");
        let sampled = post_ok(&engine, &grid, POLYGON).await;
        for (label, doc) in [("GET", &whole), ("POST", &polygon), ("sampled", &sampled)] {
            let st = b1(doc);
            assert_eq!(st["unique"].as_f64(), Some(2.0), "{dtype} {label}: {st}");
            assert_eq!(st["std"].as_f64(), Some(0.5), "{dtype} {label}: {st}");
            let categories: Vec<_> = st["categories"].as_object().unwrap().iter().collect();
            assert_eq!(categories.len(), 2, "{dtype} {label}: {st}");
            for (key, count) in categories {
                assert_eq!(count.as_f64(), want[key].as_f64(), "{dtype} {label}: {st}");
            }
        }
        // Library statistics of the opened asset, which sample a `max_size` grid.
        let reader = engine
            .tiler
            .open_zarr(&url, Some("band"), None, &Default::default())
            .await
            .unwrap();
        let stats = cogzilla_tiler::DatasetReader::statistics(reader.as_ref(), &Default::default())
            .await
            .unwrap();
        assert_eq!(stats.bands["b1"].std, Some(0.5), "{dtype} library");
    }
}

/// GET, native-window polygon and sampled-grid polygon statistics.
async fn every_statistics(engine: &Arc<crate::TileEngine>, uri: &str) -> [(String, Value); 3] {
    let get: Value = serde_json::from_slice(&get_ok(engine, uri).await).unwrap();
    let native = post_ok(engine, uri, POLYGON).await;
    let grid = format!("{uri}&width=2&height=2&resampling=nearest");
    let sampled = post_ok(engine, &grid, POLYGON).await;
    [("GET", get), ("POST", native), ("sampled POST", sampled)]
        .map(|(label, doc)| (format!("{label} {uri}: {doc}"), b1(&doc).clone()))
}

#[tokio::test]
async fn complex128_expression_statistics_stay_in_f64() {
    let engine = engine();
    for (re, im, query, want) in [
        (1e40, 4.0, "complex_mode=real&expression=b1", 1e40),
        (1e40, 4.0, "complex_mode=intensity&expression=b1", 1e80),
        (1e-60, 0.0, "complex_mode=real&expression=b1*2", 2e-60),
    ] {
        let (_dir, url) = complex128(re, im);
        let uri = format!("/zarr/statistics?url={url}&variable=band&{query}");
        for (label, st) in every_statistics(&engine, &uri).await {
            for key in ["min", "max", "mean"] {
                let got = st[key].as_f64().unwrap();
                assert!((got / want - 1.0).abs() < 1e-12, "{key} {label}");
            }
        }
    }
}

#[tokio::test]
async fn omitted_complex_mode_resamples_like_amplitude() {
    let engine = engine();
    // Columns are +1 and -1, so the midpoint cancels in Cartesian space.
    let chunk: Vec<u8> = [1.0_f64, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (_dir, url) = store(ZarrFixtureBuilder::v3(), "complex128", chunk);
    let (_scaled, scaled) = store_with(
        ZarrFixtureBuilder::v3(),
        "complex128",
        complex_le(3.0, 4.0),
        json!({"scale_factor": 2.0, "add_offset": 1.0}),
    );
    let holed: Vec<u8> = [3.0, 4.0, f64::NAN, f64::NAN, 3.0, 4.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (_holed, holed) = store(ZarrFixtureBuilder::v3(), "complex128", holed);
    let point = r#"{"type":"MultiPoint","coordinates":[[1.0,1.5]]}"#;
    let line = r#"{"type":"LineString","coordinates":[[1.0,1.5],[1.0,0.5]]}"#;
    for (url, query, want) in [
        (&url, "", 0.0),
        (&scaled, "&unscale=true", 7.0_f64.hypot(8.0)),
        (&scaled, "&unscale=true&nodata=-1", 7.0_f64.hypot(8.0)),
        // The NaN sample drops out of the stencil, leaving its 3+4j neighbor.
        (&holed, "", 5.0),
    ] {
        for mode in ["", "&complex_mode=amplitude"] {
            let q = format!("url={url}&variable=band&resampling=bilinear{query}{mode}");
            for (route, body) in [("points", point), ("profile", line)] {
                let doc = post_ok(&engine, &format!("/zarr/{route}?{q}"), body).await;
                let got = doc["values"][0][0].as_f64();
                assert_eq!(got, Some(want), "{route} {q}: {doc}");
            }
            // One destination pixel, centered between the four source pixels.
            let uri = format!("/zarr/statistics?{q}&width=1&height=1");
            let doc = post_ok(&engine, &uri, POLYGON).await;
            assert_eq!(b1(&doc)["mean"].as_f64(), Some(want), "{q}: {doc}");
        }
    }
}

#[tokio::test]
async fn coherence_is_rejected_on_every_sampling_route() {
    let engine = engine();
    let (_dir, url) = complex128(3.0, 4.0);
    let q = format!("url={url}&variable=band&complex_mode=coherence");
    for uri in [
        format!("/zarr/point/0.5,1.5?{q}"),
        format!("/zarr/statistics?{q}"),
    ] {
        assert_eq!(
            zarr_get(&engine, &uri).await.0,
            StatusCode::BAD_REQUEST,
            "{uri}"
        );
    }
    for (route, body) in [
        (
            "points",
            r#"{"type":"MultiPoint","coordinates":[[0.5,1.5]]}"#,
        ),
        (
            "profile",
            r#"{"type":"LineString","coordinates":[[0.5,1.5],[1.5,1.5]]}"#,
        ),
        ("statistics", POLYGON),
    ] {
        let uri = format!("/zarr/{route}?{q}");
        let body = Bytes::from_static(body.as_bytes());
        let (status, ..) = zarr_req(&engine, Method::POST, &uri, None, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
    }
}

fn le64(values: [i128; 4]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| (v as u64).to_le_bytes())
        .collect()
}

#[tokio::test]
async fn int64_nodata_above_2_pow_53_masks_only_itself() {
    let engine = engine();
    let base = 1_i128 << 53;
    for dtype in ["int64", "uint64"] {
        let chunk = le64([base, base + 1, base, base + 1]);
        let (_dir, url) = store(ZarrFixtureBuilder::v3(), dtype, chunk);
        let uri = format!(
            "/zarr/statistics?url={url}&variable=band&categorical=true&nodata={}",
            base + 1
        );
        for (label, st) in every_statistics(&engine, &uri).await {
            let categories = st["categories"].as_object().unwrap();
            assert_eq!(categories.len(), 1, "{label}");
            assert_eq!(categories[&base.to_string()].as_f64(), Some(2.0), "{label}");
        }
    }
}

#[tokio::test]
async fn int64_moments_cover_only_the_polygon() {
    let engine = engine();
    let base = 1_i128 << 53;
    // The two cells on one diagonal; the `0`s inside the polygon's window are not covered.
    let diagonal = r#"{"type":"MultiPolygon","coordinates":[
        [[[0.0,1.0],[1.0,1.0],[1.0,2.0],[0.0,2.0],[0.0,1.0]]],
        [[[1.0,0.0],[2.0,0.0],[2.0,1.0],[1.0,1.0],[1.0,0.0]]]]}"#;
    for dtype in ["int64", "uint64"] {
        let chunk = le64([base, 0, 0, base + 1]);
        let (_dir, url) = store(ZarrFixtureBuilder::v3(), dtype, chunk);
        let uri = format!("/zarr/statistics?url={url}&variable=band");
        for grid in ["", "&width=2&height=2&resampling=nearest"] {
            let doc = post_ok(&engine, &format!("{uri}{grid}"), diagonal).await;
            let std = b1(&doc)["std"].as_f64().unwrap();
            assert!((std - 0.5).abs() < 1e-4, "{dtype}{grid}: {doc}");
        }
    }
    let chunk = le64([i128::from(i64::MIN), i128::from(i64::MAX), 0, 0]);
    let (_dir, url) = store(ZarrFixtureBuilder::v3(), "int64", chunk);
    let uri = format!("/zarr/statistics?url={url}&variable=band&area_weighted=false");
    for (label, st) in every_statistics(&engine, &uri).await {
        assert_eq!(st["sum"].as_f64(), Some(-1.0), "{label}");
    }
}
