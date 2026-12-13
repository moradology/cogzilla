use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, send_req};
use bytes::Bytes;
use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
use cogzilla_tiler::SampleType;
use cogzilla_tiler::shift_grid::{GridSources, ShiftGridRegistry};
use hyper::{Method, StatusCode};
use std::sync::Arc;

/// Undulation linear inside every cell of the 0.5° fixture: exact under bilinear sampling.
fn n_at(lon: f64, lat: f64) -> f64 {
    20.0 + 0.5 * lat + 0.01 * lon.rem_euclid(360.0)
}

/// Engine whose `COGZILLA_PROJ_DATA` holds a miniature EGM2008 grid (0..360, 30–50 N).
fn engine() -> (Arc<TileEngine>, TempTestFile) {
    let grid = GtgGridSpec::from_fn(
        720,
        41,
        0.0,
        50.0,
        0.5,
        true,
        &[("geoid_undulation", "metre")],
        |_, lon, lat| n_at(lon, lat),
    );
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("cgz_vdatum_{}_{seq}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(cogzilla_tiler::VerticalDatum::Egm2008.grid_name().unwrap());
    std::fs::write(&path, build_gtg(&[grid])).unwrap();
    let (reg, _) = ShiftGridRegistry::load_with(
        GridSources {
            proj_data: Some(dir),
            ..GridSources::default()
        },
        &[],
    );
    (
        Arc::new(TileEngine::with_shift_grids_for_test(Arc::new(reg))),
        TempTestFile { path },
    )
}

async fn get(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, hyper::HeaderMap, Bytes) {
    send_req(engine, Method::GET, uri, &[], Bytes::new()).await
}

fn npy_f32(body: &[u8]) -> Vec<f32> {
    let hlen = usize::from(u16::from_le_bytes([body[8], body[9]]));
    body[10 + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Lon/lat of pixel `(c, r)` of a 256 px WebMercatorQuad tile.
fn pixel_lonlat(z: u32, x: u32, y: u32, c: usize, r: usize) -> (f64, f64) {
    let n = f64::from(1u32 << z) * 256.0;
    let (px, py) = (
        f64::from(x) * 256.0 + c as f64 + 0.5,
        f64::from(y) * 256.0 + r as f64 + 0.5,
    );
    let lon = px / n * 360.0 - 180.0;
    let lat = (std::f64::consts::PI * (1.0 - 2.0 * py / n))
        .sinh()
        .atan()
        .to_degrees();
    (lon, lat)
}

#[tokio::test]
async fn vertical_datum_shifts_dem_points_and_tiles() {
    let (engine, _grid) = engine();
    let dem = TempTestFile::write_geotiff(
        "dem",
        4326,
        [10.0, 40.0, 11.0, 41.0],
        1,
        SampleType::Float32,
        &[100.0; 256],
        16,
        16,
    );
    let url = dem.url();

    let point = |q: &str| format!("/cog/point/10.53,40.47?url={url}{q}");
    let value = |b: &Bytes| {
        serde_json::from_slice::<serde_json::Value>(b).unwrap()["values"][0]
            .as_f64()
            .unwrap()
    };
    let (s, _, b) = get(&engine, &point("&vertical_datum=egm2008")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert!((value(&b) - (100.0 - n_at(10.53, 40.47))).abs() < 1e-4);
    let (_, _, b) = get(&engine, &point("&vertical_datum=ellipsoid")).await;
    assert_eq!(value(&b), 100.0);
    // Unknown values fail query validation like every other enum parameter.
    let (s, _, _) = get(&engine, &point("&vertical_datum=egm84")).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    // EGM96 has no grid here and the network is off: a clean 400, no fallback.
    let (s, _, b) = get(&engine, &point("&vertical_datum=egm96")).await;
    assert_eq!(
        s,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&b)
    );

    let (z, x, y) = (8, 135, 96);
    let tile =
        |ext: &str, q: &str| format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.{ext}?url={url}{q}");
    let (s, h0, plain) = get(&engine, &tile("npy", "")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, h1, shifted) = get(&engine, &tile("npy", "&vertical_datum=egm2008")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&shifted));
    // Separate cache entries and validators.
    assert_ne!(h0.get(hyper::header::ETAG), h1.get(hyper::header::ETAG));
    let (_, h2, again) = get(&engine, &tile("npy", "&vertical_datum=egm2008")).await;
    assert_eq!(
        (h1.get(hyper::header::ETAG), &shifted),
        (h2.get(hyper::header::ETAG), &again)
    );
    let (a, b) = (npy_f32(&plain), npy_f32(&shifted));
    let (c, r) = (128, 128);
    let (lon, lat) = pixel_lonlat(z, x, y, c, r);
    assert_eq!(a[r * 256 + c], 100.0);
    assert!(
        (f64::from(b[r * 256 + c]) - (100.0 - n_at(lon, lat))).abs() < 1e-3,
        "{} at {lon},{lat}",
        b[r * 256 + c]
    );

    let (s, _, png) = get(
        &engine,
        &tile("png", "&algorithm=terrarium&vertical_datum=egm2008"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&png));
    let img = cogzilla_codec::decode_png_image(&png).unwrap();
    let ch = usize::from(img.channels);
    let p = &img.pixels[(r * 256 + c) * ch..];
    let h = f64::from(p[0]) * 256.0 + f64::from(p[1]) + f64::from(p[2]) / 256.0 - 32768.0;
    assert!((h - (100.0 - n_at(lon, lat))).abs() < 2.0 / 256.0, "{h}");

    for bad in [
        tile("png", "&vertical_datum=egm2008"),
        format!("/cog/preview.png?url={url}&vertical_datum=egm2008"),
    ] {
        let (s, _, _) = get(&engine, &bad).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
    }
}

/// A 4×4 single- or multi-band Float32/Int16 DEM over 10–11 E, 40–41 N built raw, so GeoKeys
/// (vertical CRS 4096, vertical units 4099) and band scale can be set.
fn raw_dem(vertical: &[u16], scale: Option<f64>, bands: u16, value: f32) -> TempTestFile {
    use cogzilla_tiff::fixture::RawTiffBuilder;
    let mut keys = vec![1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326];
    for pair in vertical.chunks(2) {
        keys.extend_from_slice(&[pair[0], 0, 1, pair[1]]);
        keys[3] += 1;
    }
    let raw: Vec<u8> = keys.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut b = RawTiffBuilder::new(4, 4)
        .bands(bands)
        .scale_tiepoint([0.25, 0.25, 0.0], vec![0.0, 0.0, 0.0, 10.0, 41.0, 0.0])
        .extra_tag(34735, 3, keys.len() as u32, raw);
    if let Some(s) = scale {
        b = b.gdal_metadata(format!("<GDALMetadata><Item name=\"SCALE\" sample=\"0\" role=\"scale\">{s}</Item><Item name=\"OFFSET\" sample=\"0\" role=\"offset\">0</Item></GDALMetadata>"));
    }
    let px = vec![value; 16 * usize::from(bands)];
    TempTestFile::write_bytes("rawdem", "tif", &b.pixels_f32(&px).build())
}

#[tokio::test]
async fn vertical_datum_converts_units_and_scale_and_refuses_ambiguity() {
    let (engine, _grid) = engine();
    let pt =
        |url: &str, q: &str| format!("/cog/point/10.53,40.47?url={url}&vertical_datum=egm2008{q}");
    let n = n_at(10.53, 40.47);
    let first = |b: &Bytes| {
        serde_json::from_slice::<serde_json::Value>(b).unwrap()["values"][0]
            .as_f64()
            .unwrap()
    };

    // Scaled counts: 0.1 m per count. Raw counts get N / 0.1 counts; unscaled metres get N.
    let scaled = raw_dem(&[], Some(0.1), 1, 1000.0);
    let (s, _, b) = get(&engine, &pt(&scaled.url(), "")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert!(
        (first(&b) - (1000.0 - n / 0.1)).abs() < 1e-3,
        "{}",
        first(&b)
    );
    let (_, _, b) = get(&engine, &pt(&scaled.url(), "&unscale=true")).await;
    assert!((first(&b) - (100.0 - n)).abs() < 1e-4, "{}", first(&b));

    // Heights in feet (VerticalUnitsGeoKey 9002) shift by N in feet.
    let feet = raw_dem(&[4099, 9002], None, 1, 1000.0);
    let (_, _, b) = get(&engine, &pt(&feet.url(), "")).await;
    assert!(
        (first(&b) - (1000.0 - n / 0.3048)).abs() < 1e-3,
        "{}",
        first(&b)
    );

    // A DEM already on EGM2008 is unchanged; an unknown vertical CRS is refused.
    let egm = raw_dem(&[4096, 3855], None, 1, 50.0);
    let (_, _, b) = get(&engine, &pt(&egm.url(), "")).await;
    assert_eq!(first(&b), 50.0);
    let unknown = raw_dem(&[4096, 5714], None, 1, 50.0);
    let (s, _, _) = get(&engine, &pt(&unknown.url(), "")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    // WGS84 ellipsoidal heights cannot become NAVD88/GEOID18 heights.
    let (s, _, b) = get(
        &engine,
        &format!(
            "/cog/point/10.53,40.47?url={}&vertical_datum=geoid18",
            scaled.url()
        ),
    )
    .await;
    assert_eq!(
        s,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&b)
    );

    // Two bands: one must be chosen, and only it is corrected; band math is refused.
    let two = raw_dem(&[], None, 2, 100.0);
    let (s, _, _) = get(&engine, &pt(&two.url(), "")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _, _) = get(&engine, &pt(&two.url(), "&bidx=1&expression=b1*2")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _, b) = get(&engine, &pt(&two.url(), "&bidx=1")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert!((first(&b) - (100.0 - n)).abs() < 1e-4);

    // /cog/statistics would otherwise answer unshifted values.
    for method in [Method::GET, Method::POST] {
        let (s, _, _) = send_req(
            &engine,
            method,
            &format!(
                "/cog/statistics?url={}&vertical_datum=egm2008",
                scaled.url()
            ),
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn http_cog_routes_fetch_remote_only_datum_grids_on_a_cold_server() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_tiler::shift_grid::{ProjGridStore, RemoteGtg};
    // A NAD27 grid (constant 3.6" north, 7.2" east) that exists only on the "CDN".
    let grid = GtgGridSpec::from_fn(
        64,
        32,
        -100.0,
        45.0,
        0.25,
        false,
        &[
            ("latitude_offset", "arc-second"),
            ("longitude_offset", "arc-second"),
        ],
        |k, _, _| if k == 0 { 3.6 } else { 7.2 },
    )
    .epsg(4267)
    .item("target_crs_epsg_code", "4326");
    let data = build_gtg(&[grid]);
    let srv = MockHttpServer::spawn(move |req| MockResponse::range_bytes(&req, &data)).await;
    let net = Arc::new(RemoteGtg::new(
        ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
    ));
    let sources = GridSources {
        network: Some(Arc::clone(&net)),
        strict: true,
        ..GridSources::default()
    };
    let (reg, errs) = ShiftGridRegistry::load_with(sources, &[]);
    assert!(errs.is_empty());
    let engine = Arc::new(TileEngine::with_shift_grids_for_test(Arc::new(reg)));
    let dem = TempTestFile::write_geotiff(
        "nad27",
        4267,
        [-98.0, 42.0, -97.0, 43.0],
        1,
        SampleType::Float32,
        &[7.0; 16],
        4,
        4,
    );

    // Strict mode: without the CDN grid this NAD27 point would be refused.
    let (s, _, b) = get(&engine, &format!("/cog/point/-97.5,42.5?url={}", dem.url())).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert!(
        net.store().request_count() >= 2,
        "header and blocks fetched"
    );
    let (s, _, b) = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/8/58/94.npy?url={}", dem.url()),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
}
