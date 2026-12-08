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
    let grid = GtgGridSpec::from_fn(720, 41, 0.0, 50.0, 0.5, true, &[("geoid_undulation", "metre")], |_, lon, lat| n_at(lon, lat));
    let dir = std::env::temp_dir().join(format!("cgz_vdatum_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(cogzilla_tiler::VerticalDatum::Egm2008.grid_name().unwrap());
    std::fs::write(&path, build_gtg(&[grid])).unwrap();
    let (reg, _) = ShiftGridRegistry::load_with(GridSources { proj_data: Some(dir), ..GridSources::default() }, &[]);
    (Arc::new(TileEngine::with_shift_grids_for_test(Arc::new(reg))), TempTestFile { path })
}

async fn get(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, hyper::HeaderMap, Bytes) {
    send_req(engine, Method::GET, uri, &[], Bytes::new()).await
}

fn npy_f32(body: &[u8]) -> Vec<f32> {
    let hlen = usize::from(u16::from_le_bytes([body[8], body[9]]));
    body[10 + hlen..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Lon/lat of pixel `(c, r)` of a 256 px WebMercatorQuad tile.
fn pixel_lonlat(z: u32, x: u32, y: u32, c: usize, r: usize) -> (f64, f64) {
    let n = f64::from(1u32 << z) * 256.0;
    let (px, py) = (f64::from(x) * 256.0 + c as f64 + 0.5, f64::from(y) * 256.0 + r as f64 + 0.5);
    let lon = px / n * 360.0 - 180.0;
    let lat = (std::f64::consts::PI * (1.0 - 2.0 * py / n)).sinh().atan().to_degrees();
    (lon, lat)
}

#[tokio::test]
async fn vertical_datum_shifts_dem_points_and_tiles() {
    let (engine, _grid) = engine();
    let dem = TempTestFile::write_geotiff("dem", 4326, [10.0, 40.0, 11.0, 41.0], 1, SampleType::Float32, &[100.0; 256], 16, 16);
    let url = dem.url();

    let point = |q: &str| format!("/cog/point/10.53,40.47?url={url}{q}");
    let value = |b: &Bytes| serde_json::from_slice::<serde_json::Value>(b).unwrap()["values"][0].as_f64().unwrap();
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
    assert_eq!(s, StatusCode::BAD_REQUEST, "{}", String::from_utf8_lossy(&b));

    let (z, x, y) = (8, 135, 96);
    let tile = |ext: &str, q: &str| format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.{ext}?url={url}{q}");
    let (s, h0, plain) = get(&engine, &tile("npy", "")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, h1, shifted) = get(&engine, &tile("npy", "&vertical_datum=egm2008")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&shifted));
    // Separate cache entries and validators.
    assert_ne!(h0.get(hyper::header::ETAG), h1.get(hyper::header::ETAG));
    let (_, h2, again) = get(&engine, &tile("npy", "&vertical_datum=egm2008")).await;
    assert_eq!((h1.get(hyper::header::ETAG), &shifted), (h2.get(hyper::header::ETAG), &again));
    let (a, b) = (npy_f32(&plain), npy_f32(&shifted));
    let (c, r) = (128, 128);
    let (lon, lat) = pixel_lonlat(z, x, y, c, r);
    assert_eq!(a[r * 256 + c], 100.0);
    assert!((f64::from(b[r * 256 + c]) - (100.0 - n_at(lon, lat))).abs() < 1e-3, "{} at {lon},{lat}", b[r * 256 + c]);

    let (s, _, png) = get(&engine, &tile("png", "&algorithm=terrarium&vertical_datum=egm2008")).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&png));
    let img = cogzilla_codec::decode_png_image(&png).unwrap();
    let ch = usize::from(img.channels);
    let p = &img.pixels[(r * 256 + c) * ch..];
    let h = f64::from(p[0]) * 256.0 + f64::from(p[1]) + f64::from(p[2]) / 256.0 - 32768.0;
    assert!((h - (100.0 - n_at(lon, lat))).abs() < 2.0 / 256.0, "{h}");

    for bad in [tile("png", "&vertical_datum=egm2008"), format!("/cog/preview.png?url={url}&vertical_datum=egm2008")] {
        let (s, _, _) = get(&engine, &bad).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
    }
}
