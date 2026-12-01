//! Elevation encodings (`algorithm=terrarium`, `algorithm=terrainrgb`) as a terrain mesh reads
//! them, for GitHub issue #1049:
//! - No extension and no `format=` -> PNG, never JPEG, on every tile and image route: the colour
//!   is an elevation, and a lossy codec moves it by kilometres.
//! - A pixel the DEM does not cover stays masked, and under the mask carries the encoding of 0 m
//!   rather than the encoding's floor (-32,768 m / -10,000 m).
//! - `algorithm_params={"nodata_height":h}` writes `h` there instead and marks the pixel as data.
//!   A `raster-dem` layer in a browser needs this: the browser drops the colour under a
//!   transparent pixel, so only an opaque pixel reaches MapLibre with its elevation.

mod common;

use std::fs;
use std::path::Path;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{TempDir, decode_png_rgba, get, test_engine, write_stripped_f32_geotiff};
use hyper::StatusCode;
use serde_json::json;

const TILE: TileCoord = TileCoord { z: 12, x: 655, y: 1583 };
const ELEV_M: f32 = 1234.5;

fn decode_m(alg: &str, px: &[u8]) -> f64 {
    let (r, g, b) = (f64::from(px[0]), f64::from(px[1]), f64::from(px[2]));
    match alg {
        "terrarium" => r * 256.0 + g + b / 256.0 - 32768.0,
        _ => -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1,
    }
}

/// The colour of 0 m: what a masked pixel carries.
fn sea_level(alg: &str) -> [u8; 3] {
    match alg {
        "terrarium" => [128, 0, 0],
        _ => [1, 134, 160],
    }
}

fn quadkey(t: TileCoord) -> String {
    (0..t.z)
        .rev()
        .map(|i| char::from(b'0' + u8::from(t.x >> i & 1 == 1) + 2 * u8::from(t.y >> i & 1 == 1)))
        .collect()
}

fn write_mosaicjson(path: &Path, cogs: &[&Path]) {
    let scenes: Vec<_> = cogs.iter().map(|cog| cog.to_string_lossy()).collect();
    let doc = json!({
        "mosaicjson": "0.0.3", "minzoom": TILE.z, "maxzoom": TILE.z, "quadkey_zoom": TILE.z,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { quadkey(TILE): scenes },
    });
    fs::write(path, doc.to_string()).unwrap();
}

/// The tile's bounds as `minlon,minlat,maxlon,maxlat`.
fn tile_lonlat_bbox() -> String {
    const R: f64 = 6_378_137.0;
    let (x0, y0, x1, y1) = tile_bounds_3857(TILE);
    let lon = |x: f64| (x / R).to_degrees();
    let lat = |y: f64| (y / R).sinh().atan().to_degrees();
    format!("{},{},{},{}", lon(x0), lat(y0), lon(x1), lat(y1))
}

/// A flat DEM at [`ELEV_M`] over the whole tile (`full`) or its west half only.
fn write_dem(path: &Path, full: bool) {
    let (x0, y0, x1, y1) = tile_bounds_3857(TILE);
    let east = if full { x1 } else { (x0 + x1) / 2.0 };
    let (w, h) = (if full { 64 } else { 32 }, 64);
    write_stripped_f32_geotiff(path, w, h, [x0, y0, east, y1], 3857, &vec![ELEV_M; (w * h) as usize]);
}

#[tokio::test(flavor = "multi_thread")]
async fn elevation_encodings_are_never_auto_encoded_as_jpeg() {
    let dir = TempDir::new("terrain_1049_auto");
    let cog = dir.join("dem_full.tif");
    write_dem(&cog, true);
    let mj = dir.join("dem_full.json");
    write_mosaicjson(&mj, &[&cog]);
    let engine = test_engine();
    engine.store.register_local("demfull", &cog).unwrap();
    let (cog_url, mj_url) = (cog.to_string_lossy(), mj.to_string_lossy());
    let (z, x, y) = (TILE.z, TILE.x, TILE.y);

    // The picture is opaque throughout, which is when the auto rule picks JPEG.
    let hill = get(&engine, &format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}?url={cog_url}&algorithm=hillshade")).await;
    assert_eq!((hill.status, hill.content_type()), (StatusCode::OK, Some("image/jpeg")), "auto format is still JPEG for a picture");

    for alg in ["terrarium", "terrainrgb"] {
        let routes = [
            ("cog tile", format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}?url={cog_url}&algorithm={alg}")),
            ("registered tile", format!("/tiles/demfull/{z}/{x}/{y}?algorithm={alg}")),
            ("mosaicjson tile", format!("/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}?url={mj_url}&algorithm={alg}")),
            ("mosaic tile", format!("/mosaic/tiles/WebMercatorQuad/{z}/{x}/{y}?url={cog_url}&algorithm={alg}")),
            ("cog preview", format!("/cog/preview?url={cog_url}&algorithm={alg}&max_size=64")),
            ("cog bbox", format!("/cog/bbox/{}?url={cog_url}&algorithm={alg}", tile_lonlat_bbox())),
        ];
        for (label, uri) in &routes {
            let r = get(&engine, uri).await;
            assert_eq!(r.status, StatusCode::OK, "{alg} {label} GET {uri}: {}", String::from_utf8_lossy(&r.body));
            assert_eq!(r.content_type(), Some("image/png"), "{alg} {label} must be lossless");
            let (w, h, rgba) = decode_png_rgba(&r.body);
            let mid = ((h / 2 * w + w / 2) * 4) as usize;
            assert!(
                (decode_m(alg, &rgba[mid..mid + 4]) - f64::from(ELEV_M)).abs() <= 0.05,
                "{alg} {label} centre decodes to {} m",
                decode_m(alg, &rgba[mid..mid + 4])
            );
        }
        // An explicit `.jpg` is what was asked for, and is still honoured.
        let jpg = get(&engine, &format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.jpg?url={cog_url}&algorithm={alg}")).await;
        assert_eq!((jpg.status, jpg.content_type()), (StatusCode::OK, Some("image/jpeg")));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn pixels_without_elevation_read_as_sea_level_or_nodata_height() {
    let dir = TempDir::new("terrain_1049_missing");
    let cog = dir.join("dem_west.tif");
    write_dem(&cog, false);
    let mj = dir.join("dem_west.json");
    write_mosaicjson(&mj, &[&cog]);
    let engine = test_engine();
    engine.store.register_local("demwest", &cog).unwrap();
    let (cog_url, mj_url) = (cog.to_string_lossy(), mj.to_string_lossy());
    let (z, x, y) = (TILE.z, TILE.x, TILE.y);
    // Row 128: column 32 is over the DEM, column 224 is east of it.
    let (west, east) = ((128 * 256 + 32) * 4, (128 * 256 + 224) * 4);
    let nodata_250 = "&algorithm_params=%7B%22nodata_height%22%3A250%7D";

    for alg in ["terrarium", "terrainrgb"] {
        let routes = [
            ("cog tile", format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}")),
            ("cog tile, no extension", format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}?url={cog_url}&algorithm={alg}")),
            ("cog tile, bilinear", format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}&resampling=bilinear")),
            ("registered tile", format!("/tiles/demwest/{z}/{x}/{y}.png?algorithm={alg}")),
            ("mosaicjson tile", format!("/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={mj_url}&algorithm={alg}")),
            ("mosaic tile", format!("/mosaic/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}")),
            ("cog bbox", format!("/cog/bbox/{}/256x256.png?url={cog_url}&algorithm={alg}", tile_lonlat_bbox())),
        ];
        for (label, uri) in &routes {
            // Masked, with sea level under the mask.
            let r = get(&engine, uri).await;
            assert_eq!(r.status, StatusCode::OK, "{alg} {label} GET {uri}: {}", String::from_utf8_lossy(&r.body));
            assert_eq!(r.content_type(), Some("image/png"), "{alg} {label}");
            let (w, h, rgba) = decode_png_rgba(&r.body);
            assert_eq!((w, h), (256, 256), "{alg} {label}");
            assert!((decode_m(alg, &rgba[west..west + 4]) - f64::from(ELEV_M)).abs() <= 0.05, "{alg} {label} west");
            assert_eq!(rgba[west + 3], 255, "{alg} {label} west is data");
            assert_eq!(rgba[east..east + 3], sea_level(alg), "{alg} {label} east carries 0 m, not the encoding's floor");
            assert_eq!(rgba[east + 3], 0, "{alg} {label} east stays masked");

            // The same with no mask in the picture: the colour is all a reader has.
            let r = get(&engine, &format!("{uri}&return_mask=false")).await;
            assert_eq!(r.status, StatusCode::OK, "{alg} {label} return_mask=false");
            let (_, _, rgba) = decode_png_rgba(&r.body);
            assert_eq!(rgba[east..east + 4], [sea_level(alg)[0], sea_level(alg)[1], sea_level(alg)[2], 255], "{alg} {label} return_mask=false");

            // `nodata_height` writes that height and marks the pixel as data.
            let r = get(&engine, &format!("{uri}{nodata_250}")).await;
            assert_eq!(r.status, StatusCode::OK, "{alg} {label} nodata_height: {}", String::from_utf8_lossy(&r.body));
            let (_, _, rgba) = decode_png_rgba(&r.body);
            assert!((decode_m(alg, &rgba[east..east + 4]) - 250.0).abs() <= 0.05, "{alg} {label} nodata_height east decodes to {}", decode_m(alg, &rgba[east..east + 4]));
            assert_eq!(rgba[east + 3], 255, "{alg} {label} nodata_height east is data");
            assert!((decode_m(alg, &rgba[west..west + 4]) - f64::from(ELEV_M)).abs() <= 0.05, "{alg} {label} nodata_height west");
        }
    }

    // Out of TiTiler's range for the parameter.
    let bad = get(&engine, &format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm=terrarium&algorithm_params=%7B%22nodata_height%22%3A100000%7D")).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
}

/// Two scenes side by side with a gap between them: the first covers the west half of the tile,
/// the second its east quarter. A `nodata_height` fills the gap and must not let the first
/// scene claim the pixels the second has an elevation for.
#[tokio::test(flavor = "multi_thread")]
async fn nodata_height_fills_only_what_no_mosaic_scene_covers() {
    const EAST_M: f32 = 777.0;
    let dir = TempDir::new("terrain_1049_mosaic");
    let (x0, y0, x1, y1) = tile_bounds_3857(TILE);
    let west = dir.join("dem_west.tif");
    write_dem(&west, false);
    let east = dir.join("dem_east.tif");
    write_stripped_f32_geotiff(&east, 16, 64, [x0 + (x1 - x0) * 0.75, y0, x1, y1], 3857, &vec![EAST_M; 16 * 64]);
    let mj = dir.join("dem_two.json");
    write_mosaicjson(&mj, &[&west, &east]);
    let engine = test_engine();
    let mj_url = mj.to_string_lossy();
    let (z, x, y) = (TILE.z, TILE.x, TILE.y);
    // Row 128: over the first scene, in the gap, over the second scene.
    let px = |col: usize| (128 * 256 + col) * 4;

    for alg in ["terrarium", "terrainrgb"] {
        let routes = [
            ("mosaicjson tile", format!("/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={mj_url}&algorithm={alg}")),
            ("mosaicjson tile, no extension", format!("/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}?url={mj_url}&algorithm={alg}")),
            ("mosaicjson bbox", format!("/mosaicjson/bbox/{}/256x256.png?url={mj_url}&algorithm={alg}", tile_lonlat_bbox())),
        ];
        for (label, uri) in &routes {
            for (asked, gap_m, gap_alpha) in [("", 0.0, 0u8), ("&algorithm_params=%7B%22nodata_height%22%3A250%7D", 250.0, 255)] {
                let r = get(&engine, &format!("{uri}{asked}")).await;
                assert_eq!(r.status, StatusCode::OK, "{alg} {label}{asked}: {}", String::from_utf8_lossy(&r.body));
                assert_eq!(r.content_type(), Some("image/png"), "{alg} {label}{asked}");
                let (_, _, rgba) = decode_png_rgba(&r.body);
                let at = |col: usize| (decode_m(alg, &rgba[px(col)..px(col) + 4]), rgba[px(col) + 3]);
                let near = |(m, a): (f64, u8), want_m: f64, want_a: u8| (m - want_m).abs() <= 0.05 && a == want_a;
                assert!(near(at(32), f64::from(ELEV_M), 255), "{alg} {label}{asked} first scene: {:?}", at(32));
                assert!(near(at(160), gap_m, gap_alpha), "{alg} {label}{asked} gap: {:?}", at(160));
                assert!(near(at(224), f64::from(EAST_M), 255), "{alg} {label}{asked} second scene: {:?}", at(224));
            }
        }
    }
}
