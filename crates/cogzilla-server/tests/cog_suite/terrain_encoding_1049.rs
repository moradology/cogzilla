//! Elevation encodings (`algorithm=terrarium`, `algorithm=terrainrgb`) as a terrain mesh reads
//! them, for GitHub issue #1049. The behaviour is TiTiler's (2.4.1):
//! - A pixel the DEM does not cover is masked, transparent black.
//! - `algorithm_params={"nodata_height":h}` writes `h` there instead and marks the pixel as data.
//!   A `raster-dem` layer needs this: a map renderer decodes the colour and takes no account of
//!   the mask, so a masked pixel reads as the encoding's floor (-32,768 m / -10,000 m).
//! - In a mosaic the height goes into what no scene covers, never over another scene's data.
//! - The output format is the client's to name. With no extension and no `format=` the auto
//!   rule applies as to any picture (JPEG when nothing is masked), so a terrain client asks
//!   for `.png`.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{TempDir, decode_png_rgba, get, test_engine, write_stripped_f32_geotiff};
use hyper::StatusCode;
use serde_json::json;

const TILE: TileCoord = TileCoord::new(12, 655, 1583);
const ELEV_M: f32 = 1234.5;

fn decode_m(alg: &str, px: &[u8]) -> f64 {
    let (r, g, b) = (f64::from(px[0]), f64::from(px[1]), f64::from(px[2]));
    match alg {
        "terrarium" => r * 256.0 + g + b / 256.0 - 32768.0,
        _ => -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1,
    }
}

/// 250 m, as data: what `nodata_height=250` writes.
fn nodata_250(alg: &str) -> [u8; 4] {
    match alg {
        "terrarium" => [128, 250, 0, 255],
        _ => [1, 144, 100, 255],
    }
}

fn quadkey(t: TileCoord) -> String {
    (0..t.z)
        .rev()
        .map(|i| char::from(b'0' + u8::from(t.x >> i & 1 == 1) + 2 * u8::from(t.y >> i & 1 == 1)))
        .collect()
}

fn write_mosaicjson(path: &Path, cogs: &[&Path]) {
    write_mosaicjson_for(path, TILE, cogs);
}

/// A MosaicJSON that lists `cogs` for `tile`, whether or not they reach it.
fn write_mosaicjson_for(path: &Path, tile: TileCoord, cogs: &[&Path]) {
    let scenes: Vec<_> = cogs.iter().map(|cog| cog.to_string_lossy()).collect();
    let doc = json!({
        "mosaicjson": "0.0.3", "minzoom": tile.z, "maxzoom": tile.z, "quadkey_zoom": tile.z,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { quadkey(tile): scenes },
    });
    fs::write(path, doc.to_string()).unwrap();
}

/// The tile's bounds as `minlon,minlat,maxlon,maxlat`.
fn tile_lonlat_bbox() -> String {
    const R: f64 = 6_378_137.0;
    let [x0, y0, x1, y1] = tile_bounds_3857(TILE).to_array();
    let lon = |x: f64| (x / R).to_degrees();
    let lat = |y: f64| (y / R).sinh().atan().to_degrees();
    format!("{},{},{},{}", lon(x0), lat(y0), lon(x1), lat(y1))
}

/// A flat DEM at [`ELEV_M`] over the whole tile (`full`) or its west half only.
fn write_dem(path: &Path, full: bool) {
    let [x0, y0, x1, y1] = tile_bounds_3857(TILE).to_array();
    let east = if full { x1 } else { (x0 + x1) / 2.0 };
    let (w, h) = (if full { 64 } else { 32 }, 64);
    write_stripped_f32_geotiff(
        path,
        w,
        h,
        [x0, y0, east, y1],
        3857,
        &vec![ELEV_M; (w * h) as usize],
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_output_format_is_the_clients_to_name_as_in_titiler() {
    let dir = TempDir::new("terrain_1049_auto");
    let (full, west) = (dir.join("dem_full.tif"), dir.join("dem_west.tif"));
    write_dem(&full, true);
    write_dem(&west, false);
    let engine = test_engine();
    let (z, x, y) = (TILE.z, TILE.x, TILE.y);
    let nodata_0 = "&algorithm_params=%7B%22nodata_height%22%3A0%7D";
    let kind = |cog: &Path, ext: &str, alg: &str, more: &str| {
        let uri = format!(
            "/cog/tiles/WebMercatorQuad/{z}/{x}/{y}{ext}?url={}&algorithm={alg}{more}",
            cog.to_string_lossy()
        );
        let engine = &engine;
        async move {
            let r = get(engine, &uri).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "GET {uri}: {}",
                String::from_utf8_lossy(&r.body)
            );
            r.content_type().map(str::to_string)
        }
    };

    for alg in ["terrarium", "terrainrgb"] {
        // Named: what was asked for.
        assert_eq!(
            kind(&full, ".png", alg, "").await.as_deref(),
            Some("image/png"),
            "{alg}"
        );
        assert_eq!(
            kind(&full, "", alg, "&format=png").await.as_deref(),
            Some("image/png"),
            "{alg}"
        );
        // Not named: JPEG when nothing is masked, PNG otherwise.
        assert_eq!(
            kind(&full, "", alg, "").await.as_deref(),
            Some("image/jpeg"),
            "{alg} nothing masked"
        );
        assert_eq!(
            kind(&west, "", alg, "").await.as_deref(),
            Some("image/png"),
            "{alg} east half masked"
        );
        // A `nodata_height` leaves nothing masked.
        assert_eq!(
            kind(&west, "", alg, nodata_0).await.as_deref(),
            Some("image/jpeg"),
            "{alg} east half filled"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn pixels_without_elevation_are_masked_or_take_nodata_height() {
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
            (
                "cog tile",
                format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}"),
            ),
            (
                "cog tile, format=png",
                format!(
                    "/cog/tiles/WebMercatorQuad/{z}/{x}/{y}?url={cog_url}&algorithm={alg}&format=png"
                ),
            ),
            (
                "cog tile, bilinear",
                format!(
                    "/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}&resampling=bilinear"
                ),
            ),
            (
                "registered tile",
                format!("/tiles/demwest/{z}/{x}/{y}.png?algorithm={alg}"),
            ),
            (
                "mosaicjson tile",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={mj_url}&algorithm={alg}"
                ),
            ),
            (
                "mosaic tile",
                format!(
                    "/mosaic/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={cog_url}&algorithm={alg}"
                ),
            ),
            (
                "cog bbox",
                format!(
                    "/cog/bbox/{}/256x256.png?url={cog_url}&algorithm={alg}",
                    tile_lonlat_bbox()
                ),
            ),
        ];
        for (label, uri) in &routes {
            // Unasked: masked, transparent black.
            let r = get(&engine, uri).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{alg} {label} GET {uri}: {}",
                String::from_utf8_lossy(&r.body)
            );
            assert_eq!(r.content_type(), Some("image/png"), "{alg} {label}");
            let (w, h, rgba) = decode_png_rgba(&r.body);
            assert_eq!((w, h), (256, 256), "{alg} {label}");
            assert!(
                (decode_m(alg, &rgba[west..west + 4]) - f64::from(ELEV_M)).abs() <= 0.05,
                "{alg} {label} west"
            );
            assert_eq!(rgba[west + 3], 255, "{alg} {label} west is data");
            assert_eq!(
                rgba[east..east + 4],
                [0, 0, 0, 0],
                "{alg} {label} east is masked"
            );

            // `nodata_height` writes that height and marks the pixel as data.
            let r = get(&engine, &format!("{uri}{nodata_250}")).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{alg} {label} nodata_height: {}",
                String::from_utf8_lossy(&r.body)
            );
            assert_eq!(
                r.content_type(),
                Some("image/png"),
                "{alg} {label} nodata_height"
            );
            let (_, _, rgba) = decode_png_rgba(&r.body);
            assert!(
                (decode_m(alg, &rgba[east..east + 4]) - 250.0).abs() <= 0.05,
                "{alg} {label} nodata_height east decodes to {}",
                decode_m(alg, &rgba[east..east + 4])
            );
            assert_eq!(
                rgba[east + 3],
                255,
                "{alg} {label} nodata_height east is data"
            );
            assert!(
                (decode_m(alg, &rgba[west..west + 4]) - f64::from(ELEV_M)).abs() <= 0.05,
                "{alg} {label} nodata_height west"
            );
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
    let [x0, y0, x1, y1] = tile_bounds_3857(TILE).to_array();
    let west = dir.join("dem_west.tif");
    write_dem(&west, false);
    let east = dir.join("dem_east.tif");
    write_stripped_f32_geotiff(
        &east,
        16,
        64,
        [x0 + (x1 - x0) * 0.75, y0, x1, y1],
        3857,
        &vec![EAST_M; 16 * 64],
    );
    let mj = dir.join("dem_two.json");
    write_mosaicjson(&mj, &[&west, &east]);
    let engine = test_engine();
    let mj_url = mj.to_string_lossy();
    let (z, x, y) = (TILE.z, TILE.x, TILE.y);
    // Row 128: over the first scene, in the gap, over the second scene.
    let px = |col: usize| (128 * 256 + col) * 4;

    for alg in ["terrarium", "terrainrgb"] {
        let routes = [
            (
                "mosaicjson tile",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={mj_url}&algorithm={alg}"
                ),
            ),
            (
                "mosaicjson tile, format=png",
                format!(
                    "/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}?url={mj_url}&algorithm={alg}&format=png"
                ),
            ),
            (
                "mosaicjson bbox",
                format!(
                    "/mosaicjson/bbox/{}/256x256.png?url={mj_url}&algorithm={alg}",
                    tile_lonlat_bbox()
                ),
            ),
        ];
        for (label, uri) in &routes {
            for (asked, gap) in [
                ("", [0u8, 0, 0, 0]),
                (
                    "&algorithm_params=%7B%22nodata_height%22%3A250%7D",
                    nodata_250(alg),
                ),
            ] {
                let r = get(&engine, &format!("{uri}{asked}")).await;
                assert_eq!(
                    r.status,
                    StatusCode::OK,
                    "{alg} {label}{asked}: {}",
                    String::from_utf8_lossy(&r.body)
                );
                assert_eq!(r.content_type(), Some("image/png"), "{alg} {label}{asked}");
                let (_, _, rgba) = decode_png_rgba(&r.body);
                let at = |col: usize| {
                    (
                        decode_m(alg, &rgba[px(col)..px(col) + 4]),
                        rgba[px(col) + 3],
                    )
                };
                let near = |(m, a): (f64, u8), want_m: f64, want_a: u8| {
                    (m - want_m).abs() <= 0.05 && a == want_a
                };
                assert!(
                    near(at(32), f64::from(ELEV_M), 255),
                    "{alg} {label}{asked} first scene: {:?}",
                    at(32)
                );
                assert_eq!(rgba[px(160)..px(160) + 4], gap, "{alg} {label}{asked} gap");
                assert!(
                    near(at(224), f64::from(EAST_M), 255),
                    "{alg} {label}{asked} second scene: {:?}",
                    at(224)
                );
            }
        }
    }
}

/// A mosaic tile whose scenes open but have no elevation in it: with a `nodata_height` the
/// whole tile is that height, not an empty picture a terrain mesh would read as the floor.
#[tokio::test(flavor = "multi_thread")]
async fn nodata_height_fills_a_mosaic_tile_no_scene_reaches() {
    let dir = TempDir::new("terrain_1049_mosaic_empty");
    let west = dir.join("dem_west.tif");
    write_dem(&west, false);
    // The tile east of the DEM's, listed as if the DEM reached it.
    let beside = TileCoord {
        x: TILE.x + 1,
        ..TILE
    };
    let mj = dir.join("dem_beside.json");
    write_mosaicjson_for(&mj, beside, &[&west]);
    let engine = test_engine();
    let mj_url = mj.to_string_lossy();
    let (z, x, y) = (beside.z, beside.x, beside.y);

    for alg in ["terrarium", "terrainrgb"] {
        let uri = format!(
            "/mosaicjson/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url={mj_url}&algorithm={alg}&algorithm_params=%7B%22nodata_height%22%3A250%7D"
        );
        let r = get(&engine, &uri).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{alg} GET {uri}: {}",
            String::from_utf8_lossy(&r.body)
        );
        assert_eq!(r.content_type(), Some("image/png"), "{alg}");
        let (w, h, rgba) = decode_png_rgba(&r.body);
        assert_eq!((w, h), (256, 256), "{alg}");
        assert!(
            rgba.chunks_exact(4).all(|p| p == nodata_250(alg)),
            "{alg}: every pixel is 250 m, as data"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn single_scene_bbox_preserves_terrain_fill_3144() {
    let dir = TempDir::new("terrain_3144");
    let dem = dir.join("west.tif");
    write_dem(&dem, false);
    let mosaic = dir.join("single.json");
    write_mosaicjson(&mosaic, &[&dem]);
    let engine = test_engine();
    let bbox = tile_lonlat_bbox();
    for alg in ["terrarium", "terrainrgb"] {
        for ext in ["png", "webp", "tif", "npy"] {
            let mut previous = None;
            for height in [0, 42] {
                let params = format!(
                    "algorithm={alg}&algorithm_params=%7B%22nodata_height%22%3A{height}%7D"
                );
                let url = |route: &str, path: &Path| {
                    format!(
                        "/{route}/bbox/{bbox}/8x8.{ext}?url={}&{params}",
                        path.display()
                    )
                };
                let uri = url("mosaicjson", &mosaic);
                let actual = get(&engine, &uri).await;
                let expected = get(&engine, &url("cog", &dem)).await;
                assert_eq!(actual.status, StatusCode::OK, "{uri}");
                assert_eq!(expected.status, StatusCode::OK, "{uri}");
                assert_eq!(actual.body, expected.body, "{uri}");
                assert_ne!(previous.as_ref(), Some(&actual.body), "{uri}");
                previous = Some(actual.body.clone());
                if ext == "png" {
                    let (_, _, rgba) = decode_png_rgba(&actual.body);
                    for (col, meters) in [(1, f64::from(ELEV_M)), (6, f64::from(height))] {
                        let i = (4 * 8 + col) * 4;
                        assert_eq!(rgba[i + 3], 255, "{uri}");
                        assert!((decode_m(alg, &rgba[i..]) - meters).abs() < 0.11, "{uri}");
                    }
                }
            }
        }
    }
}
