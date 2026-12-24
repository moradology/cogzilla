//! #3274: `Uint12`/`Uint16` `MinIsWhite` PNGs and non-`uint8` JPEG TIFFs.

use std::sync::Arc;

use cogzilla_tiff::fixture::{GeoTiffBuilder, RawTiffBuilder};
use hyper::StatusCode;
use serde_json::json;

use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, get};

const BOUNDS: [f64; 4] = [-180.0, -85.0, 180.0, 85.0];
const SIDE: u32 = 16;

/// Global single-band raster: west half stored 0, east half the sample maximum.
fn halves(bits: u16, photometric: u16) -> TempTestFile {
    let half = (SIDE / 2 * u32::from(bits) / 8) as usize;
    let mut row = vec![0x00; half];
    row.resize(half * 2, 0xFF);
    let tif = GeoTiffBuilder::new(SIDE, SIDE)
        .bounds(BOUNDS)
        .raw_photometric(photometric)
        .build_raw_ifd(1, bits, 1, &row.repeat(SIDE as usize));
    TempTestFile::write_bytes("halves", "tif", &tif)
}

#[tokio::test]
async fn miniswhite_wide_png_renders_inverted_on_every_route_3274() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let mut wrong = Vec::new();
    for bits in [12, 16] {
        let tif = halves(bits, 0);
        let item = TempTestFile::write_json(
            "miniswhite",
            &json!({
                "type": "Feature", "id": "miniswhite", "stac_version": "1.0.0",
                "geometry": null, "properties": {}, "bbox": BOUNDS,
                "assets": {"a": {"href": tif.url(), "type": "image/tiff"}}
            }),
        );
        let mosaic = TempTestFile::write_json(
            "miniswhite",
            &json!({
                "mosaicjson": "0.0.3", "version": "1.0.0",
                "minzoom": 0, "maxzoom": 12, "quadkey_zoom": 0,
                "bounds": BOUNDS, "tiles": {"": [tif.url()]}
            }),
        );
        let (tif, item, mosaic) = (tif.url(), item.url(), mosaic.url());
        for uri in [
            format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={tif}"),
            format!("/cog/bbox/-180,-80,180,80/64x64.png?url={tif}"),
            format!("/cog/preview.png?url={tif}"),
            format!("/stac/tiles/WebMercatorQuad/0/0/0.png?url={item}&assets=a"),
            format!("/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url={mosaic}"),
        ] {
            let (status, _, png) = get(&engine, &uri).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{uri}: {}",
                String::from_utf8_lossy(&png)
            );
            // IHDR bit depth.
            let depth = png[24];
            let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&png).expect("decode PNG");
            let at = |x: u32| rgba[((h / 2 * w + x) * 4) as usize];
            let got = (depth, at(w / 4), at(w * 3 / 4));
            if got != (8, 255, 0) {
                wrong.push(format!("{bits}-bit {uri}: (depth, west, east) = {got:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[tokio::test]
async fn minisblack_u16_tile_png_stays_16_bit_3274() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let tif = halves(16, 1);
    let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={}", tif.url());
    let (status, _, png) = get(&engine, &uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(png[24], 16, "IHDR bit depth");
}

#[tokio::test]
async fn jpeg_12bit_tiff_is_501_on_info_and_tiles_3274() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let mut raw = RawTiffBuilder::new(SIDE, SIDE)
        .bps(12)
        .compression(7)
        .tiled(SIDE, SIDE)
        .geo_bbox(4326, BOUNDS);
    raw = raw.pixels_u8(&[0xFF, 0xD8, 0xFF, 0xD9]);
    let tif = TempTestFile::write_bytes("jpeg12", "tif", &raw.build());
    for route in ["/cog/info", "/cog/tiles/WebMercatorQuad/0/0/0.png"] {
        let uri = format!("{route}?url={}", tif.url());
        let (status, _, body) = get(&engine, &uri).await;
        assert_eq!(
            status,
            StatusCode::NOT_IMPLEMENTED,
            "{uri}: {}",
            String::from_utf8_lossy(&body)
        );
    }
}
