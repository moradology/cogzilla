//! Band numbering on TIFFs whose alpha band is not the last sample (#3332).
//!
//! `bidx=` and `expression=` always use the file's own 1-based band numbers. Only the default
//! selection leaves out the alpha band.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiff::fixture::RawTiffBuilder;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, send_req};

/// An 8x8 UInt8 COG over 20 x 20 degrees: `left` fills the west half and `right` the east half.
fn tif(photometric: u16, extra: &[u16], planar: u16, left: &[u8], right: &[u8]) -> TempTestFile {
    let everywhere = [-10.0, -10.0, 10.0, 10.0];
    tif_over(everywhere, photometric, extra, planar, left, right)
}

/// [`tif`] over other WGS84 bounds.
fn tif_over(
    bounds: [f64; 4],
    photometric: u16,
    extra: &[u16],
    planar: u16,
    left: &[u8],
    right: &[u8],
) -> TempTestFile {
    let bands = left.len();
    let at = |x: usize, b: usize| if x < 4 { left[b] } else { right[b] };
    let px: Vec<u8> = if planar == 2 {
        (0..bands * 64).map(|i| at(i % 8, i / 64)).collect()
    } else {
        (0..bands * 64)
            .map(|i| at(i / bands % 8, i % bands))
            .collect()
    };
    let builder = RawTiffBuilder::new(8, 8)
        .bands(bands as u16)
        .photometric(photometric)
        .planar(planar)
        .extra_tag(
            338,
            3,
            extra.len() as u32,
            extra.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .geo_4326_bbox(bounds);
    let builder = if planar == 2 {
        builder.tiles_bytes(px.chunks(64).map(<[u8]>::to_vec).collect())
    } else {
        builder.pixels_u8(&px)
    };
    TempTestFile::write_bytes("alpha3332", "tif", &builder.build())
}

fn rgb_alpha_two_extra() -> TempTestFile {
    tif(
        2,
        &[2, 0, 0],
        1,
        &[10, 20, 30, 255, 50, 60],
        &[10, 20, 30, 0, 50, 60],
    )
}

fn rgba() -> TempTestFile {
    tif(2, &[2], 1, &[10, 20, 30, 128], &[10, 20, 30, 0])
}

fn stac_item(assets: &[(&str, &TempTestFile)]) -> TempTestFile {
    let assets: serde_json::Map<String, Value> = assets
        .iter()
        .map(|(name, file)| {
            let asset = json!({"href": file.url(), "type": "image/tiff; application=geotiff"});
            ((*name).to_owned(), asset)
        })
        .collect();
    TempTestFile::write_json(
        "alpha3332",
        &json!({
            "type": "Feature", "stac_version": "1.0.0", "id": "alpha",
            "bbox": [-10.0, -10.0, 10.0, 10.0],
            "geometry": {"type": "Polygon", "coordinates": [[
                [-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]
            ]]},
            "properties": {"datetime": "2024-01-01T00:00:00Z"},
            "links": [], "assets": assets
        }),
    )
}

/// First-pixel value of every plane of a CHW `.npy` body.
fn npy_first_pixel(body: &[u8]) -> Vec<f64> {
    let data = 10 + usize::from(u16::from_le_bytes([body[8], body[9]]));
    let header = std::str::from_utf8(&body[10..data]).unwrap();
    let field = |key: &str, open: char, close: char| {
        let rest = &header[header.find(key).unwrap() + key.len()..];
        let rest = &rest[rest.find(open).unwrap() + 1..];
        rest[..rest.find(close).unwrap()].to_owned()
    };
    let shape: Vec<usize> = field("'shape':", '(', ')')
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    let plane = shape[1] * shape[2];
    let descr = field("'descr':", '\'', '\'');
    (0..shape[0])
        .map(|b| match descr.as_str() {
            "|u1" => f64::from(body[data + b * plane]),
            "<f4" => {
                let i = data + b * plane * 4;
                f64::from(f32::from_le_bytes(body[i..i + 4].try_into().unwrap()))
            }
            "<f8" => {
                let i = data + b * plane * 8;
                f64::from_le_bytes(body[i..i + 8].try_into().unwrap())
            }
            "<i8" => {
                let i = data + b * plane * 8;
                i64::from_le_bytes(body[i..i + 8].try_into().unwrap()) as f64
            }
            "<i4" => {
                let i = data + b * plane * 4;
                f64::from(i32::from_le_bytes(body[i..i + 4].try_into().unwrap()))
            }
            other => panic!("unexpected dtype {other}"),
        })
        .collect()
}

/// Collects every mismatch so that one run shows all of them.
struct Checks {
    engine: Arc<TileEngine>,
    failures: Vec<String>,
}

impl Checks {
    fn new() -> Self {
        Self {
            engine: Arc::new(TileEngine::new(4 * 1024 * 1024)),
            failures: Vec::new(),
        }
    }

    async fn send(&self, uri: &str, body: Option<&Value>) -> (StatusCode, Bytes) {
        let (method, body) = match body {
            Some(b) => (Method::POST, b.to_string()),
            None => (Method::GET, String::new()),
        };
        let (status, _, body) = send_req(&self.engine, method, uri, &[], body).await;
        (status, body)
    }

    fn expect(&mut self, what: &str, got: impl PartialEq<Value> + std::fmt::Debug, want: Value) {
        if got != want {
            self.failures
                .push(format!("{what}\n    got  {got:?}\n    want {want}"));
        }
    }

    async fn status(&mut self, uri: &str, want: StatusCode) {
        let (status, _) = self.send(uri, None).await;
        self.expect(uri, json!(status.as_u16()), json!(want.as_u16()));
    }

    /// `pick` reads the compared part out of the JSON response.
    async fn json(
        &mut self,
        uri: &str,
        body: Option<&Value>,
        pick: impl Fn(&Value) -> Value,
        want: Value,
    ) {
        let (status, bytes) = self.send(uri, body).await;
        let got = if status == StatusCode::OK {
            pick(&serde_json::from_slice(&bytes).unwrap())
        } else {
            json!(format!("{status}: {}", String::from_utf8_lossy(&bytes)))
        };
        self.expect(uri, got, want);
    }

    async fn point(&mut self, uri: &str, values: Value, names: Value) {
        self.json(
            uri,
            None,
            |v| json!([v["values"], v["band_names"]]),
            json!([values, names]),
        )
        .await;
    }

    async fn npy(&mut self, uri: &str, want: &[f64]) {
        let (status, body) = self.send(uri, None).await;
        let got = if status == StatusCode::OK {
            json!(npy_first_pixel(&body))
        } else {
            json!(format!("{status}: {}", String::from_utf8_lossy(&body)))
        };
        self.expect(uri, got, json!(want));
    }

    fn finish(self) {
        assert!(
            self.failures.is_empty(),
            "{} mismatches:\n{}",
            self.failures.len(),
            self.failures.join("\n")
        );
    }
}

const WEST: &str = "-5,5";
const EAST: &str = "5,5";

#[tokio::test]
async fn default_rasters_skip_a_non_trailing_alpha_band() {
    let mut c = Checks::new();
    let six = rgb_alpha_two_extra();
    let gray = tif(1, &[2, 0], 1, &[10, 255, 30], &[10, 0, 30]);
    // The second extra sample is alpha, so the first three samples are not the first three bands.
    let late = tif(1, &[0, 2, 0], 1, &[10, 20, 255, 40], &[10, 20, 0, 40]);
    let trailing = tif(
        2,
        &[0, 0, 2],
        1,
        &[10, 20, 30, 40, 50, 255],
        &[10, 20, 30, 40, 50, 0],
    );
    for (file, want) in [
        (&six, &[10.0, 20.0, 30.0, 50.0, 60.0][..]),
        (&gray, &[10.0, 30.0]),
        (&late, &[10.0, 20.0, 40.0]),
        (&trailing, &[10.0, 20.0, 30.0, 40.0, 50.0]),
        (&rgba(), &[10.0, 20.0, 30.0]),
    ] {
        let q = format!("url={}&return_mask=false", file.url());
        let item = stac_item(&[("data", file)]);
        let stac = format!("url={}&assets=data&return_mask=false", item.url());
        for uri in [
            format!("/cog/bbox/-9,1,-1,9/8x8.npy?{q}"),
            format!("/cog/bbox/-9,1,-1,9/8x8.npy?{q}&algorithm=floor"),
            format!("/cog/preview.npy?{q}"),
            format!("/cog/tiles/WebMercatorQuad/6/31/31.npy?{q}"),
            format!("/mosaic/tiles/WebMercatorQuad/6/31/31.npy?{q}"),
            format!("/stac/bbox/-9,1,-1,9/8x8.npy?{stac}"),
            format!("/stac/preview.npy?{stac}"),
            format!("/stac/tiles/WebMercatorQuad/6/31/31.npy?{stac}"),
        ] {
            c.npy(&uri, want).await;
        }
    }

    // GeoTIFF outputs hold the same planes.
    let (status, body) = c
        .send(
            &format!(
                "/cog/bbox/-9,1,-1,9/8x8.tif?url={}&return_mask=false",
                six.url()
            ),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let out = TempTestFile::write_bytes("alpha3332_out", "tif", &body);
    c.point(
        &format!("/cog/point/-5,5?url={}", out.url()),
        json!([10.0, 20.0, 30.0, 50.0, 60.0]),
        json!(["b1", "b2", "b3", "b4", "b5"]),
    )
    .await;

    // Explicit bands and expressions keep the file's numbering.
    let q = format!("url={}&return_mask=false", six.url());
    let bbox = "/cog/bbox/-9,1,-1,9/8x8.npy";
    c.npy(&format!("{bbox}?{q}&bidx=4"), &[255.0]).await;
    c.npy(&format!("{bbox}?{q}&bidx=6"), &[60.0]).await;
    c.npy(&format!("{bbox}?{q}&expression=b5%2Bb6"), &[110.0])
        .await;
    c.npy(&format!("{bbox}?{q}&expression=b4"), &[255.0]).await;

    // Pictures draw the first three data bands, transparent where alpha is zero.
    for (file, rgb) in [(&six, [10u8, 20, 30]), (&late, [10, 20, 40])] {
        let uri = format!("/cog/bbox/-10,-10,10,10/8x8.png?url={}", file.url());
        let (status, body) = c.send(&uri, None).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
        let img = cogzilla_codec::decode_png_image(&body).unwrap();
        assert_eq!(img.channels, 4, "{uri}");
        c.expect(
            &uri,
            json!([img.pixels[..4], img.pixels[7 * 4 + 3]]),
            json!([[rgb[0], rgb[1], rgb[2], 255], 0]),
        );
    }
    c.finish();
}

#[tokio::test]
async fn point_bidx_and_expression_use_file_band_numbers() {
    let mut c = Checks::new();
    for planar in [1, 2] {
        let six = tif(
            2,
            &[2, 0, 0],
            planar,
            &[10, 20, 30, 255, 50, 60],
            &[10, 20, 30, 0, 50, 60],
        );
        let url = |at: &str, q: &str| format!("/cog/point/{at}?url={}{q}", six.url());
        c.point(
            &url(WEST, ""),
            json!([10.0, 20.0, 30.0, 50.0, 60.0]),
            json!(["b1", "b2", "b3", "b5", "b6"]),
        )
        .await;
        c.point(&url(WEST, "&bidx=4"), json!([255.0]), json!(["b4"]))
            .await;
        c.point(&url(EAST, "&bidx=4"), json!([0.0]), json!(["b4"]))
            .await;
        c.point(&url(WEST, "&bidx=6"), json!([60.0]), json!(["b6"]))
            .await;
        c.point(
            &url(WEST, "&bidx=1&bidx=5&bidx=6"),
            json!([10.0, 50.0, 60.0]),
            json!(["b1", "b5", "b6"]),
        )
        .await;
        c.point(
            &url(WEST, "&expression=b5%2Bb6;b4"),
            json!([110.0, 255.0]),
            json!(["b1", "b2"]),
        )
        .await;
        c.status(&url(WEST, "&bidx=7"), StatusCode::BAD_REQUEST)
            .await;
        c.status(&url(WEST, "&expression=b7"), StatusCode::BAD_REQUEST)
            .await;
    }

    let four = rgba();
    let url = |at: &str, q: &str| format!("/cog/point/{at}?url={}{q}", four.url());
    let rgb = json!(["b1", "b2", "b3"]);
    c.point(&url(WEST, ""), json!([10.0, 20.0, 30.0]), rgb.clone())
        .await;
    c.point(&url(EAST, ""), json!([null, null, null]), rgb)
        .await;
    c.point(&url(WEST, "&bidx=4"), json!([128.0]), json!(["b4"]))
        .await;
    c.point(&url(EAST, "&bidx=4"), json!([0.0]), json!(["b4"]))
        .await;
    let one_four = json!(["b1", "b4"]);
    c.point(
        &url(WEST, "&bidx=1&bidx=4"),
        json!([10.0, 128.0]),
        one_four.clone(),
    )
    .await;
    c.point(&url(EAST, "&bidx=1&bidx=4"), json!([null, 0.0]), one_four)
        .await;
    c.status(&url(WEST, "&bidx=5"), StatusCode::BAD_REQUEST)
        .await;

    let gray = tif(1, &[2, 0], 1, &[10, 255, 30], &[10, 0, 30]);
    let url = |q: &str| format!("/cog/point/{WEST}?url={}{q}", gray.url());
    c.point(&url(""), json!([10.0, 30.0]), json!(["b1", "b3"]))
        .await;
    c.point(&url("&bidx=2"), json!([255.0]), json!(["b2"]))
        .await;
    c.point(&url("&bidx=3"), json!([30.0]), json!(["b3"])).await;
    c.finish();
}

#[tokio::test]
async fn batch_points_profiles_and_statistics_use_file_band_numbers() {
    let mut c = Checks::new();
    let six = rgb_alpha_two_extra();
    let points = json!({"coordinates": [[-5.0, 5.0], [5.0, 5.0]]});
    let line = json!({"type": "LineString", "coordinates": [[-9.0, 5.0], [-1.0, 5.0]]});
    let first = |v: &Value| json!([v["values"][0], v["band_names"]]);
    let last = |v: &Value| json!([v["values"][1], v["band_names"]]);
    for (q, values, names) in [
        (
            "",
            json!([10.0, 20.0, 30.0, 50.0, 60.0]),
            json!(["b1", "b2", "b3", "b5", "b6"]),
        ),
        ("&bidx=4", json!([255.0]), json!(["b4"])),
        ("&bidx=6&bidx=1", json!([60.0, 10.0]), json!(["b6", "b1"])),
        ("&expression=b5%2Bb6", json!([110.0]), json!(["b1"])),
        ("&expression=b4", json!([255.0]), json!(["b1"])),
    ] {
        let want = json!([values, names]);
        for (route, body) in [("points", &points), ("profile", &line)] {
            let uri = format!("/cog/{route}?url={}{q}&resampling=nearest", six.url());
            c.json(&uri, Some(body), first, want.clone()).await;
        }
    }
    let uri = format!("/cog/points?url={}&bidx=4", six.url());
    c.json(&uri, Some(&points), last, json!([[0.0], ["b4"]]))
        .await;

    let max = |v: &Value| {
        let bands = v.as_object().unwrap();
        bands
            .iter()
            .map(|(k, s)| (k.clone(), s["max"].clone()))
            .collect()
    };
    let uri = |q: &str| format!("/cog/statistics?url={}{q}", six.url());
    c.json(
        &uri(""),
        None,
        max,
        json!({"b1": 10.0, "b2": 20.0, "b3": 30.0, "b5": 50.0, "b6": 60.0}),
    )
    .await;
    c.json(&uri("&bidx=4"), None, max, json!({"b4": 255.0}))
        .await;
    c.json(&uri("&bidx=6"), None, max, json!({"b6": 60.0}))
        .await;
    c.finish();
}

#[tokio::test]
async fn stac_and_mosaic_points_use_file_band_numbers() {
    let mut c = Checks::new();
    let six = rgb_alpha_two_extra();
    let plain = tif(2, &[2], 1, &[1, 2, 3, 128], &[1, 2, 3, 0]);
    let item = stac_item(&[("data", &six), ("other", &plain)]);
    let points = json!({"coordinates": [[-5.0, 5.0]]});
    let single = |v: &Value| json!([v["values"], v["band_descriptions"]]);
    let batch = |v: &Value| json!([v["values"][0], v["band_descriptions"]]);
    for (q, want) in [
        (
            "assets=data",
            json!([
                [10.0, 20.0, 30.0, 50.0, 60.0],
                ["data_b1", "data_b2", "data_b3", "data_b5", "data_b6"]
            ]),
        ),
        ("assets=data&bidx=4", json!([[255.0], ["data_b4"]])),
        ("assets=data&bidx=6", json!([[60.0], ["data_b6"]])),
        (
            "assets=data&asset_bidx=data|4,6",
            json!([[255.0, 60.0], ["data_b4", "data_b6"]]),
        ),
        (
            "assets=data&asset_bidx=data|6&assets=other&asset_bidx=other|4",
            json!([[60.0, 128.0], ["data_b6", "other_b4"]]),
        ),
        (
            "assets=data&assets=other",
            json!([
                [10.0, 20.0, 30.0, 50.0, 60.0, 1.0, 2.0, 3.0],
                [
                    "data_b1", "data_b2", "data_b3", "data_b5", "data_b6", "other_b1", "other_b2",
                    "other_b3"
                ]
            ]),
        ),
    ] {
        let q = q.replace('|', "%7C");
        let uri = format!("/stac/point/{WEST}?url={}&{q}", item.url());
        c.json(&uri, None, single, want.clone()).await;
        let uri = format!("/stac/points?url={}&{q}", item.url());
        c.json(&uri, Some(&points), batch, want).await;
    }
    for (q, want) in [
        ("assets=data&expression=data_b6-data_b5", 10.0),
        ("assets=data&expression=data_b4", 255.0),
        (
            "assets=data|bidx=6&assets=other|bidx=3&expression=b1-b2",
            57.0,
        ),
        (
            "assets=data|bidx=4&assets=other|bidx=4&expression=b1-b2",
            127.0,
        ),
        (
            "assets=data|expression=b6-b5&assets=other|expression=b4&expression=b1%2Bb2",
            138.0,
        ),
    ] {
        let q = q.replace('|', "%7C");
        let uri = format!("/stac/point/{WEST}?url={}&{q}", item.url());
        c.json(&uri, None, |v| v["values"].clone(), json!([want]))
            .await;
        let uri = format!("/stac/points?url={}&{q}", item.url());
        c.json(
            &uri,
            Some(&points),
            |v| v["values"][0].clone(),
            json!([want]),
        )
        .await;
        let uri = format!(
            "/stac/bbox/-9,1,-1,9/8x8.npy?url={}&{q}&return_mask=false",
            item.url()
        );
        c.npy(&uri, &[want]).await;
    }

    let mosaic = TempTestFile::write_json(
        "alpha3332",
        &json!({
            "mosaicjson": "0.0.3", "minzoom": 0, "maxzoom": 8, "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0], "tiles": {"": [six.url()]}
        }),
    );
    for (q, values, names) in [
        (
            "",
            json!([10.0, 20.0, 30.0, 50.0, 60.0]),
            json!(["b1", "b2", "b3", "b5", "b6"]),
        ),
        ("&bidx=4", json!([255.0]), json!(["b4"])),
        ("&bidx=6", json!([60.0]), json!(["b6"])),
        ("&expression=b5%2Bb6", json!([110.0]), json!(["b1"])),
    ] {
        let want = json!([values, names]);
        let uri = format!("/mosaicjson/point/{WEST}?url={}{q}", mosaic.url());
        c.json(
            &uri,
            None,
            |v| json!([v["assets"][0]["values"], v["assets"][0]["band_names"]]),
            want.clone(),
        )
        .await;
        let uri = format!("/mosaicjson/points?url={}{q}", mosaic.url());
        c.json(
            &uri,
            Some(&points),
            |v| json!([v["values"][0], v["band_names"]]),
            want,
        )
        .await;
    }
    for (q, want) in [
        ("", &[10.0, 20.0, 30.0, 50.0, 60.0][..]),
        ("&bidx=6", &[60.0]),
        ("&pixel_selection=lastbandhigh", &[10.0, 20.0, 30.0, 50.0]),
        ("&pixel_selection=lastbandhigh&bidx=5&bidx=6", &[50.0]),
    ] {
        let uri = format!(
            "/mosaicjson/tiles/WebMercatorQuad/6/31/31.npy?url={}&return_mask=false{q}",
            mosaic.url()
        );
        c.npy(&uri, want).await;
    }
    c.finish();
}

#[tokio::test]
async fn mosaic_expressions_mix_scenes_with_and_without_alpha() {
    let mut c = Checks::new();
    let clear = rgba();
    let plain = TempTestFile::write_bytes(
        "alpha3332",
        "tif",
        &RawTiffBuilder::new(8, 8)
            .bands(3)
            .photometric(2)
            .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
            .pixels_u8(&[1, 2, 3].repeat(64))
            .build(),
    );
    let mosaic = TempTestFile::write_json(
        "alpha3332",
        &json!({
            "mosaicjson": "0.0.3", "minzoom": 0, "maxzoom": 8, "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0], "tiles": {"": [clear.url(), plain.url()]}
        }),
    );
    // The RGBA scene is transparent in the east, where the RGB scene shows through.
    let points = json!({"coordinates": [[-5.0, 5.0], [5.0, 5.0]]});
    for (q, want) in [
        ("&expression=b1%2Bb3", json!([[40.0], [4.0]])),
        ("&expression=b1%3E5", json!([[1.0], [0.0]])),
        ("&expression=b4", json!([[128.0], [0.0]])),
        ("&bidx=3", json!([[30.0], [3.0]])),
    ] {
        let uri = format!("/mosaicjson/points?url={}{q}", mosaic.url());
        c.json(&uri, Some(&points), |v| v["values"].clone(), want)
            .await;
    }
    c.finish();
}

fn mosaic(scenes: &[&TempTestFile]) -> TempTestFile {
    let urls: Vec<_> = scenes.iter().map(|s| s.url()).collect();
    TempTestFile::write_json(
        "alpha3332",
        &json!({
            "mosaicjson": "0.0.3", "minzoom": 0, "maxzoom": 8, "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0], "tiles": {"": urls}
        }),
    )
}

/// Pixel at the middle of a decoded picture.
fn png_middle(body: &[u8]) -> Vec<u8> {
    let img = cogzilla_codec::decode_png_image(body).unwrap();
    let (w, h, n) = (
        img.width as usize,
        img.height as usize,
        usize::from(img.channels),
    );
    let at = (h / 2 * w + w / 2) * n;
    img.pixels[at..at + n].to_vec()
}

const WEST_TILE: &str = "/mosaicjson/tiles/WebMercatorQuad/6/31/31";
const EAST_TILE: &str = "/mosaicjson/tiles/WebMercatorQuad/6/32/31";

#[tokio::test]
async fn mosaic_scenes_each_skip_their_own_alpha_band() {
    let mut c = Checks::new();
    let trailing = tif(
        2,
        &[0, 0, 2],
        1,
        &[10, 20, 30, 45, 55, 255],
        &[10, 20, 30, 45, 55, 0],
    );
    let middle = tif(
        2,
        &[2, 0, 0],
        1,
        &[110, 120, 130, 255, 155, 165],
        &[110, 120, 130, 255, 155, 165],
    );
    let doc = mosaic(&[&trailing, &middle]);
    let q = format!("url={}&return_mask=false", doc.url());
    let mean = format!("{WEST_TILE}.npy?{q}&pixel_selection=mean");
    c.npy(&mean, &[60.0, 70.0, 80.0, 100.0, 110.0]).await;
    c.npy(&format!("{mean}&algorithm=floor"), &[60.0, 70.0, 80.0])
        .await;
    // Named bands are the same file band in every scene, alpha or not.
    c.npy(&format!("{mean}&bidx=4"), &[150.0]).await;
    c.npy(&format!("{mean}&bidx=6"), &[210.0]).await;
    c.npy(&format!("{mean}&bidx=5&bidx=1"), &[105.0, 60.0])
        .await;
    c.npy(&format!("{mean}&expression=b5"), &[105.0]).await;

    // A preset reads the first data bands of each scene: here file bands 1 to 4, and 1, 2, 3, 5.
    let bsi = json!(-0.268);
    let round = |v: f64| (v * 1e3).round() / 1e3;
    let uri = format!("{mean}&expression=bsi");
    let (status, body) = c.send(&uri, None).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    c.expect(&uri, json!(round(npy_first_pixel(&body)[0])), bsi.clone());

    // The first scene is far from these, so the second is drawn in the style made for the first.
    let one = [10, 20, 30, 45, 55, 255];
    let far = tif_over([-10.0, -10.0, -5.0, 10.0], 2, &[0, 0, 2], 1, &one, &one);
    let doc = mosaic(&[&far, &middle]);
    let q = format!("url={}&return_mask=false", doc.url());
    let second = [110.0, 120.0, 130.0, 155.0, 165.0];
    for uri in [
        format!("{EAST_TILE}.npy?{q}"),
        format!("{EAST_TILE}.npy?{q}&buffer=1"),
        format!("/mosaicjson/bbox/1,1,9,9/8x8.npy?{q}"),
        format!(
            "/mosaic/tiles/WebMercatorQuad/6/32/31.npy?url={}&url={}&return_mask=false",
            far.url(),
            middle.url()
        ),
    ] {
        c.npy(&uri, &second).await;
    }

    let doc = mosaic(&[&trailing, &middle]);
    let mean_of = |v: &Value| {
        let bands = v.as_object().unwrap().values();
        bands.map(|s| s["mean"].clone()).collect()
    };
    let area = json!({"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon",
        "coordinates": [[[-9.0, 1.0], [-1.0, 1.0], [-1.0, 9.0], [-9.0, 9.0], [-9.0, 1.0]]]
    }});
    let pick = |v: &Value| mean_of(&v["properties"]["statistics"]);
    for (extra, want) in [
        ("", json!([60.0, 70.0, 80.0, 100.0, 110.0])),
        ("&bidx=5", json!([105.0])),
        ("&max_size=2", json!([60.0, 70.0, 80.0, 100.0, 110.0])),
    ] {
        let uri = format!(
            "/mosaicjson/statistics?url={}&pixel_selection=mean{extra}",
            doc.url()
        );
        c.json(&uri, Some(&area), pick, want).await;
    }

    for extra in ["", "&max_size=2"] {
        let uri = format!(
            "/mosaicjson/statistics?url={}&pixel_selection=mean&expression=bsi{extra}",
            doc.url()
        );
        let first = |v: &Value| json!(round(pick(v)[0].as_f64().unwrap()));
        c.json(&uri, Some(&area), first, bsi.clone()).await;
    }

    // 64-bit whole numbers are folded exactly, by a reader of their own.
    let wide = |extra: &[u16], bands: [i64; 4]| {
        let px: Vec<u8> = bands.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(8, 8)
            .bounds([-10.0, -10.0, 10.0, 10.0])
            .extra_samples(extra)
            .build_raw_ifd(4, 64, 2, &px.repeat(64));
        TempTestFile::write_bytes("alpha3332", "tif", &tif)
    };
    let big = (1i64 << 53) as f64;
    let low = wide(&[0, 0, 2], [1, 2, 3, i64::MAX]);
    let high = wide(&[2, 0, 0], [1 << 53, i64::MAX, 5, 7]);
    let doc = mosaic(&[&low, &high]);
    let uri = format!(
        "{WEST_TILE}.npy?url={}&pixel_selection=highest&return_mask=false",
        doc.url()
    );
    c.npy(&uri, &[big, 5.0, 7.0]).await;

    // A picture's third channel is file band 3 of one scene and band 4 of the other.
    let plain = tif(1, &[0, 0, 2], 1, &[10, 20, 30, 255], &[10, 20, 30, 0]);
    let late = tif(1, &[0, 2, 0], 1, &[40, 50, 255, 60], &[40, 50, 255, 60]);
    let doc = mosaic(&[&plain, &late]);
    for (tile, want) in [
        (WEST_TILE, [10u8, 20, 30, 255]),
        (EAST_TILE, [40, 50, 60, 255]),
    ] {
        for extra in ["", "&pixel_selection=first&buffer=1"] {
            let uri = format!("{tile}.png?url={}{extra}", doc.url());
            let (status, body) = c.send(&uri, None).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            let mut got = png_middle(&body);
            got.resize(4, 255);
            c.expect(&uri, json!(got), json!(want));
        }
    }
    c.finish();
}

#[tokio::test]
async fn named_presets_use_the_data_bands() {
    let mut c = Checks::new();
    let gray = tif(1, &[2, 0], 1, &[10, 255, 100], &[10, 0, 100]);
    let item = stac_item(&[("data", &gray)]);
    let doc = mosaic(&[&gray]);
    let points = json!({"coordinates": [[-5.0, 5.0]]});
    let line = json!({"type": "LineString", "coordinates": [[-9.0, 5.0], [-1.0, 5.0]]});
    let round = |v: &Value| match v {
        Value::Array(vs) => vs
            .iter()
            .map(|v| v.as_f64().unwrap())
            // Rasters take logarithms in `f32`, to about 0.01.
            .map(|v| {
                let to = if v.abs() < 1.0 { 1e3 } else { 10.0 };
                (v * to).round() / to
            })
            .collect(),
        other => other.clone(),
    };
    let sar = json!([10.0, 20.0, -10.0]);
    for (expr, want) in [
        ("ndwi", json!([-0.818])),
        ("sar_rgb", sar.clone()),
        // Bands written out are the file's.
        ("(b1-b2)/(b1%2Bb2)", json!([-0.925])),
    ] {
        let cog = format!("url={}&expression={expr}", gray.url());
        let stac = format!("url={}&assets=data&expression={expr}", item.url());
        let mos = format!("url={}&expression={expr}", doc.url());
        for uri in [
            format!("/cog/points?{cog}"),
            format!("/stac/points?{stac}"),
            format!("/mosaicjson/points?{mos}"),
        ] {
            c.json(
                &uri,
                Some(&points),
                |v| round(&v["values"][0]),
                want.clone(),
            )
            .await;
        }
        c.json(
            &format!("/cog/profile?{cog}&resampling=nearest"),
            Some(&line),
            |v| round(&v["values"][0]),
            want.clone(),
        )
        .await;
        for uri in [
            format!("/cog/bbox/-9,1,-1,9/8x8.npy?{cog}&return_mask=false"),
            format!("/stac/bbox/-9,1,-1,9/8x8.npy?{stac}&return_mask=false"),
            format!("{WEST_TILE}.npy?{mos}&return_mask=false"),
        ] {
            let (status, body) = c.send(&uri, None).await;
            let got = if status == StatusCode::OK {
                round(&json!(npy_first_pixel(&body)))
            } else {
                json!(format!("{status}: {}", String::from_utf8_lossy(&body)))
            };
            c.expect(&uri, got, want.clone());
        }
        // One output per part: single points and statistics have no three-band preset.
        if expr == "sar_rgb" {
            continue;
        }
        c.json(
            &format!("/cog/point/{WEST}?{cog}"),
            None,
            |v| round(&v["values"]),
            want.clone(),
        )
        .await;
        c.json(
            &format!("/stac/point/{WEST}?{stac}"),
            None,
            |v| round(&v["values"]),
            want.clone(),
        )
        .await;
        c.json(
            &format!("/mosaicjson/point/{WEST}?{mos}"),
            None,
            |v| round(&v["assets"][0]["values"]),
            want.clone(),
        )
        .await;
        for uri in [
            format!("/cog/statistics?{cog}"),
            format!("/stac/statistics?{stac}"),
        ] {
            c.json(
                &uri,
                None,
                |v| {
                    let bands = v.as_object().unwrap().values();
                    round(&bands.map(|s| s["max"].clone()).collect())
                },
                want.clone(),
            )
            .await;
        }
    }

    // Bands chosen for the asset come before its default ones.
    let six = rgb_alpha_two_extra();
    let item = stac_item(&[("data", &six)]);
    let q = format!("url={}&assets=data%7Cbidx=5,1&expression=ndwi", item.url());
    let want = json!([0.667]);
    let single = |v: &Value| round(&v["values"]);
    c.json(
        &format!("/stac/point/{WEST}?{q}"),
        None,
        single,
        want.clone(),
    )
    .await;
    let batch = |v: &Value| round(&v["values"][0]);
    c.json(
        &format!("/stac/points?{q}"),
        Some(&points),
        batch,
        want.clone(),
    )
    .await;
    let uri = format!("/stac/bbox/-9,1,-1,9/8x8.npy?{q}&return_mask=false");
    let (status, body) = c.send(&uri, None).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    c.expect(&uri, round(&json!(npy_first_pixel(&body))), want);

    // Three data bands are too few for a four-band preset, whatever reads them.
    let four = rgba();
    let item = stac_item(&[("data", &four)]);
    let doc = mosaic(&[&four]);
    let cog = format!("url={}&expression=bsi", four.url());
    let stac = format!("url={}&assets=data&expression=bsi", item.url());
    let mos = format!("url={}&expression=bsi", doc.url());
    for (uri, body) in [
        (format!("/cog/point/{WEST}?{cog}"), None),
        (format!("/cog/points?{cog}"), Some(&points)),
        (format!("/cog/profile?{cog}"), Some(&line)),
        (format!("/cog/bbox/-9,1,-1,9/8x8.npy?{cog}"), None),
        (format!("/cog/preview.png?{cog}&rescale=p2,p98"), None),
        (format!("/cog/statistics?{cog}"), None),
        (format!("/stac/point/{WEST}?{stac}"), None),
        (format!("/stac/points?{stac}"), Some(&points)),
        (format!("/stac/bbox/-9,1,-1,9/8x8.npy?{stac}"), None),
        (format!("/stac/statistics?{stac}"), None),
        (format!("/mosaicjson/point/{WEST}?{mos}"), None),
        (format!("/mosaicjson/points?{mos}"), Some(&points)),
        (format!("{WEST_TILE}.npy?{mos}"), None),
    ] {
        let (status, body) = c.send(&uri, body).await;
        let detail = String::from_utf8_lossy(&body);
        let named = detail.contains("requires 4 bands, got 3");
        c.expect(&uri, json!([status.as_u16(), named]), json!([400, true]));
    }
    c.finish();
}

#[tokio::test]
async fn mosaic_quality_statistics_score_data_bands_and_read_named_ones() {
    let mut c = Checks::new();
    let a = rgb_alpha_two_extra();
    let b = [10, 20, 30, 255, 40, 70];
    let b = tif(2, &[2, 0, 0], 1, &b, &b);
    let doc = mosaic(&[&a, &b]);
    let area = json!({"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon",
        "coordinates": [[[-9.0, 1.0], [-1.0, 1.0], [-1.0, 9.0], [-9.0, 9.0], [-9.0, 1.0]]]
    }});
    // The score sees the data bands as b1..b5, so its b4 is file band 5: 50 against 40.
    for (method, expr, want) in [
        ("qualityhigh", "b6", 60.0),
        ("qualitylow", "b6", 70.0),
        ("qualityhigh", "b6%2Bb4", 315.0),
        ("qualitylow", "b6-b5", 30.0),
    ] {
        let q = format!(
            "url={}&pixel_selection={method}&quality_expr=b4&expression={expr}",
            doc.url()
        );
        c.json(
            &format!("/mosaicjson/statistics?{q}"),
            Some(&area),
            |v| v["properties"]["statistics"]["b1"]["mean"].clone(),
            json!(want),
        )
        .await;
        c.npy(&format!("{WEST_TILE}.npy?{q}&return_mask=false"), &[want])
            .await;
    }
    c.finish();
}

#[tokio::test]
async fn auto_rescale_of_a_stack_uses_its_slots() {
    let mut c = Checks::new();
    // As many samples as the stack has slots, with alpha in the second one.
    let first = tif(1, &[2, 0, 0], 1, &[10, 255, 1, 1], &[20, 255, 2, 2]);
    let one = |l: u8, r: u8| tif(1, &[], 1, &[l], &[r]);
    let rest = [one(100, 200), one(1, 3), one(30, 60)];
    let urls: Vec<_> = std::iter::once(&first)
        .chain(&rest)
        .map(|f| format!("url={}", f.url()))
        .collect();
    let q = format!("{}&rescale=p0,p100", urls.join("&"));
    for (tile, want) in [("6/31/31", [0u8; 3]), ("6/32/31", [255; 3])] {
        let uri = format!("/cog/tiles/WebMercatorQuad/{tile}.png?{q}");
        let (status, body) = c.send(&uri, None).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        c.expect(&uri, json!(png_middle(&body)[..3]), json!(want));
    }
    c.finish();
}

#[tokio::test]
async fn mosaic_statistics_leave_out_a_scene_with_too_few_data_bands() {
    let mut c = Checks::new();
    let four = tif(1, &[0, 0, 0], 1, &[10, 20, 30, 40], &[10, 20, 30, 40]);
    let rgba = tif(2, &[2], 1, &[110, 120, 130, 255], &[110, 120, 130, 255]);
    let area = json!({"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon",
        "coordinates": [[[-9.0, 1.0], [-1.0, 1.0], [-1.0, 9.0], [-9.0, 9.0], [-9.0, 1.0]]]
    }});
    let means = |v: &Value| {
        let stats = v["properties"]["statistics"].as_object().unwrap();
        stats.values().map(|s| s["mean"].clone()).collect::<Value>()
    };
    let four_first = mosaic(&[&four, &rgba]);
    let rgba_first = mosaic(&[&rgba, &four]);
    // On the scenes' own grid, then resampled.
    for size in ["", "&max_size=2", "&width=4&height=4"] {
        for (doc, method, want) in [
            // The fourth band must not be averaged with alpha.
            (&four_first, "mean", json!([10.0, 20.0, 30.0, 40.0])),
            (&four_first, "highest", json!([10.0, 20.0, 30.0, 40.0])),
            (&rgba_first, "mean", json!([60.0, 70.0, 80.0])),
            (&four_first, "count", json!([2.0])),
            (&rgba_first, "count", json!([2.0])),
        ] {
            let uri = format!(
                "/mosaicjson/statistics?url={}&pixel_selection={method}{size}",
                doc.url()
            );
            c.json(&uri, Some(&area), means, want).await;
        }
        // A band asked for by number is read of every scene: 40 and 255, whose mean is cut to
        // a whole number.
        let uri = format!(
            "/mosaicjson/statistics?url={}&pixel_selection=mean&bidx=4{size}",
            four_first.url()
        );
        c.json(&uri, Some(&area), means, json!([147.0])).await;
    }
    // The score band is ambiguous when the scenes do not agree on their bands.
    let uri = format!(
        "/mosaicjson/statistics?url={}&pixel_selection=lastbandhigh&max_size=2",
        four_first.url()
    );
    let (status, body) = c.send(&uri, Some(&area)).await;
    let detail = String::from_utf8_lossy(&body);
    let named = detail.contains("same band layout");
    c.expect(&uri, json!([status.as_u16(), named]), json!([400, true]));
    c.finish();
}

#[tokio::test]
async fn expressions_over_chosen_asset_bands_agree_on_every_route() {
    let mut c = Checks::new();
    let six = rgb_alpha_two_extra();
    let item = stac_item(&[("data", &six)]);
    let points = json!({"coordinates": [[-5.0, 5.0]]});
    let line = json!({"type": "LineString", "coordinates": [[-9.0, 5.0], [-1.0, 5.0]]});
    for (expr, want) in [
        // By name, the file's bands. By position, those chosen: 5, then 1.
        ("data_b5", 50.0),
        ("data_b1", 10.0),
        ("data", 50.0),
        ("b1", 50.0),
        ("b2", 10.0),
        ("data_b1%2Bb1", 60.0),
    ] {
        let q = format!(
            "url={}&assets=data%7Cbidx=5,1&expression={expr}",
            item.url()
        );
        let uri = format!("/stac/point/{WEST}?{q}");
        c.json(&uri, None, |v| v["values"].clone(), json!([want]))
            .await;
        for (uri, body) in [
            (format!("/stac/points?{q}"), &points),
            (format!("/stac/profile?{q}&resampling=nearest"), &line),
        ] {
            c.json(&uri, Some(body), |v| v["values"][0].clone(), json!([want]))
                .await;
        }
        let uri = format!("/stac/bbox/-9,1,-1,9/8x8.npy?{q}&return_mask=false");
        c.npy(&uri, &[want]).await;
    }

    // One chosen band is too few for a two-band preset; the default bands do not stand in.
    // Neither is a position past the chosen bands a band of the file.
    let cog = format!("url={}", six.url());
    let mos = mosaic(&[&six]);
    let mos = format!("url={}", mos.url());
    let stac = format!("url={}&assets=data", item.url());
    let few = "requires 2 bands, got 1";
    let mut bad = Vec::new();
    for (q, detail) in [
        (format!("{stac}%7Cbidx=5&expression=ndwi"), few),
        (format!("{stac}&bidx=5&expression=ndwi"), few),
        (format!("{stac}%7Cbidx=5&expression=sar_rgb"), few),
        (
            format!("{stac}%7Cbidx=5,1&expression=b3"),
            "(2 bands chosen)",
        ),
        (
            format!("{stac}%7Cbidx=5,1&expression=data_b4"),
            "band 4 of asset 'data' is not read",
        ),
    ] {
        if !q.ends_with("sar_rgb") {
            // Has no single value, and so no point.
            bad.push((format!("/stac/point/{WEST}?{q}"), None, detail));
        }
        bad.push((format!("/stac/points?{q}"), Some(&points), detail));
        bad.push((format!("/stac/profile?{q}"), Some(&line), detail));
        bad.push((format!("/stac/bbox/-9,1,-1,9/8x8.npy?{q}"), None, detail));
    }
    let q = "bidx=5&expression=ndwi";
    for (uri, body) in [
        (format!("/cog/point/{WEST}?{cog}&{q}"), None),
        (format!("/cog/points?{cog}&{q}"), Some(&points)),
        (format!("/cog/profile?{cog}&{q}"), Some(&line)),
        (format!("/cog/bbox/-9,1,-1,9/8x8.npy?{cog}&{q}"), None),
        (format!("/cog/statistics?{cog}&{q}"), None),
        (format!("/mosaicjson/point/{WEST}?{mos}&{q}"), None),
        (format!("/mosaicjson/points?{mos}&{q}"), Some(&points)),
        (format!("{WEST_TILE}.npy?{mos}&{q}"), None),
    ] {
        bad.push((uri, body, few));
    }
    for (uri, body, detail) in bad {
        let (status, body) = c.send(&uri, body).await;
        let text = String::from_utf8_lossy(&body);
        let got = json!([status.as_u16(), text.contains(detail)]);
        if got != json!([400, true]) {
            c.expect(&format!("{uri} {text}"), got, json!([400, true]));
        }
    }

    // Enough of them are the preset's operands, in the order given.
    let q = "bidx=5&bidx=1&expression=diff";
    for (uri, body, batch) in [
        (format!("/cog/point/{WEST}?{cog}&{q}"), None, false),
        (format!("/cog/points?{cog}&{q}"), Some(&points), true),
        (format!("/stac/point/{WEST}?{stac}&{q}"), None, false),
        (format!("/stac/points?{stac}&{q}"), Some(&points), true),
        (format!("/mosaicjson/points?{mos}&{q}"), Some(&points), true),
    ] {
        let pick = |v: &Value| if batch { &v["values"][0] } else { &v["values"] }.clone();
        c.json(&uri, body, pick, json!([40.0])).await;
    }
    let uri = format!("/cog/bbox/-9,1,-1,9/8x8.npy?{cog}&{q}&return_mask=false");
    c.npy(&uri, &[40.0]).await;
    c.finish();
}
