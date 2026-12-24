//! `/point` and `/points` report GDAL band descriptions; `info.geojson` Features carry `bbox`.

use std::sync::Arc;

use cogzilla_tiff::fixture::GeoTiffBuilder;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, send_req};

const BOUNDS: [f64; 4] = [-10.0, -10.0, 10.0, 10.0];

/// A COG whose band `i` holds `10 * (i + 1)`; an empty description is left out.
fn cog(descriptions: &[&str]) -> TempTestFile {
    let items: String = descriptions
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.is_empty())
        .map(|(i, d)| {
            format!(r#"<Item name="DESCRIPTION" sample="{i}" role="description">{d}</Item>"#)
        })
        .collect();
    let bands = descriptions.len() as u16;
    let pixels: Vec<u8> = (1..=bands).map(|b| 10 * b as u8).collect();
    let tif = GeoTiffBuilder::new(4, 4)
        .bounds(BOUNDS)
        .epsg(4326)
        .gdal_metadata(format!("<GDALMetadata>{items}</GDALMetadata>"))
        .build_raw_ifd(bands, 8, 1, &pixels.repeat(16));
    TempTestFile::write_bytes("band_desc", "tif", &tif)
}

fn item(asset: &TempTestFile, extra: Value) -> TempTestFile {
    let mut doc = json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "desc",
        "properties": {"datetime": "2024-01-01T00:00:00Z"}, "links": [],
        "assets": {"img": {"href": asset.url(), "type": "image/tiff; application=geotiff"}}
    });
    doc.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    TempTestFile::write_json("band_desc_item", &doc)
}

#[derive(Default)]
struct Checks {
    engine: Option<Arc<TileEngine>>,
    failures: Vec<String>,
}

impl Checks {
    async fn body(&mut self, uri: &str, points: bool) -> Option<Value> {
        let engine = self
            .engine
            .get_or_insert_with(|| Arc::new(TileEngine::new(4 * 1024 * 1024)));
        let (method, body) = if points {
            (
                Method::POST,
                json!({"coordinates": [[0.0, 0.0]]}).to_string(),
            )
        } else {
            (Method::GET, String::new())
        };
        let (status, _, bytes) = send_req(engine, method.clone(), uri, &[], body).await;
        if status == StatusCode::OK {
            return Some(serde_json::from_slice(&bytes).unwrap());
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        self.failures
            .push(format!("{method} {uri}: {status} {text}"));
        None
    }

    fn eq(&mut self, what: &str, got: &Value, want: &Value) {
        if got != want {
            self.failures
                .push(format!("{what}\n  got  {got}\n  want {want}"));
        }
    }

    /// Check `band_descriptions` of `GET {family}/point` and `POST {family}/points`.
    async fn both(&mut self, family: &str, query: &str, want: Value) {
        for points in [false, true] {
            let uri = if points {
                format!("/{family}/points?{query}")
            } else {
                format!("/{family}/point/0,0?{query}")
            };
            if let Some(body) = self.body(&uri, points).await {
                self.eq(&uri, &body["band_descriptions"], &want);
            }
        }
    }

    fn finish(self) {
        assert!(self.failures.is_empty(), "{}", self.failures.join("\n"));
    }
}

#[tokio::test]
async fn cog_points_report_gdal_band_descriptions() {
    let mut c = Checks::default();
    let rgb = cog(&["red", "green", "blue"]);
    let partial = cog(&["red", "", "blue"]);
    let uri = format!("/cog/info?url={}", rgb.url());
    if let Some(body) = c.body(&uri, false).await {
        let want = json!([["b1", "red"], ["b2", "green"], ["b3", "blue"]]);
        c.eq(&uri, &body["band_descriptions"], &want);
    }
    let unnamed = cog(&["", "", ""]);
    for (file, names) in [
        (&rgb, json!(["red", "green", "blue"])),
        (&partial, json!(["red", "b2", "blue"])),
        (&unnamed, json!(["b1", "b2", "b3"])),
    ] {
        c.both("cog", &format!("url={}", file.url()), names).await;
    }
    let url = format!("url={}", rgb.url());
    c.both(
        "cog",
        &format!("{url}&bidx=3&bidx=1"),
        json!(["blue", "red"]),
    )
    .await;
    c.both(
        "cog",
        &format!("{url}&expression=b1%2Bb2"),
        json!(["b1+b2"]),
    )
    .await;
    let uri = format!("/cog/points?{url}");
    if let Some(body) = c.body(&uri, true).await {
        c.eq(&uri, &body["band_names"], &json!(["b1", "b2", "b3"]));
        c.eq(&uri, &body["values"], &json!([[10.0, 20.0, 30.0]]));
    }

    // Several datasets stack their first bands.
    let nir = cog(&["nir"]);
    let bare = cog(&[""]);
    let urls = format!("url={}&url={}", nir.url(), bare.url());
    c.both("cog", &urls, json!(["nir", "b2"])).await;
    c.both(
        "cog",
        &format!("{urls}&bidx=2&bidx=1"),
        json!(["b2", "nir"]),
    )
    .await;
    c.finish();
}

#[tokio::test]
async fn stac_points_report_gdal_band_descriptions() {
    let mut c = Checks::default();
    let rgb = cog(&["red", "green", "blue"]);
    let partial = cog(&["red", "", "blue"]);
    let full = item(&rgb, json!({"bbox": BOUNDS}));
    let gaps = item(&partial, json!({"bbox": BOUNDS}));
    let url = format!("url={}&assets=img", full.url());
    for (q, want) in [
        ("", json!(["img_red", "img_green", "img_blue"])),
        ("&bidx=3&bidx=1", json!(["img_blue", "img_red"])),
        ("&asset_bidx=img%7C3,1", json!(["img_blue", "img_red"])),
        ("&expression=b1%2Bb2", json!(["img_b1+img_b2"])),
    ] {
        c.both("stac", &format!("{url}{q}"), want).await;
    }
    c.both(
        "stac",
        &format!("url={}&assets=img", gaps.url()),
        json!(["img_red", "img_b2", "img_blue"]),
    )
    .await;
    let one = cog(&["nir"]);
    let single = item(&one, json!({"bbox": BOUNDS}));
    c.both(
        "stac",
        &format!("url={}&assets=img&asset_as_band=true", single.url()),
        json!(["img"]),
    )
    .await;
    c.both(
        "stac",
        &format!("{url}&asset_bidx=img%7C2&asset_as_band=true"),
        json!(["img"]),
    )
    .await;

    // Two assets, then two epochs.
    let pair = item(
        &rgb,
        json!({"bbox": BOUNDS, "assets": {
            "img": {"href": rgb.url(), "type": "image/tiff; application=geotiff"},
            "extra": {"href": one.url(), "type": "image/tiff; application=geotiff"}
        }}),
    );
    c.both(
        "stac",
        &format!("url={}&assets=img&assets=extra", pair.url()),
        json!(["img_red", "img_green", "img_blue", "extra_nir"]),
    )
    .await;
    c.both(
        "stac",
        &format!(
            "url={}&assets=img&assets=extra&asset_bidx=img%7C3",
            pair.url()
        ),
        json!(["img_blue", "extra_nir"]),
    )
    .await;
    let epochs = format!("url={}&url={}&assets=img", full.url(), gaps.url());
    c.both(
        "stac",
        &epochs,
        json!([
            "t1:img_red",
            "t1:img_green",
            "t1:img_blue",
            "t2:img_red",
            "t2:img_b2",
            "t2:img_blue"
        ]),
    )
    .await;
    c.both(
        "stac",
        &format!("{epochs}&bidx=3&bidx=1"),
        json!(["t1:img_blue", "t1:img_red", "t2:img_blue", "t2:img_red"]),
    )
    .await;
    c.both(
        "stac",
        &format!("{epochs}&expression=t2_img_b1-t1_img_b1"),
        json!(["t2:img_b1-t1:img_b1"]),
    )
    .await;
    c.finish();
}

#[tokio::test]
async fn stac_and_zarr_info_geojson_carry_bbox() {
    let mut c = Checks::default();
    let rgb = cog(&["red", "green", "blue"]);
    let geometry = json!({"type": "Polygon", "coordinates": [[
        [1.0, 2.0], [3.0, 2.0], [3.0, 5.0], [1.0, 5.0], [1.0, 2.0]
    ]]});
    let with_bbox = item(&rgb, json!({"bbox": BOUNDS, "geometry": geometry}));
    let geometry_only = item(&rgb, json!({"geometry": geometry}));
    let neither = item(&rgb, json!({}));
    let second = item(&rgb, json!({"bbox": [-5.0, -5.0, 20.0, 5.0]}));
    let epochs = format!("{}&url={}", with_bbox.url(), second.url());
    for (url, want) in [
        (with_bbox.url(), json!(BOUNDS)),
        (geometry_only.url(), json!([1.0, 2.0, 3.0, 5.0])),
        (neither.url(), json!([-180.0, -90.0, 180.0, 90.0])),
    ] {
        let uri = format!("/stac/info.geojson?url={url}&assets=img");
        if let Some(body) = c.body(&uri, false).await {
            c.eq(&uri, &body["bbox"], &want);
        }
    }
    let uri = format!("/stac/info.geojson?url={epochs}&assets=img");
    if let Some(body) = c.body(&uri, false).await {
        let ring = &body["geometry"]["coordinates"][0];
        let want = json!([ring[0][0], ring[0][1], ring[2][0], ring[2][1]]);
        c.eq(&uri, &body["bbox"], &want);
    }

    let dir = TempTestFile::reserve("info_bbox", "zarr");
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .lat_lon_f64(&[20.5, 21.5], &[10.5, 11.5])
        .array_meta(
            "temp",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["y", "x"],
            Value::Null,
            json!({}),
        )
        .chunk("temp", &[0, 0], 1.0_f32.to_le_bytes().repeat(4))
        .write_to_dir(&dir.path);
    let uri = format!("/zarr/info.geojson?url={}", dir.url());
    if let Some(body) = c.body(&uri, false).await {
        c.eq(&uri, &body["bbox"], &json!([10.0, 20.0, 12.0, 22.0]));
    }
    let _ = std::fs::remove_dir_all(&dir.path);
    c.finish();
}
