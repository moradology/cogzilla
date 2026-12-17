use super::{GeoTiffBuilder, PathBuf, TempDir, TestServer, json};

const BOUNDS: [f64; 4] = [
    -122.6953125,
    37.71859032558816,
    -122.34375,
    37.996162679728116,
];
const TILE: &str = "/mosaicjson/tiles/WebMercatorQuad/10/163/395";
const GEOGRAPHIC_TILE: &str = "/mosaicjson/tiles/WorldCRS84Quad/10/326/296";
const BBOX: &str =
    "/mosaicjson/bbox/-122.6953125,37.71859032558816,-122.34375,37.996162679728116/64x64";

fn scene(tmp: &TempDir, name: &str, bands: &[u64], bits: u16, nodata: u64) -> PathBuf {
    let path = tmp.join(name);
    let pixel: Vec<u8> = bands
        .iter()
        .flat_map(|v| v.to_le_bytes().into_iter().take(usize::from(bits / 8)))
        .collect();
    GeoTiffBuilder::new(64, 64)
        .bands(bands.len() as u16)
        .bps(bits)
        .sample_format(1)
        .geo_4326_bbox(BOUNDS)
        .nodata(nodata.to_string())
        .pixels_bytes(pixel.repeat(64 * 64))
        .write(&path);
    path
}

fn mosaic(tmp: &TempDir, name: &str, scenes: &[PathBuf]) -> PathBuf {
    tmp.write_json(
        name,
        &json!({
            "mosaicjson": "0.0.3",
            "minzoom": 8, "maxzoom": 12, "quadkey_zoom": 10,
            "bounds": BOUNDS, "center": [-122.5, 37.85, 10],
            "tiles": {"0230102033": scenes},
        }),
    )
}

fn centre_rgba(png: &[u8]) -> [u8; 4] {
    let (width, height, pixels) = crate::common::decode_png_rgba(png);
    let centre = ((height / 2) * width + width / 2) as usize * 4;
    pixels[centre..centre + 4].try_into().unwrap()
}

#[tokio::test]
async fn mosaic_selection_preserves_exact_scores_across_output_formats() {
    let tmp = TempDir::new("mosaic_exact_scores");
    let srv = TestServer::start().await;
    for (bits, score) in [(32, 1 << 24), (64, 1 << 53)] {
        let low = scene(&tmp, &format!("low_{bits}.tif"), &[40, score], bits, 0);
        let high = scene(
            &tmp,
            &format!("high_{bits}.tif"),
            &[220, score + 1],
            bits,
            0,
        );
        for (i, scenes) in [[low.clone(), high.clone()], [high, low]]
            .into_iter()
            .enumerate()
        {
            let path = mosaic(&tmp, &format!("scores_{bits}_{i}.json"), &scenes);
            for (method, expected) in [("lastbandhigh", 220), ("lastbandlow", 40)] {
                for route in [TILE, BBOX] {
                    let query = format!(
                        "url={}&pixel_selection={method}&return_mask=false",
                        path.display()
                    );
                    let png = srv
                        .get_png(&format!("{route}.png?{query}&rescale=0,255"))
                        .await;
                    assert_eq!(
                        centre_rgba(&png)[0],
                        expected,
                        "{bits} {route} {method} PNG"
                    );
                    for style in ["", "&rescale=0,255"] {
                        let array = srv.get_npy(&format!("{route}.npy?{query}{style}")).await;
                        assert_eq!(array.shape[0], 1);
                        let values = array.to_f64_lossy();
                        assert_eq!(
                            values[values.len() / 2],
                            f64::from(expected),
                            "{bits} {route} {method} NPY{style}"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn mosaic_selection_uses_the_score_scenes_nodata() {
    let tmp = TempDir::new("mosaic_score_nodata");
    let srv = TestServer::start().await;
    let later = scene(&tmp, "later.tif", &[200, 9999], 16, 9999);
    for first_nodata in [0, 9999] {
        let first = scene(
            &tmp,
            &format!("first_{first_nodata}.tif"),
            &[30, 2],
            16,
            first_nodata,
        );
        let path = mosaic(
            &tmp,
            &format!("nodata_{first_nodata}.json"),
            &[first, later.clone()],
        );
        for route in [TILE, BBOX] {
            let array = srv
                .get_npy(&format!(
                    "{route}.npy?url={}&pixel_selection=lastbandhigh&return_mask=false",
                    path.display()
                ))
                .await;
            let values = array.to_f64_lossy();
            assert_eq!(
                values[values.len() / 2],
                200.0,
                "{route} with first nodata {first_nodata}"
            );
        }
    }
}

#[tokio::test]
async fn mosaic_selection_handles_mixed_band_counts_explicitly() {
    let tmp = TempDir::new("mosaic_mixed_bands");
    let srv = TestServer::start().await;
    let two = scene(&tmp, "two.tif", &[30, 2], 16, 0);
    let three = scene(&tmp, "three.tif", &[100, 120, 8], 16, 0);
    for (i, scenes) in [[two.clone(), three.clone()], [three, two]]
        .into_iter()
        .enumerate()
    {
        let path = mosaic(&tmp, &format!("mixed_{i}.json"), &scenes);
        let query = format!("url={}&return_mask=false", path.display());
        for route in [TILE, GEOGRAPHIC_TILE, BBOX] {
            let error = srv
                .get_json_status(
                    &format!("{route}.npy?{query}&pixel_selection=lastbandhigh"),
                    400,
                )
                .await;
            assert!(
                error["detail"]
                    .as_str()
                    .unwrap()
                    .contains("same band layout"),
                "{error}"
            );
            let count = srv
                .get_npy(&format!("{route}.npy?{query}&pixel_selection=count"))
                .await;
            assert_eq!(count.shape[0], 1);
            let values = count.to_f64_lossy();
            assert_eq!(values[values.len() / 2], 2.0);

            let selection = srv
                .get_npy(&format!(
                    "{route}.npy?{query}&pixel_selection=lastbandhigh&bidx=1&bidx=2"
                ))
                .await;
            let values = selection.to_f64_lossy();
            assert_eq!(selection.shape[0], 1);
            assert_eq!(values[values.len() / 2], 100.0);
        }
    }
}

#[tokio::test]
async fn mosaic_selection_validates_images_against_folded_bands() {
    let tmp = TempDir::new("mosaic_paint_bands");
    let srv = TestServer::start().await;
    let two = scene(&tmp, "two.tif", &[120, 2], 16, 0);
    let three = scene(&tmp, "three.tif", &[40, 100, 2], 16, 0);
    let four = scene(&tmp, "four.tif", &[40, 100, 160, 2], 16, 0);
    let two_mosaic = mosaic(&tmp, "two.json", &[two]);
    let three_mosaic = mosaic(&tmp, "three.json", &[three]);
    let four_mosaic = mosaic(&tmp, "four.json", &[four]);
    for route in [TILE, BBOX] {
        for method in ["lastbandhigh", "lastbandlow", "count"] {
            let png = srv.get_png(&format!("{route}.png?url={}&pixel_selection={method}&colormap_name=viridis&rescale=0,255", two_mosaic.display())).await;
            let pixel = centre_rgba(&png);
            assert_eq!(pixel[3], 255);
            assert_ne!(
                pixel[0], pixel[2],
                "colormap did not colorize {route} {method}"
            );
        }
        let response = srv
            .get_json_status(
                &format!(
                    "{route}.png?url={}&pixel_selection=lastbandhigh",
                    three_mosaic.display()
                ),
                400,
            )
            .await;
        assert!(
            response["detail"]
                .as_str()
                .unwrap()
                .contains("produced 2 data bands")
        );

        let query = format!(
            "url={}&pixel_selection=lastbandhigh&rescale=0,255",
            four_mosaic.display()
        );
        let png = srv.get_png(&format!("{route}.png?{query}")).await;
        assert_eq!(&centre_rgba(&png)[..3], &[40, 100, 160]);
        srv.get_status(&format!("{route}.png?{query}&colormap_name=viridis"), 400)
            .await;
    }
}

#[tokio::test]
async fn mosaic_selection_uses_geographic_scene_metadata_for_explicit_bands() {
    let tmp = TempDir::new("mosaic_geographic_bands");
    let srv = TestServer::start().await;
    let four = scene(&tmp, "four.tif", &[40, 100, 160, 2], 16, 0);
    let path = mosaic(&tmp, "rgb.json", &[four]);
    let m = path.display();
    let png = srv.get_png(&format!(
        "{GEOGRAPHIC_TILE}.png?url={m}&pixel_selection=lastbandhigh&rescale=0,255&bidx=1&bidx=2&bidx=3&bidx=4"
    )).await;
    assert_eq!(&centre_rgba(&png)[..3], &[40, 100, 160]);

    let count = srv
        .get_npy(&format!(
            "{GEOGRAPHIC_TILE}.npy?url={m}&pixel_selection=count&return_mask=false&bidx=4"
        ))
        .await;
    let values = count.to_f64_lossy();
    assert_eq!(values[values.len() / 2], 1.0);
    srv.get_status(
        &format!("{GEOGRAPHIC_TILE}.npy?url={m}&pixel_selection=count&bidx=5"),
        400,
    )
    .await;
}

#[tokio::test]
async fn mosaic_selection_keeps_complex_mode_validation() {
    let tmp = TempDir::new("mosaic_complex_validation");
    let srv = TestServer::start().await;
    let two = scene(&tmp, "real.tif", &[40, 2], 16, 0);
    let path = mosaic(&tmp, "real.json", &[two]);
    for route in [TILE, GEOGRAPHIC_TILE, BBOX] {
        let response = srv
            .get_json_status(
                &format!(
                    "{route}.png?url={}&pixel_selection=count&complex_mode=phase",
                    path.display()
                ),
                400,
            )
            .await;
        assert!(
            response["detail"]
                .as_str()
                .unwrap()
                .contains("complex-valued rasters")
        );
    }
}

#[tokio::test]
async fn mosaic_selection_rejects_a_scoreless_scene_in_either_order() {
    let tmp = TempDir::new("mosaic_scoreless_scene");
    let srv = TestServer::start().await;
    let two = scene(&tmp, "two.tif", &[40, 2], 16, 0);
    let one = scene(&tmp, "one.tif", &[120], 16, 0);
    for (i, scenes) in [[two.clone(), one.clone()], [one, two]]
        .into_iter()
        .enumerate()
    {
        let path = mosaic(&tmp, &format!("scoreless_{i}.json"), &scenes);
        for route in [TILE, GEOGRAPHIC_TILE, BBOX] {
            let response = srv
                .get_json_status(
                    &format!(
                        "{route}.png?url={}&pixel_selection=lastbandhigh&rescale=0,255",
                        path.display()
                    ),
                    400,
                )
                .await;
            assert!(
                response["detail"]
                    .as_str()
                    .unwrap()
                    .contains("at least two bands")
            );
        }
    }
}

#[tokio::test]
async fn geographic_mosaic_selection_finds_supplied_metadata_after_failed_scenes() {
    let tmp = TempDir::new("mosaic_geographic_readable_scene");
    let srv = TestServer::start().await;
    let mut scenes = (0..16)
        .map(|index| tmp.join(format!("missing_{index}.tif")))
        .collect::<Vec<_>>();
    scenes.push(scene(&tmp, "readable.tif", &[40, 100, 160, 2], 16, 0));
    let path = mosaic(&tmp, "mosaic.json", &scenes);
    let count = srv
        .get_npy(&format!(
            "{GEOGRAPHIC_TILE}.npy?url={}&pixel_selection=count&return_mask=false&bidx=4",
            path.display()
        ))
        .await;
    let values = count.to_f64_lossy();
    assert_eq!(values[values.len() / 2], 1.0);
}
