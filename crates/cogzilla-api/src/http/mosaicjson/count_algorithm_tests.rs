//! `pixel_selection=count` with an `algorithm=`: the algorithm works on the count (#3334).
use super::*;
use crate::http::test_support::{TempTestFile, send_req};
use bytes::Bytes;
use cogzilla_kernel::{DemAlgorithm, DemPlaneGrid, eval_dem_scalar_plane};
use cogzilla_tiler::algorithms::ResolvedDemGrid;
use cogzilla_tiler::{CrsModel, SampleType};
use serde_json::json;

/// Zoom 8 tile over longitudes and latitudes 0 to 1.40625.
const WEB: &str = "tiles/WebMercatorQuad/8/128/127";
const BBOX: &str = "bbox/-0.5,0,1,1/12x8";
const FEATURE: &str = "feature/12x8";
/// Vertical exaggeration that makes a step of one scene steep on these grids.
const Z: f32 = 20_000.0;

fn scene(bounds: [f64; 4]) -> TempTestFile {
    TempTestFile::write_geotiff(
        "count_alg",
        4326,
        bounds,
        1,
        SampleType::Uint8,
        &[7.0; 64],
        8,
        8,
    )
}

fn mosaic(quadkey_zoom: u8, tiles: &serde_json::Value) -> TempTestFile {
    TempTestFile::write_json(
        "count_alg",
        &json!({
            "mosaicjson": "0.0.3", "version": "1.0.0",
            "minzoom": 0, "maxzoom": 12, "quadkey_zoom": quadkey_zoom,
            "bounds": [-2., -2., 2., 2.], "tiles": tiles
        }),
    )
}

/// One scene over longitudes 0 to 1 and one over 0.5 to 1: counts of 0, 1 and 2.
fn overlap() -> [TempTestFile; 3] {
    let a = scene([0., 0., 1., 1.]);
    let b = scene([0.5, 0., 1., 1.]);
    let m = mosaic(0, &json!({"": [a.url(), b.url()]}));
    [a, b, m]
}

fn engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(4 * 1024 * 1024))
}

async fn fetch(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Bytes) {
    let (method, body) = if uri.contains("/feature/") {
        (
            Method::POST,
            Bytes::from_static(
                br#"{"type":"Polygon","coordinates":[[[-0.5,0],[1,0],[1,1],[-0.5,1],[-0.5,0]]]}"#,
            ),
        )
    } else {
        (Method::GET, Bytes::new())
    };
    let (status, _, bytes) = send_req(engine, method, uri, &[], body).await;
    (status, bytes)
}

async fn ok(engine: &Arc<TileEngine>, uri: &str) -> Bytes {
    let (status, bytes) = fetch(engine, uri).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{uri}: {}",
        String::from_utf8_lossy(&bytes)
    );
    bytes
}

struct Array {
    descr: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

fn array(npy: &[u8]) -> Array {
    let h = cogzilla_raster::parse_npy_header(npy).expect("npy");
    let data = &npy[h.data_offset..];
    let values = match h.descr {
        "|u1" => data.iter().copied().map(f32::from).collect(),
        "<f4" => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        "<f8" => data
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        other => panic!("unexpected dtype {other}"),
    };
    Array {
        descr: h.descr.to_string(),
        shape: h.shape,
        values,
    }
}

fn close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tolerance, "{what} at {i}: {g} != {w}");
    }
}

/// The count with one more pixel on every side of `route`, and that route's grid.
async fn padded_count(
    engine: &Arc<TileEngine>,
    route: &str,
    url: &str,
) -> (Vec<f32>, usize, usize, [f64; 4], CrsModel) {
    let (uri, w, h, bbox, crs) = if route == WEB {
        (
            format!("/mosaicjson/{WEB}.npy?buffer=1&"),
            256,
            256,
            cogzilla_proj::tile_bounds_3857(cogzilla_tiler::TileCoord::new(8, 128, 127)).to_array(),
            CrsModel::WEB_MERCATOR,
        )
    } else {
        (
            "/mosaicjson/bbox/-0.625,-0.125,1.125,1.125/14x10.npy?".to_string(),
            12,
            8,
            [-0.5, 0., 1., 1.],
            CrsModel::WGS84,
        )
    };
    let count = array(
        &ok(
            engine,
            &format!("{uri}url={url}&pixel_selection=count&return_mask=false"),
        )
        .await,
    );
    assert_eq!(count.shape, [1, h + 2, w + 2]);
    (count.values, w, h, bbox, crs)
}

fn inner(padded: &[f32], w: usize, h: usize) -> Vec<f32> {
    (0..h)
        .flat_map(|y| &padded[(y + 1) * (w + 2) + 1..][..w])
        .copied()
        .collect()
}

#[tokio::test]
async fn count_is_encoded_as_terrain_rgb() {
    let engine = engine();
    let files = overlap();
    let url = files[2].url();
    for route in [WEB, BBOX, FEATURE] {
        let (padded, w, h, ..) = padded_count(&engine, route, &url).await;
        let count = inner(&padded, w, h);
        for n in [0., 1., 2.] {
            assert!(count.contains(&n), "{route} has no count of {n}");
        }
        for (algorithm, encode) in [
            ("terrarium", (|n| [128., n, 0.]) as fn(f32) -> [f32; 3]),
            // (n + 10000) / 0.1 as a 24-bit number.
            ("terrainrgb", |n| {
                let v = 100_000 + 10 * n as u32;
                [v >> 16, (v >> 8) & 255, v & 255].map(|c| c as f32)
            }),
        ] {
            let base = format!("url={url}&pixel_selection=count&algorithm={algorithm}");
            let want: Vec<[f32; 3]> = count.iter().map(|&n| encode(n)).collect();

            let npy = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{base}")).await);
            assert_eq!(npy.descr, "|u1", "{route} {algorithm}");
            assert_eq!(npy.shape, [4, h, w], "{route} {algorithm}");
            let (planes, mask) = npy.values.split_at(3 * w * h);
            for (c, plane) in planes.chunks_exact(w * h).enumerate() {
                let want: Vec<f32> = want.iter().map(|p| p[c]).collect();
                assert_eq!(plane, want, "{route} {algorithm} band {c}");
            }
            assert!(mask.iter().all(|&m| m == 255.), "{route} {algorithm}");

            let png = ok(&engine, &format!("/mosaicjson/{route}.png?{base}")).await;
            let (pw, ph, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
            assert_eq!((pw as usize, ph as usize), (w, h));
            for (i, (px, want)) in rgba.chunks_exact(4).zip(&want).enumerate() {
                let px: Vec<f32> = px.iter().copied().map(f32::from).collect();
                assert_eq!(px[..3], want[..], "{route} {algorithm} pixel {i}");
                assert_eq!(px[3], 255.);
            }

            let tif = ok(&engine, &format!("/mosaicjson/{route}.tif?{base}")).await;
            let index = cogzilla_tiff::parse_cog(&tif).unwrap();
            assert_eq!(index.full_res().sample_type, SampleType::Uint8, "{route}");
            assert!(index.full_res().samples_per_pixel >= 3, "{route}");
        }
    }
}

#[tokio::test]
async fn slope_and_hillshade_work_on_the_count() {
    let engine = engine();
    let files = overlap();
    let url = files[2].url();
    for route in [WEB, BBOX, FEATURE] {
        let (padded, w, h, bbox, crs) = padded_count(&engine, route, &url).await;
        for (name, algorithm, dtype, scale) in [
            (
                "slope",
                DemAlgorithm::Slope { z_factor: Z },
                SampleType::Float32,
                255. / 90.,
            ),
            (
                "hillshade",
                DemAlgorithm::Hillshade {
                    azimuth_deg: 90.,
                    altitude_deg: 90.,
                    z_factor: Z,
                },
                SampleType::Uint8,
                1.,
            ),
        ] {
            let mut query =
                format!("url={url}&pixel_selection=count&algorithm={name}&z_factor={Z}");
            if name == "hillshade" {
                query.push_str("&azimuth=180&altitude=90");
            }
            // At altitude 90 the azimuth has no weight, so its convention does not matter.
            let grid = ResolvedDemGrid::from_bbox(algorithm, bbox, &crs, w, h);
            let want = eval_dem_scalar_plane(
                &padded,
                DemPlaneGrid {
                    w,
                    h,
                    halo: 1,
                    dx_m: grid.dx_m,
                    dy_m: grid.dy_m,
                },
                algorithm,
            );
            let (lo, hi) = want
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            assert!(hi - lo > 10., "{route} {name}: flat reference {lo}..{hi}");

            let npy = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await);
            assert_eq!(npy.shape, [2, h, w], "{route} {name}");
            assert_eq!(npy.descr, dtype.npy_descr(), "{route} {name}");
            let tolerance = if dtype == SampleType::Uint8 { 1. } else { 1e-3 };
            close(
                &npy.values[..w * h],
                &want,
                tolerance,
                &format!("{route} {name} npy"),
            );

            let png = ok(&engine, &format!("/mosaicjson/{route}.png?{query}")).await;
            let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
            let red: Vec<f32> = rgba.chunks_exact(4).map(|p| f32::from(p[0])).collect();
            let shown: Vec<f32> = want.iter().map(|v| v * scale).collect();
            close(&red, &shown, 1., &format!("{route} {name} png"));

            let tif = ok(&engine, &format!("/mosaicjson/{route}.tif?{query}")).await;
            let index = cogzilla_tiff::parse_cog(&tif).unwrap();
            let image = index.full_res();
            assert_eq!(image.sample_type, dtype, "{route} {name}");
            if dtype == SampleType::Float32 {
                assert_eq!(image.samples_per_pixel, 1);
                let start = image.tile_offsets[0] as usize;
                let values: Vec<f32> = tif[start..start + w * h * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                close(&values, &want, 1e-3, &format!("{route} {name} tif"));
            }
        }
    }
}

#[tokio::test]
async fn shaded_relief_colours_the_count() {
    let engine = engine();
    let files = overlap();
    let query = format!(
        "url={}&pixel_selection=count&minz=0&maxz=2&z_factor={Z}",
        files[2].url()
    );
    for route in [WEB, BBOX] {
        let png = |q: String| {
            let engine = Arc::clone(&engine);
            async move {
                let png = ok(&engine, &format!("/mosaicjson/{route}.png?{q}")).await;
                cogzilla_codec::decode_png_rgba(&png).unwrap().2
            }
        };
        let relief = png(format!("{query}&algorithm=shaded_relief")).await;
        assert!(relief.chunks_exact(4).all(|p| p[3] == 255), "{route}");
        assert!(
            relief.chunks_exact(4).any(|p| p[0] != p[1] || p[1] != p[2]),
            "{route}: grey"
        );
        let npy = array(
            &ok(
                &engine,
                &format!("/mosaicjson/{route}.npy?{query}&algorithm=shaded_relief"),
            )
            .await,
        );
        assert_eq!((npy.descr.as_str(), npy.shape[0]), ("|u1", 4), "{route}");
        let n = relief.len() / 4;
        for (i, px) in relief.chunks_exact(4).enumerate() {
            for c in 0..3 {
                assert_eq!(f32::from(px[c]), npy.values[c * n + i], "{route} {i}");
            }
        }
    }
}

#[tokio::test]
async fn band_math_algorithms_work_on_the_count() {
    let engine = engine();
    let files = overlap();
    let url = files[2].url();
    for route in [WEB, BBOX, FEATURE] {
        let (padded, w, h, ..) = padded_count(&engine, route, &url).await;
        let count = inner(&padded, w, h);
        let same = (|n| n) as fn(f32) -> f32;
        for (algorithm, dtype, value) in [
            ("floor", "|u1", same),
            ("ceil", "|u1", same),
            ("cast", "|u1", same),
            ("min", "|u1", same),
            ("max", "|u1", same),
            (
                "bitonal&algorithm_params=%7B%22threshold%22:1%7D",
                "|u1",
                |n| {
                    if n > 1. { 255. } else { 0. }
                },
            ),
        ] {
            let query = format!("url={url}&pixel_selection=count&algorithm={algorithm}");
            let npy = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await);
            assert_eq!(npy.shape, [2, h, w], "{route} {algorithm}");
            assert_eq!(npy.descr, dtype, "{route} {algorithm}");
            let want: Vec<f32> = count.iter().map(|&n| value(n)).collect();
            assert_eq!(npy.values[..w * h], want, "{route} {algorithm}");

            let png = ok(&engine, &format!("/mosaicjson/{route}.png?{query}")).await;
            let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
            let red: Vec<f32> = rgba.chunks_exact(4).map(|p| f32::from(p[0])).collect();
            assert_eq!(red, want, "{route} {algorithm} png");
        }
        // One sample has no spread: every pixel is NaN, as on `/cog`.
        let npy = array(
            &ok(
                &engine,
                &format!("/mosaicjson/{route}.npy?url={url}&pixel_selection=count&algorithm=std"),
            )
            .await,
        );
        assert!(
            npy.values[..w * h].iter().all(|v| v.is_nan()),
            "{route} std"
        );

        for algorithm in ["sum", "mean", "median", "lee", "contours", "tpi", "svf"] {
            ok(
                &engine,
                &format!(
                    "/mosaicjson/{route}.png?url={url}&pixel_selection=count&algorithm={algorithm}"
                ),
            )
            .await;
        }
        for algorithm in ["normalizedIndex", "grayscale", "lupton_rgb", "pansharpen"] {
            let (status, body) = fetch(
                &engine,
                &format!(
                    "/mosaicjson/{route}.png?url={url}&pixel_selection=count&algorithm={algorithm}"
                ),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{route} {algorithm}: {}",
                String::from_utf8_lossy(&body)
            );
        }
    }
}

/// The expression is a scene's own; the algorithm follows the count.
#[tokio::test]
async fn expression_is_read_before_the_count_and_the_algorithm_after() {
    let engine = engine();
    let files = overlap();
    for route in [WEB, BBOX] {
        let query = format!(
            "url={}&pixel_selection=count&return_mask=false",
            files[2].url()
        );
        let plain = ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await;
        let floor = ok(
            &engine,
            &format!("/mosaicjson/{route}.npy?{query}&expression=b1*100&algorithm=floor"),
        )
        .await;
        assert_eq!(array(&plain).values, array(&floor).values, "{route}");
    }
}

/// A scene that only the algorithm's halo reaches still shapes the tile's edge.
#[tokio::test]
async fn slope_reads_scenes_of_the_neighbouring_tile() {
    let engine = engine();
    let wide = scene([-1., 0., 1., 1.]);
    let west = scene([-1., 0., 0., 1.]);
    let split = mosaic(
        8,
        // Tiles 127/127 and 128/127.
        &json!({"03333333": [wide.url(), west.url()], "12222222": [wide.url()]}),
    );
    let whole = mosaic(0, &json!({"": [wide.url(), west.url()]}));
    let mut slopes = Vec::new();
    for m in [&split, &whole] {
        let uri = format!(
            "/mosaicjson/{WEB}.npy?url={}&pixel_selection=count&algorithm=slope&z_factor={Z}",
            m.url()
        );
        slopes.push(array(&ok(&engine, &uri).await).values);
    }
    // Low latitudes are inside the scenes; column 0 is next to the step from 2 to 1.
    assert!(slopes[1][200 * 256] > 10.);
    assert_eq!(slopes[0], slopes[1]);
}

struct Tenfold;

impl cogzilla_tiler::CustomAlgorithm for Tenfold {
    fn name(&self) -> &str {
        "tenfold"
    }

    fn execute(
        &self,
        input: &cogzilla_tiler::RasterBuffer,
        _params: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<cogzilla_tiler::RasterBuffer, TilerError> {
        let plane: Vec<f32> = input
            .band_as_f32(0)
            .ok_or_else(|| TilerError::BadRequest("missing band 0".into()))?
            .iter()
            .map(|v| v * 10.)
            .collect();
        cogzilla_tiler::RasterBuffer::try_new(
            input.geobox().clone(),
            cogzilla_tiler::RasterStorage::ContiguousChw {
                bands: 1,
                data: cogzilla_tiler::RasterPlanes::from_f32_planes(&[&plane]),
            },
            input.mask().clone(),
            input.band_meta().to_vec(),
        )
    }
}

#[tokio::test]
async fn registered_algorithm_works_on_the_count() {
    let engine = engine();
    engine.register_algorithm("tenfold", Tenfold);
    let files = overlap();
    for route in [WEB, BBOX] {
        let query = format!(
            "url={}&pixel_selection=count&return_mask=false",
            files[2].url()
        );
        let count = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await);
        let query = format!("{query}&algorithm=tenfold");
        let want: Vec<f32> = count.values.iter().map(|n| n * 10.).collect();
        let npy = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await);
        assert_eq!(npy.values, want, "{route}");
        let png = ok(&engine, &format!("/mosaicjson/{route}.png?{query}")).await;
        let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        let red: Vec<f32> = rgba.chunks_exact(4).map(|p| f32::from(p[0])).collect();
        assert_eq!(red, want, "{route} png");
    }
}

/// Other selections still encode the merged heights, not a count.
#[tokio::test]
async fn other_selections_encode_the_merged_scenes() {
    let engine = engine();
    let files = overlap();
    let url = files[2].url();
    for (route, w, h, at) in [(WEB, 256, 256, 200 * 256 + 150), (BBOX, 12, 8, 4 * 12 + 10)] {
        for selection in ["first", "mean", "highest"] {
            let uri = format!(
                "/mosaicjson/{route}.npy?url={url}&pixel_selection={selection}&algorithm=terrarium"
            );
            let npy = array(&ok(&engine, &uri).await);
            assert_eq!(npy.shape, [4, h, w], "{route} {selection}");
            let px = [0, 1, 2, 3].map(|c| npy.values[c * w * h + at]);
            assert_eq!(px, [128., 7., 0., 255.], "{route} {selection}");
        }
    }
}

/// Where the mosaic has no scenes, an algorithm changes nothing about the answer's status.
#[tokio::test]
async fn empty_areas_answer_like_a_plain_count() {
    let engine = engine();
    let files = overlap();
    let url = files[2].url();
    for route in ["tiles/WebMercatorQuad/8/200/60", "bbox/50,50,51,51/12x8"] {
        for ext in ["png", "npy"] {
            let uri = format!("/mosaicjson/{route}.{ext}?url={url}&pixel_selection=count");
            let (plain, _) = fetch(&engine, &uri).await;
            for algorithm in ["terrarium", "slope", "shaded_relief"] {
                let (status, body) = fetch(&engine, &format!("{uri}&algorithm={algorithm}")).await;
                assert_eq!(
                    status,
                    plain,
                    "{route}.{ext} {algorithm}: {}",
                    String::from_utf8_lossy(&body)
                );
            }
        }
    }
}

/// Scenes on both sides of 180 degrees meet there: the count has no step for a slope to show.
#[tokio::test]
async fn halo_crosses_the_antimeridian() {
    let engine = engine();
    let east = scene([178., 0., 180., 1.]);
    let west = scene([-180., 0., -178., 1.]);
    let m = mosaic(
        8,
        // Tiles 255/127 and 0/127.
        &json!({"13333333": [east.url()], "02222222": [west.url()]}),
    );
    // The last column is at 180 degrees for the east, the first one for the west.
    for (route, w, row, at_edge) in [
        ("tiles/WebMercatorQuad/8/255/127", 256, 200, 255),
        ("tiles/WebMercatorQuad/8/0/127", 256, 200, 0),
        ("tiles/WorldMercatorWGS84Quad/8/255/127", 256, 200, 255),
        ("tiles/WorldMercatorWGS84Quad/8/0/127", 256, 200, 0),
        ("bbox/179,0,180,1/12x8", 12, 4, 11),
        ("bbox/-180,0,-179,1/12x8", 12, 4, 0),
    ] {
        let query = format!("url={}&pixel_selection=count&return_mask=false", m.url());
        let count = array(&ok(&engine, &format!("/mosaicjson/{route}.npy?{query}")).await);
        assert_eq!(count.values[row * w + at_edge], 1., "{route}");
        let slope = array(
            &ok(
                &engine,
                &format!("/mosaicjson/{route}.npy?{query}&algorithm=slope&z_factor={Z}"),
            )
            .await,
        );
        assert_eq!(slope.values[row * w + at_edge], 0., "{route}");
    }
}

/// Every pixel of `.npy`, `.png` and `.tif` answers for `query` has an opacity of 128, unless
/// the request drops the mask.
async fn assert_translucent(engine: &Arc<TileEngine>, route: &str, query: &str, bands: usize) {
    let get = |ext: &str, more: &str| format!("/mosaicjson/{route}.{ext}?{query}{more}");
    let npy = array(&ok(engine, &get("npy", "")).await);
    let n = npy.shape[1] * npy.shape[2];
    assert_eq!(npy.shape[0], bands + 1, "{route}");
    assert!(npy.values[..bands * n].iter().all(|v| v.is_finite()));
    assert!(
        npy.values[bands * n..].iter().all(|&a| a == 128.),
        "{route}"
    );

    let alpha = |png: &[u8]| -> Vec<u8> {
        let rgba = cogzilla_codec::decode_png_rgba(png).unwrap().2;
        rgba.chunks_exact(4).map(|p| p[3]).collect()
    };
    let png = ok(engine, &get("png", "")).await;
    assert_eq!(alpha(&png), vec![128; n], "{route}");

    // Read the GeoTIFF back as a source: its alpha band is the last.
    let tif = ok(engine, &get("tif", "")).await;
    let index = cogzilla_tiff::parse_cog(&tif).unwrap();
    let image = index.full_res();
    assert_eq!(image.samples_per_pixel as usize, bands + 1, "{route}");
    let size = image.sample_type.bytes_per_sample();
    let one = 128f32.to_le_bytes();
    let want: &[u8] = if size == 4 { &one } else { &[128] };
    let start = image.tile_offsets[0] as usize;
    let first = &tif[start..][..(bands + 1) * size];
    assert_eq!(&first[bands * size..], want, "{route} tif");

    let bare = array(&ok(engine, &get("npy", "&return_mask=false")).await);
    assert_eq!(bare.shape[0], bands, "{route}");
    assert_eq!(bare.values, npy.values[..bands * n], "{route}");
    let png = ok(engine, &get("png", "&return_mask=false")).await;
    assert_eq!(alpha(&png), vec![255; n], "{route}");
}

#[tokio::test]
async fn translucent_colours_of_shaded_relief_survive() {
    let engine = engine();
    let files = overlap();
    // [[[0, 256], [200, 100, 50, 128]]]
    let map = "%5B%5B%5B0,256%5D,%5B200,100,50,128%5D%5D%5D";
    let query = format!(
        "url={}&pixel_selection=count&algorithm=shaded_relief&rescale=0,2&colormap={map}",
        files[2].url()
    );
    for route in [WEB, BBOX] {
        assert_translucent(&engine, route, &query, 3).await;
    }
}

struct Translucent;

impl cogzilla_tiler::CustomAlgorithm for Translucent {
    fn name(&self) -> &str {
        "translucent"
    }

    fn execute(
        &self,
        input: &cogzilla_tiler::RasterBuffer,
        params: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<cogzilla_tiler::RasterBuffer, TilerError> {
        let opaque = Tenfold.execute(input, params)?;
        let tenfold = opaque.band_as_f32(0).unwrap().to_vec();
        cogzilla_tiler::RasterBuffer::try_new(
            opaque.geobox().clone(),
            cogzilla_tiler::RasterStorage::ContiguousChw {
                bands: 1,
                data: cogzilla_tiler::RasterPlanes::from_f32_planes(&[&tenfold]),
            },
            cogzilla_tiler::RasterMask::AlphaU8(vec![128; tenfold.len()]),
            opaque.band_meta().to_vec(),
        )
    }
}

#[tokio::test]
async fn translucent_pixels_of_a_registered_algorithm_survive() {
    let engine = engine();
    engine.register_algorithm("translucent", Translucent);
    let files = overlap();
    let query = format!(
        "url={}&pixel_selection=count&algorithm=translucent",
        files[2].url()
    );
    for route in [WEB, BBOX] {
        assert_translucent(&engine, route, &query, 1).await;
    }
}

/// A `color_formula` changes the picture inside the polygon, never the `nodata_height` outside.
#[tokio::test]
async fn color_formula_leaves_the_nodata_height_outside_a_polygon() {
    let engine = engine();
    let files = overlap();
    let query = format!(
        "url={}&pixel_selection=count&algorithm=terrarium\
         &algorithm_params=%7B%22nodata_height%22:0%7D",
        files[2].url()
    );
    let get = |ext: &'static str, more: &'static str| {
        let uri = format!("/mosaicjson/feature/12x8.{ext}?{query}{more}");
        let engine = Arc::clone(&engine);
        async move {
            // The lower left half of longitudes 0 to 1 and latitudes 0 to 1.
            let polygon = br#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[0,1],[0,0]]]}"#;
            let body = Bytes::from_static(polygon);
            let (status, _, bytes) = send_req(&engine, Method::POST, &uri, &[], body).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            bytes
        }
    };
    let formula = "&color_formula=Gamma%20RGB%202.0";
    let rgba = |png: Bytes| cogzilla_codec::decode_png_rgba(&png).unwrap().2;
    let shown = rgba(get("png", formula).await);
    let (top_right, bottom_left) = (&shown[11 * 4..12 * 4], &shown[7 * 12 * 4..][..4]);
    assert_eq!(top_right, [128, 0, 0, 255]);
    // A count of 1 is (128, 1, 0) before the formula.
    assert!(
        bottom_left[0] > 150 && bottom_left[3] == 255,
        "{bottom_left:?}"
    );
    let plain = rgba(get("png", "").await);
    assert_eq!(plain[11 * 4..12 * 4], [128, 0, 0, 255]);
    assert_eq!(plain[7 * 12 * 4..][..4], [128, 1, 0, 255]);

    let npy = array(&get("npy", "").await);
    assert_eq!(npy.shape, [4, 8, 12]);
    let pixel = |i: usize| [0, 1, 2].map(|c| npy.values[c * 96 + i]);
    assert_eq!(pixel(11), [128., 0., 0.]);
    assert_eq!(pixel(7 * 12), [128., 1., 0.]);
}
