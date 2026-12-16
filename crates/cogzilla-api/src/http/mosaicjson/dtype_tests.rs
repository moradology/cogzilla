//! Exercise the HTTP format decision, fold, and final retyping together (#3034).
use super::*;
use crate::http::test_support::{TempTestFile, send_req};
use bytes::Bytes;
use cogzilla_tiler::SampleType;
use serde_json::json;

const BOUNDS: [f64; 4] = [0., 0., 1., 1.];
const BBOX: &str = "bbox/0,0,1,1/1x1";
const WEB: &str = "tiles/WebMercatorQuad/10/512/511";
const GEO: &str = "tiles/WorldCRS84Quad/10/1024/511";

fn scenes(kind: SampleType, with_score: bool) -> [TempTestFile; 3] {
    let scene = |v| {
        let bands = if with_score { 2 } else { 1 };
        TempTestFile::write_geotiff(
            "dispersion",
            4326,
            BOUNDS,
            bands,
            kind,
            &[v, 3. - v][..bands],
            1,
            1,
        )
    };
    let a = scene(1.);
    let b = scene(2.);
    let mosaic = TempTestFile::write_json(
        "dispersion",
        &json!({
            "mosaicjson": "0.0.3", "version": "1.0.0",
            "minzoom": 0, "maxzoom": 12, "quadkey_zoom": 0,
            "bounds": BOUNDS, "tiles": {"": [a.url(), b.url()]}
        }),
    );
    [a, b, mosaic]
}

async fn request(engine: &Arc<TileEngine>, uri: &str) -> Bytes {
    let (method, body) = if uri.contains("/feature/") {
        (
            Method::POST,
            Bytes::from_static(
                br#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}"#,
            ),
        )
    } else {
        (Method::GET, Bytes::new())
    };
    let (status, _, bytes) = send_req(engine, method, uri, &[], body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{uri}: {}",
        String::from_utf8_lossy(&bytes)
    );
    bytes
}

fn assert_dispersion_tiff(bytes: &[u8], dim: u32, uri: &str) {
    let index = cogzilla_tiff::parse_cog(bytes).unwrap();
    let image = index.full_res();
    assert_eq!(image.sample_type, SampleType::Float64, "{uri}");
    assert_eq!(
        (image.width, image.height, image.samples_per_pixel),
        (dim, dim, 1),
        "{uri}"
    );
    let pixels = (dim * dim) as usize;
    let start = image.tile_offsets[0] as usize;
    assert_eq!(image.tile_byte_counts[0] as usize, pixels * 8);
    assert!(
        bytes[start..start + pixels * 8]
            .chunks_exact(8)
            .all(|s| s == 0.5_f64.to_le_bytes()),
        "{uri}"
    );
    let mask = image.mask_ifd.as_ref().expect("Float64 TIFF validity mask");
    let start = mask.tile_offsets[0] as usize;
    let end = start + mask.tile_byte_counts[0] as usize;
    let valid =
        cogzilla_codec::decode_mask_tile_rows(&bytes[start..end], &mask.layout, dim).unwrap();
    assert_eq!(valid.len(), pixels);
    assert!(valid.iter().all(|&v| v == 255), "{uri}");
}

#[tokio::test]
async fn uint8_dispersion_geotiff_preserves_every_value_and_mask() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let files = scenes(SampleType::Uint8, false);
    for selector in ["stdev", "iqr"] {
        for (route, dim) in [(BBOX, 1), ("feature/1x1", 1), (WEB, 256), (GEO, 256)] {
            let uri = format!(
                "/mosaicjson/{route}.tif?url={}&pixel_selection={selector}",
                files[2].url()
            );
            assert_dispersion_tiff(&request(&engine, &uri).await, dim, &uri);
        }
    }
}

#[tokio::test]
async fn mosaic_selector_dtypes_and_values_for_geotiff_and_npy() {
    use SampleType::*;
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for source in [Uint8, Int8, Uint16, Int16, Uint32, Int32, Float32, Float64] {
        let files = scenes(source, true);
        let float = matches!(source, Float32 | Float64);
        let midpoint = if float { 1.5 } else { 1. };
        // The last band ranks the scenes in reverse order. All other methods read b1 only.
        for (selector, kind, value) in [
            ("first", source, 1.),
            ("highest", source, 2.),
            ("lowest", source, 1.),
            ("mean", source, midpoint),
            ("median", source, midpoint),
            ("p75", source, if float { 1.75 } else { 1. }),
            ("medoid", source, 1.),
            ("quality_high&quality_expr=b1", source, 2.),
            ("quality_low&quality_expr=b1", source, 1.),
            ("lastbandlow", source, 2.),
            ("lastbandhigh", source, 1.),
            ("count", Uint8, 2.),
            ("stdev", Float64, 0.5),
            ("iqr", Float64, 0.5),
        ] {
            let bands = if selector.starts_with("lastband") {
                ""
            } else {
                "&bidx=1"
            };
            for ext in ["tif", "npy"] {
                let uri = format!(
                    "/mosaicjson/{BBOX}.{ext}?url={}&pixel_selection={selector}{bands}&return_mask=false",
                    files[2].url()
                );
                let bytes = request(&engine, &uri).await;
                let kind = if ext == "npy" && selector == "iqr" {
                    Float32
                } else {
                    kind
                };
                let data = if ext == "npy" {
                    let header = cogzilla_raster::parse_npy_header(&bytes).unwrap();
                    assert_eq!(header.descr, kind.npy_descr(), "{source:?} {uri}");
                    assert_eq!(header.shape, [1, 1, 1]);
                    &bytes[header.data_offset..]
                } else {
                    let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
                    let image = index.full_res();
                    assert_eq!(image.sample_type, kind, "{source:?} {uri}");
                    assert_eq!(image.samples_per_pixel, 1);
                    let start = image.tile_offsets[0] as usize;
                    &bytes[start..start + image.tile_byte_counts[0] as usize]
                };
                let expected = match kind {
                    Float64 => f64::to_le_bytes(value).to_vec(),
                    Float32 => (value as f32).to_le_bytes().to_vec(),
                    _ => (value as i32).to_le_bytes()[..kind.bytes_per_sample()].to_vec(),
                };
                assert_eq!(data, expected, "{source:?} {uri}");
            }
        }
    }
}

#[tokio::test]
async fn dispersion_geotiff_for_stac_geoparquet_and_direct_tiles() {
    use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let [a, b, _mosaic] = scenes(SampleType::Uint8, false);
    let (a, b) = (a.url(), b.url());
    let features = [&a, &b].map(|url| {
        json!({
            "type": "Feature", "id": url, "bbox": BOUNDS,
            "properties": {"datetime": "2026-01-01T00:00:00Z"},
            "assets": {"visual": {"href": url, "roles": ["data"]}}
        })
    });
    let catalog = json!({"type": "FeatureCollection", "features": features});
    let (status, _, body) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        json!({"name": "stac", "catalog": catalog}).to_string(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let (data, _) = build_custom_stac_geoparquet(&[(BOUNDS, &a), (BOUNDS, &b)]);
    let gp = TempTestFile::write_bytes("dispersion", "parquet", &data);
    for (uri, dim) in [
        (
            format!("/mosaic/stac/{BBOX}.tiff?assets=visual&pixel_selection=iqr"),
            1,
        ),
        (
            format!(
                "/mosaic/{GEO}.tif?url={}&assets=visual&pixel_selection=stdev",
                gp.url()
            ),
            256,
        ),
        (
            format!("/mosaic/{WEB}.tif?url={a}&url={b}&pixel_selection=iqr"),
            256,
        ),
    ] {
        assert_dispersion_tiff(&request(&engine, &uri).await, dim, &uri);
    }
}

#[tokio::test]
async fn dispersion_respects_visual_styling_and_explicit_tile_dtype() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let files = scenes(SampleType::Uint8, false);
    for (route, options, expected) in [
        (BBOX, "rescale=0,1", SampleType::Uint8),
        (WEB, "rescale=0,1", SampleType::Uint8),
        (WEB, "output_dtype=float32", SampleType::Float32),
        (GEO, "output_dtype=float32", SampleType::Float32),
    ] {
        let uri = format!(
            "/mosaicjson/{route}.tif?url={}&pixel_selection=stdev&{options}",
            files[2].url()
        );
        let bytes = request(&engine, &uri).await;
        let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
        assert_eq!(index.full_res().sample_type, expected, "{uri}");
    }
}

#[tokio::test]
async fn empty_catalog_tiles_keep_dispersion_dtype() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    engine.register_catalog(
        "empty",
        Arc::new(cogzilla_catalog::catalog::InMemoryCatalog::new(vec![])),
    );
    for selector in ["stdev", "iqr"] {
        let uri = format!("/mosaic/empty/{WEB}.tif?pixel_selection={selector}");
        let bytes = request(&engine, &uri).await;
        let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
        assert_eq!(index.full_res().sample_type, SampleType::Float64, "{uri}");
        let uri = format!("/mosaic/empty/{GEO}.npy?pixel_selection={selector}");
        let bytes = request(&engine, &uri).await;
        let header = cogzilla_raster::parse_npy_header(&bytes).unwrap();
        assert_eq!(header.descr, if selector == "iqr" { "<f4" } else { "<f8" });
    }
}

fn mixed_scenes(
    front: SampleType,
    back: SampleType,
    front_nd: f64,
    back_values: [f64; 4],
    back_nd: f64,
) -> [TempTestFile; 3] {
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, write_geotiff_typed_f64_with_nodata_and_options,
    };
    let scene = |kind, values: &[f64], nd| {
        let bytes = write_geotiff_typed_f64_with_nodata_and_options(
            values,
            1,
            kind,
            Some(nd),
            GeoTiffGridSpec::uncompressed(2, 2, BOUNDS, 4326, false),
        );
        TempTestFile::write_bytes("mixed", "tif", &bytes)
    };
    let a = scene(front, &[42., front_nd, 42., front_nd], front_nd);
    let b = scene(back, &back_values, back_nd);
    let mosaic = TempTestFile::write_json(
        "mixed",
        &json!({
            "mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":12,
            "quadkey_zoom":0,"bounds":BOUNDS,"tiles":{"":[a.url(),b.url()]}
        }),
    );
    [a, b, mosaic]
}

#[tokio::test]
async fn mosaic_first_preserves_later_numeric_samples() {
    use SampleType::*;
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (front, back, value) in [
        (Uint8, Float32, 456.75),
        (Uint8, Int16, -123.),
        (Float32, Float64, 16_777_217.5),
        (Uint16, Int32, 16_777_217.),
    ] {
        let files = mixed_scenes(front, back, 0., [value; 4], -9999.);
        for route in ["bbox/0,0,1,1/2x2", "feature/2x2"] {
            for ext in ["tif", "npy"] {
                let uri = format!(
                    "/mosaicjson/{route}.{ext}?url={}&pixel_selection=first&return_mask=false",
                    files[2].url()
                );
                let bytes = request(&engine, &uri).await;
                let data = if ext == "npy" {
                    let h = cogzilla_raster::parse_npy_header(&bytes).unwrap();
                    assert_eq!(h.descr, back.npy_descr(), "{uri}");
                    assert_eq!(h.shape, [1, 2, 2]);
                    &bytes[h.data_offset..]
                } else {
                    let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
                    let image = index.full_res();
                    assert_eq!(image.sample_type, back, "{uri}");
                    let start = image.tile_offsets[0] as usize;
                    &bytes[start..start + image.tile_byte_counts[0] as usize]
                };
                let expected: Vec<_> = [42., value, 42., value]
                    .into_iter()
                    .flat_map(|v| match back {
                        Float64 => v.to_le_bytes().to_vec(),
                        Float32 => (v as f32).to_le_bytes().to_vec(),
                        _ => (v as i32).to_le_bytes()[..back.bytes_per_sample()].to_vec(),
                    })
                    .collect();
                assert_eq!(data, expected, "{uri}");
            }
        }
    }
}

#[tokio::test]
async fn mosaic_geotiff_only_inherits_shared_nodata() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (nd, extra, expected) in [
        (-9999., "", None),
        (0., "", Some(0.)),
        (-9999., "&nodata=-7", Some(-7.)),
    ] {
        let files = mixed_scenes(SampleType::Int16, SampleType::Int16, 0., [0.; 4], nd);
        for route in [
            "bbox/0,0,1,1/2x2",
            "feature/2x2",
            "tiles/WebMercatorQuad/9/256/255",
        ] {
            for selection in ["first", "highest"] {
                let uri = format!(
                    "/mosaicjson/{route}.tif?url={}&pixel_selection={selection}&return_mask=false&resampling=nearest{extra}",
                    files[2].url()
                );
                let bytes = request(&engine, &uri).await;
                let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
                assert_eq!(index.nodata_f64, expected, "{uri}");
                let image = index.full_res();
                assert_eq!(image.sample_type, SampleType::Int16, "{uri}");
                let block = index
                    .block(0, (0, 0), cogzilla_raster::BandIndex::new(1).unwrap())
                    .unwrap()
                    .unwrap();
                let decoded = block.decode_from_slice(&bytes).unwrap();
                use cogzilla_raster::SampleValue::I16;
                assert_eq!(decoded.sample(0).unwrap().value, I16(42), "{uri}");
                assert_eq!(
                    decoded.sample(image.width as usize - 1).unwrap().value,
                    I16(0),
                    "{uri}"
                );
            }
        }
    }
}

#[tokio::test]
async fn mosaic_first_fills_shared_nodata_holes() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    use cogzilla_raster::SampleValue::I16;
    let nd = -9999.;
    let files = mixed_scenes(
        SampleType::Int16,
        SampleType::Int16,
        nd,
        [7., nd, 7., 0.],
        nd,
    );
    for (route, w) in [
        ("bbox/0,0,1,1/2x2", 2usize),
        ("tiles/WebMercatorQuad/9/256/255", 256),
    ] {
        let positions = [0, w - 1, w * (w - 1), w * w - 1];
        for ext in ["tif", "npy"] {
            let uri = format!(
                "/mosaicjson/{route}.{ext}?url={}&pixel_selection=first&return_mask=false&resampling=nearest",
                files[2].url()
            );
            let bytes = request(&engine, &uri).await;
            let corners = if ext == "tif" {
                let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
                assert_eq!(index.nodata_f64, Some(nd), "{uri}");
                let image = index.full_res();
                assert_eq!(image.sample_type, SampleType::Int16);
                let block = index
                    .block(0, (0, 0), cogzilla_raster::BandIndex::new(1).unwrap())
                    .unwrap()
                    .unwrap();
                let decoded = block.decode_from_slice(&bytes).unwrap();
                assert_eq!(image.width as usize, w);
                positions.map(|i| decoded.sample(i).unwrap().value)
            } else {
                let h = cogzilla_raster::parse_npy_header(&bytes).unwrap();
                assert_eq!(h.descr, SampleType::Int16.npy_descr());
                assert_eq!(h.shape, [1, w, w]);
                let data = &bytes[h.data_offset..];
                positions.map(|i| I16(i16::from_le_bytes([data[2 * i], data[2 * i + 1]])))
            };
            assert_eq!(corners, [I16(42), I16(-9999), I16(42), I16(0)], "{uri}");
        }
    }
}
