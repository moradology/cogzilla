use super::*;
use cogzilla_tiler::CogReader;

fn make_test_u16_cog(width: u32, height: u32, nodata: Option<f64>) -> Bytes {
    let mut data = Vec::with_capacity((width * height * 2) as usize);
    for y in 0..height {
        for x in 0..width {
            let val: u16 = if x < width / 4 && y < height / 4 {
                0 // nodata corner
            } else {
                1000 + (x as u16) * 2 + (y as u16)
            };
            data.extend_from_slice(&val.to_le_bytes());
        }
    }
    let spec = EncodeCogSpec {
        width,
        height,
        bands: 1,
        dtype: "uint16".into(),
        epsg: 4326,
        bounds: Some([-122.6, 47.4, -122.0, 47.8]),
        affine: None,
        nodata,
        max_pixels: None,
        write: CogWriteOptions::default(),
    };
    encode_cog_buffer(&data, None, &spec).expect("encode_cog_buffer u16 fixture")
}

#[tokio::test]
async fn plain_crop_preserves_native_u16_dtype_bounds_nodata_and_overviews() {
    let engine = WasmEngine::default();
    let src = make_test_u16_cog(512, 512, Some(0.0));
    engine.register_local_cog("local://src_u16.tif".into(), src);

    let req = CogExportRequest {
        bounds: Some([-122.5, 47.5, -122.1, 47.7]),
        bounds_crs: Some("EPSG:4326".into()),
        crs: Some("native".into()),
        width: Some(512),
        height: Some(512),
        write: CogWriteOptions {
            compression: "deflate".into(),
            predictor: 2,
            tile_size: Some(256),
            overviews: true,
        },
        ..CogExportRequest::default()
    };
    let out = engine
        .export_cog("local://src_u16.tif", &req)
        .await
        .expect("export_cog plain crop");

    // Round-trip re-open through WasmEngine + inspect parsed COG index
    engine.register_local_cog("local://reopened.tif".into(), out);
    let reopened = engine
        .ctx
        .open_cog(&engine.resolve_uri("local://reopened.tif"))
        .await
        .expect("parse exported COG");
    assert_eq!(reopened.index.full_res().width, 512);
    assert_eq!(reopened.index.full_res().height, 512);
    assert_eq!(reopened.index.full_res().sample_type, SampleType::Uint16);
    assert!(
        reopened.index.ifds.len() > 1,
        "512x512 COG must include internal overviews"
    );
    assert_eq!(reopened.index.nodata_f64, Some(0.0));

    let meta = engine
        .open_cog("local://reopened.tif")
        .await
        .expect("open_cog metadata");
    assert_eq!(meta.width, 512);
    assert_eq!(meta.height, 512);
    assert!((meta.bounds[0] - (-122.5)).abs() < 1e-4);
    assert!((meta.bounds[3] - 47.7).abs() < 1e-4);
}

#[tokio::test]
async fn derived_ndvi_expression_exports_float32_cog_with_expected_pixels() {
    let engine = WasmEngine::default();
    let n = 64 * 64;
    // Band 1 = Red (100), Band 2 = NIR (300) => NDVI = (300 - 100) / (300 + 100) = 0.5
    let mut raw = Vec::with_capacity(n * 2 * 2);
    for _ in 0..n {
        raw.extend_from_slice(&100u16.to_le_bytes());
    }
    for _ in 0..n {
        raw.extend_from_slice(&300u16.to_le_bytes());
    }
    let spec = EncodeCogSpec {
        width: 64,
        height: 64,
        bands: 2,
        dtype: "uint16".into(),
        epsg: 4326,
        bounds: Some([-122.6, 47.4, -122.0, 47.8]),
        affine: None,
        nodata: Some(0.0),
        max_pixels: None,
        write: CogWriteOptions::default(),
    };
    let src = encode_cog_buffer(&raw, None, &spec).unwrap();
    engine.register_local_cog("local://red_nir.tif".into(), src);

    let mut req = CogExportRequest {
        bounds: Some([-122.5, 47.5, -122.1, 47.7]),
        width: Some(64),
        height: Some(64),
        ..CogExportRequest::default()
    };
    req.render.expression = Some("(b2 - b1) / (b2 + b1)".into());
    let out = engine
        .export_cog("local://red_nir.tif", &req)
        .await
        .expect("export_cog NDVI");

    // Verify round-trip pixel value & dtype via WasmEngine + CogReader::read
    engine.register_local_cog("local://ndvi_out.tif".into(), out);
    let reader = CogReader::open(
        Arc::clone(&engine.ctx),
        &engine.resolve_uri("local://ndvi_out.tif"),
    )
    .await
    .unwrap();
    assert_eq!(reader.cog.index.full_res().sample_type, SampleType::Float32);
    assert_eq!(
        reader.cog.index.nodata_f64, None,
        "derived NDVI must not inherit source nodata=0"
    );
    let gb = GeoBox::from_bbox([-122.5, 47.5, -122.1, 47.7], CrsModel::WGS84, 16, 16).unwrap();
    let buf = reader
        .read(
            &gb,
            &ReadOpts {
                bands: BandSelection::Indices(vec![1]),
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
    let vals = buf.band_to_f32(0).unwrap();
    let center = vals[8 * 16 + 8];
    assert!(
        (center - 0.5).abs() < 1e-3,
        "expected NDVI ~0.5, got {center}"
    );
}

#[tokio::test]
async fn export_exceeding_max_pixels_fails_fast_with_output_limit_exceeded() {
    let engine = WasmEngine::default();
    let src = make_test_u16_cog(64, 64, None);
    engine.register_local_cog("local://small.tif".into(), src);

    let req = CogExportRequest {
        width: Some(256),
        height: Some(256),
        max_pixels: Some(1024),
        ..CogExportRequest::default()
    };
    let err = engine
        .export_cog("local://small.tif", &req)
        .await
        .expect_err("must reject export exceeding max_pixels");
    assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
}

#[tokio::test]
async fn encode_cog_buffer_supports_masked_f32_product_with_affine() {
    let w = 64u32;
    let h = 64u32;
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    let mut mask = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let valid = !(x < 16 && y < 16);
            let v: f32 = if valid {
                (x + y) as f32 * 0.25
            } else {
                f32::NAN
            };
            raw.extend_from_slice(&v.to_le_bytes());
            mask.push(if valid { 255 } else { 0 });
        }
    }
    let spec = EncodeCogSpec {
        width: w,
        height: h,
        bands: 1,
        dtype: "float32".into(),
        epsg: 3857,
        bounds: None,
        affine: Some([10.0, 0.0, 500_000.0, 0.0, -10.0, 5_000_000.0]),
        nodata: Some(f64::NAN),
        max_pixels: None,
        write: CogWriteOptions {
            compression: "deflate".into(),
            predictor: 3,
            tile_size: Some(64),
            overviews: false,
        },
    };
    let bytes = encode_cog_buffer(&raw, Some(&mask), &spec).expect("encode masked f32 COG");
    let engine = WasmEngine::default();
    engine.register_local_cog("local://masked_f32.tif".into(), bytes);
    let cog = engine
        .ctx
        .open_cog(&engine.resolve_uri("local://masked_f32.tif"))
        .await
        .expect("parse masked f32 COG");
    assert_eq!(
        cog.index.full_res().samples_per_pixel,
        2,
        "1 data band + 1 alpha mask band"
    );
    assert_eq!(cog.index.full_res().sample_type, SampleType::Float32);
}

#[test]
fn encode_cog_spec_accepts_nan_string_rejects_singular_affine_and_huge_tile_size() {
    let spec: EncodeCogSpec = serde_json::from_str(
        r#"{"width":16,"height":16,"bands":1,"dtype":"float32","epsg":4269,"bounds":[-122.5,47.5,-122.0,47.8],"nodata":"nan"}"#,
    )
    .expect("deserialize EncodeCogSpec with string nan nodata");
    assert!(spec.nodata.unwrap().is_nan());

    let zero_affine = EncodeCogSpec {
        width: 16,
        height: 16,
        bands: 1,
        dtype: "float32".into(),
        epsg: 3857,
        bounds: None,
        affine: Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        nodata: None,
        max_pixels: None,
        write: CogWriteOptions::default(),
    };
    let raw = vec![0u8; 16 * 16 * 4];
    assert!(
        encode_cog_buffer(&raw, None, &zero_affine).is_err(),
        "singular all-zero affine must be rejected"
    );

    let huge_tile = CogWriteOptions {
        tile_size: Some(4096),
        ..CogWriteOptions::default()
    };
    assert_eq!(
        huge_tile.to_geotiff_options().unwrap_err().code,
        WasmError::OUTPUT_LIMIT_EXCEEDED
    );

    let short_u16 = EncodeCogSpec {
        width: 1,
        height: 1,
        bands: 1,
        dtype: "uint16".into(),
        epsg: 4326,
        bounds: Some([0.0, 0.0, 1.0, 1.0]),
        affine: None,
        nodata: None,
        max_pixels: None,
        write: CogWriteOptions::default(),
    };
    let short_err =
        encode_cog_buffer(&[0u8; 1], None, &short_u16).expect_err("short u16 buffer must fail");
    assert_eq!(short_err.code, WasmError::BAD_REQUEST);
    assert_eq!(
        short_err.message,
        "buffer byte length mismatch: expected 2 bytes for 1 Uint16 samples, got 1"
    );

    // Both scalar `"bands": 2` and array `"bidx": [4, 3, 2]` deserialize via flattened RenderOptions.
    let scalar_req: CogExportRequest =
        serde_json::from_str(r#"{"bands": 2, "width": 32, "height": 32}"#)
            .expect("deserialize scalar bands");
    assert_eq!(scalar_req.render.bidx.unwrap().into_vec(), vec![2]);
    let list_req: CogExportRequest =
        serde_json::from_str(r#"{"bidx": [4, 3, 2], "width": 32, "height": 32}"#)
            .expect("deserialize array bidx");
    assert_eq!(list_req.render.bidx.unwrap().into_vec(), vec![4, 3, 2]);
}
