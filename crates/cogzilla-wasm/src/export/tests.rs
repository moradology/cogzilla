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
    let full = cog.index.full_res();
    assert_eq!(full.samples_per_pixel, 1, "the mask is not a band");
    assert!(full.extra_samples.is_empty());
    assert!(full.mask_ifd.is_some());
    assert_eq!(full.sample_type, SampleType::Float32);

    let reader = CogReader::open(
        Arc::clone(&engine.ctx),
        &engine.resolve_uri("local://masked_f32.tif"),
    )
    .await
    .expect("open masked f32 COG");
    let geobox = GeoBox::new(
        CrsModel::from_epsg(3857).unwrap(),
        Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 5_000_000.0,
        },
        w,
        h,
    )
    .unwrap();
    let buf = reader
        .read(
            &geobox,
            &ReadOpts {
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .expect("read masked f32 COG");
    let alpha = buf.mask().to_alpha_vec((w * h) as usize);
    assert_eq!(alpha[0], 0);
    assert_eq!(alpha[16 * (w as usize) + 16], 255);
    assert_eq!(buf.band_f32_slice(0).unwrap()[16 * (w as usize) + 16], 8.0);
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

#[tokio::test]
async fn reader_axis_limit_applies_to_plain_and_derived_exports_only() {
    let engine = WasmEngine::default();
    let url = "local://wide.tif";
    engine.register_local_cog(url.into(), make_test_u16_cog(8192, 16, None));

    let mut req = CogExportRequest {
        width: Some(4097),
        height: Some(16),
        ..Default::default()
    };
    for expression in [None, Some("b1 * 2".into())] {
        req.render.expression = expression;
        let err = engine.export_cog(url, &req).await.unwrap_err();
        assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    }
    req.width = Some(4096);
    let cog = engine.ctx.open_cog(&engine.resolve_uri(url)).await.unwrap();
    assert_eq!(resolve_export_geobox(&cog, &req).unwrap().width, 4096);
}

#[tokio::test]
async fn default_export_bands_skip_a_non_trailing_alpha() {
    let engine = WasmEngine::default();
    let extra: Vec<u8> = [2u16, 0, 0]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let tif = cogzilla_tiff::fixture::RawTiffBuilder::new(2, 2)
        .bands(6)
        .photometric(2)
        .extra_tag(338, 3, 3, extra)
        .geo_4326_bbox([0.0, 0.0, 1.0, 1.0])
        .pixels_u8(&[10, 20, 30, 255, 50, 60].repeat(4))
        .build();
    let url = "local://alpha-then-extra.tif";
    engine.register_local_cog(url.into(), tif.into());
    let cog = engine.ctx.open_cog(&engine.resolve_uri(url)).await.unwrap();
    let mut req = CogExportRequest::default();
    assert_eq!(resolve_export_bands(&req, &cog), [1, 2, 3, 5, 6]);
    req.render.bidx = Some(crate::options::BandIndexInput::Multiple(vec![4, 6]));
    assert_eq!(resolve_export_bands(&req, &cog), [4, 6]);
}

#[tokio::test]
async fn repeated_band_budget_fails_before_reading_blocks() {
    let engine = WasmEngine::default();
    let url = "local://repeated.tif";
    engine.register_local_cog(url.into(), make_test_u16_cog(64, 64, None));
    let mut req = CogExportRequest {
        width: Some(2048),
        height: Some(2048),
        ..Default::default()
    };
    req.render.bidx = Some(crate::options::BandIndexInput::Multiple(vec![1; 42]));
    let err = engine.export_cog(url, &req).await.unwrap_err();
    assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    assert_eq!(engine.ctx.cache_stats().block_cache_misses, 0);
}

#[test]
fn standalone_export_budget_rejects_padded_tiles_before_encoding() {
    let spec = EncodeCogSpec {
        width: 4096,
        height: 1,
        bands: 128,
        dtype: "float64".into(),
        epsg: 3857,
        bounds: Some([0.0, 0.0, 4096.0, 1.0]),
        affine: None,
        nodata: None,
        max_pixels: None,
        write: CogWriteOptions {
            compression: "none".into(),
            tile_size: Some(1024),
            overviews: false,
            ..Default::default()
        },
    };
    // Four full tiles per band would emit 4 GiB. Empty input proves the
    // budget rejects the request even before validating the sample bytes.
    let err = encode_cog_buffer(&[], None, &spec).unwrap_err();
    assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
}

#[tokio::test]
async fn crop_budget_counts_padded_overviews_and_alpha_before_reading() {
    let engine = WasmEngine::default();
    let url = "local://padded.tif";
    engine.register_local_cog(url.into(), make_test_u16_cog(64, 64, None));
    let mut req = CogExportRequest {
        width: Some(4096),
        height: Some(1),
        include_mask: Some(true),
        write: CogWriteOptions {
            tile_size: Some(1024),
            overviews: true,
            ..Default::default()
        },
        ..Default::default()
    };
    // 4 + 2 + 1 tiles at 2 MiB each. Only the mask takes 73 bands over the limit.
    req.render.bidx = Some(crate::options::BandIndexInput::Multiple(vec![1; 73]));
    let err = engine.export_cog(url, &req).await.unwrap_err();
    assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    assert_eq!(engine.ctx.cache_stats().block_cache_misses, 0);
}

#[test]
fn export_budget_counts_derived_bytes_and_rejects_overflow() {
    let opts = GeoTiffWriteOptions::default();
    // Including the strip payload, 20 bands cost 996 MiB or 1316 MiB with RawF32.
    check_export_budget(2048, 2048, 20, 4, false, opts, false).unwrap();
    for result in [
        check_export_budget(2048, 2048, 20, 4, true, opts, false),
        check_export_budget(1, 1, 65536, 1, false, opts, false),
        check_export_budget(u32::MAX, u32::MAX, 2, 4, false, opts, false),
    ] {
        assert_eq!(result.unwrap_err().code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    }
}

#[test]
fn retype_preserves_mask_and_exact_band_bytes() {
    let geobox =
        GeoBox::from_bbox([0., 0., 4., 1.], CrsModel::from_epsg(4326).unwrap(), 4, 1).unwrap();
    let values = [-2.5, 7., 70000., 1.5, 300., 11., -40000., f32::INFINITY];
    let alpha = [255, 0, 255, 255];
    for expected in [
        RasterPlanes::U8(vec![0, 5, 255, 2, 255, 9, 0, 9]),
        RasterPlanes::U16(vec![0, 5, 65535, 2, 300, 9, 0, 9]),
        RasterPlanes::I16(vec![-3, 5, 32767, 2, 300, 9, -32768, 9]),
        RasterPlanes::F64(values.into_iter().map(f64::from).collect()),
    ] {
        let mut slab = AlignedF32Slab::new_uninit(values.len());
        slab.as_mut_slice().copy_from_slice(&values);
        let buf = RasterBuffer::try_new(
            geobox.clone(),
            RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::F32(slab),
            },
            RasterMask::AlphaU8(alpha.to_vec()),
            [5., 9.]
                .into_iter()
                .map(|nd| BandMeta {
                    nodata: Some(nd),
                    ..Default::default()
                })
                .collect(),
        )
        .unwrap();
        let out = buf.retype_to_sample_type(expected.sample_type()).unwrap();
        assert_eq!(out.mask().as_alpha_slice(), Some(alpha.as_slice()));
        let RasterStorage::ContiguousChw { data, .. } = out.storage() else {
            panic!("expected contiguous output");
        };
        assert_eq!(data.sample_type(), expected.sample_type());
        assert_eq!(data.as_raw_bytes(), expected.as_raw_bytes());
    }
}

#[tokio::test]
async fn plain_crop_rejects_invalid_explicit_bands_before_block_reads() {
    let engine = WasmEngine::default();
    let url = "local://band_selection.tif";
    engine.register_local_cog(url.into(), make_test_u16_cog(32, 32, None));
    for bands in [
        vec![],
        vec![0],
        vec![1, 0],
        vec![1; cogzilla_tiler::MAX_BIDX_BANDS + 1],
        vec![1; cogzilla_tiler::MAX_BIDX_BANDS],
        vec![1; 16],
        vec![1],
    ] {
        let req: CogExportRequest = serde_json::from_value(serde_json::json!({
            "bidx": bands, "width": 32, "height": 32
        }))
        .unwrap();
        let result = engine.export_cog(url, &req).await;
        if bands.is_empty() || bands.contains(&0) || bands.len() > cogzilla_tiler::MAX_BIDX_BANDS {
            let err = result.unwrap_err();
            assert_eq!(err.code, WasmError::BAD_REQUEST);
            assert!(err.message.contains("bidx"));
            assert_eq!(engine.ctx.cache_stats().block_cache_misses, 0);
        } else {
            assert!(result.is_ok(), "{bands:?}: {result:?}");
        }
    }
}
