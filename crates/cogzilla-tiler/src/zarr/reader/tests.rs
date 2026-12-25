use super::*;
use crate::plan::TilerOutputFormat;
use crate::zarr::tests::{f32_le_bytes, insert_fixture, insert_v2_time_cube};
use cogzilla_io::MemoryByteStore;
use serde_json::json;

fn insert_3d_time_store(mem: &MemoryByteStore, base: &str) {
    let times = [100.0, 200.0, 300.0];
    insert_v2_time_cube(mem, base, &times, json!({}), 3, &[10.0, 20.0, 30.0]);
}

#[tokio::test]
async fn zarr_open_opts_sel_applies_without_default_pinned() {
    let mem = MemoryByteStore::new();
    insert_3d_time_store(&mem, "mem://sel.zarr");
    let caches = Arc::new(ZarrCaches::new());

    // Caller uses `..ZarrOpenOpts::default()` (require_pinned == false) with `sel`.
    let opts = ZarrOpenOpts {
        sel: vec!["time=300".into()],
        ..ZarrOpenOpts::default()
    };
    assert!(!opts.require_pinned);
    let reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://sel.zarr",
        Some("temp"),
        None,
        &opts,
    )
    .await
    .expect("open zarr with sel");
    assert_eq!(
        reader.asset.pinned,
        vec![(0, 2)],
        "sel=['time=300'] must pin axis 0 to index 2 even when require_pinned is false"
    );

    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).unwrap();
    let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
    let vals = buf.band_f32_slice(0).unwrap();
    assert!(
        (vals[0] - 30.0).abs() < 1e-3,
        "expected slice t=2 value 30.0, got {}",
        vals[0]
    );

    // `bidx_0based` without `require_pinned` must also be applied.
    let bidx_opts = ZarrOpenOpts {
        bidx_0based: Some(1),
        ..ZarrOpenOpts::default()
    };
    let bidx_reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://sel.zarr",
        Some("temp"),
        None,
        &bidx_opts,
    )
    .await
    .expect("open zarr with bidx_0based");
    let bidx_buf = bidx_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    let bidx_vals = bidx_buf.band_f32_slice(0).unwrap();
    assert!(
        (bidx_vals[0] - 20.0).abs() < 1e-3,
        "expected slice t=1 value 20.0, got {}",
        bidx_vals[0]
    );
}

#[tokio::test]
async fn zarr_open_opts_custom_caps_honoured_on_opened_asset() {
    let mem = MemoryByteStore::new();
    insert_3d_time_store(&mem, "mem://caps.zarr");
    let caches = Arc::new(ZarrCaches::new());

    let custom_caps = ZarrCaps {
        max_chunks_per_request: 7,
        max_decoded_window_bytes: 1,
        max_curvilinear_coord_bytes: 1234,
        max_timeseries_chunks: 9,
    };
    let opts = ZarrOpenOpts {
        sel: vec!["time=100".into()],
        caps: Some(custom_caps),
        ..ZarrOpenOpts::default()
    };

    let reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://caps.zarr",
        Some("temp"),
        None,
        &opts,
    )
    .await
    .expect("open zarr with custom caps");

    assert_eq!(reader.asset.caps.max_chunks_per_request, 7);
    assert_eq!(reader.asset.caps.max_decoded_window_bytes, 1);
    assert_eq!(reader.asset.caps.max_curvilinear_coord_bytes, 1234);
    assert_eq!(reader.asset.caps.max_timeseries_chunks, 9);

    // Reads through both `sample_zarr_plane` and `ZarrReader::read` must enforce the
    // asset-stored caps rather than re-reading defaults from env vars.
    let plane_err = super::super::asset::sample_zarr_plane(
        &reader.asset,
        [0.0, 0.0, 4.0, 4.0],
        &CrsModel::WGS84,
        4,
        4,
        None,
        ResampleMode::Nearest,
        None,
        true,
        false,
    )
    .await;
    assert!(
        plane_err.is_err(),
        "expected sample_zarr_plane to fail against custom max_decoded_window_bytes=1"
    );

    let point_err =
        super::super::asset::query_zarr_point_value(&reader.asset, 0.5, 3.5, 0.5, 3.5, true, None)
            .await;
    assert!(
        point_err.is_err(),
        "expected query_zarr_point_value to fail against custom max_decoded_window_bytes=1"
    );
}

#[tokio::test]
async fn zarr_metadata_explicitly_rejects_unsupported_crs_and_missing_bounds() {
    let mem = MemoryByteStore::new();
    let caches = Arc::new(ZarrCaches::new());

    // 1. Valid Zarr store -> try_info() returns Ok with exact Geographic CRS and bounds.
    insert_3d_time_store(&mem, "mem://valid_meta.zarr");
    let valid_reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://valid_meta.zarr",
        Some("temp"),
        None,
        &ZarrOpenOpts {
            sel: vec!["time=100".into()],
            ..ZarrOpenOpts::default()
        },
    )
    .await
    .expect("valid zarr open");
    let valid_info = valid_reader.try_info().expect("valid zarr try_info");
    assert_eq!(valid_info.crs, Some(CrsModel::WGS84));
    assert_eq!(valid_info.bounds_wgs84, [0.0, 0.0, 4.0, 4.0]);

    // 2. Zarr store with unsupported CRS (unmodellable CF grid_mapping) -> explicit error
    //    from ZarrReader::open and valid=false + geo_error from build_zarr_validate_json.
    let bad_crs = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "x",
            &[1000.0, 2000.0, 3000.0, 4000.0],
            json!({"standard_name": "projection_x_coordinate"}),
        )
        .coord_f64(
            "y",
            &[4000.0, 3000.0, 2000.0, 1000.0],
            json!({"standard_name": "projection_y_coordinate"}),
        )
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "<i4",
            &[],
            json!(0),
            json!({
                "grid_mapping_name": "polyconic",
                "crs_wkt": "PROJCS[\"Unsupported_Polyconic\"]"
            }),
        )
        .array_meta(
            "var",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({"grid_mapping": "spatial_ref"}),
        );
    insert_fixture(&mem, "mem://bad_crs.zarr", bad_crs);
    let crs_err = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://bad_crs.zarr",
        Some("var"),
        None,
        &ZarrOpenOpts::default(),
    )
    .await
    .expect_err("unsupported Zarr CRS must fail rather than defaulting to EPSG:4326");
    assert!(
        matches!(crs_err, TilerError::BadRequest(ref msg) if msg.to_lowercase().contains("crs") || msg.to_lowercase().contains("polyconic")),
        "expected explicit unsupported CRS BadRequest, got {crs_err:?}"
    );

    let (adapter, hierarchy, revision) =
        super::super::store_open::open_store_and_hierarchy_url(&mem, &caches, "mem://bad_crs.zarr")
            .await
            .expect("open hierarchy");
    let group = hierarchy.group(None).expect("root group");
    let sel_var = cogzilla_zarr::select_variable(&hierarchy, None, Some("var")).expect("var");
    let val = super::super::metadata::build_zarr_validate_json(
        &caches,
        Some("mem://bad_crs.zarr"),
        &revision,
        &adapter,
        &hierarchy,
        None,
        &sel_var,
        &group,
    )
    .await
    .expect("validate json");
    assert_eq!(val["valid"], json!(false));
    assert!(val["crs"].is_null());
    assert!(val["bounds"].is_null());
    assert!(val["geo_error"].is_string());

    // 3. Zarr store with unavailable bounds (no spatial coordinate arrays) -> explicit error
    //    instead of fabricating [-180, -90, 180, 90].
    let no_bounds = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta(
            "var",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        );
    insert_fixture(&mem, "mem://no_bounds.zarr", no_bounds);
    let bounds_err = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://no_bounds.zarr",
        Some("var"),
        None,
        &ZarrOpenOpts::default(),
    )
    .await
    .expect_err("Zarr variable without coordinate arrays must fail rather than fabricating bounds");
    assert!(
        matches!(bounds_err, TilerError::BadRequest(_)),
        "expected explicit BadRequest for unavailable Zarr bounds, got {bounds_err:?}"
    );
}

fn insert_speckle_10x5_store(mem: &MemoryByteStore, base: &str) {
    let xs: Vec<f64> = (0..10).map(|x| x as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..5).map(|y| 4.5 - y as f64).collect();
    let mut amp = Vec::with_capacity(5 * 10);
    for y in 0..5 {
        for x in 0..10 {
            let mut v = 10.0 + x as f32 + 2.0 * y as f32;
            if x == 5 && y == 2 {
                v += 1.0;
            }
            amp.push(v);
        }
    }
    let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&ys, &xs)
        .array_meta(
            "amp",
            &[5, 10],
            &[5, 10],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("amp", &[0, 0], f32_le_bytes(&amp));
    insert_fixture(mem, base, b);
}

fn decode_raw_f32_le(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[tokio::test]
async fn zarr_speckle_seam_continuity_across_read_and_render_raw_f32() {
    use cogzilla_kernel::{ColormapName, SpeckleAlgorithm};

    let mem = MemoryByteStore::new();
    insert_speckle_10x5_store(&mem, "mem://speckle_seam.zarr");
    let caches = Arc::new(ZarrCaches::new());
    let reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://speckle_seam.zarr",
        Some("amp"),
        None,
        &ZarrOpenOpts::default(),
    )
    .await
    .expect("open speckle zarr");

    let alg = SpeckleAlgorithm::Lee {
        window: 3,
        looks: 1.0,
        to_db: false,
    };
    let read_opts = ReadOpts {
        bands: BandSelection::Speckle {
            bands_1based: vec![1],
            algorithm: alg,
            post: None,
        },
        resample: ResampleMode::Nearest,
        ..ReadOpts::default()
    };
    let mut render_plan = RenderPlan::new(
        RenderStyle::Speckle {
            bands_1based: vec![1],
            algorithm: alg,
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [500.0; 3],
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    render_plan.resample = ResampleMode::Nearest;

    // Adjacent 4x3 cores (x=1..5, x=5..9, y=1..4) and their 8x3 union (x=1..9, y=1..4).
    let left_gb = GeoBox::from_bbox([1.0, 1.0, 5.0, 4.0], CrsModel::WGS84, 4, 3).unwrap();
    let right_gb = GeoBox::from_bbox([5.0, 1.0, 9.0, 4.0], CrsModel::WGS84, 4, 3).unwrap();
    let union_gb = GeoBox::from_bbox([1.0, 1.0, 9.0, 4.0], CrsModel::WGS84, 8, 3).unwrap();

    let left_read = reader
        .read(&left_gb, &read_opts)
        .await
        .expect("read left")
        .band_f32_slice(0)
        .unwrap()
        .to_vec();
    let right_read = reader
        .read(&right_gb, &read_opts)
        .await
        .expect("read right")
        .band_f32_slice(0)
        .unwrap()
        .to_vec();
    let union_read = reader
        .read(&union_gb, &read_opts)
        .await
        .expect("read union")
        .band_f32_slice(0)
        .unwrap()
        .to_vec();

    let left_render = decode_raw_f32_le(
        &reader
            .render(&left_gb, &render_plan)
            .await
            .expect("render left")
            .bytes,
    );
    let right_render = decode_raw_f32_le(
        &reader
            .render(&right_gb, &render_plan)
            .await
            .expect("render right")
            .bytes,
    );
    let union_render = decode_raw_f32_le(
        &reader
            .render(&union_gb, &render_plan)
            .await
            .expect("render union")
            .bytes,
    );

    assert_eq!(left_read.len(), 12);
    assert_eq!(right_read.len(), 12);
    assert_eq!(union_read.len(), 24);
    assert_eq!(left_render.len(), 12);
    assert_eq!(right_render.len(), 12);
    assert_eq!(union_render.len(), 24);

    // Pixel-for-pixel agreement across the seam for both read() and render(RawF32),
    // and between read() and render(RawF32).
    for row in 0..3 {
        for col in 0..4 {
            let u_left = union_read[row * 8 + col];
            let u_right = union_read[row * 8 + (col + 4)];
            assert_eq!(
                left_read[row * 4 + col].to_bits(),
                u_left.to_bits(),
                "read left mismatch at row={row}, col={col}"
            );
            assert_eq!(
                right_read[row * 4 + col].to_bits(),
                u_right.to_bits(),
                "read right mismatch at row={row}, col={col}"
            );
            assert_eq!(
                left_render[row * 4 + col].to_bits(),
                union_render[row * 8 + col].to_bits(),
                "render left mismatch at row={row}, col={col}"
            );
            assert_eq!(
                right_render[row * 4 + col].to_bits(),
                union_render[row * 8 + (col + 4)].to_bits(),
                "render right mismatch at row={row}, col={col}"
            );
            assert_eq!(
                left_read[row * 4 + col].to_bits(),
                left_render[row * 4 + col].to_bits(),
                "read vs render left mismatch at row={row}, col={col}"
            );
            assert_eq!(
                right_read[row * 4 + col].to_bits(),
                right_render[row * 4 + col].to_bits(),
                "read vs render right mismatch at row={row}, col={col}"
            );
        }
    }

    // Exact expected values at seam pixels (4, 2) and (5, 2).
    // With looks=1 (cu^2=1), var < mu^2 so Lee weight w=0 and output equals local 3x3 mean intensity:
    //   (4, 2): (15^2 + 16^2 + 17^2 + 17^2 + 18^2 + 20^2 + 19^2 + 20^2 + 21^2) / 9 = 2985 / 9
    //   (5, 2): (16^2 + 17^2 + 18^2 + 18^2 + 20^2 + 20^2 + 20^2 + 21^2 + 22^2) / 9 = 3318 / 9
    let expected_4_2 = (2985.0_f64 / 9.0) as f32;
    let expected_5_2 = (3318.0_f64 / 9.0) as f32;
    // Local coordinates for y=2 (row=1): (4,2) is col=3 in left/union, (5,2) is col=0 in right (col=4 in union).
    let row_y2 = 1;
    assert!((left_read[row_y2 * 4 + 3] - expected_4_2).abs() < 1e-4);
    assert!((right_read[row_y2 * 4] - expected_5_2).abs() < 1e-4);
    assert!((union_read[row_y2 * 8 + 3] - expected_4_2).abs() < 1e-4);
    assert!((union_read[row_y2 * 8 + 4] - expected_5_2).abs() < 1e-4);
    assert!((left_render[row_y2 * 4 + 3] - expected_4_2).abs() < 1e-4);
    assert!((right_render[row_y2 * 4] - expected_5_2).abs() < 1e-4);

    let speckle_read = |bands: &[u16], post| ReadOpts {
        bands: BandSelection::Speckle {
            bands_1based: bands.to_vec(),
            algorithm: alg,
            post,
        },
        ..ReadOpts::default()
    };
    let speckle_render = |bands: &[u16], post, fmt| {
        RenderPlan::new(
            RenderStyle::Speckle {
                bands_1based: bands.to_vec(),
                algorithm: alg,
                post,
                rescale_min: [0.0; 3],
                rescale_max: [500.0; 3],
                colormap: ColormapName::Viridis,
            },
            TilerOutputFormat::Raster(fmt),
        )
    };
    for bad in [&[][..], &[2], &[1, 2]] {
        assert!(matches!(
            reader.read(&left_gb, &speckle_read(bad, None)).await,
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            reader
                .render(&left_gb, &speckle_render(bad, None, OutputFormat::RawF32))
                .await,
            Err(TilerError::BadRequest(_))
        ));
    }
    let sar = Some(cogzilla_kernel::SpectralExpr::SarRgb);
    assert!(matches!(
        reader.read(&left_gb, &speckle_read(&[1, 2], sar)).await,
        Err(TilerError::NotImplemented(_))
    ));
    assert!(matches!(
        reader
            .render(&left_gb, &speckle_render(&[1, 2], sar, OutputFormat::Png))
            .await,
        Err(TilerError::NotImplemented(_))
    ));
}

#[tokio::test]
async fn zarr_read_reports_the_nodata_override_3088() {
    let f64_le = |v: &[f64]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let raw = [7., -9999., 8., 9.];
    for (dtype, chunk) in [
        ("<f4", f32_le_bytes(&raw.map(|v| v as f32))),
        ("<f8", f64_le(&raw)),
    ] {
        let mem = MemoryByteStore::new();
        let uri = "mem://override.zarr";
        let fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                dtype,
                &["y", "x"],
                json!(-9999),
                json!({}),
            )
            .chunk("temp", &[0, 0], chunk);
        insert_fixture(&mem, uri, fixture);
        let reader = ZarrReader::open(
            &mem,
            &Arc::new(ZarrCaches::new()),
            GpuSlot::none(),
            None,
            uri,
            Some("temp"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .unwrap();
        let grid = |bounds| GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 2).unwrap();
        for (nodata_override, nodata, mask) in [
            (None, -9999., [255, 0, 255, 255]),
            // Zarr masks the override in addition to the fill value.
            (Some(8.), 8., [255, 0, 0, 255]),
        ] {
            let prog = crate::ExprProgram::compile("b1").unwrap();
            for bands in [BandSelection::All, BandSelection::Expr(prog)] {
                let opts = ReadOpts {
                    bands,
                    nodata_override,
                    resample: ResampleMode::Nearest,
                    ..ReadOpts::default()
                };
                let buf = reader.read(&grid([0., 0., 2., 2.]), &opts).await.unwrap();
                assert_eq!(buf.band_meta()[0].nodata, Some(nodata), "{dtype}");
                assert_eq!(buf.mask().to_alpha_vec(4), mask, "{dtype}");
                // A grid that misses the array.
                let buf = reader
                    .read(&grid([50., 50., 52., 52.]), &opts)
                    .await
                    .unwrap();
                assert_eq!(buf.band_meta()[0].nodata, Some(nodata), "{dtype}");
            }
        }
    }
}

#[tokio::test]
async fn zarr_read_expr_preserves_nodata() {
    let mem = MemoryByteStore::new();
    let uri = "mem://expr.zarr";
    let fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "temp",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["y", "x"],
            json!(-9999),
            json!({}),
        )
        .chunk("temp", &[0, 0], f32_le_bytes(&[7., -9999., 8., 9.]));
    insert_fixture(&mem, uri, fixture);
    let reader = ZarrReader::open(
        &mem,
        &Arc::new(ZarrCaches::new()),
        GpuSlot::none(),
        None,
        uri,
        Some("temp"),
        None,
        &ZarrOpenOpts::default(),
    )
    .await
    .unwrap();
    let bounds = [0., 0., 2., 2.];
    let grid = GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 2).unwrap();
    for (expr, expected) in [
        ("b1", [7., 8., 9.]),
        ("42", [42.; 3]),
        ("focal_mean(42, 1)", [42.; 3]),
    ] {
        let prog = crate::ExprProgram::compile(expr).unwrap();
        let opts = ReadOpts {
            bands: BandSelection::Expr(prog.clone()),
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let buf = reader.read(&grid, &opts).await.unwrap();
        assert!(matches!(&buf.mask, RasterMask::AlphaU8(alpha) if alpha == &[255, 0, 255, 255]));
        let spec = ZarrRenderSpec {
            expr: Some(prog),
            ..Default::default()
        };
        let render_opts = ZarrRenderOpts {
            resample: opts.resample,
            ..Default::default()
        };
        let raw = reader
            .render_raw_f32(&grid.crs, bounds, 4326, 2, 2, None, &render_opts, spec)
            .await
            .unwrap();
        for vals in [buf.band_f32_slice(0).unwrap(), &decode_raw_f32_le(&raw)] {
            assert_eq!([vals[0], vals[2], vals[3]], expected, "{expr}");
            assert!(vals[1].is_nan(), "{expr}");
        }
    }
}

#[tokio::test]
async fn zarr_read_rejects_unsupported_band_selections_with_zero_chunk_reads() {
    use crate::ExprProgram;

    let mem = MemoryByteStore::new();
    insert_3d_time_store(&mem, "mem://reject_bands.zarr");
    let caches = Arc::new(ZarrCaches::new());
    let reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://reject_bands.zarr",
        Some("temp"),
        None,
        &ZarrOpenOpts {
            sel: vec!["time=100".into()],
            ..ZarrOpenOpts::default()
        },
    )
    .await
    .expect("open zarr");

    let intersecting = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).unwrap();
    let disjoint = GeoBox::from_bbox([100.0, 100.0, 104.0, 104.0], CrsModel::WGS84, 4, 4).unwrap();

    let unsupported_selections = [
        BandSelection::ExprMulti(vec![ExprProgram::compile("b1").unwrap()]),
        BandSelection::ComplexCoherence {
            bands_1based: [1, 2],
            window: 5,
        },
        BandSelection::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: cogzilla_kernel::PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
        },
    ];

    let chunks_before = caches.metrics.snapshot().chunks_fetched;
    for expr in ["b2", "b1+b2", "focal_mean(b2, 1)"] {
        let opts = ReadOpts {
            bands: BandSelection::Expr(ExprProgram::compile(expr).unwrap()),
            ..ReadOpts::default()
        };
        for gb in [&intersecting, &disjoint] {
            assert!(
                matches!(
                    reader.read(gb, &opts).await,
                    Err(TilerError::Zarr(ZarrError::InvalidSelection { .. }))
                ),
                "{expr}"
            );
        }
    }
    for sel in unsupported_selections {
        for (label, gb) in [("intersecting", &intersecting), ("disjoint", &disjoint)] {
            let opts = ReadOpts {
                bands: sel.clone(),
                ..ReadOpts::default()
            };
            let err = reader
                .read(gb, &opts)
                .await
                .expect_err("unsupported BandSelection must return NotImplemented");
            assert!(
                matches!(err, TilerError::NotImplemented(_)),
                "expected NotImplemented on {label} bbox for {sel:?}, got {err:?}"
            );
        }
    }
    assert_eq!(
        caches.metrics.snapshot().chunks_fetched,
        chunks_before,
        "unsupported BandSelection rejection must perform zero chunk reads"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn zarr_vector_geojson_projected_crs_and_corner_lattice_edge_stitching() {
    use crate::plan::{ContourExtractSpec, VectorExtractMode};
    use serde_json::Value;
    use std::collections::BTreeMap;

    let mem = MemoryByteStore::new();
    insert_speckle_10x5_store(&mem, "mem://vec_3857.zarr");
    let caches = Arc::new(ZarrCaches::new());
    let reader = ZarrReader::open(
        &mem,
        &caches,
        crate::gpu::GpuSlot::none(),
        None,
        "mem://vec_3857.zarr",
        Some("amp"),
        None,
        &ZarrOpenOpts::default(),
    )
    .await
    .unwrap();

    let proj = |lon, lat| {
        CrsModel::WGS84
            .transformer_to(&CrsModel::WEB_MERCATOR)
            .point(lon, lat)
            .ok()
            .unwrap()
    };
    let ((x0, y0), (xm, _), (x1, y1)) = (proj(1.0, 1.0), proj(5.0, 1.0), proj(9.0, 4.0));
    let left_gb = GeoBox::from_bbox([x0, y0, xm, y1], CrsModel::WEB_MERCATOR, 16, 16).unwrap();
    let right_gb = GeoBox::from_bbox([xm, y0, x1, y1], CrsModel::WEB_MERCATOR, 16, 16).unwrap();

    let mut plan = RenderPlan::new(
        RenderStyle::Vector {
            band_1based: 1,
            math: None,
            mode: VectorExtractMode::Contours,
            spec: ContourExtractSpec {
                increment: 2.0,
                minz: Some(14.0),
                maxz: Some(22.0),
                max_levels: 128,
            },
            mvt_extent: 4096,
            mvt_buffer: 64,
            corner_lattice: true,
        },
        TilerOutputFormat::GeoJson,
    );
    plan.resample = ResampleMode::Bilinear;

    let edge_crossings = |bytes: &[u8], lon_lo: f64, lon_hi: f64| -> BTreeMap<i64, Vec<f64>> {
        let fc: Value = serde_json::from_slice(bytes).unwrap();
        let feats = fc["features"].as_array().unwrap();
        assert!(!feats.is_empty());
        let mut by_level: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for f in feats {
            let elev = f["properties"]["elevation"]
                .as_f64()
                .or_else(|| f["properties"]["level"].as_f64())
                .unwrap();
            let key = (elev * 1000.0).round() as i64;
            let coords = f["geometry"]["coordinates"].as_array().unwrap();
            let pts: Vec<&Value> = match f["geometry"]["type"].as_str().unwrap() {
                "LineString" => coords.iter().collect(),
                "MultiLineString" => coords.iter().flat_map(|l| l.as_array().unwrap()).collect(),
                other => panic!("unexpected geometry type {other}"),
            };
            for pt in pts {
                let (lon, lat) = (pt[0].as_f64().unwrap(), pt[1].as_f64().unwrap());
                assert!(
                    (lon_lo - 1e-5..=lon_hi + 1e-5).contains(&lon),
                    "lon {lon} outside [{lon_lo}, {lon_hi}]"
                );
                assert!(
                    (1.0 - 1e-5..=4.0 + 1e-5).contains(&lat),
                    "lat {lat} outside [1.0, 4.0]"
                );
                if (lon - 5.0).abs() < 1e-5 {
                    by_level.entry(key).or_default().push(lat);
                }
            }
        }
        by_level
            .values_mut()
            .for_each(|v| v.sort_by(f64::total_cmp));
        by_level
    };

    let left = edge_crossings(
        &reader.render(&left_gb, &plan).await.unwrap().bytes,
        1.0,
        5.0,
    );
    let right = edge_crossings(
        &reader.render(&right_gb, &plan).await.unwrap().bytes,
        5.0,
        9.0,
    );
    assert!(
        !left.is_empty(),
        "expected crossings on shared edge lon=5.0"
    );
    assert_eq!(
        left.keys().collect::<Vec<_>>(),
        right.keys().collect::<Vec<_>>()
    );
    for (lvl, ls) in &left {
        let rs = &right[lvl];
        assert_eq!(ls.len(), rs.len());
        assert!(
            ls.iter().zip(rs).all(|(a, b)| (a - b).abs() < 1e-5),
            "mismatch at {lvl}: {ls:?} vs {rs:?}"
        );
    }
}

#[tokio::test]
async fn projected_native_grid() {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    for epsg in [3857, 32614, 3413, 3031] {
        for (builder, dtype, y, dy) in [
            (
                ZarrFixtureBuilder::v2().consolidated(true),
                "<f4",
                [1500., 500.],
                -1000.,
            ),
            (ZarrFixtureBuilder::v3(), "float32", [500., 1500.], 1000.),
        ] {
            let mem = MemoryByteStore::new();
            let base = "mem://projected.zarr";
            insert_fixture(
                &mem,
                base,
                builder
                    .coord_f64("x", &[500., 1500.], json!({}))
                    .coord_f64("y", &y, json!({}))
                    .array_meta(
                        "temp",
                        &[2, 2],
                        &[2, 2],
                        dtype,
                        &["y", "x"],
                        json!("NaN"),
                        json!({"epsg":epsg}),
                    )
                    .chunk("temp", &[0, 0], f32_le_bytes(&[1., 2., 3., 4.])),
            );
            let reader = ZarrReader::open(
                &mem,
                &Arc::new(ZarrCaches::new()),
                crate::gpu::GpuSlot::none(),
                None,
                base,
                Some("temp"),
                None,
                &ZarrOpenOpts::default(),
            )
            .await
            .unwrap();
            let info = reader.dataset_info();
            assert_eq!(info.native_affine.unwrap().e, -1000.);
            let grid = crate::plan::Target::preview(0).geobox(|| Ok(info)).unwrap();
            assert_eq!(grid.crs, CrsModel::from_epsg(epsg).unwrap());
            assert_eq!(grid.bounds(), [0., 0., 2000., 2000.]);
            let buf = reader
                .read(
                    &grid,
                    &ReadOpts {
                        resample: cogzilla_kernel::ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            let expected = if dy > 0. {
                [3., 4., 1., 2.]
            } else {
                [1., 2., 3., 4.]
            };
            assert_eq!(buf.band_f32_slice(0).unwrap(), &expected);
        }
    }
}

#[tokio::test]
async fn projected_native_grid_bilinear_read_is_exact() {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    // The issue's UTM grid, then ones with inexact coordinates, down to 3 cm pixels.
    for (x0, y0, res) in [
        (500_000., 4_200_000., 10.),
        (433_960.7, 4_649_776.3, 0.3),
        (500_000., 4_649_776., 0.03),
    ] {
        for (builder, dtype) in [
            (ZarrFixtureBuilder::v2().consolidated(true), "<f4"),
            (ZarrFixtureBuilder::v3(), "float32"),
        ] {
            let mem = MemoryByteStore::new();
            let base = "mem://utm.zarr";
            let values = [0., 0., 1e8, 1e8];
            insert_fixture(
                &mem,
                base,
                builder
                    .coord_f64("x", &[x0, x0 + res], json!({}))
                    .coord_f64("y", &[y0, y0 - res], json!({}))
                    .array_meta(
                        "v",
                        &[2, 2],
                        &[2, 2],
                        dtype,
                        &["y", "x"],
                        json!("NaN"),
                        json!({"epsg": 32614}),
                    )
                    .chunk("v", &[0, 0], f32_le_bytes(&values)),
            );
            let reader = ZarrReader::open(
                &mem,
                &Arc::new(ZarrCaches::new()),
                crate::gpu::GpuSlot::none(),
                None,
                base,
                Some("v"),
                None,
                &ZarrOpenOpts::default(),
            )
            .await
            .unwrap();
            let grid = crate::plan::Target::preview(0)
                .geobox(|| Ok(reader.dataset_info()))
                .unwrap();
            let buf = reader.read(&grid, &ReadOpts::default()).await.unwrap();
            assert_eq!(buf.band_f32_slice(0).unwrap(), &values, "{x0} {res}");
        }
    }
}
