use super::*;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;

#[tokio::test]
async fn resolve_empty_stats_descriptions_probes_bands_and_falls_back() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_pgstac_empty_stats_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cog_path = dir.join("rgb.tif");
    let bytes = GeoTiffBuilder::new(16, 16)
        .bounds([0.0, 0.0, 1.0, 1.0])
        .build_typed_f64_fn(SampleType::Uint8, 3, |_, _, _| 10.0);
    std::fs::write(&cog_path, bytes).unwrap();

    let store = cogzilla_io::CogStore::new(1024 * 1024);
    let tiler = TilerContext::new(store, 1024 * 1024);
    let asset = AssetSpec {
        name: "visual".into(),
        indexes: None,
        expression: None,
    };
    let probe = vec![(
        "item-1".into(),
        vec![cog_path.to_string_lossy().into_owned()],
    )];

    // Probing a 3-band COG yields all 3 bands matching an intersecting feature.
    let probed = resolve_empty_stats_descriptions(
        &tiler,
        &probe,
        std::slice::from_ref(&asset),
        false,
        None,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        probed,
        vec![
            ("b1".into(), "visual_b1".into()),
            ("b2".into(), "visual_b2".into()),
            ("b3".into(), "visual_b3".into()),
        ]
    );

    // Bad bidx against a probed COG is rejected with BadRequest.
    let bad_asset = AssetSpec {
        name: "visual".into(),
        indexes: Some(vec![99]),
        expression: None,
    };
    let err =
        resolve_empty_stats_descriptions(&tiler, &probe, &[bad_asset], false, None, None, None)
            .await
            .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest, got {err:?}"
    );

    // Empty search (no probe scenes) falls back cleanly to 1 band per requested asset.
    let fallback = resolve_empty_stats_descriptions(&tiler, &[], &[asset], false, None, None, None)
        .await
        .unwrap();
    assert_eq!(fallback, vec![("b1".into(), "visual_b1".into())]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resolve_empty_stats_descriptions_propagates_fatal_cancelled_open() {
    use bytes::Bytes;
    use cogzilla_io::{ByteStore, IoError, MaybeSend, RangeResponse};
    use cogzilla_rt::work::WorkError;
    use std::future::Future;

    #[derive(Clone, Default)]
    struct CancellingStore;

    impl ByteStore for CancellingStore {
        fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _length: u64,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            std::future::ready(Err(IoError::Work(WorkError::Cancelled)))
        }

        fn get_suffix(
            &self,
            _uri: &str,
            _length: u64,
        ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
            std::future::ready(Err(IoError::Work(WorkError::Cancelled)))
        }

        fn get_size(
            &self,
            _uri: &str,
        ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
            std::future::ready(Err(IoError::Work(WorkError::Cancelled)))
        }

        fn get_bytes_capped(
            &self,
            _uri: &str,
            _max_bytes: usize,
        ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
            std::future::ready(Err(IoError::Work(WorkError::Cancelled)))
        }
    }

    impl crate::block_store::CogBlockStore for CancellingStore {}

    let tiler = TilerContext::new(CancellingStore, 1024);
    let asset = AssetSpec {
        name: "visual".into(),
        indexes: None,
        expression: None,
    };
    let probe = vec![("item-1".into(), vec!["mem://cancelled.tif".into()])];

    let err = resolve_empty_stats_descriptions(&tiler, &probe, &[asset], false, None, None, None)
        .await
        .expect_err("fatal Cancelled open must not fall back to default descriptions");
    assert!(
        matches!(err, TilerError::Work(WorkError::Cancelled)),
        "expected Work(Cancelled), got {err:?}"
    );
}

#[tokio::test]
async fn stats_planes_quality_expr_raw_bands_and_mixed_dtype_mean() {
    use cogzilla_io::MemoryByteStore;

    let make_cog = |bands: usize, kind: SampleType, vals: &[f64]| -> Vec<u8> {
        GeoTiffBuilder::new(4, 4)
            .bounds([0.0, 0.0, 1.0, 1.0])
            .build_typed_f64_fn(kind, bands, |b, _, _| vals[b])
    };

    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(
        "mem://stats_qe_a.tif",
        make_cog(2, SampleType::Float32, &[20.0, 90.0]),
    );
    store.insert(
        "mem://stats_qe_b.tif",
        make_cog(2, SampleType::Float32, &[80.0, 10.0]),
    );
    store.insert(
        "mem://stats_u16.tif",
        make_cog(1, SampleType::Uint16, &[2.0]),
    );
    store.insert(
        "mem://stats_f32.tif",
        make_cog(1, SampleType::Float32, &[1.5]),
    );
    store.insert(
        "mem://stats_f16.tif",
        make_cog(1, SampleType::Float16, &[1.5]),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let (poly, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    }))
    .unwrap();
    let asset = AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    };
    let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);

    // 1. quality_expr scores raw pre-expression bands (20/80 parity).
    let qe_scenes = vec![
        ("a".into(), vec!["mem://stats_qe_a.tif".into()]),
        ("b".into(), vec!["mem://stats_qe_b.tif".into()]),
    ];
    for (sel, expected) in [
        (Selection::QualityHigh, 20.0f64),
        (Selection::QualityLow, 80.0f64),
    ] {
        let params = StatsPlanesParams {
            assets: std::slice::from_ref(&asset),
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection: Some(sel),
            quality_expr: Some("b2"),
            size: PartSize::Query {
                max_size: None,
                width: Some(4),
                height: Some(4),
            },
            bbox,
            mercator: false,
            expression: Some("b1"),
            single: false,
            algorithm: None,
            unscale: false,
            nodata: None,
            cover_scale: 1,
        };
        let res =
            compute_feature_stats_planes(&tiler, qe_scenes.clone(), &poly, &params, dummy_burn)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(res.canvas.len(), 1);
        assert!(
            res.canvas[0].iter().all(|&v| (v - expected).abs() < 1e-4),
            "selection={sel:?}: expected {expected}, got {:?}",
            &res.canvas[0][..4]
        );
    }

    // 2. Order-independent mixed-type Mean ([Uint16, Float32], [Float32, Uint16], and [Uint16, Float16]) -> 1.75.
    for scenes in [
        vec![
            ("u16".into(), vec!["mem://stats_u16.tif".into()]),
            ("f32".into(), vec!["mem://stats_f32.tif".into()]),
        ],
        vec![
            ("f32".into(), vec!["mem://stats_f32.tif".into()]),
            ("u16".into(), vec!["mem://stats_u16.tif".into()]),
        ],
        vec![
            ("u16".into(), vec!["mem://stats_u16.tif".into()]),
            ("f16".into(), vec!["mem://stats_f16.tif".into()]),
        ],
    ] {
        let params = StatsPlanesParams {
            assets: std::slice::from_ref(&asset),
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection: Some(Selection::Mean),
            quality_expr: None,
            size: PartSize::Query {
                max_size: None,
                width: Some(4),
                height: Some(4),
            },
            bbox,
            mercator: false,
            expression: None,
            single: false,
            algorithm: None,
            unscale: false,
            nodata: None,
            cover_scale: 1,
        };
        let res = compute_feature_stats_planes(&tiler, scenes.clone(), &poly, &params, dummy_burn)
            .await
            .unwrap()
            .unwrap();
        assert!(
            res.canvas[0].iter().all(|&v| (v - 1.75).abs() < 1e-4),
            "scenes={scenes:?}: expected 1.75, got {:?}",
            &res.canvas[0][..4]
        );
    }
}

#[tokio::test]
async fn stats_planes_enforces_working_mem_too_large_busy_and_median_growth_1904() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    use std::sync::Arc;

    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let mut scenes = Vec::new();
    for i in 0..8usize {
        let url = format!("mem://pg_wm_{i}.tif");
        store.insert(
            url.clone(),
            GeoTiffBuilder::new(8, 8).bounds(bbox).build_typed_f64_fn(
                SampleType::Float32,
                1,
                |_, _, _| (i + 1) as f64,
            ),
        );
        scenes.push((format!("s{i}"), vec![url]));
    }
    let (poly, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    }))
    .unwrap();
    let asset = AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    };
    let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);
    let make_params = |selection| StatsPlanesParams {
        assets: std::slice::from_ref(&asset),
        asset_as_band: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        selection,
        quality_expr: None,
        // 512x512 f64 plane = 2 MiB; final reduce_est = 2 + 10 = 12 MiB.
        size: PartSize::Query {
            max_size: None,
            width: Some(512),
            height: Some(512),
        },
        bbox,
        mercator: false,
        expression: None,
        single: false,
        algorithm: None,
        unscale: false,
        nodata: None,
        cover_scale: 1,
    };

    // 1. Oversized (10 MiB budget < 12 MiB final reduce_est) -> WorkError::TooLarge, lease released.
    let tight = Arc::new(WorkingMemoryBudget::new(10 * 1024 * 1024));
    let t1 = TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight));
    let err = compute_feature_stats_planes(
        &t1,
        scenes[..1].to_vec(),
        &poly,
        &make_params(None),
        dummy_burn,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
        "got {err:?}"
    );
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Contended (20 MiB budget with 10 MiB held -> 10 MiB free < 12 MiB) -> WorkError::Busy.
    let shared = Arc::new(WorkingMemoryBudget::new(20 * 1024 * 1024));
    let t2 =
        TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared));
    let held = shared.try_acquire(10 * 1024 * 1024).unwrap();
    let err_busy = compute_feature_stats_planes(
        &t2,
        scenes[..1].to_vec(),
        &poly,
        &make_params(None),
        dummy_burn,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_busy, TilerError::Work(WorkError::Busy { .. })),
        "got {err_busy:?}"
    );
    drop(held);
    assert_eq!(shared.snapshot().live_bytes, 0);

    // 3. Median growth across 8 scenes (scene 2 + held 16 = 18 MiB) exceeds 14 MiB
    //    budget that fits 1 scene (12 MiB), while 24 MiB budget succeeds and holds lease until drop.
    let mid = Arc::new(WorkingMemoryBudget::new(14 * 1024 * 1024));
    let t_mid =
        TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&mid));
    let one = compute_feature_stats_planes(
        &t_mid,
        scenes[..1].to_vec(),
        &poly,
        &make_params(Some(Selection::Median)),
        dummy_burn,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(mid.snapshot().live_bytes, 12 * 1024 * 1024);
    drop(one);
    assert_eq!(mid.snapshot().live_bytes, 0);

    let err_grow = compute_feature_stats_planes(
        &t_mid,
        scenes.clone(),
        &poly,
        &make_params(Some(Selection::Median)),
        dummy_burn,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_grow, TilerError::Work(WorkError::TooLarge { .. })),
        "got {err_grow:?}"
    );
    assert_eq!(mid.snapshot().live_bytes, 0);

    let big = Arc::new(WorkingMemoryBudget::new(24 * 1024 * 1024));
    let t_big = TilerContext::new(store, 4 * 1024 * 1024).with_working_mem(Arc::clone(&big));
    let all = compute_feature_stats_planes(
        &t_big,
        scenes,
        &poly,
        &make_params(Some(Selection::Median)),
        dummy_burn,
    )
    .await
    .unwrap()
    .unwrap();
    assert!((all.canvas[0][0] - 4.5).abs() < 1e-6);
    assert_eq!(big.snapshot().live_bytes, 12 * 1024 * 1024);
    drop(all);
    assert_eq!(big.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn stats_planes_first_early_exit_and_last_asset_absent_as_1902() {
    use cogzilla_io::MemoryByteStore;

    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    for (uri, nd, val) in [
        ("mem://s_front.tif", None, 11.0),
        ("mem://sa_data.tif", Some(0.0), 100.0),
        ("mem://sa_qual.tif", Some(-9999.0), -9999.0),
        ("mem://sb_data.tif", Some(0.0), 42.0),
        ("mem://sb_qual.tif", Some(-9999.0), -5.0),
    ] {
        store.insert(
            uri.to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(nd)
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| val),
        );
    }
    let tiler = TilerContext::new(store, 0);
    let (poly, _) = PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    }))
    .unwrap();
    let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);
    let make_params = |assets, selection| StatsPlanesParams {
        assets,
        asset_as_band: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        selection: Some(selection),
        quality_expr: None,
        size: PartSize::Query {
            max_size: None,
            width: Some(4),
            height: Some(4),
        },
        bbox,
        mercator: false,
        expression: None,
        single: false,
        algorithm: None,
        unscale: false,
        nodata: None,
        cover_scale: 1,
    };

    // 1. Explicit Selection::First breaks before opening missing rear scene.
    let one_asset = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let res = compute_feature_stats_planes(
        &tiler,
        vec![
            ("s0".into(), vec!["mem://s_front.tif".into()]),
            ("s1".into(), vec!["mem://never_opened_rear.tif".into()]),
        ],
        &poly,
        &make_params(&one_asset, Selection::First),
        dummy_burn,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(res.used, vec!["s0"]);
    assert!(res.canvas[0].iter().all(|&v| (v - 11.0).abs() < 1e-4));

    // 2. LastBandHigh seeds absent_as from trailing quality asset nodata (-9999 < -5 -> 42.0 wins).
    let two_assets = [
        AssetSpec {
            name: "data".into(),
            indexes: None,
            expression: None,
        },
        AssetSpec {
            name: "qual".into(),
            indexes: None,
            expression: None,
        },
    ];
    let res_abs = compute_feature_stats_planes(
        &tiler,
        vec![
            (
                "a".into(),
                vec!["mem://sa_data.tif".into(), "mem://sa_qual.tif".into()],
            ),
            (
                "b".into(),
                vec!["mem://sb_data.tif".into(), "mem://sb_qual.tif".into()],
            ),
        ],
        &poly,
        &make_params(&two_assets, Selection::LastBandHigh),
        dummy_burn,
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        res_abs.canvas[0].iter().all(|&v| (v - 42.0).abs() < 1e-4),
        "got {:?}",
        &res_abs.canvas[0][..4]
    );
}

#[test]
fn semicolon_stats_skip_incomplete_scene_pixels_before_mosaicking() {
    let program = Program::compile("b1;B2", 3).unwrap();
    let mut canvas = vec![vec![f64::NAN; 2]; 2];
    let probe = crate::work::current_cancel_probe();
    for planes in [
        [vec![f64::NAN, 4.], vec![10., 30.], vec![f64::NAN; 2]],
        [vec![6., 7.], vec![40., 50.], vec![f64::NAN; 2]],
    ] {
        eval_program_into(&program, &planes, &mut canvas, false, &probe).unwrap();
    }
    assert_eq!(canvas, [vec![6., 4.], vec![40., 30.]]);
}
