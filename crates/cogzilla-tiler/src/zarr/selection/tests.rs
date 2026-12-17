use super::*;

// -----------------------------------------------------------------------
// effective_zarr_nodata
// -----------------------------------------------------------------------

#[test]
fn effective_zarr_nodata_preserves_none_and_non_f16() {
    assert_eq!(effective_zarr_nodata(SampleType::Float16, None), None);
    assert_eq!(effective_zarr_nodata(SampleType::Float32, None), None);
    assert_eq!(
        effective_zarr_nodata(SampleType::Float32, Some(-9999.25)),
        Some(-9999.25)
    );
    assert_eq!(
        effective_zarr_nodata(SampleType::Float64, Some(0.123_456_789)),
        Some(0.123_456_789)
    );
    assert_eq!(
        effective_zarr_nodata(SampleType::Int16, Some(-32768.0)),
        Some(-32768.0)
    );
    let nan_f32 = effective_zarr_nodata(SampleType::Float32, Some(f64::NAN)).unwrap();
    assert!(nan_f32.is_nan());
}

#[test]
fn effective_zarr_nodata_quantizes_finite_f16_and_preserves_nan() {
    // 1.0001 cannot be represented exactly in IEEE 754 binary16; quantizes to 1.0.
    let quantized = effective_zarr_nodata(SampleType::Float16, Some(1.0001)).unwrap();
    assert_eq!(
        quantized,
        f64::from(cogzilla_codec::quantize_f16_nodata(1.0001_f32))
    );
    assert_eq!(quantized, 1.0);

    // -9999.0 quantizes to nearest binary16 value (-10000.0).
    let q_neg = effective_zarr_nodata(SampleType::Float16, Some(-9999.0)).unwrap();
    assert_eq!(
        q_neg,
        f64::from(cogzilla_codec::quantize_f16_nodata(-9999.0_f32))
    );
    assert_ne!(q_neg, -9999.0);

    // NaN passes through unchanged without panicking or quantizing.
    let nan_f16 = effective_zarr_nodata(SampleType::Float16, Some(f64::NAN)).unwrap();
    assert!(nan_f16.is_nan());
}

// -----------------------------------------------------------------------
// ZarrAlg resolution
// -----------------------------------------------------------------------

#[test]
fn zarr_alg_from_name_resolves_all_supported_families() {
    let dem = DemParams::default();

    // DEM stencil (hillshade, slope, aspect, tri)
    let hs = ZarrAlg::from_name("hillshade", &dem, 0.5, 5, 1.0, false).unwrap();
    assert!(matches!(hs, ZarrAlg::DemStencil { .. }));

    let slope = ZarrAlg::from_name("slope", &dem, 0.5, 5, 1.0, false).unwrap();
    assert!(matches!(slope, ZarrAlg::DemStencil { .. }));

    // Shaded relief
    let sr = ZarrAlg::from_name("shaded_relief", &dem, 0.5, 5, 1.0, false).unwrap();
    assert!(matches!(
        sr,
        ZarrAlg::ShadedRelief {
            alg: DemAlgorithm::ShadedRelief { .. },
            ..
        }
    ));

    // Direct terrain encodings
    let trgb = ZarrAlg::from_name("terrainrgb", &dem, 0.5, 5, 1.0, false).unwrap();
    assert!(matches!(trgb, ZarrAlg::TerrainRgb(_)));

    let terr = ZarrAlg::from_name("terrarium", &dem, 0.5, 5, 1.0, false).unwrap();
    assert!(matches!(terr, ZarrAlg::TerrainRgb(_)));

    // Rounding & thresholding
    assert!(matches!(
        ZarrAlg::from_name("ceil", &dem, 0.5, 5, 1.0, false).unwrap(),
        ZarrAlg::Ceil
    ));
    assert!(matches!(
        ZarrAlg::from_name("floor", &dem, 0.5, 5, 1.0, false).unwrap(),
        ZarrAlg::Floor
    ));
    match ZarrAlg::from_name("bitonal", &dem, 42.5, 5, 1.0, false).unwrap() {
        ZarrAlg::Bitonal { threshold } => assert_eq!(threshold, 42.5),
        other => panic!("expected Bitonal, got {other:?}"),
    }

    // SAR speckle filters
    match ZarrAlg::from_name("lee", &dem, 0.0, 7, 2.5, true).unwrap() {
        ZarrAlg::Speckle(SpeckleAlgorithm::Lee {
            window: 7,
            looks,
            to_db: true,
        }) => assert_eq!(looks, 2.5),
        other => panic!("expected Lee speckle, got {other:?}"),
    }
    assert!(matches!(
        ZarrAlg::from_name("gammamap", &dem, 0.0, 5, 1.0, false).unwrap(),
        ZarrAlg::Speckle(SpeckleAlgorithm::GammaMap { .. })
    ));
    assert!(matches!(
        ZarrAlg::from_name("refinedlee", &dem, 0.0, 5, 1.0, false).unwrap(),
        ZarrAlg::Speckle(SpeckleAlgorithm::RefinedLee { .. })
    ));

    // Vector extraction
    assert!(matches!(
        ZarrAlg::from_name("isobands", &dem, 0.0, 5, 1.0, false).unwrap(),
        ZarrAlg::Vector("isobands")
    ));
    assert!(matches!(
        ZarrAlg::from_name("polygonize", &dem, 0.0, 5, 1.0, false).unwrap(),
        ZarrAlg::Vector("polygonize")
    ));
}

#[test]
fn zarr_alg_rejects_unknown_and_unsupported_single_band_algorithms() {
    let dem = DemParams::default();

    let err = ZarrAlg::from_name("definitely_not_an_alg", &dem, 0.0, 5, 1.0, false).unwrap_err();
    assert!(
        err.to_string().contains("unknown algorithm"),
        "unexpected error: {err}"
    );

    // #3297: single-band Zarr supports cast, min, max, mean, sum (matching titiler.xarray).
    assert!(matches!(
        ZarrAlg::from_name("cast", &dem, 0.5, 5, 1.0, false).unwrap(),
        ZarrAlg::Cast {
            target: cogzilla_raster::SampleType::Uint8
        }
    ));
    for (name, expected_dtype) in [
        ("min", None),
        ("max", None),
        ("sum", None),
        ("mean", Some(cogzilla_raster::SampleType::Float64)),
    ] {
        assert!(matches!(
            ZarrAlg::from_name(name, &dem, 0.5, 5, 1.0, false).unwrap(),
            ZarrAlg::Identity { out_dtype } if out_dtype == expected_dtype
        ));
    }

    for unsupported in [
        AlgorithmId::NormalizedIndex,
        AlgorithmId::LuptonRgb,
        AlgorithmId::Pansharpen,
    ] {
        let err = ZarrAlg::from_algorithm_id(
            unsupported,
            unsupported.as_str(),
            &dem,
            0.0,
            5,
            1.0,
            false,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("not supported on single-band Zarr variables"),
            "unexpected error for {unsupported:?}: {err}"
        );
    }
}

// -----------------------------------------------------------------------
// ZarrRenderSpec::compile_single_band_expr & ZarrRenderOpts::default
// -----------------------------------------------------------------------

#[test]
fn compile_single_band_expr_accepts_b1_and_rejects_multiband_or_invalid() {
    let prog = ZarrRenderSpec::compile_single_band_expr("b1 * 2.0 + 1.0").unwrap();
    assert_eq!(prog.used_bands, vec![1]);

    let constant = ZarrRenderSpec::compile_single_band_expr("42.0").unwrap();
    assert!(constant.used_bands.is_empty());

    let db_preset = ZarrRenderSpec::compile_single_band_expr(" db ").unwrap();
    assert_eq!(db_preset.used_bands, vec![1]);

    // Multi-band algebraic expression rejected.
    let err = ZarrRenderSpec::compile_single_band_expr("b1 + b2").unwrap_err();
    assert!(
        err.to_string().contains("only supports band b1"),
        "unexpected error: {err}"
    );

    // Multi-band preset spectral index rejected.
    let err = ZarrRenderSpec::compile_single_band_expr("ndvi").unwrap_err();
    assert!(
        err.to_string().contains("only b1 supported"),
        "unexpected error: {err}"
    );

    // Syntax error rejected.
    let err = ZarrRenderSpec::compile_single_band_expr("b1 + * (").unwrap_err();
    assert!(
        err.to_string().contains("invalid expression"),
        "unexpected error: {err}"
    );
}

#[test]
fn render_opts_default_values() {
    let defaults = ZarrRenderOpts::default();
    assert!(!defaults.unscale);
    assert_eq!(defaults.nodata, None);
    assert_eq!(defaults.resample, ResampleMode::Bilinear);
    assert_eq!(defaults.complex_mode, None);
    assert_eq!(defaults.rescale, None);
    assert_eq!(defaults.colormap, ColormapName::Grayscale);
    assert!(!defaults.colormap_explicit);
    assert!(defaults.return_mask);
}

// -----------------------------------------------------------------------
// ZarrBandSelection helpers
// -----------------------------------------------------------------------

#[test]
fn band_selection_accessors() {
    let empty_single = ZarrBandSelection::Single(vec![]);
    assert!(!empty_single.is_temporal());
    assert_eq!(empty_single.single_band_idx(), None);

    let pinned_single = ZarrBandSelection::Single(vec![(0, 3), (1, 7)]);
    assert!(!pinned_single.is_temporal());
    assert_eq!(pinned_single.single_band_idx(), Some(3));

    let temporal = ZarrBandSelection::Temporal(TemporalPlan {
        op: TemporalOp::Mean,
        params: TemporalParams::default(),
        time_axis: 0,
        pinned: vec![],
        slices: vec![TemporalSlice {
            slice_idx: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: true,
        }],
    });
    assert!(temporal.is_temporal());
    assert_eq!(temporal.single_band_idx(), None);
}

// -----------------------------------------------------------------------
// Async tests backed by in-memory Zarr stores (MemoryStore)
// -----------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
mod async_tests {
    use super::*;
    use crate::zarr::cache::ZarrCaches;
    use cogzilla_zarr::{MemoryStore, ZarrCaps, fixture::ZarrFixtureBuilder, select_variable};

    fn f32_le(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i64_le(vals: &[i64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u64_le(vals: &[u64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// 2D `(y=2, x=2)` store.
    fn make_2d_store() -> MemoryStore {
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("temp", &[0, 0], f32_le(&[1.0, 2.0, 3.0, 4.0]))
            .build_memory()
    }

    /// 3D `(time=4, y=2, x=2)` store with CF time `"days since 2024-01-01"`.
    /// Pixel values at slice `t` are `[10*(t+1), 10*(t+1)+1, 10*(t+1)+2, 10*(t+1)+3]`.
    fn make_3d_cf_store() -> MemoryStore {
        let mut b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .coord_f64(
                "time",
                &[0.0, 1.0, 2.0, 3.0],
                json!({"units": "days since 2024-01-01"}),
            )
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[4, 2, 2],
                &[1, 2, 2],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            );
        for t in 0..4usize {
            let base = ((t + 1) * 10) as f32;
            b = b.chunk(
                "temp",
                &[t, 0, 0],
                f32_le(&[base, base + 1.0, base + 2.0, base + 3.0]),
            );
        }
        b.build_memory()
    }

    /// 4D `(time=3, level=level_len, y=2, x=2)` store.
    fn make_4d_store(level_len: u64) -> MemoryStore {
        let levels: Vec<f64> = (0..level_len).map(|i| 100.0 * ((i + 1) as f64)).collect();
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .coord_f64(
                "time",
                &[0.0, 10.0, 20.0],
                json!({"units": "days since 2024-01-01"}),
            )
            .coord_f64("level", &levels, json!({}))
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[3, level_len, 2, 2],
                &[1, 1, 2, 2],
                "<f4",
                &["time", "level", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory()
    }

    // -------------------------------------------------------------------
    // find_coord_meta
    // -------------------------------------------------------------------

    #[tokio::test]
    async fn find_coord_meta_prefers_group_then_falls_back_to_root() {
        let store = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta(
                "root_only",
                &[2],
                &[2],
                "<f8",
                &["root_only"],
                Value::Null,
                json!({}),
            )
            .array_meta(
                "shared",
                &[2],
                &[2],
                "<f8",
                &["shared"],
                Value::Null,
                json!({}),
            )
            .group("sub", json!({}))
            .array_meta(
                "sub/shared",
                &[3],
                &[3],
                "<f8",
                &["shared"],
                Value::Null,
                json!({}),
            )
            .build_memory();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let sub = h.group(Some("sub")).unwrap();

        // Present in subgroup: picks subgroup array (shape [3]).
        let (meta, prefix) = find_coord_meta(&h, &sub, "shared");
        assert_eq!(meta.unwrap().shape, vec![3]);
        assert_eq!(prefix, "sub/shared");

        // Missing in subgroup, present in root: falls back to root (shape [2]).
        let (meta, prefix) = find_coord_meta(&h, &sub, "root_only");
        assert_eq!(meta.unwrap().shape, vec![2]);
        assert_eq!(prefix, "root_only");

        // Missing everywhere.
        let (meta, prefix) = find_coord_meta(&h, &sub, "missing");
        assert!(meta.is_none());
        assert!(prefix.is_empty());
    }

    // -------------------------------------------------------------------
    // coord_range_hint
    // -------------------------------------------------------------------

    #[tokio::test]
    async fn coord_range_hint_formats_numeric_int64_uint64_string_and_fallback() {
        let store = ZarrFixtureBuilder::v2()
            .consolidated(true)
            // Unsorted numeric values to verify min/max computation.
            .coord_f64("num", &[20.0, 5.0, 12.5], json!({}))
            .coord_f64(
                "cf_num",
                &[0.0, 1.0, 2.0],
                json!({"units": "days since 2024-01-01"}),
            )
            .array_meta(
                "i64_coord",
                &[3],
                &[3],
                "<i8",
                &["i64_coord"],
                Value::Null,
                json!({"units": "days since 2024-01-01"}),
            )
            .chunk("i64_coord", &[0], i64_le(&[10, 0, 5]))
            .array_meta(
                "u64_coord",
                &[3],
                &[3],
                "<u8",
                &["u64_coord"],
                Value::Null,
                json!({"units": "days since 2024-01-01"}),
            )
            .chunk("u64_coord", &[0], u64_le(&[0, 3, 6]))
            .array_meta(
                "str_coord",
                &[3],
                &[3],
                "|S3",
                &["str_coord"],
                Value::Null,
                json!({}),
            )
            .chunk("str_coord", &[0], b"redgrnblu".to_vec())
            .build_memory();

        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();

        assert_eq!(
            coord_range_hint(&store, &g, "num", 3, false).await,
            "[5..20] (len=3)"
        );
        assert_eq!(
            coord_range_hint(&store, &g, "cf_num", 3, false).await,
            "[0..2] (len=3)"
        );
        let cf_iso = coord_range_hint(&store, &g, "cf_num", 3, true).await;
        assert!(
            cf_iso.contains("2024-01-01")
                && cf_iso.contains("2024-01-03")
                && cf_iso.ends_with("(len=3)"),
            "unexpected cf_iso hint: {cf_iso}"
        );

        assert_eq!(
            coord_range_hint(&store, &g, "i64_coord", 3, false).await,
            "[0..10] (len=3)"
        );
        let i64_iso = coord_range_hint(&store, &g, "i64_coord", 3, true).await;
        assert!(
            i64_iso.contains("2024-01-01") && i64_iso.contains("2024-01-11"),
            "unexpected i64_iso hint: {i64_iso}"
        );

        assert_eq!(
            coord_range_hint(&store, &g, "u64_coord", 3, false).await,
            "[0..6] (len=3)"
        );
        let u64_iso = coord_range_hint(&store, &g, "u64_coord", 3, true).await;
        assert!(
            u64_iso.contains("2024-01-01") && u64_iso.contains("2024-01-07"),
            "unexpected u64_iso hint: {u64_iso}"
        );

        assert_eq!(
            coord_range_hint(&store, &g, "str_coord", 3, true).await,
            "[\"red\"..\"blu\"] (len=3)"
        );

        // Missing coordinate array falls back to index range.
        assert_eq!(
            coord_range_hint(&store, &g, "absent", 5, true).await,
            "indices [0..4] (len=5)"
        );
        assert_eq!(
            coord_range_hint(&store, &g, "absent", 0, true).await,
            "indices [0..0] (len=0)"
        );
    }

    // -------------------------------------------------------------------
    // resolve_non_spatial_slices_parts
    // -------------------------------------------------------------------

    #[tokio::test]
    async fn resolve_non_spatial_slices_2d_and_errors() {
        let store = make_2d_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        let pinned = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
        })
        .await
        .unwrap();
        assert!(pinned.is_empty());

        // Spatial dim in sel is rejected.
        let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["x=0.5".to_string()],
            bidx_0based: None,
            decode_times: true,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("unknown or spatial dimension"));

        // Range syntax without temporal_op is rejected.
        let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["time=0..2".to_string()],
            bidx_0based: None,
            decode_times: true,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("requires 'temporal_op'"));
    }

    #[tokio::test]
    async fn resolve_non_spatial_slices_3d_bidx_and_cf_sel() {
        let store = make_3d_cf_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        // Default 3D slice without sel -> bidx_0based.unwrap_or(0).
        let pinned_default = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
        })
        .await
        .unwrap();
        assert_eq!(pinned_default, vec![(0, 0)]);

        let pinned_bidx = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &[],
            bidx_0based: Some(2),
            decode_times: true,
        })
        .await
        .unwrap();
        assert_eq!(pinned_bidx, vec![(0, 2)]);

        // CF ISO date selection resolves to index 2 ("2024-01-03").
        let pinned_iso = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["time=2024-01-03".to_string()],
            bidx_0based: None,
            decode_times: true,
        })
        .await
        .unwrap();
        assert_eq!(pinned_iso, vec![(0, 2)]);

        // Multi-value sel (repeated dim params) rejected for single-band raster op.
        let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["time=0".to_string(), "time=2".to_string()],
            bidx_0based: None,
            decode_times: false,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("requires a single pinned value"));
    }

    #[tokio::test]
    async fn resolve_non_spatial_slices_4d_pinning_and_size1_auto_pin() {
        // 4D with level_len = 2: requires explicit sel for both time and level.
        let store = make_4d_store(2);
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        let pinned = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["time=10".to_string(), "level=200".to_string()],
            bidx_0based: None,
            decode_times: false,
        })
        .await
        .unwrap();
        assert_eq!(pinned, vec![(0, 1), (1, 1)]);

        // Missing level reports range hint in error.
        let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            var_name: &sv.name,
            rank: sv.meta.rank(),
            dims: &sv.dims,
            sel_params: &["time=10".to_string()],
            bidx_0based: None,
            decode_times: false,
        })
        .await
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("requires 'sel' pinning"), "got: {msg}");
        assert!(msg.contains("level [100..200] (len=2)"), "got: {msg}");

        // 4D with level_len = 1: size-1 dimension is auto-pinned to 0.
        let store1 = make_4d_store(1);
        let h1 = ZarrHierarchy::open(&store1).await.unwrap();
        let g1 = h1.group(None).unwrap();
        let sv1 = select_variable(&h1, None, Some("temp")).unwrap();
        let pinned1 = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store: &store1,
            hierarchy: &h1,
            group: &g1,
            var_name: &sv1.name,
            rank: sv1.meta.rank(),
            dims: &sv1.dims,
            sel_params: &["time=20".to_string()],
            bidx_0based: None,
            decode_times: false,
        })
        .await
        .unwrap();
        assert_eq!(pinned1, vec![(0, 2), (1, 0)]);
    }

    // -------------------------------------------------------------------
    // resolve_temporal_axis_and_slices
    // -------------------------------------------------------------------

    #[tokio::test]
    async fn resolve_temporal_axis_rejects_2d_and_zero_length() {
        let store = make_2d_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        let err = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], true, true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("requires at least a 3-D array"));

        // Zero-length temporal dimension.
        let zstore = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[0, 2, 2],
                &[1, 2, 2],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory();
        let zh = ZarrHierarchy::open(&zstore).await.unwrap();
        let zg = zh.group(None).unwrap();
        let zsv = select_variable(&zh, None, Some("temp")).unwrap();
        let err = resolve_temporal_axis_and_slices(&zstore, &zh, &zg, &zsv, &[], true, true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("has length 0"));
    }

    #[tokio::test]
    async fn resolve_temporal_axis_3d_cf_range_and_discrete_sel() {
        let store = make_3d_cf_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        // Full axis with decode_times=true.
        let full = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], true, true)
            .await
            .unwrap();
        assert_eq!(full.time_axis, 0);
        assert_eq!(full.time_dim_name, "time");
        assert!(full.pinned.is_empty());
        assert_eq!(full.raw_slices.len(), 4);
        assert!(full.cf_time.is_some());
        assert!(
            full.time_labels[&0]
                .as_str()
                .unwrap()
                .starts_with("2024-01-01")
        );

        // ISO range selection.
        let ranged = resolve_temporal_axis_and_slices(
            &store,
            &h,
            &g,
            &sv,
            &["time=2024-01-02..2024-01-03".to_string()],
            true,
            true,
        )
        .await
        .unwrap();
        assert_eq!(ranged.raw_slices, vec![(1, 1.0), (2, 2.0)]);

        // Numeric discrete selection with decode_times=false.
        let discrete = resolve_temporal_axis_and_slices(
            &store,
            &h,
            &g,
            &sv,
            &["time=0".to_string(), "time=3".to_string()],
            false,
            true,
        )
        .await
        .unwrap();
        assert_eq!(discrete.raw_slices, vec![(0, 0.0), (3, 3.0)]);
        assert!(discrete.cf_time.is_none());
        assert_eq!(discrete.time_labels[&3], json!(3.0));
    }

    fn integer_cube(dtype: &str, coords: &[i128], depth: u64) -> MemoryStore {
        let len = coords.len() as u64;
        let width = dtype[2..].parse::<usize>().unwrap();
        let bytes: Vec<_> = coords
            .iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(width))
            .collect();
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta(
                "time",
                &[len],
                &[len],
                dtype,
                &["time"],
                Value::Null,
                json!({}),
            )
            .chunk("time", &[0], bytes)
            .array_meta(
                "temp",
                &[depth, 2, 2],
                &[1, 2, 2],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory()
    }

    #[tokio::test]
    async fn integer_range_oracle_2948() {
        const B: i128 = 1 << 53;
        const SCALE: i128 = 10_000_000_000;
        for (dtype, first, count) in [
            ("<i8", B, 5),
            ("<u8", B, 5),
            ("<i8", i64::MIN as i128, 4),
            ("<i8", i64::MAX as i128 - 3, 4),
            ("<u8", u64::MAX as i128 - 3, 4),
            ("<i4", i32::MAX as i128 - 3, 4),
            ("<u4", u32::MAX as i128 - 3, 4),
        ] {
            let mut coords: Vec<_> = (first..first + count).collect();
            for descending in [false, true] {
                if descending {
                    coords.reverse();
                }
                let store = integer_cube(dtype, &coords, count as u64);
                let h = ZarrHierarchy::open(&store).await.unwrap();
                let g = h.group(None).unwrap();
                let sv = select_variable(&h, None, Some("temp")).unwrap();
                // Compare fixed-point integers directly, independent of decimal parsing and rounding.
                for &n in &coords {
                    let exact = n * SCALE;
                    let step = n.signum();
                    let next = n + step;
                    let half = exact + step * SCALE / 2;
                    let tiny = exact + step;
                    let (a, b) = (n.min(next), n.max(next));
                    for (range, lo, hi) in [
                        (format!("{n}..{n}"), exact, exact),
                        (format!("{n}.."), exact, i128::MAX),
                        (format!("..{n}"), i128::MIN, exact),
                        (format!("{n}.5.."), half, i128::MAX),
                        (format!("..{n}.5"), i128::MIN, half),
                        (
                            format!("{a}.5..{b}.5"),
                            a * SCALE + step * SCALE / 2,
                            b * SCALE + step * SCALE / 2,
                        ),
                        (format!("{n}.0000000001.."), tiny, i128::MAX),
                    ] {
                        let expected: Vec<_> = coords
                            .iter()
                            .enumerate()
                            .filter_map(|(i, v)| (lo..=hi).contains(&(v * SCALE)).then_some(i))
                            .collect();
                        let result = resolve_temporal_axis_and_slices(
                            &store,
                            &h,
                            &g,
                            &sv,
                            &[format!("time={range}")],
                            false,
                            true,
                        )
                        .await;
                        let actual: Vec<_> = match result {
                            Ok(axis) => axis.raw_slices.iter().map(|p| p.0).collect(),
                            Err(ZarrError::SelOutOfRange { .. }) => vec![],
                            Err(err) => panic!("{range}: {err}"),
                        };
                        assert_eq!(actual, expected, "{dtype} {coords:?} {range}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn coordinate_length_mismatch_2948() {
        for len in [3, 5] {
            let store = integer_cube("<i8", &[10, 20, 30, 40, 50][..len], 4);
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();
            let check = |err: ZarrError| {
                assert!(
                    matches!(&err, ZarrError::BadField{field:"shape",detail} if detail.contains("time") && detail.contains(&len.to_string()) && detail.contains('4')),
                    "{err}"
                );
            };
            check(
                resolve_zarr_selection(&ZarrSelectionParams {
                    store: &store,
                    hierarchy: &h,
                    group: &g,
                    sel_var: &sv,
                    sel_params: &["time=20".into()],
                    bidx_0based: None,
                    decode_times: false,
                    temporal_op: None,
                    trend_unit: None,
                    threshold_explicit: None,
                })
                .await
                .unwrap_err(),
            );
            for sel in [vec![], vec!["time=20".into()], vec!["time=10..".into()]] {
                check(
                    resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &sel, false, false)
                        .await
                        .unwrap_err(),
                );
            }
        }
    }

    #[tokio::test]
    async fn resolve_temporal_axis_int64_uint64_string_and_unlabeled_coords() {
        // Int64 & Uint64 coordinate arrays.
        let adjacent = [9007199254740992, 9007199254740993, 9007199254740994];
        for (dtype, raw_bytes, range, expected_slices, expected_label_1) in [
            (
                "<i8",
                i64_le(&[10, 20, 30]),
                "10..20",
                vec![(0, 10.0), (1, 20.0)],
                json!(20_i64),
            ),
            (
                "<u8",
                u64_le(&[10, 20, 30]),
                "10..20",
                vec![(0, 10.0), (1, 20.0)],
                json!(20_u64),
            ),
            (
                "<i8",
                i64_le(&adjacent),
                "9007199254740993..9007199254740993",
                vec![(1, adjacent[1] as f64)],
                json!(adjacent[1]),
            ),
            (
                "<u8",
                u64_le(&[9007199254740992, 9007199254740993, 9007199254740994]),
                "9007199254740993..",
                vec![(1, adjacent[1] as f64), (2, adjacent[2] as f64)],
                json!(9007199254740993_u64),
            ),
            (
                "<u8",
                u64_le(&[u64::MAX, u64::MAX - 1, u64::MAX - 2]),
                "18446744073709551613.5..18446744073709551614",
                vec![(1, (u64::MAX - 1) as f64)],
                json!(u64::MAX - 1),
            ),
        ] {
            let store = ZarrFixtureBuilder::v2()
                .consolidated(true)
                .array_meta("time", &[3], &[3], dtype, &["time"], Value::Null, json!({}))
                .chunk("time", &[0], raw_bytes)
                .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
                .array_meta(
                    "temp",
                    &[3, 2, 2],
                    &[1, 2, 2],
                    "<f4",
                    &["time", "y", "x"],
                    json!("NaN"),
                    json!({}),
                )
                .build_memory();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            let res = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &[format!("time={range}")],
                false,
                true,
            )
            .await
            .unwrap();
            assert_eq!(res.raw_slices, expected_slices, "{range}");
            assert_eq!(res.time_labels[&1], expected_label_1);
        }

        // String coordinate array.
        let sstore = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta("band", &[3], &[3], "|S3", &["band"], Value::Null, json!({}))
            .chunk("band", &[0], b"redgrnblu".to_vec())
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[3, 2, 2],
                &[1, 2, 2],
                "<f4",
                &["band", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory();
        let sh = ZarrHierarchy::open(&sstore).await.unwrap();
        let sg = sh.group(None).unwrap();
        let ssv = select_variable(&sh, None, Some("temp")).unwrap();

        // require_numeric_time=true rejects string coord.
        let err = resolve_temporal_axis_and_slices(&sstore, &sh, &sg, &ssv, &[], false, true)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("requires a numeric or CF time axis")
        );

        // require_numeric_time=false accepts string coord and discrete sel.
        let res = resolve_temporal_axis_and_slices(
            &sstore,
            &sh,
            &sg,
            &ssv,
            &["band=red".to_string(), "band=blu".to_string()],
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(res.raw_slices, vec![(0, 0.0), (2, 1.0)]);
        assert_eq!(res.time_labels[&0], json!("red"));
        assert_eq!(res.time_labels[&2], json!("blu"));

        // Range syntax on string coord rejected.
        let err = resolve_temporal_axis_and_slices(
            &sstore,
            &sh,
            &sg,
            &ssv,
            &["band=red..blu".to_string()],
            false,
            false,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("not supported on string coordinate")
        );

        // Missing 1D coordinate array: no sel falls back to 0..depth; sel returns error.
        let ustore = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[3, 2, 2],
                &[1, 2, 2],
                "<f4",
                &["step", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory();
        let uh = ZarrHierarchy::open(&ustore).await.unwrap();
        let ug = uh.group(None).unwrap();
        let usv = select_variable(&uh, None, Some("temp")).unwrap();

        let fallback = resolve_temporal_axis_and_slices(&ustore, &uh, &ug, &usv, &[], false, true)
            .await
            .unwrap();
        assert_eq!(fallback.raw_slices, vec![(0, 0.0), (1, 1.0), (2, 2.0)]);
        assert_eq!(fallback.time_labels[&2], json!(2));

        let err = resolve_temporal_axis_and_slices(
            &ustore,
            &uh,
            &ug,
            &usv,
            &["step=1".to_string()],
            false,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("has no 1D coordinate array"));
    }

    #[tokio::test]
    async fn resolve_temporal_axis_4d_disambiguation_and_errors() {
        let store = make_4d_store(2);
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        // Varying two non-spatial dims is rejected.
        let err = resolve_temporal_axis_and_slices(
            &store,
            &h,
            &g,
            &sv,
            &["time=0..20".to_string(), "level=100..200".to_string()],
            false,
            true,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("can only vary along a single non-spatial dimension")
        );

        // Varying `level` while pinning `time` selects `level` (axis 1) as temporal axis.
        let on_level = resolve_temporal_axis_and_slices(
            &store,
            &h,
            &g,
            &sv,
            &["level=100..200".to_string(), "time=10".to_string()],
            false,
            true,
        )
        .await
        .unwrap();
        assert_eq!(on_level.time_axis, 1);
        assert_eq!(on_level.time_dim_name, "level");
        assert_eq!(on_level.pinned, vec![(0, 1)]);
        assert_eq!(on_level.raw_slices, vec![(0, 100.0), (1, 200.0)]);

        // Pinning `level` without range sel defaults to unpinned `time` (axis 0).
        let on_time = resolve_temporal_axis_and_slices(
            &store,
            &h,
            &g,
            &sv,
            &["level=200".to_string()],
            false,
            true,
        )
        .await
        .unwrap();
        assert_eq!(on_time.time_axis, 0);
        assert_eq!(on_time.pinned, vec![(1, 1)]);
        assert_eq!(on_time.raw_slices.len(), 3);

        // Leaving non-temporal dim unpinned with len > 1 is rejected.
        let err = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], false, true)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("requires 'sel' pinning for all non-temporal dimensions")
        );
    }

    // -------------------------------------------------------------------
    // resolve_zarr_selection & ZarrVarCtx::read_window
    // -------------------------------------------------------------------

    #[tokio::test]
    async fn resolve_zarr_selection_single_temporal_harmonic_and_validation() {
        let store = make_3d_cf_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();

        // trend_unit without temporal_op -> error.
        let err = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: None,
            trend_unit: Some("days"),
            threshold_explicit: None,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("requires 'temporal_op'"));

        // Single selection.
        let single = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: Some(1),
            decode_times: true,
            temporal_op: None,
            trend_unit: None,
            threshold_explicit: None,
        })
        .await
        .unwrap();
        assert!(!single.is_temporal());
        assert_eq!(single.single_band_idx(), Some(1));

        // Temporal mean.
        let mean = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: Some("mean"),
            trend_unit: None,
            threshold_explicit: None,
        })
        .await
        .unwrap();
        match mean {
            ZarrBandSelection::Temporal(plan) => {
                assert_eq!(plan.op, TemporalOp::Mean);
                assert_eq!(plan.time_axis, 0);
                assert_eq!(plan.slices.len(), 4);
                assert!(plan.params.harmonic_omega.is_none());
            }
            other => panic!("expected Temporal, got {other:?}"),
        }

        // Harmonic op populates finite positive harmonic_omega when CF time is decoded.
        let harm = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: Some("harmonic_amp"),
            trend_unit: Some("days"),
            threshold_explicit: None,
        })
        .await
        .unwrap();
        match harm {
            ZarrBandSelection::Temporal(plan) => {
                assert_eq!(plan.op, TemporalOp::HarmonicAmp);
                let omega = plan.params.harmonic_omega.expect("harmonic_omega");
                assert!(omega.is_finite() && omega > 0.0);
            }
            other => panic!("expected Temporal, got {other:?}"),
        }

        // count_above without explicit threshold fails validation; with threshold succeeds.
        let err = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: Some("count_above"),
            trend_unit: None,
            threshold_explicit: None,
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("threshold"));

        let count_ok = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: Some("count_above"),
            trend_unit: None,
            threshold_explicit: Some(25.0),
        })
        .await
        .unwrap();
        match count_ok {
            ZarrBandSelection::Temporal(plan) => {
                assert_eq!(plan.op, TemporalOp::CountAbove);
                assert_eq!(plan.params.threshold, Some(25.0));
            }
            other => panic!("expected Temporal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn read_zarr_window_reads_single_and_temporal_and_records_metrics() {
        let store = make_3d_cf_store();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let sv = select_variable(&h, None, Some("temp")).unwrap();
        // Single read reserves 16 B (`2*2*f32`); temporal `Mean` peaks at 128 B (`2*2*32`) before
        // shrinking its retained lease to 32 B (`2*2*f64`).
        let budget = std::sync::Arc::new(cogzilla_rt::WorkingMemoryBudget::new(144));
        let caches = ZarrCaches::new().with_working_mem(budget.clone());
        let caps = ZarrCaps::default();

        let var_ctx = crate::zarr::ctx::ZarrVarCtx::new(&store, &caches, &sv);

        // Single slice t=2 -> [30, 31, 32, 33].
        let single = ZarrBandSelection::Single(vec![(0, 2)]);
        let wb_single = var_ctx
            .read_window(&single, (0, 0, 2, 2), 4, &caps, None, false, None)
            .await
            .unwrap();
        assert_eq!(wb_single.blocks.len(), 1);
        match &wb_single.blocks[0].as_ref().expect("decoded block").data {
            cogzilla_raster::BandData::F32(slab) => {
                assert_eq!(slab.as_slice(), &[30.0, 31.0, 32.0, 33.0]);
            }
            other => panic!("expected BandData::F32, got {other:?}"),
        }

        // Temporal mean across all 4 slices: mean(10, 20, 30, 40) = 25 -> [25, 26, 27, 28].
        let temporal = resolve_zarr_selection(&ZarrSelectionParams {
            store: &store,
            hierarchy: &h,
            group: &g,
            sel_var: &sv,
            sel_params: &[],
            bidx_0based: None,
            decode_times: true,
            temporal_op: Some("mean"),
            trend_unit: None,
            threshold_explicit: None,
        })
        .await
        .unwrap();
        let wb_temp = var_ctx
            .read_window(&temporal, (0, 0, 2, 2), 4, &caps, None, false, None)
            .await
            .unwrap();
        assert_eq!(budget.live_bytes(), 48);
        let denied = var_ctx
            .read_window(&temporal, (0, 0, 2, 2), 4, &caps, None, false, None)
            .await
            .unwrap_err();
        assert!(matches!(
            denied,
            ZarrError::Work(cogzilla_rt::WorkError::Busy { .. })
        ));
        drop(wb_single);
        assert_eq!(budget.live_bytes(), 32);
        assert_eq!(wb_temp.blocks.len(), 1);
        match &wb_temp.blocks[0]
            .as_ref()
            .expect("decoded temporal block")
            .data
        {
            cogzilla_raster::BandData::F64(vals) => {
                assert_eq!(vals.as_ref(), &[25.0, 26.0, 27.0, 28.0]);
            }
            other => panic!("expected BandData::F64, got {other:?}"),
        }

        drop(wb_temp);
        assert_eq!(budget.live_bytes(), 0);
        assert!(
            var_ctx
                .read_window(&temporal, (1, 0, 1, 2), 4, &caps, None, false, None)
                .await
                .unwrap()
                .blocks
                .is_empty()
        );

        let ZarrBandSelection::Temporal(plan) = &temporal else {
            panic!("expected temporal selection");
        };
        let mut invalid = plan.clone();
        invalid.pinned.push((invalid.time_axis, 0));
        let invalid = ZarrBandSelection::Temporal(invalid);
        assert!(matches!(
            var_ctx
                .read_window(&invalid, (1, 0, 1, 2), 4, &caps, None, false, None)
                .await,
            Err(ZarrError::InvalidSelection { .. })
        ));

        // The two non-empty reads each record one present block.
        let snap = caches.metrics.snapshot();
        assert_eq!(snap.chunks_fetched, 2);
        assert!(snap.bytes_decoded > 0);
    }
}
