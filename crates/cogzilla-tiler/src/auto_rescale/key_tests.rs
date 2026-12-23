use super::*;

#[test]
fn nodata_key_fragment_separates_none_and_some_zero() {
    let none_frag = nodata_key_fragment(None);
    let zero_frag = nodata_key_fragment(Some(0.0));
    let neg_zero_frag = nodata_key_fragment(Some(-0.0));
    let one_frag = nodata_key_fragment(Some(1.0));
    assert_ne!(none_frag, zero_frag);
    assert_ne!(none_frag, neg_zero_frag);
    assert_ne!(zero_frag, one_frag);
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_cache_key_separates_none_and_some_zero_nodata() {
    let k_none = zarr_rescale_cache_key(
        "etag-1",
        Some("0"),
        "temp",
        Some(0),
        false,
        None,
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    let k_zero = zarr_rescale_cache_key(
        "etag-1",
        Some("0"),
        "temp",
        Some(0),
        false,
        Some(cogzilla_raster::ScalarValue::F64(0.0)),
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    assert_ne!(k_none, k_zero);
    let k_even = zarr_rescale_cache_key(
        "etag-1",
        Some("0"),
        "temp",
        Some(0),
        false,
        Some(cogzilla_raster::ScalarValue::I64(1_i64 << 53)),
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    let k_odd = zarr_rescale_cache_key(
        "etag-1",
        Some("0"),
        "temp",
        Some(0),
        false,
        Some(cogzilla_raster::ScalarValue::I64((1_i64 << 53) + 1)),
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    assert_ne!(k_even, k_odd);

    // Group/variable names containing ':' must never collide across the delimiter.
    let k_split_a = zarr_rescale_cache_key(
        "etag-1",
        Some("a:b"),
        "c",
        Some(0),
        false,
        None,
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    let k_split_b = zarr_rescale_cache_key(
        "etag-1",
        Some("a"),
        "b:c",
        Some(0),
        false,
        None,
        None,
        &ZarrRenderSpec::default(),
        None,
    );
    assert_ne!(k_split_a, k_split_b);
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_cache_key_separates_complex_modes() {
    use cogzilla_raster::ComplexMode;
    let key = |m| {
        zarr_rescale_cache_key(
            "etag-1",
            Some("0"),
            "sar",
            Some(0),
            false,
            None,
            None,
            &ZarrRenderSpec::default(),
            m,
        )
    };
    assert_ne!(
        key(Some(ComplexMode::Amplitude)),
        key(Some(ComplexMode::Phase))
    );
    assert_ne!(key(None), key(Some(ComplexMode::Db)));
}

#[cfg(feature = "zarr")]
#[test]
fn sample_block_value_projects_complex_mode() {
    use cogzilla_raster::{BandData, ComplexMode};
    let band = BandData::ComplexF64 {
        re: vec![0.0f64, 3.0].into(),
        im: vec![2.0f64, 4.0].into(),
    };
    let v = |m| sample_block_value(&band, 0, m);
    assert!((v(Some(ComplexMode::Phase)) - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
    assert_eq!(v(Some(ComplexMode::Imag)), 2.0);
    assert_eq!(v(Some(ComplexMode::Real)), 0.0);
    assert_eq!(
        sample_block_value(&band, 1, Some(ComplexMode::Intensity)),
        25.0
    );
    assert_eq!(sample_block_value(&band, 1, None), 5.0);
}

#[cfg(all(feature = "zarr", not(target_arch = "wasm32")))]
#[tokio::test]
async fn zarr_sketch_preserves_near_nodata_and_samples_late_chunks() {
    let tiny = 2.0_f32.powi(-22);
    for six_chunks in [false, true] {
        let size = if six_chunks { 128 } else { 2 };
        let count = if six_chunks { 6 } else { 1 };
        let mut b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta(
                "temp",
                &[size, count * size],
                &[size, size],
                "<f4",
                &["y", "x"],
                serde_json::json!(null),
                serde_json::json!({}),
            );
        for i in 0..count {
            let vals = if six_chunks {
                vec![if i < 4 { 0.0 } else { 100.0 }; 128 * 128]
            } else {
                vec![0.0, tiny, 1.0, 2.0]
            };
            b = b.chunk(
                "temp",
                &[0, i as usize],
                vals.into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
        }
        let store = b.build_memory();
        let hierarchy = ZarrHierarchy::open(&store).await.unwrap();
        let var = cogzilla_zarr::select_variable(&hierarchy, None, Some("temp")).unwrap();
        let (lo, hi, _) = resolve_zarr_rescale_scalar(
            &AutoRescaleCache::new(),
            &store,
            &hierarchy,
            &var,
            None,
            Some("temp"),
            None,
            0.0,
            if six_chunks { 98.0 } else { 100.0 },
            None,
            &ZarrRenderSpec::default(),
            false,
            (!six_chunks).then_some(cogzilla_raster::ScalarValue::F64(0.0)),
            None,
            "test",
        )
        .await
        .unwrap();
        assert_eq!(
            (lo, hi),
            if six_chunks {
                (0.0, 100.0)
            } else {
                (tiny, 2.0)
            }
        );
    }
}

#[test]
fn tiny_distinct_f32_percentiles_are_preserved() {
    let hi = 2.0_f32.powi(-24);
    assert_eq!(
        range_from_sketch(&[0.0, hi.into()], 0.0, 100.0, (-1.0, 1.0)),
        (0.0, hi)
    );
}

#[test]
fn range_from_sketch_widens_when_f64_spread_collapses_in_f32() {
    let sorted = [16_777_216.0_f64, 16_777_217.0_f64];
    let (lo, hi) = range_from_sketch(&sorted, 2.0, 98.0, (0.0, 1.0));
    assert!(lo.is_finite() && hi.is_finite());
    assert!(hi > lo, "expected non-degenerate range, got ({lo}, {hi})");
}

#[cfg(all(feature = "zarr", not(target_arch = "wasm32")))]
#[tokio::test]
async fn zarr_speckle_sketch_matches_rendered_percentiles() {
    use crate::zarr::{ZarrRenderOpts, encode_zarr_plane_raw_f32};
    let values: Vec<f32> = (1..=25).map(|i| i as f32 / 100.0).collect();
    let store = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta(
            "sar",
            &[5, 5],
            &[5, 5],
            "<f4",
            &["y", "x"],
            serde_json::json!(null),
            serde_json::json!({}),
        )
        .chunk(
            "sar",
            &[0, 0],
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .build_memory();
    let hierarchy = ZarrHierarchy::open(&store).await.unwrap();
    let var = cogzilla_zarr::select_variable(&hierarchy, None, Some("sar")).unwrap();
    let cache = AutoRescaleCache::new();
    for (window, looks, to_db, expression) in [
        (3, 1.0, false, None),
        (3, 1.0, true, None),
        (5, 1.0, true, None),
        (5, 12.0, true, None),
        (3, 1.0, true, Some("b1 * 2")),
    ] {
        let spec = ZarrRenderSpec {
            alg: Some(ZarrAlg::Speckle(crate::SpeckleAlgorithm::Lee {
                window,
                looks,
                to_db,
            })),
            expr: expression.map(|s| ZarrRenderSpec::compile_single_band_expr(s).unwrap()),
            ..Default::default()
        };
        let raw = encode_zarr_plane_raw_f32(
            &values,
            5,
            5,
            0,
            [0., 0., 5., 5.],
            4326,
            &ZarrRenderOpts::default(),
            &spec,
        );
        let mut rendered: Vec<_> = raw
            .chunks_exact(4)
            .map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap())))
            .collect();
        rendered.sort_by(f64::total_cmp);
        let expected = range_from_sketch(&rendered, 2., 98., (0., 1000.));
        let (lo, hi, _) = resolve_zarr_rescale_scalar(
            &cache,
            &store,
            &hierarchy,
            &var,
            None,
            Some("sar"),
            None,
            2.,
            98.,
            expression,
            &spec,
            false,
            None,
            None,
            "same-source",
        )
        .await
        .unwrap();
        assert_eq!((lo, hi), expected, "{spec:?}");
    }
    assert_eq!(cache.len(), 5);
}

#[cfg(all(feature = "zarr", not(target_arch = "wasm32")))]
#[tokio::test]
async fn zarr_speckle_sketch_matches_full_plane_across_chunks() {
    for (width, height, window, byte_cap, values) in [
        (2, 2, 3, 16, vec![10.0f32, 30., 10., 30.]),
        // Only one f32 fits, so every center must fall back independently.
        (2, 2, 3, 4, vec![10., 30., 10., 30.]),
        // All 17 chunks require 68 bytes, but each three-chunk halo fits.
        (17, 1, 3, 12, (1..=17).map(|v| v as f32).collect()),
        (
            4,
            3,
            5,
            48,
            vec![1., 2., f32::NAN, 4., 5., -999., 7., 8., 9., 10., 11., 12.],
        ),
    ] {
        let mut builder = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta(
                "sar",
                &[height, width],
                &[1, 1],
                "<f4",
                &["y", "x"],
                serde_json::json!(null),
                serde_json::json!({}),
            );
        for (idx, value) in values.iter().enumerate() {
            let w = width as usize;
            builder = builder.chunk("sar", &[idx / w, idx % w], value.to_le_bytes().to_vec());
        }
        let store = builder.build_memory();
        let hierarchy = ZarrHierarchy::open(&store).await.unwrap();
        let var = cogzilla_zarr::select_variable(&hierarchy, None, Some("sar")).unwrap();
        let cache = AutoRescaleCache::new();
        let alg = crate::SpeckleAlgorithm::Lee {
            window,
            looks: 1.,
            to_db: false,
        };
        let spec = ZarrRenderSpec {
            alg: Some(ZarrAlg::Speckle(alg)),
            ..Default::default()
        };
        let nodata = Some(cogzilla_raster::ScalarValue::F64(-999.));
        resolve_zarr_rescale_with_caps(
            &cache,
            &store,
            &hierarchy,
            &var,
            None,
            Some("sar"),
            None,
            2.,
            98.,
            None,
            &spec,
            false,
            nodata,
            None,
            "chunks",
            ZarrCaps {
                max_decoded_window_bytes: byte_cap,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let key = zarr_rescale_cache_key(
            "chunks", None, "sar", None, false, nodata, None, &spec, None,
        );
        let masked: Vec<_> = values
            .into_iter()
            .map(|v| if v == -999. { f32::NAN } else { v })
            .collect();
        let mut filtered = if byte_cap == 4 {
            masked
        } else {
            cogzilla_kernel::speckle_filter_unpadded(&masked, width as usize, height as usize, alg)
        };
        // At the 16-chunk limit, column 15 contributes to its neighbors only.
        if width == 17 {
            filtered.remove(15);
        }
        let mut expected: Vec<_> = filtered
            .into_iter()
            .filter(|v| v.is_finite())
            .map(f64::from)
            .collect();
        expected.sort_by(f64::total_cmp);
        assert_eq!(*cache.get_cached(&key).unwrap(), expected);
    }
}

#[cfg(all(feature = "zarr", not(target_arch = "wasm32")))]
#[tokio::test]
async fn zarr_sketch_keeps_chunk_error_kind_3484() {
    struct ChunkTimeout(Box<dyn ZarrStore>);
    impl ZarrStore for ChunkTimeout {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> cogzilla_zarr::hierarchy::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            if key == "temp/0.0" {
                return Box::pin(async move {
                    Err(ZarrError::UpstreamTimeout {
                        key: key.into(),
                        detail: "HTTP 504".into(),
                    })
                });
            }
            self.0.get(key)
        }
    }
    let store = ChunkTimeout(Box::new(
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                "<f4",
                &["y", "x"],
                serde_json::json!(null),
                serde_json::json!({}),
            )
            .chunk("temp", &[0, 0], vec![0; 16])
            .build_memory(),
    ));
    let hierarchy = ZarrHierarchy::open(&store).await.unwrap();
    let var = cogzilla_zarr::select_variable(&hierarchy, None, Some("temp")).unwrap();
    let err = resolve_zarr_rescale_scalar(
        &AutoRescaleCache::new(),
        &store,
        &hierarchy,
        &var,
        None,
        Some("temp"),
        None,
        2.0,
        98.0,
        None,
        &ZarrRenderSpec::default(),
        false,
        None,
        None,
        "test",
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::Timeout, "{err:?}");
}
