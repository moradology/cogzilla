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
        None,
        0.0,
    );
    let k_zero = zarr_rescale_cache_key(
        "etag-1",
        Some("0"),
        "temp",
        Some(0),
        false,
        Some(0.0),
        None,
        None,
        0.0,
    );
    assert_ne!(k_none, k_zero);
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
        let (lo, hi, _) = resolve_zarr_rescale(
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
            None,
            0.0,
            false,
            (!six_chunks).then_some(0.0),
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
