use super::*;

#[test]
fn welford_matches_analytical_mean_std() {
    let vals = [2.0f32, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0, f32::NAN];
    let mask = [1u8, 1, 1, 1, 1, 1, 1, 1, 0];
    let mut ch = WelfordChannel::new("b1".into());
    let mut rng = SplitMix64::new(1);
    ch.update_slice(&vals, &mask, &mut rng);
    let rep = ch.finalize();
    assert_eq!(rep.count, 8);
    assert_eq!(rep.total_pixels, 9);
    assert!((rep.mean - 5.0).abs() < 1e-12);
    assert!((rep.std - 2.0).abs() < 1e-12);
    assert!((rep.min - 2.0).abs() < 1e-12);
    assert!((rep.max - 9.0).abs() < 1e-12);
}

#[test]
fn welford_excludes_nodata_nan_and_inf_and_handles_empty() {
    // Empty channel
    let empty = WelfordChannel::new("empty".into()).finalize();
    assert_eq!(empty.count, 0);
    assert_eq!(empty.total_pixels, 0);
    assert_eq!(empty.nodata_fraction, 1.0);
    assert_eq!(empty.mean, 0.0);
    assert_eq!(empty.std, 0.0);
    assert_eq!(empty.min, 0.0);
    assert_eq!(empty.max, 0.0);
    assert!(empty.p02.is_none() && empty.p50.is_none() && empty.p98.is_none());

    // Mixed valid, masked, NaN, +Inf, -Inf
    let vals = [
        10.0f32,
        20.0,
        30.0,
        999.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mask = [1u8, 1, 1, 0, 1, 1, 1];
    let mut ch = WelfordChannel::new("b2".into());
    let mut rng = SplitMix64::new(7);
    ch.update_slice(&vals, &mask, &mut rng);
    let rep = ch.finalize();
    assert_eq!(rep.count, 3);
    assert_eq!(rep.total_pixels, 7);
    assert!((rep.nodata_fraction - (4.0 / 7.0)).abs() < 1e-12);
    assert!((rep.mean - 20.0).abs() < 1e-12);
    let expected_std = (200.0f64 / 3.0).sqrt();
    assert!((rep.std - expected_std).abs() < 1e-12);
    assert_eq!(rep.min, 10.0);
    assert_eq!(rep.max, 30.0);
    assert!((rep.p50.unwrap() - 20.0).abs() < 1e-6);
}

#[test]
fn welford_numerical_stability_with_large_offset() {
    // Large offset where naive E[X^2] - E[X]^2 suffers catastrophic cancellation.
    let base = 10_000_000.0f32;
    let vals: Vec<f32> = [1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .map(|&d| base + d)
        .collect();
    let mask = vec![1u8; vals.len()];
    let mut ch = WelfordChannel::new("stable".into());
    let mut rng = SplitMix64::new(42);
    ch.update_slice(&vals, &mask, &mut rng);
    let rep = ch.finalize();
    assert_eq!(rep.count, 5);
    assert!((rep.mean - (f64::from(base) + 3.0)).abs() < 1e-9);
    assert!((rep.std - 2.0f64.sqrt()).abs() < 1e-9);
}

#[test]
fn welford_streaming_multi_chunk_and_reservoir_bound() {
    let n = RESERVOIR_CAP + 4_000;
    let vals: Vec<f32> = (0..n).map(|i| (i % 100) as f32).collect();
    let mask = vec![1u8; n];

    let mut single = WelfordChannel::new("s".into());
    let mut rng_s = SplitMix64::new(11);
    single.update_slice(&vals, &mask, &mut rng_s);

    let mut chunked = WelfordChannel::new("c".into());
    let mut rng_c = SplitMix64::new(11);
    for chunk in vals.chunks(1024) {
        chunked.update_slice(chunk, &vec![1u8; chunk.len()], &mut rng_c);
    }
    assert_eq!(chunked.reservoir.len(), RESERVOIR_CAP);

    let rep_s = single.finalize();
    let rep_c = chunked.finalize();
    assert_eq!(rep_s.count, n as u64);
    assert_eq!(rep_c.count, n as u64);
    assert!((rep_s.mean - rep_c.mean).abs() < 1e-10);
    assert!((rep_s.std - rep_c.std).abs() < 1e-10);
    assert_eq!(rep_s.p50, rep_c.p50);
}

#[test]
fn finalize_label_weights_inverse_and_median_frequency() {
    // Odd number of classes: counts 10, 30, 60 (total 100), freqs 0.1, 0.3, 0.6 -> median 0.3
    let mut counts = BTreeMap::new();
    counts.insert(0, 60);
    counts.insert(1, 30);
    counts.insert(2, 10);
    let rep = LabelCounts {
        pixels_in_containing_patches: counts.keys().map(|&c| (c, 100)).collect(),
        counts,
    }
    .finalize();
    assert_eq!(rep.total_pixels, 100);
    assert!((rep.inverse_frequency_weights[&0] - (100.0 / 180.0)).abs() < 1e-12);
    assert!((rep.inverse_frequency_weights[&1] - (100.0 / 90.0)).abs() < 1e-12);
    assert!((rep.inverse_frequency_weights[&2] - (100.0 / 30.0)).abs() < 1e-12);
    assert!((rep.median_frequency_weights[&0] - 0.5).abs() < 1e-12);
    assert!((rep.median_frequency_weights[&1] - 1.0).abs() < 1e-12);
    assert!((rep.median_frequency_weights[&2] - 3.0).abs() < 1e-12);

    // Even number of classes (including a zero-count class): counts 0, 20, 30, 50 (total 100)
    // sorted freqs: 0.0, 0.2, 0.3, 0.5 -> median = 0.25
    let mut even_counts = BTreeMap::new();
    even_counts.insert(0, 0);
    even_counts.insert(1, 20);
    even_counts.insert(2, 30);
    even_counts.insert(3, 50);
    let rep_even = LabelCounts {
        pixels_in_containing_patches: even_counts.keys().map(|&c| (c, 100)).collect(),
        counts: even_counts,
    }
    .finalize();
    assert_eq!(rep_even.inverse_frequency_weights[&0], 0.0);
    assert_eq!(rep_even.median_frequency_weights[&0], 0.0);
    assert!((rep_even.median_frequency_weights[&1] - (0.25 / 0.2)).abs() < 1e-12);
    assert!((rep_even.median_frequency_weights[&3] - (0.25 / 0.5)).abs() < 1e-12);
}

#[test]
fn median_frequency_uses_only_patches_containing_the_class() {
    let mut labels = LabelCounts::default();
    for patch in [[0, 0], [0, 0], [1, 1]] {
        labels.add_patch(&patch);
    }
    let report = labels.finalize();
    assert_eq!(
        report.median_frequency_weights,
        BTreeMap::from([(0, 1.0), (1, 1.0)])
    );
    assert_eq!(
        report.inverse_frequency_weights,
        BTreeMap::from([(0, 0.75), (1, 1.5)])
    );
}

#[test]
fn accumulate_patch_tracks_modalities_and_label_variants() {
    use crate::chip::EvaluatedModality;

    let patch = ManifestPatch {
        patch_id: "p0".into(),
        epsg: 32610,
        affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
        width: 2,
        height: 2,
        bbox: [-122.5, 37.7, -122.4, 37.8],
        scene_ids: vec![],
        timestamp: None,
    };
    let ep_i32 = EvaluatedPatch {
        patch: patch.clone(),
        modalities: vec![EvaluatedModality {
            name: "rgb".into(),
            channels: 2,
            width: 2,
            height: 2,
            data_f32: vec![1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0],
            valid_mask: vec![1, 1, 1, 0],
            band_names: vec!["red".into()], // second band should fall back to "b2"
            nodata: None,
        }],
        label: Some(BurnedLabels::I32 {
            data: vec![0, 1, 1, 2],
            width: 2,
            height: 2,
        }),
    };
    let ep_u32 = EvaluatedPatch {
        patch: patch.clone(),
        modalities: vec![],
        label: Some(BurnedLabels::U32 {
            data: vec![1, 2, 2, 2],
            width: 2,
            height: 2,
        }),
    };
    let ep_frac = EvaluatedPatch {
        patch,
        modalities: vec![],
        label: Some(BurnedLabels::FractionalF32 {
            data: vec![0.5; 4],
            classes: 1,
            width: 2,
            height: 2,
        }),
    };

    let mut mod_accs = BTreeMap::new();
    let mut labels = LabelCounts::default();
    let mut rng = SplitMix64::new(5);

    accumulate_patch(&ep_i32, &mut mod_accs, &mut labels, &mut rng).unwrap();
    accumulate_patch(&ep_u32, &mut mod_accs, &mut labels, &mut rng).unwrap();
    accumulate_patch(&ep_frac, &mut mod_accs, &mut labels, &mut rng).unwrap();

    let mut single = ep_i32.clone();
    let m = &mut single.modalities[0];
    (m.width, m.height, m.channels) = (1, 1, 1);
    m.data_f32 = vec![2.0];
    m.valid_mask = vec![1];
    let mut schema = BTreeMap::new();
    let mut unused = LabelCounts::default();
    accumulate_patch(&single, &mut schema, &mut unused, &mut rng).unwrap();
    let m = &mut single.modalities[0];
    m.channels = 2;
    m.data_f32 = vec![4.0, 10.0];
    m.band_names.push("nir".into());
    assert!(accumulate_patch(&single, &mut schema, &mut unused, &mut rng).is_err());
    single.modalities[0].channels = 1;
    single.modalities[0].band_names = vec!["nir".into()];
    assert!(accumulate_patch(&single, &mut schema, &mut unused, &mut rng).is_err());

    let rgb = mod_accs.remove("rgb").unwrap();
    assert_eq!(rgb.len(), 2);
    assert_eq!(rgb[0].band, "red");
    assert_eq!(rgb[1].band, "b2");
    let r0 = rgb[0].clone().finalize();
    assert_eq!(r0.count, 3);
    assert!((r0.mean - 2.0).abs() < 1e-12);
    let report = labels.finalize();
    let class_counts = report.class_counts;
    assert_eq!(report.total_pixels, 8);
    assert_eq!(class_counts[&0], 1);
    assert_eq!(class_counts[&1], 3);
    assert_eq!(class_counts[&2], 4);
}

#[tokio::test]
async fn run_stats_with_store_rejects_duplicate_and_reserved_modality_names() {
    use crate::recipe::{DatasetRecipe, ModalitySpec};
    use cogzilla_tiler::MemoryByteStore;

    let make_mod = |name: &str| -> ModalitySpec {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "uri": "mem://unused.tif"
        }))
        .unwrap()
    };

    for names in [&["dem", "dem"][..], &["dem", "DEM"], &["image", "mask"]] {
        let cfg = StatsConfig {
            recipe: DatasetRecipe {
                modalities: names.iter().map(|n| make_mod(n)).collect(),
                ..Default::default()
            },
            ..Default::default()
        };
        let err = run_stats_with_store(MemoryByteStore::new(), &[], &cfg)
            .await
            .unwrap_err();
        assert!(
            matches!(err, MlError::InvalidArgument(_)),
            "names={names:?}: expected InvalidArgument, got {err:?}"
        );
    }
}
