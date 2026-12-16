use super::*;

const N: f32 = f32::NAN;

/// `method` over `scenes`, taken in order.
fn select(
    method: Selection,
    scenes: &[Vec<u8>],
    bands: usize,
    pixels: usize,
    integer: bool,
) -> Option<Selected> {
    let mut fold = Fold::try_new(method, bands, pixels, None).expect("valid fold");
    scenes.iter().for_each(|s| fold.add_le_bytes(s, integer));
    fold.finish()
}

fn scene(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Compare allowing for NaN, which is equal to nothing.
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x.is_nan() && y.is_nan()) || x == y)
}

/// One band, four pixels, three scenes. The expected values are numpy's for
/// `numpy.ma.masked_invalid([[3, nan, 7, nan], [5, 2, nan, nan], [4, 9, 8, nan]])`.
fn three() -> Vec<Vec<u8>> {
    vec![
        scene(&[3.0, N, 7.0, N]),
        scene(&[5.0, 2.0, N, N]),
        scene(&[4.0, 9.0, 8.0, N]),
    ]
}

#[test]
fn names_are_titilers() {
    for (name, method) in [
        ("highest", Selection::Highest),
        ("lowest", Selection::Lowest),
        ("mean", Selection::Mean),
        ("median", Selection::Median),
        ("p50", Selection::Median),
        ("percentile_50", Selection::Median),
        ("p10", Selection::Percentile(10)),
        ("p20", Selection::Percentile(20)),
        ("p25", Selection::Percentile(25)),
        ("p75", Selection::Percentile(75)),
        ("p90", Selection::Percentile(90)),
        ("percentile_25", Selection::Percentile(25)),
        ("iqr", Selection::Iqr),
        ("medoid", Selection::Medoid),
        ("quality_high", Selection::QualityHigh),
        ("qualityhigh", Selection::QualityHigh),
        ("quality_low", Selection::QualityLow),
        ("qualitylow", Selection::QualityLow),
        ("stdev", Selection::Stdev),
        ("count", Selection::Count),
    ] {
        assert_eq!(Selection::parse(name), Some(method));
    }
    assert_eq!(Selection::parse("first"), Some(Selection::First));
    assert_eq!(
        Selection::parse("lastbandlow"),
        Some(Selection::LastBandLow)
    );
    assert_eq!(
        Selection::parse("lastbandhigh"),
        Some(Selection::LastBandHigh)
    );
    for name in [
        "sum",
        "Highest",
        "",
        "p0",
        "p100",
        "percentile_0",
        "percentile_100",
    ] {
        assert_eq!(Selection::parse(name), None, "{name}");
    }
}

#[test]
fn highest_and_lowest_ignore_missing_values() {
    let got = select(Selection::Highest, &three(), 1, 4, true).unwrap();
    assert!(same(&got.values, &[5.0, 9.0, 8.0, N]), "{got:?}");
    let got = select(Selection::Lowest, &three(), 1, 4, true).unwrap();
    assert!(same(&got.values, &[3.0, 2.0, 7.0, N]), "{got:?}");
}

#[test]
fn mean_and_median_are_cast_back_for_whole_numbers() {
    // Means 4, 5.5, 7.5; medians 4, 5.5, 7.5.
    let got = select(Selection::Mean, &three(), 1, 4, true).unwrap();
    assert!(same(&got.values, &[4.0, 5.0, 7.0, N]), "{got:?}");
    let got = select(Selection::Mean, &three(), 1, 4, false).unwrap();
    assert!(same(&got.values, &[4.0, 5.5, 7.5, N]), "{got:?}");
    let got = select(Selection::Median, &three(), 1, 4, true).unwrap();
    assert!(same(&got.values, &[4.0, 5.0, 7.0, N]), "{got:?}");
    let got = select(Selection::Median, &three(), 1, 4, false).unwrap();
    assert!(same(&got.values, &[4.0, 5.5, 7.5, N]), "{got:?}");
    // Toward zero, not down: the mean of -3 and -4 is -3.5 and casts to -3.
    let got = select(
        Selection::Mean,
        &[scene(&[-3.0]), scene(&[-4.0])],
        1,
        1,
        true,
    )
    .unwrap();
    assert_eq!(got.values, [-3.0]);
}

#[test]
fn stdev_is_the_population_figure_and_is_never_cast() {
    let got = select(Selection::Stdev, &three(), 1, 4, true).unwrap();
    // std([3, 5, 4]) = 0.8165, std([2, 9]) = 3.5, std([7, 8]) = 0.5.
    assert!((got.values[0] - 0.816_496_6).abs() < 1e-6, "{got:?}");
    assert_eq!(&got.values[1..3], [3.5, 0.5]);
    assert!(got.values[3].is_nan());
    // One value has no spread.
    let got = select(Selection::Stdev, &[scene(&[41.0])], 1, 1, true).unwrap();
    assert_eq!(got.values, [0.0]);
    // A small spread around a large value is kept.
    let mut fold = Fold::<f64>::try_new(Selection::Stdev, 1, 1, None).expect("valid fold");
    let base = 2.0_f64.powi(52);
    fold.add([base + 1.0].into_iter(), false);
    fold.add([base + 2.0].into_iter(), false);
    assert_eq!(fold.finish().unwrap().values, [0.5]);
}

#[test]
fn count_is_one_band_valid_everywhere() {
    let got = select(Selection::Count, &three(), 1, 4, true).unwrap();
    assert_eq!(
        got,
        Selected {
            bands: 1,
            values: vec![3.0, 2.0, 2.0, 0.0]
        }
    );
    // Of several bands, the first's counts.
    let two_bands = [scene(&[1.0, N, N, N]), scene(&[1.0, 1.0, N, 1.0])];
    let got = select(Selection::Count, &two_bands, 2, 2, true).unwrap();
    assert_eq!(
        got,
        Selected {
            bands: 1,
            values: vec![2.0, 1.0]
        }
    );
}

#[test]
fn each_band_is_decided_on_its_own() {
    // Two bands of two pixels: band one is higher in the first scene, band two in the second.
    let scenes = [scene(&[9.0, 9.0, 1.0, 1.0]), scene(&[2.0, N, 8.0, 8.0])];
    let got = select(Selection::Highest, &scenes, 2, 2, true).unwrap();
    assert_eq!(
        got,
        Selected {
            bands: 2,
            values: vec![9.0, 9.0, 8.0, 8.0]
        }
    );
}

#[test]
fn no_scenes_is_no_picture() {
    assert_eq!(select(Selection::Mean, &[], 1, 4, true), None);
    assert_eq!(select(Selection::Count, &[], 1, 4, true), None);
}

#[test]
fn first_bbox_waits_for_every_band_and_preserves_exact_values() {
    let mut fold = Fold::<Option<u64>>::try_new(Selection::First, 2, 2, None).unwrap();
    let high = Some(u64::MAX - 1);
    assert!(!fold.add_pixels(&[None, high, high, None], true));
    assert!(!fold.add_pixels(&[Some(7), Some(8), Some(9), None], true));
    assert!(fold.add_pixels(&[Some(1); 4], true));
    assert_eq!(
        fold.finish().unwrap().values,
        [Some(7), high, high, Some(1)]
    );
}

#[test]
fn first_keeps_the_first_value_and_knows_when_it_is_done() {
    let mut fold = Fold::<f32>::try_new(Selection::First, 1, 4, None).expect("valid fold");
    assert!(!fold.is_done());
    fold.add_le_bytes(&scene(&[3.0, N, 7.0, N]), true);
    assert!(!fold.is_done());
    fold.add_le_bytes(&scene(&[5.0, 2.0, N, N]), true);
    assert!(!fold.is_done());
    fold.add_le_bytes(&scene(&[4.0, 9.0, 8.0, 1.0]), true);
    assert!(fold.is_done());
    assert_eq!(
        fold.finish().unwrap(),
        Selected {
            bands: 1,
            values: vec![3.0, 2.0, 7.0, 1.0]
        }
    );
    // The other methods are never done before the scenes are.
    let mut fold = Fold::<f32>::try_new(Selection::Highest, 1, 1, None).expect("valid fold");
    fold.add_le_bytes(&scene(&[3.0]), true);
    assert!(!fold.is_done());
}

#[test]
fn last_band_finite_score_beats_nan_in_either_order() {
    let missing = [10., N];
    let valid = [30., 5.];
    for method in [Selection::LastBandLow, Selection::LastBandHigh] {
        for scenes in [[missing, valid], [valid, missing]] {
            let mut ordinary = Fold::try_new(method, 2, 1, None).unwrap().absent_as(N);
            let mut independent = Fold::try_new(method, 2, 1, None).unwrap();
            for [value, score] in scenes {
                ordinary.add([value, score].into_iter(), false);
                let scores = [(!score.is_nan()).then_some(LastBandScore::Float(f64::from(score)))];
                independent.add_last_band(
                    [value, N].into_iter(),
                    false,
                    N,
                    Some(LastBandScores {
                        values: &scores,
                        absent: LastBandScore::Float(f64::NAN),
                    }),
                );
            }
            assert_eq!(ordinary.finish().unwrap().values, [30.]);
            assert_eq!(independent.finish().unwrap().values, [30.]);
        }
    }
}

#[test]
fn last_band_scores_follow_valid_samples_per_band() {
    for (method, [first, best, middle]) in [
        (Selection::LastBandHigh, [5., 100., 50.]),
        (Selection::LastBandLow, [50., 1., 10.]),
    ] {
        let scenes = [
            scene(&[10., first]),
            scene(&[N, best]),
            scene(&[30., middle]),
        ];
        assert_eq!(select(method, &scenes, 2, 1, true).unwrap().values, [30.]);

        // Only the second band can accept the best score.
        let scenes = [
            scene(&[10., N, first]),
            scene(&[N, 20., best]),
            scene(&[30., 40., middle]),
        ];
        assert_eq!(
            select(method, &scenes, 3, 1, true).unwrap().values,
            [30., 20.]
        );
    }
}

#[test]
fn the_last_band_decides_and_is_left_out() {
    // Two bands of three pixels: values, then the band that decides.
    let scenes = [
        scene(&[10.0, 20.0, N, /* decides */ 5.0, 5.0, N]),
        scene(&[11.0, 21.0, 31.0, /* decides */ 9.0, 1.0, 4.0]),
        scene(&[N, 22.0, 32.0, /* decides */ 99.0, 3.0, 2.0]),
    ];
    let got = select(Selection::LastBandHigh, &scenes, 2, 3, true).unwrap();
    // Pixel one: 9 beats 5; 99 would beat 9, but that scene has no value there.
    assert_eq!(
        got,
        Selected {
            bands: 1,
            values: vec![11.0, 20.0, 31.0]
        }
    );
    let got = select(Selection::LastBandLow, &scenes, 2, 3, true).unwrap();
    // Pixel three: nothing kept, so the first value there; then 2 is below 4.
    assert_eq!(
        got,
        Selected {
            bands: 1,
            values: vec![10.0, 21.0, 32.0]
        }
    );
}

#[test]
fn statistics_are_worked_out_in_double_precision() {
    let scenes = [
        vec![0.1f64, f64::NAN, 3.0],
        vec![0.2, 5.0, 4.0],
        vec![0.4, 7.0, f64::NAN],
    ];
    let run = |method, integer| {
        let mut fold = Fold::<f64>::try_new(method, 1, 3, None).expect("valid fold");
        scenes
            .iter()
            .for_each(|s| fold.add(s.iter().copied(), integer));
        fold.finish().unwrap().values
    };
    assert_eq!(
        run(Selection::Mean, false),
        [(0.1 + 0.2 + 0.4) / 3.0, 6.0, 3.5]
    );
    assert_eq!(run(Selection::Median, false), [0.2, 6.0, 3.5]);
    assert_eq!(run(Selection::Median, true), [0.0, 6.0, 3.0]);
    assert_eq!(run(Selection::Highest, false), [0.4, 7.0, 4.0]);
    assert_eq!(run(Selection::Count, false), [3.0, 2.0, 2.0]);
}

#[test]
fn what_a_method_works_in_is_known_beforehand() {
    let px = 1000;
    assert_eq!(
        Fold::<f32>::working_bytes(Selection::First, 3, px),
        3 * px * 4
    );
    assert_eq!(
        Fold::<f64>::working_bytes(Selection::Highest, 3, px),
        3 * px * 8
    );
    assert_eq!(
        Fold::<f32>::working_bytes(Selection::Mean, 3, px),
        3 * px * 12
    );
    assert_eq!(
        Fold::<f32>::working_bytes(Selection::Stdev, 3, px),
        3 * px * 28
    );
    assert_eq!(Fold::<f32>::working_bytes(Selection::Count, 3, px), px * 4);
    assert_eq!(Fold::<f32>::working_bytes(Selection::Median, 3, px), 0);
}

#[test]
fn stdev_returns_nan_for_non_finite_inputs_regardless_of_scene_order() {
    for scenes in [
        vec![vec![2.0f32], vec![f32::INFINITY]],
        vec![vec![f32::INFINITY], vec![2.0f32]],
        vec![vec![f32::INFINITY]],
        vec![vec![f32::NEG_INFINITY], vec![2.0f32]],
    ] {
        let mut fold = Fold::<f32>::try_new(Selection::Stdev, 1, 1, None).expect("valid fold");
        for s in &scenes {
            fold.add(s.iter().copied(), false);
        }
        let out = fold.finish().unwrap();
        assert!(
            out.values[0].is_nan(),
            "expected NaN stdev for {scenes:?}, got {:?}",
            out.values[0]
        );
    }
}

#[test]
fn only_median_percentile_and_iqr_hold_scenes() {
    for method in [
        Selection::Median,
        Selection::Percentile(25),
        Selection::Iqr,
        Selection::Medoid,
    ] {
        assert_eq!(
            Fold::<f32>::held_bytes(method, 10, 3, 256 * 256),
            10 * 3 * 65536 * 4
        );
        assert_eq!(
            Fold::<f64>::held_bytes(method, 10, 3, 256 * 256),
            10 * 3 * 65536 * 8
        );
        assert_eq!(Fold::<f32>::working_bytes(method, 3, 1000), 0);
    }
    for method in [
        Selection::Highest,
        Selection::Lowest,
        Selection::Mean,
        Selection::Stdev,
        Selection::Count,
        Selection::QualityHigh,
        Selection::QualityLow,
    ] {
        assert_eq!(Fold::<f32>::held_bytes(method, 10_000, 3, 512 * 512), 0);
    }
    assert_eq!(
        Fold::<f32>::working_bytes(Selection::QualityHigh, 3, 1000),
        3 * 1000 * 4 + 1000 * 8
    );
    let err = Fold::<f32>::check_held_limit(
        Selection::Percentile(25),
        100,
        3,
        256 * 256,
        64 * 1024 * 1024,
        "tile_size",
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("pixel_selection=p25 exceeds memory budget (64 MiB limit)"),
        "{err}"
    );
}

#[test]
fn percentiles_and_iqr_resist_clouds_and_preserve_numpy_type7() {
    // 10 scenes at pixel 0: 2 cloud shadows (120, 140), 4 clear vegetation (1400, 1450, 1500, 1550),
    // 4 dense clouds (9200, 9400, 9600, 9800). Plus pixel 1 all-NaN, pixel 2 singleton [42.0].
    let stack = [
        120.0f32, 9600.0, 1450.0, 9400.0, 140.0, 1550.0, 9800.0, 1500.0, 9200.0, 1400.0,
    ];
    let scenes: Vec<Vec<u8>> = stack
        .iter()
        .enumerate()
        .map(|(i, &v)| scene(&[v, N, if i == 3 { 42.0 } else { N }]))
        .collect();

    // Sorted finite values at px 0: [120, 140, 1400, 1450, 1500, 1550, 9200, 9400, 9600, 9800] (n = 10)
    // idx(0.25) = 2.25 -> 1400 + 0.25*(1450 - 1400) = 1412.5
    // idx(0.50) = 4.5  -> (1500 + 1550)/2 = 1525.0
    // idx(0.75) = 6.75 -> 9200 + 0.75*(9400 - 9200) = 9350.0
    // mean = 4361.0 (heavily cloud-contaminated!), p25 rejects the 4 clouds cleanly.
    let p25 = select(Selection::Percentile(25), &scenes, 1, 3, false).unwrap();
    assert!((p25.values[0] - 1412.5).abs() < 1e-4, "{p25:?}");
    assert!(p25.values[1].is_nan());
    assert_eq!(p25.values[2], 42.0);

    let p25_int = select(Selection::Percentile(25), &scenes, 1, 3, true).unwrap();
    assert_eq!(p25_int.values[0], 1412.0);

    let p50 = select(Selection::Percentile(50), &scenes, 1, 3, false).unwrap();
    let med = select(Selection::Median, &scenes, 1, 3, false).unwrap();
    assert!(same(&p50.values, &med.values));
    assert!((med.values[0] - 1525.0).abs() < 1e-4);

    let iqr = select(Selection::Iqr, &scenes, 1, 3, true).unwrap();
    // IQR is never truncated on integer inputs and equals 0.0 when k=1 valid observation.
    assert!((iqr.values[0] - (9350.0 - 1412.5)).abs() < 1e-3, "{iqr:?}");
    assert!(iqr.values[1].is_nan());
    assert_eq!(iqr.values[2], 0.0);
}

#[test]
fn iqr_on_integers_stays_float_and_ignores_non_finite() {
    let scenes = [
        scene(&[1.0]),
        scene(&[2.0]),
        scene(&[f32::INFINITY]),
        scene(&[3.0]),
        scene(&[f32::NEG_INFINITY]),
        scene(&[4.0]),
    ];
    // Finite sorted [1, 2, 3, 4]: Q3=3.25, Q1=1.75 => IQR=1.5 (not integer truncated to 1.0).
    let got = select(Selection::Iqr, &scenes, 1, 1, true).unwrap();
    assert!((got.values[0] - 1.5).abs() < 1e-6, "{got:?}");

    // GPU eligibility: integers block Median/Percentile (truncation), allow Iqr (always float).
    let mut fold_med = Fold::<f32>::try_new(Selection::Median, 1, 1, None).expect("valid fold");
    let mut fold_iqr = Fold::<f32>::try_new(Selection::Iqr, 1, 1, None).expect("valid fold");
    for s in [&scene(&[1.0]), &scene(&[2.0]), &scene(&[3.0])] {
        fold_med.add_le_bytes(s, true);
        fold_iqr.add_le_bytes(s, true);
    }
    assert!(fold_med.held_scenes_for_gpu().is_none());
    assert!(fold_iqr.held_scenes_for_gpu().is_some());
}

#[test]
fn big_stack_percentiles_and_iqr_match_full_sort() {
    // Exercises both <= 64 and > 64 O(n) select_nth paths across varying lengths and ties.
    for n in [2usize, 3, 4, 17, 64, 65, 83, 120] {
        let mut fold_p10 =
            Fold::<f64>::try_new(Selection::Percentile(10), 1, 1, None).expect("valid fold");
        let mut fold_p90 =
            Fold::<f64>::try_new(Selection::Percentile(90), 1, 1, None).expect("valid fold");
        let mut fold_iqr = Fold::<f64>::try_new(Selection::Iqr, 1, 1, None).expect("valid fold");
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            // Deterministic non-monotone sequence with duplicates.
            let v = (((i * 37 + 13) % 29) as f64) * 1.25 - 7.0;
            raw.push(v);
            fold_p10.add([v].into_iter(), false);
            fold_p90.add([v].into_iter(), false);
            fold_iqr.add([v].into_iter(), false);
        }
        raw.sort_by(f64::total_cmp);
        let ref_q = |q: f64| -> f64 {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            raw[lo] + (raw[hi] - raw[lo]) * (pos - lo as f64)
        };
        let got_p10 = fold_p10.finish().unwrap().values[0];
        let got_p90 = fold_p90.finish().unwrap().values[0];
        let got_iqr = fold_iqr.finish().unwrap().values[0];
        assert!(
            (got_p10 - ref_q(0.10)).abs() < 1e-12,
            "n={n}: {got_p10} vs {}",
            ref_q(0.10)
        );
        assert!(
            (got_p90 - ref_q(0.90)).abs() < 1e-12,
            "n={n}: {got_p90} vs {}",
            ref_q(0.90)
        );
        assert!(
            (got_iqr - (ref_q(0.75) - ref_q(0.25))).abs() < 1e-12,
            "n={n}: {got_iqr} vs {}",
            ref_q(0.75) - ref_q(0.25)
        );
    }
}

#[test]
fn medoid_preserves_scene_tuples_excludes_partial_nodata_and_breaks_ties_earliest() {
    // 3 bands, 3 pixels, 6 scenes:
    // Pixel 0 valid scenes (5 complete tuples; s5 has partial nodata on B3 -> excluded):
    //   s0: (50, 900, 10)   [green outlier]
    //   s1: (10, 150, 900)  [blue outlier]
    //   s2: (52, 152, 15)   [authentic clear tuple -> medoid winner!]
    //   s3: (900, 910, 920) [bright cloud]
    //   s4: (15, 20, 12)    [dark shadow]
    //   s5: (50, 152, NaN)  [partial-band nodata -> excluded!]
    // Marginal median across s0..s4 is chimera (50, 152, 15) -> nearest real tuple is s2 (52, 152, 15).
    // Pixel 1: distance tie between s0 (10,20,30) and s1 (20,10,40) -> earliest s0 wins.
    // Pixel 2: only partial-band scenes -> NaN across all 3 bands.
    let scenes = [
        scene(&[50.0, 10.0, 1.0, 900.0, 20.0, 2.0, 10.0, 30.0, N]),
        scene(&[10.0, 20.0, N, 150.0, 10.0, 5.0, 900.0, 40.0, 6.0]),
        scene(&[52.0, N, 7.0, 152.0, N, 8.0, 15.0, N, N]),
        scene(&[900.0, N, N, 910.0, N, N, 920.0, N, N]),
        scene(&[15.0, N, N, 20.0, N, N, 12.0, N, N]),
        scene(&[50.0, N, N, 152.0, N, N, N, N, N]),
    ];
    // Note `integer = true` must NOT truncate or disturb medoid selection.
    let got = select(Selection::Medoid, &scenes, 3, 3, true).unwrap();
    assert_eq!(got.bands, 3);
    // Pixel 0 -> exact tuple from s2 (52, 152, 15)
    assert_eq!(
        [got.values[0], got.values[3], got.values[6]],
        [52.0, 152.0, 15.0]
    );
    // Pixel 1 -> exact tie broken toward earliest scene s0 (10, 20, 30)
    assert_eq!(
        [got.values[1], got.values[4], got.values[7]],
        [10.0, 20.0, 30.0]
    );
    // Pixel 2 -> partial nodata -> all NaN
    assert!(got.values[2].is_nan() && got.values[5].is_nan() && got.values[8].is_nan());
}

#[cfg(feature = "expr-vm")]
#[test]
fn quality_high_and_low_stream_in_o1_and_validate_expr() {
    // 2 bands [Red, NIR], 2 pixels, 3 scenes:
    // Pixel 0:
    //   s0: (Red=100, NIR=110) -> NDVI = 10/210 = 0.0476
    //   s1: (Red=50,  NIR=250) -> NDVI = 200/300 = 0.6667 (highest NDVI)
    //   s2: (Red=900, NIR=900) -> NDVI = 0.0 (bright cloud, lowest NDVI)
    // Pixel 1:
    //   s0: (Red=NaN, NIR=200) -> quality score NaN
    //   s1: (Red=40,  NIR=80)  -> NDVI = 40/120 = 0.3333
    //   s2: (Red=40,  NIR=80)  -> tie -> s1 wins!
    let scenes = [
        scene(&[100.0, N, 110.0, 200.0]),
        scene(&[50.0, 40.0, 250.0, 80.0]),
        scene(&[900.0, 40.0, 900.0, 80.0]),
    ];
    let mut fold =
        Fold::<f32>::try_new(Selection::QualityHigh, 2, 2, Some("(b2-b1)/(b2+b1)")).unwrap();
    for s in &scenes {
        fold.add_le_bytes(s, true);
    }
    let got_high = fold.finish().unwrap();
    assert_eq!([got_high.values[0], got_high.values[2]], [50.0, 250.0]);
    assert_eq!([got_high.values[1], got_high.values[3]], [40.0, 80.0]);

    // quality_low picks scene with min b1=50!
    let mut qlow = Fold::<f32>::try_new(Selection::QualityLow, 2, 2, Some("b1")).unwrap();
    for s in &scenes {
        qlow.add_le_bytes(s, true);
    }
    let got_low = qlow.finish().unwrap();
    assert_eq!([got_low.values[0], got_low.values[2]], [50.0, 250.0]);

    // Validation guards: missing quality_expr, mismatched selection, out-of-range band, multi-part expr.
    assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, None).is_err());
    assert!(Fold::<f32>::try_new(Selection::Mean, 2, 1, Some("b1")).is_err());
    assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, Some("b3")).is_err());
    assert!(Fold::<f32>::try_new(Selection::QualityHigh, 2, 1, Some("b1;b2")).is_err());

    // f64 precision in quality_expr distinguishes scores that would collide in f32.
    let mut fold_f64 = Fold::<f64>::try_new(Selection::QualityHigh, 2, 1, Some("b1")).unwrap();
    let base = 1_000_000_000.0_f64;
    let slightly_higher = base + 1e-3;
    fold_f64.add([base, 1.0].into_iter(), false);
    fold_f64.add([slightly_higher, 2.0].into_iter(), false);
    fold_f64.add([f64::NAN, 3.0].into_iter(), false);
    let got_f64 = fold_f64.finish().unwrap();
    assert_eq!(got_f64.values, vec![slightly_higher, 2.0]);
}

#[test]
fn fold_set_non_integer_prevents_order_dependent_truncation() {
    // Scene 0 is integer (1.0), scene 1 is float (2.5); mean must be 1.75 in both orders.
    let mut int_first = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
    int_first.add([1.0f32].into_iter(), true);
    int_first.add([2.5f32].into_iter(), false);
    let got_int_first = int_first.finish().unwrap();

    let mut float_first = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
    float_first.add([2.5f32].into_iter(), false);
    float_first.add([1.0f32].into_iter(), true);
    let got_float_first = float_first.finish().unwrap();

    assert_eq!(got_int_first.values, vec![1.75]);
    assert_eq!(got_int_first.values, got_float_first.values);
}

#[cfg(feature = "expr-vm")]
#[test]
fn quality_raw_score_skips_all_nan_output_pixels() {
    // Case 1: expression=(b1-b2)/(b1+b2), quality_expr=b1, quality_low.
    // Scene 1: raw (0, 0) -> output NaN, raw score 0 (would beat 3 if not skipped).
    // Scene 2: raw (3, 1) -> output 0.5, raw score 3 -> must win!
    let mut fold_planes =
        Fold::<f32>::try_new_with_score_bands(Selection::QualityLow, 1, 2, 1, Some("b1")).unwrap();
    fold_planes.add_with_score_planes([f32::NAN].into_iter(), &[0.0, 0.0], false);
    fold_planes.add_with_score_planes([0.5].into_iter(), &[3.0, 1.0], false);
    let got_planes = fold_planes.finish().unwrap();
    assert!(
        (got_planes.values[0] - 0.5).abs() < 1e-6,
        "got {:?}",
        got_planes.values
    );

    let mut fold_slices =
        Fold::<f32>::try_new_with_score_bands(Selection::QualityLow, 1, 2, 1, Some("b1")).unwrap();
    fold_slices.add_with_score_slices([f32::NAN].into_iter(), &[&[0.0f32][..], &[0.0][..]], false);
    fold_slices.add_with_score_slices([0.5].into_iter(), &[&[3.0f32][..], &[1.0][..]], false);
    let got_slices = fold_slices.finish().unwrap();
    assert!(
        (got_slices.values[0] - 0.5).abs() < 1e-6,
        "got {:?}",
        got_slices.values
    );

    // Case 2: expression=b1, quality_expr=b2, quality_high where b1 is nodata (NaN).
    // Scene 1: raw (NaN, 90) -> output NaN, raw score 90 (would beat 10 if not skipped).
    // Scene 2: raw (80, 10)  -> output 80, raw score 10 -> must win!
    let mut fold_nodata_planes =
        Fold::<f32>::try_new_with_score_bands(Selection::QualityHigh, 1, 2, 1, Some("b2")).unwrap();
    fold_nodata_planes.add_with_score_planes([f32::NAN].into_iter(), &[f32::NAN, 90.0], false);
    fold_nodata_planes.add_with_score_planes([80.0].into_iter(), &[80.0, 10.0], false);
    let got_nd_planes = fold_nodata_planes.finish().unwrap();
    assert!(
        (got_nd_planes.values[0] - 80.0).abs() < 1e-6,
        "got {:?}",
        got_nd_planes.values
    );

    let mut fold_nodata_slices =
        Fold::<f32>::try_new_with_score_bands(Selection::QualityHigh, 1, 2, 1, Some("b2")).unwrap();
    fold_nodata_slices.add_with_score_slices(
        [f32::NAN].into_iter(),
        &[&[f32::NAN][..], &[90.0f32][..]],
        false,
    );
    fold_nodata_slices.add_with_score_slices(
        [80.0].into_iter(),
        &[&[80.0f32][..], &[10.0][..]],
        false,
    );
    let got_nd_slices = fold_nodata_slices.finish().unwrap();
    assert!(
        (got_nd_slices.values[0] - 80.0).abs() < 1e-6,
        "got {:?}",
        got_nd_slices.values
    );
}

#[test]
fn quantile_linear_does_not_overflow_extreme_midpoints() {
    let l = 2.0f64.powi(1023);
    assert_eq!(quantile_linear(&mut [l, l], 0.5), l);
    assert_eq!(quantile_linear(&mut [-l, l], 0.5), 0.0);
    assert_eq!(quantile_linear(&mut [-l, l], 0.25), -0.5 * l);
    assert_eq!(quantile_linear(&mut [-l, l], 0.75), 0.5 * l);
}

#[test]
fn last_band_scores_compare_signed_unsigned_and_float_without_rounding() {
    use super::LastBandScore::{Float, Signed, Unsigned};
    use std::cmp::Ordering::{Equal, Greater, Less};

    let score = 1_u64 << 53;
    assert_eq!(
        Unsigned(score + 1).compare(Float(score as f64)),
        Some(Greater)
    );
    assert_eq!(Float(score as f64).compare(Unsigned(score + 1)), Some(Less));
    assert_eq!(Signed(-2).compare(Float(-1.5)), Some(Less));
    assert_eq!(Signed(-1).compare(Float(-1.5)), Some(Greater));
    assert_eq!(Signed(-1).compare(Unsigned(0)), Some(Less));
    assert_eq!(Signed(0).compare(Float(-0.0)), Some(Equal));
}

#[test]
fn add_f32_slice_matches_generic_add_across_selections_and_nan_signed_zero() {
    // Non-multiple-of-4 total length (3 * 19 = 57) exercises 4-wide SIMD lanes + scalar tail,
    // NaN handling, signed zero (+0.0 vs -0.0), and +/-INFINITY.
    let bands = 3usize;
    let pixels = 19usize;
    let len = bands * pixels;
    let scenes: Vec<Vec<f32>> = (0..5)
        .map(|s| {
            (0..len)
                .map(|i| match (s + i * 3) % 11 {
                    0 => f32::NAN,
                    1 => 0.0,
                    2 => -0.0,
                    3 => f32::INFINITY,
                    4 => f32::NEG_INFINITY,
                    k => (k as f32 - 5.5) * (s as f32 + 1.25) + (i as f32) * 0.125,
                })
                .collect()
        })
        .collect();

    let methods: &[(_, Option<&str>)] = &[
        (Selection::First, None),
        (Selection::Lowest, None),
        (Selection::Highest, None),
        (Selection::Mean, None),
        (Selection::Median, None),
        (Selection::Stdev, None),
        (Selection::Count, None),
        (Selection::LastBandLow, None),
        (Selection::LastBandHigh, None),
        (Selection::Percentile(25), None),
        (Selection::Iqr, None),
        (Selection::Medoid, None),
        #[cfg(feature = "expr-vm")]
        (Selection::QualityHigh, Some("b1 - b2 + 0.5 * b3")),
        #[cfg(feature = "expr-vm")]
        (Selection::QualityLow, Some("b2 * 2.0 - b1")),
    ];

    for integer in [false, true] {
        for &(sel, qexpr) in methods {
            let mut f_slice = Fold::<f32>::try_new(sel, bands, pixels, qexpr).unwrap();
            let mut f_iter = Fold::<f32>::try_new(sel, bands, pixels, qexpr).unwrap();
            for sc in &scenes {
                f_slice.add_f32_slice(sc, integer);
                f_iter.add(sc.iter().copied(), integer);
            }
            let got = f_slice.finish().unwrap();
            let want = f_iter.finish().unwrap();
            assert_eq!(
                got.bands, want.bands,
                "bands mismatch for {sel} integer={integer}"
            );
            assert_eq!(
                got.values.len(),
                want.values.len(),
                "len mismatch for {sel} integer={integer}"
            );
            let exact_bits = matches!(
                sel,
                Selection::First | Selection::Lowest | Selection::Highest
            );
            for (idx, (&g, &w)) in got.values.iter().zip(want.values.iter()).enumerate() {
                if w.is_nan() {
                    assert!(
                        g.is_nan(),
                        "{sel}[{idx}] integer={integer}: expected NaN, got {g}"
                    );
                } else if exact_bits {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{sel}[{idx}] integer={integer}: bit mismatch got {g} ({:#010x}), want {w} ({:#010x})",
                        g.to_bits(),
                        w.to_bits()
                    );
                } else {
                    assert!(
                        (g - w).abs() <= 1e-6 || (g == w),
                        "{sel}[{idx}] integer={integer}: got {g} ({:#010x}), want {w} ({:#010x})",
                        g.to_bits(),
                        w.to_bits()
                    );
                }
            }
        }
    }

    // Explicit signed-zero (`-0.0` vs `+0.0`) tie-breaking parity across SIMD lanes & tail pixels.
    let zero_scene_a = [
        -0.0f32,
        0.0,
        f32::NAN,
        f32::NAN,
        -0.0,
        0.0,
        -0.0,
        0.0,
        f32::NAN,
        -0.0,
    ];
    let zero_scene_b = [0.0f32, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 0.0];
    for sel in [Selection::First, Selection::Lowest, Selection::Highest] {
        let mut f_slice = Fold::<f32>::try_new(sel, 1, zero_scene_a.len(), None).unwrap();
        let mut f_iter = Fold::<f32>::try_new(sel, 1, zero_scene_a.len(), None).unwrap();
        for sc in [&zero_scene_a[..], &zero_scene_b[..]] {
            f_slice.add_f32_slice(sc, false);
            f_iter.add(sc.iter().copied(), false);
        }
        let got = f_slice.finish().unwrap().values;
        let want = f_iter.finish().unwrap().values;
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "signed-zero tie parity failed for {sel}[{idx}]: got {:#010x}, want {:#010x}",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
}

#[test]
fn median_aliases_and_iqr_share_finite_percentile_population() {
    fn check<T: Sample>(values: &[f64], expected: [f64; 4]) {
        let select = |method| {
            let mut fold = Fold::<T>::try_new(method, 1, 1, None).unwrap();
            for &v in values {
                fold.add(std::iter::once(T::from_f64(v)), false);
            }
            fold.finish().unwrap().values[0].to_f64()
        };
        let [p49, p50, p51, iqr] =
            ["p49", "p50", "p51", "iqr"].map(|s| select(Selection::parse(s).unwrap()));
        assert!(p49 <= p50 && p50 <= p51);
        assert_eq!(
            [p49, p50, p51, iqr],
            expected.map(|v| T::from_f64(v).to_f64())
        );
        for alias in ["median", "percentile_50"] {
            assert_eq!(select(Selection::parse(alias).unwrap()), p50);
        }
        assert_eq!(select(Selection::Percentile(50)), p50);
    }
    let inf = f64::INFINITY;
    for (values, expected) in [
        (&[1., inf, inf][..], [1., 1., 1., 0.]),
        (&[-inf, 1., 2., inf][..], [1.49, 1.5, 1.51, 0.5]),
    ] {
        check::<f32>(values, expected);
        check::<f64>(values, expected);
    }
}

fn percentile<T: Sample>(p: u8, samples: &[T], integer: bool) -> T {
    let mut fold = Fold::try_new(Selection::Percentile(p), 1, 1, None).unwrap();
    for &sample in samples {
        fold.add(std::iter::once(sample), integer);
    }
    fold.finish().unwrap().values[0]
}

#[test]
fn integer_percentiles_match_numpy_linear() {
    let cases = [
        (70, &[0., 90.][..], 63.),
        (30, &[1., 171., 204., 217.], 154.),
        (82, &[1., 151.], 124.),
        (83, &[1., 8., 208.], 140.),
        // NumPy rounds just below the mathematical integers 29 and 115.
        (29, &[0., 100.], 28.),
        (30, &[25., 125., 184., 206.], 114.),
    ];
    for (p, values, expected) in cases {
        assert_eq!(percentile(p, values, true), expected);
        let samples: Vec<_> = values.iter().map(|&v| v as f32).collect();
        assert_eq!(percentile(p, &samples, true), expected as f32);
    }
}

#[test]
fn integer_percentile_truncates_only_the_final_value() {
    assert_eq!(percentile(30, &[-90., 0.], true), -63.);
    assert_eq!(percentile(25, &[-90., 0.], true), -67.);
    assert_eq!(percentile(25, &[0., 90.], true), 22.);
    assert_eq!(percentile(25, &[Some(-90_i64), Some(0)], true), Some(-67));
    assert_eq!(percentile(75, &[-90., 1.], true), -21.);
}

#[test]
fn float_percentiles_keep_fractional_values() {
    assert_eq!(percentile(70, &[0_f64, 90.], false), 63.);
    assert_eq!(percentile(25, &[-90_f32, 0.], false), -67.5);
    assert_eq!(percentile(25, &[-90_f64, 0.], false), -67.5);
}
