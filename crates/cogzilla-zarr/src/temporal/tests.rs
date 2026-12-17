use super::*;
use crate::sel::CfCalendar;

fn reduce_pixel(op: TemporalOp, samples: &[(f64, f64)]) -> f64 {
    let mut acc = TileTemporalAccumulator::new(op, 1, 1, 1, 1);
    for (i, &(t, y)) in samples.iter().enumerate() {
        acc.update_pixel(0, y, t, i + 1 == samples.len());
    }
    let BandData::F64(vals) = acc.finalize().unwrap().data else {
        unreachable!()
    };
    vals[0]
}

#[test]
fn large_offset_keeps_centered_moments_and_last_anomaly() {
    for (op, expected) in [
        (TemporalOp::TrendSlope, 2.),
        (TemporalOp::Std, 1.),
        (TemporalOp::Anomaly, 1.),
        (TemporalOp::Zscore, 1.),
    ] {
        assert_eq!(
            reduce_pixel(op, &[(0., f64::NAN), (0., 1e16), (1., 1e16 + 2.)]),
            expected
        );
    }
}

#[test]
fn constant_harmonic_has_exact_zero_amplitude_and_phase() {
    let samples = [0., 90., 180., 270.].map(|day| (day / CfCalendar::Days360.days_per_year(), 10.));
    for op in [TemporalOp::HarmonicAmp, TemporalOp::HarmonicPhase] {
        assert_eq!(reduce_pixel(op, &samples), 0.);
    }
}

#[test]
fn theil_sen_preserves_microsecond_pairs_and_large_even_medians() {
    let cf = CfTimeUnits {
        step_seconds: 1.,
        ref_days: 0,
        ref_sec_of_day: 0,
        ref_fraction: 0.,
        calendar: CfCalendar::NoLeap,
    };
    for (unit, expected) in [
        (TrendUnit::Day, 86_400_000_000.),
        (TrendUnit::Year, 31_536_000_000_000.),
    ] {
        let slices = normalize_temporal_slices(&[(0, 0.), (1, 1e-6)], unit, Some(&cf)).unwrap();
        let slope = reduce_pixel(
            TemporalOp::TheilSen,
            &[(slices[0].t_val, 0.), (slices[1].t_val, 1.)],
        );
        assert!((slope / expected - 1.).abs() < 1e-15);
    }
    let samples = [0., 1., 2., 3.].map(|i| (i / 8., i * 2f64.powi(1020)));
    assert_eq!(
        reduce_pixel(TemporalOp::TheilSen, &samples),
        2f64.powi(1023)
    );
}

#[test]
fn welford_recovers_exact_slope_and_anomaly_with_gaps_and_descending_time() {
    // Ascending vs descending order must give identical slope and use chronological max as `last`.
    let years = 3;
    let n_steps = years * 12;
    let cf = CfTimeUnits {
        step_seconds: 86400.0,
        ref_days: 0,
        ref_sec_of_day: 0,
        ref_fraction: 0.0,
        calendar: CfCalendar::Days360,
    };
    // Exact 30-day months on 360_day calendar -> t = 0, 30, 60, ..., slope = +0.25/yr!
    let mut raw_asc = Vec::new();
    for m in 0..n_steps {
        raw_asc.push((m, (m as f64) * 30.0));
    }
    let mut raw_desc = raw_asc.clone();
    raw_desc.reverse();
    // Flip slice indices in raw_desc so slice_idx=0 corresponds to newest date
    let desc_slices: Vec<(usize, f64)> = raw_desc
        .iter()
        .enumerate()
        .map(|(idx, &(_, t))| (idx, t))
        .collect();

    let norm_asc = normalize_temporal_slices(&raw_asc, TrendUnit::Year, Some(&cf)).unwrap();
    let norm_desc = normalize_temporal_slices(&desc_slices, TrendUnit::Year, Some(&cf)).unwrap();

    // Pixel 0: pure linear trend 10 + 0.25 * t_yr
    // Pixel 1: trend + orthogonal winter gaps (missing m % 12 == 0 or 1 or 11)
    // Pixel 2: zero variance [5.0; 36] -> zscore NaN, slope 0.0, std 0.0, anomaly 0.0
    // Pixel 3: single valid point -> trend_slope NaN, zscore NaN
    // Pixel 4: last step is NaN -> anomaly/zscore NaN, slope finite
    let run = |op, norm: &[TemporalSlice], flip: bool| -> Vec<f64> {
        let mut acc = TileWelford::new(op, 5, 1, 5, 1);
        for s in norm {
            let m = if flip {
                n_steps - 1 - s.slice_idx
            } else {
                s.slice_idx
            };
            let t_yr = (m as f64) / 12.0;
            let y0 = 10.0 + 0.25 * t_yr;
            let y1 = if matches!(m % 12, 0 | 1 | 11) {
                f64::NAN
            } else {
                20.0 + 0.25 * t_yr
            };
            let y2 = 5.0;
            let y3 = if m == 7 { 42.0 } else { f64::NAN };
            let y4 = if m == n_steps - 1 {
                f64::NAN
            } else {
                1.0 + 0.5 * t_yr
            };
            for (px, y) in [y0, y1, y2, y3, y4].into_iter().enumerate() {
                acc.update_pixel(px, y, s.t_val, s.is_last);
            }
        }
        let band = acc.finalize().unwrap();
        let BandData::F64(vals) = band.data else {
            unreachable!()
        };
        vals.to_vec()
    };

    let s_asc = run(TemporalOp::TrendSlope, &norm_asc, false);
    let s_desc = run(TemporalOp::TrendSlope, &norm_desc, true);
    for (px, exp) in [(0, 0.25), (1, 0.25), (2, 0.0), (4, 0.5)] {
        assert!(
            (s_asc[px] - exp).abs() < 1e-12,
            "asc px {px}: {}",
            s_asc[px]
        );
        assert!(
            (s_desc[px] - exp).abs() < 1e-12,
            "desc px {px}: {}",
            s_desc[px]
        );
    }
    assert!(s_asc[3].is_nan() && s_desc[3].is_nan());

    let z_asc = run(TemporalOp::Zscore, &norm_asc, false);
    let z_desc = run(TemporalOp::Zscore, &norm_desc, true);
    // On pure linear sequence of 36 evenly spaced points, last point zscore is sqrt(3)*((n-1)/(n+1))... exact match!
    assert!((z_asc[0] - z_desc[0]).abs() < 1e-12 && z_asc[0] > 1.5);
    assert!(z_asc[2].is_nan() && z_asc[3].is_nan() && z_asc[4].is_nan());
    assert!(z_desc[2].is_nan() && z_desc[3].is_nan() && z_desc[4].is_nan());

    let anom_asc = run(TemporalOp::Anomaly, &norm_asc, false);
    let anom_desc = run(TemporalOp::Anomaly, &norm_desc, true);
    assert!((anom_asc[0] - anom_desc[0]).abs() < 1e-12);
    assert_eq!(anom_asc[2], 0.0);
    assert!(anom_asc[4].is_nan() && anom_desc[4].is_nan());
}

#[test]
fn harmonic_regression_recovers_amp_phase_and_anomaly_across_calendars() {
    for (cal, days_per_yr) in [
        (CfCalendar::Days360, 360.0),
        (CfCalendar::NoLeap, 365.0),
        (CfCalendar::ProlepticGregorian, 365.2425),
    ] {
        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            ref_fraction: 0.0,
            calendar: cal,
        };
        let n_steps = 36usize;
        let dt_days = days_per_yr / 12.0;
        let raw_slices: Vec<(usize, f64)> =
            (0..n_steps).map(|m| (m, (m as f64) * dt_days)).collect();

        for unit in [TrendUnit::Year, TrendUnit::Day] {
            let slices = normalize_temporal_slices(&raw_slices, unit, Some(&cf)).unwrap();
            let omega = harmonic_angular_freq(unit, Some(&cf)).unwrap();
            let params = TemporalParams {
                harmonic_omega: Some(omega),
                ..TemporalParams::default()
            };

            // Pixel 0: pure 15 + 4.5 * cos(wt - 1.1) (positive phi in [0, pi])
            // Pixel 1: 15 + 3.2 * cos(wt - (-2.3)) with winter NaN gaps (m % 12 in {0, 1, 11})
            // Pixel 2: 15 + 4.0 * cos(wt - 0.7) with last-step shock delta=5.0 (compared against exact 2-pass OLS)
            // Pixel 3: constant phase (only m % 12 == 0 valid) -> collinear |det| < 1e-12 -> NaN
            // Pixel 4: semi-annual only (m % 6 == 0) -> sin == 0 -> collinear -> NaN
            // Pixel 5: last step is NaN -> deseasonalized_anomaly NaN, amp/phase still valid!
            let run_op = |op| -> Vec<f64> {
                let mut acc = TileTemporalAccumulator::new_with_params(op, &params, 6, 1, 6, 1);
                for s in &slices {
                    let m = s.slice_idx;
                    let wt = omega * s.t_val;
                    let y0 = 15.0 + 4.5 * (wt - 1.1).cos();
                    let y1 = if matches!(m % 12, 1..=3) {
                        f64::NAN
                    } else {
                        15.0 + 3.2 * (wt - (-2.3)).cos()
                    };
                    let y2 = 15.0 + 4.0 * (wt - 0.7).cos() + if s.is_last { 5.0 } else { 0.0 };
                    let y3 = if m % 12 == 0 { 10.0 } else { f64::NAN };
                    let y4 = if m % 6 == 0 {
                        10.0 + (wt).cos()
                    } else {
                        f64::NAN
                    };
                    let y5 = if s.is_last {
                        f64::NAN
                    } else {
                        15.0 + 2.5 * (wt - 0.4).cos()
                    };
                    for (px, y) in [y0, y1, y2, y3, y4, y5].into_iter().enumerate() {
                        acc.update_pixel(px, y, s.t_val, s.is_last);
                    }
                }
                let band = acc.finalize().unwrap();
                let BandData::F64(vals) = band.data else {
                    unreachable!()
                };
                vals.to_vec()
            };

            let amp = run_op(TemporalOp::HarmonicAmp);
            let phase = run_op(TemporalOp::HarmonicPhase);
            let anom = run_op(TemporalOp::DeseasonalizedAnomaly);

            assert!(
                (amp[0] - 4.5).abs() < 1e-11,
                "{cal:?} {unit:?} amp[0]={}",
                amp[0]
            );
            assert!(
                (phase[0] - 1.1).abs() < 1e-11,
                "{cal:?} {unit:?} phase[0]={}",
                phase[0]
            );
            assert!(
                anom[0].abs() < 1e-11,
                "{cal:?} {unit:?} anom[0]={}",
                anom[0]
            );

            assert!(
                (amp[1] - 3.2).abs() < 1e-11,
                "{cal:?} {unit:?} amp[1]={}",
                amp[1]
            );
            assert!(
                (phase[1] - (-2.3)).abs() < 1e-11,
                "{cal:?} {unit:?} phase[1]={}",
                phase[1]
            );
            assert!(
                anom[1].abs() < 1e-11,
                "{cal:?} {unit:?} anom[1]={}",
                anom[1]
            );

            // Pixel 2: compare deseasonalized_anomaly against two-pass reference solve of exact model
            let mut pts2 = Vec::new();
            for s in &slices {
                let wt = omega * s.t_val;
                let y2 = 15.0 + 4.0 * (wt - 0.7).cos() + if s.is_last { 5.0 } else { 0.0 };
                pts2.push((s.t_val, y2, s.is_last));
            }
            let mut sc = 0.0;
            let mut ss = 0.0;
            let mut scc = 0.0;
            let mut scs = 0.0;
            let mut sss = 0.0;
            let mut sy = 0.0;
            let mut scy = 0.0;
            let mut ssy = 0.0;
            for &(t, y, _) in &pts2 {
                let (s, c) = (omega * t).sin_cos();
                sc += c;
                ss += s;
                scc += c * c;
                scs += c * s;
                sss += s * s;
                sy += y;
                scy += c * y;
                ssy += s * y;
            }
            let [c0, c1, s1] = solve_harmonic_3x3(HarmonicNormalSums {
                n: pts2.len() as u32,
                sum_c: sc,
                sum_s: ss,
                sum_cc: scc,
                sum_cs: scs,
                sum_ss: sss,
                sum_y: sy,
                sum_cy: scy,
                sum_sy: ssy,
            })
            .unwrap();
            let (lt, ly, _) = pts2.iter().copied().find(|p| p.2).unwrap();
            let expected_anom2 = ly - (c0 + c1 * (omega * lt).cos() + s1 * (omega * lt).sin());
            assert!(
                (anom[2] - expected_anom2).abs() < 1e-12 && anom[2] > 4.0,
                "anom[2]={} vs {}",
                anom[2],
                expected_anom2
            );

            // Collinear pixels return NaN
            assert!(amp[3].is_nan() && phase[3].is_nan() && anom[3].is_nan());
            assert!(amp[4].is_nan() && phase[4].is_nan() && anom[4].is_nan());
            // Pixel 5: last_y is NaN -> deseasonalized_anomaly NaN, amp/phase finite
            assert!((amp[5] - 2.5).abs() < 1e-11);
            assert!((phase[5] - 0.4).abs() < 1e-11);
            assert!(anom[5].is_nan());
        }
    }

    // Sub-seasonal 3 6-hourly steps (collinear |det| < 1e-12) and missing CF time refusal
    assert!(harmonic_angular_freq(TrendUnit::Year, None).is_err());
    let cf = CfTimeUnits {
        step_seconds: 86400.0,
        ref_days: 0,
        ref_sec_of_day: 0,
        ref_fraction: 0.0,
        calendar: CfCalendar::NoLeap,
    };
    assert!(harmonic_angular_freq(TrendUnit::Step, Some(&cf)).is_err());
    let short_slices =
        normalize_temporal_slices(&[(0, 0.0), (1, 0.25), (2, 0.5)], TrendUnit::Year, Some(&cf))
            .unwrap();
    let params = TemporalParams {
        harmonic_omega: Some(harmonic_angular_freq(TrendUnit::Year, Some(&cf)).unwrap()),
        ..TemporalParams::default()
    };
    let mut acc =
        TileTemporalAccumulator::new_with_params(TemporalOp::HarmonicAmp, &params, 1, 1, 1, 1);
    for s in &short_slices {
        acc.update_pixel(0, 10.0 + (s.slice_idx as f64) * 0.1, s.t_val, s.is_last);
    }
    assert!(
        acc.finalize().is_none(),
        "3 6-hourly steps must fail conditioning -> NaN"
    );
}

#[test]
fn theil_sen_resists_outliers_and_enforces_slice_cap() {
    let mut params = TemporalParams::default();
    assert!(params.validate_for_op(TemporalOp::TheilSen, 256).is_ok());
    assert!(params.validate_for_op(TemporalOp::TheilSen, 257).is_err());

    // 20 steps: y = 5.0 + 0.5 * t, with 4 gross outliers (20%) corrupting OLS trend_slope.
    let mut acc_ts =
        TileTemporalAccumulator::new_with_params(TemporalOp::TheilSen, &params, 3, 1, 3, 1);
    let mut acc_ols =
        TileTemporalAccumulator::new_with_params(TemporalOp::TrendSlope, &params, 3, 1, 3, 1);
    for i in 0..20usize {
        let t = i as f64;
        let clean = 5.0 + 0.5 * t;
        // Pixel 0: 20% gross outliers (+500 at i in {2, 7, 13, 18})
        let y0 = if matches!(i, 2 | 7 | 13 | 18) {
            clean + 500.0 * if i > 10 { -1.0 } else { 1.0 }
        } else {
            clean
        };
        // Pixel 1: duplicate timestamps (all t = 3.0) -> no distinct pairs -> NaN
        let t1 = 3.0;
        // Pixel 2: only 1 valid point -> NaN
        let y2 = if i == 5 { 42.0 } else { f64::NAN };

        acc_ts.update_pixel(0, y0, t, i == 19);
        acc_ols.update_pixel(0, y0, t, i == 19);
        acc_ts.update_pixel(1, clean, t1, i == 19);
        acc_ts.update_pixel(2, y2, t, i == 19);
    }

    let BandData::F64(ts_vals) = acc_ts.finalize().unwrap().data else {
        unreachable!()
    };
    let BandData::F64(ols_vals) = acc_ols.finalize().unwrap().data else {
        unreachable!()
    };

    assert!((ts_vals[0] - 0.5).abs() < 1e-12, "theil_sen={}", ts_vals[0]);
    assert!(
        (ols_vals[0] - 0.5).abs() > 1.0,
        "OLS should be corrupted: {}",
        ols_vals[0]
    );
    assert!(ts_vals[1].is_nan(), "duplicate timestamps must yield NaN");
    assert!(
        ts_vals[2].is_nan(),
        "single valid observation must yield NaN"
    );

    // Threshold validation
    assert!(params.validate_for_op(TemporalOp::CountAbove, 10).is_err());
    params.threshold = Some(f64::NAN);
    assert!(params.validate_for_op(TemporalOp::DegreeDays, 10).is_err());
    params.threshold = Some(25.0);
    assert!(params.validate_for_op(TemporalOp::CountAbove, 10).is_ok());
}

#[test]
fn threshold_reducers_match_bruteforce_and_preserve_nodata() {
    let params = TemporalParams {
        threshold: Some(25.0),
        ..TemporalParams::default()
    };
    let series = [20.0, 25.0, 26.0, 30.0, f64::NAN, 35.0, 24.5];
    for (op, expected) in [
        (TemporalOp::CountAbove, 3.0), // 26, 30, 35
        (TemporalOp::CountBelow, 2.0), // 20, 24.5
        (
            TemporalOp::DegreeDays,
            (26.0 - 25.0) + (30.0 - 25.0) + (35.0 - 25.0),
        ), // 16.0
    ] {
        let mut acc = TileTemporalAccumulator::new_with_params(op, &params, 2, 1, 2, 1);
        for (i, &v) in series.iter().enumerate() {
            acc.update_pixel(0, v, i as f64, i == series.len() - 1);
            acc.update_pixel(1, f64::NAN, i as f64, i == series.len() - 1);
        }
        let BandData::F64(vals) = acc.finalize().unwrap().data else {
            unreachable!()
        };
        assert!(
            (vals[0] - expected).abs() < 1e-12,
            "{op:?}: {} vs {expected}",
            vals[0]
        );
        assert!(vals[1].is_nan(), "{op:?}: all-NaN pixel must stay NaN");
    }
}

type TileWelford = TileTemporalAccumulator;

impl TileTemporalAccumulator {
    fn new(op: TemporalOp, tw: usize, th: usize, vw: usize, vh: usize) -> Self {
        Self::new_with_params(op, &TemporalParams::default(), tw, th, vw, vh)
    }
}

#[test]
fn temporal_accumulator_bytes_per_pixel_accounts_for_theil_sen_pairs_3356() {
    let mean_bpp = temporal_accumulator_bytes_per_pixel(TemporalOp::Mean, 64);
    let ts_bpp = temporal_accumulator_bytes_per_pixel(TemporalOp::TheilSen, 64);
    assert!(
        mean_bpp >= 24,
        "expected >= 24 B/px for Mean, got {mean_bpp}"
    );
    assert!(
        ts_bpp >= 64 * 16,
        "TheilSen must account for 16 B per time step per pixel (got {ts_bpp})"
    );
}
