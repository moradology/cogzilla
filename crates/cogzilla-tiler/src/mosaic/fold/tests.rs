use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_raster::SampleType;

use super::{FoldStep, OpenFold, SceneRaster, initial_mosaic_ahead, ramp_mosaic_ahead};
use crate::array_type::DtypeRule;
use crate::mosaic::engine::composite_rgba_first;

#[test]
fn open_fold_transitions_to_done_on_full_first_coverage_and_promotes_dtype_associatively() {
    let fold = Fold::<f32>::try_new(Selection::First, 1, 4, None).expect("valid fold");
    let mut s1_rule = DtypeRule::of(SampleType::Uint16);
    s1_rule.insert(SampleType::Int16);
    // Seeding with resolved Int32 must not inject a synthetic Int32 into the associative bitset
    // (otherwise a later Float32 scene would promote to Float64 instead of Float32).
    let open = OpenFold::new(fold, s1_rule.resolve().unwrap(), s1_rule);

    // Partial scene (2 of 4 valid) with mixed [Uint16, Int16] stays Continue.
    let open = match open.push_scene([10.0, f32::NAN, 30.0, f32::NAN].into_iter(), s1_rule, true) {
        FoldStep::Continue(next) => next,
        FoldStep::Done(_) => panic!("partial coverage must not finish"),
    };

    // Second scene is Float32 and fills remaining pixels -> transitions to Done.
    let closed = match open.push_scene(
        [99.0, 20.0, 99.0, 40.0].into_iter(),
        DtypeRule::of(SampleType::Float32),
        false,
    ) {
        FoldStep::Done(closed) => closed,
        FoldStep::Continue(_) => panic!("full coverage must transition to Done"),
    };

    let (sel, first_st, widest_st) = closed.finish().unwrap();
    assert_eq!(first_st, SampleType::Int32);
    // Associative DtypeRule across grouped scenes: ([Uint16, Int16]) + [Float32] -> Float32!
    assert_eq!(widest_st, SampleType::Float32);
    assert_eq!(sel.values, vec![10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn per_scene_expression_staging_mean_of_square_equals_ten() {
    // Canonical PerScene staging: b1*b1 on scenes [2, 4] -> [4, 16] -> Mean = 10.0.
    let fold = Fold::<f32>::try_new(Selection::Mean, 1, 1, None).expect("valid fold");
    let f32_rule = DtypeRule::of(SampleType::Float32);
    let mut open = OpenFold::new(fold, SampleType::Float32, f32_rule);
    for v in [2.0f32, 4.0f32] {
        open = match open.push_scene([v * v].into_iter(), f32_rule, false) {
            FoldStep::Continue(next) => next,
            FoldStep::Done(_) => unreachable!(),
        };
    }
    let (sel, _, _) = open.close().finish().unwrap();
    assert!((sel.values[0] - 10.0).abs() < 1e-6);
}

#[test]
fn first_selection_fills_missing_bands_from_later_scenes() {
    // 2 bands, 2 pixels:
    // Scene 1: pixel 0 has band1=NaN, band2=5.0 (valid!); pixel 1 has both NaN.
    // Scene 2: pixel 0 has band1=100.0, band2=200.0; pixel 1 has band1=7.0, band2=8.0.
    let mut acc = super::FirstCanvas::f32(2, Some(2));

    let s1: Vec<u8> = [f32::NAN, f32::NAN, 5.0f32, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(acc.push_f32_bytes(&s1).unwrap());
    let (_, _, filled_mask, filled) = acc.clone().into_f32(2);
    assert_eq!(filled, 1);
    assert!(filled_mask[0]);
    assert!(!filled_mask[1]);

    let s2: Vec<u8> = [100.0f32, 7.0, 200.0, 8.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(acc.push_f32_bytes(&s2).unwrap());
    let (_, canvas, _, filled) = acc.into_f32(2);
    assert_eq!(filled, 2);
    assert_eq!(canvas[0], 100.0);
    assert_eq!(canvas[2], 5.0);
    // Pixel 1 took scene 2 cleanly.
    assert_eq!(canvas[1], 7.0);
    assert_eq!(canvas[3], 8.0);
}

#[test]
fn partially_transparent_first_scene_stops_discovery_while_auto_stays_png() {
    let mut canvas = vec![0u8; 4 * 4];
    let mut filled = 0usize;
    let mut opaque = 0usize;
    // Every pixel has alpha = 128 (> 0, < 255).
    let semi: Vec<u8> = [10u8, 20, 30, 128].repeat(4);
    composite_rgba_first(&mut canvas, &semi, &mut filled, &mut opaque);
    // Discovery stops because all 4 pixels are claimed (filled == 4)...
    assert_eq!(filled, 4);
    // ...while opaque == 0 so Auto format MUST emit PNG (not JPEG).
    assert_eq!(opaque, 0);
    let (_, ct) = crate::encode::encode_auto_image(2, 2, &canvas, 85, true);
    assert_eq!(ct, "image/png");

    // Auto never picks a lossy format for terrain-encoded output, whatever its alpha.
    let terrain = crate::plan::RenderStyle::Terrain {
        band_1based: 1,
        algorithm: cogzilla_kernel::DemAlgorithm::Terrarium {
            nodata_height: Some(0.0),
        },
        math: None,
    };
    for (rgba, mask) in [
        ([0, 0, 0, 0, 40, 50, 60, 128], true),
        ([0, 0, 0, 0, 40, 50, 60, 255], true),
        ([0, 0, 0, 0, 40, 50, 60, 128], false),
    ] {
        let (_, ct) = crate::encode::encode_mosaic_rgba_format(
            &terrain,
            2,
            1,
            &rgba,
            &crate::plan::TilerOutputFormat::Auto,
            mask,
        );
        assert_eq!(ct, "image/png");
    }

    // Open-time NotFound is a failure (!any_ok); render-time NotFound is OutOfBounds (any_ok).
    let s = vec!["mem://s.tif".to_string()];
    let mut t = super::SceneErrorTracker::default();
    t.record_open_error(
        &s,
        crate::error::TilerError::NotFound("x".into()),
        true,
        false,
    )
    .unwrap();
    assert!(!t.any_ok() && t.last_err.is_some() && t.failed_assets == s);
    let mut t = super::SceneErrorTracker::default();
    assert!(
        t.observe_render(
            Err::<(), _>(crate::error::TilerError::NotFound("oob".into())),
            &s,
            false
        )
        .unwrap()
        .is_none()
    );
    assert!(t.any_ok() && !t.rendered_any && t.failed_assets.is_empty());
}

#[test]
fn lazy_first_starts_at_two_on_small_tiles_one_on_large_and_ramps() {
    assert_eq!(initial_mosaic_ahead(Selection::First, true, 8), 2);
    assert_eq!(initial_mosaic_ahead(Selection::First, true, 1), 1);
    assert_eq!(initial_mosaic_ahead(Selection::First, false, 8), 1);
    assert_eq!(initial_mosaic_ahead(Selection::Mean, true, 8), 8);
    assert_eq!(initial_mosaic_ahead(Selection::Mean, false, 8), 1);
    assert_eq!(ramp_mosaic_ahead(1, 8), 2);
    assert_eq!(ramp_mosaic_ahead(2, 8), 4);
    assert_eq!(ramp_mosaic_ahead(4, 8), 8);
    assert_eq!(ramp_mosaic_ahead(8, 8), 8);
}

#[test]
fn first_accumulator_distinguishes_filled_from_opaque_and_validates_len() {
    let mut acc = super::FirstCanvas::rgba(2);
    assert!(!acc.is_complete());
    assert!(!acc.is_all_opaque());
    assert!(acc.has_unfilled());

    // Length mismatch returns false and does not claim pixels.
    assert!(!acc.push_rgba(&[1, 2, 3, 255]));
    assert!(!acc.is_complete());
    assert!(acc.has_unfilled());

    // Pixel 0 claimed with partial alpha (128), pixel 1 transparent (0).
    assert!(acc.push_rgba(&[10, 20, 30, 128, 0, 0, 0, 0]));
    assert!(!acc.is_complete());
    assert!(!acc.is_all_opaque());
    assert!(acc.has_unfilled());

    // Second scene fills pixel 1 with alpha=255; pixel 0 stays owned by scene 1 (alpha=128).
    assert!(acc.push_rgba(&[99, 99, 99, 255, 40, 50, 60, 255]));
    assert!(acc.is_complete());
    assert!(!acc.has_unfilled());
    assert!(!acc.is_all_opaque());

    let (rgba, filled, opaque) = acc.into_rgba();
    assert_eq!(filled, 2);
    assert_eq!(opaque, 1);
    assert_eq!(&rgba[0..4], &[10, 20, 30, 128]);
    assert_eq!(&rgba[4..8], &[40, 50, 60, 255]);
    assert!(!super::rgba_is_all_opaque(&rgba));
}

#[test]
fn band_permutation_is_not_mistaken_for_identity() {
    let perm_style = crate::plan::RenderStyle::MultiBand {
        bands_1based: vec![1, 3, 2],
    };
    let perm_req = crate::plan::RenderStyle::MultiBand {
        bands_1based: vec![1, 3, 2],
    };
    assert!(!super::style_is_full_identity_bands(&perm_style, 3));
    assert!(!super::style_is_full_identity_bands(&perm_req, 3));
}

#[test]
fn f64_or_widened_f32_fills_missing_bands_and_preserves_precision() {
    // 1. Widen the missing samples only.
    let mut acc = super::FirstCanvas::f64(2, Some(2));
    let s1: Vec<u8> = [f64::NAN, f64::NAN, 1_000_000_000_001.0f64, f64::NAN]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    acc.push_scene(
        &SceneRaster::F64 {
            bands: 2,
            data: s1.into(),
        },
        None,
    )
    .unwrap();
    assert!(!acc.is_complete());
    let s2: Vec<u8> = [50.0f32, 7.0, 60.0, 8.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    acc.push_scene(
        &SceneRaster::F32 {
            bands: 2,
            data: s2.into(),
        },
        None,
    )
    .unwrap();
    assert!(acc.is_complete());
    let (nb, vals, _, filled, _) = acc.into_f64(2);
    assert_eq!((nb, filled), (2, 2));
    assert_eq!(vals[0], 50.0);
    assert_eq!(vals[2], 1_000_000_000_001.0);
    assert_eq!(vals[1], 7.0);
    assert_eq!(vals[3], 8.0);

    // 2. feed_f64_or_widened_f32_to_fold preserves f64 precision and accepts widened f32.
    let mut fold = Fold::<f64>::try_new(Selection::First, 1, 2, None).unwrap();
    let f64_scene: Vec<u8> = [1_000_000_000_001.0f64, f64::NAN]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert!(!super::feed_f64_or_widened_f32_to_fold(
        &mut fold, &f64_scene, 2, None, None, false, 0.0
    ));
    let f32_scene: Vec<u8> = [99.0f32, 7.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(super::feed_f64_or_widened_f32_to_fold(
        &mut fold, &f32_scene, 2, None, None, false, 0.0
    ));
    let sel = fold.finish().unwrap();
    assert_eq!(sel.values, vec![1_000_000_000_001.0, 7.0]);
}

#[test]
fn first_accumulator_preserves_continuous_npy_alpha_across_scenes() {
    // Front scene: pixel 0 transparent hole (alpha=0), pixel 1 semi-transparent (alpha=128),
    // pixel 2 low alpha (alpha=1), pixel 3 opaque (alpha=255).
    let front_vals = [0.0f32, 1000.0, 2000.0, 3000.0];
    let front_alpha = [0.0f32, 128.0, 1.0, 255.0];
    let front_npy = super::encode_f32_raw_or_npy(
        &front_vals,
        1,
        2,
        2,
        cogzilla_kernel::OutputFormat::Npy,
        Some(&front_alpha),
        true,
    );
    // Rear scene fills pixel 0 with value 5000 and continuous alpha 64.
    let rear_vals = [5000.0f32, 9999.0, 9999.0, 9999.0];
    let rear_alpha = [64.0f32, 255.0, 255.0, 255.0];
    let rear_npy = super::encode_f32_raw_or_npy(
        &rear_vals,
        1,
        2,
        2,
        cogzilla_kernel::OutputFormat::Npy,
        Some(&rear_alpha),
        true,
    );

    let mut acc = super::FirstCanvas::f32(4, None);
    let mut alpha_out = vec![0.0f32; 4];
    assert!(
        acc.push_f32_npy_with_alpha(&front_npy, 2, 2, &mut alpha_out)
            .unwrap()
    );
    assert!(acc.has_unfilled());
    assert!(
        acc.push_f32_npy_with_alpha(&rear_npy, 2, 2, &mut alpha_out)
            .unwrap()
    );
    assert!(!acc.has_unfilled());

    let (nb, vals, _, filled) = acc.into_f32(1);
    assert_eq!((nb, filled), (1, 4));
    assert_eq!(vals, vec![5000.0, 1000.0, 2000.0, 3000.0]);
    assert_eq!(alpha_out, vec![64.0, 128.0, 1.0, 255.0]);

    let mut acc64 = super::FirstCanvas::f64(4, None);
    let mut alpha64 = vec![0.0f32; 4];
    assert!(
        acc64
            .push_f32_npy_into_f64_with_alpha(&front_npy, 1, 2, 2, None, &mut alpha64)
            .unwrap()
    );
    assert!(acc64.has_unfilled());
    assert!(
        acc64
            .push_f32_npy_into_f64_with_alpha(&rear_npy, 1, 2, 2, None, &mut alpha64)
            .unwrap()
    );
    assert!(!acc64.has_unfilled());
    let (nb64, vals64, _, filled64, _) = acc64.into_f64(1);
    assert_eq!((nb64, filled64), (1, 4));
    assert_eq!(vals64, vec![5000.0, 1000.0, 2000.0, 3000.0]);
    assert_eq!(alpha64, vec![64.0, 128.0, 1.0, 255.0]);

    let encoded = super::encode_f64_raw_or_npy_with_alpha(
        &vals64,
        1,
        2,
        2,
        cogzilla_kernel::OutputFormat::NpyF64,
        cogzilla_raster::SampleType::Float32,
        None,
        Some(&alpha64),
        true,
    );
    let (_, start) = cogzilla_raster::f32_npy_shape(&encoded).unwrap();
    let body: Vec<f32> = encoded[start..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(&body[..4], &[5000.0, 1000.0, 2000.0, 3000.0]);
    assert_eq!(&body[4..], &[64.0, 128.0, 1.0, 255.0]);
}

/// Write the exact alpha bytes, including invalid values that an encoder might sanitize.
fn first_npy(data: &[f32], alpha: f32) -> Vec<u8> {
    let mut out = cogzilla_kernel::encode_npy_header("<f4", &[data.len() + 1, 1, 1]);
    out.extend(
        data.iter()
            .copied()
            .chain([alpha])
            .flat_map(f32::to_le_bytes),
    );
    out
}

#[test]
fn first_scene_selection_matches_across_precisions_and_alpha_sources() {
    use super::FirstCanvas;
    for front in [
        &[f32::NAN][..],
        &[10.0],
        &[f32::INFINITY],
        &[f32::NAN, 10.0],
        &[f32::NAN, f32::NAN],
    ] {
        for alpha in [
            None,
            Some(255.0),
            Some(0.5),
            Some(0.0),
            Some(-1.0),
            Some(f32::NAN),
            Some(f32::INFINITY),
        ] {
            let bands = front.len();
            let rear = vec![42.0; bands];
            let wins =
                front.iter().any(|v| !v.is_nan()) && alpha.is_none_or(|a| a.is_finite() && a > 0.0);
            let mut narrow = FirstCanvas::f32(1, None);
            let mut wide = FirstCanvas::f64(1, None);
            // The raw fallback distinguishes f32 from f64 by the known band count.
            let mut widened = FirstCanvas::f64(1, Some(bands));
            let mut a = [0.0];
            let mut b = [0.0];
            let mut c = [0.0];
            for (i, (data, opacity)) in [(front, alpha), (rear.as_slice(), alpha.map(|_| 255.0))]
                .into_iter()
                .enumerate()
            {
                let raw64: Vec<_> = data
                    .iter()
                    .flat_map(|&v| f64::from(v).to_le_bytes())
                    .collect();
                if let Some(v) = opacity {
                    let npy = first_npy(data, v);
                    assert!(narrow.push_f32_npy_with_alpha(&npy, 1, 1, &mut a).unwrap());
                    assert!(
                        wide.push_f64_bytes_with_npy_alpha(&raw64, &npy, bands, 1, 1, None, &mut b)
                            .unwrap()
                    );
                    assert!(
                        widened
                            .push_f32_npy_into_f64_with_alpha(&npy, bands, 1, 1, None, &mut c)
                            .unwrap()
                    );
                    assert_eq!(a, b);
                    assert_eq!(a, c);
                } else {
                    let raw32: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert!(narrow.push_f32_bytes(&raw32).unwrap());
                    assert!(
                        wide.push_f64_bytes_exact(&raw64, bands, 1, 1, None)
                            .unwrap()
                    );
                    widened
                        .push_scene(
                            &SceneRaster::F32 {
                                bands,
                                data: raw32.into(),
                            },
                            None,
                        )
                        .unwrap();
                }
                for acc in [&narrow, &wide, &widened] {
                    assert_eq!(
                        acc.is_complete(),
                        i == 1 || (wins && front.iter().all(|v| !v.is_nan())),
                        "{front:?}, {alpha:?}"
                    );
                }
            }
            let (_, x, _, n) = narrow.into_f32(bands);
            let (_, y, _, m, _) = wide.into_f64(bands);
            let (_, z, _, k, _) = widened.into_f64(bands);
            assert_eq!((n, m, k), (1, 1, 1));
            if let Some(alpha) = alpha {
                assert_eq!(a, [if wins { alpha } else { 255.0 }]);
            }
            for (i, &v) in front.iter().enumerate() {
                let v = if wins && !v.is_nan() { v } else { rear[i] };
                for got in [f64::from(x[i]), y[i], z[i]] {
                    assert!(
                        got == f64::from(v) || (got.is_nan() && v.is_nan()),
                        "{front:?}, {alpha:?}: {got}"
                    );
                }
            }
        }
    }
}

#[test]
fn malformed_companion_rejects_scene_without_binding_shape_or_claiming_pixel() {
    let mut narrow = super::FirstCanvas::f32(1, None);
    let mut wide = super::FirstCanvas::f64(1, None);
    let mut alpha = [0.0];
    let mut truncated = first_npy(&[1.0], 255.0);
    truncated.pop();
    for bad in [
        Vec::new(),
        truncated,
        cogzilla_kernel::encode_npy_header("<f4", &[usize::MAX, 1, 1]),
    ] {
        assert!(
            !narrow
                .push_f32_npy_with_alpha(&bad, 1, 1, &mut alpha)
                .unwrap()
        );
        assert!(
            !wide
                .push_f64_bytes_with_npy_alpha(&1f64.to_le_bytes(), &bad, 1, 1, 1, None, &mut alpha)
                .unwrap()
        );
    }
    let rear = first_npy(&[42.0, 43.0], 128.0);
    assert!(
        !wide
            .push_f64_bytes_with_npy_alpha(&1f64.to_le_bytes(), &rear, 1, 1, 1, None, &mut alpha)
            .unwrap()
    );
    assert!(!wide.is_complete() && !narrow.is_complete());
    assert_eq!(alpha, [0.0]);
    assert!(
        narrow
            .push_f32_npy_with_alpha(&rear, 1, 1, &mut alpha)
            .unwrap()
    );
    assert!(
        wide.push_f32_npy_into_f64_with_alpha(&rear, 2, 1, 1, None, &mut alpha)
            .unwrap()
    );
    assert_eq!(wide.into_f64(1).1, [42.0, 43.0]);
    assert_eq!(narrow.into_f32(1).1, [42.0, 43.0]);
    assert_eq!(alpha, [128.0]);
}

#[test]
fn classify_scene_raster_checks_receipt_format_and_exact_layout() {
    use crate::dispatch::{ExecutionReceipt, GpuDecision};
    use bytes::Bytes;
    use cogzilla_kernel::OutputFormat::*;

    let cpu = ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted);
    let classify =
        |format, len| SceneRaster::classify(Bytes::from(vec![1; len]), format, cpu, 3, 2);
    assert_eq!(
        classify(RawRgba, 12),
        Some(SceneRaster::Rgba(Bytes::from(vec![1; 12])))
    );
    for format in [RawF32, RawF64] {
        assert_eq!(
            classify(format, 24),
            Some(SceneRaster::F32 {
                bands: 2,
                data: Bytes::from(vec![1; 24])
            })
        );
    }
    assert_eq!(
        classify(RawF64, 48),
        Some(SceneRaster::F64 {
            bands: 2,
            data: Bytes::from(vec![1; 48])
        })
    );
    for (format, len) in [
        (RawRgba, 11),
        (RawF32, 12),
        (RawF32, 48),
        (RawF64, 25),
        (RawF64, 0),
        (Png, 12),
        (Webp { quality: None }, 12),
        (Jpeg { quality: 80 }, 12),
        (
            Avif {
                quality: 80,
                speed: 5,
            },
            12,
        ),
        (cogzilla_kernel::OutputFormat::jxl(None, true), 12),
        (Npy, 24),
        (NpyF64, 48),
    ] {
        assert_eq!(classify(format, len), None);
    }
    for format in [RawRgba, RawF32, RawF64, Png] {
        assert_eq!(
            SceneRaster::classify(
                Bytes::from_static(b"uncached"),
                format,
                ExecutionReceipt::synthesized_empty(),
                3,
                2
            ),
            Some(SceneRaster::Empty)
        );
    }
    assert!(SceneRaster::classify(Bytes::new(), RawF64, cpu, usize::MAX, 2).is_none());
}
