use super::*;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use std::f32::consts::PI;

fn make_complex_src<'a>(ptrs: &'a [Option<&'a DecodedBand>], w: u32, h: u32) -> BandSource<'a> {
    BandSource::new(w, h, w, h, 0, 0, 1, 1, ptrs)
}

#[test]
fn decibels_and_coherence_preserve_finite_amplitude_scales() {
    for exp in [-80, 80] {
        let got = project_complex(2.0_f32.powi(exp), 0.0, ComplexMode::Db);
        assert!((got - exp as f32 * 20.0 * 2.0_f32.log10()).abs() < 1e-4);
    }
    let patch = [2.0_f32.powi(-44); 9];
    assert_eq!(
        eval_coherence_plane(&patch, &[0.0; 9], &patch, &[0.0; 9], 1, 1, 1),
        [1.0]
    );
    assert_eq!(
        eval_coherence_plane(&patch, &[0.0; 9], &[0.0; 9], &[0.0; 9], 1, 1, 1),
        [0.0]
    );
}

#[test]
fn phase_branch_cut_bilinear_and_cubic_interpolate_re_im_without_zero_wrap_spikes() {
    // Construct a 16x4 wrapped phase ramp crossing the ±π branch cut:
    // phase(x) = -PI + 0.1 + x * 0.4 wrapped into [-π, π].
    let w = 16usize;
    let h = 4usize;
    let mut re = AlignedF32Slab::new_uninit(w * h);
    let mut im = AlignedF32Slab::new_uninit(w * h);
    let true_phase = |x: f32| -> f32 {
        let a = 2.6 + x * 0.25;
        a.sin().atan2(a.cos())
    };
    for y in 0..h {
        for x in 0..w {
            let phi = 2.6 + (x as f32) * 0.25;
            re[y * w + x] = phi.cos();
            im[y * w + x] = phi.sin();
        }
    }
    let blk = DecodedBand {
        data: BandData::ComplexF32 { re, im },
        width: w as u32,
        height: h as u32,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 1.0,
            max: 1.0,
        },
    };
    let ptrs = [Some(&blk)];
    let src = make_complex_src(&ptrs, w as u32, h as u32);

    // Resample at 2x fractional positions across the wrap point (where a passes π ≈ 3.14159, x ≈ 2.16)
    for mode in [ResampleMode::Bilinear, ResampleMode::Cubic] {
        for step in 0..((w - 2) * 2) {
            let u = 0.5 + (step as f32) * 0.5;
            let got_phase =
                sample_complex_general_scaled(&src, u, 1.5, 0.5, 0.5, mode, ComplexMode::Phase);
            let want_phase = true_phase(u);
            // Shortest angular distance on S^1:
            let diff = (got_phase - want_phase + PI).rem_euclid(2.0 * PI) - PI;
            assert!(
                diff.abs() < 1e-3,
                "{mode:?} u={u}: got_phase={got_phase}, want={want_phase}, diff={diff}"
            );
        }
    }
}

#[test]
fn two_band_coherence_yields_one_for_identical_and_near_zero_for_uncorrelated() {
    let w = 24usize;
    let h = 24usize;
    let halo = 3usize;
    let pw = w + 2 * halo;
    let ph = h + 2 * halo;
    let mut re1 = vec![0.0f32; pw * ph];
    let mut im1 = vec![0.0f32; pw * ph];
    let mut re2 = vec![0.0f32; pw * ph];
    let mut im2 = vec![0.0f32; pw * ph];
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32
    };
    for i in 0..pw * ph {
        re1[i] = next_f();
        im1[i] = next_f();
        re2[i] = next_f();
        im2[i] = next_f();
    }

    let coh_same = eval_coherence_plane(&re1, &im1, &re1, &im1, w, h, halo);
    assert!(coh_same.iter().all(|&g| (g - 1.0).abs() < 1e-5));

    let coh_uncorr = eval_coherence_plane(&re1, &im1, &re2, &im2, w, h, halo);
    let mean_uncorr = coh_uncorr.iter().sum::<f32>() / (coh_uncorr.len() as f32);
    assert!(
        mean_uncorr < 0.25,
        "expected low coherence for uncorrelated noise, got {mean_uncorr}"
    );
}

#[test]
fn single_pixel_footprint_averages_to_the_pixel_and_sums_by_overlap_area() {
    let (w, h) = (4usize, 4usize);
    let mut re = AlignedF32Slab::new_uninit(w * h);
    let mut im = AlignedF32Slab::new_uninit(w * h);
    for i in 0..w * h {
        re[i] = 1.5 + i as f32;
        im[i] = -0.25 * i as f32;
    }
    im[2 * w + 3] = f32::NAN;
    let blk = DecodedBand {
        data: BandData::ComplexF32 { re, im },
        width: w as u32,
        height: h as u32,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: 0.0,
            max: 16.0,
        },
    };
    let ptrs = [Some(&blk)];
    let src = make_complex_src(&ptrs, w as u32, h as u32);
    // A 0.25 px footprint (4x overzoom) at fractional positions inside pixel (1, 2).
    for (u, v) in [(1.0, 2.0), (1.3, 1.7), (0.875, 2.375)] {
        let px = (1.5 + 9.0, -0.25 * 9.0);
        let avg = sample_complex_pair_scaled(&src, u, v, 0.25, 0.25, ResampleMode::Average);
        let sum = sample_complex_pair_scaled(&src, u, v, 0.25, 0.25, ResampleMode::Sum);
        assert_eq!(avg, px, "Average at ({u}, {v})");
        assert_eq!(sum, (px.0 * 0.0625, px.1 * 0.0625), "Sum at ({u}, {v})");
    }
    let (r, i) = sample_complex_pair_scaled(&src, 3.0, 2.0, 0.25, 0.25, ResampleMode::Average);
    assert!(r.is_nan() && i.is_nan());
    // Pixel (0, 0) has `im == -0.0`; the area-weighted average yields `+0.0`.
    let (_, i) = sample_complex_pair_scaled(&src, 0.0, 0.0, 0.25, 0.25, ResampleMode::Average);
    assert_eq!(i.to_bits(), 0.0f32.to_bits());
}

#[test]
fn coherence_sliding_window_resists_vertical_corner_and_signed_cancellation() {
    let big = (1u64 << 30) as f32;

    // 1) Vertical cancellation: out_w=1, out_h=2, halo=1 -> padded 3x4.
    // Row 0 has `big`, rows 1..4 are all 1.0 -> y=1 window is all 1.0, coherence = 1.0.
    let re_v = vec![
        big, big, big, //
        1.0, 1.0, 1.0, //
        1.0, 1.0, 1.0, //
        1.0, 1.0, 1.0,
    ];
    let im_v = vec![0.0f32; 12];
    let out_v = eval_coherence_plane(&re_v, &im_v, &re_v, &im_v, 1, 2, 1);
    assert!(
        (out_v[1] - 1.0).abs() < 1e-4,
        "vertical cancellation: expected ~1.0, got {}",
        out_v[1]
    );

    // 2) Single bright corner pixel at (0, 0) in 4x4 padded (out 2x2, halo=1):
    // pixels (1,0), (0,1), (1,1) exclude (0,0) and must all be 1.0.
    let mut re_c = vec![1.0f32; 16];
    re_c[0] = big;
    let im_c = vec![0.0f32; 16];
    let out_c = eval_coherence_plane(&re_c, &im_c, &re_c, &im_c, 2, 2, 1);
    for (idx, &g) in out_c.iter().enumerate() {
        assert!(
            (g - 1.0).abs() < 1e-4,
            "corner spike idx {idx}: expected ~1.0, got {g}"
        );
    }

    // 3) Signed cross-product cancellation: col 0 has opposite signs in band 1 vs band 2,
    // followed by identical unit pixels -> x=1 window must recover coherence = 1.0.
    let re1_s = vec![
        big, 1.0, 1.0, 1.0, //
        big, 1.0, 1.0, 1.0, //
        big, 1.0, 1.0, 1.0,
    ];
    let re2_s = vec![
        -big, 1.0, 1.0, 1.0, //
        -big, 1.0, 1.0, 1.0, //
        -big, 1.0, 1.0, 1.0,
    ];
    let im_s = vec![0.0f32; 12];
    let out_s = eval_coherence_plane(&re1_s, &im_s, &re2_s, &im_s, 2, 1, 1);
    assert!(
        (out_s[1] - 1.0).abs() < 1e-4,
        "signed cancellation: expected ~1.0, got {}",
        out_s[1]
    );
}

fn f64_band(data: BandData, w: u32, h: u32) -> DecodedBand {
    DecodedBand {
        data,
        width: w,
        height: h,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: false,
            min: -100.0,
            max: 100.0,
        },
    }
}

#[test]
fn rms_preserves_complex_sign_phase_and_power() {
    let band = f64_band(
        BandData::ComplexF64 {
            re: Box::new([-3.0, 5.0]),
            im: Box::new([-4.0, 16.0]),
        },
        2,
        1,
    );
    let ptrs = [Some(&band)];
    let src = make_complex_src(&ptrs, 2, 1);
    let single = sample_complex_pair_f64_scaled(&src, 0.0, 0.0, 1.0, 1.0, ResampleMode::Rms);
    assert_eq!(single, (-3.0, -4.0));

    let weighted = |a| {
        let cells = [(0, 0, a), (1, 0, 1.0 - a)];
        sample_complex_footprint_f64(&src, cells.into_iter(), ResampleMode::Rms)
    };
    for ((re, im), x, y, power) in [
        (single, -3.0_f64, -4.0_f64, 25.0_f64),
        // 3:1 overlap gives means (-1, 1) and power (3 * 25 + 281) / 4 = 89.
        (weighted(0.75), -13.0_f64.sqrt(), 76.0_f64.sqrt(), 89.0),
        // At 7:1 both means are negative. At 5:3 the real mean is exactly zero.
        (weighted(0.875), -11.0_f64.sqrt(), -46.0_f64.sqrt(), 57.0),
        (weighted(0.625), 15.0_f64.sqrt(), 106.0_f64.sqrt(), 121.0),
    ] {
        for (mode, expected) in [
            (ComplexMode::Real, x),
            (ComplexMode::Imag, y),
            (ComplexMode::Phase, y.atan2(x)),
            (ComplexMode::Amplitude, power.sqrt()),
            (ComplexMode::Intensity, power),
        ] {
            let got = project_complex_f64(re, im, mode);
            assert!(
                (got - expected).abs() < 1e-12,
                "{mode:?}: {got} vs {expected}"
            );
        }
    }
}

/// Differential oracle: complex `(re, im)` resampling must equal the scalar `f64` sampler run
/// independently on the `re` and `im` planes, for every point kernel, unwidened and widened
/// (including scales far past `WIDE_MAX_TAPS`), across interior nodata holes, raster corners
/// and border strips.
#[test]
fn complex_pair_resampling_matches_scalar_f64_oracle_per_component() {
    let (w, h) = (13u32, 11u32);
    let n = (w * h) as usize;
    let hole = |x: u32, y: u32| (5..=6).contains(&x) && (4..=5).contains(&y) || (x, y) == (0, 7);
    let field = |x: u32, y: u32, k: f64| {
        if hole(x, y) {
            f64::NAN
        } else {
            (f64::from(x) * 0.7 + k).sin() * 10.0 + f64::from(y) * k
        }
    };
    let re: Vec<f64> = (0..n)
        .map(|i| field(i as u32 % w, i as u32 / w, 1.3))
        .collect();
    let im: Vec<f64> = (0..n)
        .map(|i| field(i as u32 % w, i as u32 / w, -0.6))
        .collect();
    let zeros: Vec<f64> = re
        .iter()
        .map(|v| if v.is_nan() { f64::NAN } else { 0.0 })
        .collect();
    let complex = |re: &[f64], im: &[f64]| {
        f64_band(
            BandData::ComplexF64 {
                re: re.to_vec().into_boxed_slice(),
                im: im.to_vec().into_boxed_slice(),
            },
            w,
            h,
        )
    };
    let scalar = |v: &[f64]| f64_band(BandData::F64(v.to_vec().into_boxed_slice()), w, h);
    // (complex band, scalar oracle for re, scalar oracle for im)
    let cases = [
        (complex(&re, &zeros), scalar(&re), scalar(&zeros)),
        (complex(&zeros, &im), scalar(&zeros), scalar(&im)),
        (complex(&re, &im), scalar(&re), scalar(&im)),
    ];
    // Raster corners, border strips, the area around the interior hole and generic points.
    let mut pts = vec![];
    for &u in &[-0.5, -0.3, 0.0, 0.4, 4.3, 4.6, 5.5, 7.2, 11.8, 12.0, 12.5] {
        for &v in &[-0.5, -0.2, 0.0, 3.4, 4.5, 6.3, 6.9, 9.7, 10.0, 10.5] {
            pts.push((u as f32, v as f32));
        }
    }
    let close =
        |a: f64, b: f64| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * b.abs().max(1.0);
    let mut checked = 0usize;
    for (cband, rband, iband) in &cases {
        let ptrs = [[Some(cband)], [Some(rband)], [Some(iband)]];
        let [csrc, rsrc, isrc] = ptrs.each_ref().map(|p| make_complex_src(p, w, h));
        for mode in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Lanczos,
            ResampleMode::Gauss,
        ] {
            for scale in [1.0f32, 2.5, 4.0, 500.0] {
                for &(u, v) in &pts {
                    let (u64_, v64) = (f64::from(u), f64::from(v));
                    let s = f64::from(scale);
                    let (got_re, got_im) =
                        sample_complex_pair_f64_scaled(&csrc, u64_, v64, s, s, mode);
                    let want_re = crate::render::sample_f64_scaled(&rsrc, u64_, v64, s, s, mode);
                    let want_im = crate::render::sample_f64_scaled(&isrc, u64_, v64, s, s, mode);
                    // A pair is valid only when both components are; the oracle's NaN masks agree
                    // because `re` and `im` share one nodata mask.
                    assert!(
                        close(got_re, want_re) && close(got_im, want_im),
                        "{mode:?} scale={scale} at ({u},{v}): got ({got_re},{got_im}) want ({want_re},{want_im})"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 3 * 5 * 4 * 110);
}

#[test]
fn complex_pair_upper_bound_matches_f64_on_large_raster_width() {
    // 8_388_609.5 rounds to 8_388_610.0 in f32; f64 bounds must reject u = 8_388_610.0
    // even when widened Bilinear / CubicSpline / Gauss would reach the last column.
    let tile_w = 10u32;
    let ifd_w = 8_388_610u32;
    let ifd_h = 10u32;
    let gx = (ifd_w - 1) / tile_w;
    let block = DecodedBand {
        width: tile_w,
        height: ifd_h,
        data: BandData::ComplexF64 {
            re: vec![7.0; (tile_w * ifd_h) as usize].into_boxed_slice(),
            im: vec![3.0; (tile_w * ifd_h) as usize].into_boxed_slice(),
        },
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 10.0,
        },
    };
    let blocks = [Some(&block)];
    let src = BandSource::new(ifd_w, ifd_h, tile_w, ifd_h, gx, 0, 1, 1, &blocks);
    let u = 8_388_610.0f32;
    let v = 4.0f32;
    for (mode, sx) in [
        (ResampleMode::Bilinear, 2.0f32),
        (ResampleMode::CubicSpline, 1.0f32),
        (ResampleMode::Gauss, 1.0f32),
    ] {
        let (re, im) =
            sample_complex_pair_f64_scaled(&src, u.into(), v.into(), sx.into(), 1.0, mode);
        assert!(
            re.is_nan() && im.is_nan(),
            "{mode:?} sx={sx} at ({u},{v}) should be out-of-bounds NaN, got ({re},{im})"
        );
    }
}
