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
