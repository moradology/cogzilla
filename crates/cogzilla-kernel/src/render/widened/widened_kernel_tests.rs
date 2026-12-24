use super::super::{sample_bilinear, sample_cubic, sample_general_scaled};
use super::*;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

fn f32_band(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
    let mut slab = AlignedF32Slab::new_uninit((w * h) as usize);
    let mut no_nodata = true;
    for (i, d) in slab.as_mut_slice().iter_mut().enumerate() {
        *d = f(i as u32 % w, i as u32 / w);
        no_nodata &= !d.is_nan();
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata,
            min: 0.0,
            max: 1.0,
        },
    }
}

fn pattern(x: u32, y: u32) -> f32 {
    ((x * 7919 + y * 104_729) % 1000) as f32
}

/// Straight `f64` GDAL convolution: every pixel `j` with `|j - c| < r * s`, weight `K((j - c) / s)`.
fn reference(src: &BandSource<'_>, u: f32, v: f32, s: f32, mode: ResampleMode) -> f64 {
    let r = conv_kernel_radius(mode) as f64 * s as f64;
    let (mut sum, mut wsum) = (0.0f64, 0.0f64);
    for y in 0..src.ifd_h() {
        let dy = y as f64 - v as f64;
        if dy.abs() >= r {
            continue;
        }
        for x in 0..src.ifd_w() {
            let dx = x as f64 - u as f64;
            if dx.abs() >= r {
                continue;
            }
            let w = conv_kernel_weight(mode, (dx / s as f64) as f32) as f64
                * conv_kernel_weight(mode, (dy / s as f64) as f32) as f64;
            sum += w * src.sample_checked(x, y) as f64;
            wsum += w;
        }
    }
    sum / wsum
}

#[test]
fn kernel_scale_snaps_like_the_gdal_warper() {
    assert_eq!(gdal_kernel_scale(0.5), 1.0);
    assert_eq!(gdal_kernel_scale(1.0), 1.0);
    assert_eq!(gdal_kernel_scale(1.04), 1.0);
    assert_eq!(gdal_kernel_scale(1.97), 2.0);
    assert!((gdal_kernel_scale(1.56) - 1.56).abs() < 1e-6);
    assert!(!kernel_widens(ResampleMode::Bilinear, 1.04, 0.5));
    assert!(kernel_widens(ResampleMode::Bilinear, 1.0, 1.5));
    assert!(kernel_widens(ResampleMode::Lanczos, 2.0, 2.0));
    assert!(!kernel_widens(ResampleMode::Nearest, 4.0, 4.0));
    assert!(!kernel_widens(ResampleMode::Average, 4.0, 4.0));
    assert!(!kernel_widens(ResampleMode::Gauss, 4.0, 4.0));
    assert_eq!(widened_kernel_radius(ResampleMode::Cubic, 1.5), 3.0);
    assert_eq!(widened_kernel_radius(ResampleMode::Nearest, 3.0), 0.0);
}

#[test]
fn halving_bilinear_is_the_gdal_1_3_3_1_filter() {
    let b = f32_band(16, 16, pattern);
    let blks = [Some(&b)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blks);
    // Output pixel centred between source pixels 5 and 6 (and rows 7 and 8) at 2x shrink.
    let got = sample_kernel_widened(&src, 5.5, 7.5, 2.0, 2.0, ResampleMode::Bilinear);
    let w = [0.125f64, 0.375, 0.375, 0.125];
    let mut want = 0.0f64;
    for (j, wy) in w.iter().enumerate() {
        for (i, wx) in w.iter().enumerate() {
            want += wx * wy * pattern(4 + i as u32, 6 + j as u32) as f64;
        }
    }
    assert!((got as f64 - want).abs() < 1e-3, "got {got}, want {want}");
}

#[test]
fn widened_sampler_matches_a_direct_gdal_convolution() {
    let b = f32_band(64, 64, pattern);
    let blks = [Some(&b)];
    let src = BandSource::new(64, 64, 64, 64, 0, 0, 1, 1, &blks);
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ] {
        for &s in &[1.3f32, 1.56, 2.0, 3.7] {
            let sampler = WidenedSampler::new(mode, s, s);
            for &(u, v) in &[(20.0f32, 30.0f32), (31.25, 17.8), (40.6, 40.1)] {
                let want = reference(&src, u, v, gdal_kernel_scale(s), mode);
                let got = sample_kernel_widened(&src, u, v, s, s, mode) as f64;
                let cached = sampler.sample(&src, u, v) as f64;
                assert!(
                    (got - want).abs() < 2e-2,
                    "{mode:?} s={s} ({u},{v}): {got} vs {want}"
                );
                assert!(
                    (cached - want).abs() < 2e-2,
                    "{mode:?} s={s} ({u},{v}) cached: {cached} vs {want}"
                );
            }
        }
    }
}

#[test]
fn widened_kernel_skips_nodata_and_out_of_raster_taps() {
    // Left half NaN: a sample next to the boundary averages only the valid pixels.
    let b = f32_band(16, 16, |x, _| if x < 8 { f32::NAN } else { 10.0 });
    let blks = [Some(&b)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blks);
    let v = sample_kernel_widened(&src, 7.5, 8.0, 2.0, 2.0, ResampleMode::Bilinear);
    assert!((v - 10.0).abs() < 1e-5, "{v}");
    let sampler = WidenedSampler::new(ResampleMode::Lanczos, 2.0, 2.0);
    let l = sampler.sample(&src, 7.5, 8.0);
    assert!((l - 10.0).abs() < 1e-4, "{l}");
    // Fully inside the NaN half: no data.
    assert!(sample_kernel_widened(&src, 2.0, 8.0, 2.0, 2.0, ResampleMode::Bilinear).is_nan());
    // Raster corner: renormalised over the in-raster taps.
    let c = f32_band(16, 16, |_, _| 3.0);
    let cb = [Some(&c)];
    let csrc = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &cb);
    let e = sample_kernel_widened(&csrc, 0.0, 0.0, 3.0, 3.0, ResampleMode::Cubic);
    assert!((e - 3.0).abs() < 1e-5, "{e}");
    // Sample point outside the raster stays no data.
    assert!(sample_kernel_widened(&csrc, -0.7, 4.0, 3.0, 3.0, ResampleMode::Cubic).is_nan());
}

#[test]
fn separable_widened_plane_matches_per_pixel_sampling() {
    // 2x2 grid of 32x32 blocks, one with a nodata patch, so the plane crosses blocks and meets
    // nodata (wide enough that cubic / lanczos pixels on its rim fall back to the tent).
    let blocks: Vec<DecodedBand> = (0..4u32)
        .map(|k| {
            f32_band(32, 32, move |x, y| {
                if k == 3 && x < 12 && y < 12 {
                    f32::NAN
                } else {
                    pattern(x + 32 * (k % 2), y + 32 * (k / 2))
                }
            })
        })
        .collect();
    let refs: Vec<Option<&DecodedBand>> = blocks.iter().map(Some).collect();
    let src = BandSource::new(64, 64, 32, 32, 0, 0, 2, 2, &refs);
    const N: usize = 32;
    let s = 1.9f32;
    let mut u = Box::new([0.0f32; N]);
    let mut v = Box::new([0.0f32; N]);
    for i in 0..N {
        u[i] = (i as f32 + 0.5) * s - 0.5 - 1.0;
        v[i] = (i as f32 + 0.5) * s - 0.5 + 0.3;
    }
    let plan = CoordPlan::Separable1D {
        origin: Default::default(),
        u: u.clone(),
        v: v.clone(),
        src_min_col: -1,
        src_max_col: 62,
        src_min_row: 0,
        src_max_row: 61,
        all_in_bounds: false,
    };
    let (sx, sy) = coord_plan_scale(&plan);
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ] {
        assert!(plan_widened_scale(&plan, mode).is_some());
        let plane = widened_plane(&plan, &src, mode, sx, sy);
        for py in 0..N {
            for px in 0..N {
                let want = sample_kernel_widened(&src, u[px], v[py], sx, sy, mode);
                let got = plane[py * N + px];
                assert!(
                    (want.is_nan() && got.is_nan()) || (got - want).abs() < 1e-2,
                    "{mode:?} ({px},{py}): plane {got} vs pixel {want}"
                );
            }
        }
    }
}

#[test]
fn grid_sampler_and_uncached_sampler_match_per_pixel_sampling() {
    // Clean data across a 2x2 block grid, non-square output grid that runs past the raster.
    let blocks: Vec<DecodedBand> = (0..4u32)
        .map(|k| {
            f32_band(32, 32, move |x, y| {
                pattern(x + 32 * (k % 2), y + 32 * (k / 2))
            })
        })
        .collect();
    let refs: Vec<Option<&DecodedBand>> = blocks.iter().map(Some).collect();
    let src = BandSource::new(64, 64, 32, 32, 0, 0, 2, 2, &refs);
    let (w, h) = (40usize, 23usize);
    let us: Vec<f32> = (0..w).map(|i| (i as f32 + 0.5) * 1.62 - 1.5).collect();
    let vs: Vec<f32> = (0..h).map(|i| (i as f32 + 0.5) * 2.7 + 0.2).collect();
    let mut u_map = Vec::new();
    let mut v_map = Vec::new();
    for &v in &vs {
        for &u in &us {
            u_map.push(u);
            v_map.push(v);
        }
    }
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ] {
        let grid = WidenedSampler::with_grid(mode, 1.62, 2.7, us.clone(), vs.clone()).unwrap();
        let uncached = WidenedSampler::new_uncached(mode, 1.62, 2.7);
        for i in 0..w * h {
            let want = sample_kernel_widened(&src, u_map[i], v_map[i], 1.62, 2.7, mode);
            let g = grid.grid_plane(&src).unwrap()[i];
            let c = uncached.sample(&src, u_map[i], v_map[i]);
            for got in [g, c] {
                assert!(
                    (want.is_nan() && got.is_nan()) || (got - want).abs() < 1e-2,
                    "{mode:?} pixel {i}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn upsampling_keeps_the_fixed_kernels() {
    let b = f32_band(16, 16, pattern);
    let blks = [Some(&b)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blks);
    for &(u, v) in &[(5.3f32, 6.7f32), (8.0, 8.5)] {
        assert_eq!(
            sample_general_scaled(&src, u, v, 0.5, 0.5, ResampleMode::Bilinear),
            sample_bilinear::<false>(&src, u, v)
        );
        assert_eq!(
            sample_general_scaled(&src, u, v, 1.02, 0.7, ResampleMode::Cubic),
            sample_cubic(&src, u, v)
        );
    }
}

#[test]
fn widened_plane_separable_ignores_far_out_of_range_coords_with_nodata() {
    // Out-of-range coordinates (e.g. low-zoom tile over a small COG) must not inflate the
    // separable tap span or overflow i32 when no_nodata is false.
    let mut b = f32_band(16, 16, |x, _| if x == 0 { f32::NAN } else { 7.0 });
    b.stats.no_nodata = false;
    let blks = [Some(&b)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blks);
    let us = [-1e9f32, -500_000.0, 4.5, 1e9];
    let vs = [-1e9f32, 4.5, 1e9];
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ] {
        let plane = widened_plane_separable(&us, &vs, &src, mode, 2.0, 2.0);
        assert_eq!(plane.len(), us.len() * vs.len());
        for (py, &v) in vs.iter().enumerate() {
            for (px, &u) in us.iter().enumerate() {
                let got = plane[py * us.len() + px];
                let want = sample_kernel_widened(&src, u, v, 2.0, 2.0, mode);
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "{mode:?} ({px},{py}): expected NaN, got {got}"
                    );
                } else {
                    assert!(
                        (got - want).abs() < 1e-4,
                        "{mode:?} ({px},{py}): {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn lanczos3_lut_matches_exact_sinc_within_2e_6() {
    for i in 0..=30_000 {
        let ax = i as f32 * 0.0001;
        let got = lanczos3_lut(ax);
        let want = if ax < 1e-6 {
            1.0
        } else if ax >= 3.0 {
            0.0
        } else {
            let px = std::f64::consts::PI * ax as f64;
            let px3 = px / 3.0;
            ((px.sin() / px) * (px3.sin() / px3)) as f32
        };
        assert!(
            (got - want).abs() < 2e-6,
            "lanczos3_lut({ax}) = {got} vs exact {want} (err={})",
            (got - want).abs()
        );
    }
}

#[test]
fn rgb_separable_stream_clean_matches_per_pixel_lanczos() {
    use super::super::{OutputFormat, RgbStyle, render_rgb_bands, sample_general_scaled};
    let b0 = f32_band(96, 96, |x, y| ((x * 7 + y * 13) % 256) as f32);
    let b1 = f32_band(96, 96, |x, y| ((x * 11 + y * 5) % 256) as f32);
    let b2 = f32_band(96, 96, |x, y| ((x * 3 + y * 17) % 256) as f32);
    let (r0, r1, r2) = ([Some(&b0)], [Some(&b1)], [Some(&b2)]);
    let srcs = [
        BandSource::new(96, 96, 96, 96, 0, 0, 1, 1, &r0),
        BandSource::new(96, 96, 96, 96, 0, 0, 1, 1, &r1),
        BandSource::new(96, 96, 96, 96, 0, 0, 1, 1, &r2),
    ];
    for (mode, scale) in [
        (ResampleMode::Lanczos, 0.85f32),
        (ResampleMode::Lanczos, 1.75f32),
        (ResampleMode::Cubic, 0.9f32),
        (ResampleMode::CubicSpline, 1.5f32),
    ] {
        let mut u = Box::new([0.0f32; 32]);
        let mut v = Box::new([0.0f32; 32]);
        for i in 0..32 {
            u[i] = 8.3 + i as f32 * scale;
            v[i] = 7.7 + i as f32 * scale;
        }
        let fixed_cubic = mode == ResampleMode::Cubic && !kernel_widens(mode, scale, scale);
        let cols = AxisTapTable::build(mode, &u[..], scale, 96, 0, fixed_cubic);
        let rows = AxisTapTable::build(mode, &v[..], scale, 96, 0, fixed_cubic);
        widened_rgb_separable_stream_clean(
            &u,
            &v,
            &srcs,
            SeparableTables {
                mode,
                scale_x: scale,
                scale_y: scale,
                cols: &cols,
                rows: &rows,
            },
            |py, rr, rg, rb| {
                for px in 0..32 {
                    for (b, got) in [rr[px], rg[px], rb[px]].into_iter().enumerate() {
                        let want =
                            sample_general_scaled(&srcs[b], u[px], v[py], scale, scale, mode);
                        assert!(
                            (got - want).abs() < 1e-3,
                            "{mode:?} s={scale} b={b} ({px},{py}): stream={got} vs scalar={want}"
                        );
                    }
                }
            },
        );
        // Smoke-test clean JPEG + PNG through render_rgb_bands.
        let plan = CoordPlan::Separable1D {
            origin: Default::default(),
            u,
            v,
            src_min_col: 0,
            src_max_col: 95,
            src_min_row: 0,
            src_max_row: 95,
            all_in_bounds: true,
        };
        let formats: &[OutputFormat] = &[
            #[cfg(any(
                all(feature = "mozjpeg", not(target_arch = "wasm32")),
                feature = "jpeg-encode"
            ))]
            OutputFormat::Jpeg { quality: 85 },
            OutputFormat::Png,
        ];
        for &fmt in formats {
            let bytes = render_rgb_bands(
                &plan,
                &srcs,
                &RgbStyle {
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                    resample: mode,
                    format: fmt,
                },
            );
            assert!(!bytes.is_empty());
        }
    }
}

#[test]
fn wide_scratch_trims_all_oversized_fields_1686() {
    WIDE_SCRATCH.with(|cell| {
        {
            let mut guard = WideScratchGuard(cell.borrow_mut());
            let sc = &mut *guard.0;
            sc.hs.reserve(100_000);
            sc.hw.reserve(100_000);
            sc.seg.reserve(32_000);
            sc.tags.reserve(4_096);
            sc.wrow.reserve(32_000);
            sc.col_ok.reserve(32_000);
            sc.row_ok.reserve(32_000);
            assert!(sc.retained_bytes() > 512 * 1024);
        }
        assert_eq!(cell.borrow().retained_bytes(), 0);
    });
}

#[test]
fn widened_f64_tiers_and_finish_precision_2096() {
    // 1) widened_finish::<f64> must evaluate the 0.5 threshold in f64 (not narrowed to f32).
    let below_half = 0.5_f64 - 1e-10;
    assert!(
        widened_finish(
            ResampleMode::Bilinear,
            5.0_f64,
            below_half,
            1.0,
            1.0,
            || false
        )
        .unwrap()
        .is_nan()
    );
    assert!(
        widened_finish(ResampleMode::Lanczos, 5.0_f64, below_half, 1.0, 1.0, || {
            false
        })
        .is_none()
    );
    assert_eq!(
        widened_finish(ResampleMode::Bilinear, 5.0_f64, 0.5_f64, 1.0, 1.0, || true),
        Some(10.0)
    );
    assert_eq!(
        widened_finish(ResampleMode::Lanczos, 5.0_f64, 0.5_f64, 1.0, 1.0, || false),
        Some(10.0)
    );

    // 2) Exercise all three stack buffer tiers (<=8, <=24, >24), anisotropic scale, and an f64
    // coordinate (4.0 + 2^-23, which collapses to 4.0 in f32 since ULP(4.0f32) = 2^-21) on a wide-value band.
    let (w, h) = (48usize, 48usize);
    let vals: Vec<f64> = (0..w * h)
        .map(|idx| 16_777_216.0_f64 + (idx % w) as f64 * 1.25 + (idx / w) as f64 * 0.5)
        .collect();
    let band = DecodedBand {
        width: w as u32,
        height: h as u32,
        data: BandData::F64(vals.into_boxed_slice()),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 16_777_216.0,
            max: 16_777_300.0,
        },
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(w as u32, h as u32, w as u32, h as u32, 0, 0, 1, 1, &blocks);

    let u_sub_f32 = 4.0_f64 + 2.0_f64.powi(-23);
    assert_eq!(u_sub_f32 as f32, 4.0_f32);
    let cases = [
        // (mode, u, v, scale_x, scale_y) covering need <= 8, <= 24, > 24 + anisotropic
        (ResampleMode::Bilinear, u_sub_f32, 5.25, 2.0_f32, 2.0_f32),
        (ResampleMode::Cubic, 12.3, 14.7, 3.0_f32, 5.0_f32),
        (ResampleMode::Lanczos, 23.4, 24.6, 5.0_f32, 5.0_f32),
    ];
    let ref_sample = |mode: ResampleMode, u: f64, v: f64, sx: f32, sy: f32| -> f64 {
        let axis = |c: f64, s: f32| -> (i32, Vec<f64>) {
            let s = widened_scale(mode, s) as f64;
            let r = conv_kernel_radius(mode) as f64 * s;
            let start = (c - r).floor() as i32 + 1;
            let stop = (c + r).ceil() as i32 - 1;
            let ws = (start..=stop)
                .map(|j| conv_kernel_weight(mode, (j as f64 - c) / s))
                .collect();
            (start, ws)
        };
        let (x0, wx) = axis(u, sx);
        let (y0, wy) = axis(v, sy);
        let (mut sum, mut wsum) = (0.0_f64, 0.0_f64);
        for (j, &wyj) in wy.iter().enumerate() {
            for (i, &wxi) in wx.iter().enumerate() {
                let s = src.sample_f64_checked(x0 + i as i32, y0 + j as i32);
                if !s.is_nan() {
                    sum += s * wxi * wyj;
                    wsum += wxi * wyj;
                }
            }
        }
        sum / wsum
    };
    assert!(
        (ref_sample(ResampleMode::Bilinear, u_sub_f32, 5.25, 2.0, 2.0)
            - ref_sample(
                ResampleMode::Bilinear,
                (u_sub_f32 as f32) as f64,
                5.25,
                2.0,
                2.0
            ))
        .abs()
            > 1e-9,
        "sub-f32 coordinate shift must be observable in reference output"
    );
    for (mode, u, v, sx, sy) in cases {
        let got = sample_f64_kernel_widened(&src, u, v, sx, sy, mode);
        let want = ref_sample(mode, u, v, sx, sy);
        assert!(
            (got - want).abs() < 1e-12,
            "{mode:?} ({sx},{sy}): got={got} vs want={want}"
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn widened_padding_cannot_import_adjacent_nonfinite_samples() {
    // An integer-centered tent of radius r has 2r-1 taps. The next
    // column is outside support but read by the padded vector load.
    let mode = ResampleMode::Bilinear;
    for radius in [2, 4, 6, 8, 10] {
        let scale = radius as f32;
        for clean in [true, false] {
            let sample = |neighbor| {
                let mut band = f32_band(64, 32, |x, y| {
                    if x == 16 + radius {
                        neighbor
                    } else {
                        (x + y) as f32
                    }
                });
                band.stats.no_nodata = clean;
                let blocks = [Some(&band)];
                let src = BandSource::new(64, 32, 64, 32, 0, 0, 1, 1, &blocks);
                [
                    sample_kernel_widened(&src, 16., 16., scale, 2., mode),
                    WidenedSampler::new(mode, scale, 2.).sample(&src, 16., 16.),
                    widened_plane_separable(&[16., 17.], &[16.], &src, mode, scale, 2.)[0],
                ]
            };
            let expected = sample(17.);
            assert!(
                expected
                    .iter()
                    .all(|v| v.is_finite() && (*v - 32.).abs() < 1e-4)
            );
            for neighbor in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                assert_eq!(
                    sample(neighbor),
                    expected,
                    "radius={radius}, clean={clean}, neighbor={neighbor}"
                );
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn zero_weight_rows_are_inactive() {
    for taps in [4, 6, 8, 12, 16] {
        let mut weights = vec![0.0; taps];
        weights[1] = 1.0;
        let mut rows = vec![f32::INFINITY; taps * 65];
        rows[65..130].fill(42.);
        rows[130..195].fill(f32::NEG_INFINITY);
        rows[195..260].fill(f32::NAN);
        let mut out = [0.; 65];
        v_pass_clean(&rows, 65, taps, 0, &weights, &mut out);
        assert_eq!(out, [42.; 65]);
    }
}

/// Every CPU sampler of `src` at the grid `us` x `vs`, checked to agree, as one row-major plane.
fn all_samplers(
    src: &BandSource<'_>,
    us: &[f32],
    vs: &[f32],
    scale: (f32, f32),
    mode: ResampleMode,
) -> Vec<f32> {
    let (sx, sy) = scale;
    let plane = widened_plane_separable(us, vs, src, mode, sx, sy);
    let sampler = WidenedSampler::new(mode, sx, sy);
    for (i, &tile) in plane.iter().enumerate() {
        let (u, v) = (us[i % us.len()], vs[i / us.len()]);
        let f64_point =
            super::super::sample_f64_scaled(src, u.into(), v.into(), sx.into(), sy.into(), mode);
        for (name, got) in [
            ("point", sample_general_scaled(src, u, v, sx, sy, mode)),
            ("kernel", sample_kernel_widened(src, u, v, sx, sy, mode)),
            ("cached", sampler.sample(src, u, v)),
            ("f64", f64_point as f32),
        ] {
            assert!(
                (tile.is_nan() && got.is_nan()) || (tile - got).abs() < 1e-3,
                "{mode:?} {scale:?} pixel {i}: tile {tile}, {name} {got}"
            );
        }
    }
    plane
}

fn nodata_band(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
    f32_band(w, h, |x, y| {
        let v = f(x, y);
        if v == 0.0 { f32::NAN } else { v }
    })
}

#[test]
fn separable_cubic_falls_back_to_bilinear_at_raster_edges_3279() {
    let plane = |left: f32, right: f32| {
        let b = f32_band(2, 2, |x, _| if x == 0 { left } else { right });
        let blks = [Some(&b)];
        let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blks);
        all_samplers(
            &src,
            &[0.25, 0.75],
            &[0.0, 1.0],
            (0.5, 1.0),
            ResampleMode::Cubic,
        )
    };
    // GDAL 3.12.2 gives 60 and 160.
    assert_eq!(plane(10.0, 210.0), [60.0, 160.0, 60.0, 160.0]);
    // Premultiplied RGBA: [(240, 0, 0, 51), (0, 0, 240, 255)].
    let alpha = plane(51.0, 255.0)[0];
    let red = plane(240.0 * 51.0, 0.0)[0] / alpha;
    let blue = plane(0.0, 240.0 * 255.0)[0] / alpha;
    assert!((alpha - 102.0).abs() < 1e-3);
    assert!((red - 90.0).abs() < 1e-3 && (blue - 150.0).abs() < 1e-3);
}

#[test]
fn separable_cubic_matches_point_for_any_missing_tap_3279() {
    // One missing pixel at a time, including taps of tiny weight (u = 2.001).
    let us = [0.0, 0.25, 2.001, 2.5, 3.0, 4.75, 5.0];
    for hole in 0..36 {
        let b = f32_band(6, 6, |x, y| {
            if y * 6 + x == hole {
                f32::NAN
            } else {
                pattern(x, y)
            }
        });
        let blks = [Some(&b)];
        let src = BandSource::new(6, 6, 6, 6, 0, 0, 1, 1, &blks);
        all_samplers(&src, &us, &us, (0.5, 0.5), ResampleMode::Cubic);
    }
}

#[test]
fn interior_lanczos_accepts_exactly_half_its_weight_3279() {
    let b = nodata_band(6, 6, |x, _| [0.0, 0.0, 0.0, 50.0, 150.0, 50.0][x as usize]);
    let blks = [Some(&b)];
    let src = BandSource::new(6, 6, 6, 6, 0, 0, 1, 1, &blks);
    let out = all_samplers(&src, &[2.5], &[2.0], (1.0, 1.0), ResampleMode::Lanczos);
    // GDAL 3.12.2 and NumPy.
    assert!((out[0] - 22.826_087).abs() < 1e-3, "{}", out[0]);
}

#[test]
fn widened_exact_half_follows_the_centre_pixel_like_gdal_3279() {
    let mask = |bits: u32| {
        nodata_band(3, 3, move |x, y| {
            if bits >> (8 - (y * 3 + x)) & 1 == 1 {
                100.0
            } else {
                0.0
            }
        })
    };
    let (axis, scale) = ([0.5f32, 1.7], (1.2f32, 1.2f32));
    let render = |bits, mode| {
        let b = mask(bits);
        let blks = [Some(&b)];
        let src = BandSource::new(3, 3, 3, 3, 0, 0, 1, 1, &blks);
        all_samplers(&src, &axis, &axis, scale, mode)
    };
    // Row-major output index of pixels (0, 1), (0, 1) and (1, 0).
    let bilinear = render(0b011_011_011, ResampleMode::Bilinear)[2];
    assert!((bilinear - 100.0).abs() < 1e-3, "{bilinear}");
    let cubic = render(0b110_101_101, ResampleMode::Cubic)[2];
    assert!(cubic.is_nan(), "{cubic}");
    let lanczos = render(0b110_101_001, ResampleMode::Lanczos)[1];
    assert!((lanczos - 100.0).abs() < 1e-3, "{lanczos}");
    // The samplers agree on every mask, whichever way the ties fall.
    for bits in 0..512 {
        for mode in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::CubicSpline,
            ResampleMode::Lanczos,
        ] {
            render(bits, mode);
        }
    }
}

#[test]
fn fixed_cubic_tiny_outer_tap_nodata_matches_point_3279() {
    // Nonlinear source so cubic and bilinear differ substantially at (2 + 1/4096, 2.25).
    // At fractional offset 1/4096, cubic_weights has a nonzero rightmost tap (~-2.98e-8),
    // so a missing outer tap at col 4 must trigger bilinear fallback on both tile and point paths.
    let val = |c: u32, r: u32| {
        let cf = c as f32 + 1.0;
        let rf = r as f32 + 1.0;
        cf * cf * 10.0 + rf * rf * 50.0
    };
    let clean_blk = f32_band(6, 6, val);
    let clean_blks = [Some(&clean_blk)];
    let clean_src = BandSource::new(6, 6, 6, 6, 0, 0, 1, 1, &clean_blks);
    let blk = nodata_band(6, 6, |c, r| if c == 4 { 0.0 } else { val(c, r) });
    let blks = [Some(&blk)];
    let src = BandSource::new(6, 6, 6, 6, 0, 0, 1, 1, &blks);

    let (u, v) = (2.0 + 1.0 / 4096.0, 2.25);
    let clean_cubic = crate::sample_general(&clean_src, u, v, ResampleMode::Cubic);
    let bilinear = crate::sample_general(&src, u, v, ResampleMode::Bilinear);
    assert!(
        (clean_cubic - bilinear).abs() > 1.0,
        "fixture must distinguish cubic ({clean_cubic}) from bilinear ({bilinear})"
    );
    let out = all_samplers(&src, &[u, 2.5], &[v, 2.75], (1.0, 1.0), ResampleMode::Cubic);
    assert!(
        (out[0] - bilinear).abs() < 1e-4,
        "cubic with missing 1/4096 outer tap must fall back to bilinear: got {}, bilinear={bilinear}",
        out[0]
    );

    // Anisotropic widened cubic (sx = 1.0, sy = 2.0): must keep conv_kernel_weight on both axes
    // so separable and point agree even when tap (4, 4) holds +Inf.
    let inf_blk = f32_band(9, 9, |c, r| {
        if c == 4 && r == 4 {
            f32::INFINITY
        } else {
            val(c, r)
        }
    });
    let inf_blks = [Some(&inf_blk)];
    let inf_src = BandSource::new(9, 9, 9, 9, 0, 0, 1, 1, &inf_blks);
    let aniso_tile =
        widened_plane_separable(&[u], &[4.0], &inf_src, ResampleMode::Cubic, 1.0, 2.0)[0];
    let aniso_pt = sample_kernel_widened(&inf_src, u, 4.0, 1.0, 2.0, ResampleMode::Cubic);
    assert!(
        aniso_pt.is_finite() && (aniso_tile - aniso_pt).abs() < 1e-3,
        "aniso tile={aniso_tile} pt={aniso_pt}"
    );
}

#[test]
fn widened_bilinear_near_tol_boundary_matches_independent_tap_distance_3279() {
    // At u = 4.4999876, sx = 2.5, valid cols {2, 3, 5}, invalid {4, 6}:
    // independent `(j as f32 - c) * inv` places valid_share inside the 1e-6 tie band around 0.5,
    // so the invalid centre col 4 rejects the pixel across every CPU sampler (matching WGSL).
    let blk = nodata_band(
        8,
        4,
        |c, _r| if matches!(c, 2 | 3 | 5) { 100.0 } else { 0.0 },
    );
    let blks = [Some(&blk)];
    let src = BandSource::new(8, 4, 8, 4, 0, 0, 1, 1, &blks);

    let (u, v, sx, sy, mode) = (
        4.499_987_6_f32,
        1.0_f32,
        2.5_f32,
        1.0_f32,
        ResampleMode::Bilinear,
    );
    let tile = widened_plane_separable(&[u], &[v], &src, mode, sx, sy)[0];
    let sampler = WidenedSampler::new(mode, sx, sy);
    for (name, got) in [
        ("tile", tile),
        ("point", sample_general_scaled(&src, u, v, sx, sy, mode)),
        ("kernel", sample_kernel_widened(&src, u, v, sx, sy, mode)),
        ("cached", sampler.sample(&src, u, v)),
    ] {
        assert!(
            got.is_nan(),
            "{name}: expected nodata at tie boundary (invalid centre col 4), got {got}"
        );
    }
}
