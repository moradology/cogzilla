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
    let (gu, gv) = separable_axes(&u_map, &v_map, w, h).expect("separable");
    assert_eq!((gu.len(), gv.len()), (w, h));
    let mut skewed = v_map.clone();
    skewed[w + 3] += 0.25;
    assert!(separable_axes(&u_map, &skewed, w, h).is_none());
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ] {
        let grid = WidenedSampler::with_grid(mode, 1.62, 2.7, gu.clone(), gv.clone()).unwrap();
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
        let cols = AxisTapTable::build(mode, &u[..], scale, 96, 0);
        let rows = AxisTapTable::build(mode, &v[..], scale, 96, 0);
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
    let below_half = 0.5_f64.next_down();
    assert!(
        widened_finish(ResampleMode::Bilinear, 5.0_f64, below_half, 1.0, 1.0)
            .unwrap()
            .is_nan()
    );
    assert!(widened_finish(ResampleMode::Lanczos, 5.0_f64, below_half, 1.0, 1.0).is_none());
    assert_eq!(
        widened_finish(ResampleMode::Bilinear, 5.0_f64, 0.5_f64, 1.0, 1.0),
        Some(10.0)
    );
    assert_eq!(
        widened_finish(ResampleMode::Lanczos, 5.0_f64, 0.5_f64, 1.0, 1.0),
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
