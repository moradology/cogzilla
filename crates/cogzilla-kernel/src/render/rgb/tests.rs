use super::*;

#[test]
fn lupton_preserves_hue_ratios_without_bright_channel_clipping() {
    let p = LuptonParams {
        q: 8.0,
        stretch: 2000.0,
        minimum: [100.0, 100.0, 100.0],
    };
    let bright = lupton_rgb_f32(15_100.0, 10_100.0, 5_100.0, &p);
    assert!(
        bright[0] > bright[1] && bright[1] > bright[2],
        "bright={bright:?}"
    );
    let ratio_rg = bright[0] / bright[1];
    assert!(
        (ratio_rg - 1.5).abs() < 0.03,
        "expected 3:2 ratio, got {ratio_rg} ({bright:?})"
    );
    let ratio_rb = bright[0] / bright[2];
    assert!(
        (ratio_rb - 3.0).abs() < 0.06,
        "expected 3:1 ratio, got {ratio_rb} ({bright:?})"
    );

    let dark = lupton_rgb_f32(300.0, 200.0, 150.0, &p);
    assert!(
        dark[0] >= 10.0 && dark[0] > dark[1] && dark[1] > dark[2],
        "dark={dark:?}"
    );

    assert_eq!(lupton_rgb_u8(50.0, 100.0, 20.0, &p), [0, 0, 0]);
}

#[test]
fn lupton_matches_the_asinh_formula_and_is_black_where_intensity_is_not_finite() {
    let p = LuptonParams {
        q: 8.0,
        stretch: 0.5,
        minimum: [0.1, 0.0, 0.2],
    };
    // Lupton et al. (2004): x' = x * asinh(Q I / s) / (Q I), I the mean, scaled down by the max past 1.
    let oracle = |rgb: [f64; 3]| {
        let x: [f64; 3] = std::array::from_fn(|c| (rgb[c] - f64::from(p.minimum[c])).max(0.0));
        let i = (x[0] + x[1] + x[2]) / 3.0;
        let k = (8.0 * i / 0.5).asinh() / (8.0 * i);
        let m = x.iter().map(|v| v * k).fold(1.0, f64::max);
        x.map(|v| (v * k / m * 255.0).round())
    };
    for rgb in [
        [0.3, 0.2, 0.25],
        [5.0, 1.0, 0.2],
        [0.11, 0.0, 0.2],
        [1e30, 2e30, 3e30],
    ] {
        assert_eq!(lupton_rgb_f64(rgb, &p), oracle(rgb), "{rgb:?}");
    }
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for rgb in [
        [0.0, 0.0, 0.2],
        [inf; 3],
        [inf, 1.0, 1.0],
        [inf, -inf, 1.0],
        [nan, inf, -inf],
        [1e308; 3],
    ] {
        assert_eq!(lupton_rgb_f64(rgb, &p), [0.0; 3], "{rgb:?}");
    }
    // A negative infinity, or a NaN, is under the pedestal as far as the clamp to 0 goes.
    for rgb in [[-inf, 1.0, 1.0], [nan, 1.0, 1.0]] {
        assert_eq!(lupton_rgb_f64(rgb, &p), oracle([0.0, 1.0, 1.0]), "{rgb:?}");
    }
}

#[test]
#[allow(clippy::manual_is_multiple_of)] // keep MSRV 1.88 compatible
fn fused_nonclean_rgb_matches_scalar_reference_nearest_and_bilinear() {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_proj::GridPlan;

    // 2x2 grid of 16x16 F32 blocks (IFD 30x29 so edge blocks have partial dims)
    let make_block = |seed: f32, bx: u32, by: u32, w: u32, h: u32, inject_nan: bool| {
        let mut slab = AlignedF32Slab::new_uninit(16 * 16);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let gx = bx * 16 + x;
                let gy = by * 16 + y;
                let mut v = ((gx as f32 * 7.3 + gy as f32 * 13.1 + seed) % 200.0) + 10.0;
                if inject_nan && (gx + gy) % 11 == 0 {
                    v = f32::NAN;
                }
                slab.as_mut_slice()[(y * 16 + x) as usize] = v;
            }
        }
        DecodedBand {
            width: w,
            height: h,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: !inject_nan,
                min: 0.0,
                max: 250.0,
            },
        }
    };

    let r_blks = [
        make_block(0.0, 0, 0, 16, 16, true),
        make_block(0.0, 1, 0, 14, 16, false),
        make_block(0.0, 0, 1, 16, 13, false),
        make_block(0.0, 1, 1, 14, 13, true),
    ];
    let g_blks = [
        make_block(37.0, 0, 0, 16, 16, true),
        make_block(37.0, 1, 0, 14, 16, false),
        make_block(37.0, 0, 1, 16, 13, true),
        make_block(37.0, 1, 1, 14, 13, false),
    ];
    let b_blks = [
        make_block(91.0, 0, 0, 16, 16, false),
        make_block(91.0, 1, 0, 14, 16, false),
        make_block(91.0, 0, 1, 16, 13, false),
        make_block(91.0, 1, 1, 14, 13, true),
    ];
    let r_refs = [
        Some(&r_blks[0]),
        Some(&r_blks[1]),
        Some(&r_blks[2]),
        Some(&r_blks[3]),
    ];
    let g_refs = [
        Some(&g_blks[0]),
        Some(&g_blks[1]),
        Some(&g_blks[2]),
        Some(&g_blks[3]),
    ];
    let b_refs = [
        Some(&b_blks[0]),
        Some(&b_blks[1]),
        Some(&b_blks[2]),
        Some(&b_blks[3]),
    ];
    let srcs = [
        BandSource::new(30, 29, 16, 16, 0, 0, 2, 2, &r_refs),
        BandSource::new(30, 29, 16, 16, 0, 0, 2, 2, &g_refs),
        BandSource::new(30, 29, 16, 16, 0, 0, 2, 2, &b_refs),
    ];

    // Rotated Grid2D covering both in-bounds and out-of-bounds pixels
    let plan = CoordPlan::<64>::Grid2D(
        GridPlan::try_build(30, 29, |x, y| {
            let (fx, fy) = (x as f32 / 64.0, y as f32 / 64.0);
            (-2.0 + fx * 33.0 + fy * 1.5, -2.0 + fy * 32.0 - fx * 1.2)
        })
        .unwrap(),
    );
    let ramps = [RescaleSpec::new(0.0, 250.0); 3];
    let fill = [12.0, 34.0, 56.0];
    let strict = render_rgb_bands_strict(
        &plan,
        &srcs,
        &RgbStyle {
            rescale_min: [0.; 3],
            rescale_max: [250.; 3],
            format: OutputFormat::RawRgba,
            resample: ResampleMode::Nearest,
        },
    );

    for py in 0..64 {
        let mut got_nn = [0u8; 64 * 4];
        let mut ref_nn = [0u8; 64 * 4];
        sample_rgb_row_nonclean::<64, false>(&plan, py, &srcs, ramps, fill, &mut got_nn);
        for_each_pixel_in_row(&plan, py, |px, u, v| {
            let r = sample_val::<false, false>(&srcs[0], u, v);
            let g = sample_val::<false, false>(&srcs[1], u, v);
            let b = sample_val::<false, false>(&srcs[2], u, v);
            let valid = [r, g, b].into_iter().all(f32::is_finite);
            assert_eq!(strict[(py * 64 + px) * 4 + 3], if valid { 255 } else { 0 });
            write_rgb_nonclean_px(&mut ref_nn, px * 4, [r, g, b], ramps, fill);
        });
        assert_eq!(got_nn, ref_nn, "nearest mismatch on row {py}");

        let mut got_bi = [0u8; 64 * 4];
        let mut ref_bi = [0u8; 64 * 4];
        sample_rgb_row_nonclean::<64, true>(&plan, py, &srcs, ramps, fill, &mut got_bi);
        for_each_pixel_in_row(&plan, py, |px, u, v| {
            let r = sample_val::<true, false>(&srcs[0], u, v);
            let g = sample_val::<true, false>(&srcs[1], u, v);
            let b = sample_val::<true, false>(&srcs[2], u, v);
            write_rgb_nonclean_px(&mut ref_bi, px * 4, [r, g, b], ramps, fill);
        });
        assert_eq!(got_bi, ref_bi, "bilinear mismatch on row {py}");
    }
}

#[test]
fn sample_rgb_bilinear_row_clean_renders_two_row_partial_edge_block_via_fallback() {
    use cogzilla_codec::{BandData, BlockStats, DecodedBand};
    let tile_w = 8u32;
    let tile_h = 8u32;
    let width = 4u32;
    let height = 2u32;
    let elems = ((height - 1) * tile_w + width) as usize;
    let mut rgb = vec![0u8; elems * 3];
    for px in 0..elems {
        rgb[px * 3] = 10;
        rgb[px * 3 + 1] = 20;
        rgb[px * 3 + 2] = 30;
    }
    let shared: std::sync::Arc<[u8]> = std::sync::Arc::from(rgb);
    let clean_stats = BlockStats {
        min: 10.0,
        max: 30.0,
        all_nodata: false,
        no_nodata: true,
    };
    let b0 = DecodedBand {
        width,
        height,
        data: BandData::RgbU8Channel {
            rgb: shared.clone(),
            channel: 0,
            nodata: None,
        },
        stats: clean_stats,
    };
    let b1 = DecodedBand {
        width,
        height,
        data: BandData::RgbU8Channel {
            rgb: shared.clone(),
            channel: 1,
            nodata: None,
        },
        stats: clean_stats,
    };
    let b2 = DecodedBand {
        width,
        height,
        data: BandData::RgbU8Channel {
            rgb: shared,
            channel: 2,
            nodata: None,
        },
        stats: clean_stats,
    };
    let s0 = [Some(&b0)];
    let s1 = [Some(&b1)];
    let s2 = [Some(&b2)];
    let srcs = [
        BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &s0).unwrap(),
        BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &s1).unwrap(),
        BandSource::try_new(width, height, tile_w, tile_h, 0, 0, 1, 1, &s2).unwrap(),
    ];
    let plan = CoordPlan::Separable1D {
        origin: Default::default(),
        u: Box::new([0.25, 1.25, 2.25, 2.75]),
        v: Box::new([0.5, 0.5, 0.5, 0.5]),
        src_min_col: 0,
        src_max_col: 3,
        src_min_row: 0,
        src_max_row: 1,
        all_in_bounds: true,
    };
    let mut out = [0u8; 4 * 3];
    sample_rgb_bilinear_row_clean::<4>(&plan, 0, &srcs, [RescaleSpec::new(0., 255.); 3], &mut out);
    assert_eq!(out, [10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30]);
}

#[test]
#[should_panic(expected = "bilinear_rgb_single_block_row precondition violated")]
fn bilinear_rgb_single_block_row_panics_on_short_output() {
    let u = [0.5f32; 4];
    let v = [0.5f32; 4];
    let plane = [10u8; 16];
    let mut short_out = [0u8; 4 * 3 - 1];
    bilinear_rgb_single_block_row::<4, _, _>(
        &u,
        &v,
        &plane,
        &plane,
        &plane,
        0,
        0,
        4,
        [cogzilla_raster::RescaleSpec::new(0., 255.); 3],
        &mut short_out,
        |x| x as f32,
    );
}

mod infinities {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

    use super::*;

    const W: usize = 16;
    const N: usize = 8;
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
    /// The odd source pixel, in the first of the 8-pixel blocks when the source is split.
    const ODD: (usize, usize) = (5, 5);

    /// Three `W x W` planes cut into `block`-pixel blocks, with decoder-style stats: only NaN is
    /// missing, and an infinity is an extremum.
    fn blocks(planes: &[Vec<f32>; 3], block: usize) -> [Vec<DecodedBand>; 3] {
        planes.each_ref().map(|plane| {
            let grid = W / block;
            (0..grid * grid)
                .map(|i| {
                    let (bx, by) = (i % grid * block, i / grid * block);
                    let values: Vec<f32> = (0..block * block)
                        .map(|p| plane[(by + p / block) * W + bx + p % block])
                        .collect();
                    let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
                    slab.as_mut_slice().copy_from_slice(&values);
                    let valid = || values.iter().copied().filter(|v| !v.is_nan());
                    DecodedBand {
                        width: block as u32,
                        height: block as u32,
                        data: BandData::F32(slab),
                        stats: BlockStats {
                            all_nodata: false,
                            no_nodata: valid().count() == values.len(),
                            min: valid().fold(INF, f32::min),
                            max: valid().fold(-INF, f32::max),
                        },
                    }
                })
                .collect()
        })
    }

    /// A smooth ramp per band with `odd` at [`ODD`] and, if asked, a NaN far away from it.
    fn planes(odd: [f32; 3], far_nan: bool) -> [Vec<f32>; 3] {
        std::array::from_fn(|b| {
            let mut plane: Vec<f32> = (0..W * W)
                .map(|i| 20.0 + (i % W * 5 + i / W * 7 + b * 11) as f32)
                .collect();
            plane[ODD.1 * W + ODD.0] = odd[b];
            if far_nan {
                plane[W * W - 1] = NAN;
            }
            plane
        })
    }

    fn plan(exact: bool, start: f32, step: f32) -> CoordPlan<N> {
        let at = |i: usize| start + i as f32 * step;
        if exact {
            CoordPlan::Exact2D {
                origin: Default::default(),
                u: (0..N * N).map(|i| at(i % N)).collect(),
                v: (0..N * N).map(|i| at(i / N)).collect(),
                src_min_col: 0,
                src_max_col: W as i32 - 1,
                src_min_row: 0,
                src_max_row: W as i32 - 1,
                all_in_bounds: true,
            }
        } else {
            CoordPlan::Separable1D {
                origin: Default::default(),
                u: Box::new(std::array::from_fn(at)),
                v: Box::new(std::array::from_fn(at)),
                src_min_col: 0,
                src_max_col: W as i32 - 1,
                src_min_row: 0,
                src_max_row: W as i32 - 1,
                all_in_bounds: true,
            }
        }
    }

    type Render = fn(&CoordPlan<N>, &[BandSource<'_>; 3], &RgbStyle) -> Bytes;

    fn pixels(
        render: Render,
        plan: &CoordPlan<N>,
        planes: &[Vec<f32>; 3],
        block: usize,
        resample: ResampleMode,
        format: OutputFormat,
    ) -> Vec<[u8; 4]> {
        let blocks = blocks(planes, block);
        let refs = blocks
            .each_ref()
            .map(|band| band.iter().map(Some).collect::<Vec<_>>());
        let (w, b, grid) = (W as u32, block as u32, (W / block) as u32);
        let srcs = refs
            .each_ref()
            .map(|refs| BandSource::new(w, w, b, b, 0, 0, grid, grid, refs));
        let style = RgbStyle {
            // A minimum below zero tells a zero *sample* from a zero *byte*.
            rescale_min: [-51.0; 3],
            rescale_max: [204.0; 3],
            resample,
            format,
        };
        let out = render(plan, &srcs, &style);
        let rgba = if matches!(format, OutputFormat::Png) {
            cogzilla_codec::png::decode_png_rgba(&out)
                .unwrap()
                .2
                .to_vec()
        } else {
            out.to_vec()
        };
        assert_eq!(rgba.len(), N * N * 4);
        rgba.chunks_exact(4)
            .map(|px| px.try_into().unwrap())
            .collect()
    }

    const MIXES: [[f32; 3]; 8] = [
        [INF; 3],
        [-INF; 3],
        [NAN, INF, -INF],
        [INF, NAN, NAN],
        [INF, -INF, INF],
        [INF, 100.0, 50.0],
        [60.0, -INF, INF],
        [NAN, 90.0, -INF],
    ];

    /// Nearest: an infinite band is drawn exactly like a NaN one, in one band or in all, and
    /// whether or not the source has a NaN that keeps it off the clean samplers (#3510).
    #[test]
    fn nearest_draws_infinity_like_nan() {
        let mut wrong = Vec::new();
        for odd in MIXES {
            let as_nan = odd.map(|v| if v.is_finite() { v } else { NAN });
            for (far_nan, exact, block) in [
                (false, false, W),
                (false, true, W),
                (false, false, 8),
                (true, false, W),
                (true, true, 8),
            ] {
                let plan = plan(exact, 2.0, 1.0);
                for format in [OutputFormat::Png, OutputFormat::RawRgba] {
                    let draw = |odd| {
                        pixels(
                            render_rgb_bands,
                            &plan,
                            &planes(odd, far_nan),
                            block,
                            ResampleMode::Nearest,
                            format,
                        )
                    };
                    let (got, want) = (draw(odd), draw(as_nan));
                    let at = (ODD.1 - 2) * N + ODD.0 - 2;
                    let expected = if odd.iter().any(|v| v.is_finite()) {
                        let [r, g, b] =
                            as_nan.map(|v| (if v.is_nan() { 0.0 } else { v } + 51.0) as u8);
                        [r, g, b, 255]
                    } else {
                        [0; 4]
                    };
                    if got != want || got[at] != expected {
                        wrong.push(format!(
                            "{odd:?} {format:?} far_nan={far_nan} exact={exact} block={block}: \
                             got {:?}, want {expected:?}",
                            got[at]
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}\n{}", wrong.len(), wrong.join("\n"));
    }

    const INTERPOLATED: [ResampleMode; 4] = [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
    ];

    /// Whether output pixel `i` gives [`ODD`] a weight other than zero.
    fn touches_odd(mode: ResampleMode, start: f32, step: f32, i: usize) -> bool {
        let near = |p: usize, odd: usize| {
            let d = (start + p as f32 * step - odd as f32).abs();
            // All but the spline weigh zero at every whole offset except 0.
            if d.fract() == 0.0 && mode != ResampleMode::CubicSpline {
                d == 0.0
            } else {
                d < f32::from(mode.convolution_radius())
            }
        };
        near(i % N, ODD.0) && near(i / N, ODD.1)
    }

    /// Interpolation: a band whose blend takes in an infinity is missing there, and every other
    /// pixel keeps the bytes it has without the infinity (#3510).
    #[test]
    fn interpolated_infinity_is_missing_and_leaves_finite_neighborhoods_alone() {
        let mut wrong = Vec::new();
        for mode in INTERPOLATED {
            for (start, step) in [(2.3, 1.0), (3.25, 0.5), (3.0, 1.0)] {
                for (far_nan, exact, block) in [
                    (false, false, W),
                    (false, true, W),
                    (false, false, 8),
                    (false, true, 8),
                    (true, false, W),
                    (true, true, W),
                    (true, true, 8),
                ] {
                    let plan = plan(exact, start, step);
                    for odd in [[INF; 3], [-INF; 3], [INF, -INF, NAN], [INF, 77.0, 88.0]] {
                        let draw = |odd| {
                            pixels(
                                render_rgb_bands,
                                &plan,
                                &planes(odd, far_nan),
                                block,
                                mode,
                                OutputFormat::Png,
                            )
                        };
                        let finite = odd.map(|v| if v.is_finite() { v } else { 99.0 });
                        let (got, plain) = (draw(odd), draw(finite));
                        for (i, (got, plain)) in got.iter().zip(&plain).enumerate() {
                            let touched = touches_odd(mode, start, step, i);
                            // A NaN among the taps may leave the rest enough weight to be drawn.
                            let ok = if !touched {
                                got == plain
                            } else if odd[1].is_finite() {
                                got[0] == 51 && got[1..] == plain[1..]
                            } else if odd[2].is_nan() {
                                got[..2] == [51; 2] || *got == [0; 4]
                            } else {
                                *got == [0; 4]
                            };
                            if !ok {
                                wrong.push(format!(
                                    "{mode:?} {odd:?} start={start} step={step} \
                                     far_nan={far_nan} exact={exact} block={block} px={i} \
                                     touched={touched}: got {got:?}, without {plain:?}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{}\n{}",
            wrong.len(),
            wrong[..wrong.len().min(40)].join("\n")
        );
    }

    /// The strict renderer drops the whole pixel for one infinite band, on a source that is clean
    /// apart from it too (#3510).
    #[test]
    fn strict_rgb_drops_a_pixel_with_any_infinite_band() {
        let at = (ODD.1 - 2) * N + ODD.0 - 2;
        for odd in MIXES {
            for far_nan in [false, true] {
                let got = pixels(
                    render_rgb_bands_strict,
                    &plan(false, 2.0, 1.0),
                    &planes(odd, far_nan),
                    W,
                    ResampleMode::Nearest,
                    OutputFormat::Png,
                );
                assert_eq!(got[at], [0; 4], "{odd:?} far_nan={far_nan}");
                assert_eq!(got.iter().filter(|px| px[3] == 0).count(), 1);
            }
        }
    }

    /// Strict interpolation drops the pixels that blend an infinite band. A finite pixel beside
    /// the infinity, which gives it zero weight at a whole offset, stays valid (#3510).
    #[test]
    fn strict_interpolation_drops_only_pixels_that_blend_an_infinity() {
        for mode in INTERPOLATED {
            for (start, step) in [(2.3, 1.0), (3.0, 0.5), (3.0, 1.0)] {
                for odd in MIXES {
                    for (far_nan, exact, block) in [
                        (false, false, W),
                        (false, true, W),
                        (false, false, 8),
                        (false, true, 8),
                        (true, false, W),
                        (true, true, W),
                        (true, false, 8),
                    ] {
                        let plan = plan(exact, start, step);
                        let draw = |odd| {
                            pixels(
                                render_rgb_bands_strict,
                                &plan,
                                &planes(odd, far_nan),
                                block,
                                mode,
                                OutputFormat::Png,
                            )
                        };
                        let (got, plain) = (draw(odd), draw([99.0; 3]));
                        for (i, (got, plain)) in got.iter().zip(&plain).enumerate() {
                            assert_eq!(plain[3], 255);
                            let touched = touches_odd(mode, start, step, i);
                            let want = if touched { [0; 4] } else { *plain };
                            // Bytes may round apart where only one draw is on the clean sampler.
                            let same = got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 1);
                            assert!(
                                same && got[3] == want[3],
                                "{mode:?} {odd:?} start={start} step={step} far_nan={far_nan} \
                                 exact={exact} block={block} px={i}: got {got:?}, want {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
