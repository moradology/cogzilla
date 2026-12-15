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
