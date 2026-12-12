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
#[allow(clippy::manual_is_multiple_of)] // keep MSRV 1.88 compatible
fn fused_nonclean_rgb_matches_scalar_reference_nearest_and_bilinear() {
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_proj::GRID_DIM;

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
    let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
    let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];
    for gy in 0..GRID_DIM {
        for gx in 0..GRID_DIM {
            let fx = gx as f32 / (GRID_DIM - 1) as f32;
            let fy = gy as f32 / (GRID_DIM - 1) as f32;
            grid_u[gy * GRID_DIM + gx] = -2.0 + fx * 33.0 + fy * 1.5;
            grid_v[gy * GRID_DIM + gx] = -2.0 + fy * 32.0 - fx * 1.2;
        }
    }
    let plan = CoordPlan::<64>::Grid2D {
        grid_u,
        grid_v,
        src_min_col: -2,
        src_max_col: 33,
        src_min_row: -4,
        src_max_row: 31,
        all_in_bounds: false,
    };
    let inv = [255.0 / 250.0; 3];
    let mins = [0.0; 3];
    let fill = [12.0, 34.0, 56.0];

    for py in 0..64 {
        let mut got_nn = [0u8; 64 * 4];
        let mut ref_nn = [0u8; 64 * 4];
        sample_rgb_row_nonclean::<64, false>(&plan, py, &srcs, inv, mins, fill, &mut got_nn);
        for_each_pixel_in_row(&plan, py, |px, u, v| {
            let r = sample_val::<false, false>(&srcs[0], u, v);
            let g = sample_val::<false, false>(&srcs[1], u, v);
            let b = sample_val::<false, false>(&srcs[2], u, v);
            write_rgb_nonclean_px(&mut ref_nn, px * 4, [r, g, b], inv, mins, fill);
        });
        assert_eq!(got_nn, ref_nn, "nearest mismatch on row {py}");

        let mut got_bi = [0u8; 64 * 4];
        let mut ref_bi = [0u8; 64 * 4];
        sample_rgb_row_nonclean::<64, true>(&plan, py, &srcs, inv, mins, fill, &mut got_bi);
        for_each_pixel_in_row(&plan, py, |px, u, v| {
            let r = sample_val::<true, false>(&srcs[0], u, v);
            let g = sample_val::<true, false>(&srcs[1], u, v);
            let b = sample_val::<true, false>(&srcs[2], u, v);
            write_rgb_nonclean_px(&mut ref_bi, px * 4, [r, g, b], inv, mins, fill);
        });
        assert_eq!(got_bi, ref_bi, "bilinear mismatch on row {py}");
    }
}
