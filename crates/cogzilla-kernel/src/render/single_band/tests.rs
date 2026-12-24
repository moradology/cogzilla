use std::io::Read;
use std::sync::Arc;

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use flate2::read::ZlibDecoder;

use super::*;
use crate::colormap::ColormapName;
use crate::{DemAlgorithm, render_dem_algorithm, render_terrain_tile};

type MultiBlockCase<'a> = (
    &'static str,
    [Option<&'a DecodedBand>; 2],
    Option<f64>,
    Option<(f32, f32)>,
);

fn clean_stats(min: f32, max: f32) -> BlockStats {
    BlockStats {
        all_nodata: false,
        no_nodata: true,
        min,
        max,
    }
}

fn dirty_stats(min: f32, max: f32) -> BlockStats {
    BlockStats {
        all_nodata: false,
        no_nodata: false,
        min,
        max,
    }
}

fn all_nodata_stats() -> BlockStats {
    BlockStats {
        all_nodata: true,
        no_nodata: false,
        min: f32::NAN,
        max: f32::NAN,
    }
}

fn f32_band_strided(
    w: u32,
    h: u32,
    stride_w: u32,
    no_nodata: bool,
    f: impl Fn(u32, u32) -> f32,
) -> DecodedBand {
    let mut slab = AlignedF32Slab::filled((stride_w * h) as usize, f32::NAN);
    let dst = slab.as_mut_slice();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..h {
        for c in 0..w {
            let v = f(c, r);
            dst[(r * stride_w + c) as usize] = v;
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
            }
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: if no_nodata {
            clean_stats(min, max)
        } else {
            dirty_stats(min, max)
        },
    }
}

fn f32_band(w: u32, h: u32, no_nodata: bool, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
    f32_band_strided(w, h, w, no_nodata, f)
}

fn row_major<T>(w: u32, h: u32, f: impl Fn(u32, u32) -> T) -> Box<[T]> {
    (0..h)
        .flat_map(|r| (0..w).map(move |c| (c, r)))
        .map(|(c, r)| f(c, r))
        .collect()
}

fn u16_band(w: u32, h: u32, nodata: Option<u16>, f: impl Fn(u32, u32) -> u16) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: row_major(w, h, f),
            nodata,
        },
        stats: if nodata.is_none() {
            clean_stats(0.0, 65535.0)
        } else {
            dirty_stats(0.0, 65535.0)
        },
    }
}

fn u8_band(w: u32, h: u32, nodata: Option<u8>, f: impl Fn(u32, u32) -> u8) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U8 {
            data: row_major(w, h, f),
            nodata,
        },
        stats: if nodata.is_none() {
            clean_stats(0.0, 255.0)
        } else {
            dirty_stats(0.0, 255.0)
        },
    }
}

fn f64_band(w: u32, h: u32, no_nodata: bool, f: impl Fn(u32, u32) -> f64) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F64(row_major(w, h, f)),
        stats: if no_nodata {
            clean_stats(0.0, 1000.0)
        } else {
            dirty_stats(0.0, 1000.0)
        },
    }
}

fn i64_band(
    w: u32,
    h: u32,
    nodata: Option<i64>,
    valid: Option<Box<[u8]>>,
    f: impl Fn(u32, u32) -> i64,
) -> DecodedBand {
    let clean = nodata.is_none() && valid.is_none();
    DecodedBand {
        width: w,
        height: h,
        data: BandData::I64 {
            data: row_major(w, h, f),
            nodata,
            valid,
        },
        stats: if clean {
            clean_stats(-1000.0, 1000.0)
        } else {
            dirty_stats(-1000.0, 1000.0)
        },
    }
}

fn u64_band(w: u32, h: u32, nodata: Option<u64>, f: impl Fn(u32, u32) -> u64) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U64 {
            data: row_major(w, h, f),
            nodata,
            valid: None,
        },
        stats: if nodata.is_none() {
            clean_stats(0.0, 1000.0)
        } else {
            dirty_stats(0.0, 1000.0)
        },
    }
}

fn rgb_ch_band(
    w: u32,
    h: u32,
    channel: u8,
    nodata: Option<u8>,
    f: impl Fn(u32, u32) -> [u8; 3],
) -> DecodedBand {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for r in 0..h {
        for c in 0..w {
            rgb.extend_from_slice(&f(c, r));
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::RgbU8Channel {
            rgb: Arc::from(rgb.into_boxed_slice()),
            channel,
            nodata,
        },
        stats: if nodata.is_none() {
            clean_stats(0.0, 255.0)
        } else {
            dirty_stats(0.0, 255.0)
        },
    }
}

fn sep_plan<const N: usize>(
    u_fn: impl Fn(usize) -> f32,
    v_fn: impl Fn(usize) -> f32,
    bounds: (i32, i32, i32, i32),
    all_in_bounds: bool,
) -> CoordPlan<N> {
    CoordPlan::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(u_fn)),
        v: Box::new(std::array::from_fn(v_fn)),
        src_min_col: bounds.0,
        src_max_col: bounds.1,
        src_min_row: bounds.2,
        src_max_row: bounds.3,
        all_in_bounds,
    }
}

fn exact_plan<const N: usize>(
    uv_fn: impl Fn(usize, usize) -> (f32, f32),
    bounds: (i32, i32, i32, i32),
    all_in_bounds: bool,
) -> CoordPlan<N> {
    let mut u = Vec::with_capacity(N * N);
    let mut v = Vec::with_capacity(N * N);
    for py in 0..N {
        for px in 0..N {
            let (cu, cv) = uv_fn(px, py);
            u.push(cu);
            v.push(cv);
        }
    }
    CoordPlan::Exact2D {
        origin: Default::default(),
        u: u.into_boxed_slice(),
        v: v.into_boxed_slice(),
        src_min_col: bounds.0,
        src_max_col: bounds.1,
        src_min_row: bounds.2,
        src_max_row: bounds.3,
        all_in_bounds,
    }
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn assert_f32_slice_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else {
            assert!(
                !g.is_nan() && (g - w).abs() <= tol,
                "{label}[{i}]: got {g}, want {w} (tol {tol})"
            );
        }
    }
}

struct DecodedPng {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    plte: Option<Vec<u8>>,
    trns: Option<Vec<u8>>,
    pixels: Vec<u8>,
}

fn decode_png(bytes: &[u8]) -> DecodedPng {
    assert!(
        bytes.len() > 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "bad PNG signature"
    );
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut plte = None;
    let mut trns = None;
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data = &bytes[pos + 8..pos + 8 + len];
        match ctype {
            b"IHDR" => {
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                bit_depth = data[8];
                color_type = data[9];
            }
            b"PLTE" => plte = Some(data.to_vec()),
            b"tRNS" => trns = Some(data.to_vec()),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    let bpp: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => panic!("unexpected PNG color_type {other}"),
    };
    let mut raw = Vec::new();
    ZlibDecoder::new(idat.as_slice())
        .read_to_end(&mut raw)
        .unwrap();
    let row_bytes = (width as usize) * bpp;
    assert_eq!(raw.len(), (height as usize) * (1 + row_bytes));
    let mut pixels = Vec::with_capacity((height as usize) * row_bytes);
    for y in 0..height as usize {
        let row = &raw[y * (1 + row_bytes)..(y + 1) * (1 + row_bytes)];
        let filter = row[0];
        let start = pixels.len();
        match filter {
            0 => pixels.extend_from_slice(&row[1..]),
            1 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { pixels[start + i - bpp] } else { 0 };
                    pixels.push(row[1 + i].wrapping_add(left));
                }
            }
            other => panic!("unexpected PNG filter {other}"),
        }
    }
    DecodedPng {
        width,
        height,
        bit_depth,
        color_type,
        plte,
        trns,
        pixels,
    }
}

#[test]
fn extend_f32_slice_le_preserves_exact_le_bits_and_appends() {
    let mut out = vec![0xAAu8, 0xBB];
    extend_f32_slice_le(&mut out, &[]);
    assert_eq!(out, vec![0xAA, 0xBB]);

    let vals = [
        0.0f32,
        -0.0,
        1.5,
        -42.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    extend_f32_slice_le(&mut out, &vals);
    assert_eq!(&out[..2], &[0xAA, 0xBB]);
    let payload = &out[2..];
    assert_eq!(payload.len(), vals.len() * 4);
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(&payload[i * 4..(i + 1) * 4], &v.to_le_bytes());
    }
}

#[test]
fn div_mod_matches_for_pow2_and_non_pow2_tiles() {
    for tile_dim in [1u32, 3, 7, 8, 13, 16, 256, 300] {
        let shift = tile_dim
            .is_power_of_two()
            .then(|| tile_dim.trailing_zeros());
        let mask = tile_dim.wrapping_sub(1);
        for coord in [0u32, 1, tile_dim - 1, tile_dim, tile_dim + 1, 999, 65535] {
            assert_eq!(
                div_mod(coord, tile_dim, shift, mask),
                (coord / tile_dim, coord % tile_dim),
                "tile_dim={tile_dim}, coord={coord}"
            );
        }
    }
}

#[test]
fn apply_nd_scale_all_four_combinations_and_nan_precedence() {
    // (None, None): identity
    assert_eq!(apply_nd_scale(10.0, None, None), 10.0);
    assert!(apply_nd_scale(f32::NAN, None, None).is_nan());

    // (Some(nd), None): nodata becomes NaN, others unchanged
    assert!(apply_nd_scale(-9999.0, Some(-9999.0), None).is_nan());
    assert_eq!(apply_nd_scale(42.0, Some(-9999.0), None), 42.0);
    assert!(apply_nd_scale(f32::NAN, Some(-9999.0), None).is_nan());

    // (None, Some((sc, off))): affine transform, NaN preserved
    assert_eq!(apply_nd_scale(10.0, None, Some((2.5, -5.0))), 20.0);
    assert!(apply_nd_scale(f32::NAN, None, Some((2.5, -5.0))).is_nan());

    // (Some(nd), Some((sc, off))): nodata checked BEFORE scale
    assert!(apply_nd_scale(0.0, Some(0.0), Some((2.0, 100.0))).is_nan());
    assert_eq!(apply_nd_scale(5.0, Some(0.0), Some((2.0, 100.0))), 110.0);
    assert!(apply_nd_scale(f32::NAN, Some(0.0), Some((2.0, 100.0))).is_nan());
}

#[test]
fn blend_quad_clean_and_dirty_nodata_weight_threshold() {
    let m = f32::MAX;
    assert_eq!(blend_quad::<true>(m, -m, m, -m, 0.5, 0.5), 0.0);
    // Clean corners
    assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 0.0, 0.0), 10.0);
    assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 1.0, 0.0), 20.0);
    assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 0.0, 1.0), 30.0);
    assert_eq!(blend_quad::<true>(10.0, 20.0, 30.0, 40.0, 1.0, 1.0), 40.0);

    // Interior point: clean and dirty match when all 4 taps are valid
    let c = blend_quad::<true>(10.0, 20.0, 30.0, 50.0, 0.25, 0.75);
    let d = blend_quad::<false>(10.0, 20.0, 30.0, 50.0, 0.25, 0.75);
    assert!((c - d).abs() < 1e-5, "clean={c}, dirty={d}");

    // 1 NaN tap with small weight (w11 = 0.25 * 0.25 = 0.0625 -> wsum = 0.9375 >= 0.5)
    let got = blend_quad::<false>(10.0, 20.0, 30.0, f32::NAN, 0.25, 0.25);
    let expected = (10.0 * 0.5625 + 20.0 * 0.1875 + 30.0 * 0.1875) / 0.9375;
    assert!(
        (got - expected).abs() < 1e-5,
        "got={got}, expected={expected}"
    );

    // 1 NaN tap with dominant weight (w00 = 0.75 * 0.75 = 0.5625 -> wsum = 0.4375 < 0.5) => NaN
    assert!(blend_quad::<false>(f32::NAN, 20.0, 30.0, 40.0, 0.25, 0.25).is_nan());

    // Exact boundary wsum == 0.5 * wtot => valid (uses >= 0.5)
    let boundary = blend_quad::<false>(f32::NAN, 24.0, 0.0, 0.0, 0.5, 0.0);
    assert!((boundary - 24.0).abs() < 1e-6);

    // All 4 NaN => NaN
    assert!(blend_quad::<false>(f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.5, 0.5).is_nan());
}

#[test]
fn separable_nearest_plan_multiblock_sparse_partial_oob_and_non_pow2() {
    // Non-power-of-two tile 10x10, sub-grid tx0=1, ty0=2, 2x2 grid covering x=[10..26), y=[20..37)
    let b00 = f32_band_strided(10, 10, 10, false, |c, r| (r * 10 + c) as f32 + 100.0);
    // b10 is None (sparse unwritten block)
    let b01 = f32_band_strided(10, 7, 10, false, |c, r| (r * 10 + c) as f32 + 300.0);
    // Partial edge block: width=6 < tile_w=10, height=7 < tile_h=10
    let b11 = f32_band_strided(6, 7, 10, false, |c, r| (r * 10 + c) as f32 + 400.0);

    let blocks = [Some(&b00), None, Some(&b01), Some(&b11)];
    let src = BandSource::new(26, 37, 10, 10, 1, 2, 2, 2, &blocks);

    // U spans: OOB negative, pre-tx0 (x=5), b00 (x=10..19), b10/b11 valid (x=20..25),
    // b11 beyond blk.width (x=26 -> OOB ifd_w), and NaN.
    let u_vals: [f32; 16] = [
        -2.0,
        5.0,
        10.0,
        14.2,
        19.0,
        20.0,
        22.4,
        25.0,
        26.0,
        28.0,
        f32::NAN,
        11.0,
        15.0,
        21.0,
        24.0,
        35.0,
    ];
    // V spans: OOB negative, pre-ty0 (y=15), b00 (y=20..29), b01/b11 valid (y=30..36),
    // beyond blk.height / ifd_h (y=37..39), and NaN.
    let v_vals: [f32; 16] = [
        -1.0,
        15.0,
        20.0,
        25.0,
        29.0,
        30.0,
        33.0,
        36.0,
        37.0,
        39.0,
        f32::NAN,
        21.0,
        28.0,
        31.0,
        35.0,
        50.0,
    ];
    let plan = sep_plan::<16>(|i| u_vals[i], |i| v_vals[i], (-2, 35, -1, 50), false);
    let style = SingleBandStyle::default()
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawF32);

    let spec = bytes_to_f32s(&render_single_specialized::<16, false, false>(
        &plan, &src, &style,
    ));
    let oracle = bytes_to_f32s(&render_single_generic::<16, false, false>(
        &plan, &src, &style,
    ));
    assert_f32_slice_close(&spec, &oracle, 0.0, "nearest_multiblock_partial_oob");

    // Spot-check specific cells:
    // (px=2, py=2) => (u=10, v=20) => b00(0,0) = 100.0
    assert_eq!(spec[2 * 16 + 2], 100.0);
    // (px=5, py=2) => (u=20, v=20) => b10 is None => NaN
    assert!(spec[2 * 16 + 5].is_nan());
    // (px=5, py=5) => (u=20, v=30) => b11(0,0) = 400.0
    assert_eq!(spec[5 * 16 + 5], 400.0);
    // (px=0, py=2) => u=-2 OOB => NaN; (px=10, py=2) => u=NaN => NaN
    assert!(spec[2 * 16].is_nan());
    assert!(spec[2 * 16 + 10].is_nan());

    // Also test ifd_w larger than partial block width so `run.max_lx >= blk.width` fallback runs.
    let src_wide = BandSource::new(30, 40, 10, 10, 1, 2, 2, 2, &blocks);
    let spec_w = bytes_to_f32s(&render_single_specialized::<16, false, false>(
        &plan, &src_wide, &style,
    ));
    let gen_w = bytes_to_f32s(&render_single_generic::<16, false, false>(
        &plan, &src_wide, &style,
    ));
    assert_f32_slice_close(&spec_w, &gen_w, 0.0, "nearest_partial_block_lx_fallback");
    // (px=8, py=5) => u=26 (lx=6 >= b11.width=6), v=30 (ly=0 < b11.height=7) => NaN
    assert!(spec_w[5 * 16 + 8].is_nan());
    // (px=5, py=8) => u=20, v=37 (ly=7 >= b11.height=7) => NaN
    assert!(spec_w[8 * 16 + 5].is_nan());
}

#[test]
fn separable_nearest_all_band_data_variants_and_nd_scale_match_generic() {
    // 2x1 multi-block grid (8x8 tiles => 16x8 image) forces `SeparableNearestPlan` instead of SingleBlockRef.
    let plan = sep_plan::<16>(
        |i| (i as f32) * 0.95 + 0.1,
        |i| (i as f32) * 0.45 + 0.1,
        (0, 15, 0, 7),
        true,
    );
    let style = SingleBandStyle::default()
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawF32);

    let b_f32_0 = f32_band(8, 8, false, |c, r| {
        if c == 3 && r == 2 {
            f32::NAN
        } else {
            (r * 8 + c) as f32
        }
    });
    let b_f32_1 = f32_band(8, 8, false, |c, r| (r * 8 + c + 64) as f32);

    let b_u16_0 = u16_band(8, 8, None, |c, r| (r * 8 + c) as u16 * 10);
    let b_u16_1 = u16_band(8, 8, Some(100), |c, r| {
        if c == 1 { 100 } else { (r * 8 + c) as u16 * 10 }
    });

    let b_u8_0 = u8_band(8, 8, None, |c, r| (r * 8 + c) as u8 * 2);
    let b_u8_1 = u8_band(8, 8, Some(255), |c, r| {
        if r == 4 { 255 } else { (r * 8 + c) as u8 * 2 }
    });

    let b_f64_0 = f64_band(8, 8, false, |c, r| {
        if c == 2 {
            12345.5
        } else {
            (r * 8 + c) as f64 * 1.5
        }
    });
    let b_f64_1 = f64_band(8, 8, false, |c, r| (r * 8 + c) as f64 * 2.5);

    let mut valid_mask = vec![1u8; 64];
    valid_mask[9] = 0;
    let b_i64_0 = i64_band(
        8,
        8,
        Some(-5),
        Some(valid_mask.into_boxed_slice()),
        |c, r| {
            if c == 4 { -5 } else { (r * 8 + c) as i64 - 20 }
        },
    );
    let b_i64_1 = i64_band(8, 8, None, None, |c, r| (r * 8 + c) as i64 * 3);

    let b_u64_0 = u64_band(8, 8, Some(0), |c, r| (r * 8 + c) as u64);
    let b_u64_1 = u64_band(8, 8, None, |c, r| (r * 8 + c + 100) as u64);

    let b_rgb_0 = rgb_ch_band(8, 8, 1, None, |c, r| {
        [c as u8 * 10, (r * 8 + c) as u8 * 3, r as u8 * 20]
    });
    let b_rgb_1 = rgb_ch_band(8, 8, 2, Some(200), |c, r| {
        [0, 0, if c == 5 { 200 } else { (r * 8 + c) as u8 * 2 }]
    });

    let cases: Vec<MultiBlockCase<'_>> = vec![
        ("f32_plain", [Some(&b_f32_0), Some(&b_f32_1)], None, None),
        (
            "f32_nd_only",
            [Some(&b_f32_0), Some(&b_f32_1)],
            Some(10.0),
            None,
        ),
        (
            "f32_scale_only",
            [Some(&b_f32_0), Some(&b_f32_1)],
            None,
            Some((0.5, 12.0)),
        ),
        (
            "f32_nd_and_scale",
            [Some(&b_f32_0), Some(&b_f32_1)],
            Some(10.0),
            Some((2.0, -3.0)),
        ),
        (
            "u16_mixed_nd",
            [Some(&b_u16_0), Some(&b_u16_1)],
            Some(20.0),
            Some((0.1, 1.0)),
        ),
        (
            "u8_mixed_nd",
            [Some(&b_u8_0), Some(&b_u8_1)],
            Some(4.0),
            Some((1.5, -2.0)),
        ),
        (
            "f64_nd_scale",
            [Some(&b_f64_0), Some(&b_f64_1)],
            Some(12345.5),
            Some((0.25, 5.0)),
        ),
        (
            "i64_nd_valid",
            [Some(&b_i64_0), Some(&b_i64_1)],
            None,
            Some((1.0, 50.0)),
        ),
        ("u64_nd", [Some(&b_u64_0), Some(&b_u64_1)], Some(5.0), None),
        (
            "rgb_ch_mixed",
            [Some(&b_rgb_0), Some(&b_rgb_1)],
            Some(12.0),
            Some((0.5, 0.5)),
        ),
    ];

    for (name, blocks, nd_ov, sc_off) in cases {
        let mut src = BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blocks).with_nodata_override(nd_ov);
        if let Some((sc, off)) = sc_off {
            src = src.with_scale_offset(sc, off);
        }
        let spec = bytes_to_f32s(&render_single_specialized::<16, false, false>(
            &plan, &src, &style,
        ));
        let oracle = bytes_to_f32s(&render_single_generic::<16, false, false>(
            &plan, &src, &style,
        ));
        assert_f32_slice_close(&spec, &oracle, 1e-6, name);
    }
}

#[test]
fn separable_bilinear_plan_multiblock_seams_sparse_partial_and_oob() {
    // 2x2 grid with non-power-of-two 10x10 tiles, tx0=1, ty0=1 => covers x=[10..26), y=[10..27)
    let b00 = f32_band_strided(10, 10, 10, false, |c, r| (r * 10 + c) as f32 + 10.0);
    let b10 = f32_band_strided(6, 10, 10, false, |c, r| (r * 10 + c) as f32 + 200.0);
    // b01 is None (sparse block)
    let b11 = f32_band_strided(6, 7, 10, false, |c, r| (r * 10 + c) as f32 + 400.0);

    let blocks = [Some(&b00), Some(&b10), None, Some(&b11)];
    let src = BandSource::new(26, 27, 10, 10, 1, 1, 2, 2, &blocks);

    // Include OOB, interior of b00, horizontal seam x=19.4 (lx=9, lx+1==tile_w),
    // interior of partial b10/b11, right edge x=25.2, and NaN.
    let u_vals: [f32; 16] = [
        -1.0,
        9.7,
        10.25,
        13.5,
        18.75,
        19.4,
        20.25,
        22.5,
        24.5,
        25.2,
        26.5,
        f32::NAN,
        11.1,
        15.9,
        21.3,
        23.7,
    ];
    // Include OOB, interior of row 0, vertical seam y=19.6 (ly=9, ly+1==tile_h),
    // interior of partial row 1, bottom edge y=26.3, and NaN.
    let v_vals: [f32; 16] = [
        -1.0,
        9.8,
        10.25,
        14.5,
        18.75,
        19.6,
        20.25,
        22.5,
        25.2,
        26.3,
        27.5,
        f32::NAN,
        12.2,
        17.4,
        21.8,
        24.1,
    ];
    let plan = sep_plan::<16>(|i| u_vals[i], |i| v_vals[i], (-1, 27, -1, 28), false);
    let style = SingleBandStyle::default()
        .resample(ResampleMode::Bilinear)
        .format(OutputFormat::RawF32);

    let spec = bytes_to_f32s(&render_single_specialized::<16, true, false>(
        &plan, &src, &style,
    ));
    let oracle = bytes_to_f32s(&render_single_generic::<16, true, false>(
        &plan, &src, &style,
    ));
    assert_f32_slice_close(
        &spec,
        &oracle,
        1e-4,
        "bilinear_multiblock_seams_partial_oob",
    );

    // Sparse block b01 interior (u=13.5, v=22.5) must be NaN
    assert!(spec[7 * 16 + 3].is_nan());
    // Interior of b00 (u=10.25, v=10.25) is finite and exact:
    // b00(c, r) = 10 + 10*r + c is linear => exact value 10 + 10*0.25 + 0.25 = 12.75
    assert!((spec[2 * 16 + 2] - 12.75).abs() < 1e-5);
}

#[test]
fn separable_bilinear_all_band_data_variants_and_nd_scale_match_generic() {
    let plan = sep_plan::<16>(
        |i| 0.35 + (i as f32) * 0.92,
        |i| 0.25 + (i as f32) * 0.42,
        (0, 15, 0, 7),
        true,
    );
    let style = SingleBandStyle::default()
        .resample(ResampleMode::Bilinear)
        .format(OutputFormat::RawF32);

    let b_f32_0 = f32_band(8, 8, false, |c, r| {
        if c == 4 && r == 3 {
            f32::NAN
        } else {
            (r * 8 + c) as f32 * 1.25
        }
    });
    let b_f32_1 = f32_band(8, 8, false, |c, r| (r * 8 + c + 64) as f32 * 1.25);

    let b_u16_0 = u16_band(8, 8, None, |c, r| (r * 8 + c) as u16 * 15);
    let b_u16_1 = u16_band(8, 8, Some(150), |c, r| {
        if c == 2 { 150 } else { (r * 8 + c) as u16 * 15 }
    });

    let b_u8_0 = u8_band(8, 8, None, |c, r| (r * 8 + c) as u8 * 3);
    let b_u8_1 = u8_band(8, 8, Some(255), |c, r| {
        if r == 2 { 255 } else { (r * 8 + c) as u8 * 3 }
    });

    let b_f64_0 = f64_band(8, 8, false, |c, r| (r * 8 + c) as f64 * 0.75);
    let b_f64_1 = f64_band(8, 8, false, |c, r| (r * 8 + c + 64) as f64 * 0.75);

    let b_i64_0 = i64_band(8, 8, Some(-10), None, |c, r| {
        if c == 1 { -10 } else { (r * 8 + c) as i64 - 15 }
    });
    let b_i64_1 = i64_band(8, 8, None, None, |c, r| (r * 8 + c) as i64 * 2);

    let b_u64_0 = u64_band(8, 8, Some(0), |c, r| (r * 8 + c) as u64);
    let b_u64_1 = u64_band(8, 8, None, |c, r| (r * 8 + c + 50) as u64);

    let b_rgb_0 = rgb_ch_band(8, 8, 0, None, |c, r| [(r * 8 + c) as u8 * 2, 10, 20]);
    let b_rgb_1 = rgb_ch_band(8, 8, 0, Some(100), |c, r| {
        [if c == 3 { 100 } else { (r * 8 + c) as u8 * 2 }, 10, 20]
    });

    let cases: Vec<MultiBlockCase<'_>> = vec![
        ("f32_plain", [Some(&b_f32_0), Some(&b_f32_1)], None, None),
        (
            "f32_nd_scale",
            [Some(&b_f32_0), Some(&b_f32_1)],
            Some(12.5),
            Some((0.5, 4.0)),
        ),
        ("u16_plain", [Some(&b_u16_0), Some(&b_u16_1)], None, None),
        (
            "u16_nd_scale",
            [Some(&b_u16_0), Some(&b_u16_1)],
            Some(30.0),
            Some((0.2, -1.0)),
        ),
        ("u8_plain", [Some(&b_u8_0), Some(&b_u8_1)], None, None),
        (
            "u8_nd_scale",
            [Some(&b_u8_0), Some(&b_u8_1)],
            Some(6.0),
            Some((2.0, 1.0)),
        ),
        ("f64_plain", [Some(&b_f64_0), Some(&b_f64_1)], None, None),
        (
            "i64_scale",
            [Some(&b_i64_0), Some(&b_i64_1)],
            None,
            Some((1.5, 10.0)),
        ),
        ("u64_nd", [Some(&b_u64_0), Some(&b_u64_1)], Some(3.0), None),
        (
            "rgb_ch_nd_scale",
            [Some(&b_rgb_0), Some(&b_rgb_1)],
            Some(8.0),
            Some((0.5, 2.0)),
        ),
    ];

    for (name, blocks, nd_ov, sc_off) in cases {
        let mut src = BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blocks).with_nodata_override(nd_ov);
        if let Some((sc, off)) = sc_off {
            src = src.with_scale_offset(sc, off);
        }
        let spec = bytes_to_f32s(&render_single_specialized::<16, true, false>(
            &plan, &src, &style,
        ));
        let oracle = bytes_to_f32s(&render_single_generic::<16, true, false>(
            &plan, &src, &style,
        ));
        assert_f32_slice_close(&spec, &oracle, 1e-4, name);
    }
}

#[test]
fn ultra_hot_nearest_single_block_matches_generic_across_dtypes_and_formats() {
    // Non-zero tx0=1, ty0=2 with 32x32 block covering x=[32..64), y=[64..96)
    // Use N=13 (non-multiple-of-4) to exercise scalar tails as well.
    let b_f32 = f32_band(32, 32, true, |c, r| ((r * 32 + c) as f32) * 0.25);
    let b_u16 = u16_band(32, 32, None, |c, r| ((r * 32 + c) * 37) as u16);
    let b_u8 = u8_band(32, 32, None, |c, r| ((r * 7 + c * 11) % 256) as u8);

    let plan = sep_plan::<13>(
        |i| 32.3 + (i as f32) * 2.1,
        |i| 64.4 + (i as f32) * 2.2,
        (32, 63, 64, 95),
        true,
    );

    let formats = [
        OutputFormat::RawF32,
        OutputFormat::Png,
        OutputFormat::RawRgba,
        OutputFormat::Webp { quality: None },
        OutputFormat::Jpeg { quality: 85 },
    ];
    let colormaps = [ColormapName::Grayscale, ColormapName::Viridis];

    for (name, band, min, max) in [
        ("f32", &b_f32, 0.0f32, 256.0f32),
        ("u16", &b_u16, 100.0, 35000.0),
        ("u8", &b_u8, 10.0, 240.0),
    ] {
        let blocks = [Some(band)];
        let src = BandSource::new(64, 96, 32, 32, 1, 2, 1, 1, &blocks);
        for &fmt in &formats {
            for &cmap in &colormaps {
                let style = SingleBandStyle::default()
                    .rescale(min, max)
                    .colormap(cmap)
                    .resample(ResampleMode::Nearest)
                    .format(fmt);
                let spec = render_single_specialized::<13, false, true>(&plan, &src, &style);
                let oracle = render_single_generic::<13, false, true>(&plan, &src, &style);
                assert_eq!(
                    spec, oracle,
                    "ultra-hot nearest mismatch for {name}, fmt={fmt:?}, cmap={cmap:?}"
                );
            }
        }
    }
}

#[test]
fn simd_bilinear_single_block_matches_scalar_generic_across_dtypes_and_non_mult4() {
    let b_f32 = f32_band(32, 32, true, |c, r| ((r * 13 + c * 7) % 250) as f32 * 0.5);
    let b_u16 = u16_band(32, 32, None, |c, r| ((r * 31 + c * 17) % 10000) as u16);
    let b_u8 = u8_band(32, 32, None, |c, r| ((r * 9 + c * 5) % 256) as u8);

    // N=13 exercises both 4-wide SIMD lanes (0..12) and the scalar tail (12..13) with tx0=1, ty0=1.
    let plan_13 = sep_plan::<13>(
        |i| 32.15 + (i as f32) * 2.13,
        |i| 32.25 + (i as f32) * 2.07,
        (32, 62, 32, 62),
        true,
    );
    // N=32 exercises 8 full 4-wide SIMD iterations.
    let plan_32 = sep_plan::<32>(
        |i| 32.1 + (i as f32) * 0.91,
        |i| 32.2 + (i as f32) * 0.89,
        (32, 62, 32, 62),
        true,
    );

    for (name, band, min, max) in [
        ("f32", &b_f32, 0.0f32, 125.0f32),
        ("u16", &b_u16, 0.0, 10000.0),
        ("u8", &b_u8, 0.0, 255.0),
    ] {
        let blocks = [Some(band)];
        let src = BandSource::new(64, 64, 32, 32, 1, 1, 1, 1, &blocks);

        let style_f32 = SingleBandStyle::default()
            .rescale(min, max)
            .resample(ResampleMode::Bilinear)
            .format(OutputFormat::RawF32);
        let spec_13 = bytes_to_f32s(&render_single_specialized::<13, true, true>(
            &plan_13, &src, &style_f32,
        ));
        let gen_13 = bytes_to_f32s(&render_single_generic::<13, true, true>(
            &plan_13, &src, &style_f32,
        ));
        assert_f32_slice_close(&spec_13, &gen_13, 1e-4, &format!("simd_bilinear_13_{name}"));

        let spec_32 = bytes_to_f32s(&render_single_specialized::<32, true, true>(
            &plan_32, &src, &style_f32,
        ));
        let gen_32 = bytes_to_f32s(&render_single_generic::<32, true, true>(
            &plan_32, &src, &style_f32,
        ));
        assert_f32_slice_close(&spec_32, &gen_32, 1e-4, &format!("simd_bilinear_32_{name}"));

        // Visual RawRgba parity within <= 1 u8 ULP (FMA rounding at half-integer boundaries)
        let style_rgba = SingleBandStyle::default()
            .rescale(min, max)
            .colormap(ColormapName::Viridis)
            .resample(ResampleMode::Bilinear)
            .format(OutputFormat::RawRgba);
        let rgba_spec = render_single_specialized::<13, true, true>(&plan_13, &src, &style_rgba);
        let rgba_gen = render_single_generic::<13, true, true>(&plan_13, &src, &style_rgba);
        assert_eq!(rgba_spec.len(), 13 * 13 * 4);
        for (i, (&a, &b)) in rgba_spec.iter().zip(rgba_gen.iter()).enumerate() {
            assert!(
                a.abs_diff(b) <= 2,
                "simd_bilinear_rgba_{name}[{i}]: spec={a}, gen={b}"
            );
        }
    }
}

#[test]
fn encode_single_band_rows_with_scratch_png_modes_and_palette_transparency() {
    let mut img_buf = Vec::new();
    let mut row_buf = Vec::new();

    // 1. CLEAN=true + Grayscale => color_type=0 (opaque grayscale)
    let style_gray = SingleBandStyle::default()
        .rescale(0.0, 255.0)
        .colormap(ColormapName::Grayscale)
        .format(OutputFormat::Png);
    let bytes = encode_single_band_rows_with_scratch::<4, true>(
        &style_gray,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            for px in 0..4 {
                row[px] = (py * 4 + px) as f32 * 16.0;
            }
        },
    );
    let png = decode_png(&bytes);
    assert_eq!(
        (png.width, png.height, png.bit_depth, png.color_type),
        (4, 4, 8, 0)
    );
    assert!(png.plte.is_none() && png.trns.is_none());
    let expected_gray: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
    assert_eq!(png.pixels, expected_gray);

    // 2. CLEAN=true + Viridis => color_type=3 (indexed palette, no tRNS)
    let style_vir = SingleBandStyle::default()
        .rescale(0.0, 255.0)
        .colormap(ColormapName::Viridis)
        .format(OutputFormat::Png);
    let bytes_vir = encode_single_band_rows_with_scratch::<4, true>(
        &style_vir,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            for px in 0..4 {
                row[px] = (py * 4 + px) as f32 * 16.0;
            }
        },
    );
    let png_vir = decode_png(&bytes_vir);
    assert_eq!(png_vir.color_type, 3);
    assert_eq!(png_vir.plte.as_ref().map(Vec::len), Some(768));
    assert!(png_vir.trns.is_none());
    assert_eq!(png_vir.pixels, expected_gray);

    // 3. CLEAN=false + Grayscale => color_type=4 (LA: NaN -> (0,0), valid -> (v,255))
    let bytes_la = encode_single_band_rows_with_scratch::<4, false>(
        &style_gray,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            for px in 0..4 {
                row[px] = if (py + px) % 2 == 0 { f32::NAN } else { 128.0 };
            }
        },
    );
    let png_la = decode_png(&bytes_la);
    assert_eq!(png_la.color_type, 4);
    for py in 0..4 {
        for px in 0..4 {
            let off = (py * 4 + px) * 2;
            if (py + px) % 2 == 0 {
                assert_eq!(&png_la.pixels[off..off + 2], &[0, 0]);
            } else {
                assert_eq!(&png_la.pixels[off..off + 2], &[128, 255]);
            }
        }
    }

    // 4. CLEAN=false + Viridis => color_type=3 with tRNS=[0], NaN -> 0, valid -> nodata_index
    let bytes_vir_nd = encode_single_band_rows_with_scratch::<4, false>(
        &style_vir,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            for px in 0..4 {
                row[px] = if px == 0 {
                    f32::NAN
                } else {
                    (py * 60 + px * 10) as f32
                };
            }
        },
    );
    let png_vir_nd = decode_png(&bytes_vir_nd);
    assert_eq!(png_vir_nd.color_type, 3);
    assert_eq!(png_vir_nd.trns.as_deref(), Some(&[0u8][..]));
    let pal = build_plte_nodata(ColormapName::Viridis.lut());
    for py in 0..4 {
        for px in 0..4 {
            let got = png_vir_nd.pixels[py * 4 + px];
            if px == 0 {
                assert_eq!(got, 0);
            } else {
                let v = (py * 60 + px * 10) as u8;
                assert_eq!(got, pal.index(v));
            }
        }
    }
}

/// A colormap with no identical adjacent entries has no room for a nodata slot, so a masked
/// PNG must be RGBA rather than merge two colours (#3269, #3328).
#[test]
fn masked_png_keeps_every_colormap_entry() {
    let mut img_buf = Vec::new();
    let mut row_buf = Vec::new();
    let style = |colormap| {
        SingleBandStyle::default()
            .rescale(0.0, 255.0)
            .colormap(colormap)
            .format(OutputFormat::Png)
    };
    // Entries 0..=255 in order, with the last pixel of the first row masked out.
    let ramp = |py: usize, row: &mut [f32; 16]| {
        for (px, out) in row.iter_mut().enumerate() {
            *out = (py * 16 + px) as f32;
        }
        if py == 0 {
            row[15] = f32::NAN;
        }
    };

    for (colormap, entry, want) in [
        (ColormapName::Plasma, 25, [64, 3, 156, 255]),
        (
            "cfastie".parse::<ColormapName>().unwrap(),
            240,
            [255, 1, 1, 255],
        ),
    ] {
        let png = decode_png(&encode_single_band_rows_with_scratch::<16, false>(
            &style(colormap),
            &mut img_buf,
            &mut row_buf,
            ramp,
        ));
        assert_eq!(png.color_type, 6, "{colormap}");
        assert!(png.plte.is_none() && png.trns.is_none(), "{colormap}");
        assert_eq!(png.pixels[entry * 4..entry * 4 + 4], want, "{colormap}");
        for (v, got) in png.pixels.chunks_exact(4).enumerate() {
            let want = if v == 15 {
                [0; 4]
            } else {
                colormap.lut().rgba_u32()[v].to_le_bytes()
            };
            assert_eq!(got, want, "{colormap} entry {v}");
        }
    }

    let viridis = decode_png(&encode_single_band_rows_with_scratch::<16, false>(
        &style(ColormapName::Viridis),
        &mut img_buf,
        &mut row_buf,
        ramp,
    ));
    assert_eq!(viridis.color_type, 3);
    assert_eq!(viridis.trns.as_deref(), Some(&[0u8][..]));

    let opaque = decode_png(&encode_single_band_rows_with_scratch::<16, true>(
        &style(ColormapName::Plasma),
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            for (px, out) in row.iter_mut().enumerate() {
                *out = (py * 16 + px) as f32;
            }
        },
    ));
    assert_eq!(opaque.color_type, 3);
    assert!(opaque.trns.is_none());
}

/// An infinite pixel encodes to the same bytes as a NaN one, whether or not its block holds
/// another NaN (#3489).
#[test]
fn infinite_pixels_encode_like_nan() {
    let plan = sep_plan::<4>(|i| i as f32, |i| i as f32, (0, 3, 0, 3), true);
    let plane = |special: f32, with_nan: bool| -> [f32; 16] {
        std::array::from_fn(|i| match i {
            5 => special,
            10 if with_nan => f32::NAN,
            _ => i as f32,
        })
    };
    let band = |values: &[f32; 16], wide: bool| {
        // As the decoders report it: only NaN is missing, and float64 extremes are clamped.
        let clean = !values.iter().any(|v| v.is_nan());
        let (mut min, mut max) = values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let at = |c: u32, r: u32| values[(r * 4 + c) as usize];
        let mut band = if wide {
            (min, max) = (min.max(f32::MIN), max.min(f32::MAX));
            f64_band(4, 4, clean, |c, r| f64::from(at(c, r)))
        } else {
            f32_band(4, 4, clean, at)
        };
        (band.stats.min, band.stats.max) = (min, max);
        band
    };
    let mut wrong = Vec::new();
    for colormap in [ColormapName::Grayscale, ColormapName::Viridis] {
        for format in [OutputFormat::Png, OutputFormat::RawRgba] {
            let style = SingleBandStyle::default()
                .rescale(0.0, 15.0)
                .colormap(colormap)
                .resample(ResampleMode::Nearest)
                .format(format);
            for inf in [f32::INFINITY, f32::NEG_INFINITY] {
                for with_nan in [false, true] {
                    let (got, want) = (plane(inf, with_nan), plane(f32::NAN, with_nan));
                    let case = format!("{colormap:?} {format:?} {inf} with_nan={with_nan}");
                    for wide in [false, true] {
                        let [got, want] = [&got, &want].map(|values| {
                            let band = band(values, wide);
                            let blocks = [Some(&band)];
                            let src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &blocks);
                            render_single_band(&plan, &src, &style)
                        });
                        if got != want {
                            wrong.push(format!("tile {case} f64={wide}"));
                        }
                    }
                    for alg in [
                        DemAlgorithm::Terrarium {
                            nodata_height: None,
                        },
                        DemAlgorithm::Hillshade {
                            azimuth_deg: 315.0,
                            altitude_deg: 45.0,
                            z_factor: 1.0,
                        },
                    ] {
                        let [got, want] = [&got, &want].map(|values| {
                            let band = band(values, false);
                            let blocks = [Some(&band)];
                            let src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &blocks);
                            if matches!(alg, DemAlgorithm::Terrarium { .. }) {
                                render_terrain_tile(&plan, &src, alg, style.resample, format)
                            } else {
                                render_dem_algorithm(&plan, &src, alg, 1.0, &style)
                            }
                        });
                        if got != want {
                            wrong.push(format!("{alg:?} {case}"));
                        }
                    }
                    let [got, want] =
                        [&got, &want].map(|v| crate::render_f32_array(v, 4, 4, &style).unwrap());
                    if got != want {
                        wrong.push(format!("array {case}"));
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "infinity drawn opaque:\n{}",
        wrong.join("\n")
    );
}

/// An infinity in a block only makes its own pixel transparent: finite neighborhoods keep the
/// clean blend, whose f64 intermediates neither round `100.0` nor overflow `f32::MAX` (#3489).
#[test]
fn infinity_leaves_finite_bilinear_neighborhoods_alone() {
    // At whole offsets the infinity is the last pixel, and a zero-weight tap of its neighbors.
    for (value, frac) in [(100.0, 0.04), (f32::MAX, 0.16), (100.0, 1.0)] {
        let mut band = f32_band(8, 8, true, |c, r| {
            if (c, r) == (4, 4) {
                f32::INFINITY
            } else {
                value
            }
        });
        band.stats.max = f32::INFINITY;
        let blocks = [Some(&band)];
        let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);
        assert!(src.no_nodata() && !src.all_finite());
        // Only the last pixel, at (3, 3), blends the infinite sample.
        let at = |i: usize| i as f32 + frac;
        let bounds = (0, 4, 0, 4);
        for plan in [
            sep_plan::<4>(at, at, bounds, true),
            exact_plan::<4>(|px, py| (at(px), at(py)), bounds, true),
        ] {
            let style = SingleBandStyle::default()
                .rescale(0.0, value)
                .resample(ResampleMode::Bilinear);
            let mut sampled = [0.0f32; 16];
            sample_single_band_into(&plan, &src, ResampleMode::Bilinear, &mut sampled);
            let srcs = [(); 3].map(|()| BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks));
            let mut fused = [0.0f32; 48];
            sample_bands_into(&plan, &srcs, ResampleMode::Bilinear, &mut fused);
            let raw = render_single_band(&plan, &src, &style.format(OutputFormat::RawF32));
            for plane in [&sampled[..], &fused[32..], &bytes_to_f32s(&raw)] {
                assert_eq!(plane[..15], [value; 15]);
                assert!(!plane[15].is_finite());
            }
            for colormap in [ColormapName::Grayscale, ColormapName::Viridis] {
                let style = style.colormap(colormap);
                let rgba = render_single_band(&plan, &src, &style.format(OutputFormat::RawRgba));
                let png = render_single_band(&plan, &src, &style.format(OutputFormat::Png));
                let (_, _, png) = cogzilla_codec::png::decode_png_rgba(&png).unwrap();
                for pixels in [&rgba[..], &png[..]] {
                    let alpha: Vec<u8> = pixels.chunks_exact(4).map(|px| px[3]).collect();
                    assert_eq!(alpha[..15], [255; 15], "{colormap:?} {value}");
                    assert_eq!(alpha[15], 0, "{colormap:?} {value}");
                }
            }
        }
    }
}

#[test]
fn encode_single_band_rows_with_scratch_raw_rgba_rescale_edges_and_raw_formats() {
    let mut img_buf = Vec::new();
    let mut row_buf = Vec::new();

    // Clamping below min / above max and CLEAN=true RawRgba alpha=255
    let style_clean = SingleBandStyle::default()
        .rescale(10.0, 20.0)
        .colormap(ColormapName::Viridis)
        .format(OutputFormat::RawRgba);
    let rgba_clean = encode_single_band_rows_with_scratch::<2, true>(
        &style_clean,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            if py == 0 {
                row[0] = -5.0; // clamps to 0
                row[1] = 10.0; // 0
            } else {
                row[0] = 15.0; // ~128
                row[1] = 99.0; // clamps to 255
            }
        },
    );
    let lut = ColormapName::Viridis.lut();
    assert_eq!(
        &rgba_clean[0..4],
        &[
            lut.rgb_table()[0][0],
            lut.rgb_table()[0][1],
            lut.rgb_table()[0][2],
            255
        ]
    );
    assert_eq!(
        &rgba_clean[4..8],
        &[
            lut.rgb_table()[0][0],
            lut.rgb_table()[0][1],
            lut.rgb_table()[0][2],
            255
        ]
    );
    assert_eq!(
        &rgba_clean[12..16],
        &[
            lut.rgb_table()[255][0],
            lut.rgb_table()[255][1],
            lut.rgb_table()[255][2],
            255
        ]
    );

    // Reversed rescale (min > max) + CLEAN=false NaN -> [0,0,0,0]
    let style_rev = SingleBandStyle::default()
        .rescale(100.0, 0.0)
        .colormap(ColormapName::Grayscale)
        .format(OutputFormat::RawRgba);
    let rgba_rev = encode_single_band_rows_with_scratch::<2, false>(
        &style_rev,
        &mut img_buf,
        &mut row_buf,
        |py, row| {
            if py == 0 {
                row[0] = 100.0; // maps to 0
                row[1] = 0.0; // maps to 255
            } else {
                row[0] = f32::NAN; // transparent
                row[1] = 50.0; // ~128
            }
        },
    );
    assert_eq!(&rgba_rev[0..4], &[0, 0, 0, 255]);
    assert_eq!(&rgba_rev[4..8], &[255, 255, 255, 255]);
    assert_eq!(&rgba_rev[8..12], &[0, 0, 0, 0]);
    assert_eq!(rgba_rev[15], 255);

    // Degenerate rescale (min == max) must not panic or produce invalid alpha
    let style_degen = SingleBandStyle::default()
        .rescale(5.0, 5.0)
        .colormap(ColormapName::Grayscale)
        .format(OutputFormat::RawRgba);
    let rgba_degen = encode_single_band_rows_with_scratch::<2, true>(
        &style_degen,
        &mut img_buf,
        &mut row_buf,
        |_, row| row.fill(5.0),
    );
    assert_eq!(rgba_degen.len(), 16);
    for px in rgba_degen.chunks_exact(4) {
        assert_eq!(px[3], 255);
    }

    // All raw-array formats emit N*N*4 little-endian f32 bytes from encode_single_band_rows_with_scratch
    for fmt in [
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
    ] {
        let st = SingleBandStyle::default().format(fmt);
        let raw = encode_single_band_rows_with_scratch::<2, true>(
            &st,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                row[0] = (py * 2) as f32;
                row[1] = (py * 2 + 1) as f32;
            },
        );
        assert_eq!(bytes_to_f32s(&raw), vec![0.0, 1.0, 2.0, 3.0]);
    }

    // WebP header check when a WebP encoder feature is enabled
    #[cfg(any(
        all(feature = "c-codecs", not(target_arch = "wasm32")),
        feature = "webp-encode"
    ))]
    {
        for q in [None, Some(80.0)] {
            let st = SingleBandStyle::default()
                .colormap(ColormapName::Viridis)
                .format(OutputFormat::Webp { quality: q });
            let w = encode_single_band_rows_with_scratch::<8, true>(
                &st,
                &mut img_buf,
                &mut row_buf,
                |py, row| {
                    for px in 0..8 {
                        row[px] = (py * 8 + px) as f32 * 4.0;
                    }
                },
            );
            assert!(w.len() > 12 && &w[0..4] == b"RIFF" && &w[8..12] == b"WEBP");
        }
    }

    // JPEG SOI/EOI check when a JPEG encoder feature is enabled
    #[cfg(any(
        all(feature = "mozjpeg", not(target_arch = "wasm32")),
        feature = "jpeg-encode"
    ))]
    {
        let st = SingleBandStyle::default()
            .colormap(ColormapName::Viridis)
            .format(OutputFormat::Jpeg { quality: 85 });
        let j = encode_single_band_rows_with_scratch::<8, false>(
            &st,
            &mut img_buf,
            &mut row_buf,
            |py, row| {
                for px in 0..8 {
                    row[px] = if px == 0 {
                        f32::NAN
                    } else {
                        (py * 8 + px) as f32 * 4.0
                    };
                }
            },
        );
        assert!(
            j.len() > 4
                && j[0] == 0xFF
                && j[1] == 0xD8
                && j[j.len() - 2] == 0xFF
                && j[j.len() - 1] == 0xD9
        );
    }
}

#[test]
fn render_single_band_all_nodata_returns_empty_tile() {
    let empty_blk = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F32(AlignedF32Slab::filled(64, f32::NAN)),
        stats: all_nodata_stats(),
    };
    let blocks = [Some(&empty_blk)];
    let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);
    assert!(src.all_nodata());

    let plan = sep_plan::<8>(|i| i as f32, |i| i as f32, (0, 7, 0, 7), true);
    for fmt in [
        OutputFormat::RawF32,
        OutputFormat::RawRgba,
        OutputFormat::Png,
    ] {
        let style = SingleBandStyle::default().format(fmt);
        let got = render_single_band(&plan, &src, &style);
        let want = empty_tile_bytes(8, fmt, 1);
        assert_eq!(got, want, "all_nodata empty tile mismatch for {fmt:?}");
    }
}

#[test]
fn render_single_band_complex_dispatches_to_amplitude() {
    let mut re = AlignedF32Slab::filled(16, 0.0);
    let mut im = AlignedF32Slab::filled(16, 0.0);
    for i in 0..16 {
        if i % 2 == 0 {
            re.as_mut_slice()[i] = 3.0;
            im.as_mut_slice()[i] = 4.0; // hypot = 5.0
        } else {
            re.as_mut_slice()[i] = 5.0;
            im.as_mut_slice()[i] = 12.0; // hypot = 13.0
        }
    }
    let blk = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::ComplexF32 { re, im },
        stats: clean_stats(5.0, 13.0),
    };
    let blocks = [Some(&blk)];
    let src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &blocks);
    assert!(src.is_complex());

    let plan = sep_plan::<4>(|i| i as f32, |i| i as f32, (0, 3, 0, 3), true);
    let style = SingleBandStyle::default()
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawF32);
    let vals = bytes_to_f32s(&render_single_band(&plan, &src, &style));
    for (i, &v) in vals.iter().enumerate() {
        let expected = if i % 2 == 0 { 5.0 } else { 13.0 };
        assert!(
            (v - expected).abs() < 1e-5,
            "complex amplitude[{i}]: got {v}, want {expected}"
        );
    }
}

#[test]
fn render_single_band_widened_separable_and_non_separable_downsampling() {
    // 32x32 linear gradient downsampled 4x to 8x8 triggers plan_separable_conv_scale -> Some.
    let blk = f32_band(32, 32, true, |c, r| {
        (c as f32) * 2.0 + (r as f32) * 3.0 + 10.0
    });
    let blocks = [Some(&blk)];
    let src = BandSource::new(32, 32, 32, 32, 0, 0, 1, 1, &blocks);

    let u_fn = |i: usize| 1.5 + (i as f32) * 4.0;
    let v_fn = |i: usize| 1.5 + (i as f32) * 4.0;
    let plan_sep = sep_plan::<8>(u_fn, v_fn, (0, 31, 0, 31), true);
    let plan_exact = exact_plan::<8>(|px, py| (u_fn(px), v_fn(py)), (0, 31, 0, 31), true);

    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        assert!(
            plan_separable_conv_scale(&plan_sep, mode).is_some(),
            "expected widened path for {mode:?}"
        );
        let style = SingleBandStyle::default()
            .resample(mode)
            .format(OutputFormat::RawF32);
        let out_sep = bytes_to_f32s(&render_single_band(&plan_sep, &src, &style));
        let out_exact = bytes_to_f32s(&render_single_band(&plan_exact, &src, &style));
        assert_f32_slice_close(&out_sep, &out_exact, 1e-3, &format!("widened_{mode:?}"));
        // Interior pixel (px=3, py=4) => (u=13.5, v=17.5) => linear field = 13.5*2 + 17.5*3 + 10 = 89.5
        assert!(
            (out_sep[4 * 8 + 3] - 89.5).abs() < 0.25,
            "widened_{mode:?} interior value got {}, want ~89.5",
            out_sep[4 * 8 + 3]
        );
    }
}

#[test]
fn render_single_band_unwidened_cubic_and_footprint_resample_modes() {
    // 8x8 source arranged in 2x2 tiles of [10, 20; 30, 40]
    let blk = f32_band(8, 8, true, |c, r| match (c % 2, r % 2) {
        (0, 0) => 10.0,
        (1, 0) => 20.0,
        (0, 1) => 30.0,
        _ => 40.0,
    });
    let blocks = [Some(&blk)];
    let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);

    // 2x downsampling into 4x4: each output pixel center (0.5 + 2*i) covers an exact 2x2 block!
    let plan_2x = sep_plan::<4>(
        |i| 0.5 + (i as f32) * 2.0,
        |i| 0.5 + (i as f32) * 2.0,
        (0, 7, 0, 7),
        true,
    );

    for (mode, expected) in [
        (ResampleMode::Average, 25.0f32),
        (ResampleMode::Min, 10.0),
        (ResampleMode::Max, 40.0),
        (ResampleMode::Sum, 100.0),
        (ResampleMode::Q1, 10.0),
        (ResampleMode::Med, 20.0),
        (ResampleMode::Q3, 30.0),
        (
            ResampleMode::Rms,
            ((100.0 + 400.0 + 900.0 + 1600.0) / 4.0f32).sqrt(),
        ),
    ] {
        let style = SingleBandStyle::default()
            .resample(mode)
            .format(OutputFormat::RawF32);
        let out = bytes_to_f32s(&render_single_band(&plan_2x, &src, &style));
        for (i, &v) in out.iter().enumerate() {
            assert!(
                (v - expected).abs() < 1e-4,
                "{mode:?}[{i}]: got {v}, want {expected}"
            );
        }
    }

    // Unwidened Cubic and Gauss (1:1 scale, constant field => exact constant)
    let const_blk = f32_band(8, 8, true, |_, _| 42.5);
    let const_blocks = [Some(&const_blk)];
    let const_src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &const_blocks);
    let plan_1x = sep_plan::<4>(
        |i| 2.25 + (i as f32) * 0.5,
        |i| 2.25 + (i as f32) * 0.5,
        (2, 4, 2, 4),
        true,
    );
    for mode in [
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Gauss,
    ] {
        let style = SingleBandStyle::default()
            .resample(mode)
            .format(OutputFormat::RawF32);
        let out = bytes_to_f32s(&render_single_band(&plan_1x, &const_src, &style));
        for (i, &v) in out.iter().enumerate() {
            assert!((v - 42.5).abs() < 1e-4, "{mode:?}[{i}]: got {v}, want 42.5");
        }
    }
}

#[test]
fn render_single_specialized_non_separable_falls_back_to_generic() {
    let blk = f32_band(16, 16, false, |c, r| {
        if c == 5 && r == 5 {
            f32::NAN
        } else {
            (r * 16 + c) as f32
        }
    });
    let blocks = [Some(&blk)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blocks);

    // Mildly rotated Exact2D plan (non-separable)
    let plan = exact_plan::<8>(
        |px, py| {
            (
                2.0 + px as f32 * 0.9 + py as f32 * 0.15,
                2.0 + py as f32 * 0.9 - px as f32 * 0.1,
            )
        },
        (1, 11, 1, 11),
        true,
    );
    let style = SingleBandStyle::default()
        .colormap(ColormapName::Viridis)
        .format(OutputFormat::RawRgba);

    assert_eq!(
        render_single_specialized::<8, false, false>(&plan, &src, &style),
        render_single_generic::<8, false, false>(&plan, &src, &style)
    );
    assert_eq!(
        render_single_specialized::<8, true, false>(&plan, &src, &style),
        render_single_generic::<8, true, false>(&plan, &src, &style)
    );
}

#[test]
fn sample_single_band_into_matches_raw_f32_and_exact_integer_grid_bilinear() {
    // 1. Multi-block exact integer-grid (`fx == 0.0, fy == 0.0`) bilinear across F32, U16, U8,
    //    and RgbU8Channel — both interior `all_in_bounds = true` (`CLEAN = true`, crossing the
    //    block seam `x = 7..8`) and boundary-touching `all_in_bounds = false` (`x = 15`).
    let plan_clean_exact = sep_plan::<16>(
        |i| (i.min(14)) as f32,
        |i| ((i / 2).min(6)) as f32,
        (0, 14, 0, 6),
        true,
    );
    let plan_edge_exact = sep_plan::<16>(|i| i as f32, |i| (i / 2) as f32, (0, 15, 0, 7), false);
    let b_rgb0 = rgb_ch_band(8, 8, 1, None, |c, r| {
        [c as u8, (r * 8 + c) as u8 * 3, r as u8]
    });
    let b_rgb1 = rgb_ch_band(8, 8, 1, None, |c, r| {
        [c as u8, ((r * 8 + c) as u8).wrapping_mul(5), r as u8]
    });
    let b_rgb_nd1 = rgb_ch_band(8, 8, 1, Some(15), |c, r| {
        [0, ((r * 8 + c) as u8).wrapping_mul(5), 0]
    });
    let b_f32_0 = f32_band(8, 8, true, |c, r| (r * 8 + c) as f32 * 1.5);
    let b_f32_1 = f32_band(8, 8, true, |c, r| (r * 8 + c + 64) as f32 * 1.5);
    let b_u16_0 = u16_band(8, 8, None, |c, r| (r * 8 + c) as u16 * 7);
    let b_u16_1 = u16_band(8, 8, None, |c, r| (r * 8 + c + 64) as u16 * 7);

    let bilinear_style = SingleBandStyle::default()
        .resample(ResampleMode::Bilinear)
        .format(OutputFormat::RawF32);
    for (label, blocks, sc) in [
        ("rgb_clean", [Some(&b_rgb0), Some(&b_rgb1)], None),
        (
            "rgb_scaled",
            [Some(&b_rgb0), Some(&b_rgb1)],
            Some((0.5f32, 3.0f32)),
        ),
        ("rgb_nodata", [Some(&b_rgb0), Some(&b_rgb_nd1)], None),
        ("f32_clean", [Some(&b_f32_0), Some(&b_f32_1)], None),
        (
            "u16_clean",
            [Some(&b_u16_0), Some(&b_u16_1)],
            Some((0.25, -1.0)),
        ),
    ] {
        let mut src = BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blocks);
        if let Some((s, o)) = sc {
            src = src.with_scale_offset(s, o);
        }
        for (plan_name, plan) in [("clean", &plan_clean_exact), ("edge", &plan_edge_exact)] {
            let mut out = [0.0f32; 16 * 16];
            sample_single_band_into::<16>(plan, &src, ResampleMode::Bilinear, &mut out);
            let want_pub = bytes_to_f32s(&render_single_band(plan, &src, &bilinear_style));
            let want_gen = bytes_to_f32s(&render_single_generic::<16, false, false>(
                plan,
                &src,
                &bilinear_style,
            ));
            let tag = format!("{label}_{plan_name}");
            assert_f32_slice_close(&out, &want_pub, 0.0, &tag);
            assert_f32_slice_close(&out, &want_gen, 1e-6, &tag);
        }
    }

    // 2. General resample modes (Nearest, Bilinear, Cubic, Lanczos) + Exact2D plan parity.
    let blk = f32_band(16, 16, false, |c, r| {
        if c == 7 && r == 6 {
            f32::NAN
        } else {
            (r * 16 + c) as f32 * 0.75 - 3.0
        }
    });
    let single_blocks = [Some(&blk)];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &single_blocks);
    let plan_frac = sep_plan::<8>(
        |i| 1.2 + i as f32 * 1.4,
        |i| 1.3 + i as f32 * 1.35,
        (0, 14, 0, 14),
        true,
    );
    for mode in [
        ResampleMode::Nearest,
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        let mut out = [0.0f32; 64];
        sample_single_band_into::<8>(&plan_frac, &src, mode, &mut out);
        let style = SingleBandStyle::default()
            .resample(mode)
            .format(OutputFormat::RawF32);
        let want = bytes_to_f32s(&render_single_band(&plan_frac, &src, &style));
        assert_f32_slice_close(&out, &want, 1e-6, &format!("sample_into_{mode:?}"));
    }

    // 3. Fused 3-band `sample_bands_into` parity on multi-block fractional-coord `RgbU8Channel`.
    let plan_rgb_frac = sep_plan::<16>(
        |i| 0.35 + (i as f32) * 0.91,
        |i| 0.25 + (i as f32) * 0.41,
        (0, 14, 0, 6),
        true,
    );
    let b_r0 = rgb_ch_band(8, 8, 0, None, |c, r| {
        [(r * 8 + c) as u8 * 3, (c * 17) as u8, (r * 23) as u8]
    });
    let b_r1 = rgb_ch_band(8, 8, 0, None, |c, r| {
        [
            ((r * 8 + c) as u8).wrapping_mul(5),
            (c * 19) as u8,
            (r * 29) as u8,
        ]
    });
    let BandData::RgbU8Channel {
        rgb: ref shared0, ..
    } = b_r0.data
    else {
        unreachable!()
    };
    let BandData::RgbU8Channel {
        rgb: ref shared1, ..
    } = b_r1.data
    else {
        unreachable!()
    };
    let mk_ch = |rgb: &Arc<[u8]>, ch: u8| DecodedBand {
        width: 8,
        height: 8,
        data: BandData::RgbU8Channel {
            rgb: Arc::clone(rgb),
            channel: ch,
            nodata: None,
        },
        stats: clean_stats(0.0, 255.0),
    };
    let (b_g0, b_b0) = (mk_ch(shared0, 1), mk_ch(shared0, 2));
    let (b_g1, b_b1) = (mk_ch(shared1, 1), mk_ch(shared1, 2));
    let blks_r = [Some(&b_r0), Some(&b_r1)];
    let blks_g = [Some(&b_g0), Some(&b_g1)];
    let blks_b = [Some(&b_b0), Some(&b_b1)];
    let srcs_rgb = [
        BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blks_r),
        BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blks_g),
        BandSource::new(16, 8, 8, 8, 0, 0, 2, 1, &blks_b),
    ];
    let mut fused_rgb = [0.0f32; 3 * 16 * 16];
    sample_bands_into::<16>(
        &plan_rgb_frac,
        &srcs_rgb,
        ResampleMode::Bilinear,
        &mut fused_rgb,
    );
    for (ch, src_ch) in srcs_rgb.iter().enumerate() {
        let mut single = [0.0f32; 16 * 16];
        sample_single_band_into::<16>(&plan_rgb_frac, src_ch, ResampleMode::Bilinear, &mut single);
        for i in 0..256 {
            assert_eq!(
                fused_rgb[ch * 256 + i].to_bits(),
                single[i].to_bits(),
                "sample_bands_into_rgb_ch{ch}[{i}] must be bit-identical to sample_single_band_into"
            );
        }
    }

    // 4. Signed-zero canonicalization (`-0.0 -> +0.0`) on exact integer grid (`fx == fy == 0.0`)
    //    and half-integer rounding boundary (`[[6, 42], [9, 5]]` at `fx = fy = 0.1f32` -> `9.5`).
    let b_neg_zero = f32_band(8, 8, true, |c, r| if c == 0 && r == 0 { -0.0 } else { 1.0 });
    let blks_nz = [Some(&b_neg_zero)];
    let src_nz = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blks_nz);
    let plan_nz = sep_plan::<4>(|i| i as f32, |i| i as f32, (0, 3, 0, 3), true);
    let mut out_nz = [0.0f32; 16];
    sample_single_band_into::<4>(&plan_nz, &src_nz, ResampleMode::Bilinear, &mut out_nz);
    assert_eq!(out_nz[0].to_bits(), 0.0f32.to_bits());

    let b_half = rgb_ch_band(4, 4, 0, None, |c, r| match (c, r) {
        (0, 0) => [6, 6, 6],
        (1, 0) => [42, 42, 42],
        (0, 1) => [9, 9, 9],
        (1, 1) => [5, 5, 5],
        _ => [0, 0, 0],
    });
    let BandData::RgbU8Channel {
        rgb: ref rgb_half, ..
    } = b_half.data
    else {
        unreachable!()
    };
    let b_half_g = mk_ch_wh(rgb_half, 4, 4, 1);
    let b_half_b = mk_ch_wh(rgb_half, 4, 4, 2);
    let (hr, hg, hb) = ([Some(&b_half)], [Some(&b_half_g)], [Some(&b_half_b)]);
    let srcs_half = [
        BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &hr),
        BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &hg),
        BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &hb),
    ];
    let plan_half = sep_plan::<2>(|_| 0.1f32, |_| 0.1f32, (0, 1, 0, 1), true);
    let mut out_half = [0.0f32; 12];
    sample_bands_into::<2>(
        &plan_half,
        &srcs_half,
        ResampleMode::Bilinear,
        &mut out_half,
    );
    assert_eq!(out_half[0], 9.5f32);

    // 5. Non-square tile grids (`2x1` with `gy >= grid_h` and `1x2` with `gy = 1`) must never
    //    index out of bounds and must match `sample_single_band_into` bit-for-bit.
    //    2x1 sub-grid inside a 16x16 IFD (only row gy=0 fetched; v reaches y=9 -> ty=1, gy=1 >= grid_h=1).
    let srcs_2x1 = [
        BandSource::new(16, 16, 8, 8, 0, 0, 2, 1, &blks_r),
        BandSource::new(16, 16, 8, 8, 0, 0, 2, 1, &blks_g),
        BandSource::new(16, 16, 8, 8, 0, 0, 2, 1, &blks_b),
    ];
    let plan_2x1_oob_y = sep_plan::<8>(
        |i| 0.5 + (i as f32) * 1.8,
        |i| 1.25 + (i as f32) * 1.5,
        (0, 14, 1, 12),
        false,
    );
    let mut out_2x1 = [0.0f32; 3 * 64];
    sample_bands_into::<8>(
        &plan_2x1_oob_y,
        &srcs_2x1,
        ResampleMode::Bilinear,
        &mut out_2x1,
    );
    for (ch, src_ch) in srcs_2x1.iter().enumerate() {
        let mut want = [0.0f32; 64];
        sample_single_band_into::<8>(&plan_2x1_oob_y, src_ch, ResampleMode::Bilinear, &mut want);
        for i in 0..64 {
            assert_eq!(
                out_2x1[ch * 64 + i].to_bits(),
                want[i].to_bits(),
                "2x1 ch={ch} i={i}"
            );
        }
    }

    //    1x2 grid (`grid_w = 1, grid_h = 2`, `8x16` IFD): row `gy = 1` (`y in 8..15`) must take
    //    the fast interior block path and match `sample_single_band_into` bit-for-bit.
    let srcs_1x2 = [
        BandSource::new(8, 16, 8, 8, 0, 0, 1, 2, &blks_r),
        BandSource::new(8, 16, 8, 8, 0, 0, 1, 2, &blks_g),
        BandSource::new(8, 16, 8, 8, 0, 0, 1, 2, &blks_b),
    ];
    let plan_1x2 = sep_plan::<8>(
        |i| 0.25 + (i as f32) * 0.85,
        |i| 0.5 + (i as f32) * 1.9,
        (0, 6, 0, 14),
        true,
    );
    let mut out_1x2 = [0.0f32; 3 * 64];
    sample_bands_into::<8>(&plan_1x2, &srcs_1x2, ResampleMode::Bilinear, &mut out_1x2);
    for (ch, src_ch) in srcs_1x2.iter().enumerate() {
        let mut want = [0.0f32; 64];
        sample_single_band_into::<8>(&plan_1x2, src_ch, ResampleMode::Bilinear, &mut want);
        for i in 0..64 {
            assert_eq!(
                out_1x2[ch * 64 + i].to_bits(),
                want[i].to_bits(),
                "1x2 ch={ch} i={i}"
            );
        }
    }
}

fn mk_ch_wh(rgb: &Arc<[u8]>, width: u32, height: u32, channel: u8) -> DecodedBand {
    DecodedBand {
        width,
        height,
        data: BandData::RgbU8Channel {
            rgb: Arc::clone(rgb),
            channel,
            nodata: None,
        },
        stats: clean_stats(0.0, 255.0),
    }
}

#[test]
fn bilinear_preserves_negative_zero_bits_and_handles_i32_max_saturated_coords() {
    // 1. Multi-block (`2x2`) all-`-0.0f32` grid sampled at exact integer coordinates (`fx = fy = 0.0`)
    //    must preserve `-0.0` sign bit identically to `blend_clean_quad` / `sample_bilinear_outlined`.
    let neg_zero_band = f32_band(8, 8, true, |_, _| -0.0f32);
    let blks_2x2 = [
        Some(&neg_zero_band),
        Some(&neg_zero_band),
        Some(&neg_zero_band),
        Some(&neg_zero_band),
    ];
    let src_2x2 = BandSource::new(16, 16, 8, 8, 0, 0, 2, 2, &blks_2x2);
    let exact_int_plan = sep_plan::<4>(|i| (6 + i) as f32, |i| (6 + i) as f32, (6, 9, 6, 9), true);
    let mut out = [0.0f32; 16];
    sample_single_band_into::<4>(&exact_int_plan, &src_2x2, ResampleMode::Bilinear, &mut out);
    for (idx, &val) in out.iter().enumerate() {
        let u = (6 + (idx % 4)) as f32;
        let v = (6 + (idx / 4)) as f32;
        let want = sample_bilinear_outlined::<true>(&src_2x2, u, v);
        assert_eq!(
            val.to_bits(),
            want.to_bits(),
            "expected -0.0 bit-identity at idx={idx}"
        );
        assert_eq!(
            val.to_bits(),
            (-0.0f32).to_bits(),
            "expected -0.0 at idx={idx}"
        );
    }

    let blks = [Some(&neg_zero_band)];
    let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blks);

    // 2. Finite extreme out-of-bounds coordinates (`2^31`, `-2^31`) that saturate `as i32` to
    //    `i32::MAX` / `i32::MIN` must not overflow `x0 + 1` / `y0 + 1` in debug builds.
    let extreme_plan = sep_plan::<4>(
        |i| {
            if i % 2 == 0 {
                2_147_483_648.0f32
            } else {
                -2_147_483_648.0f32
            }
        },
        |i| if i < 2 { 2_147_483_648.0f32 } else { 1.5f32 },
        (0, 7, 0, 7),
        false,
    );
    sample_single_band_into::<4>(&extreme_plan, &src, ResampleMode::Bilinear, &mut out);
    assert!(out.iter().all(|v| v.is_nan()));

    let rgb: Arc<[u8]> = Arc::from(vec![42u8; 8 * 8 * 3]);
    let b0 = mk_ch_wh(&rgb, 8, 8, 0);
    let b1 = mk_ch_wh(&rgb, 8, 8, 1);
    let b2 = mk_ch_wh(&rgb, 8, 8, 2);
    let r0 = [Some(&b0)];
    let r1 = [Some(&b1)];
    let r2 = [Some(&b2)];
    let rgb_srcs = [
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r0),
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r1),
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r2),
    ];
    let mut rgb_out = [0.0f32; 3 * 16];
    sample_bands_into::<4>(
        &extreme_plan,
        &rgb_srcs,
        ResampleMode::Bilinear,
        &mut rgb_out,
    );
    assert!(rgb_out.iter().all(|v| v.is_nan()));

    // 3. Mixed per-band cleanliness (band 0 clean `-0.0f32`, band 1 clean finite ramp, band 2 dirty
    //    with NaN) must preserve per-band cleanliness (`-0.0` sign bits and `f64` clean lerp
    //    rounding on clean bands 0..1) bit-for-bit identically to `sample_single_band_into`.
    let clean_ramp = f32_band(8, 8, true, |x, y| {
        (x as f32) * 0.37 + (y as f32) * 1.13 + 0.1
    });
    let dirty_nan = f32_band(8, 8, false, |x, y| {
        if (x + y) % 3 == 0 {
            f32::NAN
        } else {
            (x + y) as f32
        }
    });
    let r_b0 = [Some(&neg_zero_band)];
    let r_b1 = [Some(&clean_ramp)];
    let r_b2 = [Some(&dirty_nan)];
    let mixed_srcs = [
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r_b0),
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r_b1),
        BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &r_b2),
    ];
    for plan in [
        exact_int_plan,
        sep_plan::<4>(
            |i| 0.3 + (i as f32) * 1.4,
            |i| 0.7 + (i as f32) * 1.2,
            (0, 6, 0, 6),
            true,
        ),
    ] {
        // Re-clamp `exact_int_plan` coordinates inside `8x8` for the `1x1` grid test.
        let p = if plan.src_pixel_bounds().1 >= 8 {
            sep_plan::<4>(|i| i as f32, |i| i as f32, (0, 3, 0, 3), true)
        } else {
            plan
        };
        let mut got_mixed = [0.0f32; 3 * 16];
        sample_bands_into::<4>(&p, &mixed_srcs, ResampleMode::Bilinear, &mut got_mixed);
        for (ch, src_ch) in mixed_srcs.iter().enumerate() {
            let mut want_ch = [0.0f32; 16];
            sample_single_band_into::<4>(&p, src_ch, ResampleMode::Bilinear, &mut want_ch);
            for i in 0..16 {
                assert_eq!(
                    got_mixed[ch * 16 + i].to_bits(),
                    want_ch[i].to_bits(),
                    "mixed cleanliness mismatch ch={ch} i={i}"
                );
            }
        }
    }
}

// Expected samples are computed from the original typed arrays, independently of
// BandData accessors and the generic renderer. Both rows are identical.
fn check_wide_samples(blk: &DecodedBand, nd: f64, raw: [Option<cogzilla_raster::ScalarValue>; 8]) {
    let blocks = [Some(blk)];
    let xs = std::array::from_fn::<_, 8, _>(|i| i as f32);
    let unpack = |v: cogzilla_raster::ScalarValue, scale: Option<(f64, f64)>| match (v, scale) {
        (cogzilla_raster::ScalarValue::I64(i), Some((s, o))) => {
            cogzilla_raster::unpack_int_f64(i128::from(i), s, o)
        }
        (cogzilla_raster::ScalarValue::U64(u), Some((s, o))) => {
            cogzilla_raster::unpack_int_f64(i128::from(u), s, o)
        }
        (v, Some((s, o))) => v.as_f64() * s + o,
        (v, None) => v.as_f64(),
    };
    for scale in [
        None,
        Some((1.0, -16_777_216.0)),
        Some((1.0 + 2.0_f64.powi(-25), -16_777_216.25)),
    ] {
        let mut src =
            BandSource::new(8, 2, 8, 2, 0, 0, 1, 1, &blocks).with_nodata_override(Some(nd));
        if let Some((s, o)) = scale {
            src = src.with_scale_offset_f64(s, o);
        }
        let expected = raw.map(|v| v.map_or(f64::NAN, |v| unpack(v, scale)));
        let mut row = [0.; 8];
        src.read_row_segment(0, 0, &mut row);
        let mut nearest = [0.; 8];
        SeparableNearestPlan::build::<false>(&xs, &src).sample_row::<false>(&src, 0., &mut nearest);
        let mut bilinear = [0.; 8];
        SeparableBilinearPlan::build(&xs, &src).sample_row::<false>(&src, &xs, 0.5, &mut bilinear);
        let mut rect = [0.; 8];
        let mut wide = [0.; 8];
        crate::copy_band_data_rect_to_f64(
            &blk.data,
            8,
            0,
            0,
            8,
            1,
            &mut wide,
            8,
            0,
            0,
            Some(nd),
            scale,
            false,
        );
        crate::copy_band_data_rect_to_f32_with_f64_scale(
            &blk.data,
            8,
            0,
            0,
            8,
            1,
            &mut rect,
            8,
            0,
            0,
            Some(nd),
            scale.map(|(s, o)| (f64::from(s as f32), f64::from(o as f32))),
            false,
        );
        for (i, v) in expected.into_iter().enumerate() {
            let x = i as u32;
            let (re, im) = src.sample_complex_inbounds(x, 0);
            for got in [
                src.sample_f64_checked(i as i32, 0),
                src.sample_complex_f64_checked(i as i32, 0).0,
                wide[i],
            ] {
                assert!(
                    got.to_bits() == v.to_bits() || (got.is_nan() && v.is_nan()),
                    "x={i} nd={nd} got={got} expected={v}"
                );
            }
            assert!(if v.is_nan() { im.is_nan() } else { im == 0. });
            let want = v as f32;
            for got in [src.sample_inbounds(x, 0), re, row[i], nearest[i]] {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "x={i} nd={nd} scale={scale:?} got={got} expected={want}"
                );
            }
            assert!(
                bilinear[i] == want || (bilinear[i].is_nan() && want.is_nan()),
                "bilinear x={i} nd={nd} got={} expected={want}",
                bilinear[i]
            );
            let want = raw[i].map_or(f32::NAN, |v| {
                unpack(
                    v,
                    scale.map(|(s, o)| (f64::from(s as f32), f64::from(o as f32))),
                ) as f32
            });
            assert!(rect[i].to_bits() == want.to_bits() || (rect[i].is_nan() && want.is_nan()));
        }
    }
}

#[test]
fn wide_float_native_oracle() {
    let values = [
        16_777_216.,
        16_777_217.,
        16_777_215.,
        16_777_216.75,
        0.1,
        f64::from(0.1f32),
        -0.,
        f64::NAN,
    ];
    let blk = f64_band(8, 2, false, |x, _| values[x as usize]);
    for nd in [16_777_216., 16_777_217., 0.1, 0., f64::NAN] {
        check_wide_samples(
            &blk,
            nd,
            values
                .map(|v| (v != nd && !v.is_nan()).then_some(cogzilla_raster::ScalarValue::F64(v))),
        );
    }
}

#[test]
fn wide_integer_native_oracle() {
    let signed = [
        1 << 24,
        (1 << 24) + 1,
        1 << 53,
        (1 << 53) + 1,
        i64::MIN,
        i64::MIN + 1,
        i64::MAX,
        0,
    ];
    let unsigned = [
        1 << 24,
        (1 << 24) + 1,
        1 << 53,
        (1 << 53) + 1,
        u64::MAX,
        u64::MAX - 1,
        0,
        1,
    ];
    for nd in [
        1i128 << 24,
        (1 << 24) + 1,
        1 << 53,
        -(1 << 63),
        1 << 63,
        1 << 64,
        0,
    ] {
        let blk = i64_band(8, 2, None, None, |x, _| signed[x as usize]);
        check_wide_samples(
            &blk,
            nd as f64,
            signed.map(|v| (i128::from(v) != nd).then_some(cogzilla_raster::ScalarValue::I64(v))),
        );
        let blk = u64_band(8, 2, None, |x, _| unsigned[x as usize]);
        check_wide_samples(
            &blk,
            nd as f64,
            unsigned.map(|v| (i128::from(v) != nd).then_some(cogzilla_raster::ScalarValue::U64(v))),
        );
    }
    let blk = u64_band(8, 2, Some(u64::MAX), |x, _| unsigned[x as usize]);
    check_wide_samples(
        &blk,
        0.1,
        unsigned.map(|v| (v != u64::MAX).then_some(cogzilla_raster::ScalarValue::U64(v))),
    );
}

#[test]
fn wide_render_matches_native_taps() {
    let base = 16_777_216.;
    let blk = f64_band(8, 8, true, |x, y| base + 1. + f64::from((x + y) % 2) * 0.5);
    let blocks = [Some(&blk)];
    let plan = sep_plan::<4>(
        |i| 0.5 + 2. * i as f32,
        |i| 0.5 + 2. * i as f32,
        (0, 7, 0, 7),
        true,
    );
    for nd in [None, Some(base), Some(base + 1.)] {
        let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks)
            .with_nodata_override(nd)
            .with_scale_offset_f64(1., -base);
        // Materialize independent f32 taps *after* exact comparison and subtraction.
        let reference = f32_band(8, 8, nd != Some(base + 1.), |x, y| {
            if (x + y) % 2 == 1 {
                1.5
            } else if nd == Some(base + 1.) {
                f32::NAN
            } else {
                1.
            }
        });
        let refs = [Some(&reference)];
        let oracle = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &refs);
        for mode in [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Lanczos,
            ResampleMode::Average,
            ResampleMode::Mode,
        ] {
            let style = SingleBandStyle::default()
                .resample(mode)
                .format(OutputFormat::RawF32);
            let actual = bytes_to_f32s(&render_single_band(&plan, &src, &style));
            let expected = bytes_to_f32s(&render_single_band(&plan, &oracle, &style));
            assert_f32_slice_close(&actual, &expected, 1e-5, &format!("{mode:?} nd={nd:?}"));
        }
    }
}

#[test]
fn wide_partial_nearest_keeps_direct_integer_rounding_and_masks() {
    // One unit above an f32 midpoint. Rounding via f64 loses that unit.
    let v = (1i64 << 53) + (1 << 29) + 1;
    assert_ne!(v as f32, v as f64 as f32);
    let values = [v, i64::MAX, i64::MAX - 1, 1 << 53, (1 << 53) + 1, v];
    let blk = i64_band(
        6,
        1,
        Some(i64::MAX),
        Some(Box::new([1, 1, 1, 1, 1, 0])),
        |x, _| values[x as usize],
    );
    let blocks = [Some(&blk)];
    // Last two requested columns are missing, forcing the partial-block loop.
    let src = BandSource::new(8, 1, 8, 1, 0, 0, 1, 1, &blocks)
        .with_nodata_override(Some((1i64 << 53) as f64));
    let xs = std::array::from_fn::<_, 8, _>(|i| i as f32);
    let mut row = [0.; 8];
    SeparableNearestPlan::build::<false>(&xs, &src).sample_row::<false>(&src, 0., &mut row);
    let expected = [
        v as f32,
        f32::NAN,
        (i64::MAX - 1) as f32,
        f32::NAN,
        ((1i64 << 53) + 1) as f32,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    assert_f32_slice_close(&row, &expected, 0., "partial nearest");
    assert_eq!(src.sample_inbounds(0, 0), v as f32);
    assert_eq!(src.sample_complex_inbounds(0, 0), (v as f32, 0.));
}

#[test]
fn large_origin_single_block_ramp() {
    let band = f32_band(256, 256, true, |x, _| x as f32);
    let blocks = [Some(&band)];
    let base = 196608 * 256;
    let o = cogzilla_proj::PlanOrigin { col: base, row: 0 };
    let src = BandSource::new(1 << 26, 256, 256, 256, 196608, 0, 1, 1, &blocks).with_origin(o);
    let mut plan = sep_plan::<128>(|i| i as f32, |i| i as f32, (base, base + 128, 0, 128), true);
    let CoordPlan::Separable1D { origin, .. } = &mut plan else {
        panic!()
    };
    *origin = o;
    assert_eq!(SingleBlockRef::from_source(&src).unwrap().base_col(), 0);
    for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
        assert!(super::super::clean_sampler(&plan, mode)(&src));
        let style = SingleBandStyle::default()
            .resample(mode)
            .format(OutputFormat::RawF32);
        let out = bytes_to_f32s(&render_single_band(&plan, &src, &style));
        assert_eq!(out.len(), 128 * 128);
        for (i, x) in out.iter().enumerate() {
            assert_eq!(*x, (i % 128) as f32);
        }
    }
}

#[test]
fn local_and_absolute_plans_agree_for_every_mode() {
    use ResampleMode::*;
    let band = f32_band(32, 32, true, |x, y| (x * x + y * 5) as f32);
    let blocks = [Some(&band)];
    let source = || BandSource::new(32, 32, 32, 32, 0, 0, 1, 1, &blocks);
    let o = cogzilla_proj::PlanOrigin { col: 14, row: 17 };
    let src = source();
    let local = source().with_origin(o);
    for step in [1., 2.] {
        let pos = |i: usize| 6.5 + i as f32 * step;
        let bounds = (6, 22, 6, 22);
        let plans = |origin: cogzilla_proj::PlanOrigin| {
            let mut sep = sep_plan::<8>(
                |i| pos(i) - origin.col as f32,
                |i| pos(i) - origin.row as f32,
                bounds,
                true,
            );
            let mut exact = exact_plan::<8>(
                |x, y| (pos(x) - origin.col as f32, pos(y) - origin.row as f32),
                bounds,
                true,
            );
            if let CoordPlan::Separable1D { origin: p, .. } = &mut sep {
                *p = origin;
            }
            if let CoordPlan::Exact2D { origin: p, .. } = &mut exact {
                *p = origin;
            }
            let grid = cogzilla_proj::GridPlan::<8>::try_build_at(origin, 32, 32, |x, y| {
                (6.5 + x * f64::from(step), 6.5 + y * f64::from(step))
            })
            .unwrap();
            [sep, exact, CoordPlan::Grid2D(grid)]
        };
        for (abs, rel) in plans(Default::default()).iter().zip(plans(o)) {
            for mode in [
                Nearest,
                Bilinear,
                Cubic,
                CubicSpline,
                Lanczos,
                Average,
                Mode,
                Gauss,
                Rms,
                Min,
                Max,
                Med,
                Q1,
                Q3,
                Sum,
            ] {
                let mut a = [0.; 64];
                let mut b = [0.; 64];
                sample_single_band_into(abs, &src, mode, &mut a);
                sample_single_band_into(&rel, &local, mode, &mut b);
                assert_f32_slice_close(&a, &b, 1e-4, &format!("{mode:?} {rel:?}"));
            }
        }
    }
}

#[test]
fn unscale_cancellation_separable_runs() {
    // Even exactly representable coefficients can lose a unit in the product.
    for (raw, scale, offset) in [
        (1., -16_777_216., 16_777_217.),
        (3., 5_592_407., -16_777_220.),
    ] {
        let band = f32_band_strided(8, 2, 8, true, |_, _| raw);
        let blocks = [Some(&band)];
        let src =
            BandSource::new(8, 2, 8, 2, 0, 0, 1, 1, &blocks).with_scale_offset_f64(scale, offset);
        let xs = std::array::from_fn::<_, 8, _>(|i| i as f32 * 0.75);
        let mut out = [0.; 8];
        SeparableNearestPlan::build::<false>(&xs, &src).sample_row::<false>(&src, 0., &mut out);
        assert_eq!(out, [1.; 8]);
        SeparableBilinearPlan::build(&xs, &src).sample_row::<false>(&src, &xs, 0.5, &mut out);
        assert_eq!(out, [1.; 8]);
    }
}
