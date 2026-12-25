//! Unit tests for `cogzilla_kernel::render`.

use std::sync::Arc;

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_raster::SampleType;

use super::dem::{HillshadeRowParams, eval_hillshade_row_clean};
use super::rgb::{
    CleanRgbNearestPlan, bilinear_rgb_single_block_row, sample_rgb_bilinear_row_clean,
    sample_rgb_nearest_row_clean,
};
use super::single_band::{render_single_generic, render_single_specialized};
use super::*;

fn clean_stats(min: f32, max: f32) -> BlockStats {
    BlockStats {
        all_nodata: false,
        no_nodata: true,
        min,
        max,
    }
}

fn f32_band(w: u32, h: u32, min: f32, max: f32, f: impl Fn(u32, u32) -> f32) -> DecodedBand {
    let mut slab = AlignedF32Slab::filled((w * h) as usize, 0.0);
    let dst = slab.as_mut_slice();
    for r in 0..h {
        for c in 0..w {
            dst[(r * w + c) as usize] = f(c, r);
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: clean_stats(min, max),
    }
}

fn u8_band(w: u32, h: u32, f: impl Fn(usize) -> u8) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U8 {
            data: (0..(w * h) as usize).map(f).collect(),
            nodata: None,
        },
        stats: clean_stats(0.0, 255.0),
    }
}

fn u16_band(w: u32, h: u32, f: impl Fn(usize) -> u16) -> DecodedBand {
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: (0..(w * h) as usize).map(f).collect(),
            nodata: None,
        },
        stats: clean_stats(0.0, 4000.0),
    }
}

fn rgb_u8_bands(w: u32, h: u32, rgb: Arc<[u8]>) -> [DecodedBand; 3] {
    std::array::from_fn(|ch| DecodedBand {
        width: w,
        height: h,
        data: BandData::RgbU8Channel {
            rgb: Arc::clone(&rgb),
            channel: ch as u8,
            nodata: None,
        },
        stats: clean_stats(0.0, 255.0),
    })
}

fn single_src<'a>(b: &'a [Option<&'a DecodedBand>; 1]) -> BandSource<'a> {
    let d = b[0].unwrap();
    BandSource::new(d.width, d.height, d.width, d.height, 0, 0, 1, 1, b)
}

fn sep_plan<const N: usize>(
    (u0, du): (f32, f32),
    (v0, dv): (f32, f32),
    (src_min_col, src_max_col): (i32, i32),
    (src_min_row, src_max_row): (i32, i32),
) -> CoordPlan<N> {
    CoordPlan::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(|i| u0 + (i as f32) * du)),
        v: Box::new(std::array::from_fn(|i| v0 + (i as f32) * dv)),
        src_min_col,
        src_max_col,
        src_min_row,
        src_max_row,
        all_in_bounds: true,
    }
}

fn raw_f32_style(
    min: f32,
    max: f32,
    colormap: ColormapName,
    resample: ResampleMode,
) -> SingleBandStyle {
    SingleBandStyle {
        rescale_min: min,
        rescale_max: max,
        colormap,
        resample,
        format: OutputFormat::RawF32,
    }
}

fn read_f32<const N: usize>(buf: &[u8], ch: usize, r: usize, c: usize) -> f32 {
    let off = ((ch * N * N) + r * N + c) * 4;
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

/// The colour-map entry that shares its palette index with the entry before it.
fn merged_entry(pal: &crate::colormap::NodataPalette) -> u8 {
    (1..=255u8)
        .find(|&v| pal.index(v - 1) == pal.index(v))
        .expect("one entry is merged")
}

const HILLSHADE_PARAMS: HillshadeRowParams = HillshadeRowParams {
    azimuth_deg: 315.0,
    altitude_deg: 45.0,
    z_factor: 1.0,
    ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
};

#[test]
#[should_panic(expected = "short hillshade row or output")]
fn hillshade_rejects_short_row0() {
    eval_hillshade_row_clean::<8>(
        [&[0.0; 9], &[0.0; 10], &[0.0; 10]],
        HILLSHADE_PARAMS,
        &mut [0; 8],
    );
}

#[test]
#[should_panic(expected = "short hillshade row or output")]
fn hillshade_rejects_short_row1() {
    eval_hillshade_row_clean::<8>(
        [&[0.0; 10], &[0.0; 9], &[0.0; 10]],
        HILLSHADE_PARAMS,
        &mut [0; 8],
    );
}

#[test]
#[should_panic(expected = "short hillshade row or output")]
fn hillshade_rejects_short_row2() {
    eval_hillshade_row_clean::<8>(
        [&[0.0; 10], &[0.0; 10], &[0.0; 9]],
        HILLSHADE_PARAMS,
        &mut [0; 8],
    );
}

#[test]
#[should_panic(expected = "short hillshade row or output")]
fn hillshade_rejects_short_output() {
    eval_hillshade_row_clean::<8>(
        [&[0.0; 10], &[0.0; 10], &[0.0; 10]],
        HILLSHADE_PARAMS,
        &mut [0; 7],
    );
}

#[test]
fn bilinear_positive_i32_overflow_selects_last_pair() {
    let u_coords = [2147483648.0_f32; 9];
    let row = [1.0, 2.0, 3.0, 4.0];
    let mut out = [0.0; 9];
    bilinear_row_flat_dispatch(&u_coords, 0, &row, &row, 0.0, &mut out);
    assert_eq!(out, [3.0; 9]);
}

#[test]
fn flat_hillshade_matches_scalar_tail_at_byte_boundary() {
    let params = HillshadeRowParams {
        altitude_deg: 6.078,
        ..HILLSHADE_PARAMS
    };
    let mut out = [0; 9];
    eval_hillshade_row_clean::<9>([&[0.0; 11]; 3], params, &mut out);
    assert_eq!(out, [out[8]; 9]);
}

#[test]
fn hillshade_nan_dot_stays_zero_on_reversed_ramp() {
    let params = HillshadeRowParams {
        z_factor: 4.0,
        ramp: cogzilla_raster::RescaleSpec::new(255.0, 0.0),
        ..HILLSHADE_PARAMS
    };
    // Scaling the finite south gradient overflows, giving infinity / infinity.
    let mut out = [255; 9];
    eval_hillshade_row_clean::<9>([&[0.0; 11], &[0.0; 11], &[f32::MAX; 11]], params, &mut out);
    assert_eq!(out, [0; 9]);
}

#[test]
fn clean_hillshade_matches_horn_on_quadratic_surfaces() {
    // Horn and the kernel's centered differences agree for degree <= 2.
    // Width 19 exercises full SIMD vectors and a scalar tail.
    for (a, b, c, d, e) in [
        (0., 0., 0., 0., 0.),
        (2., -3., 0., 0., 0.),
        (-1., 2., 0.25, 0.5, 1.),
        (3., 1., -0.5, -2., 0.25),
    ] {
        let grid: [[f32; 21]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|col| {
                let x = col as f32 - 10.;
                let y = r as f32 - 1.;
                100. + a * x + b * y + c * x * x + d * x * y + e * y * y
            })
        });
        let [north, middle, south] = grid.map(|row| row.map(f64::from));
        for (az, alt) in [(315_f64, 45_f64), (90., 12.), (183., 76.), (27., 32.)] {
            let (sin_az, cos_az) = az.to_radians().sin_cos();
            let (sin_alt, cos_alt) = alt.to_radians().sin_cos();
            for (z, cell) in [(1_f64, 1_f64), (0.25, 2.), (3., 0.5), (2., 30.)] {
                // The row API assumes unit square cells.
                let params = HillshadeRowParams {
                    azimuth_deg: az as f32,
                    altitude_deg: alt as f32,
                    z_factor: (z / cell) as f32,
                    ..HILLSHADE_PARAMS
                };
                let mut out = [0; 19];
                eval_hillshade_row_clean::<19>(
                    grid.each_ref().map(|row| row.as_slice()),
                    params,
                    &mut out,
                );
                for (i, actual) in out.into_iter().enumerate() {
                    let column = |j: usize| north[j] + 2. * middle[j] + south[j];
                    let row = |r: &[f64]| r[i] + 2. * r[i + 1] + r[i + 2];
                    let east = (column(i + 2) - column(i)) * z / (8. * cell);
                    let down = (row(&south) - row(&north)) * z / (8. * cell);
                    let dot = (sin_alt + cos_alt * (down * cos_az - east * sin_az))
                        / (1. + east * east + down * down).sqrt();
                    // Cogzilla maps signed illumination to the full byte range.
                    let expected = ((1. + dot) * 127.5) as u8;
                    // WASM SIMD rounds to nearest, native kernels truncate.
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "pixel {i}, {params:?}, cell {cell}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_nodata_palette_keeps_the_colour_map_s_colours() {
    for name in [
        ColormapName::Viridis,
        ColormapName::Terrain,
        ColormapName::Grayscale,
    ] {
        let lut = name.lut();
        let pal = build_plte_nodata(lut);
        let plte = pal.plte();
        let merged = merged_entry(pal);
        let mut off = 0;
        for v in 0..=255u8 {
            let at = usize::from(pal.index(v));
            assert!(at >= 1, "index 0 is the transparent one");
            let got = &plte[at * 3..at * 3 + 3];
            let want = lut.rgb_table()[usize::from(v)];
            if got != want {
                off += 1;
                assert_eq!(v, merged, "only the merged entry may take another colour");
                assert!(
                    (0..3).all(|k| got[k].abs_diff(want[k]) <= 4),
                    "{name:?}: {got:?} for {want:?}"
                );
            }
        }
        if matches!(name, ColormapName::Viridis) {
            assert_eq!(off, 0);
        }
    }
}

#[test]
fn fused_rgb_bilinear_matches_scalar_for_u8_u16_and_f32() {
    let plan = sep_plan::<32>((1.25, 1.73), (2.35, 1.61), (1, 60), (2, 60));
    let (tw, th) = (64u32, 64u32);
    let b_u8 = [
        u8_band(tw, th, |i| ((i * 7 + 3) % 256) as u8),
        u8_band(tw, th, |i| ((i * 11 + 17) % 256) as u8),
        u8_band(tw, th, |i| ((i * 13 + 29) % 256) as u8),
    ];
    let b_u16 = [
        u16_band(tw, th, |i| ((i * 37 + 100) % 20000) as u16),
        u16_band(tw, th, |i| ((i * 53 + 200) % 20000) as u16),
        u16_band(tw, th, |i| ((i * 71 + 300) % 20000) as u16),
    ];
    let b_f32 = [
        f32_band(tw, th, 0.0, 1.0, |c, r| {
            (((r * tw + c) as usize * 19) % 1000) as f32 * 0.001
        }),
        f32_band(tw, th, 0.0, 1.0, |c, r| {
            (((r * tw + c) as usize * 23) % 1000) as f32 * 0.001
        }),
        f32_band(tw, th, 0.0, 1.0, |c, r| {
            (((r * tw + c) as usize * 29) % 1000) as f32 * 0.001
        }),
    ];

    for (name, bands, mins, maxs) in [
        ("u8", &b_u8, [0.0f32; 3], [255.0f32; 3]),
        ("u16", &b_u16, [500.0; 3], [19500.0; 3]),
        ("f32", &b_f32, [0.0; 3], [1.0; 3]),
    ] {
        let refs: [[Option<&DecodedBand>; 1]; 3] = std::array::from_fn(|k| [Some(&bands[k])]);
        let srcs: [BandSource<'_>; 3] = std::array::from_fn(|k| single_src(&refs[k]));
        let ramps = cogzilla_raster::RescaleSpec::rgb(mins, maxs);
        for py in 0..32 {
            let (mut fused, mut scalar) = ([0u8; 32 * 3], [0u8; 32 * 3]);
            sample_rgb_bilinear_row_clean(&plan, py, &srcs, ramps, &mut fused);
            for_each_pixel_in_row(&plan, py, |px, u, v| {
                for k in 0..3 {
                    scalar[px * 3 + k] = ramps[k].apply_u8(sample_bilinear::<true>(&srcs[k], u, v));
                }
            });
            for i in 0..fused.len() {
                assert!(
                    (fused[i] as i32 - scalar[i] as i32).abs() <= 1,
                    "{name} row {py} idx {i}: {} vs {}",
                    fused[i],
                    scalar[i]
                );
            }
        }
    }
}

#[test]
fn terrain_encodings_quantize_before_narrowing() {
    assert_eq!(encode_terrain_rgb(372.85_f64), [1, 149, 48]);
    assert_eq!(encode_terrain_rgb(-0.05_f64), [1, 134, 160]);
    // Float32 sources really are on the other side of each half-step.
    assert_eq!(encode_terrain_rgb(372.85_f32), [1, 149, 49]);
    assert_eq!(encode_terrain_rgb(-0.05_f32), [1, 134, 159]);
    let custom = DemAlgorithm::TerrainRgbCustom {
        spec: crate::TerrainRgbSpec::new(-1000.0, 0.1).unwrap(),
        nodata_height: None,
    };
    assert_eq!(encode_terrain_pixel(custom, 372.85_f64), [0, 53, 160]);

    // Just below the first Terrarium fraction above 1000 m.
    let elevation = 1000.003905_f64;
    assert_eq!(encode_terrarium_rgb(elevation), [131, 232, 0]);
    assert_eq!(encode_terrarium_rgb(elevation as f32), [131, 232, 1]);
}

#[test]
fn terrain_float64_tile_uses_absolute_coordinates_and_preserves_missing() {
    let band = DecodedBand {
        width: 3,
        height: 3,
        data: BandData::F64(Box::new([
            0.,
            0.,
            0.,
            0.,
            372.85,
            -0.05,
            0.,
            1000.003905,
            f64::NAN,
        ])),
        stats: BlockStats {
            no_nodata: false,
            ..clean_stats(-1., 1001.)
        },
    };
    let blocks = [Some(&band)];
    let mut plan = sep_plan::<2>((0., 1.), (0., 1.), (1, 2), (1, 2));
    let CoordPlan::Separable1D { origin, .. } = &mut plan else {
        unreachable!()
    };
    *origin = cogzilla_proj::PlanOrigin { col: 1, row: 1 };
    let src = single_src(&blocks).with_origin(*origin);
    for mode in [ResampleMode::Nearest, ResampleMode::Bilinear] {
        let rgb = DemAlgorithm::TerrainRgb {
            nodata_height: None,
        };
        let pixels = render_terrain_tile(&plan, &src, rgb, mode, OutputFormat::RawRgba);
        assert_eq!(&pixels[..8], &[1, 149, 48, 255, 1, 134, 160, 255]);
        assert_eq!(&pixels[12..], &[0; 4]);
        let terrarium = DemAlgorithm::Terrarium {
            nodata_height: Some(0.),
        };
        let pixels = render_terrain_tile(&plan, &src, terrarium, mode, OutputFormat::RawRgba);
        assert_eq!(&pixels[8..], &[131, 232, 0, 255, 128, 0, 0, 255]);
    }
}

#[test]
fn terrain_encodings_round_trip_accurately() {
    for &elev in &[-430.5f32, -10.25, 0.0, 123.45, 2450.7, 8848.86] {
        let [r, g, b] = encode_terrarium_rgb(elev);
        let dec_terr = (r as f64 * 256.0 + g as f64 + b as f64 / 256.0) - 32768.0;
        assert!(
            (dec_terr - elev as f64).abs() < 0.005,
            "terrarium {elev}: {dec_terr}"
        );

        let [mr, mg, mb] = encode_terrain_rgb(elev);
        let dec_mb = -10000.0 + ((mr as u32 * 65536 + mg as u32 * 256 + mb as u32) as f64 * 0.1);
        assert!(
            (dec_mb - elev as f64).abs() <= 0.055,
            "terrainrgb {elev}: {dec_mb}"
        );
    }
}

#[test]
fn terrain_encodings_mask_or_write_nodata_height_where_there_is_no_sample() {
    use super::dem::{terrain_missing_planes, terrain_missing_rgba};
    let terrarium = |nodata_height| DemAlgorithm::Terrarium { nodata_height };
    let terrain_rgb = |nodata_height| DemAlgorithm::TerrainRgb { nodata_height };

    // Unasked: masked, transparent black.
    assert_eq!(terrain_missing_rgba(terrarium(None)), [0, 0, 0, 0]);
    assert_eq!(terrain_missing_rgba(terrain_rgb(None)), [0, 0, 0, 0]);
    assert!(
        terrain_missing_planes(terrarium(None))
            .iter()
            .all(|v| v.is_nan())
    );
    // A height that is not a number is no height.
    assert_eq!(
        terrain_missing_rgba(terrarium(Some(f32::NAN))),
        [0, 0, 0, 0]
    );

    // Asked: that height, as data.
    let [r, g, b] = encode_terrarium_rgb(-12.5);
    assert_eq!(terrain_missing_rgba(terrarium(Some(-12.5))), [r, g, b, 255]);
    assert_eq!(
        terrain_missing_planes(terrarium(Some(-12.5))),
        [f32::from(r), f32::from(g), f32::from(b)]
    );
    let [r, g, b] = encode_terrain_rgb(250.0);
    assert_eq!(
        terrain_missing_rgba(terrain_rgb(Some(250.0))),
        [r, g, b, 255]
    );

    // Not an elevation encoding: transparent black.
    let contours = DemAlgorithm::Contours {
        increment: 10.0,
        thickness: 1,
        minz: 0.0,
        maxz: 100.0,
    };
    assert_eq!(terrain_missing_rgba(contours), [0, 0, 0, 0]);
    assert_eq!(terrain_missing_rgba(DemAlgorithm::Aspect), [0, 0, 0, 0]);
}

#[test]
fn dem_aspect_just_west_of_north_wraps_to_zero() {
    let grid = DemPlaneGrid {
        w: 2,
        h: 2,
        halo: 0,
        dx_m: 1.0,
        dy_m: 1.0,
    };
    let aspect = eval_dem_scalar_plane(&[0.0, 1e-7, 1.0, 0.0], grid, DemAlgorithm::Aspect);
    assert!((0.0..360.0).contains(&aspect[0]), "aspect = {}", aspect[0]);
    assert_eq!(aspect[0], 0.0);
}

#[test]
fn dem_stencil_matches_analytical_flat_and_45deg_east_ramp() {
    let inv_dx = 0.1f32;
    let flat = |alg| {
        eval_dem_stencil(
            DemStencil3x3::cross(500.0, 500.0, 500.0, 500.0, 500.0),
            inv_dx,
            inv_dx,
            alg,
        )
    };
    assert!(flat(DemAlgorithm::Slope { z_factor: 1.0 }).abs() < 1e-4);
    assert_eq!(
        flat(DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0
        }),
        217.0
    );

    let ramp = |alg| {
        eval_dem_stencil(
            DemStencil3x3::cross(100.0, 110.0, 100.0, 90.0, 100.0),
            inv_dx,
            inv_dx,
            alg,
        )
    };
    assert!((ramp(DemAlgorithm::Slope { z_factor: 1.0 }) - 45.0).abs() < 1e-3);
    assert!((ramp(DemAlgorithm::Aspect) - 90.0).abs() < 1e-3);
    let edge = eval_dem_stencil(
        DemStencil3x3::cross(100.0, f32::NAN, 100.0, 90.0, 100.0),
        inv_dx,
        inv_dx,
        DemAlgorithm::Slope { z_factor: 1.0 },
    );
    assert!((edge - 45.0).abs() < 1e-3);
}

#[test]
fn hillshade_is_titilers() {
    let titiler = |z: &[[f64; 3]; 3], azimuth: f64, altitude: f64, zx: f64| -> f64 {
        let (x, y) = (
            0.5 * (z[2][1] - z[0][1]) * zx,
            0.5 * (z[1][2] - z[1][0]) * zx,
        );
        let (slope, aspect) = (
            std::f64::consts::FRAC_PI_2 - (x * x + y * y).sqrt().atan(),
            (-x).atan2(y),
        );
        let (az, alt) = ((360.0 - azimuth).to_radians(), altitude.to_radians());
        (255.0 * (alt.sin() * slope.sin() + alt.cos() * slope.cos() * (az - aspect).cos() + 1.0)
            / 2.0)
            .max(0.0)
    };
    let patches = [
        [
            [100.0, 103.0, 109.0],
            [98.0, 101.0, 107.0],
            [91.0, 97.0, 104.0],
        ],
        [[0.0; 3]; 3],
        [
            [500.0, 480.0, 470.0],
            [520.0, 505.0, 471.0],
            [560.0, 530.0, 500.0],
        ],
    ];
    for z in &patches {
        for (azimuth, altitude, zx) in [
            (45.0, 45.0, 1.0),
            (200.0, 20.0, 1.0),
            (0.0, 60.0, 3.0),
            (360.0, -30.0, 0.5),
        ] {
            let want = titiler(z, azimuth, altitude, zx);
            let alg = DemAlgorithm::Hillshade {
                azimuth_deg: ((azimuth - 90.0) as f32).rem_euclid(360.0),
                altitude_deg: altitude as f32,
                z_factor: zx as f32,
            };
            let f = |r: usize, c: usize| z[r][c] as f32;
            let got = eval_dem_stencil(
                DemStencil3x3::cross(f(0, 1), f(1, 0), f(1, 1), f(1, 2), f(2, 1)),
                1.0,
                1.0,
                alg,
            );
            assert!(
                got == got.trunc() && (got as f64 - want.trunc()).abs() < 1e-9,
                "{z:?} {azimuth} {altitude} {zx}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn dem_adjacent_tiles_have_zero_boundary_seam() {
    let band = f32_band(64, 64, 0.0, 1000.0, |c, r| {
        1000.0 - 10.0 * (c as f32) - 5.0 * (r as f32)
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);
    let style = raw_f32_style(0.0, 90.0, ColormapName::Viridis, ResampleMode::Bilinear);
    let left = render_dem_algorithm(
        &sep_plan::<32>((10.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        DemAlgorithm::Slope { z_factor: 1.0 },
        2.5,
        &style,
    );
    let right = render_dem_algorithm(
        &sep_plan::<32>((18.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        DemAlgorithm::Slope { z_factor: 1.0 },
        2.5,
        &style,
    );
    let expected = read_f32::<32>(&left, 0, 16, 16);
    for py in 0..32 {
        for v in [
            read_f32::<32>(&left, 0, py, 31),
            read_f32::<32>(&right, 0, py, 0),
            read_f32::<32>(&left, 0, 0, py),
            read_f32::<32>(&left, 0, 31, py),
        ] {
            assert!(
                (v - expected).abs() < 1e-3,
                "seam at {py}: {v} vs {expected}"
            );
        }
    }
}

#[test]
fn simd_cubic_and_hillshade_match_scalar() {
    let band = f32_band(512, 512, 900.0, 2100.0, |c, r| {
        let (x, y) = (c as f32 * 0.07, r as f32 * 0.09);
        1500.0 + 400.0 * x.sin() * y.cos() + 120.0 * (x * 1.7 + y * 0.5).cos()
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);

    // 1. SIMD sample_cubic vs scalar reference.
    for i in 0..64 {
        let (u, v) = (10.13 + (i as f32) * 3.71, 12.29 + (i as f32) * 3.53);
        let fast = sample_cubic(&src, u, v);
        let ((x0, fx), (y0, fy)) = (fast_floor_i32(u), fast_floor_i32(v));
        let (wx, wy) = (cubic_weights(fx), cubic_weights(fy));
        let ref_val: f32 = (0..4)
            .map(|j| {
                (0..4)
                    .map(|k| src.sample_checked(x0 + k - 1, y0 + j - 1) * wx[k as usize])
                    .sum::<f32>()
                    * wy[j as usize]
            })
            .sum();
        assert!(
            (fast - ref_val).abs() < 1e-3,
            "cubic mismatch at ({u},{v}): {fast} vs {ref_val}"
        );
    }

    // 2. SIMD hillshade row vs scalar eval_dem_stencil.
    let r0: [f32; 258] = std::array::from_fn(|i| src.sample_inbounds(i as u32 + 10, 10));
    let r1: [f32; 258] = std::array::from_fn(|i| src.sample_inbounds(i as u32 + 10, 11));
    let r2: [f32; 258] = std::array::from_fn(|i| src.sample_inbounds(i as u32 + 10, 12));
    let mut simd_out = [0u8; 256];
    eval_hillshade_row_clean::<256>(
        [&r0, &r1, &r2],
        HillshadeRowParams {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 2.0,
            ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
        },
        &mut simd_out,
    );
    let alg = DemAlgorithm::Hillshade {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 2.0,
    };
    for px in 0..256 {
        let c = px + 1;
        let scalar_u8 = HILLSHADE_PARAMS.ramp.apply_u8(eval_dem_stencil(
            DemStencil3x3::cross(r0[c], r1[c - 1], r1[c], r1[c + 1], r2[c]),
            1.0,
            1.0,
            alg,
        ));
        assert!(
            (simd_out[px] as i32 - scalar_u8 as i32).abs() <= 1,
            "px={px}: {} vs {scalar_u8}",
            simd_out[px]
        );
    }

    // 3. Smoke-test 256x256 cubic hillshade PNG.
    let plan = sep_plan::<256>((10.0, 1.5), (10.0, 1.5), (10, 400), (10, 400));
    let style = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: crate::colormap_catalog::parse_catalog_name("gray").unwrap(),
        resample: ResampleMode::Cubic,
        format: OutputFormat::Png,
    };
    let png = render_dem_algorithm(&plan, &src, alg, 30.0, &style);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn dem_anisotropic_spacing_matches_exact_slope() {
    let slope = eval_dem_stencil(
        DemStencil3x3::cross(5.0, 0.0, 5.0, 10.0, 5.0),
        0.2,
        0.1,
        DemAlgorithm::Slope { z_factor: 1.0 },
    );
    assert!(
        (slope - 45.0).abs() < 1e-4,
        "expected 45.0° slope, got {slope}"
    );
}

#[test]
fn multidirectional_hillshade_flat_contrast_and_seamless() {
    let multi = DemAlgorithm::MultidirectionalHillshade {
        altitude_deg: 30.0,
        z_factor: 1.0,
    };
    assert_eq!(
        eval_dem_stencil(
            DemStencil3x3::cross(500.0, 500.0, 500.0, 500.0, 500.0),
            1.0,
            1.0,
            multi
        ),
        191.0
    );

    let gentle: Vec<f32> = (0..32 * 32)
        .map(|i| {
            let x = (i % 32) as f32 - 15.5;
            12.0 * (-x * x / 18.0).exp()
        })
        .collect();
    let sample_at = |r: usize, c: usize, alg| {
        eval_dem_stencil(
            DemStencil3x3::cross(
                gentle[(r - 1) * 32 + c],
                gentle[r * 32 + c - 1],
                gentle[r * 32 + c],
                gentle[r * 32 + c + 1],
                gentle[(r + 1) * 32 + c],
            ),
            1.0,
            1.0,
            alg,
        )
    };
    let single_n = DemAlgorithm::Hillshade {
        azimuth_deg: 0.0,
        altitude_deg: 30.0,
        z_factor: 1.0,
    };
    assert!((sample_at(16, 13, single_n) - sample_at(16, 18, single_n)).abs() <= 1.0);
    assert!(sample_at(16, 13, multi) - sample_at(16, 18, multi) >= 60.0);

    let alt = 30.0f64.to_radians();
    for deg in (0..360).step_by(15) {
        let a = (deg as f64).to_radians();
        let (gx, gy) = (-a.sin() as f32, a.cos() as f32);
        let got = eval_dem_stencil(
            DemStencil3x3::cross(100.0 - gy, 100.0 - gx, 100.0, 100.0 + gx, 100.0 + gy),
            1.0,
            1.0,
            multi,
        );
        let slope = std::f64::consts::FRAC_PI_2
            - (gx as f64 * gx as f64 + gy as f64 * gy as f64)
                .sqrt()
                .atan();
        let explicit: f64 = [225.0f64, 270.0, 315.0, 360.0]
            .iter()
            .map(|&th_d| {
                let th = th_d.to_radians();
                0.5 * (a - th).sin().powi(2)
                    * ((alt.sin() * slope.sin() + alt.cos() * slope.cos() * (th - a).cos()) * 127.5
                        + 127.5)
            })
            .sum();
        assert!(
            (got - explicit.clamp(0.0, 255.0).trunc() as f32).abs() <= 1.0,
            "bearing {deg}°"
        );
    }

    let band = f32_band(64, 64, 0.0, 1000.0, |c, r| {
        1000.0 - 10.0 * (c as f32) - 5.0 * (r as f32)
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);
    let style = raw_f32_style(
        0.0,
        255.0,
        crate::colormap_catalog::parse_catalog_name("gray").unwrap(),
        ResampleMode::Bilinear,
    );
    let left = render_dem_algorithm(
        &sep_plan::<32>((10.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        multi,
        2.5,
        &style,
    );
    let right = render_dem_algorithm(
        &sep_plan::<32>((18.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        multi,
        2.5,
        &style,
    );
    let expected = read_f32::<32>(&left, 0, 16, 16);
    for py in 0..32 {
        assert_eq!(read_f32::<32>(&left, 0, py, 31), expected);
        assert_eq!(read_f32::<32>(&right, 0, py, 0), expected);
    }
}

#[test]
fn shaded_relief_oklab_neutral_flat_3plane_npy_and_seamless() {
    for rgb in [
        [0, 97, 71],
        [238, 224, 152],
        [180, 120, 80],
        [240, 240, 240],
        [30, 80, 175],
    ] {
        for alt_deg in [20.0f32, 30.0, 45.0, 75.0] {
            let flat_dot = alt_deg.to_radians().sin();
            let same = oklab_modulate_rgb(rgb, flat_dot, flat_dot, 0.85);
            assert!(
                (0..3).all(|c| rgb[c].abs_diff(same[c]) <= 1),
                "{rgb:?} alt={alt_deg}: {same:?}"
            );
        }
        assert_eq!(oklab_modulate_rgb(rgb, 0.99, 0.5, 0.0), rgb);
    }

    let band = f32_band(64, 64, 400.0, 4000.0, |c, r| {
        400.0 + 35.0 * (c as f32) + 15.0 * (r as f32)
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);
    let sr_alg = DemAlgorithm::ShadedRelief {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.5,
        blend_intensity: 0.6,
        multidirectional: true,
        cast_shadows: false,
        ambient_svf: 0.0,
        shadow_radius: 32,
        penumbra_deg: 0.53,
    };
    let style_png = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 4000.0,
        colormap: crate::colormap_catalog::parse_catalog_name("terrain").unwrap(),
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Png,
    };
    let png = render_dem_algorithm(
        &sep_plan::<32>((10.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        sr_alg,
        2.5,
        &style_png,
    );
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert!(matches!(png[25], 2 | 6));

    let style_raw = SingleBandStyle {
        format: OutputFormat::RawF32,
        ..style_png
    };
    let left = render_dem_algorithm(
        &sep_plan::<32>((10.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        sr_alg,
        2.5,
        &style_raw,
    );
    let overlap = render_dem_algorithm(
        &sep_plan::<32>((14.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        sr_alg,
        2.5,
        &style_raw,
    );
    let right = render_dem_algorithm(
        &sep_plan::<32>((18.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        sr_alg,
        2.5,
        &style_raw,
    );
    assert_eq!(left.len(), 32 * 32 * 4 * 3);
    for py in 0..32 {
        for ch in 0..3 {
            assert_eq!(
                read_f32::<32>(&left, ch, py, 31),
                read_f32::<32>(&overlap, ch, py, 15)
            );
            assert_eq!(
                read_f32::<32>(&right, ch, py, 0),
                read_f32::<32>(&overlap, ch, py, 16)
            );
        }
    }
}

#[test]
fn curvature_matches_analytical_paraboloid_hemisphere_and_coastline() {
    let (dx, dy, a, b, c, x0, y0) = (10.0_f64, 15.0, 2.0e-4, -1.0e-4, 1.5e-4, 25.0, -30.0);
    let z = |ix: i32, iy: i32| -> f32 {
        let (x, y) = (x0 + (ix as f64) * dx, y0 + (iy as f64) * dy);
        (a * x * x + c * x * y + b * y * y) as f32
    };
    let stencil = DemStencil3x3::new(
        z(-1, 1),
        z(0, 1),
        z(1, 1),
        z(-1, 0),
        z(0, 0),
        z(1, 0),
        z(-1, -1),
        z(0, -1),
        z(1, -1),
    );
    let (p, q, zxx, zyy, zxy) = (
        2.0 * a * x0 + c * y0,
        c * x0 + 2.0 * b * y0,
        2.0 * a,
        2.0 * b,
        c,
    );
    let (s2, w1) = (p * p + q * q, 1.0 + p * p + q * q);
    let want_mean =
        ((1.0 + q * q) * zxx - 2.0 * p * q * zxy + (1.0 + p * p) * zyy) / (2.0 * w1 * w1.sqrt());
    let want_prof = (p * p * zxx + 2.0 * p * q * zxy + q * q * zyy) / (s2 * w1 * w1.sqrt());
    let want_plan = (q * q * zxx - 2.0 * p * q * zxy + p * p * zyy) / (s2 * s2.sqrt());
    let want_tang = (q * q * zxx - 2.0 * p * q * zxy + p * p * zyy) / (s2 * w1.sqrt());
    let want_gaus = (zxx * zyy - zxy * zxy) / (w1 * w1);

    for (kind, want) in [
        (CurvatureKind::Mean, want_mean),
        (CurvatureKind::Profile, want_prof),
        (CurvatureKind::Planform, want_plan),
        (CurvatureKind::Tangential, want_tang),
        (CurvatureKind::Gaussian, want_gaus),
    ] {
        let got = eval_dem_stencil(
            stencil,
            (1.0 / dx) as f32,
            (1.0 / dy) as f32,
            DemAlgorithm::Curvature {
                kind,
                z_factor: 1.0,
            },
        ) as f64;
        assert!((got - want).abs() < 1e-6, "{kind:?}: {got} vs {want}");
    }
    assert!((want_mean - 0.5 * (want_prof + want_tang)).abs() < 1e-12);

    // Sphere z = sqrt(R^2 - x^2 - y^2): constant H = -1/R, K = +1/R^2 at apex & off-axis.
    let (r, h) = (1000.0_f64, 15.0_f64);
    let inv_h = (1.0 / h) as f32;
    let sphere_at = |x: f64, y: f64| {
        let val = |ox: f64, oy: f64| (r * r - (x + ox).powi(2) - (y + oy).powi(2)).sqrt() as f32;
        DemStencil3x3::new(
            val(-h, h),
            val(0.0, h),
            val(h, h),
            val(-h, 0.0),
            val(0.0, 0.0),
            val(h, 0.0),
            val(-h, -h),
            val(0.0, -h),
            val(h, -h),
        )
    };
    let apex = sphere_at(0.0, 0.0);
    assert!(
        (eval_dem_stencil(
            apex,
            inv_h,
            inv_h,
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Mean,
                z_factor: 1.0
            }
        ) as f64
            + 1.0 / r)
            .abs()
            < 1e-5
    );
    assert!(
        (eval_dem_stencil(
            apex,
            inv_h,
            inv_h,
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Gaussian,
                z_factor: 1.0
            }
        ) as f64
            - 1.0 / (r * r))
            .abs()
            < 1e-8
    );
    assert_eq!(
        eval_dem_stencil(
            apex,
            inv_h,
            inv_h,
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Profile,
                z_factor: 1.0
            }
        ),
        0.0
    );

    let off = sphere_at(300.0, -400.0);
    for kind in [
        CurvatureKind::Mean,
        CurvatureKind::Profile,
        CurvatureKind::Tangential,
    ] {
        assert!(
            (eval_dem_stencil(
                off,
                inv_h,
                inv_h,
                DemAlgorithm::Curvature {
                    kind,
                    z_factor: 1.0
                }
            ) as f64
                + 1.0 / r)
                .abs()
                < 2e-5
        );
    }
    assert!(
        (eval_dem_stencil(
            off,
            inv_h,
            inv_h,
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Gaussian,
                z_factor: 1.0
            }
        ) as f64
            - 1.0 / (r * r))
            .abs()
            < 1e-8
    );

    let coast = DemStencil3x3::new(f32::NAN, 102.0, 103.0, 99.0, 100.0, 101.0, 97.0, 98.0, 99.0);
    for kind in [
        CurvatureKind::Mean,
        CurvatureKind::Profile,
        CurvatureKind::Planform,
        CurvatureKind::Tangential,
        CurvatureKind::Gaussian,
    ] {
        assert!(
            eval_dem_stencil(
                coast,
                0.1,
                0.1,
                DemAlgorithm::Curvature {
                    kind,
                    z_factor: 1.0
                }
            )
            .is_finite()
        );
    }
}

#[test]
fn curvature_adjacent_tiles_have_zero_boundary_seam() {
    let band = f32_band(64, 64, -100.0, 100.0, |c, r| {
        let (x, y) = (c as f64 * 10.0, (63.0 - r as f64) * 10.0);
        (0.0001 * x * x + 0.00008 * x * y - 0.00005 * y * y) as f32
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);
    let style = raw_f32_style(
        -0.05,
        0.05,
        crate::colormap_catalog::parse_catalog_name("rdbu_r").unwrap(),
        ResampleMode::Bilinear,
    );
    let alg = DemAlgorithm::Curvature {
        kind: CurvatureKind::Mean,
        z_factor: 1.0,
    };
    let left = render_dem_algorithm(
        &sep_plan::<32>((10.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        alg,
        2.5,
        &style,
    );
    let right = render_dem_algorithm(
        &sep_plan::<32>((18.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        alg,
        2.5,
        &style,
    );
    let overlap = render_dem_algorithm(
        &sep_plan::<32>((14.0, 0.25), (10.0, 0.25), (2, 50), (2, 50)),
        &src,
        alg,
        2.5,
        &style,
    );
    for py in 1..31 {
        assert!(
            (read_f32::<32>(&right, 0, py, 0) - read_f32::<32>(&overlap, 0, py, 16)).abs() < 1e-6
        );
        assert!(
            (read_f32::<32>(&left, 0, py, 31) - read_f32::<32>(&overlap, 0, py, 15)).abs() < 1e-6
        );
    }
}

#[test]
fn tri_roughness_and_tpi_match_gdal_and_brute_force_multiscale() {
    let s = DemStencil3x3::new(10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0);
    let nbrs = [10.0f64, 12.0, 14.0, 8.0, 11.0, 6.0, 9.0, 15.0];
    let want_tri = nbrs.iter().map(|&v| (v - 25.0).powi(2)).sum::<f64>().sqrt() as f32;
    let want_tpi = (25.0 - nbrs.iter().sum::<f64>() / 8.0) as f32;

    for (alg, inv, want, tol) in [
        (DemAlgorithm::Tri { normalize: false }, 1.0, want_tri, 1e-5),
        (
            DemAlgorithm::Tri { normalize: true },
            0.02,
            want_tri * 0.02,
            1e-5,
        ),
        (
            DemAlgorithm::Roughness { normalize: false },
            1.0,
            19.0,
            1e-6,
        ),
        (
            DemAlgorithm::Roughness { normalize: true },
            0.02,
            19.0 * 0.02,
            1e-6,
        ),
        (
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: false,
            },
            1.0,
            want_tpi,
            1e-5,
        ),
        (
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: true,
            },
            0.02,
            want_tpi * 0.02,
            1e-5,
        ),
    ] {
        assert!(
            (eval_dem_stencil(s, inv, inv, alg) - want).abs() < tol,
            "{alg:?}"
        );
    }

    let s_inf = DemStencil3x3::new(
        f32::INFINITY,
        12.0,
        14.0,
        8.0,
        25.0,
        f32::NEG_INFINITY,
        f32::NAN,
        9.0,
        15.0,
    );
    for alg in [
        DemAlgorithm::Tri { normalize: false },
        DemAlgorithm::Tri { normalize: true },
        DemAlgorithm::Roughness { normalize: false },
        DemAlgorithm::Roughness { normalize: true },
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false,
        },
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: true,
        },
    ] {
        assert!(
            eval_dem_stencil(s_inf, 1.0, 1.0, alg).is_finite(),
            "{alg:?}"
        );
    }

    for (w, h, r) in [
        (17usize, 13usize, 1usize),
        (17, 13, 2),
        (29, 23, 7),
        (41, 31, 16),
    ] {
        let (rw, rh) = (w + 2 * r, h + 2 * r);
        let plane: Vec<f32> = (0..rh * rw)
            .map(|idx| match idx % 37 {
                0 => f32::NAN,
                19 => f32::INFINITY,
                29 => f32::NEG_INFINITY,
                _ => 500.0 + (((idx % rw) * 13 + (idx / rw) * 7) % 100) as f32 * 1.25,
            })
            .collect();
        let got = eval_tpi_windowed(&plane, w, h, r);
        assert_eq!(got.len(), w * h);
        for py in 0..h {
            for px in 0..w {
                let zc = plane[(py + r) * rw + (px + r)];
                let gv = got[py * w + px];
                if !zc.is_finite() {
                    assert!(gv.is_nan());
                    continue;
                }
                let (mut sum, mut cnt) = (0.0f64, 0usize);
                for dy in -(r as isize)..=(r as isize) {
                    for dx in -(r as isize)..=(r as isize) {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let v = plane[((py as isize + r as isize + dy) as usize) * rw
                            + ((px as isize + r as isize + dx) as usize)];
                        if v.is_finite() {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                }
                let want = if cnt == 0 {
                    0.0
                } else {
                    ((zc as f64) - sum / (cnt as f64)) as f32
                };
                assert!(
                    (gv - want).abs() < 1e-4,
                    "TPI({w}x{h}, r={r}) ({px},{py}): {gv} vs {want}"
                );
            }
        }
    }
}

#[test]
fn tpi_radius_16_adjacent_tiles_have_zero_boundary_seam() {
    let band = f32_band(128, 128, 500.0, 1500.0, |c, r| {
        let (x, y) = (c as f64, r as f64);
        (1000.0 + 120.0 * (x * 0.11).sin() * (y * 0.09).cos() + 0.5 * x - 0.3 * y) as f32
    });
    let blks = [Some(&band)];
    let src = single_src(&blks);
    let style = raw_f32_style(
        -50.0,
        50.0,
        crate::colormap_catalog::parse_catalog_name("rdbu_r").unwrap(),
        ResampleMode::Bilinear,
    );
    let alg = DemAlgorithm::Tpi {
        radius: 16,
        radius_m: None,
        normalize: false,
    };
    let left = render_dem_algorithm(
        &sep_plan::<32>((32.0, 1.0), (48.0, 1.0), (32, 64), (48, 80)),
        &src,
        alg,
        30.0,
        &style,
    );
    let right = render_dem_algorithm(
        &sep_plan::<32>((64.0, 1.0), (48.0, 1.0), (64, 96), (48, 80)),
        &src,
        alg,
        30.0,
        &style,
    );
    let overlap = render_dem_algorithm(
        &sep_plan::<32>((48.0, 1.0), (48.0, 1.0), (48, 80), (48, 80)),
        &src,
        alg,
        30.0,
        &style,
    );
    for py in 0..32 {
        assert!(
            (read_f32::<32>(&left, 0, py, 31) - read_f32::<32>(&overlap, 0, py, 15)).abs() < 1e-4
        );
        assert!(
            (read_f32::<32>(&right, 0, py, 0) - read_f32::<32>(&overlap, 0, py, 16)).abs() < 1e-4
        );
    }
}

#[test]
fn npy_v1_header_is_64_byte_aligned_and_valid() {
    let raw = Bytes::from_iter([1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()));
    let npy = wrap_raw_f32_as_npy(raw.clone(), 1, 2, 2);
    assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
    let total_hdr = 10 + u16::from_le_bytes([npy[8], npy[9]]) as usize;
    assert_eq!(total_hdr % 64, 0);
    let dict = std::str::from_utf8(&npy[10..total_hdr]).unwrap();
    assert!(
        dict.contains("'descr': '<f4'")
            && dict.contains("'fortran_order': False")
            && dict.contains("'shape': (1, 2, 2)")
            && dict.ends_with('\n')
    );
    assert_eq!(&npy[total_hdr..], raw.as_ref());
}

#[test]
fn sample_rgb_nearest_row_clean_matches_scalar() {
    let (tw, th) = (64u32, 64u32);
    let n_px = (tw * th) as usize;
    let plan = sep_plan::<256>((1.2, 0.23), (2.4, 0.22), (1, 62), (2, 62));

    let check = |bands: &[DecodedBand; 3], maxs: [f32; 3], mins: [f32; 3], label: &str| {
        let ramps = cogzilla_raster::RescaleSpec::rgb(mins, maxs);
        let refs: [[Option<&DecodedBand>; 1]; 3] = std::array::from_fn(|k| [Some(&bands[k])]);
        let srcs: [BandSource<'_>; 3] = std::array::from_fn(|k| single_src(&refs[k]));
        let (mut fast, mut ref_row) = (vec![0u8; 256 * 3], vec![0u8; 256 * 3]);
        for py in [0usize, 17, 128, 255] {
            sample_rgb_nearest_row_clean(&plan, py, &srcs, ramps, &mut fast);
            for_each_pixel_in_row(&plan, py, |px, u, v| {
                for k in 0..3 {
                    ref_row[px * 3 + k] = ramps[k].apply_u8(sample_nearest::<true>(&srcs[k], u, v));
                }
            });
            assert_eq!(fast, ref_row, "{label} py={py}");
        }
    };

    let rgb_arc: Arc<[u8]> = (0..n_px * 3).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let rgb = rgb_u8_bands(tw, th, rgb_arc);
    check(&rgb, [255.0; 3], [0.0; 3], "RgbU8 identity");
    check(
        &rgb,
        [180.0, 338.75, 132.5],
        [10.0, 20.0, 5.0],
        "RgbU8 rescaled",
    );

    let u8b = [
        u8_band(tw, th, |i| ((i * 13 + 7) % 256) as u8),
        u8_band(tw, th, |i| ((i * 29 + 7) % 256) as u8),
        u8_band(tw, th, |i| ((i * 53 + 7) % 256) as u8),
    ];
    check(&u8b, [255.0; 3], [0.0; 3], "U8 identity");

    let u16b = [
        u16_band(tw, th, |i| ((i * 17 + 100) % 4096) as u16),
        u16_band(tw, th, |i| ((i * 31 + 100) % 4096) as u16),
        u16_band(tw, th, |i| ((i * 47 + 100) % 4096) as u16),
    ];
    check(&u16b, [3100.0; 3], [100.0; 3], "U16 rescaled");

    let f32b = [
        f32_band(tw, th, 0.0, 255.0, |c, r| (r * tw + c) as f32 * 0.01),
        f32_band(tw, th, 0.0, 255.0, |c, r| (r * tw + c) as f32 * 0.017),
        f32_band(tw, th, 0.0, 255.0, |c, r| (r * tw + c) as f32 * 0.023),
    ];
    check(&f32b, [100.0; 3], [0.0; 3], "F32 rescaled");
}

#[test]
fn single_block_u16_u8_and_rgb_separable_fast_paths_match_scalar() {
    let (tw, th) = (64u32, 64u32);
    let n_px = (tw * th) as usize;
    let plan = sep_plan::<256>((1.25, 60.0 / 255.0), (1.75, 59.5 / 255.0), (1, 62), (1, 62));
    let CoordPlan::Separable1D { ref u, ref v, .. } = plan else {
        unreachable!()
    };

    let u16_a = u16_band(tw, th, |i| ((i * 29 + 17) % 3500) as u16);
    let u8_a = u8_band(tw, th, |i| ((i * 7 + 5) & 0xFF) as u8);
    let (s_u16_a, s_u8_a) = ([Some(&u16_a)], [Some(&u8_a)]);
    let (bs_u16_a, bs_u8_a) = (single_src(&s_u16_a), single_src(&s_u8_a));

    for (label, bs) in [("U16", &bs_u16_a), ("U8", &bs_u8_a)] {
        for (is_bilin, resample) in [
            (false, ResampleMode::Nearest),
            (true, ResampleMode::Bilinear),
        ] {
            let style = raw_f32_style(0.0, 255.0, ColormapName::Viridis, resample);
            let got = if is_bilin {
                render_single_specialized::<256, true, true>(&plan, bs, &style)
            } else {
                render_single_specialized::<256, false, true>(&plan, bs, &style)
            };
            for py in 0..256 {
                for px in 0..256 {
                    let g = read_f32::<256>(&got, 0, py, px);
                    let e = if is_bilin {
                        sample_bilinear::<true>(bs, u[px], v[py])
                    } else {
                        sample_nearest::<true>(bs, u[px], v[py])
                    };
                    assert!(
                        (g - e).abs() <= 1e-3,
                        "{label} bilin={is_bilin} ({px},{py}): {g} vs {e}"
                    );
                }
            }
        }
    }

    // 2. render_expr_vm on U16 pair (Nearest + Bilinear).
    #[cfg(feature = "expr-vm")]
    {
        let u16_b = u16_band(tw, th, |i| ((i * 13 + 211) % 3500) as u16);
        let s_u16_b = [Some(&u16_b)];
        let prog = crate::expr_vm::Program::compile("(b1 - b2) / (b1 + b2 + 1.0)").unwrap();
        let pair = [single_src(&s_u16_a), single_src(&s_u16_b)];
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let got = render_expr_vm(
                &plan,
                &pair,
                &prog,
                &raw_f32_style(-1.0, 1.0, ColormapName::Viridis, resample),
                (tw, th),
            );
            for py in 0..256 {
                for px in 0..256 {
                    let sample = |src: &BandSource<'_>| match resample {
                        ResampleMode::Bilinear => sample_bilinear::<true>(src, u[px], v[py]),
                        _ => sample_nearest::<true>(src, u[px], v[py]),
                    };
                    let (v1, v2) = (sample(&pair[0]), sample(&pair[1]));
                    assert!(
                        (read_f32::<256>(&got, 0, py, px) - (v1 - v2) / (v1 + v2 + 1.0)).abs()
                            <= 1e-4
                    );
                }
            }
        }
    }

    // 3. Interleaved RgbU8Channel on Separable1D.
    let rgb = rgb_u8_bands(
        tw,
        th,
        (0..n_px * 3)
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect(),
    );
    let refs: [[Option<&DecodedBand>; 1]; 3] = std::array::from_fn(|k| [Some(&rgb[k])]);
    let rgb_srcs: [BandSource<'_>; 3] = std::array::from_fn(|k| single_src(&refs[k]));
    for (mins, maxs) in [
        ([0.0; 3], [255.0; 3]),
        ([10.0, 20.0, 30.0], [220.0, 230.0, 240.0]),
    ] {
        let ramps = cogzilla_raster::RescaleSpec::rgb(mins, maxs);
        let np = CleanRgbNearestPlan::build(&plan, &rgb_srcs, ramps);
        let (mut row_fast, mut row_ref) = ([0u8; 256 * 3], [0u8; 256 * 3]);
        for py in [0usize, 13, 128, 255] {
            np.sample_row(&plan, py, &rgb_srcs, ramps, &mut row_fast);
            sample_rgb_nearest_row_clean(&plan, py, &rgb_srcs, ramps, &mut row_ref);
            assert_eq!(row_fast, row_ref);

            sample_rgb_bilinear_row_clean(&plan, py, &rgb_srcs, ramps, &mut row_fast);
            for px in 0..256 {
                for ch_i in 0..3 {
                    let exp = ramps[ch_i].apply_u8(sample_bilinear::<true>(
                        &rgb_srcs[ch_i],
                        u[px],
                        v[py],
                    ));
                    assert!((row_fast[px * 3 + ch_i] as i32 - exp as i32).abs() <= 1);
                }
            }
        }
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn render_expr_vm_masks_oob_pixels_for_constant_and_where_expressions() {
    let plan = CoordPlan::<16>::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(|i| i as f32 - 8.0)),
        v: Box::new(std::array::from_fn(|i| i as f32)),
        src_min_col: -8,
        src_max_col: 7,
        src_min_row: 0,
        src_max_row: 15,
        all_in_bounds: false,
    };
    let style = raw_f32_style(0.0, 10.0, ColormapName::Grayscale, ResampleMode::Nearest);

    let out_const = render_expr_vm(
        &plan,
        &[],
        &crate::expr_vm::Program::compile("1").unwrap(),
        &style,
        (16, 16),
    );
    assert!(read_f32::<16>(&out_const, 0, 0, 0).is_nan());
    assert_eq!(read_f32::<16>(&out_const, 0, 0, 8), 1.0);

    let band = u8_band(16, 16, |_| 2);
    let refs = [Some(&band)];
    let src = [single_src(&refs)];
    let out_where = render_expr_vm(
        &plan,
        &src,
        &crate::expr_vm::Program::compile("where(1, 5, b1)").unwrap(),
        &style,
        (16, 16),
    );
    assert!(read_f32::<16>(&out_where, 0, 0, 0).is_nan());
    assert_eq!(read_f32::<16>(&out_where, 0, 0, 8), 5.0);
}

#[cfg(feature = "expr-vm")]
#[test]
fn expr_focal_adjacent_tiles_have_zero_boundary_seam() {
    let band = f32_band(128, 128, -2.0, 3.0, |c, r| {
        ((c as f64 * 0.17).sin() * (r as f64 * 0.13).cos() + 0.5 + 0.01 * c as f64) as f32
    });
    let blks = [Some(&band)];
    let src = [single_src(&blks)];
    let style = raw_f32_style(-5.0, 5.0, ColormapName::Grayscale, ResampleMode::Bilinear);

    for expr in [
        "focal_min(focal_max(b1 > 0.5, 3), 3)",
        "focal_mean(b1, 4)",
        "focal_std(b1, 3)",
        "grad(b1)",
    ] {
        let prog = crate::expr_vm::Program::compile(expr).unwrap();
        let left = render_expr_vm(
            &sep_plan::<32>((32.0, 1.0), (48.0, 1.0), (32, 64), (48, 80)),
            &src,
            &prog,
            &style,
            (128, 128),
        );
        let right = render_expr_vm(
            &sep_plan::<32>((64.0, 1.0), (48.0, 1.0), (64, 96), (48, 80)),
            &src,
            &prog,
            &style,
            (128, 128),
        );
        let overlap = render_expr_vm(
            &sep_plan::<32>((48.0, 1.0), (48.0, 1.0), (48, 80), (48, 80)),
            &src,
            &prog,
            &style,
            (128, 128),
        );
        for py in 0..32 {
            assert!(
                (read_f32::<32>(&left, 0, py, 31) - read_f32::<32>(&overlap, 0, py, 15)).abs()
                    < 1e-6,
                "{expr} left py={py}"
            );
            assert!(
                (read_f32::<32>(&right, 0, py, 0) - read_f32::<32>(&overlap, 0, py, 16)).abs()
                    < 1e-6,
                "{expr} right py={py}"
            );
        }
    }
}

/// Golden bytes of the `.npy` float32 writers: header in full, length and SHA-256 of whole arrays.
mod npy_golden_tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha256_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn header(dict: &str, pad: usize) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&((dict.len() + pad + 1) as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.push(b'\n');
        out
    }

    fn planes(bands: usize, height: u32, width: u32, seed: u32) -> Vec<u8> {
        let count = bands * height as usize * width as usize;
        let (mut state, mut out) = (seed, Vec::with_capacity(count * 4));
        for _ in 0..count {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = match (state >> 16) % 11 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => ((state >> 8) as i32 - (1 << 23)) as f32 / 1000.0,
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn f32_header_bytes_are_pinned() {
        for (bands, height, width, dict, pad) in [
            (
                1usize,
                2u32,
                2u32,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2, 2), }",
                55usize,
            ),
            (
                3,
                256,
                256,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 256, 256), }",
                51,
            ),
            (
                4,
                7,
                13,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 7, 13), }",
                54,
            ),
            (
                10,
                1024,
                512,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (10, 1024, 512), }",
                49,
            ),
            (
                2,
                12345,
                1,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 12345, 1), }",
                51,
            ),
            (
                0,
                0,
                0,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (0, 0, 0), }",
                55,
            ),
            (
                usize::MAX,
                u32::MAX,
                u32::MAX,
                "{'descr': '<f4', 'fortran_order': False, 'shape': (18446744073709551615, 4294967295, 4294967295), }",
                18,
            ),
        ] {
            let got = encode_npy_f32_header(bands, height, width);
            assert_eq!((got.len(), got), (128, header(dict, pad)));
        }
    }

    #[test]
    fn f32_small_arrays_are_pinned_in_full() {
        let le = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let nan = f32::NAN;
        let values = [1.5, nan, f32::NEG_INFINITY, -2.0];
        let exp = [
            header(
                "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2, 2), }",
                55,
            ),
            le(&values),
        ]
        .concat();
        assert_eq!(
            wrap_raw_f32_as_npy(Bytes::from(le(&values)), 1, 2, 2).as_ref(),
            exp.as_slice()
        );
        assert_eq!(
            wrap_raw_f32_as_npy_with_mask(Bytes::from(le(&values)), 1, 2, 2, false).as_ref(),
            exp.as_slice()
        );

        let exp = [
            header(
                "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 2), }",
                55,
            ),
            le(&values),
            le(&[255.0, 0.0, 0.0, 255.0]),
        ]
        .concat();
        assert_eq!(
            wrap_raw_f32_as_npy_with_mask(Bytes::from(le(&values)), 1, 2, 2, true).as_ref(),
            exp.as_slice()
        );

        let values = [nan, 1.0, f32::INFINITY, nan, nan, -0.0];
        let exp = [
            header(
                "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 1, 2), }",
                55,
            ),
            le(&values),
            le(&[0.0, 255.0]),
        ]
        .concat();
        assert_eq!(
            wrap_raw_f32_as_npy_with_mask(Bytes::from(le(&values)), 3, 1, 2, true).as_ref(),
            exp.as_slice()
        );

        let exp = [
            header(
                "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3, 3), }",
                55,
            ),
            le(&[nan; 18]),
        ]
        .concat();
        assert_eq!(
            empty_tile_bytes(3, OutputFormat::Npy, 2).as_ref(),
            exp.as_slice()
        );
    }

    #[test]
    fn f32_arrays_are_pinned_by_length_and_digest() {
        let cases: [(usize, u32, u32, bool, usize, usize, &str); 14] = [
            (
                1,
                2,
                2,
                false,
                0,
                144,
                "a2f108947a23fd0bf4a45863a61642c8737f4a737de4ae562e04a90bc71c05f4",
            ),
            (
                1,
                2,
                2,
                true,
                0,
                160,
                "d0037009d0ba0f13e146d568787c345a423ec2907d6cb00b31000ec65258a30b",
            ),
            (
                3,
                1,
                5,
                true,
                0,
                208,
                "bf56f2c2b8000609fb42496e22e5f943de6b0a877470fe254d27cb89cab7e05f",
            ),
            (
                3,
                7,
                13,
                false,
                0,
                1220,
                "17cdaaea973e5db420409f60adeab2ee13586b2544a1a5fc1ba1ef7f07e74e6d",
            ),
            (
                3,
                7,
                13,
                true,
                0,
                1584,
                "9d14efff4748fd24de1c2a71c6ad4847fa1ea5b8f5f522fcfe69edefd28c9a39",
            ),
            (
                1,
                256,
                256,
                false,
                0,
                262272,
                "7d0665ee74caf962f474512cae016c2846cd45d6196a7f1651a73156b3dcc705",
            ),
            (
                1,
                256,
                256,
                true,
                0,
                524416,
                "020d46b447418a8fe60c40d93f4fc624d2149590ad38d6d38ee90130a725a835",
            ),
            (
                3,
                256,
                256,
                true,
                0,
                1048704,
                "2eb4f63e99fb4a12b94f3a397ed4bd1e6e33e7ce715ad8de64aa5eca21adc716",
            ),
            (
                3,
                512,
                512,
                false,
                0,
                3145856,
                "87028dd38eb31c700fef51f6918423e0674e54af6bf0106d9cef4eedbd1e7337",
            ),
            (
                1,
                1000,
                3,
                true,
                0,
                24128,
                "0ec5029e87634968585a837ed56567549724a34e4a8c77bb196626a3269fe510",
            ),
            (
                2,
                1,
                1024,
                true,
                0,
                12416,
                "58b72da7c4d034a04afe596f22dda8eea4c670780a1258d5629959694db7ac6f",
            ),
            (
                4,
                12345,
                1,
                true,
                0,
                247028,
                "8e8bf86438d0a349a9780d8e920d24537ea1292fbf9e629eb88273ef25ba4c34",
            ),
            (
                3,
                9,
                17,
                true,
                150,
                2426,
                "530137fad2f5a61fa10aa1043ed85832f2155ed0a9624fd94ecb8a9e1b9c4e33",
            ),
            (
                0,
                5,
                6,
                true,
                0,
                248,
                "7225ef713825a642977bb6c7f903da5f140d1920d95aae073503dd2be4fdcc62",
            ),
        ];
        for (i, (bands, height, width, mask, cut, len, digest)) in cases.into_iter().enumerate() {
            let mut raw = planes(bands, height, width, 0x9E37_79B9 ^ i as u32);
            raw.truncate(raw.len() - cut);
            let got =
                wrap_raw_f32_as_npy_with_mask(Bytes::from(raw.clone()), bands, height, width, mask);
            assert_eq!(
                (got.len(), sha256_hex(&got).as_str()),
                (len, digest),
                "case {i}"
            );
            if !mask {
                assert_eq!(
                    got,
                    wrap_raw_f32_as_npy(Bytes::from(raw), bands, height, width)
                );
            }
        }
    }

    #[test]
    fn empty_npy_tiles_are_pinned_by_length_and_digest() {
        for (size, bands, len, digest) in [
            (
                256u32,
                1usize,
                262272usize,
                "820ec7e5f3dfd5b867b3fd2e8d56e43f8c6afe3bde4a76720a77eafefdfd002f",
            ),
            (
                256,
                3,
                786560,
                "803f28ae94e98efe8807f4fe51b0772f36d8318ba550ec45e5135cb70496d5de",
            ),
            (
                512,
                1,
                1048704,
                "845324c7127f73c5a480b5b24d1a9b228c802e837171d77a33994bae555550cd",
            ),
            (
                64,
                2,
                32896,
                "85a5dff8aa70b4e8df6b7455d9c44fcce85905cec33692d1b4c2776edfee5cee",
            ),
            (
                1,
                5,
                148,
                "a5497f607d665ebcbf609c18495d17f61a4f30eb9107430f00f8c94f791dc6a5",
            ),
        ] {
            let got = empty_tile_bytes(size, OutputFormat::Npy, bands);
            assert_eq!((got.len(), sha256_hex(&got).as_str()), (len, digest));
        }
    }
}

/// The typed `.npy` writer, SIMD tail/edge invariants, and horizon DEM algorithms.
mod npy_typed_tests {
    use super::*;

    const KINDS: [(SampleType, &str, usize); 8] = [
        (SampleType::Uint8, "|u1", 1),
        (SampleType::Int8, "|i1", 1),
        (SampleType::Uint16, "<u2", 2),
        (SampleType::Int16, "<i2", 2),
        (SampleType::Uint32, "<u4", 4),
        (SampleType::Int32, "<i4", 4),
        (SampleType::Float32, "<f4", 4),
        (SampleType::Float64, "<f8", 8),
    ];

    fn parse(npy: &[u8]) -> (String, String, Vec<usize>, usize) {
        assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
        let start = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
        assert_eq!(start % 64, 0);
        let dict = std::str::from_utf8(&npy[10..start]).unwrap();
        assert!(
            dict.ends_with('\n')
                && dict[..dict.len() - 1]
                    .trim_end_matches(' ')
                    .ends_with(", }")
        );
        let field = |name: &str, end: &str| {
            let from = dict
                .find(name)
                .unwrap_or_else(|| panic!("{name} in {dict}"))
                + name.len();
            dict[from..from + dict[from..].find(end).unwrap()].to_string()
        };
        let shape = field("'shape': (", ")")
            .split(',')
            .map(str::trim)
            .filter(|d| !d.is_empty())
            .map(|d| d.parse().unwrap())
            .collect();
        (
            field("'descr': '", "'"),
            field("'fortran_order': ", ","),
            shape,
            start,
        )
    }

    fn body(values: &[f32], kind: SampleType, absent: Option<f32>, mask: bool) -> Vec<u8> {
        let npy = encode_npy_typed(values, 1, 1, values.len(), kind, absent, mask);
        npy[parse(&npy).3..].to_vec()
    }

    #[test]
    fn header_is_general_over_dtype_and_shape() {
        for (_, descr, _) in KINDS {
            for shape in [
                vec![],
                vec![7],
                vec![1, 2, 2],
                vec![4, 1024, 512],
                vec![2, 3, 4, 5],
            ] {
                let hdr = encode_npy_header(descr, &shape);
                let (got_descr, order, got_shape, start) = parse(&hdr);
                assert_eq!(
                    (got_descr.as_str(), order.as_str(), got_shape, start),
                    (descr, "False", shape, hdr.len())
                );
            }
        }
        let dict = |hdr: Vec<u8>| String::from_utf8(hdr[10..].to_vec()).unwrap();
        assert!(
            dict(encode_npy_header("<i2", &[7]))
                .starts_with("{'descr': '<i2', 'fortran_order': False, 'shape': (7,), }")
        );
        assert!(
            dict(encode_npy_header("<f8", &[]))
                .starts_with("{'descr': '<f8', 'fortran_order': False, 'shape': (), }")
        );
    }

    #[test]
    fn header_pads_to_the_next_64_bytes() {
        let (mut unpadded, mut short, mut long) = (false, false, false);
        for first in [1usize, 10] {
            for dims in 2..=40usize {
                let mut shape = vec![1usize; dims];
                shape[0] = first;
                let inner = shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let dict =
                    format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({inner}), }}");
                let total = (10 + dict.len() + 1).div_ceil(64) * 64;
                let hdr = encode_npy_header("<f4", &shape);
                assert_eq!(
                    (
                        hdr.len(),
                        usize::from(u16::from_le_bytes([hdr[8], hdr[9]])),
                        &hdr[10..10 + dict.len()],
                        hdr[total - 1]
                    ),
                    (total, total - 10, dict.as_bytes(), b'\n')
                );
                assert!(hdr[10 + dict.len()..total - 1].iter().all(|&b| b == b' '));
                unpadded |= total - 11 - dict.len() == 0;
                short |= total == 128;
                long |= total == 192;
            }
        }
        assert!(unpadded && short && long);
    }

    #[test]
    fn f32_header_is_the_general_header() {
        for (b, h, w) in [
            (1usize, 2u32, 2u32),
            (3, 256, 256),
            (10, 1024, 512),
            (usize::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                encode_npy_f32_header(b, h, w),
                encode_npy_header("<f4", &[b, h as usize, w as usize])
            );
        }
    }

    #[test]
    fn every_dtype_parses_back_with_a_body_of_the_right_length() {
        let values: Vec<f32> = (0..3 * 5 * 7)
            .map(|i| if i % 4 == 0 { f32::NAN } else { i as f32 })
            .collect();
        for (kind, descr, size) in KINDS {
            assert_eq!((npy_descr(kind), kind.bytes_per_sample()), (descr, size));
            for bands in [1usize, 3] {
                for mask in [false, true] {
                    let npy = encode_npy_typed(&values, bands, 5, 7, kind, None, mask);
                    let (gd, order, shape, start) = parse(&npy);
                    assert_eq!(
                        (gd.as_str(), order.as_str(), shape, npy.len() - start),
                        (
                            descr,
                            "False",
                            vec![bands + usize::from(mask), 5, 7],
                            (bands + usize::from(mask)) * 5 * 7 * size
                        )
                    );
                }
            }
        }
    }

    #[test]
    fn values_fill_and_mask_in_each_dtype() {
        let values = [1.9, f32::NAN, -2.9, 70000.0];
        macro_rules! le { ($t:ty, $($v:expr),*) => { [$($v as $t),*].iter().flat_map(|v| <$t>::to_le_bytes(*v)).collect::<Vec<u8>>() }; }
        assert_eq!(
            body(&values, SampleType::Uint8, None, true),
            le!(u8, 1, 0, 0, 255, 255, 0, 255, 255)
        );
        assert_eq!(
            body(&values, SampleType::Int8, None, true),
            le!(i8, 1, 0, -2, 127, 127, -128, 127, 127)
        );
        assert_eq!(
            body(&values, SampleType::Uint16, None, true),
            le!(u16, 1, 0, 0, 65535, 65535, 0, 65535, 65535)
        );
        assert_eq!(
            body(&values, SampleType::Int16, None, true),
            le!(i16, 1, 0, -2, 32767, 32767, -32768, 32767, 32767)
        );
        assert_eq!(
            body(&values, SampleType::Uint32, None, true),
            le!(u32, 1, 0, 0, 70000, u32::MAX, 0, u32::MAX, u32::MAX)
        );
        assert_eq!(
            body(&values, SampleType::Int32, None, true),
            le!(i32, 1, 0, -2, 70000, i32::MAX, i32::MIN, i32::MAX, i32::MAX)
        );
        let f32_masked: Vec<f32> = body(&values, SampleType::Float32, None, true)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f32_masked[0], 1.9);
        assert!(f32_masked[1].is_nan());
        assert_eq!(
            &f32_masked[2..],
            &[-2.9, 70000.0, f32::MAX, f32::MIN, f32::MAX, f32::MAX]
        );
        let f64_masked: Vec<f64> = body(&values, SampleType::Float64, None, true)
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f64_masked[0], f64::from(1.9f32));
        assert!(f64_masked[1].is_nan());
        assert_eq!(
            &f64_masked[2..],
            &[
                f64::from(-2.9f32),
                70000.0,
                f64::MAX,
                f64::MIN,
                f64::MAX,
                f64::MAX
            ]
        );
        assert_eq!(
            body(&values, SampleType::Uint16, None, false),
            le!(u16, 1, 0, 0, 65535)
        );
        let f32_unmasked: Vec<f32> = body(&values, SampleType::Float32, None, false)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f32_unmasked[0], 1.9);
        assert!(f32_unmasked[1].is_nan());
        assert_eq!(&f32_unmasked[2..], &[-2.9, 70000.0]);
    }

    #[test]
    fn encode_npy_typed_absent_none_writes_nan_for_floats_1654() {
        let values = [0.0f32, f32::NAN, -2.5];

        // Float16: absent=None writes canonical quiet NaN (0x7E00), preserving 0.0 distinctly.
        for mask in [false, true] {
            let b = body(&values, SampleType::Float16, None, mask);
            let words: Vec<u16> = b
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            assert_eq!(words[0], 0x0000, "Float16 0.0 must stay 0.0 (mask={mask})");
            assert_eq!(
                words[1], 0x7E00,
                "Float16 absent must be canonical NaN (mask={mask})"
            );
            assert_ne!(words[1], words[0]);
            if mask {
                assert_eq!(&words[3..], &[0x7BFF, 0xFBFF, 0x7BFF]);
            }
        }

        // Float32: absent=None writes NaN, preserving 0.0 distinctly.
        for mask in [false, true] {
            let b = body(&values, SampleType::Float32, None, mask);
            let vals: Vec<f32> = b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(vals[0], 0.0, "Float32 0.0 must stay 0.0 (mask={mask})");
            assert!(vals[1].is_nan(), "Float32 absent must be NaN (mask={mask})");
            assert_eq!(vals[2], -2.5);
            if mask {
                assert_eq!(&vals[3..], &[f32::MAX, f32::MIN, f32::MAX]);
            }
        }

        // Float64: absent=None writes NaN, preserving 0.0 distinctly.
        for mask in [false, true] {
            let b = body(&values, SampleType::Float64, None, mask);
            let vals: Vec<f64> = b
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(vals[0], 0.0, "Float64 0.0 must stay 0.0 (mask={mask})");
            assert!(vals[1].is_nan(), "Float64 absent must be NaN (mask={mask})");
            assert_eq!(vals[2], -2.5);
            if mask {
                assert_eq!(&vals[3..], &[f64::MAX, f64::MIN, f64::MAX]);
            }
        }

        // Integer types with absent=None still write 0.
        assert_eq!(body(&values, SampleType::Uint8, None, false), [0, 0, 0]);
        assert_eq!(
            body(&values, SampleType::Int16, None, false),
            [
                0i16.to_le_bytes(),
                0i16.to_le_bytes(),
                (-2i16).to_le_bytes()
            ]
            .concat()
        );
        assert_eq!(
            body(&values, SampleType::Int32, None, false),
            [
                0i32.to_le_bytes(),
                0i32.to_le_bytes(),
                (-2i32).to_le_bytes()
            ]
            .concat()
        );

        // Explicit absent=Some(-9999.0) is honored for float types.
        let f16_fill: Vec<u16> = body(&values, SampleType::Float16, Some(-9999.0), false)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(f16_fill[0], 0x0000);
        assert_eq!(f16_fill[1], cogzilla_codec::f32_to_f16_bits(-9999.0));
        let f32_fill: Vec<f32> = body(&values, SampleType::Float32, Some(-9999.0), false)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f32_fill, [0.0, -9999.0, -2.5]);
        let f64_fill: Vec<f64> = body(&values, SampleType::Float64, Some(-9999.0), false)
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f64_fill, [0.0, -9999.0, -2.5]);
    }

    #[test]
    fn absent_values_take_the_named_fill() {
        let nan = f32::NAN;
        let values = [nan, 5.0, nan];
        assert_eq!(
            body(&values, SampleType::Uint8, Some(9.0), false),
            [9, 5, 9]
        );
        assert_eq!(body(&values, SampleType::Uint8, None, false), [0, 5, 0]);
        assert_eq!(
            body(&values, SampleType::Uint8, Some(-9999.0), false),
            [0, 5, 0]
        );
        assert_eq!(
            body(&values, SampleType::Int16, Some(-9999.0), false),
            [
                (-9999i16).to_le_bytes(),
                5i16.to_le_bytes(),
                (-9999i16).to_le_bytes()
            ]
            .concat()
        );
        assert_eq!(
            body(&values, SampleType::Float32, Some(-9999.0), false),
            [
                (-9999f32).to_le_bytes(),
                5f32.to_le_bytes(),
                (-9999f32).to_le_bytes()
            ]
            .concat()
        );
        assert_eq!(
            body(&values, SampleType::Int32, Some(nan), false),
            [0i32.to_le_bytes(), 5i32.to_le_bytes(), 0i32.to_le_bytes()].concat()
        );
        assert!(
            f32::from_le_bytes(
                body(&values, SampleType::Float32, Some(nan), false)[..4]
                    .try_into()
                    .unwrap()
            )
            .is_nan()
        );
        assert_eq!(
            body(&values, SampleType::Uint8, Some(9.0), true),
            [9, 5, 9, 0, 255, 0]
        );
    }

    #[test]
    fn retype_f32_npy_return_mask_false_fills_nodata_1670() {
        let raw: Vec<u8> = [0.0f32, f32::NAN, 7.0f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let f32_npy = crate::render::npy::wrap_raw_f32_as_npy_with_mask(
            bytes::Bytes::from(raw),
            1,
            1,
            3,
            false,
        );
        let retyped = crate::render::npy::retype_f32_npy_with(
            &f32_npy,
            SampleType::Int16,
            false,
            Some(-9999.0),
            |v| v,
        )
        .unwrap();
        let (_, _, _, data_start) = super::super::tests::npy_typed_tests::parse(&retyped);
        assert_eq!(
            &retyped[data_start..],
            [
                0i16.to_le_bytes(),
                (-9999i16).to_le_bytes(),
                7i16.to_le_bytes()
            ]
            .concat()
            .as_slice()
        );
    }

    #[test]
    fn floats_hold_infinities_to_the_largest_finite_number() {
        let values = [f32::INFINITY, f32::NEG_INFINITY];
        assert_eq!(
            body(&values, SampleType::Float32, None, false),
            [f32::MAX.to_le_bytes(), f32::MIN.to_le_bytes()].concat()
        );
        assert_eq!(
            body(&values, SampleType::Float64, None, false),
            [f64::MAX.to_le_bytes(), f64::MIN.to_le_bytes()].concat()
        );
        assert_eq!(
            body(&values, SampleType::Int16, None, true),
            [
                i16::MAX.to_le_bytes(),
                i16::MIN.to_le_bytes(),
                i16::MAX.to_le_bytes(),
                i16::MAX.to_le_bytes()
            ]
            .concat()
        );
    }

    #[test]
    fn mask_is_set_where_any_band_has_a_value() {
        let nan = f32::NAN;
        let values = [nan, nan, 1.0, nan, 2.0, 3.0, nan, nan, 0.0];
        let npy = encode_npy_typed(&values, 3, 1, 3, SampleType::Uint16, None, true);
        let (_, _, shape, start) = parse(&npy);
        assert_eq!(shape, [4, 1, 3]);
        assert_eq!(
            &npy[start + 18..],
            [
                0u16.to_le_bytes(),
                u16::MAX.to_le_bytes(),
                u16::MAX.to_le_bytes()
            ]
            .concat()
            .as_slice()
        );
    }

    #[test]
    fn a_float32_array_is_rewritten_in_another_type() {
        let raw: Vec<u8> = [1.9f32, 70000.0, -2.5, 0.0, 255.0, 255.0, 0.0, 255.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f32_npy = wrap_raw_f32_as_npy(Bytes::from(raw), 2, 2, 2);

        let typed = retype_f32_npy_with(&f32_npy, SampleType::Uint16, true, None, |v| v).unwrap();
        let (descr, _, shape, start) = parse(&typed);
        assert_eq!((descr.as_str(), shape), ("<u2", vec![2, 2, 2]));
        assert_eq!(
            typed[start..]
                .chunks_exact(2)
                .map(|w| u16::from_le_bytes([w[0], w[1]]))
                .collect::<Vec<_>>(),
            [1, 65535, 0, 0, 65535, 65535, 0, 65535]
        );

        let typed = retype_f32_npy_with(&f32_npy, SampleType::Int16, true, None, |v| v).unwrap();
        assert_eq!(
            typed[parse(&typed).3..]
                .chunks_exact(2)
                .map(|w| i16::from_le_bytes([w[0], w[1]]))
                .collect::<Vec<_>>(),
            [1, 32767, -2, 0, 32767, 32767, -32768, 32767]
        );

        let typed = retype_f32_npy_with(&f32_npy, SampleType::Uint8, false, None, |v| v).unwrap();
        assert_eq!(&typed[parse(&typed).3..], [1, 255, 0, 0, 255, 255, 0, 255]);

        let typed = retype_f32_npy_with(&f32_npy, SampleType::Float32, true, None, |v| v).unwrap();
        assert_eq!(
            typed[parse(&typed).3..]
                .chunks_exact(4)
                .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>(),
            [
                1.9,
                70000.0,
                -2.5,
                0.0,
                f32::MAX,
                f32::MAX,
                f32::MIN,
                f32::MAX
            ]
        );

        let typed_already = encode_npy_typed(&[1.0], 1, 1, 1, SampleType::Uint8, None, false);
        let flat = [encode_npy_header("<f4", &[2]), 1f32.to_le_bytes().repeat(2)].concat();
        for (bad, mask) in [
            (&typed_already[..], false),
            (&f32_npy[..f32_npy.len() - 1], true),
            (b"not an array".as_slice(), true),
            (&flat[..], false),
        ] {
            assert!(retype_f32_npy_with(bad, SampleType::Uint16, mask, None, |v| v).is_none());
        }

        let raw_nan: Vec<u8> = [5.0f32, 6.0, f32::NAN, 255.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f32_nan = wrap_raw_f32_as_npy(Bytes::from(raw_nan), 2, 1, 2);
        let tu16 = retype_f32_npy_with(&f32_nan, SampleType::Uint16, true, None, |v| v).unwrap();
        assert_eq!(
            tu16[parse(&tu16).3..]
                .chunks_exact(2)
                .map(|w| u16::from_le_bytes([w[0], w[1]]))
                .collect::<Vec<_>>(),
            [5, 6, 0, u16::MAX]
        );
        let ti16 = retype_f32_npy_with(&f32_nan, SampleType::Int16, true, None, |v| v).unwrap();
        assert_eq!(
            ti16[parse(&ti16).3..]
                .chunks_exact(2)
                .map(|w| i16::from_le_bytes([w[0], w[1]]))
                .collect::<Vec<_>>(),
            [5, 6, i16::MIN, i16::MAX]
        );
    }

    #[test]
    fn only_the_named_planes_are_read() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let npy = encode_npy_typed(&values, 1, 2, 2, SampleType::Uint8, None, false);
        assert_eq!(&npy[parse(&npy).3..], [1, 2, 3, 4]);
        let npy = encode_npy_typed(&values[..3], 1, 2, 2, SampleType::Uint8, None, true);
        let (_, _, shape, start) = parse(&npy);
        assert_eq!(
            (shape, &npy[start..]),
            (vec![2, 2, 2], [1, 2, 3, 255, 255, 255, 0].as_slice())
        );
        let npy = encode_npy_typed(&[], 0, 2, 2, SampleType::Int16, None, true);
        assert_eq!(
            &npy[parse(&npy).3..],
            i16::MIN.to_le_bytes().repeat(4).as_slice()
        );
    }

    #[test]
    fn typed_float32_is_not_the_raw_float32_wrapper() {
        let values = [1.5f32, -2.0, 3.25, 4.0];
        let raw = Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        assert_eq!(
            encode_npy_typed(&values, 1, 2, 2, SampleType::Float32, None, false),
            wrap_raw_f32_as_npy(raw.clone(), 1, 2, 2)
        );
        let (typed, wrapped) = (
            encode_npy_typed(&values, 1, 2, 2, SampleType::Float32, None, true),
            wrap_raw_f32_as_npy_with_mask(raw, 1, 2, 2, true),
        );
        assert_eq!(
            (&typed[..144], &typed[144..148], &wrapped[144..148]),
            (
                &wrapped[..144],
                f32::MAX.to_le_bytes().as_slice(),
                255.0f32.to_le_bytes().as_slice()
            )
        );
    }

    #[test]
    fn simd_tail_loops_write_all_pixels_for_non_multiple_widths() {
        let (u, v, band) = ([1.0f32, 2.0, 3.0, 4.0, 5.0], [1.0f32; 5], vec![100u8; 64]);
        let mut rgb = [0xAAu8; 15];
        bilinear_rgb_single_block_row::<5, u8, _>(
            &u,
            &v,
            &band,
            &band,
            &band,
            0,
            0,
            8,
            [cogzilla_raster::RescaleSpec::new(0., 255.); 3],
            &mut rgb,
            |x| x as f32,
        );
        assert!(rgb.iter().all(|&b| b == 100));

        let (r0, mut hs) = ([10.0f32; 7], [0xEEu8; 5]);
        eval_hillshade_row_clean::<5>(
            [&r0, &r0, &r0],
            HillshadeRowParams {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
            },
            &mut hs,
        );
        assert!(hs.iter().all(|&b| b == hs[0] && b != 0xEE));
    }

    #[test]
    fn exact2d_coord_plan_scale_handles_nan_center_and_n1() {
        let plan1 = CoordPlan::Exact2D {
            origin: Default::default(),
            u: vec![5.0].into_boxed_slice(),
            v: vec![5.0].into_boxed_slice(),
            all_in_bounds: true,
            src_min_col: 0,
            src_max_col: 10,
            src_min_row: 0,
            src_max_row: 10,
        };
        assert_eq!(coord_plan_scale::<1>(&plan1), (1.0, 1.0));

        let (mut u, mut v) = (vec![f32::NAN; 64], vec![f32::NAN; 64]);
        for py in 0..3 {
            for px in 0..3 {
                u[py * 8 + px] = (px as f32) * 16.0;
                v[py * 8 + px] = (py as f32) * 16.0;
            }
        }
        let plan8 = CoordPlan::Exact2D {
            origin: Default::default(),
            u: u.into_boxed_slice(),
            v: v.into_boxed_slice(),
            all_in_bounds: false,
            src_min_col: 0,
            src_max_col: 48,
            src_min_row: 0,
            src_max_row: 48,
        };
        let (sx, sy) = coord_plan_scale::<8>(&plan8);
        assert!((sx - 16.0).abs() < 1e-4 && (sy - 16.0).abs() < 1e-4);
    }

    #[test]
    fn audit87_simd_scalar_rounding_parity_and_downscale_footprint_edge() {
        let (r0, mut out) = ([10.0f32; 7], [0u8; 5]);
        eval_hillshade_row_clean::<5>(
            [&r0, &r0, &r0],
            HillshadeRowParams {
                azimuth_deg: 315.0,
                altitude_deg: 40.0,
                z_factor: 1.0,
                ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
            },
            &mut out,
        );
        assert_eq!(out, [209; 5]);

        let r_blk: [u8; 16] = [
            100, 100, 101, 101, 100, 100, 101, 101, 100, 100, 101, 101, 100, 100, 101, 101,
        ];
        let mut row_rgb = [0u8; 15];
        bilinear_rgb_single_block_row::<5, u8, _>(
            &[1.6; 5],
            &[0.0; 5],
            &r_blk,
            &r_blk,
            &r_blk,
            0,
            0,
            4,
            [cogzilla_raster::RescaleSpec::new(0., 255.); 3],
            &mut row_rgb,
            |x| x as f32,
        );
        assert_eq!(row_rgb, [100; 15]);

        let band = u8_band(16, 16, |_| 10);
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        assert!(
            (sample_general_scaled(&src, -1.0, 4.0, 4.0, 4.0, ResampleMode::Average) - 10.0).abs()
                < 1e-4
        );
        assert!(
            (sample_general_scaled(&src, -1.0, 4.0, 4.0, 4.0, ResampleMode::Sum) - 60.0).abs()
                < 1e-3
        );
        assert!(sample_general_scaled(&src, -5.0, 4.0, 4.0, 4.0, ResampleMode::Average).is_nan());
    }

    #[test]
    fn smoothing_resamplers_require_majority_valid_weight() {
        let mut band = f32_band(
            8,
            8,
            100.0,
            100.0,
            |x, _| if x < 4 { 100.0 } else { f32::NAN },
        );
        band.stats.no_nodata = false;
        let blocks = [Some(&band)];
        let src = single_src(&blocks);

        assert!((sample_bilinear::<false>(&src, 3.25, 4.0) - 100.0).abs() < 1e-4);
        assert!((sample_bilinear::<false>(&src, 3.5, 4.0) - 100.0).abs() < 1e-4);
        assert!(sample_bilinear::<false>(&src, 3.75, 4.0).is_nan());
        for mode in [ResampleMode::CubicSpline, ResampleMode::Gauss] {
            assert!(
                (sample_general_unwidened(&src, 3.25, 4.0, 1.0, 1.0, mode) - 100.0).abs() < 1e-4
            );
            assert!(sample_general_unwidened(&src, 3.75, 4.0, 1.0, 1.0, mode).is_nan());
        }
        assert!(
            (sample_general_scaled(&src, 3.25, 4.0, 2.0, 2.0, ResampleMode::Bilinear) - 100.0)
                .abs()
                < 1e-4
        );
        assert!(sample_general_scaled(&src, 3.75, 4.0, 2.0, 2.0, ResampleMode::Bilinear).is_nan());
        assert!((sample_f64_general(&src, 3.25, 4.0, ResampleMode::Bilinear) - 100.0).abs() < 1e-9);
        assert!(sample_f64_general(&src, 3.75, 4.0, ResampleMode::Bilinear).is_nan());
    }

    #[test]
    fn horizon_svf_and_openness_match_analytical_cone_pit_and_trench() {
        let (halo, w, h, dx_m, dy_m) = (16usize, 17usize, 17usize, 30.0f32, 30.0f32);
        let (pad, cx, cy, center_idx) = (
            w + 2 * halo,
            halo + w / 2,
            halo + h / 2,
            (h / 2) * w + (w / 2),
        );
        let svf_alg = DemAlgorithm::Svf {
            radius: 16,
            directions: 8,
            z_factor: 1.0,
        };
        let pos_alg = DemAlgorithm::Openness {
            kind: OpennessKind::Positive,
            radius: 16,
            directions: 8,
            z_factor: 1.0,
        };
        let neg_alg = DemAlgorithm::Openness {
            kind: OpennessKind::Negative,
            radius: 16,
            directions: 8,
            z_factor: 1.0,
        };

        let tan_g = 30.0f32.to_radians().tan();
        let pit: Vec<f32> = (0..pad * pad)
            .map(|i| {
                (((i % pad) as f32 - cx as f32) * dx_m).hypot(((i / pad) as f32 - cy as f32) * dy_m)
                    * tan_g
            })
            .collect();
        let peak: Vec<f32> = pit.iter().map(|&z| 1000.0 - z).collect();
        let flat = vec![500.0f32; pad * pad];

        for (dem, want_svf, want_pos, want_neg) in [
            (&flat, 1.0f32, 90.0f32, 90.0f32),
            (&pit, 0.5, 60.0, 120.0),
            (&peak, 1.0, 120.0, 60.0),
        ] {
            assert!(
                (eval_horizon_plane(dem, w, h, halo, dx_m, dy_m, svf_alg)[center_idx] - want_svf)
                    .abs()
                    < 1e-3
            );
            assert!(
                (eval_horizon_plane(dem, w, h, halo, dx_m, dy_m, pos_alg)[center_idx] - want_pos)
                    .abs()
                    < 1e-2
            );
            assert!(
                (eval_horizon_plane(dem, w, h, halo, dx_m, dy_m, neg_alg)[center_idx] - want_neg)
                    .abs()
                    < 1e-2
            );
        }

        let trench: Vec<f32> = (0..pad * pad)
            .map(|i| ((i % pad) as f32 - cx as f32).abs() * 15.0 * tan_g)
            .collect();
        let aniso = eval_horizon_plane(
            &trench,
            w,
            h,
            halo,
            15.0,
            30.0,
            DemAlgorithm::Svf {
                radius: 16,
                directions: 16,
                z_factor: 1.0,
            },
        );
        let want_trench = 1.0
            - (0..16)
                .map(|d| {
                    let t = ((d as f32) * std::f32::consts::TAU / 16.0).sin().abs() * tan_g;
                    t / (1.0 + t * t).sqrt()
                })
                .sum::<f32>()
                / 16.0;
        assert!((aniso[center_idx] - want_trench).abs() < 1e-4);
    }

    #[test]
    fn horizon_shadows_azimuth_anisotropy_penumbra_and_simd_parity() {
        let (halo, w, h, dx_m, dy_m) = (16usize, 23usize, 23usize, 15.0f32, 30.0f32);
        let pad = w + 2 * halo;
        let wall: Vec<f32> = (0..pad * pad)
            .map(|i| if i % pad >= halo + 17 { 300.0 } else { 0.0 })
            .collect();
        let sh_e = eval_horizon_plane(
            &wall,
            w,
            h,
            halo,
            dx_m,
            dy_m,
            DemAlgorithm::Shadows {
                azimuth_deg: 90.0,
                altitude_deg: 45.0,
                radius: 16,
                z_factor: 1.0,
                penumbra_deg: 0.0,
            },
        );
        let sh_w = eval_horizon_plane(
            &wall,
            w,
            h,
            halo,
            dx_m,
            dy_m,
            DemAlgorithm::Shadows {
                azimuth_deg: 270.0,
                altitude_deg: 45.0,
                radius: 16,
                z_factor: 1.0,
                penumbra_deg: 0.0,
            },
        );
        assert_eq!((sh_e[11 * w + 12], sh_w[11 * w + 12]), (0.0, 1.0));

        let soft_wall: Vec<f32> = (0..pad * pad)
            .map(|i| if i % pad == halo + 17 { 100.0 } else { 0.0 })
            .collect();
        let alt_exact = (100.0f32 / 150.0).atan().to_degrees();
        let sh_soft = eval_horizon_plane(
            &soft_wall,
            w,
            h,
            halo,
            dx_m,
            dy_m,
            DemAlgorithm::Shadows {
                azimuth_deg: 90.0,
                altitude_deg: alt_exact,
                radius: 16,
                z_factor: 1.0,
                penumbra_deg: 0.53,
            },
        );
        assert!((sh_soft[11 * w + 7] - 0.5).abs() < 1e-3);

        let terrain: Vec<f32> = (0..pad * pad)
            .map(|i| {
                ((i % pad) as f32 * 0.25).sin() * 120.0 + ((i / pad) as f32 * 0.31).cos() * 80.0
            })
            .collect();
        for alg in [
            DemAlgorithm::Svf {
                radius: 16,
                directions: 8,
                z_factor: 1.5,
            },
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 16,
                directions: 8,
                z_factor: 1.5,
            },
            DemAlgorithm::Openness {
                kind: OpennessKind::Negative,
                radius: 16,
                directions: 8,
                z_factor: 1.5,
            },
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 25.0,
                radius: 16,
                z_factor: 1.5,
                penumbra_deg: 0.53,
            },
        ] {
            let simd = eval_horizon_plane_with_clean(&terrain, w, h, halo, dx_m, dy_m, alg, true);
            let scalar =
                eval_horizon_plane_with_clean(&terrain, w, h, halo, dx_m, dy_m, alg, false);
            assert!(
                simd.iter().zip(&scalar).all(|(a, b)| (a - b).abs() < 1e-4),
                "{alg:?}"
            );
        }
    }

    #[test]
    fn horizon_coastline_nan_termination_and_small_8x8_safety() {
        let (halo, w, h) = (32usize, 8usize, 8usize);
        let pad = w + 2 * halo;
        let mut coast = vec![f32::NAN; pad * pad];
        for py in 0..h {
            for px in 0..w {
                coast[(py + halo) * pad + (px + halo)] = 10.0;
            }
        }
        let svf = eval_horizon_plane(
            &coast,
            w,
            h,
            halo,
            30.0,
            30.0,
            DemAlgorithm::Svf {
                radius: 32,
                directions: 8,
                z_factor: 1.0,
            },
        );
        let pos = eval_horizon_plane(
            &coast,
            w,
            h,
            halo,
            30.0,
            30.0,
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 32,
                directions: 8,
                z_factor: 1.0,
            },
        );
        let shd = eval_horizon_plane(
            &coast,
            w,
            h,
            halo,
            30.0,
            30.0,
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 25.0,
                radius: 32,
                z_factor: 1.0,
                penumbra_deg: 0.53,
            },
        );
        for i in 0..w * h {
            assert!(
                (svf[i] - 1.0).abs() < 1e-5
                    && (pos[i] - 90.0).abs() < 1e-4
                    && (shd[i] - 1.0).abs() < 1e-5
            );
        }
    }

    #[test]
    fn horizon_radius_32_adjacent_tiles_have_zero_boundary_seam() {
        const N: usize = 64;
        let band = f32_band(256, 256, 0.0, 1500.0, |x, y| {
            500.0 + 300.0 * (x as f32 * 0.1).sin() * (y as f32 * 0.1).cos() + 2.0 * x as f32
        });
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        let left_plan = sep_plan::<N>((64.0, 1.0), (96.0, 1.0), (0, 255), (0, 255));
        let overlap_plan = sep_plan::<N>((96.0, 1.0), (96.0, 1.0), (0, 255), (0, 255));
        let right_plan = sep_plan::<N>((128.0, 1.0), (96.0, 1.0), (0, 255), (0, 255));
        let base_style = raw_f32_style(0.0, 1.0, ColormapName::Grayscale, ResampleMode::Bilinear);

        for alg in [
            DemAlgorithm::Svf {
                radius: 32,
                directions: 8,
                z_factor: 1.5,
            },
            DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 32,
                directions: 8,
                z_factor: 1.5,
            },
            DemAlgorithm::Shadows {
                azimuth_deg: 315.0,
                altitude_deg: 25.0,
                radius: 32,
                z_factor: 1.5,
                penumbra_deg: 0.53,
            },
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 30.0,
                z_factor: 1.5,
                blend_intensity: 0.6,
                multidirectional: true,
                cast_shadows: true,
                ambient_svf: 0.4,
                shadow_radius: 32,
                penumbra_deg: 0.53,
            },
        ] {
            let l_raw = render_dem_algorithm(&left_plan, &src, alg, 30.0, &base_style);
            let o_raw = render_dem_algorithm(&overlap_plan, &src, alg, 30.0, &base_style);
            let r_raw = render_dem_algorithm(&right_plan, &src, alg, 30.0, &base_style);
            for c in 0..alg.output_channels() {
                for row in 0..N {
                    for col in 0..(N / 2) {
                        assert!(
                            (read_f32::<N>(&l_raw, c, row, col + N / 2)
                                - read_f32::<N>(&o_raw, c, row, col))
                            .abs()
                                < 1e-5
                        );
                        assert!(
                            (read_f32::<N>(&r_raw, c, row, col)
                                - read_f32::<N>(&o_raw, c, row, col + N / 2))
                            .abs()
                                < 1e-5
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_entry_guards_reject_short_slices_and_overflow_without_panicking() {
        let short_f32 = [1.0f32; 3];
        let short_f64 = [1.0f64; 3];

        // eval_tpi_windowed
        let tpi = eval_tpi_windowed(&short_f32, 4, 4, 2);
        assert_eq!(tpi.len(), 16);
        assert!(tpi.iter().all(|v| v.is_nan()));
        assert!(eval_tpi_windowed(&short_f32, usize::MAX, 2, 1).is_empty());

        // eval_horizon_plane + eval_shaded_relief_horizon_plane (including halo == 0)
        let svf = DemAlgorithm::Svf {
            radius: 4,
            directions: 8,
            z_factor: 1.0,
        };
        let hor = eval_horizon_plane(&short_f32, 4, 4, 2, 30.0, 30.0, svf);
        assert_eq!(hor.len(), 16);
        assert!(hor.iter().all(|v| v.is_nan()));
        assert!(eval_horizon_plane(&short_f32, usize::MAX, 2, 1, 30.0, 30.0, svf).is_empty());

        let lut = [[128u8; 3]; 256];
        let sr_alg = DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: true,
            ambient_svf: 0.3,
            shadow_radius: 8,
            penumbra_deg: 0.0,
        };
        let sr_style = ShadedReliefStyle {
            ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
            lut_rgb: &lut,
            custom: None,
            alg: sr_alg,
        };
        let sr_short = eval_shaded_relief_horizon_plane(
            &short_f32,
            HorizonPlaneGrid {
                w: 4,
                h: 4,
                halo: 2,
                dx_m: 30.0,
                dy_m: 30.0,
            },
            sr_style,
            false,
        );
        assert_eq!(sr_short, vec![[0, 0, 0, 0]; 16]);
        let sr_zero_halo = eval_shaded_relief_horizon_plane(
            &[100.0f32; 16],
            HorizonPlaneGrid {
                w: 4,
                h: 4,
                halo: 0,
                dx_m: 30.0,
                dy_m: 30.0,
            },
            sr_style,
            true,
        );
        assert_eq!(sr_zero_halo, vec![[128, 128, 128, 255]; 16]);

        // speckle kernels
        let alg = SpeckleAlgorithm::Lee {
            window: 3,
            looks: 4.0,
            to_db: false,
        };
        let sp = speckle_filter_plane(&short_f32, 4, 4, alg);
        assert_eq!(sp.len(), 16);
        assert!(sp.iter().all(|v| v.is_nan()));
        let mut out_short = [0.0f32; 2];
        speckle_filter_plane_into(&short_f32, 4, 4, alg, &mut out_short);
        assert!(out_short.iter().all(|v| v.is_nan()));
        let unpad = speckle_filter_unpadded(&short_f32, 4, 4, alg);
        assert_eq!(unpad.len(), 16);
        assert!(unpad.iter().all(|v| v.is_nan()));
        let cropped = speckle_filter_plane_f64_cropped(&short_f64, 6, 6, 1, alg);
        assert_eq!(cropped.len(), 16);
        assert!(cropped.iter().all(|v| v.is_nan()));

        // eval_coherence_plane
        let coh = eval_coherence_plane(&short_f32, &short_f32, &short_f32, &short_f32, 4, 4, 1);
        assert_eq!(coh.len(), 16);
        assert!(coh.iter().all(|v| v.is_nan()));

        // pansharpen kernels
        let mut lp = [0.0f32; 16];
        lowpass_pan_box_into(&short_f32, 4, 4, 1, 1, &mut lp);
        assert!(lp.iter().all(|v| v.is_nan()));

        let params = PansharpenParams {
            method: PansharpenMethod::Hpm,
            weights: [0.25; 4],
            has_nir: true,
            hpm_ratio: 4.0,
        };
        let (mut or, mut og, mut ob) = ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
        pansharpen_hpm_strip(
            [&short_f32, &short_f32, &short_f32],
            None,
            &short_f32,
            (4, 4, 1),
            &params,
            [&mut or, &mut og, &mut ob],
        );
        assert!(or.iter().all(|v| v.is_nan()));
        assert!(og.iter().all(|v| v.is_nan()));
        assert!(ob.iter().all(|v| v.is_nan()));
    }
}

#[test]
fn multiblock_separable_row_run_is_bit_identical_to_generic_reference() {
    // 2x2 grid of 32x32 blocks (stride 32) on a 60x60 IFD (exercising full interior blocks,
    // cross-block horizontal & vertical seams, and partial right/bottom edge blocks).
    let (tw, th) = (32u32, 32u32);
    let (ifd_w, ifd_h) = (60u32, 60u32);
    let blk_dims = [(32u32, 32u32), (28, 32), (32, 28), (28, 28)];

    let mk_u8 = |nd: Option<u8>| -> [DecodedBand; 4] {
        std::array::from_fn(|bi| {
            let (bw, bh) = blk_dims[bi];
            let mut data = vec![0u8; (tw * th) as usize];
            for r in 0..bh {
                for c in 0..bw {
                    let v = ((bi * 53 + r as usize * 7 + c as usize * 11 + 3) % 256) as u8;
                    data[(r * tw + c) as usize] = v;
                }
            }
            DecodedBand {
                width: bw,
                height: bh,
                data: BandData::U8 {
                    data: data.into_boxed_slice(),
                    nodata: nd,
                },
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: nd.is_none(),
                    min: 0.0,
                    max: 255.0,
                },
            }
        })
    };

    let mk_u16 = |nd: Option<u16>| -> [DecodedBand; 4] {
        std::array::from_fn(|bi| {
            let (bw, bh) = blk_dims[bi];
            let mut data = vec![0u16; (tw * th) as usize];
            for r in 0..bh {
                for c in 0..bw {
                    let v = ((bi * 997 + r as usize * 37 + c as usize * 71 + 17) % 10000) as u16;
                    data[(r * tw + c) as usize] = v;
                }
            }
            DecodedBand {
                width: bw,
                height: bh,
                data: BandData::U16 {
                    data: data.into_boxed_slice(),
                    nodata: nd,
                },
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: nd.is_none(),
                    min: 0.0,
                    max: 10000.0,
                },
            }
        })
    };

    // Int16 decoded into BandData::F32 (signed values with optional NaN nodata).
    let mk_i16 = |with_nan: bool| -> [DecodedBand; 4] {
        std::array::from_fn(|bi| {
            let (bw, bh) = blk_dims[bi];
            let mut slab = AlignedF32Slab::filled((tw * th) as usize, 0.0);
            let dst = slab.as_mut_slice();
            for r in 0..bh {
                for c in 0..bw {
                    let raw =
                        (((bi as i32 * 401 + r as i32 * 29 + c as i32 * 43) % 4000) - 2000) as i16;
                    let v = if with_nan && (r + c + bi as u32).is_multiple_of(19) {
                        f32::NAN
                    } else {
                        raw as f32
                    };
                    dst[(r * tw + c) as usize] = v;
                }
            }
            DecodedBand {
                width: bw,
                height: bh,
                data: BandData::F32(slab),
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: !with_nan,
                    min: -2000.0,
                    max: 2000.0,
                },
            }
        })
    };

    let mk_f32 = |with_nan: bool| -> [DecodedBand; 4] {
        std::array::from_fn(|bi| {
            let (bw, bh) = blk_dims[bi];
            let mut slab = AlignedF32Slab::filled((tw * th) as usize, 0.0);
            let dst = slab.as_mut_slice();
            for r in 0..bh {
                for c in 0..bw {
                    let v = if with_nan && (r * 3 + c + bi as u32).is_multiple_of(17) {
                        f32::NAN
                    } else {
                        ((bi as f32) * 12.5 + (r as f32) * 0.73 - (c as f32) * 0.41) * 1.25
                    };
                    dst[(r * tw + c) as usize] = v;
                }
            }
            DecodedBand {
                width: bw,
                height: bh,
                data: BandData::F32(slab),
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: !with_nan,
                    min: -50.0,
                    max: 100.0,
                },
            }
        })
    };

    // Plan 1: strictly in-bounds across all 4 blocks (including seams at x=31.x and y=31.x).
    let plan_in = sep_plan::<64>((0.25, 57.5 / 63.0), (0.35, 57.4 / 63.0), (0, 58), (0, 58));
    // Plan 2: partially out-of-bounds on all 4 edges + reversed U direction.
    let plan_oob = CoordPlan::<64>::Separable1D {
        origin: Default::default(),
        u: Box::new(std::array::from_fn(|i| 62.0 - (i as f32) * (66.0 / 63.0))),
        v: Box::new(std::array::from_fn(|i| -2.25 + (i as f32) * (65.0 / 63.0))),
        src_min_col: -4,
        src_max_col: 62,
        src_min_row: -3,
        src_max_row: 63,
        all_in_bounds: false,
    };

    let check_all = |label: &str,
                     src: &BandSource<'_>,
                     plan: &CoordPlan<64>,
                     min: f32,
                     max: f32| {
        let (c0, c1, r0, r1) = plan.src_pixel_bounds();
        let clean = plan.all_in_bounds() && src.is_clean_inbounds(c0, c1, r0, r1);
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            for colormap in [ColormapName::Grayscale, ColormapName::Viridis] {
                for format in [
                    OutputFormat::RawF32,
                    OutputFormat::Png,
                    OutputFormat::RawRgba,
                ] {
                    let style = SingleBandStyle {
                        rescale_min: min,
                        rescale_max: max,
                        colormap,
                        resample,
                        format,
                    };
                    let (fast, reference) = match (resample, clean) {
                        (ResampleMode::Nearest, true) => (
                            render_single_specialized::<64, false, true>(plan, src, &style),
                            render_single_generic::<64, false, true>(plan, src, &style),
                        ),
                        (ResampleMode::Nearest, false) => (
                            render_single_specialized::<64, false, false>(plan, src, &style),
                            render_single_generic::<64, false, false>(plan, src, &style),
                        ),
                        (ResampleMode::Bilinear, true) => (
                            render_single_specialized::<64, true, true>(plan, src, &style),
                            render_single_generic::<64, true, true>(plan, src, &style),
                        ),
                        (ResampleMode::Bilinear, false) => (
                            render_single_specialized::<64, true, false>(plan, src, &style),
                            render_single_generic::<64, true, false>(plan, src, &style),
                        ),
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        fast.as_ref(),
                        reference.as_ref(),
                        "mismatch for {label} clean={clean} resample={resample:?} cmap={colormap:?} fmt={format:?}"
                    );
                }
            }
        }
    };

    // 1. Clean 2x2 blocks across U8, U16, I16 (F32), F32
    let u8_clean = mk_u8(None);
    let u8_clean_refs = [
        Some(&u8_clean[0]),
        Some(&u8_clean[1]),
        Some(&u8_clean[2]),
        Some(&u8_clean[3]),
    ];
    let src_u8_clean = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &u8_clean_refs);
    check_all("U8 clean", &src_u8_clean, &plan_in, 0.0, 255.0);
    check_all("U8 clean oob", &src_u8_clean, &plan_oob, 0.0, 255.0);

    let u16_clean = mk_u16(None);
    let u16_clean_refs = [
        Some(&u16_clean[0]),
        Some(&u16_clean[1]),
        Some(&u16_clean[2]),
        Some(&u16_clean[3]),
    ];
    let src_u16_clean = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &u16_clean_refs);
    check_all("U16 clean", &src_u16_clean, &plan_in, 0.0, 10000.0);

    let i16_clean = mk_i16(false);
    let i16_clean_refs = [
        Some(&i16_clean[0]),
        Some(&i16_clean[1]),
        Some(&i16_clean[2]),
        Some(&i16_clean[3]),
    ];
    let src_i16_clean = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &i16_clean_refs);
    check_all("I16 clean", &src_i16_clean, &plan_in, -2000.0, 2000.0);

    let f32_clean = mk_f32(false);
    let f32_clean_refs = [
        Some(&f32_clean[0]),
        Some(&f32_clean[1]),
        Some(&f32_clean[2]),
        Some(&f32_clean[3]),
    ];
    let src_f32_clean = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &f32_clean_refs);
    check_all("F32 clean", &src_f32_clean, &plan_in, -50.0, 100.0);

    // 2. With native nodata, sparse None block, nodata_override, and scale_offset
    let u8_nd = mk_u8(Some(3));
    let u8_nd_refs = [Some(&u8_nd[0]), None, Some(&u8_nd[2]), Some(&u8_nd[3])];
    let src_u8_nd = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &u8_nd_refs)
        .with_nodata_override(Some(17.0))
        .with_scale_offset(0.5, -10.0);
    check_all("U8 nodata+scale+sparse", &src_u8_nd, &plan_in, -20.0, 120.0);
    check_all(
        "U8 nodata+scale+sparse oob",
        &src_u8_nd,
        &plan_oob,
        -20.0,
        120.0,
    );

    let u16_nd = mk_u16(Some(17));
    let u16_nd_refs = [Some(&u16_nd[0]), Some(&u16_nd[1]), None, Some(&u16_nd[3])];
    let src_u16_nd = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &u16_nd_refs)
        .with_nodata_override(Some(100.0))
        .with_scale_offset(0.01, 5.0);
    check_all("U16 nodata+scale+sparse", &src_u16_nd, &plan_in, 0.0, 120.0);

    let i16_nd = mk_i16(true);
    let i16_nd_refs = [Some(&i16_nd[0]), Some(&i16_nd[1]), Some(&i16_nd[2]), None];
    let src_i16_nd = BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &i16_nd_refs)
        .with_nodata_override(Some(0.0))
        .with_scale_offset(0.1, 25.0);
    check_all(
        "I16 nodata+scale+sparse",
        &src_i16_nd,
        &plan_in,
        -200.0,
        250.0,
    );

    let f32_nd = mk_f32(true);
    let f32_nd_refs = [None, Some(&f32_nd[1]), Some(&f32_nd[2]), Some(&f32_nd[3])];
    let src_f32_nd =
        BandSource::new(ifd_w, ifd_h, tw, th, 0, 0, 2, 2, &f32_nd_refs).with_scale_offset(2.0, 1.5);
    check_all(
        "F32 nodata+scale+sparse",
        &src_f32_nd,
        &plan_in,
        -100.0,
        200.0,
    );
    check_all(
        "F32 nodata+scale+sparse oob",
        &src_f32_nd,
        &plan_oob,
        -100.0,
        200.0,
    );

    // 3. Non-power-of-two tile dimensions (24x24) with non-zero (tx0, ty0) = (1, 1)
    let npot_blocks: [DecodedBand; 4] =
        std::array::from_fn(|bi| u16_band(24, 24, |i| ((bi * 313 + i * 19 + 5) % 4096) as u16));
    let npot_refs = [
        Some(&npot_blocks[0]),
        Some(&npot_blocks[1]),
        Some(&npot_blocks[2]),
        Some(&npot_blocks[3]),
    ];
    let src_npot = BandSource::new(72, 72, 24, 24, 1, 1, 2, 2, &npot_refs);
    let plan_npot = sep_plan::<64>((24.5, 45.0 / 63.0), (24.5, 45.0 / 63.0), (24, 70), (24, 70));
    check_all(
        "U16 non-pot tx0=1 ty0=1",
        &src_npot,
        &plan_npot,
        0.0,
        4096.0,
    );
}

#[test]
fn sample_f64_scaled_mode_and_average_preserve_wide_values_and_reduced_mode() {
    let a = 16_777_217.0_f64;
    let b = 16_777_219.0_f64;
    // 4x4 grid with 9 copies of `a` and 7 copies of `b`; top-left 2x2 has 3x `a` + 1x `b`.
    let vals = vec![a, a, b, b, a, b, b, b, a, a, a, b, a, a, a, b];
    let band = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::F64(vals.clone().into_boxed_slice()),
        stats: clean_stats(a as f32, b as f32),
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &blocks);

    // Native 1:1 grid preserves exact source values for Mode and Average (even with tiny jitter).
    for row in 0..4 {
        for col in 0..4 {
            let want = vals[row * 4 + col];
            for mode in [ResampleMode::Mode, ResampleMode::Average] {
                assert_eq!(
                    sample_f64_scaled(&src, col as f64, row as f64, 1.0, 1.0, mode).to_bits(),
                    want.to_bits(),
                    "native 1:1 ({col},{row}) {mode:?}"
                );
                assert_eq!(
                    sample_f64_scaled(&src, col as f64 + 1e-13, row as f64 - 1e-13, 1.0, 1.0, mode)
                        .to_bits(),
                    want.to_bits(),
                    "native 1:1 jitter ({col},{row}) {mode:?}"
                );
            }
        }
    }

    // Reduced 2x2 top-left quadrant (3x a, 1x b).
    assert_eq!(
        sample_f64_scaled(&src, 0.5, 0.5, 2.0, 2.0, ResampleMode::Mode).to_bits(),
        a.to_bits()
    );
    assert_eq!(
        sample_f64_scaled(&src, 0.5, 0.5, 2.0, 2.0, ResampleMode::Average).to_bits(),
        ((3.0 * a + b) / 4.0).to_bits()
    );

    // Reduced 1x1 over full 4x4 (9x a, 7x b) -> exact mode `a`.
    assert_eq!(
        sample_f64_scaled(&src, 1.5, 1.5, 4.0, 4.0, ResampleMode::Mode).to_bits(),
        a.to_bits()
    );

    // Adjacent f32-colliding integers (16_777_216, 16_777_217, 16_777_218) must not merge.
    let adj = vec![
        16_777_216.0_f64,
        16_777_217.0_f64,
        16_777_218.0_f64,
        16_777_218.0_f64,
    ];
    let adj_band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F64(adj.into_boxed_slice()),
        stats: clean_stats(16_777_216.0, 16_777_218.0),
    };
    let adj_blocks = [Some(&adj_band)];
    let adj_src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &adj_blocks);
    assert_eq!(
        sample_f64_scaled(&adj_src, 0.5, 0.5, 2.0, 2.0, ResampleMode::Mode).to_bits(),
        16_777_218.0_f64.to_bits()
    );

    // High-precision float64 values above f32 significand precision.
    let f1 = 1.000_000_000_000_000_2_f64;
    let f2 = 1.000_000_000_000_000_4_f64;
    let fvals = vec![f1, f1, f1, f2];
    let fband = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F64(fvals.clone().into_boxed_slice()),
        stats: clean_stats(1.0, 1.0),
    };
    let fblocks = [Some(&fband)];
    let fsrc = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &fblocks);
    for (i, &want) in fvals.iter().enumerate() {
        let col = (i % 2) as f64;
        let row = (i / 2) as f64;
        for mode in [ResampleMode::Mode, ResampleMode::Average] {
            assert_eq!(
                sample_f64_scaled(&fsrc, col, row, 1.0, 1.0, mode).to_bits(),
                want.to_bits()
            );
        }
    }
    assert_eq!(
        sample_f64_scaled(&fsrc, 0.5, 0.5, 2.0, 2.0, ResampleMode::Mode).to_bits(),
        f1.to_bits()
    );
}

#[test]
fn sample_f64_general_cubic_lanczos_and_bilinear_corner_1680() {
    use crate::render::{sample_f64_general, sample_f64_scaled};
    use cogzilla_codec::{BandData, DecodedBand};

    // 8x8 impulse row [0,0,0,1,0,0,0,0]: at u=3.5, bilinear=0.5, cubic=0.5625, lanczos≈0.611413
    let mut vals = Vec::with_capacity(64);
    for _ in 0..8 {
        vals.extend_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let band = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F64(vals.into_boxed_slice()),
        stats: clean_stats(0.0, 1.0),
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks);
    let bil = sample_f64_scaled(&src, 3.5, 3.5, 1.0, 1.0, ResampleMode::Bilinear);
    let cub = sample_f64_scaled(&src, 3.5, 3.5, 1.0, 1.0, ResampleMode::Cubic);
    let lan = sample_f64_scaled(&src, 3.5, 3.5, 1.0, 1.0, ResampleMode::Lanczos);
    assert!((bil - 0.5).abs() < 1e-12, "bilinear={bil}");
    assert!((cub - 0.5625).abs() < 1e-12, "cubic={cub}");
    assert!((lan - 0.611_413_13).abs() < 1e-5, "lanczos={lan}");

    // Valid corner upsampling at u=-0.4, v=-0.4 must match f32 (7.0, not NaN)
    let cband = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F64(vec![7.0; 64].into_boxed_slice()),
        stats: clean_stats(7.0, 7.0),
    };
    let cblocks = [Some(&cband)];
    let csrc = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &cblocks);
    let corner = sample_f64_general(&csrc, -0.4, -0.4, ResampleMode::Bilinear);
    assert!(
        (corner - 7.0).abs() < 1e-12,
        "expected 7.0 at valid corner, got {corner}"
    );
}

#[test]
fn test_rms_single_pixel_footprint_returns_abs_f32_and_f64() {
    use crate::render::{sample_f64_scaled, sample_general_scaled};
    use cogzilla_codec::{BandData, DecodedBand};
    use cogzilla_raster::AlignedF32Slab;

    let f32_band = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::F32(AlignedF32Slab::filled(16, -3.0_f32)),
        stats: clean_stats(-3.0, -3.0),
    };
    let f32_blocks = [Some(&f32_band)];
    let f32_src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &f32_blocks);
    let r32 = sample_general_scaled(&f32_src, 1.0, 1.0, 1.0, 1.0, ResampleMode::Rms);
    assert!(
        (r32 - 3.0_f32).abs() < 1e-6,
        "f32 1-pixel RMS(-3.0) must be +3.0, got {r32}"
    );

    let f64_band = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::F64(vec![-3.0_f64; 16].into_boxed_slice()),
        stats: clean_stats(-3.0, -3.0),
    };
    let f64_blocks = [Some(&f64_band)];
    let f64_src = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &f64_blocks);
    let r64 = sample_f64_scaled(&f64_src, 1.0, 1.0, 1.0, 1.0, ResampleMode::Rms);
    assert!(
        (r64 - 3.0_f64).abs() < 1e-12,
        "f64 1-pixel RMS(-3.0) must be +3.0, got {r64}"
    );
}

#[test]
fn resample_float_point_and_footprint_f32_f64_parity() {
    use crate::render::{
        sample_f64_general, sample_f64_scaled, sample_general_scaled, sample_general_unwidened,
    };
    use cogzilla_codec::{BandData, DecodedBand};
    use cogzilla_raster::AlignedF32Slab;

    // 1) Corner coverage near (-0.4, -0.4): both precisions normalize over the in-raster taps.
    let c32 = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F32(AlignedF32Slab::filled(64, 7.0_f32)),
        stats: clean_stats(7.0, 7.0),
    };
    let c64 = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F64(vec![7.0_f64; 64].into_boxed_slice()),
        stats: clean_stats(7.0, 7.0),
    };
    let (b32, b64) = ([Some(&c32)], [Some(&c64)]);
    let s32 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &b32);
    let s64 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &b64);
    for mode in [ResampleMode::CubicSpline, ResampleMode::Gauss] {
        assert!((sample_general_unwidened(&s32, -0.4, -0.4, 1.0, 1.0, mode) - 7.0).abs() < 1e-6);
        let v64 = sample_f64_general(&s64, -0.4, -0.4, mode);
        assert!((v64 - 7.0).abs() < 1e-12, "{mode:?} f64={v64}");
    }

    // 2) Cubic at fractional x, integer y with NaN in a zero-weight row: both precisions stay cubic.
    let mut g32_slab = AlignedF32Slab::filled(64, 0.0_f32);
    let mut g64 = vec![0.0_f64; 64];
    for x in 0..8 {
        let v = (x * x) as f64;
        g32_slab.as_mut_slice()[3 * 8 + x] = v as f32;
        g64[3 * 8 + x] = v;
    }
    g32_slab.as_mut_slice()[2 * 8 + 3] = f32::NAN;
    g64[2 * 8 + 3] = f64::NAN;
    let partial_stats = |min: f32, max: f32| BlockStats {
        all_nodata: false,
        no_nodata: false,
        min,
        max,
    };
    let nb32 = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F32(g32_slab),
        stats: partial_stats(0.0, 49.0),
    };
    let nb64 = DecodedBand {
        width: 8,
        height: 8,
        data: BandData::F64(g64.into_boxed_slice()),
        stats: partial_stats(0.0, 49.0),
    };
    let (nb32_arr, nb64_arr) = ([Some(&nb32)], [Some(&nb64)]);
    let ns32 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &nb32_arr);
    let ns64 = BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &nb64_arr);
    // At (3.5, 3.0), row 3 has [4, 9, 16, 25] -> bilinear = 12.5, Keys cubic = 12.25.
    assert!(
        (sample_general_unwidened(&ns32, 3.5, 3.0, 1.0, 1.0, ResampleMode::Cubic) - 12.25).abs()
            < 1e-5
    );
    assert!((sample_f64_general(&ns64, 3.5, 3.0, ResampleMode::Cubic) - 12.25).abs() < 1e-12);

    // 3) All 9 footprint modes match between f32 and f64 with edge clamping and an in-footprint nodata pixel.
    // Clipped footprint at (0.25, 0.25) with scale (3, 3) covers [0, 2.25] x [0, 2.25] (indices 0..=2);
    // NaN at (1, 0) is inside the footprint with weight 1.0.
    let f32_vals = [
        1.0_f32,
        f32::NAN,
        2.0,
        3.0,
        2.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        13.0,
        14.0,
        15.0,
    ];
    let mut f32_slab = AlignedF32Slab::filled(16, 0.0_f32);
    f32_slab.as_mut_slice().copy_from_slice(&f32_vals);
    let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| v as f64).collect();
    let fb32 = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::F32(f32_slab),
        stats: partial_stats(1.0, 15.0),
    };
    let fb64 = DecodedBand {
        width: 4,
        height: 4,
        data: BandData::F64(f64_vals.into_boxed_slice()),
        stats: partial_stats(1.0, 15.0),
    };
    let (fb32_arr, fb64_arr) = ([Some(&fb32)], [Some(&fb64)]);
    let fs32 = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &fb32_arr);
    let fs64 = BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &fb64_arr);
    assert!(
        (sample_f64_scaled(&fs64, 0.25, 0.25, 3.0, 3.0, ResampleMode::Min) - 1.0).abs() < 1e-12
    );
    assert!(
        (sample_f64_scaled(&fs64, 0.25, 0.25, 3.0, 3.0, ResampleMode::Max) - 10.0).abs() < 1e-12
    );
    assert!(
        (sample_f64_scaled(&fs64, 0.25, 0.25, 3.0, 3.0, ResampleMode::Mode) - 2.0).abs() < 1e-12
    );
    for mode in [
        ResampleMode::Average,
        ResampleMode::Sum,
        ResampleMode::Rms,
        ResampleMode::Min,
        ResampleMode::Max,
        ResampleMode::Med,
        ResampleMode::Q1,
        ResampleMode::Q3,
        ResampleMode::Mode,
    ] {
        let v32 = sample_general_scaled(&fs32, 0.25, 0.25, 3.0, 3.0, mode);
        let v64 = sample_f64_scaled(&fs64, 0.25, 0.25, 3.0, 3.0, mode);
        assert!(
            (v32 as f64 - v64).abs() < 1e-5,
            "{mode:?}: f32={v32} vs f64={v64}"
        );
    }
}

#[test]
fn large_footprint_includes_both_phases_of_alternating_stripes() {
    let band = f32_band(
        128,
        1,
        0.0,
        100.0,
        |x, _| if x % 2 == 0 { 100.0 } else { 0.0 },
    );
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    for (mode, want) in [
        (ResampleMode::Average, 50.0),
        (ResampleMode::Max, 100.0),
        (ResampleMode::Sum, 6400.0),
    ] {
        assert_eq!(
            sample_general_scaled(&src, 63.5, 0.0, 128.0, 1.0, mode),
            want
        );
    }
}

#[test]
fn widened_planes_distinguish_sources_sharing_the_first_block() {
    let shared = u8_band(4, 4, |_| 0);
    let sampler =
        WidenedSampler::with_grid(ResampleMode::Bilinear, 2.0, 1.0, vec![6.0], vec![1.0]).unwrap();
    for value in [10, 90] {
        let right = u8_band(4, 4, |_| value);
        let blocks = [Some(&shared), Some(&right)];
        let src = BandSource::new(8, 4, 4, 4, 0, 0, 2, 1, &blocks);
        let plane = sampler.grid_plane(&src).unwrap();
        assert_eq!(&*plane, &[f32::from(value)]);
        assert!(std::rc::Rc::ptr_eq(
            &plane,
            &sampler.grid_plane(&src).unwrap()
        ));
    }
}

#[test]
fn lanczos_integer_roots_do_not_leak_adjacent_impulses() {
    let band = f32_band(256, 8, 0.0, 1e8, |x, _| if x == 129 { 1e8 } else { 0.0 });
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    for x in [127.0, 128.0, 130.0, 131.0] {
        assert_eq!(
            sample_general_scaled(&src, x, 3.0, 1.0, 1.0, ResampleMode::Lanczos),
            0.0
        );
    }
}

#[test]
fn nearest_half_pixel_boundary_in_scalar_and_rows() {
    let band = u8_band(2, 2, |i| [10, 20, 30, 40][i]);
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let lo = 0.5_f32.next_down();
    for u in [f64::from(lo), 0.5_f64.next_down(), 0.5] {
        let index = u32::from(u >= 0.5);
        assert_eq!(
            ResampleMode::Nearest.fetch_bounds(u, u, 1.0, false, 0, 2),
            (index, index)
        );
    }
    assert_eq!(sample_nearest::<false>(&src, lo, 0.0), 10.0);
    assert_eq!(
        sample_f64_general(&src, 0.5_f64.next_down(), 0.0, ResampleMode::Nearest),
        10.0
    );
    let plan = sep_plan::<2>((lo, 0.5 - lo), (lo, 0.5 - lo), (0, 1), (0, 1));
    let style = raw_f32_style(0.0, 255.0, ColormapName::Grayscale, ResampleMode::Nearest);
    let raw = render_single_specialized::<2, false, true>(&plan, &src, &style);
    let rgb = std::array::from_fn(|_| single_src(&blocks));
    let fast = CleanRgbNearestPlan::build(
        &plan,
        &rgb,
        [cogzilla_raster::RescaleSpec::new(0., 255.); 3],
    );
    for py in 0..2 {
        let mut row = [0; 6];
        fast.sample_row(
            &plan,
            py,
            &rgb,
            [cogzilla_raster::RescaleSpec::new(0., 255.); 3],
            &mut row,
        );
        for px in 0..2 {
            let want = 10 * (1 + 2 * py + px) as u8;
            assert_eq!(read_f32::<2>(&raw, 0, py, px), f32::from(want));
            assert_eq!(&row[3 * px..3 * px + 3], &[want; 3]);
        }
    }
}

#[test]
fn widened_bilinear_keeps_sub_f32_distance() {
    let band = u8_band(4, 1, |i| u8::from(i == 3));
    let blocks = [Some(&band)];
    let u = 1.0 + 2.0_f64.powi(-27);
    assert_eq!(
        sample_f64_scaled(
            &single_src(&blocks),
            u,
            0.0,
            2.0,
            1.0,
            ResampleMode::Bilinear
        ),
        2.0_f64.powi(-29)
    );
}

#[test]
fn single_valid_pixel_supplies_all_in_raster_kernel_weight() {
    let band = f32_band(1, 1, 7.0, 7.0, |_, _| 7.0);
    let blocks = [Some(&band)];
    for mode in [ResampleMode::Gauss, ResampleMode::CubicSpline] {
        assert!(
            (sample_general_scaled(&single_src(&blocks), 0.0, 0.0, 1.0, 1.0, mode) - 7.0).abs()
                < 1e-6
        );
    }
}

#[test]
fn rms_preserves_large_and_small_f64_magnitudes() {
    for v in [1e200, 1e-200] {
        let band = DecodedBand {
            width: 2,
            height: 1,
            data: BandData::F64(Box::new([v, v])),
            stats: clean_stats(v as f32, v as f32),
        };
        let blocks = [Some(&band)];
        assert_eq!(
            sample_f64_scaled(&single_src(&blocks), 0.5, 0.0, 2.0, 1.0, ResampleMode::Rms),
            v
        );
    }
}

#[test]
fn flat_terrain_is_lit_at_zenith_in_scalar_and_simd() {
    let alg = DemAlgorithm::Shadows {
        azimuth_deg: 0.0,
        altitude_deg: 90.0,
        radius: 1,
        z_factor: 1.0,
        penumbra_deg: 0.0,
    };
    for clean in [false, true] {
        assert_eq!(
            eval_horizon_plane_with_clean(&[0.0; 33], 9, 1, 1, 1.0, 1.0, alg, clean),
            [1.0; 9]
        );
    }
}

#[test]
fn normalized_tpi_uses_mean_pixel_size_for_radius_one() {
    let grid = DemPlaneGrid {
        w: 1,
        h: 1,
        halo: 1,
        dx_m: 2.0,
        dy_m: 6.0,
    };
    let alg = DemAlgorithm::Tpi {
        radius: 1,
        radius_m: None,
        normalize: true,
    };
    let mut elev = [0.0; 9];
    elev[4] = 30.0;
    assert_eq!(eval_dem_scalar_plane(&elev, grid, alg), [7.5]);
}

fn flat_relief() -> DemAlgorithm {
    DemAlgorithm::ShadedRelief {
        azimuth_deg: 90.0,
        altitude_deg: 45.0,
        z_factor: 1.0,
        blend_intensity: 0.0,
        multidirectional: false,
        cast_shadows: true,
        ambient_svf: 0.0,
        shadow_radius: 8,
        penumbra_deg: 0.0,
    }
}

#[test]
fn zero_halo_relief_preserves_finite_centers() {
    let grid = DemPlaneGrid {
        w: 3,
        h: 3,
        halo: 0,
        dx_m: 1.0,
        dy_m: 1.0,
    };
    let style = ShadedReliefStyle {
        ramp: cogzilla_raster::RescaleSpec::new(0.0, 255.0),
        lut_rgb: &[[10, 20, 30]; 256],
        custom: None,
        alg: flat_relief(),
    };
    assert_eq!(
        eval_shaded_relief_plane(&[0.0; 9], grid, style),
        [[10, 20, 30, 255]; 9]
    );
}

#[test]
fn terrain_and_shaded_relief_encode_numeric_rgb_planes() {
    let band = f32_band(2, 2, 0.0, 0.0, |_, _| 0.0);
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let empty = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &[None]);
    let plan = sep_plan::<2>((0.0, 1.0), (0.0, 1.0), (0, 1), (0, 1));
    for format in [
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
    ] {
        let wide = matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64);
        let header = if matches!(format, OutputFormat::Npy | OutputFormat::NpyF64) {
            encode_npy_header(if wide { "<f8" } else { "<f4" }, &[3, 2, 2])
        } else {
            Vec::new()
        };
        let style =
            raw_f32_style(0.0, 255.0, ColormapName::Viridis, ResampleMode::Nearest).format(format);
        for src in [&src, &empty] {
            let terrain = render_terrain_tile(
                &plan,
                src,
                DemAlgorithm::TerrainRgb {
                    nodata_height: None,
                },
                style.resample,
                format,
            );
            let relief = render_dem_algorithm(&plan, src, flat_relief(), 1.0, &style);
            for (bytes, rgb) in [
                (terrain, [1, 134, 160]),
                (relief, style.colormap.lut().rgb_table()[0]),
            ] {
                let mut expected = header.clone();
                for ch in rgb {
                    let v = if src.all_nodata() {
                        f32::NAN
                    } else {
                        f32::from(ch)
                    };
                    for _ in 0..4 {
                        if wide {
                            expected.extend(f64::from(v).to_le_bytes());
                        } else {
                            expected.extend(v.to_le_bytes());
                        }
                    }
                }
                assert_eq!(&bytes[..], expected, "{format:?}");
            }
        }
    }
}

#[test]
fn complex_rms_weights_components_and_rejects_unordered_statistics() {
    let mut re = AlignedF32Slab::filled(4, 0.0);
    re.as_mut_slice().copy_from_slice(&[2.0, 8.0, 2.0, 8.0]);
    let band = DecodedBand {
        width: 2,
        height: 2,
        stats: clean_stats(2.0, 8.0),
        data: BandData::ComplexF32 {
            re,
            im: AlignedF32Slab::filled(4, 0.0),
        },
    };
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let real =
        |u, mode| sample_complex_general_scaled(&src, u, 0.5, 2.0, 2.0, mode, ComplexMode::Real);
    assert_eq!(real(0.5, ResampleMode::Rms), 34.0_f32.sqrt());
    // Left column has full overlap, right column half overlap.
    assert_eq!(real(0.0, ResampleMode::Rms), 24.0_f32.sqrt());
    for mode in [
        ResampleMode::Min,
        ResampleMode::Max,
        ResampleMode::Med,
        ResampleMode::Q1,
        ResampleMode::Q3,
    ] {
        assert!(real(0.5, mode).is_nan(), "{mode:?}");
    }
}

#[test]
fn cfloat64_bilinear_retains_source_precision_through_projection_and_encoding() {
    let value = 16_777_217.0;
    let band = DecodedBand {
        width: 2,
        height: 2,
        stats: clean_stats(value as f32, value as f32),
        data: BandData::ComplexF64 {
            re: vec![value; 4].into(),
            im: vec![0.0; 4].into(),
        },
    };
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let plan = sep_plan::<1>((0.5, 0.0), (0.5, 0.0), (0, 1), (0, 1));
    let style = SingleBandStyle {
        format: OutputFormat::RawF64,
        resample: ResampleMode::Bilinear,
        ..Default::default()
    };
    assert_eq!(
        &render_complex_tile(&plan, &src, &style, ComplexMode::Real)[..],
        &value.to_le_bytes()
    );
}

#[test]
fn coherence_extrapolates_west_and_north_in_both_source_coordinates() {
    let reference = f32_band(4, 4, 1.0, 1.0, |_, _| 1.0);
    let first = [Some(&reference)];
    let style = SingleBandStyle {
        format: OutputFormat::RawF32,
        resample: ResampleMode::Nearest,
        ..Default::default()
    };
    for transpose in [false, true] {
        let cols = vec![1.0, 2.0, 1.0, 2.0];
        let rows = vec![1.0, 1.0, 2.0, 2.0];
        let (u, v) = if transpose {
            (rows, cols)
        } else {
            (cols, rows)
        };
        let plan = CoordPlan::<2>::Exact2D {
            origin: Default::default(),
            u: u.into(),
            v: v.into(),
            src_min_col: 1,
            src_max_col: 2,
            src_min_row: 1,
            src_max_row: 2,
            all_in_bounds: true,
        };
        for first_col in [false, true] {
            let band = f32_band(4, 4, -1.0, 1.0, |x, y| {
                if (if first_col { x } else { y }) == 0 {
                    -1.0
                } else {
                    1.0
                }
            });
            let second = [Some(&band)];
            let tile = render_complex_coherence_tile(
                &plan,
                &single_src(&first),
                &single_src(&second),
                3,
                &style,
            );
            assert_eq!(f32::from_le_bytes(tile[..4].try_into().unwrap()), 1.0 / 3.0);
        }
    }
}

#[test]
fn numeric_rgb_encodes_chw_width_header_and_wide_samples() {
    let plan = sep_plan::<1>((1.0, 1.0), (1.0, 1.0), (1, 1), (1, 1));
    for values in [[1.0, 2.0, 3.0], [16_777_217., 2.0, 3.0]] {
        let bands = values.map(|v| DecodedBand {
            width: 4,
            height: 4,
            stats: clean_stats(v as f32, v as f32),
            data: BandData::F64(vec![v; 16].into()),
        });
        let blocks = bands.each_ref().map(|b| [Some(b)]);
        let srcs = blocks.each_ref().map(single_src);
        for format in [
            OutputFormat::RawF32,
            OutputFormat::RawF64,
            OutputFormat::Npy,
            OutputFormat::NpyF64,
        ] {
            let wide = matches!(format, OutputFormat::RawF64 | OutputFormat::NpyF64);
            let expected = |rgb: [f64; 3]| {
                let mut bytes = if matches!(format, OutputFormat::Npy | OutputFormat::NpyF64) {
                    encode_npy_header(if wide { "<f8" } else { "<f4" }, &[3, 1, 1])
                } else {
                    Vec::new()
                };
                for v in rgb {
                    if wide {
                        bytes.extend(v.to_le_bytes());
                    } else {
                        bytes.extend((v as f32).to_le_bytes());
                    }
                }
                bytes
            };
            for resample in [
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                ResampleMode::Cubic,
                ResampleMode::Average,
            ] {
                let style = RgbStyle {
                    format,
                    resample,
                    ..Default::default()
                };
                assert_eq!(
                    &render_rgb_bands(&plan, &srcs, &style)[..],
                    expected(values)
                );
            }
            // Subtracting the 2^24 pedestal exposes rounding before the Lupton transform.
            let minimum = if values[0] > 3.0 { 16_777_216.0 } else { 0.0 };
            let params = LuptonParams {
                minimum: [minimum, 0.0, 0.0],
                ..Default::default()
            };
            let r = if wide {
                (values[0] - f64::from(minimum)) as f32
            } else {
                values[0] as f32 - minimum
            };
            let rgb = lupton_rgb_f32(r, 2.0, 3.0, &LuptonParams::default()).map(f64::from);
            assert_eq!(
                &render_lupton_rgb(&plan, &srcs, &params, ResampleMode::Nearest, format)[..],
                expected(rgb)
            );
        }
    }
}

#[test]
fn scaled_point_interpolation_matches_checked_taps() {
    for dirty in [false, true] {
        let mut band = f32_band(8, 8, 0.0, 96.0, |x, y| {
            if dirty && x == 3 && y == 4 {
                f32::NAN
            } else {
                (x * x + y * 5) as f32
            }
        });
        band.stats.no_nodata = !dirty;
        let blocks = [Some(&band)];
        for (scale, offset, safe) in [
            (-0.37, 9.25, true),
            (f32::MAX, 1.0, false),
            (f32::NAN, 0.0, false),
        ] {
            let src =
                BandSource::new(8, 8, 8, 8, 0, 0, 1, 1, &blocks).with_scale_offset(scale, offset);
            assert_eq!(src.is_clean_inbounds(2, 5, 2, 5), safe && !dirty);
            assert_eq!(src.interior_4x4_f32(3, 4).is_some(), safe && !dirty);
            for yi in -2..=30 {
                for xi in -2..=30 {
                    let (u, v) = (xi as f32 * 0.25, yi as f32 * 0.25);
                    let p = stencil::BandStencil::for_band(&src, u, v).unwrap();
                    let read = |x, y| src.sample_checked(x, y);
                    for (got, expected) in [
                        (sample_bilinear::<false>(&src, u, v), p.bilinear(read)),
                        (sample_cubic(&src, u, v), p.cubic(read)),
                    ] {
                        assert!(
                            got == expected
                                || (got.is_nan() && expected.is_nan())
                                || (got - expected).abs() <= 1e-5,
                            "({u}, {v}): {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn scaled_partial_grid_keeps_checked_weights_at_the_block_edge() {
    let band = f32_band(4, 4, 2.0, 2.0, |_, _| 2.0);
    let blocks = [Some(&band)];
    let src = BandSource::new(8, 4, 4, 4, 1, 0, 1, 1, &blocks).with_scale_offset(-3.0, 20.0);
    assert!(src.is_clean_inbounds(4, 7, 0, 3));
    assert!(!src.is_clean_inbounds(3, 4, 0, 3));
    for u in [3.25, 3.5, 3.75] {
        let expected = if u < 3.5 { f32::NAN } else { 14.0 };
        for value in [
            sample_bilinear::<false>(&src, u, 1.5),
            sample_cubic(&src, u, 1.5),
        ] {
            assert!(value == expected || (value.is_nan() && expected.is_nan()));
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rgb_u8_endpoint_across_simd_and_scalar_tail() {
    let bands = [27, 234, 235].map(|v| u8_band(16, 16, |_| v));
    let refs = bands.each_ref().map(|b| [Some(b)]);
    let srcs = refs.each_ref().map(single_src);
    let plan = sep_plan::<9>((1., 1.), (1., 1.), (1, 10), (1, 10));
    for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
        let style = RgbStyle {
            rescale_min: [27.; 3],
            rescale_max: [234.; 3],
            resample,
            format: OutputFormat::RawRgba,
        };
        let rgba = render_rgb_bands(&plan, &srcs, &style);
        assert_eq!(&rgba[..], &[0, 255, 255, 255].repeat(81));
    }
}

#[test]
fn output_format_errors_match_available_encoders() {
    let unknown = "bogus".parse::<OutputFormat>().unwrap_err().to_string();
    for (name, format) in [
        (
            "avif",
            OutputFormat::Avif {
                quality: 65,
                speed: 8,
            },
        ),
        ("jxl", OutputFormat::jxl(None, true)),
        ("jpeg", OutputFormat::Jpeg { quality: 85 }),
        ("webp", OutputFormat::Webp { quality: None }),
    ] {
        let parsed = name.parse::<OutputFormat>();
        assert_eq!(unknown.contains(name), parsed.is_ok(), "{unknown}");
        if let Err(err) = parsed {
            assert!(
                err.to_string()
                    .contains(&format!("requires the '{name}-encode' feature"))
            );
            assert!(empty_tile_bytes(2, format, 1).is_empty());
            assert!(encode_rgba_tile(&[255; 16], 2, true, format).is_empty());
            assert!(encode_grey_rgba_tile(&[255; 16], 2, true, format).is_empty());
        }
    }
}

#[test]
fn invalid_tile_sizes_and_short_png_inputs_return_empty_bytes() {
    for size in [0, 16_385, u32::MAX] {
        assert!(crate::avif::empty_transparent_avif(size).is_empty());
    }
    for opaque in [false, true] {
        for size in [0, 2, u32::MAX] {
            assert!(encode_rgba_tile(&[0; 15], size, opaque, OutputFormat::Png).is_empty());
            assert!(encode_grey_rgba_tile(&[0; 15], size, opaque, OutputFormat::Png).is_empty());
        }
    }
    for format in [
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
    ] {
        assert_eq!(
            encode_rgba_tile(&[1, 2, 3, 4], 1, true, format).as_ref(),
            &[1, 2, 3, 4]
        );
    }
}

#[test]
fn gdal_order_statistics_select_observed_values() {
    let check = |values: &[f32], expected: [f32; 3]| {
        let n = values.len() as u32;
        let band = f32_band(n, 1, 0.0, 255.0, |x, _| values[x as usize]);
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        let center = (n - 1) as f32 * 0.5;
        for (mode, want) in [ResampleMode::Q1, ResampleMode::Med, ResampleMode::Q3]
            .into_iter()
            .zip(expected)
        {
            let got = sample_general_scaled(&src, center, 0.0, n as f32, 1.0, mode);
            let wide = sample_f64_scaled(&src, center.into(), 0.0, n.into(), 1.0, mode);
            if want.is_nan() {
                assert!(got.is_nan() && wide.is_nan());
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{mode:?} n={n}");
                assert_eq!(wide.to_bits(), f64::from(want).to_bits(), "{mode:?} n={n}");
            }
        }
    };
    check(&[7.0], [7.0; 3]);
    check(&[3.0, 1.0], [1.0, 1.0, 3.0]);
    check(&[5.0, 3.0, 7.0], [3.0, 5.0, 7.0]);
    check(&[77.0, 63.0, 72.0, 69.0], [63.0, 69.0, 72.0]);
    check(&[4.0, 1.0, 3.0, 2.0, 5.0], [2.0, 3.0, 4.0]);
    check(&[9.0, 2.0, 2.0, 5.0], [2.0, 2.0, 5.0]);
    check(&[0.0, -0.0], [-0.0, -0.0, 0.0]);
    check(&[-0.0, 0.0], [-0.0, -0.0, 0.0]);
    check(&[f32::NAN, 4.0, 1.0, 3.0], [1.0, 3.0, 4.0]);
    check(&[f32::NAN, 3.0, f32::NAN], [3.0; 3]);
    check(&[f32::NAN; 4], [f32::NAN; 3]);
    let large: Vec<_> = (1..=65).rev().map(|v| v as f32).collect();
    check(&large[1..], [16.0, 32.0, 48.0]);
    check(&large, [17.0, 33.0, 49.0]);
}

#[test]
fn gdal_order_statistics_count_partial_cells_once() {
    let band = u8_band(4, 1, |i| [10, 20, 30, 40][i]);
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    let ranks = |left: f64, right: f64| {
        [ResampleMode::Q1, ResampleMode::Med, ResampleMode::Q3].map(|mode| {
            sample_f64_scaled(
                &src,
                (left + right - 1.0) * 0.5,
                0.0,
                right - left,
                1.0,
                mode,
            )
        })
    };
    // Rasterio 1.5.2 / GDAL 3.12.2 reproject. Area weighting would give
    // [20, 20, 20] in both of the first two cases.
    assert_eq!(ranks(0.875, 2.0), [10.0, 10.0, 20.0]);
    assert_eq!(ranks(0.875, 2.125), [10.0, 20.0, 30.0]);
    assert_eq!(ranks(1.0, 3.0), [20.0, 20.0, 30.0]);
    assert_eq!(ranks(1.0 - 1e-12, 3.0 + 1e-12), [20.0, 20.0, 30.0]);
}

#[test]
fn native_fractional_footprints_u8() {
    use ResampleMode::{Max, Med, Min, Mode, Q1, Q3};
    for (lo, hi, modes) in [
        (1, 201, [Q1, Min, Med, Mode]),
        (201, 1, [Q3, Max, Med, Mode]),
    ] {
        let band = u8_band(8, 2, |i| if i % 8 < 4 { lo } else { hi });
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        for mode in modes {
            for i in 0..12 {
                let actual = sample_native_footprint(&src, i, 6, 2, mode, true);
                assert_eq!(
                    actual,
                    f64::from(if i % 6 < 3 { lo } else { hi }),
                    "{mode:?} at {i}"
                );
            }
        }
    }
    // The first footprint overlaps the second cell by just 1/100001.
    let band = u8_band(100_002, 1, |i| if i == 0 { 201 } else { 1 });
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    assert_eq!(sample_native_footprint(&src, 0, 100_001, 1, Q1, true), 1.0);

    for (last, expected) in [(3, 2.5), (19, 14.5)] {
        let band = u8_band(4, 2, |i| if i % 4 == 3 { last } else { 1 });
        let blocks = [Some(&band)];
        let src = single_src(&blocks);
        for i in 0..6 {
            assert_eq!(
                sample_native_footprint(&src, i, 3, 2, ResampleMode::Average, true),
                if i % 3 == 2 { expected } else { 1. }
            );
        }
    }
}

#[test]
fn round_integer_mean_restores_inexact_ties() {
    use super::round_integer_mean;
    for (mean, want) in [
        (1.25, 1.),
        (2.5, 3.),
        (-2.5, -3.),
        // 5/2 from thirds, a few rounding steps short of the tie.
        (2.5 - 4. * f64::EPSILON, 3.),
        (-2.5 + 4. * f64::EPSILON, -3.),
        (65_534.5f64.next_down(), 65_535.),
        // Real fractions, however close, are not ties.
        (2.499_999_9, 2.),
        (-2.499_999_9, -2.),
        (0.499_999_999, 0.),
        (65_534.499_998, 65_534.),
        (1_000.499_951, 1_000.),
        (-1_000.499_951, -1_000.),
        (4_294_967_295., 4_294_967_295.),
        (1e15, 1e15),
        (1e9 + 0.499, 1e9),
        // Adding 0.5 would move this odd integer above 2^52.
        (4_503_599_627_370_497., 4_503_599_627_370_497.),
        (0., 0.),
    ] {
        assert_eq!(round_integer_mean(mean), want, "{mean}");
    }
    assert!(round_integer_mean(f64::NAN).is_nan());
}

#[test]
fn sum_follows_local_row_spacing_in_every_renderer_3210() {
    let band = f32_band(32, 64, 1., 1., |_, _| 1.);
    let blocks = [Some(&band)];
    let src = single_src(&blocks);
    // Row edges at i^2 / 8 + 2 i tile the 64 source rows exactly, with steps of 2.125 to 5.875.
    let edge = |i: usize| (i * i) as f32 / 8. + 2. * i as f32;
    let mut plan = sep_plan::<16>((0.5, 2.), (0., 1.), (0, 31), (0, 63));
    let CoordPlan::Separable1D { v, .. } = &mut plan else {
        unreachable!()
    };
    **v = std::array::from_fn(|i| 0.5 * (edge(i) + edge(i + 1)) - 0.5);

    let check = |name: &str, out: &[f32]| {
        for (i, &value) in out.iter().enumerate() {
            let row = i / 16 % 16;
            assert_eq!(value, 2. * (edge(row + 1) - edge(row)), "{name} {i}");
        }
    };
    let f32s = |raw: &[u8]| -> Vec<f32> {
        let words = raw.as_chunks::<4>().0;
        words.iter().map(|&b| f32::from_le_bytes(b)).collect()
    };
    let f64s = |raw: &[u8]| -> Vec<f32> {
        let words = raw.as_chunks::<8>().0;
        words
            .iter()
            .map(|&b| f64::from_le_bytes(b) as f32)
            .collect()
    };
    let mode = ResampleMode::Sum;
    let single = SingleBandStyle::default().resample(mode);
    let raw = single.format(OutputFormat::RawF32);
    check("single", &f32s(&render_single_band(&plan, &src, &raw)));
    let mut plane = vec![0.; 256];
    sample_single_band_into(&plan, &src, mode, &mut plane);
    check("into", &plane);
    super::dem::sample_halo_plane_into(&plan, &src, mode, 0, &mut plane);
    check("halo", &plane);

    let srcs = [
        single_src(&blocks),
        single_src(&blocks),
        single_src(&blocks),
    ];
    let rgb = |format| RgbStyle {
        resample: mode,
        format,
        ..Default::default()
    };
    let narrow = render_rgb_bands(&plan, &srcs, &rgb(OutputFormat::RawF32));
    check("rgb", &f32s(&narrow));
    let wide = render_rgb_bands(&plan, &srcs, &rgb(OutputFormat::RawF64));
    check("rgb f64", &f64s(&wide));

    // The fetch window must cover the widest row, not the mean one.
    assert_eq!(plan_fetch_scale(&plan, mode), (2., 5.875));
    assert_eq!(
        plan_fetch_scale(&plan, ResampleMode::Bilinear),
        coord_plan_scale(&plan)
    );
}

/// Bilinear over equal taps returns their value exactly, also where some taps are missing or
/// outside the raster, so flat terrain has no slope (#3160).
#[test]
fn bilinear_of_equal_taps_is_exact() {
    const N: usize = 97;
    // From the raster edge to the opposite one, at fractions that are not binary.
    let coords: [f32; N] = std::array::from_fn(|i| -0.5 + 3.0 * i as f32 / (N - 1) as f32);
    let plan = CoordPlan::<N>::Separable1D {
        origin: Default::default(),
        u: Box::new(coords),
        v: Box::new(coords),
        src_min_col: -1,
        src_max_col: 3,
        src_min_row: -1,
        src_max_row: 3,
        all_in_bounds: false,
    };
    for value in [127.0f32, 0.1, -431.7, 8848.86] {
        for hole in [None, Some((1, 1)), Some((0, 2))] {
            let mut band = f32_band(3, 3, value, value, |x, y| {
                if hole == Some((x, y)) {
                    f32::NAN
                } else {
                    value
                }
            });
            band.stats.no_nodata = hole.is_none();
            let blocks = [Some(&band)];
            let src = BandSource::new(3, 3, 3, 3, 0, 0, 1, 1, &blocks);
            let mut plane = vec![0.0; N * N];
            sample_single_band_into(&plan, &src, ResampleMode::Bilinear, &mut plane);
            let grid =
                widened_plane_separable(&coords, &coords, &src, ResampleMode::Bilinear, 1.0, 1.0);
            let mut finite = 0;
            for (i, &got) in plane.iter().enumerate() {
                let (u, v) = (coords[i % N], coords[i / N]);
                let point = sample_bilinear::<false>(&src, u, v);
                let wide = checked_bilinear(u.into(), v.into(), (3, 3), |x, y| {
                    src.sample_checked(x as i32, y as i32).into()
                });
                for got in [got, point, wide as f32, grid[i]] {
                    assert!(
                        got.is_nan() || got == value,
                        "{value} {hole:?} ({u}, {v}): {got}"
                    );
                }
                assert_eq!(got.is_nan(), grid[i].is_nan());
                finite += usize::from(got.is_finite());
            }
            assert!(finite > N * N / 2);
            assert!(hole.is_some() || finite == N * N);
        }
    }
}

/// Downsampling a flat raster keeps its value in every widened bilinear path (#3160).
#[test]
fn widened_bilinear_of_equal_taps_is_exact() {
    for (n, out) in [(10usize, 7usize), (17, 6), (40, 9), (64, 5)] {
        let scale = n as f32 / out as f32;
        let coords: Vec<f32> = (0..out).map(|i| (i as f32 + 0.5) * scale - 0.5).collect();
        for value in [127.0f32, 0.1, -431.7, 8848.86] {
            for hole in [false, true] {
                let mut band = f32_band(n as u32, n as u32, value, value, |x, y| {
                    if hole && (x, y) == (n as u32 / 2, n as u32 / 2) {
                        f32::NAN
                    } else {
                        value
                    }
                });
                band.stats.no_nodata = !hole;
                let blocks = [Some(&band)];
                let size = n as u32;
                let src = BandSource::new(size, size, size, size, 0, 0, 1, 1, &blocks);
                let mode = ResampleMode::Bilinear;
                let plane = widened_plane_separable(&coords, &coords, &src, mode, scale, scale);
                let sampler = WidenedSampler::new(mode, scale, scale);
                for (i, &got) in plane.iter().enumerate() {
                    let (u, v) = (coords[i % out], coords[i / out]);
                    let point = sample_kernel_widened(&src, u, v, scale, scale, mode);
                    let cached = sampler.sample(&src, u, v);
                    for got in [got, point, cached] {
                        assert_eq!(got, value, "{n} to {out}, hole={hole} ({u}, {v})");
                    }
                }
            }
        }
    }
}

/// An infinite tap of zero weight adds nothing on the separable grid (#3160).
#[test]
fn separable_bilinear_ignores_infinite_taps_of_zero_weight() {
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        for horizontal in [true, false] {
            let band = f32_band(2, 2, 7.0, 7.0, |x, y| {
                if (if horizontal { x } else { y }) == 1 {
                    inf
                } else {
                    7.0
                }
            });
            let blocks = [Some(&band)];
            let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks);
            // Across the infinite edge at 0, 0.5 and 1, half way along it.
            let (across, along) = ([0.0, 0.5, 1.0], [0.5]);
            let (us, vs) = if horizontal {
                (&across[..], &along[..])
            } else {
                (&along[..], &across[..])
            };
            let got = widened_plane_separable(us, vs, &src, ResampleMode::Bilinear, 1.0, 1.0);
            assert_eq!(got, [7.0, inf, inf], "horizontal={horizontal}");
        }
    }
}
