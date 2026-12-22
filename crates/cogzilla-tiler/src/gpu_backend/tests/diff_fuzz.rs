//! Randomized GPU-vs-CPU Differential Fuzzer (#1741, parent #1654).
//!
//! Runs under both **Lavapipe** in CI (`CI / GPU-vs-CPU Parity`) and **Metal** locally.
//! Exercises all 6 GPU shader pipelines through `GpuBackend::try_init_always_async` and
//! requires `Some(...)` on every supported case so a silent CPU fallback fails immediately.
//!
//! Environment knobs:
//! - `COGZILLA_GPU_FUZZ_SEED`  — u64 PRNG seed (default `0xC062_1741`)
//! - `COGZILLA_GPU_FUZZ_CASES` — total randomized cases across the 6 pipelines (default `180`)

use super::super::test_support::dem_bands;
use super::super::*;
use crate::ExprProgram;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_gpu::GpuPixelSelection;
use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_kernel::{
    ColorFormula, ColormapName, DemAlgorithm, OutputFormat, ResampleMode, RgbStyle,
    SingleBandStyle, SpeckleAlgorithm, render_dem_algorithm, render_speckle_tile,
    render_terrain_tile,
};
use cogzilla_proj::CoordPlan;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (zero external crate dependency)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn f32_01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.f32_01() * (hi - lo)
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.usize(items.len())]
    }
}

fn fuzz_seed() -> u64 {
    std::env::var("COGZILLA_GPU_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xC062_1741)
}

fn fuzz_cases() -> usize {
    std::env::var("COGZILLA_GPU_FUZZ_CASES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(180)
        .max(6)
}

pub(super) fn make_f32_band(w: u32, h: u32, vals: &[f32]) -> DecodedBand {
    let mut slab = AlignedF32Slab::new_uninit((w * h) as usize);
    slab.as_mut_slice().copy_from_slice(vals);
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut any_valid = false;
    let mut all_valid = true;
    for &v in vals {
        if v.is_finite() {
            any_valid = true;
            min = min.min(v);
            max = max.max(v);
        } else {
            all_valid = false;
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: !any_valid,
            no_nodata: all_valid,
            min: if any_valid { min } else { 0.0 },
            max: if any_valid { max } else { 0.0 },
        },
    }
}

fn make_u8_band(w: u32, h: u32, vals: Vec<u8>, nodata: Option<u8>) -> DecodedBand {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut any_valid = false;
    let mut all_valid = true;
    for &v in &vals {
        if nodata == Some(v) {
            all_valid = false;
        } else {
            any_valid = true;
            min = min.min(f32::from(v));
            max = max.max(f32::from(v));
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U8 {
            data: vals.into_boxed_slice(),
            nodata,
        },
        stats: BlockStats {
            all_nodata: !any_valid,
            no_nodata: all_valid,
            min: if any_valid { min } else { 0.0 },
            max: if any_valid { max } else { 0.0 },
        },
    }
}

fn make_u16_band(w: u32, h: u32, vals: Vec<u16>, nodata: Option<u16>) -> DecodedBand {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut any_valid = false;
    let mut all_valid = true;
    for &v in &vals {
        if nodata == Some(v) {
            all_valid = false;
        } else {
            any_valid = true;
            min = min.min(f32::from(v));
            max = max.max(f32::from(v));
        }
    }
    DecodedBand {
        width: w,
        height: h,
        data: BandData::U16 {
            data: vals.into_boxed_slice(),
            nodata,
        },
        stats: BlockStats {
            all_nodata: !any_valid,
            no_nodata: all_valid,
            min: if any_valid { min } else { 0.0 },
            max: if any_valid { max } else { 0.0 },
        },
    }
}

fn sep_coords(
    src_w: u32,
    src_h: u32,
    dst_w: usize,
    dst_h: usize,
    jitter: f32,
) -> (Vec<f32>, Vec<f32>) {
    let u = (0..dst_w)
        .map(|i| {
            let t = if dst_w <= 1 {
                0.0
            } else {
                i as f32 / (dst_w - 1) as f32
            };
            (1.0 + jitter + t * (src_w as f32 - 3.0)).clamp(0.5, src_w as f32 - 1.5)
        })
        .collect();
    let v = (0..dst_h)
        .map(|j| {
            let t = if dst_h <= 1 {
                0.0
            } else {
                j as f32 / (dst_h - 1) as f32
            };
            (1.0 + jitter + t * (src_h as f32 - 3.0)).clamp(0.5, src_h as f32 - 1.5)
        })
        .collect();
    (u, v)
}

pub(super) fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_rgba_parity(gpu: &[u8], cpu: &[u8], w: usize, h: usize, max_rgb_tol: i32, ctx: &str) {
    assert_eq!(gpu.len(), w * h * 4, "{ctx}: gpu RGBA length mismatch");
    assert_eq!(cpu.len(), w * h * 4, "{ctx}: cpu RGBA length mismatch");
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            let (ga, ca) = (gpu[off + 3], cpu[off + 3]);
            assert_eq!(
                ga,
                ca,
                "{ctx}: alpha/nodata flip at ({x},{y}): gpu_rgba={:?} cpu_rgba={:?}",
                &gpu[off..off + 4],
                &cpu[off..off + 4]
            );
            if ca > 0 {
                for ch in 0..3 {
                    let d = (i32::from(gpu[off + ch]) - i32::from(cpu[off + ch])).abs();
                    assert!(
                        d <= max_rgb_tol,
                        "{ctx}: channel {ch} drift {d} > {max_rgb_tol} at ({x},{y}): gpu_rgba={:?} cpu_rgba={:?}",
                        &gpu[off..off + 4],
                        &cpu[off..off + 4]
                    );
                }
            }
        }
    }
}

/// Terrarium / Terrain-RGB compared by decoded height, within one encoding step. Per-channel
/// tolerance cannot work here: a one-ulp elevation difference at a whole metre flips Terrarium's
/// blue byte between 0 and 255 while the heights stay 1/256 m apart (#2109).
fn assert_terrain_height_parity(gpu: &[u8], cpu: &[u8], alg: DemAlgorithm, ctx: &str) {
    let (decode, step): (fn(&[u8]) -> f64, f64) = match alg {
        DemAlgorithm::Terrarium { .. } => (
            |p| f64::from(p[0]) * 256.0 + f64::from(p[1]) + f64::from(p[2]) / 256.0 - 32768.0,
            1.0 / 256.0,
        ),
        _ => (
            |p| {
                (f64::from(p[0]) * 65536.0 + f64::from(p[1]) * 256.0 + f64::from(p[2])) * 0.1
                    - 10000.0
            },
            0.1,
        ),
    };
    assert_eq!(gpu.len(), cpu.len(), "{ctx}: RGBA length mismatch");
    for (i, (g, c)) in gpu.chunks_exact(4).zip(cpu.chunks_exact(4)).enumerate() {
        assert_eq!(
            g[3], c[3],
            "{ctx}: alpha/nodata flip at {i}: gpu_rgba={g:?} cpu_rgba={c:?}"
        );
        if c[3] > 0 {
            let d = (decode(g) - decode(c)).abs();
            assert!(
                d <= step + 1e-9,
                "{ctx}: height drift {d} > {step} at {i}: gpu_rgba={g:?} cpu_rgba={c:?}"
            );
        }
    }
}

fn assert_f32_parity(
    gpu: &[f32],
    cpu: &[f32],
    w: usize,
    h: usize,
    abs_tol: f32,
    rel_tol: f32,
    ctx: &str,
) {
    assert_eq!(gpu.len(), w * h, "{ctx}: gpu f32 length mismatch");
    assert_eq!(cpu.len(), w * h, "{ctx}: cpu f32 length mismatch");
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (gv, cv) = (gpu[i], cpu[i]);
            assert_eq!(
                gv.is_nan(),
                cv.is_nan(),
                "{ctx}: NaN mismatch at ({x},{y}): gpu={gv:?} cpu={cv:?}"
            );
            assert_eq!(
                gv.is_infinite(),
                cv.is_infinite(),
                "{ctx}: Inf mismatch at ({x},{y}): gpu={gv:?} cpu={cv:?}"
            );
            if gv.is_infinite() {
                assert_eq!(
                    gv.is_sign_positive(),
                    cv.is_sign_positive(),
                    "{ctx}: Inf sign mismatch at ({x},{y}): gpu={gv:?} cpu={cv:?}"
                );
            } else if gv.is_finite() {
                let err = (gv - cv).abs();
                let limit = abs_tol.max(rel_tol * cv.abs());
                assert!(
                    err <= limit,
                    "{ctx}: value drift {err} > {limit} at ({x},{y}): gpu={gv:?} cpu={cv:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Historical Regression Pins (run deterministically on every invocation)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn gpu_cpu_diff_fuzz_historical_regression_pins() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping GPU diff fuzz pins (no adapter)");
        return;
    };

    // Pin 1: colormap_name=accent + IndexedU8 (actually dispatches OutputFormat::Png -> IndexedU8
    // on an odd-width 17x19 grid, decodes PNG, and asserts exact classes + transparency!)
    {
        let w = 17u32;
        let h = 19u32;
        let mut vals = vec![0.0f32; (w * h) as usize];
        for i in 0..vals.len() {
            vals[i] = if i % 17 == 0 {
                f32::NAN
            } else {
                (i % 8) as f32
            };
        }
        let band = make_f32_band(w, h, &vals);
        let grid = [Some(&band)];
        let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &grid);
        let u: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let accent = cogzilla_kernel::parse_catalog_name("accent").expect("accent colormap");
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 7.0,
            colormap: accent,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
        };
        let lut = *style.colormap.lut().rgb_table();
        assert!(
            lut_supports_indexed_u8(&lut),
            "pin1: Accent palette has identical entries 0/1 so lut_supports_indexed_u8 must be true"
        );
        let png_bytes = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Single {
                    cache_key: None,
                    src: &src,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &lut,
                    return_mask: true,
                },
            )
            .expect("pin1: GPU must dispatch Accent IndexedU8 PNG");
        // Verify PNG color_type == 3 (indexed-color PLTE, proving IndexedU8 shader path ran!)
        assert!(
            png_bytes.len() > 26 && &png_bytes[..8] == b"\x89PNG\r\n\x1a\n",
            "pin1: valid PNG"
        );
        assert_eq!(
            png_bytes[25], 3,
            "pin1: expected indexed-color PNG (color_type=3), got {}",
            png_bytes[25]
        );
        let decoded =
            cogzilla_codec::decode_image(&png_bytes, cogzilla_codec::ImageFormatHint::Png)
                .expect("pin1: decode Accent PNG");
        assert_eq!(decoded.channels, 4, "pin1: expected RGBA decoded PNG");
        let gpu_rgba = &decoded.pixels;
        let mut cpu_rgba = vec![0u8; (w * h * 4) as usize];
        let inv = 255.0 / cogzilla_raster::safe_rescale_denom(0.0, 7.0);
        for i in 0..vals.len() {
            if vals[i].is_finite() {
                let idx = ((vals[i] * inv).clamp(0.0, 255.0) as usize).min(255);
                let [r, g, b] = lut[idx];
                cpu_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        assert_rgba_parity(
            gpu_rgba,
            &cpu_rgba,
            w as usize,
            h as usize,
            0,
            "pin1 accent IndexedU8 PNG",
        );
    }

    // Pin 2: viridis + color_formula=Gamma RGB 2.0 (dispatch + readback parity)
    {
        let w = 32u32;
        let h = 32u32;
        let vals: Vec<f32> = (0..(w * h) as usize).map(|i| (i % 256) as f32).collect();
        let band = make_f32_band(w, h, &vals);
        let grid = [Some(&band)];
        let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &grid);
        let u: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let cf = "Gamma RGB 2.0".parse::<ColorFormula>().unwrap();
        let lut =
            GpuBackend::resolve_styled_rgb_lut(ColormapName::Viridis, None, Some(&cf)).unwrap();
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 255.0,
            colormap: ColormapName::Viridis,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
        };
        let gpu_rgba = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Single {
                    cache_key: None,
                    src: &src,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &lut,
                    return_mask: true,
                },
            )
            .expect("pin2: GPU must dispatch viridis + Gamma RGB 2.0");
        let viridis = *ColormapName::Viridis.lut().rgb_table();
        let mut cpu_rgba = vec![0u8; (w * h * 4) as usize];
        for i in 0..vals.len() {
            let b = (i % 256) as u8;
            let [mapped, _, _] = cf.apply([b, b, b]);
            let [r, g, bl] = viridis[mapped as usize];
            cpu_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, bl, 255]);
        }
        assert_rgba_parity(
            &gpu_rgba,
            &cpu_rgba,
            w as usize,
            h as usize,
            1,
            "pin2 viridis+Gamma2",
        );
    }

    // Pin 3: mosaic.wgsl Median near 3.4e38 AND Mean with four 1e38f32 scenes (no Inf overflow!)
    {
        let w = 17u32;
        let h = 19u32;
        let npix = (w * h) as usize;
        let s0 = vec![3.4e38f32; npix];
        let s1 = vec![3.4e38f32; npix];
        let refs_med: [&[f32]; 2] = [&s0, &s1];
        let gpu_med = gpu
            .try_composite_mosaic(&MosaicCompositeRequest {
                width: w,
                height: h,
                input: MosaicCompositeInput::Single(&refs_med),
                method: Selection::Median,
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32)
            .expect("pin3a: GPU must dispatch mosaic Median near 3.4e38");
        for (i, &v) in gpu_med.iter().enumerate() {
            assert!(
                v.is_finite() && (v - 3.4e38).abs() <= 1e33,
                "pin3a median overflow at {i}: {v:?}"
            );
        }

        let m0 = vec![1.0e38f32; npix];
        let m1 = vec![1.0e38f32; npix];
        let m2 = vec![1.0e38f32; npix];
        let m3 = vec![1.0e38f32; npix];
        let refs_mean: [&[f32]; 4] = [&m0, &m1, &m2, &m3];
        let gpu_mean = gpu
            .try_composite_mosaic(&MosaicCompositeRequest {
                width: w,
                height: h,
                input: MosaicCompositeInput::Single(&refs_mean),
                method: Selection::Mean,
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32)
            .expect("pin3b: GPU must dispatch mosaic Mean with four 1e38 scenes");
        for (i, &v) in gpu_mean.iter().enumerate() {
            assert!(
                v.is_finite() && (v - 1.0e38).abs() <= 1e32,
                "pin3b mean overflow at {i}: {v:?} (expected finite 1e38)"
            );
        }

        // Pin 3c: Opposite-sign extreme quantile [-3e38, +3e38] at p25 must produce finite -1.5e38 (no hi-lo overflow)
        let q_lo = vec![-3.0e38f32; npix];
        let q_hi = vec![3.0e38f32; npix];
        let refs_q: [&[f32]; 2] = [&q_lo, &q_hi];
        let gpu_p25 = gpu
            .try_composite_mosaic(&MosaicCompositeRequest {
                width: w,
                height: h,
                input: MosaicCompositeInput::Single(&refs_q),
                method: Selection::Percentile(25),
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32)
            .expect("pin3c: GPU must dispatch Percentile(25) on [-3e38, +3e38]");
        for (i, &v) in gpu_p25.iter().enumerate() {
            assert!(
                v.is_finite() && (v - (-1.5e38)).abs() <= 1e33,
                "pin3c opposite-sign p25 overflow at {i}: {v:?} (expected -1.5e38)"
            );
        }
    }

    // Pin 4: rescale=[-3e38, 3e38] + degenerate a==b + inverted a>b (check RGB values, not just alpha!)
    {
        let w = 16u32;
        let h = 16u32;
        let vals_extreme: Vec<f32> = (0..256)
            .map(|i| (-2.5e38f64 + (i as f64 / 255.0) * 5.0e38f64) as f32)
            .collect();
        let vals_unit: Vec<f32> = (0..256).map(|i| (i as f32 / 255.0) * 100.0).collect();
        let u: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..h).map(|i| i as f32).collect();
        for (vals, rmin, rmax, label) in [
            (&vals_extreme, -3.0e38f32, 3.0e38f32, "extreme_3e38"),
            (&vals_unit, 42.0f32, 42.0f32, "degenerate_eq"),
            (&vals_unit, 100.0f32, 0.0f32, "inverted"),
        ] {
            let band = make_f32_band(w, h, vals);
            let grid = [Some(&band)];
            let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &grid);
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: ColormapName::Grayscale,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
            };
            let lut = *style.colormap.lut().rgb_table();
            let gpu_rgba = gpu
                .render_bbox(
                    BboxCoordSource::Separable { u: &u, v: &v },
                    &GpuBboxBands::Single {
                        cache_key: None,
                        src: &src,
                    },
                    &GpuBboxOutput::StyledLut {
                        style: &style,
                        rgb_lut: &lut,
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| panic!("pin4 ({label}): GPU must dispatch"));
            let mut cpu_rgba = vec![0u8; 256 * 4];
            for (i, &val) in vals.iter().enumerate() {
                let idx = usize::from(cogzilla_kernel::rescale_byte(val, rmin, rmax));
                let [r, g, b] = lut[idx];
                cpu_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
            }
            assert_rgba_parity(
                &gpu_rgba,
                &cpu_rgba,
                w as usize,
                h as usize,
                1,
                &format!("pin4 {label}"),
            );
        }
    }

    // Pin 5: Terrain-RGB exact 24-bit codes around positive & negative rounding boundaries:
    // +0.0499f32 -> 100000, -0.05f32 -> 99999, +0.05f32 -> 100001, -0.0499f32 -> 100000
    {
        let w = 4u32;
        let h = 1u32;
        let cases: [(f32, u32); 4] = [
            (0.0499f32, 100_000),
            (-0.05f32, 99_999),
            (0.05f32, 100_001),
            (-0.0499f32, 100_000),
        ];
        let vals: Vec<f32> = cases.iter().map(|&(e, _)| e).collect();
        let band = make_f32_band(w, h, &vals);
        let grid = [Some(&band)];
        let src = BandSource::new(w, h, w, h, 0, 0, 1, 1, &grid);
        let u: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let gpu_rgba = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Terrain {
                    cache_key: None,
                    src: &src,
                    algorithm: DemAlgorithm::TerrainRgb {
                        nodata_height: None,
                    },
                },
                &GpuBboxOutput::StyledTerrain {
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawRgba,
                    return_mask: true,
                },
            )
            .expect("pin5: GPU must dispatch TerrainRgb");
        for (i, (px, &(elev, exp_code))) in gpu_rgba.chunks_exact(4).zip(&cases).enumerate() {
            let code = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
            assert_eq!(
                code, exp_code,
                "pin5: Terrain-RGB({elev:?}) at px {i} must decode to {exp_code}, got {code} (rgba={px:?})"
            );
            assert_eq!(px[3], 255);
        }
    }

    // Pin 6: common_color.wgsl Saturation 2 clamping on RGB
    {
        let w = 16u32;
        let h = 16u32;
        let npix = (w * h) as usize;
        let mut r_v = Vec::with_capacity(npix);
        let mut g_v = Vec::with_capacity(npix);
        let mut b_v = Vec::with_capacity(npix);
        for i in 0..npix {
            r_v.push(((i * 7) % 256) as f32);
            g_v.push(((i * 13 + 40) % 256) as f32);
            b_v.push(((i * 29 + 120) % 256) as f32);
        }
        let br = make_f32_band(w, h, &r_v);
        let bg = make_f32_band(w, h, &g_v);
        let bb = make_f32_band(w, h, &b_v);
        let gr = [Some(&br)];
        let gg = [Some(&bg)];
        let gb = [Some(&bb)];
        let sr = BandSource::new(w, h, w, h, 0, 0, 1, 1, &gr);
        let sg = BandSource::new(w, h, w, h, 0, 0, 1, 1, &gg);
        let sb = BandSource::new(w, h, w, h, 0, 0, 1, 1, &gb);
        let srcs = [sr, sg, sb];
        let u: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..h).map(|i| i as f32).collect();
        let rgb_style = RgbStyle {
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
        };
        let cf = "Saturation 2".parse::<ColorFormula>().unwrap();
        let gpu_rgba = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Rgb {
                    cache_key: None,
                    srcs: &srcs,
                },
                &GpuBboxOutput::StyledRgb {
                    style: &rgb_style,
                    color_formula: Some(&cf),
                    return_mask: true,
                },
            )
            .expect("pin6: GPU must dispatch RGB + Saturation 2");
        let mut cpu_rgba = vec![0u8; npix * 4];
        for i in 0..npix {
            let [rr, gg, bb] = cf.apply([r_v[i] as u8, g_v[i] as u8, b_v[i] as u8]);
            cpu_rgba[i * 4..i * 4 + 4].copy_from_slice(&[rr, gg, bb, 255]);
        }
        assert_rgba_parity(
            &gpu_rgba,
            &cpu_rgba,
            w as usize,
            h as usize,
            3,
            "pin6 Saturation 2",
        );
    }
}

// ---------------------------------------------------------------------------
// Seeded Randomized Differential Fuzzer across all 6 GPU Shader Pipelines
// ---------------------------------------------------------------------------

#[tokio::test]
async fn gpu_cpu_diff_fuzz_all_six_pipelines() {
    let Some(gpu) = GpuBackend::try_init_always_async(64 * 1024 * 1024).await else {
        eprintln!("skipping GPU diff fuzzer (no adapter)");
        return;
    };
    let seed = fuzz_seed();
    let total_cases = fuzz_cases();
    let per_pipe = (total_cases / 6).max(1);
    let mut rng = Rng::new(seed);
    let odd_dims: &[(usize, usize)] = &[(17, 19), (31, 29), (63, 65), (32, 32)];
    let resamples: &[ResampleMode] = &[
        ResampleMode::Nearest,
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ];
    let accent_cm = cogzilla_kernel::parse_catalog_name("accent").expect("accent");
    let tab10_cm = cogzilla_kernel::parse_catalog_name("tab10").expect("tab10");
    let colormaps: &[ColormapName] = &[
        ColormapName::Viridis,
        ColormapName::Grayscale,
        ColormapName::Plasma,
        ColormapName::Turbo,
        ColormapName::Terrain,
        accent_cm,
        tab10_cm,
    ];

    // 1. Single-band colormap pipeline (U8, U16, F32, nodata holes, odd dims, return_mask)
    for case in 0..per_pipe {
        let (dw, dh) = *rng.pick(odd_dims);
        let (sw, sh) = (32u32, 32u32);
        let resample = *rng.pick(resamples);
        let colormap = *rng.pick(colormaps);
        let return_mask = rng.bool();
        let dtype_pick = rng.usize(3);
        let (u, v) = sep_coords(sw, sh, dw, dh, rng.f32_range(0.0, 0.45));
        let (band, rmin, rmax) = match dtype_pick {
            0 => {
                let nd = if rng.bool() { Some(0u8) } else { None };
                let data: Vec<u8> = (0..(sw * sh) as usize)
                    .map(|i| {
                        if nd.is_some() && i % 23 == 0 {
                            0
                        } else {
                            (10 + (i * 11) % 240) as u8
                        }
                    })
                    .collect();
                (make_u8_band(sw, sh, data, nd), 0.0f32, 255.0f32)
            }
            1 => {
                let nd = if rng.bool() { Some(0u16) } else { None };
                let data: Vec<u16> = (0..(sw * sh) as usize)
                    .map(|i| {
                        if nd.is_some() && i % 29 == 0 {
                            0
                        } else {
                            (100 + (i * 97) % 4000) as u16
                        }
                    })
                    .collect();
                (make_u16_band(sw, sh, data, nd), 0.0f32, 4200.0f32)
            }
            _ => {
                let data: Vec<f32> = (0..(sw * sh) as usize)
                    .map(|i| {
                        if i % 31 == 0 {
                            f32::NAN
                        } else {
                            let x = (i % sw as usize) as f32;
                            let y = (i / sw as usize) as f32;
                            50.0 + 3.0 * x + 2.0 * y + 20.0 * (x * 0.2).sin()
                        }
                    })
                    .collect();
                (make_f32_band(sw, sh, &data), 20.0f32, 220.0f32)
            }
        };
        let grid = [Some(&band)];
        let src = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &grid);
        let style = SingleBandStyle {
            rescale_min: rmin,
            rescale_max: rmax,
            colormap,
            resample,
            format: OutputFormat::RawRgba,
        };
        let lut = *colormap.lut().rgb_table();
        let ctx = format!(
            "seed={seed} pipe=colormap case={case} dim={dw}x{dh} rs={resample:?} cm={colormap:?} rm={return_mask}"
        );
        let gpu_rgba = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Single {
                    cache_key: None,
                    src: &src,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &lut,
                    return_mask,
                },
            )
            .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
        let inv = 255.0 / cogzilla_raster::safe_rescale_denom(rmin, rmax);
        let sx = if dw > 1 {
            (u[dw - 1] - u[0]).abs() / (dw - 1) as f32
        } else {
            1.0
        };
        let sy = if dh > 1 {
            (v[dh - 1] - v[0]).abs() / (dh - 1) as f32
        } else {
            1.0
        };
        let is_qual = colormap == accent_cm || colormap == tab10_cm;
        for py in 0..dh {
            for px in 0..dw {
                let off = (py * dw + px) * 4;
                let s =
                    cogzilla_kernel::sample_general_scaled(&src, u[px], v[py], sx, sy, resample);
                let gpx = &gpu_rgba[off..off + 4];
                if s.is_finite() {
                    assert_eq!(
                        gpx[3], 255,
                        "{ctx}: valid pixel became transparent at ({px},{py})"
                    );
                    let cpu_idx = (((s - rmin) * inv).clamp(0.0, 255.0) as usize).min(255);
                    let max_bin_delta = if resample == ResampleMode::Nearest {
                        0usize
                    } else {
                        1usize
                    };
                    if !is_qual || resample == ResampleMode::Nearest {
                        let lo = cpu_idx.saturating_sub(max_bin_delta);
                        let hi = (cpu_idx + max_bin_delta).min(255);
                        let matched = (lo..=hi).any(|b| {
                            let [r, g, bl] = lut[b];
                            (i32::from(gpx[0]) - i32::from(r)).abs() <= 1
                                && (i32::from(gpx[1]) - i32::from(g)).abs() <= 1
                                && (i32::from(gpx[2]) - i32::from(bl)).abs() <= 1
                        });
                        assert!(
                            matched,
                            "{ctx}: pixel ({px},{py}) gpu_rgb={:?} not within {max_bin_delta} LUT bin(s) of cpu_idx={cpu_idx} ({:?})",
                            &gpx[..3],
                            lut[cpu_idx]
                        );
                    }
                } else {
                    assert_eq!(
                        gpx[3], 0,
                        "{ctx}: nodata pixel became opaque at ({px},{py})"
                    );
                }
            }
        }
    }

    // 2. Multi-band RGB + color_formula pipeline
    let formulas = [
        None,
        Some("Gamma RGB 1.8"),
        Some("Sigmoidal RGB 5 0.5"),
        Some("Saturation 1.6"),
        Some("Gamma RGB 2.0, Saturation 1.4"),
    ];
    for case in 0..per_pipe {
        let (dw, dh) = *rng.pick(odd_dims);
        let (sw, sh) = (32u32, 32u32);
        let resample = *rng.pick(&[
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
        ]);
        let formula_s = *rng.pick(&formulas);
        let cf = formula_s.map(|s| s.parse::<ColorFormula>().unwrap());
        let return_mask = rng.bool();
        let (u, v) = sep_coords(sw, sh, dw, dh, rng.f32_range(0.0, 0.3));
        let mut bands = Vec::with_capacity(3);
        for ch in 0..3 {
            let data: Vec<f32> = (0..(sw * sh) as usize)
                .map(|i| {
                    if i % 41 == 0 {
                        f32::NAN
                    } else {
                        ((i * (7 + ch * 5) + ch * 37) % 250 + 3) as f32
                    }
                })
                .collect();
            bands.push(make_f32_band(sw, sh, &data));
        }
        let g0 = [Some(&bands[0])];
        let g1 = [Some(&bands[1])];
        let g2 = [Some(&bands[2])];
        let s0 = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &g0);
        let s1 = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &g1);
        let s2 = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &g2);
        let srcs = [s0, s1, s2];
        let rgb_style = RgbStyle {
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            resample,
            format: OutputFormat::RawRgba,
        };
        let ctx = format!(
            "seed={seed} pipe=rgb case={case} dim={dw}x{dh} rs={resample:?} cf={formula_s:?} rm={return_mask}"
        );
        let gpu_rgba = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Rgb {
                    cache_key: None,
                    srcs: &srcs,
                },
                &GpuBboxOutput::StyledRgb {
                    style: &rgb_style,
                    color_formula: cf.as_ref(),
                    return_mask,
                },
            )
            .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
        let sx = if dw > 1 {
            (u[dw - 1] - u[0]).abs() / (dw - 1) as f32
        } else {
            1.0
        };
        let sy = if dh > 1 {
            (v[dh - 1] - v[0]).abs() / (dh - 1) as f32
        } else {
            1.0
        };
        let mut cpu_rgba = vec![0u8; dw * dh * 4];
        for py in 0..dh {
            for px in 0..dw {
                let off = (py * dw + px) * 4;
                let r = cogzilla_kernel::sample_general_scaled(
                    &srcs[0], u[px], v[py], sx, sy, resample,
                );
                let g = cogzilla_kernel::sample_general_scaled(
                    &srcs[1], u[px], v[py], sx, sy, resample,
                );
                let b = cogzilla_kernel::sample_general_scaled(
                    &srcs[2], u[px], v[py], sx, sy, resample,
                );
                if r.is_finite() && g.is_finite() && b.is_finite() {
                    let (mut rb, mut gb, mut bb) = (
                        r.clamp(0.0, 255.0) as u8,
                        g.clamp(0.0, 255.0) as u8,
                        b.clamp(0.0, 255.0) as u8,
                    );
                    if let Some(ref f) = cf {
                        [rb, gb, bb] = f.apply([rb, gb, bb]);
                    }
                    cpu_rgba[off..off + 4].copy_from_slice(&[rb, gb, bb, 255]);
                }
            }
        }
        assert_rgba_parity(&gpu_rgba, &cpu_rgba, dw, dh, 4, &ctx);
    }

    // 3. Expression VM pipeline (expr.wgsl)
    let exprs = [
        "(b2 - b1) / (b2 + b1)",
        "sqrt(b1 * b1 + b2 * b2)",
        "where(b1 > 50, b2 * 2.0 - b1, b1 + 10.0)",
        "sin(b1 * 0.02) + cos(b2 * 0.03)",
        "max(b1, b2) - min(b1, b2)",
    ];
    for case in 0..per_pipe {
        let (dw, dh) = *rng.pick(odd_dims);
        let (sw, sh) = (32u32, 32u32);
        let expr_s = *rng.pick(&exprs);
        let prog = ExprProgram::compile(expr_s).unwrap();
        let resample = *rng.pick(&[
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
        ]);
        let (u, v) = sep_coords(sw, sh, dw, dh, rng.f32_range(0.0, 0.4));
        let d1: Vec<f32> = (0..(sw * sh) as usize)
            .map(|i| {
                if i % 37 == 0 {
                    f32::NAN
                } else {
                    15.0 + (i % 100) as f32
                }
            })
            .collect();
        let d2: Vec<f32> = (0..(sw * sh) as usize)
            .map(|i| {
                if i % 43 == 0 {
                    f32::NAN
                } else {
                    25.0 + ((i * 3) % 120) as f32
                }
            })
            .collect();
        let b1 = make_f32_band(sw, sh, &d1);
        let b2 = make_f32_band(sw, sh, &d2);
        let g1 = [Some(&b1)];
        let g2 = [Some(&b2)];
        let s1 = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &g1);
        let s2 = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &g2);
        let srcs = [s1, s2];
        let ctx = format!(
            "seed={seed} pipe=expr case={case} dim={dw}x{dh} rs={resample:?} expr={expr_s:?}"
        );
        let gpu_raw = gpu
            .render_bbox(
                BboxCoordSource::Separable { u: &u, v: &v },
                &GpuBboxBands::Expr {
                    cache_key: None,
                    srcs: &srcs,
                    prog: &prog,
                },
                &GpuBboxOutput::F32 { resample },
            )
            .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
        let gpu_vals = decode_f32_le(&gpu_raw);
        let sx = if dw > 1 {
            (u[dw - 1] - u[0]).abs() / (dw - 1) as f32
        } else {
            1.0
        };
        let sy = if dh > 1 {
            (v[dh - 1] - v[0]).abs() / (dh - 1) as f32
        } else {
            1.0
        };
        let mut cpu_vals = vec![f32::NAN; dw * dh];
        for py in 0..dh {
            for px in 0..dw {
                let c1 = cogzilla_kernel::sample_general_scaled(
                    &srcs[0], u[px], v[py], sx, sy, resample,
                );
                let c2 = cogzilla_kernel::sample_general_scaled(
                    &srcs[1], u[px], v[py], sx, sy, resample,
                );
                cpu_vals[py * dw + px] = prog.eval(&[c1, c2]);
            }
        }
        assert_f32_parity(&gpu_vals, &cpu_vals, dw, dh, 1e-4, 1e-4, &ctx);
    }

    // 4. DEM / Terrain pipeline (terrain.wgsl)
    const DEM_N: usize = 32;
    let dem_algs: &[DemAlgorithm] = &[
        DemAlgorithm::Slope { z_factor: 1.0 },
        DemAlgorithm::Aspect,
        DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        DemAlgorithm::Tpi {
            radius: 4,
            radius_m: None,
            normalize: false,
        },
        DemAlgorithm::Tri { normalize: false },
        DemAlgorithm::Roughness { normalize: false },
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        DemAlgorithm::TerrainRgb {
            nodata_height: None,
        },
    ];
    for case in 0..per_pipe {
        let (sw, sh) = (34u32, 34u32);
        let alg = *rng.pick(dem_algs);
        let (u_vec, v_vec) = sep_coords(sw, sh, DEM_N, DEM_N, rng.f32_range(0.0, 0.25));
        let u_arr: Box<[f32; DEM_N]> = u_vec.clone().into_boxed_slice().try_into().unwrap();
        let v_arr: Box<[f32; DEM_N]> = v_vec.clone().into_boxed_slice().try_into().unwrap();
        let plan = CoordPlan::<DEM_N>::Separable1D {
            origin: Default::default(),
            u: u_arr,
            v: v_arr,
            src_min_col: 0,
            src_max_col: (sw - 1) as i32,
            src_min_row: 0,
            src_max_row: (sh - 1) as i32,
            all_in_bounds: true,
        };
        let elev: Vec<f32> = (0..(sw * sh) as usize)
            .map(|i| {
                let x = (i % sw as usize) as f32;
                let y = (i / sw as usize) as f32;
                800.0 + 30.0 * (x * 0.17).sin() * (y * 0.13).cos() + 1.5 * x - 0.9 * y
            })
            .collect();
        let band = make_f32_band(sw, sh, &elev);
        let grid = [Some(&band)];
        let src = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &grid);
        let dem_params = DemTileParams {
            algorithm: alg,
            pixel_size_x_m: 30.0,
            pixel_size_y_m: 30.0,
        };
        let ctx = format!("seed={seed} pipe=terrain case={case} alg={alg:?}");
        if matches!(
            alg,
            DemAlgorithm::Terrarium { .. } | DemAlgorithm::TerrainRgb { .. }
        ) {
            let gpu_rgba = gpu
                .render_bbox(
                    BboxCoordSource::Separable {
                        u: &u_vec,
                        v: &v_vec,
                    },
                    &GpuBboxBands::Terrain {
                        cache_key: None,
                        src: &src,
                        algorithm: alg,
                    },
                    &GpuBboxOutput::StyledTerrain {
                        resample: ResampleMode::Bilinear,
                        format: OutputFormat::RawRgba,
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
            let cpu_rgba = render_terrain_tile::<DEM_N>(
                &plan,
                &src,
                alg,
                ResampleMode::Bilinear,
                OutputFormat::RawRgba,
            );
            assert_terrain_height_parity(&gpu_rgba, &cpu_rgba, alg, &ctx);
        } else if matches!(alg, DemAlgorithm::Hillshade { .. }) {
            let style = SingleBandStyle {
                rescale_min: 0.0,
                rescale_max: 255.0,
                colormap: ColormapName::Grayscale,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawRgba,
            };
            let gpu_rgba = gpu
                .render_bbox(
                    BboxCoordSource::Separable {
                        u: &u_vec,
                        v: &v_vec,
                    },
                    &dem_bands(None, &src, dem_params),
                    &GpuBboxOutput::StyledLut {
                        style: &style,
                        rgb_lut: style.colormap.lut().rgb_table(),
                        return_mask: true,
                    },
                )
                .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
            let cpu_rgba = render_dem_algorithm::<DEM_N>(&plan, &src, alg, 30.0, &style);
            assert_rgba_parity(&gpu_rgba, &cpu_rgba, DEM_N, DEM_N, 2, &ctx);
        } else {
            let style = SingleBandStyle {
                rescale_min: 0.0,
                rescale_max: 90.0,
                colormap: ColormapName::Grayscale,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawF32,
            };
            let gpu_raw = gpu
                .render_bbox(
                    BboxCoordSource::Separable {
                        u: &u_vec,
                        v: &v_vec,
                    },
                    &dem_bands(None, &src, dem_params),
                    &GpuBboxOutput::F32 {
                        resample: ResampleMode::Bilinear,
                    },
                )
                .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
            let cpu_raw = render_dem_algorithm::<DEM_N>(&plan, &src, alg, 30.0, &style);
            let gv = decode_f32_le(&gpu_raw);
            let cv = decode_f32_le(&cpu_raw);
            let tol = match alg {
                DemAlgorithm::Slope { .. } => 0.05,
                DemAlgorithm::Aspect => 0.1,
                _ => 2e-3,
            };
            if matches!(alg, DemAlgorithm::Aspect) {
                for i in 0..DEM_N * DEM_N {
                    assert_eq!(
                        gv[i].is_finite(),
                        cv[i].is_finite(),
                        "{ctx}: aspect finiteness at {i}"
                    );
                    if gv[i].is_finite() {
                        let raw_d = (gv[i] - cv[i]).abs();
                        let circ = raw_d.min(360.0 - raw_d);
                        assert!(
                            circ <= tol,
                            "{ctx}: aspect circular drift {circ} > {tol} at {i} (gpu={} cpu={})",
                            gv[i],
                            cv[i]
                        );
                    }
                }
            } else {
                assert_f32_parity(&gv, &cv, DEM_N, DEM_N, tol, 1e-4, &ctx);
            }
        }
    }

    // 5. SAR Speckle pipeline (speckle.wgsl — Lee & GammaMap, linear & dB)
    let speckle_algs = [
        SpeckleAlgorithm::Lee {
            window: 5,
            looks: 4.4,
            to_db: false,
        },
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 4.4,
            to_db: true,
        },
        SpeckleAlgorithm::GammaMap {
            window: 5,
            looks: 4.4,
            to_db: false,
        },
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 4.4,
            to_db: true,
        },
    ];
    for case in 0..per_pipe {
        let (sw, sh) = (34u32, 34u32);
        let alg = *rng.pick(&speckle_algs);
        let (u_vec, v_vec) = sep_coords(sw, sh, DEM_N, DEM_N, rng.f32_range(0.0, 0.2));
        let u_arr: Box<[f32; DEM_N]> = u_vec.clone().into_boxed_slice().try_into().unwrap();
        let v_arr: Box<[f32; DEM_N]> = v_vec.clone().into_boxed_slice().try_into().unwrap();
        let plan = CoordPlan::<DEM_N>::Separable1D {
            origin: Default::default(),
            u: u_arr,
            v: v_arr,
            src_min_col: 0,
            src_max_col: (sw - 1) as i32,
            src_min_row: 0,
            src_max_row: (sh - 1) as i32,
            all_in_bounds: true,
        };
        let sar: Vec<f32> = (0..(sw * sh) as usize)
            .map(|i| {
                let x = i % sw as usize;
                let y = i / sw as usize;
                let noise = (((x * 73_856_093) ^ (y * 19_349_663)) & 1023) as f32 / 1023.0;
                0.05 + 0.04 * noise + if x > 24 { 0.25 } else { 0.0 }
            })
            .collect();
        let band = make_f32_band(sw, sh, &sar);
        let grid = [Some(&band)];
        let src = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &grid);
        let ctx = format!("seed={seed} pipe=speckle case={case} alg={alg:?}");
        let gpu_raw = gpu
            .render_bbox(
                BboxCoordSource::Separable {
                    u: &u_vec,
                    v: &v_vec,
                },
                &GpuBboxBands::Speckle {
                    cache_key: None,
                    srcs: &[src],
                    algorithm: alg,
                    post: None,
                },
                &GpuBboxOutput::F32 {
                    resample: ResampleMode::Nearest,
                },
            )
            .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
        let src_cpu = BandSource::new(sw, sh, sw, sh, 0, 0, 1, 1, &grid);
        let style = SingleBandStyle {
            rescale_min: 0.0,
            rescale_max: 1.0,
            colormap: ColormapName::Grayscale,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let cpu_raw =
            render_speckle_tile::<DEM_N>(&plan, &[&src_cpu], alg, None, &style, None).unwrap();
        let gv = decode_f32_le(&gpu_raw);
        let cv = decode_f32_le(&cpu_raw);
        let (abs_tol, rel_tol) = match alg {
            SpeckleAlgorithm::Lee { to_db: true, .. }
            | SpeckleAlgorithm::GammaMap { to_db: true, .. } => (0.015, 1.5e-3),
            _ => (1e-4, 1e-4),
        };
        assert_f32_parity(&gv, &cv, DEM_N, DEM_N, abs_tol, rel_tol, &ctx);
    }

    // 6. Mosaic pipeline (mosaic.wgsl — all 10 GPU GpuPixelSelection modes, 2..=8 scenes)
    let mosaic_modes: &[(GpuPixelSelection, Selection)] = &[
        (GpuPixelSelection::First, Selection::First),
        (GpuPixelSelection::Highest, Selection::Highest),
        (GpuPixelSelection::Lowest, Selection::Lowest),
        (GpuPixelSelection::Mean, Selection::Mean),
        (GpuPixelSelection::Median, Selection::Median),
        (GpuPixelSelection::Stdev, Selection::Stdev),
        (GpuPixelSelection::Count, Selection::Count),
        (GpuPixelSelection::Percentile(25), Selection::Percentile(25)),
        (GpuPixelSelection::Iqr, Selection::Iqr),
        (GpuPixelSelection::Medoid, Selection::Medoid),
    ];
    // Guarantee deterministic coverage of all 10 GPU mosaic selectors first, then randomized draws!
    let total_mosaic = per_pipe.max(mosaic_modes.len());
    for case in 0..total_mosaic {
        let (dw, dh) = *rng.pick(odd_dims);
        let npix = dw * dh;
        let n_scenes = 2 + rng.usize(7); // 2..=8 scenes
        let &(gpu_sel, cpu_sel) = if case < mosaic_modes.len() {
            &mosaic_modes[case]
        } else {
            rng.pick(mosaic_modes)
        };
        let mut scenes: Vec<Vec<f32>> = Vec::with_capacity(n_scenes);
        for _ in 0..n_scenes {
            let mut s = Vec::with_capacity(npix);
            for _ in 0..npix {
                if rng.usize(6) == 0 {
                    s.push(f32::NAN);
                } else {
                    s.push(rng.f32_range(-500.0, 500.0));
                }
            }
            scenes.push(s);
        }
        let refs: Vec<&[f32]> = scenes.iter().map(Vec::as_slice).collect();
        let ctx = format!(
            "seed={seed} pipe=mosaic case={case} dim={dw}x{dh} scenes={n_scenes} sel={gpu_sel:?}"
        );
        let gpu_vals = gpu
            .try_composite_mosaic(&MosaicCompositeRequest {
                width: dw as u32,
                height: dh as u32,
                input: MosaicCompositeInput::Single(&refs),
                method: cpu_sel,
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32)
            .unwrap_or_else(|| panic!("{ctx}: GPU failed to dispatch"));
        let mut fold = Fold::<f32>::try_new(cpu_sel, 1, npix, None).expect("valid fold");
        for s in &scenes {
            let bytes: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
            fold.add_le_bytes(&bytes, false);
        }
        let cpu_vals = fold.finish().expect("fold finish").values;
        let tol = match gpu_sel {
            GpuPixelSelection::First
            | GpuPixelSelection::Highest
            | GpuPixelSelection::Lowest
            | GpuPixelSelection::Count => 0.0,
            _ => 1e-3,
        };
        assert_f32_parity(&gpu_vals, &cpu_vals, dw, dh, tol, 1e-4, &ctx);
    }
}
