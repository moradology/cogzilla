use super::*;
use crate::render::{
    render_dem_algorithm, render_rgb_bands, render_single_band, render_speckle_tile,
    render_terrain_tile,
};
use crate::{BandSource, ColormapName, CoordPlan, OutputFormat, ResampleMode};
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

const N: usize = 24;
const CHUNKS: [usize; 4] = [1, 3, 7, 16];

fn plane(b: usize) -> Vec<f32> {
    (0..N * N)
        .map(|i| {
            if (i + b).is_multiple_of(103) {
                f32::NAN
            } else {
                ((i * 17 + b * 41 + i / N * 13) % 241) as f32 + 0.125
            }
        })
        .collect()
}
fn decoded(values: &[f32], width: usize) -> DecodedBand {
    let mut data = AlignedF32Slab::filled(values.len(), 0.0);
    data.as_mut_slice().copy_from_slice(values);
    DecodedBand {
        width: width as u32,
        height: (values.len() / width) as u32,
        data: BandData::F32(data),
        stats: BlockStats {
            all_nodata: values.iter().all(|v| v.is_nan()),
            no_nodata: values.iter().all(|v| !v.is_nan()),
            min: values.iter().copied().fold(f32::INFINITY, f32::min),
            max: values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        },
    }
}
fn source<'a>(block: &'a [Option<&'a DecodedBand>; 1]) -> BandSource<'a> {
    let b = block[0].unwrap();
    BandSource::new(b.width, b.height, b.width, b.height, 0, 0, 1, 1, block)
}
fn grid(offset: usize) -> CoordPlan<N> {
    let coords = Box::new(std::array::from_fn(|i| (i + offset) as f32));
    CoordPlan::Separable1D {
        u: coords.clone(),
        v: coords,
        src_min_col: offset as i32,
        src_min_row: offset as i32,
        src_max_col: (offset + N - 1) as i32,
        src_max_row: (offset + N - 1) as i32,
        all_in_bounds: true,
    }
}
fn style() -> SingleBandStyle {
    SingleBandStyle::default()
        .rescale(3.5, 211.25)
        .colormap(ColormapName::Viridis)
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawRgba)
}
fn compare(
    mode: ScanlineMode<'_>,
    bands: &[&[f32]],
    mask: Option<&[f32]>,
    radius: usize,
    expected: &[u8],
) {
    for chunk in CHUNKS {
        let mut kernel = ScanlineKernel::new(N, N, mode).unwrap();
        let mut actual = Vec::new();
        for y in (0..N).step_by(chunk) {
            let end = (y + chunk).min(N);
            let range = y * N..end * N;
            let parts: Vec<_> = bands.iter().map(|p| &p[range.clone()]).collect();
            let batch = kernel
                .push(end - y, &parts, mask.map(|m| &m[range]))
                .unwrap();
            assert_eq!(batch.start_row, actual.len() / (4 * N));
            assert_eq!(batch.rows + batch.start_row, end.saturating_sub(radius));
            actual.extend(batch.rgba);
        }
        let tail = kernel.finish().unwrap();
        assert_eq!(tail.rows, radius.min(N));
        actual.extend(tail.rgba);
        assert_eq!(kernel.finish().unwrap().rows, 0);
        assert_eq!(actual, expected);
    }
}

#[test]
fn masked_colormap_matches_render_single_band() {
    let data = plane(0);
    let mask: Vec<_> = (0..N * N)
        .map(|i| if i % 17 == 0 { 0.0 } else { 255.0 })
        .collect();
    let masked: Vec<_> = data
        .iter()
        .zip(&mask)
        .map(|(&v, &m)| if m == 0.0 { f32::NAN } else { v })
        .collect();
    let block = decoded(&masked, N);
    let expected = render_single_band(&grid(0), &source(&[Some(&block)]), &style());
    compare(
        ScanlineMode::SingleBand(style()),
        &[&data],
        Some(&mask),
        0,
        &expected,
    );
}

#[test]
fn rgb_and_rgba_match_rescale_and_formula() {
    let bands = [plane(0), plane(1), plane(2)];
    let blocks = bands.each_ref().map(|v| decoded(v, N));
    let refs = blocks.each_ref().map(|b| [Some(b)]);
    let style = RgbStyle::default()
        .rescale_channels([3.0, 17.0, 192.0], [190.0, 228.0, 0.0])
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawRgba);
    let mut expected = render_rgb_bands(&grid(0), &refs.each_ref().map(source), &style).to_vec();
    compare(
        ScanlineMode::Rgb {
            style,
            nodata_fill: [0.0; 3],
            alpha: false,
            color_formula: None,
        },
        &bands.each_ref().map(Vec::as_slice),
        None,
        0,
        &expected,
    );
    let alpha: Vec<_> = (0..N * N).map(|i| (i % 256) as f32 + 0.5).collect();
    let formula = ColorFormula::parse("Gamma RGB 1.8").unwrap();
    for (px, &a) in expected.chunks_exact_mut(4).zip(&alpha) {
        px[3] = a.round() as u8;
        if px[3] == 0 {
            px.fill(0);
        }
    }
    formula.apply_buffer_in_place(&mut expected, 4);
    compare(
        ScanlineMode::Rgb {
            style,
            nodata_fill: [0.0; 3],
            alpha: true,
            color_formula: Some(&formula),
        },
        &[&bands[0], &bands[1], &bands[2], &alpha],
        None,
        0,
        &expected,
    );
}

#[cfg(feature = "expr-vm")]
#[test]
fn zipped_ndvi_matches_whole_expression_with_five_row_lead() {
    let data = [plane(8), plane(4)];
    let blocks = data.each_ref().map(|p| decoded(p, N));
    let refs = blocks.each_ref().map(|b| [Some(b)]);
    let program = crate::ExprProgram::compile("(b8-b4)/(b8+b4)").unwrap();
    let style = style().rescale(-1.0, 1.0);
    let expected = crate::render_expr_vm(
        &grid(0),
        &refs.each_ref().map(source),
        &program,
        &style,
        (N as u32, N as u32),
    );
    for chunk in CHUNKS {
        let mut zipper = RowZipper::new(N, N, &[VerticalSampling::Native; 2], chunk + 5).unwrap();
        let mut kernel = ScanlineKernel::new(
            N,
            N,
            ScanlineMode::Expression {
                program: &program,
                style,
            },
        )
        .unwrap();
        let mut actual = Vec::new();
        assert_eq!(zipper.push(0, &data[0][..5 * N]).unwrap().rows, 0);
        let mut a = 5;
        for y in (0..N).step_by(chunk) {
            let b = (y + chunk).min(N);
            let end = (b + 5).min(N);
            for (stream, range) in [(0, a..end), (1, y..b)] {
                let batch = zipper
                    .push(stream, &data[stream][range.start * N..range.end * N])
                    .unwrap();
                assert_eq!(batch.start_row, actual.len() / (4 * N));
                let planes: Vec<_> = batch.bands.iter().map(Vec::as_slice).collect();
                actual.extend(kernel.push(batch.rows, &planes, None).unwrap().rgba);
            }
            a = end;
        }
        zipper.finish().unwrap();
        assert_eq!(kernel.finish().unwrap().rows, 0);
        assert_eq!(&actual[..], &expected[..]);
    }
}

#[test]
fn half_height_data_and_native_mask() {
    let half: Vec<_> = (0..N * N / 2).map(|i| (i / N * 8 + i % N) as f32).collect();
    let mask: Vec<_> = (0..N * N)
        .map(|i| if i % 13 == 0 { 0.0 } else { 255.0 })
        .collect();
    for sampling in [VerticalSampling::Nearest2x, VerticalSampling::Bilinear2x] {
        let full: Vec<_> = (0..N * N)
            .map(|i| {
                let y = i / N;
                if mask[i] == 0.0 {
                    return f32::NAN;
                }
                let src_y = match sampling {
                    VerticalSampling::Nearest2x => (y / 2) as f32,
                    _ => ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (N / 2 - 1) as f32),
                };
                src_y * 8.0 + (i % N) as f32
            })
            .collect();
        let block = decoded(&full, N);
        let expected = render_single_band(&grid(0), &source(&[Some(&block)]), &style());
        for chunk in CHUNKS {
            let mut zipper =
                RowZipper::new(N, N, &[sampling, VerticalSampling::Native], N).unwrap();
            let mut kernel = ScanlineKernel::new(N, N, ScanlineMode::SingleBand(style())).unwrap();
            let mut actual = Vec::new();
            for y in (0..N).step_by(chunk) {
                let end = (y + chunk).min(N);
                for (stream, part) in [
                    (1, &mask[y * N..end * N]),
                    (0, &half[y.div_ceil(2) * N..end.div_ceil(2) * N]),
                ] {
                    let batch = zipper.push(stream, part).unwrap();
                    actual.extend(
                        kernel
                            .push(batch.rows, &[&batch.bands[0]], Some(&batch.bands[1]))
                            .unwrap()
                            .rgba,
                    );
                }
            }
            zipper.finish().unwrap();
            assert_eq!(kernel.finish().unwrap().rows, 0);
            assert_eq!(actual.as_slice(), expected.as_ref());
        }
    }
}

#[test]
fn dem_with_clamped_tile_border_matches_whole_tile() {
    let data = plane(0);
    // Model an isolated tile with a replicated one-pixel border so the
    // whole-tile renderer samples precisely the same exterior elevations.
    let side = N + 2;
    let padded: Vec<_> = (0..side * side)
        .map(|i| data[((i / side).clamp(1, N) - 1) * N + (i % side).clamp(1, N) - 1])
        .collect();
    let block = decoded(&padded, side);
    let refs = [Some(&block)];
    let src = source(&refs);
    let style = style();
    for algorithm in [
        DemAlgorithm::Hillshade {
            azimuth_deg: 301.0,
            altitude_deg: 47.0,
            z_factor: 1.4,
        },
        DemAlgorithm::Slope { z_factor: 1.0 },
        DemAlgorithm::Terrarium {
            nodata_height: Some(-20.0),
        },
        DemAlgorithm::TerrainRgb {
            nodata_height: None,
        },
        DemAlgorithm::Aspect,
        DemAlgorithm::Roughness { normalize: true },
        DemAlgorithm::Tri { normalize: false },
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: true,
        },
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.7,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 8,
            penumbra_deg: 0.0,
        },
    ] {
        let expected = if algorithm.is_pointwise_terrain() {
            render_terrain_tile(&grid(1), &src, algorithm, style.resample, style.format)
        } else {
            render_dem_algorithm(&grid(1), &src, algorithm, 10.0, &style)
        };
        compare(
            ScanlineMode::DemRingBuffer {
                algorithm,
                dx_m: 10.0,
                dy_m: 10.0,
                style,
            },
            &[&data],
            None,
            1,
            &expected,
        );
    }
}

#[test]
fn lee_and_gamma_match_whole_tile() {
    let data = plane(1);
    let block = decoded(&data, N);
    for alg in [
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::GammaMap {
            window: 5,
            looks: 2.0,
            to_db: true,
        },
    ] {
        let expected = render_speckle_tile(
            &grid(0),
            &[&source(&[Some(&block)])],
            alg,
            None,
            &style(),
            None,
        );
        compare(
            ScanlineMode::FocalRingBuffer {
                algorithm: alg,
                style: style(),
            },
            &[&data],
            None,
            alg.halo_pixels(),
            &expected,
        );
    }
}

#[test]
fn skew_and_bad_batches_are_retryable() {
    let mut z = RowZipper::new(1, 4, &[VerticalSampling::Native; 2], 2).unwrap();
    assert_eq!(z.push(0, &[1.; 3]).unwrap_err(), ScanlineError::Skew);
    assert_eq!(z.push(0, &[1., 2.]).unwrap().rows, 0);
    assert_eq!(z.finish(), Err(ScanlineError::Incomplete));
    let b = z.push(1, &[3., 4., 5., 6.]).unwrap();
    assert_eq!(b.bands, [vec![1., 2.], vec![3., 4.]]);
    assert_eq!(
        z.push(0, &[7., 8.]).unwrap().bands,
        [vec![7., 8.], vec![5., 6.]]
    );
    z.finish().unwrap();

    let mut k = ScanlineKernel::new(
        1,
        1,
        ScanlineMode::DemRingBuffer {
            algorithm: DemAlgorithm::Slope { z_factor: 1. },
            dx_m: 1.,
            dy_m: 1.,
            style: style(),
        },
    )
    .unwrap();
    assert_eq!(k.finish().unwrap_err(), ScanlineError::Incomplete);
    assert_eq!(k.push(1, &[&[]], None).unwrap_err(), ScanlineError::Layout);
    assert_eq!(k.push(1, &[&[2.]], None).unwrap().rows, 0);
    assert_eq!(k.finish().unwrap().rows, 1);
}

#[test]
fn speckle_matches_independent_f64_filter_with_short_tiles_and_outliers() {
    use crate::render::{speckle_filter_plane_f64_cropped, speckle_filter_unpadded};
    let width = 13;
    for height in [1, 2, 8, 31] {
        let data: Vec<f32> = (0..width * height)
            .map(|i| match i % 89 {
                0 => f32::NAN,
                1 => 1e12,
                2..7 => -0.25,
                _ => (i * i % 137) as f32 / 13.0,
            })
            .collect();
        let wide: Vec<_> = data.iter().copied().map(f64::from).collect();
        for algorithm in [
            SpeckleAlgorithm::Lee {
                window: 15,
                looks: 4.0,
                to_db: false,
            },
            SpeckleAlgorithm::GammaMap {
                window: 7,
                looks: 2.5,
                to_db: false,
            },
        ] {
            let reference = speckle_filter_plane_f64_cropped(&wide, width, height, 0, algorithm);
            let result = speckle_filter_unpadded(&data, width, height, algorithm);
            for (&a, &b) in result.iter().zip(&reference) {
                assert!(
                    a.is_nan() && b.is_nan() || (f64::from(a) - b).abs() <= 1e-5 * b.abs().max(1.0),
                    "got {a}, expected {b}"
                );
            }
            let style = style();
            let mut expected = Vec::new();
            let reference: Vec<_> = reference.into_iter().map(|v| v as f32).collect();
            append_scalar(&reference, style, &mut expected);
            for chunk in CHUNKS {
                let mut kernel = ScanlineKernel::new(
                    width,
                    height,
                    ScanlineMode::FocalRingBuffer { algorithm, style },
                )
                .unwrap();
                let mut rgba = Vec::new();
                for part in data.chunks(width * chunk) {
                    rgba.extend(kernel.push(part.len() / width, &[part], None).unwrap().rgba);
                }
                let tail = kernel.finish().unwrap();
                assert_eq!(tail.rows, algorithm.halo_pixels().min(height));
                rgba.extend(tail.rgba);
                assert_eq!(rgba, expected);
            }
        }
    }
}

#[test]
fn mask_distinguishes_samples_that_round_to_the_same_float() {
    let raw = [16_777_216_u32, 16_777_217];
    let values = raw.map(|v| v as f32);
    assert_eq!(values[0], values[1]);
    let mask = raw.map(|v| if v == raw[0] { 0.0 } else { 255.0 });
    let mut zipper = RowZipper::new(2, 1, &[VerticalSampling::Native; 2], 1).unwrap();
    zipper.push(1, &mask).unwrap();
    let batch = zipper.push(0, &values).unwrap();
    let style = SingleBandStyle::default().rescale(0.0, values[0]);
    let mut kernel = ScanlineKernel::new(2, 1, ScanlineMode::SingleBand(style)).unwrap();
    let out = kernel
        .push(batch.rows, &[&batch.bands[0]], Some(&batch.bands[1]))
        .unwrap();
    assert_eq!(out.rgba, [0, 0, 0, 0, 255, 255, 255, 255]);
}

#[test]
fn mixed_sign_speckle_matches_unpadded_tile() {
    let a = 2.0_f32.powi(80);
    let samples = [a, -a, 3.0, -3.0];
    for alg in [
        SpeckleAlgorithm::GammaMap {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
    ] {
        let expected = crate::render::speckle_filter_unpadded(&samples, 4, 1, alg);
        let mut filter = RollingSpeckle::new(4, alg);
        filter.push(&samples);
        let mut actual = Vec::new();
        filter.render(0, 0..4, |_, v| actual.push(v));
        assert_eq!(actual, expected);
    }
}

#[test]
fn rgb_uses_source_nodata_fill_for_partial_pixel() {
    let blocks = [255_u8, 10, 20].map(|value| DecodedBand {
        width: N as u32,
        height: N as u32,
        data: BandData::U8 {
            data: vec![value; N * N].into_boxed_slice(),
            nodata: Some(255),
        },
        stats: BlockStats {
            all_nodata: value == 255,
            no_nodata: value != 255,
            min: value as f32,
            max: value as f32,
        },
    });
    let refs = blocks.each_ref().map(|b| [Some(b)]);
    let sources = refs.each_ref().map(source);
    let style = RgbStyle::default()
        .rescale_channels([0.0; 3], [255.0; 3])
        .resample(ResampleMode::Nearest)
        .format(OutputFormat::RawRgba);
    let expected = render_rgb_bands(&grid(0), &sources, &style);
    assert_eq!(&expected[..4], &[255, 10, 20, 255]);
    compare(
        ScanlineMode::Rgb {
            style,
            alpha: false,
            nodata_fill: sources.each_ref().map(BandSource::nodata_fill),
            color_formula: None,
        },
        &[&[f32::NAN; N * N], &[10.; N * N], &[20.; N * N]],
        None,
        0,
        &expected,
    );
}

#[test]
fn bilinear_nodata_requires_majority_tap() {
    let mut zipper = RowZipper::new(2, 4, &[VerticalSampling::Bilinear2x], 0).unwrap();
    let batch = zipper.push(0, &[f32::NAN, 10., 20., f32::NAN]).unwrap();
    let middle = &batch.bands[0][2..6];
    assert!(middle[0].is_nan() && middle[3].is_nan());
    assert_eq!(&middle[1..3], &[10., 20.]);
    zipper.finish().unwrap();
}

#[test]
fn impossible_skew_is_rejected_before_input() {
    use VerticalSampling::*;
    for (sampling, budget) in [
        (Native, 0),
        (Nearest2x, 1),
        (Bilinear2x, 1),
        (Bilinear2x, 2),
    ] {
        assert_eq!(
            RowZipper::new(1, 4, &[sampling; 2], budget).unwrap_err(),
            ScanlineError::Skew
        );
    }
    let mut z = RowZipper::new(1, 4, &[Bilinear2x; 2], 3).unwrap();
    for stream in [0, 1, 0, 1] {
        z.push(stream, &[1.]).unwrap();
    }
    z.finish().unwrap();
}

#[test]
fn zipper_byte_budget_accounts_for_every_plane_and_minimum_feasible_skew() {
    let mut zipper = RowZipper::with_byte_budget(4, 8, &[VerticalSampling::Native; 3], 96).unwrap();
    assert_eq!(zipper.ready_after_push(0, 3), Err(ScanlineError::Skew));
    zipper.push(0, &[1.; 8]).unwrap();
    let mut half = RowZipper::with_byte_budget(4, 8, &[VerticalSampling::Nearest2x; 2], 1).unwrap();
    half.push(0, &[1.; 4]).unwrap();
    assert_eq!(half.push(1, &[2.; 4]).unwrap().rows, 2);
}
