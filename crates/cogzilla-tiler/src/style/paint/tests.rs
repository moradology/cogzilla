use super::*;

fn one(values: &[f32]) -> Selected {
    Selected {
        bands: 1,
        values: values.to_vec(),
    }
}

/// The renderer's arithmetic, which this module's replaced for a pixel selection: the
/// range's reciprocal in single precision, multiplied.
fn single_precision_byte(v: f32, min: f32, max: f32) -> u8 {
    ((v - min) * (255.0 / (max - min))).clamp(0.0, 255.0) as u8
}

#[test]
fn a_value_becomes_a_byte_in_linear_rescales_order() {
    assert_eq!(rescale_byte(1600.0, 0.0, 4000.0), 102);
    assert_eq!(rescale_byte(51.0, 0.0, 255.0), 51);
    assert_eq!(rescale_byte(1168.0, 0.0, 4000.0), 74);
    // Clipped to the range first.
    assert_eq!(rescale_byte(-5.0, 0.0, 100.0), 0);
    assert_eq!(rescale_byte(500.0, 0.0, 100.0), 255);
    assert_eq!(rescale_byte(f32::INFINITY, 0.0, 100.0), 255);
    assert_eq!(rescale_byte(f32::NEG_INFINITY, 0.0, 100.0), 0);
    // Every byte over its own range is itself.
    for level in 0..=255u8 {
        assert_eq!(rescale_byte(f32::from(level), 0.0, 255.0), level);
    }
    // A range with no width: numpy divides nothing by nothing and the cast makes 0 of it.
    assert_eq!(rescale_byte(3.0, 3.0, 3.0), 0);
    assert_eq!(rescale_byte(9.0, 3.0, 3.0), 0);
    assert_eq!(rescale_byte(f32::NAN, 0.0, 100.0), 0);
    // A range upside down is the ramp inverted, where numpy's clip would answer its
    // upper bound and make everything 255.
    assert_eq!(rescale_byte(3.0, 10.0, 0.0), 178);
    assert_eq!(rescale_byte(0.0, 255.0, 0.0), 255);
    assert_eq!(rescale_byte(255.0, 255.0, 0.0), 0);
    assert_eq!(rescale_byte(-5.0, 10.0, 0.0), 255);
    assert_eq!(rescale_byte(50.0, 10.0, 0.0), 0);
    assert_eq!(rescale_byte(f32::NAN, 10.0, 0.0), 0);
    for level in 0..=255u8 {
        assert_eq!(rescale_byte(f32::from(level), 255.0, 0.0), 255 - level);
    }
}

#[test]
fn a_value_on_a_boundary_lands_where_double_precision_puts_it() {
    // (value, min, max, rio-tiler's byte, the single precision byte)
    let cases: [(f32, f32, f32, u8, u8); 5] = [
        // The top of the range is 255, not a level short of it.
        (0.3, 0.0, 0.3, 255, 254),
        (-0.2, -1.0, 1.0, 101, 102),
        (47.058_823, 0.0, 4000.0, 2, 3),
        (4.313_725_5, 0.0, 100.0, 10, 11),
        (117.647_06, 0.0, 10000.0, 2, 3),
    ];
    for (v, min, max, exact, single) in cases {
        assert_eq!(rescale_byte(v, min, max), exact, "{v} over {min}..{max}");
        assert_eq!(
            single_precision_byte(v, min, max),
            single,
            "{v} over {min}..{max} in single precision"
        );
        let grey = Paint::Gray {
            min,
            max,
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(grey.rgba(&one(&[v]), 1), [exact, exact, exact, 255]);
    }
}

#[test]
fn grey_without_a_colour_map_is_the_byte_itself() {
    let levels: Vec<f32> = (0..=255u8).map(f32::from).collect();
    let grey = Paint::Gray {
        min: 0.0,
        max: 255.0,
        colormap: ColormapName::Grayscale,
    };
    let rgba = grey.rgba(&one(&levels), 256);
    for (level, px) in rgba.chunks_exact(4).enumerate() {
        assert_eq!(
            px,
            [level as u8, level as u8, level as u8, 255],
            "level {level}"
        );
    }
    // And what the kernel's grey table holds, which draws the same band on its own road.
    let table = ColormapName::Grayscale.lut();
    for level in 0..256 {
        assert_eq!(usize::from(table.rgb_table()[level][0]), level);
        assert_eq!(rgba[level * 4], level as u8);
    }
}

#[test]
fn one_band_goes_through_the_colour_map_and_is_opaque_where_it_has_a_value() {
    let viridis = Paint::Gray {
        min: 0.0,
        max: 255.0,
        colormap: ColormapName::Viridis,
    };
    let table = ColormapName::Viridis.lut();
    let rgba = viridis.rgba(
        &one(&[0.0, f32::NAN, 64.0, 300.0, f32::INFINITY, f32::NEG_INFINITY]),
        6,
    );
    let colour = |level: usize| {
        [
            table.rgb_table()[level][0],
            table.rgb_table()[level][1],
            table.rgb_table()[level][2],
            255,
        ]
    };
    assert_eq!(rgba[..4], colour(0));
    assert_eq!(rgba[4..8], [0, 0, 0, 0]);
    assert_eq!(rgba[8..12], colour(64));
    assert_eq!(rgba[12..16], colour(255));
    // An infinity is no value, as for a single scene's colour map.
    assert_eq!(rgba[16..24], [0; 8]);
    // Of two bands under one band's paint, the first is the picture.
    let two = Selected {
        bands: 2,
        values: vec![64.0, f32::NAN, 9.0, 9.0],
    };
    assert_eq!(viridis.rgba(&two, 2), [colour(64), [0, 0, 0, 0]].concat());
    // One band left of an RGB request (a count) is grey over the first band's range.
    let rgb = Paint::Rgb {
        min: [0.0, 5.0, 5.0],
        max: [2.0, 6.0, 6.0],
    };
    assert_eq!(
        rgb.rgba(&one(&[1.0, f32::NAN]), 2),
        [127, 127, 127, 255, 0, 0, 0, 0]
    );
}

#[test]
fn a_pixel_is_transparent_only_where_no_band_has_a_value() {
    let nan = f32::NAN;
    let rgb = Paint::Rgb {
        min: [0.0; 3],
        max: [255.0, 100.0, 10.0],
    };
    // Pixels: all three, red absent, red and green absent, none; band-major.
    let values = vec![
        10.0, nan, nan, nan, 50.0, 50.0, nan, nan, 5.0, 5.0, 5.0, nan,
    ];
    let rgba = rgb.rgba(&Selected { bands: 3, values }, 4);
    assert_eq!(rgba[..4], [10, 127, 127, 255]);
    // A band without a value among bands that have one is 0, and the pixel is there.
    assert_eq!(rgba[4..8], [0, 127, 127, 255]);
    assert_eq!(rgba[8..12], [0, 0, 127, 255]);
    assert_eq!(rgba[12..16], [0, 0, 0, 0]);
}

#[test]
fn a_colour_formula_works_on_the_byte_before_the_colour_map() {
    let formula = "gamma rgb 2".parse::<ColorFormula>().unwrap();
    let levels = formula_levels(&formula);
    assert_eq!(levels[0], 0);
    assert_eq!(levels[255], 255);
    assert!(levels[64] > 64, "gamma 2 brightens: {}", levels[64]);
    let table = ColormapName::Viridis.lut();
    let viridis = Paint::Gray {
        min: 0.0,
        max: 255.0,
        colormap: ColormapName::Viridis,
    };
    let values = one(&[64.0, f32::NAN]);
    let through = usize::from(levels[64]);
    assert_eq!(
        viridis.rgba_through(&values, 2, &levels),
        [
            table.rgb_table()[through][0],
            table.rgb_table()[through][1],
            table.rgb_table()[through][2],
            255,
            0,
            0,
            0,
            0
        ]
    );
    // Without a colour map what the formula leaves is the grey.
    let grey = Paint::Gray {
        min: 0.0,
        max: 255.0,
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        grey.rgba_through(&values, 2, &levels)[..4],
        [levels[64], levels[64], levels[64], 255]
    );
    // The levels as they are change nothing.
    let same: [u8; 256] = std::array::from_fn(|i| i as u8);
    assert_eq!(
        viridis.rgba_through(&values, 2, &same),
        viridis.rgba(&values, 2)
    );
}

#[test]
fn a_range_upside_down_is_the_ramp_inverted() {
    let values = one(&[0.0, 51.0, 255.0, f32::NAN]);
    let rgba = Paint::Gray {
        min: 255.0,
        max: 0.0,
        colormap: ColormapName::Grayscale,
    }
    .rgba(&values, 4);
    assert_eq!([rgba[0], rgba[4], rgba[8]], [255, 204, 0]);
    assert_eq!(rgba[12..], [0, 0, 0, 0]);
    // Only the bands whose range is upside down.
    let three = Selected {
        bands: 3,
        values: vec![10.0, 10.0, 10.0],
    };
    let rgb = Paint::Rgb {
        min: [0.0, 20.0, 0.0],
        max: [20.0, 0.0, 20.0],
    };
    assert_eq!(rgb.rgba(&three, 1), [127, 127, 127, 255]);
}

#[test]
fn a_request_names_its_own_paint() {
    let gray = Paint::of(&RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    })
    .unwrap();
    assert_eq!(
        gray,
        Paint::Gray {
            min: 0.0,
            max: 100.0,
            colormap: ColormapName::Grayscale
        }
    );
    let rgb = Paint::of(&RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 1.0, 2.0],
        rescale_max: [255.0, 100.0, 10.0],
    })
    .unwrap();
    assert_eq!(
        rgb,
        Paint::Rgb {
            min: [0.0, 1.0, 2.0],
            max: [255.0, 100.0, 10.0]
        }
    );
    assert!(
        Paint::of(&RenderStyle::MultiBand {
            bands_1based: vec![1, 2]
        })
        .is_none()
    );
}

/// The picture a pixel at a time, by `rescale_byte` and nothing else.
fn plainly(paint: &Paint, selected: &Selected, pixels: usize) -> Vec<u8> {
    let mut out = vec![0u8; pixels * 4];
    match (paint, selected.bands) {
        (Paint::Rgb { min, max }, 3) => {
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let v = [
                    selected.values[i],
                    selected.values[pixels + i],
                    selected.values[2 * pixels + i],
                ];
                if v.iter().all(|v| !v.is_finite()) {
                    continue;
                }
                for k in 0..3 {
                    px[k] = if !v[k].is_finite() {
                        0
                    } else {
                        rescale_byte(v[k], min[k], max[k])
                    };
                }
                px[3] = 255;
            }
        }
        (Paint::Lupton(params), 3) => {
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let v = [
                    selected.values[i],
                    selected.values[pixels + i],
                    selected.values[2 * pixels + i],
                ];
                if v.iter().all(|v| !v.is_finite()) {
                    continue;
                }
                let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                    if v[0].is_finite() { v[0] } else { 0.0 },
                    if v[1].is_finite() { v[1] } else { 0.0 },
                    if v[2].is_finite() { v[2] } else { 0.0 },
                    params,
                );
                px[0] = ru;
                px[1] = gu;
                px[2] = bu;
                px[3] = 255;
            }
        }
        _ => {
            let (min, max, colormap) = match paint {
                Paint::Gray { min, max, colormap } => (*min, *max, *colormap),
                Paint::Rgb { min, max } => (min[0], max[0], ColormapName::Grayscale),
                Paint::Lupton(_) => (0.0, 255.0, ColormapName::Grayscale),
                Paint::Bivariate { min, max, .. } => (min[0], max[0], ColormapName::Grayscale),
            };
            let lut = (colormap != ColormapName::Grayscale).then(|| colormap.lut());
            for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                if v.is_finite() {
                    let level = rescale_byte(*v, min, max);
                    match lut {
                        Some(lut) => px[..3].copy_from_slice(&lut.rgb_table()[usize::from(level)]),
                        None => px[..3].fill(level),
                    }
                    px[3] = 255;
                }
            }
        }
    }
    out
}

#[test]
fn the_quick_way_paints_what_the_plain_way_does() {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let usual: [(f32, f32); 12] = [
        (0.0, 255.0),
        (0.0, 4000.0),
        (0.0, 1.0),
        (-1.0, 1.0),
        (0.0, 0.3),
        (100.0, 3500.0),
        (0.0, 65535.0),
        (255.0, 0.0),
        (3.0, 3.0),
        (-1e30, 1e30),
        (0.0, 1e-13),
        (1e-20, 3e-20),
    ];
    let pixels = 61;
    for round in 0..600 {
        let mut range = || {
            let r = next();
            let any = (
                f32::from_bits((next() >> 32) as u32),
                f32::from_bits((next() >> 32) as u32),
            );
            if r % 4 == 0 && any.0.is_finite() && any.1.is_finite() {
                any
            } else {
                usual[(r >> 8) as usize % usual.len()]
            }
        };
        let ranges = [range(), range(), range()];
        let values: Vec<f32> = (0..3 * pixels)
            .map(|i| {
                let (min, max) = ranges[i / pixels];
                let r = next();
                match r % 16 {
                    0 => f32::NAN,
                    1 => f32::from_bits((r >> 32) as u32),
                    2 => [f32::INFINITY, f32::NEG_INFINITY, min, max, 0.0, -0.0]
                        [(r >> 8) as usize % 6],
                    // On a level's boundary, and a step either side of it.
                    3..=8 => {
                        let level = ((r >> 8) % 256) as f64;
                        let v = (f64::from(min) + level * (f64::from(max) - f64::from(min)) / 255.0)
                            as f32;
                        match (r >> 20) % 3 {
                            0 => v,
                            1 => f32::from_bits(v.to_bits().wrapping_add(1)),
                            _ => f32::from_bits(v.to_bits().wrapping_sub(1)),
                        }
                    }
                    9..=11 => (min + ((r >> 8) % 70000) as f32).round(),
                    _ => min + (max - min) * ((r >> 40) as f32 / (1u64 << 24) as f32 * 1.2 - 0.1),
                }
            })
            .collect();
        // The cast alone is the cast after a clamp, for every value there is.
        for (i, v) in values.iter().enumerate() {
            let (min, max) = ranges[i / pixels];
            let clamped = {
                let (v, min, max) = (f64::from(*v), f64::from(min), f64::from(max));
                let span = if max == min { 1e-12 } else { max - min };
                let (low, high) = if min <= max { (min, max) } else { (max, min) };
                if v.is_nan() {
                    0
                } else {
                    (((v.max(low).min(high) - min) / span) * 255.0).clamp(0.0, 255.0) as u8
                }
            };
            assert_eq!(rescale_byte(*v, min, max), clamped, "{v} over {min}..{max}");
        }
        let colormap = [
            ColormapName::Grayscale,
            ColormapName::Viridis,
            ColormapName::Terrain,
        ][round % 3];
        let paints = [
            Paint::Rgb {
                min: [ranges[0].0, ranges[1].0, ranges[2].0],
                max: [ranges[0].1, ranges[1].1, ranges[2].1],
            },
            Paint::Gray {
                min: ranges[0].0,
                max: ranges[0].1,
                colormap,
            },
        ];
        for paint in &paints {
            for bands in 1..=3 {
                let selected = Selected {
                    bands,
                    values: values[..bands * pixels].to_vec(),
                };
                assert_eq!(
                    paint.rgba(&selected, pixels),
                    plainly(paint, &selected, pixels),
                    "round {round}: {paint:?} of {bands}"
                );
            }
        }
    }
}

#[test]
fn an_infinity_is_no_value_in_every_paint() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let samples = [3.0, 70.0, nan, inf, -inf];
    let params = LuptonParams::default();
    let paints = [
        Paint::Gray {
            min: 0.0,
            max: 100.0,
            colormap: ColormapName::Grayscale,
        },
        Paint::Gray {
            min: 0.0,
            max: 100.0,
            colormap: ColormapName::Viridis,
        },
        Paint::Rgb {
            min: [0.0; 3],
            max: [100.0; 3],
        },
        Paint::Lupton(params),
        Paint::Bivariate {
            min: [0.0; 2],
            max: [100.0; 2],
            colormap: Colormap2dName::ALL[0],
        },
    ];
    // Every tuple of the samples, band-major, as many bands as the paint reads.
    for paint in &paints {
        let bands = match paint {
            Paint::Gray { .. } => 1,
            Paint::Bivariate { .. } => 2,
            _ => 3,
        };
        let pixels = samples.len().pow(bands as u32);
        let tuple = |i: usize| -> Vec<f32> {
            (0..bands)
                .map(|k| samples[i / samples.len().pow(k as u32) % samples.len()])
                .collect()
        };
        let values = (0..bands)
            .flat_map(|k| (0..pixels).map(move |i| (i, k)))
            .map(|(i, k)| tuple(i)[k])
            .collect();
        let rgba = paint.rgba(&Selected { bands, values }, pixels);
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let v = tuple(i);
            let finite = v.iter().filter(|v| v.is_finite()).count();
            // Two bands are one picture; any other has a value where any band has one.
            let expected: [u8; 4] = match paint {
                Paint::Bivariate { .. } if finite < 2 => [0; 4],
                _ if finite == 0 => [0; 4],
                Paint::Gray { colormap, .. } => {
                    let level = (f64::from(v[0]) / 100.0 * 255.0) as u8;
                    match colormap {
                        ColormapName::Grayscale => [level, level, level, 255],
                        _ => {
                            let [r, g, b] = colormap.lut().rgb_table()[usize::from(level)];
                            [r, g, b, 255]
                        }
                    }
                }
                Paint::Rgb { .. } => {
                    let level = |v: f32| match v.is_finite() {
                        true => (f64::from(v) / 100.0 * 255.0) as u8,
                        false => 0,
                    };
                    [level(v[0]), level(v[1]), level(v[2]), 255]
                }
                Paint::Lupton(_) => {
                    let value = |v: f32| if v.is_finite() { v } else { 0.0 };
                    let [r, g, b] = cogzilla_kernel::lupton_rgb_u8(
                        value(v[0]),
                        value(v[1]),
                        value(v[2]),
                        &params,
                    );
                    [r, g, b, 255]
                }
                Paint::Bivariate { .. } => {
                    assert_eq!(px[3], 255, "{paint:?} {v:?}");
                    continue;
                }
            };
            assert_eq!(px, expected, "{paint:?} {v:?}");
        }
    }
}

#[test]
fn paint_selected_encodes_composited_terrain_elevations_post_fold_3294() {
    // #3294 reproducer: mean elevation = 334.36 m across scenes crossing 256 m boundary.
    // Terrarium encoding of 334.36 m: v = 334.36 + 32768 = 33102.36 -> R=129, G=78, B=92/93.
    let style = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: cogzilla_kernel::DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        math: None,
    };
    let selected = Selected {
        bands: 1,
        values: vec![334.36_f32, f32::NAN],
    };
    let rgba = paint_selected(
        selected,
        2,
        &style,
        &[],
        cogzilla_kernel::ColormapName::Grayscale,
        None,
        None,
    );
    assert_eq!(rgba.len(), 8);
    // Pixel 0: valid 334.36 m -> R=129, G=78, B=92 or 93, A=255
    assert_eq!(rgba[0], 129);
    assert_eq!(rgba[1], 78);
    assert!((rgba[2] as i32 - 92).abs() <= 1, "got B={}", rgba[2]);
    assert_eq!(rgba[3], 255);
    // Pixel 1: NaN with nodata_height=None -> transparent
    assert_eq!(rgba[7], 0);
}

#[test]
fn paint_selected_terrain_nodata_height_not_mutated_by_color_formula() {
    let alg = cogzilla_kernel::DemAlgorithm::TerrainRgb {
        nodata_height: Some(-9999.0),
    };
    let style = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: alg,
        math: None,
    };
    let formula = "Gamma RGB 2.0"
        .parse::<ColorFormula>()
        .expect("valid formula");
    let selected = Selected {
        bands: 1,
        values: vec![100.0_f32, f32::NAN],
    };
    let rgba = paint_selected(
        selected,
        2,
        &style,
        &[],
        cogzilla_kernel::ColormapName::Grayscale,
        None,
        Some(&formula),
    );
    let expected_nodata = cogzilla_kernel::terrain_missing_rgba(alg);
    assert_eq!(
        &rgba[4..8],
        &expected_nodata,
        "missing terrain pixel must keep exact nodata_height fill unaffected by color_formula"
    );
}
