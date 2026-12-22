use super::*;
use crate::colormap::{ColormapKeys, ColormapSpace, CustomColormap, JsonKind};

/// Parse a TiTiler JSON colormap (`{}` / `[]` excluded).
fn json_cmap(json: &str, keys: ColormapKeys) -> CustomColormapLookup {
    CustomColormapLookup::from_json(json, JsonKind::Discrete, keys)
        .expect("valid colormap JSON")
        .expect("non-empty colormap")
}

#[test]
fn narrow_stretches_and_discrete_endpoint_use_the_full_byte_range() {
    let s = 2.0_f32.powi(-42);
    assert_eq!(rescale_byte(s, 0.0, s), 255);
    assert_eq!(rescale_byte(0.0, s, 0.0), 255);
    let map = json_cmap(r##"{"255":"#f00"}"##, ColormapKeys::Rescaled);
    let color = ScalarColorizer::new((0.0, 7.0), ColormapName::Grayscale, Some(&map), None);
    assert_eq!(color.rgba(7.0), [255, 0, 0, 255]);
    let mut buf = [0; 4];
    color.colorize_into(&mut buf, &[7.0]);
    assert_eq!(buf, color.rgba(7.0));
}

#[test]
fn non_finite_transparency_and_degenerate_or_inverted_rescale() {
    let lut = ColormapName::Viridis.lut();
    let plane = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 50.0, 100.0];

    let rgba = colorize_f32_plane_rgba(&plane, (0.0, 100.0), ColormapName::Viridis, None, None);
    assert_eq!(&rgba[0..4], &[0, 0, 0, 0], "NaN");
    assert_eq!(&rgba[4..8], &[0, 0, 0, 0], "+Inf");
    assert_eq!(&rgba[8..12], &[0, 0, 0, 0], "-Inf");
    assert_eq!(
        &rgba[12..16],
        &[
            lut.rgb_table()[0][0],
            lut.rgb_table()[0][1],
            lut.rgb_table()[0][2],
            255
        ]
    );
    assert_eq!(
        &rgba[16..20],
        &[
            lut.rgb_table()[127][0],
            lut.rgb_table()[127][1],
            lut.rgb_table()[127][2],
            255
        ]
    );
    assert_eq!(
        &rgba[20..24],
        &[
            lut.rgb_table()[255][0],
            lut.rgb_table()[255][1],
            lut.rgb_table()[255][2],
            255
        ]
    );

    // Degenerate rescale (min == max): all finite values collapse to index 0.
    let degen = colorize_f32_plane_rgba(
        &[0.0, 50.0, 100.0],
        (50.0, 50.0),
        ColormapName::Grayscale,
        None,
        None,
    );
    assert_eq!(degen, [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);

    // Inverted rescale (min > max): ramp reverses cleanly.
    let inv = colorize_f32_plane_rgba(
        &[0.0, 100.0],
        (100.0, 0.0),
        ColormapName::Grayscale,
        None,
        None,
    );
    assert_eq!(inv, [255, 255, 255, 255, 0, 0, 0, 255]);

    // Oversized dst preserves trailing sentinel bytes.
    let colorizer = ScalarColorizer::new((0.0, 1.0), ColormapName::Grayscale, None, None);
    let mut buf = [0xAAu8; 6];
    colorizer.colorize_into(&mut buf, &[1.0]);
    assert_eq!(buf, [255, 255, 255, 255, 0xAA, 0xAA]);
}

#[test]
fn custom_discrete_interval_and_linear_colormaps() {
    let discrete = json_cmap(
        r#"{"1":[10,20,30,255],"2":[40,50,60,128]}"#,
        ColormapKeys::Raw,
    );
    assert_eq!(
        colorize_f32_plane_rgba(
            &[1.0, 2.0, 9.0, f32::NAN],
            (0.0, 10.0),
            ColormapName::Grayscale,
            Some(&discrete),
            None
        ),
        [10, 20, 30, 255, 40, 50, 60, 128, 0, 0, 0, 0, 0, 0, 0, 0]
    );

    let intervals = CustomColormapLookup::new(
        CustomColormap::intervals([(0.0, 10.0, [1, 2, 3, 255]), (10.0, 20.0, [4, 5, 6, 200])])
            .unwrap(),
        ColormapKeys::Raw,
    );
    assert_eq!(
        colorize_f32_plane_rgba(
            &[5.0, 15.0, 25.0],
            (0.0, 100.0),
            ColormapName::Grayscale,
            Some(&intervals),
            None
        ),
        [1, 2, 3, 255, 4, 5, 6, 200, 0, 0, 0, 0]
    );

    let linear = CustomColormapLookup::new(
        CustomColormap::linear(
            [(0.0, [0, 0, 255, 255]), (100.0, [255, 0, 0, 255])],
            ColormapSpace::Srgb,
        )
        .unwrap(),
        ColormapKeys::Raw,
    );
    let out = colorize_f32_plane_rgba(
        &[0.0, 50.0, 100.0],
        (0.0, 100.0),
        ColormapName::Grayscale,
        Some(&linear),
        None,
    );
    assert_eq!(&out[0..4], &[0, 0, 255, 255]);
    assert!(
        (127..=128).contains(&out[4])
            && out[5] == 0
            && (127..=128).contains(&out[6])
            && out[7] == 255
    );
    assert_eq!(&out[8..12], &[255, 0, 0, 255]);
}

#[test]
fn color_formula_ordering_named_vs_custom_and_per_pixel_parity() {
    let cf = "Gamma RGB 2.0".parse::<ColorFormula>().unwrap();
    let levels = formula_levels(&cf);
    let plane = [0.0, 50.0, 100.0, f32::NAN];

    // Named non-gray colormap: formula applies to grey level BEFORE Viridis LUT lookup.
    let named =
        colorize_f32_plane_rgba(&plane, (0.0, 100.0), ColormapName::Viridis, None, Some(&cf));
    let expected_mid = ColormapName::Viridis.lut().rgb_table()[usize::from(levels[127])];
    let post_lut_mid = {
        let raw = ColormapName::Viridis.lut().rgb_table()[127];
        cf.apply(raw)
    };
    assert_ne!(expected_mid, post_lut_mid);
    assert_eq!(
        &named[4..8],
        &[expected_mid[0], expected_mid[1], expected_mid[2], 255]
    );
    assert_eq!(&named[12..16], &[0, 0, 0, 0]);

    // Custom colormap: formula applies POST-lookup, preserving partial alpha and skipping alpha == 0.
    let custom = json_cmap(
        r#"{"1":[64,128,192,128],"2":[64,128,192,0]}"#,
        ColormapKeys::Raw,
    );
    let colorizer =
        ScalarColorizer::new((0.0, 10.0), ColormapName::Viridis, Some(&custom), Some(&cf));
    let custom_plane = [1.0, 2.0, f32::NAN];
    let custom_rgba = colorize_f32_plane_rgba(
        &custom_plane,
        (0.0, 10.0),
        ColormapName::Viridis,
        Some(&custom),
        Some(&cf),
    );
    let [er, eg, eb] = cf.apply([64, 128, 192]);
    assert_eq!(&custom_rgba[0..4], &[er, eg, eb, 128]);
    assert_eq!(
        &custom_rgba[4..8],
        &[64, 128, 192, 0],
        "alpha == 0 untouched"
    );
    assert_eq!(&custom_rgba[8..12], &[0, 0, 0, 0]);

    // ScalarColorizer::rgba matches colorize_f32_plane_rgba byte-for-byte.
    for (chunk, &v) in custom_rgba.chunks_exact(4).zip(&custom_plane) {
        assert_eq!(colorizer.rgba(v), chunk);
    }
}
