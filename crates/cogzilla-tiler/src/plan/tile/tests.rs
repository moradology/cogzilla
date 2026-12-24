use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat};

use super::*;

fn single_band() -> RenderStyle {
    RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    }
}

#[test]
fn maybe_upgrade_multiband_default_covers_all_branches() {
    let base_hints = MultibandDefaultHints {
        bidx_empty: true,
        ..Default::default()
    };

    // 1. Npy/NpyF64 and RawF32/RawF64 upgrade 2-band and 4+-band defaults even when styled flags are set.
    for default_bands in [2u16, 4, 15, 16, crate::MAX_BIDX_BANDS as u16] {
        for fmt in [
            OutputFormat::Npy,
            OutputFormat::NpyF64,
            OutputFormat::RawF32,
            OutputFormat::RawF64,
        ] {
            let hints = MultibandDefaultHints {
                has_rescale: true,
                colormap_explicit: true,
                has_custom_colormap: true,
                has_color_formula: true,
                ..base_hints
            };
            let got = maybe_upgrade_multiband_default(
                single_band(),
                fmt,
                "application/octet-stream",
                hints,
                default_bands,
            );
            assert!(matches!(
                got,
                RenderStyle::MultiBand { ref bands_1based }
                    if bands_1based == &(1..=default_bands).collect::<Vec<_>>()
            ));
        }
    }

    // 2. Single-band and RGB defaults already include every band.
    for default_bands in [1u16, 3] {
        let got = maybe_upgrade_multiband_default(
            single_band(),
            OutputFormat::Npy,
            "application/x-npy",
            base_hints,
            default_bands,
        );
        assert!(matches!(got, RenderStyle::SingleBand { .. }));
    }

    // 3. GeoTIFF upgrades only when completely unstyled.
    let got = maybe_upgrade_multiband_default(
        single_band(),
        OutputFormat::Png,
        GEOTIFF_CONTENT_TYPE,
        base_hints,
        4,
    );
    assert!(matches!(
        got,
        RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
    ));

    for blocked in [
        MultibandDefaultHints {
            has_rescale: true,
            ..base_hints
        },
        MultibandDefaultHints {
            colormap_explicit: true,
            ..base_hints
        },
        MultibandDefaultHints {
            has_custom_colormap: true,
            ..base_hints
        },
        MultibandDefaultHints {
            has_color_formula: true,
            ..base_hints
        },
    ] {
        let got = maybe_upgrade_multiband_default(
            single_band(),
            OutputFormat::Png,
            GEOTIFF_CONTENT_TYPE,
            blocked,
            4,
        );
        assert!(matches!(got, RenderStyle::SingleBand { .. }));
    }

    // 4. Non-array visual PNG never upgrades.
    let got = maybe_upgrade_multiband_default(
        single_band(),
        OutputFormat::Png,
        "image/png",
        base_hints,
        4,
    );
    assert!(matches!(got, RenderStyle::SingleBand { .. }));

    // 5. Explicit bidx, expr, or algorithm disables upgrade.
    for blocked in [
        MultibandDefaultHints {
            bidx_empty: false,
            ..base_hints
        },
        MultibandDefaultHints {
            has_expr: true,
            ..base_hints
        },
        MultibandDefaultHints {
            has_algorithm: true,
            ..base_hints
        },
    ] {
        let got = maybe_upgrade_multiband_default(
            single_band(),
            OutputFormat::Npy,
            "application/x-npy",
            blocked,
            4,
        );
        assert!(matches!(got, RenderStyle::SingleBand { .. }));
    }

    // 6. Complex styles are returned untouched.
    let complex = RenderStyle::Complex {
        band_1based: 1,
        mode: ComplexMode::Amplitude,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let got = maybe_upgrade_multiband_default(
        complex,
        OutputFormat::Npy,
        "application/x-npy",
        base_hints,
        4,
    );
    assert!(matches!(got, RenderStyle::Complex { .. }));
}

#[test]
fn keep_algorithm_bands_covers_all_branches() {
    let base = AlgorithmBandHints {
        bidx: &[],
        algorithm: Some("cast"),
        has_expr: false,
        is_shown: false,
        has_asset_exprs: false,
        default_bands: 4.into(),
    };

    // 1. Default bands preserved for cast/ceil/floor into Npy or GeoTIFF.
    for alg in ["cast", "ceil", "floor"] {
        let hints = AlgorithmBandHints {
            algorithm: Some(alg),
            ..base
        };
        for fmt in [OutputFormat::Npy, OutputFormat::NpyF64] {
            let got = keep_algorithm_bands(single_band(), fmt, "application/x-npy", &hints);
            assert!(matches!(
                got,
                RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
            ));
        }
        let got_tif = keep_algorithm_bands(
            single_band(),
            OutputFormat::Png,
            GEOTIFF_CONTENT_TYPE,
            &hints,
        );
        assert!(matches!(
            got_tif,
            RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[1, 2, 3, 4]
        ));
    }

    // 2. Explicit bidx is preserved verbatim for 2 or 4+ bands.
    let explicit = AlgorithmBandHints {
        bidx: &[3, 1],
        default_bands: 3.into(),
        ..base
    };
    let got = keep_algorithm_bands(
        single_band(),
        OutputFormat::Npy,
        "application/x-npy",
        &explicit,
    );
    assert!(matches!(
        got,
        RenderStyle::MultiBand { ref bands_1based } if bands_1based == &[3, 1]
    ));

    // 3. Disqualified by non-matching algorithm, expr, shown, asset_exprs, visual format, or band count.
    for blocked in [
        AlgorithmBandHints {
            algorithm: Some("hillshade"),
            ..base
        },
        AlgorithmBandHints {
            algorithm: None,
            ..base
        },
        AlgorithmBandHints {
            has_expr: true,
            ..base
        },
        AlgorithmBandHints {
            is_shown: true,
            ..base
        },
        AlgorithmBandHints {
            has_asset_exprs: true,
            ..base
        },
        AlgorithmBandHints {
            default_bands: 3.into(),
            ..base
        },
        AlgorithmBandHints {
            bidx: &[1, 2, 3],
            ..base
        },
    ] {
        let got = keep_algorithm_bands(
            single_band(),
            OutputFormat::Npy,
            "application/x-npy",
            &blocked,
        );
        assert!(matches!(got, RenderStyle::SingleBand { .. }));
    }

    let got_png = keep_algorithm_bands(single_band(), OutputFormat::Png, "image/png", &base);
    assert!(matches!(got_png, RenderStyle::SingleBand { .. }));
}

#[test]
fn bivariate_implicit_bands_validate_ranges_per_channel() {
    let mut inputs = StyleInputs::default();
    let resolve =
        |inputs: &StyleInputs, n: u16| build_bivariate_style(inputs, n.into(), SampleType::Uint8);
    for count in 0..=3 {
        assert_eq!(resolve(&inputs, 2).is_ok(), count <= 2);
        assert!(resolve(&inputs, 1).is_err());
        inputs.rescale_vals.as_mut().unwrap().push((0., 10.));
        inputs.has_any_rescale = true;
    }
}
