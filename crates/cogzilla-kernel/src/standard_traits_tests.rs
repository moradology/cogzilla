use super::*;
use crate::pixel_selection::Selection;

#[test]
fn named_enums_display_and_from_str_roundtrip() {
    for expr in [
        SpectralExpr::Db,
        SpectralExpr::SarRgb,
        SpectralExpr::NormalizedDiff,
        SpectralExpr::Savi,
        SpectralExpr::Ratio,
        SpectralExpr::Diff,
        SpectralExpr::Evi,
        SpectralExpr::Evi2,
        SpectralExpr::Msavi,
        SpectralExpr::Rvi,
        SpectralExpr::Bsi,
    ] {
        assert_eq!(expr.to_string().parse::<SpectralExpr>().unwrap(), expr);
    }
    assert!(
        "bogus"
            .parse::<SpectralExpr>()
            .unwrap_err()
            .to_string()
            .contains("ndvi")
    );

    for cm in [
        ColormapName::Viridis,
        ColormapName::Magma,
        ColormapName::Plasma,
        ColormapName::Inferno,
        ColormapName::Turbo,
        ColormapName::Terrain,
        ColormapName::Coolwarm,
        ColormapName::Ndvi,
    ] {
        assert_eq!(cm.to_string().parse::<ColormapName>().unwrap(), cm);
    }
    assert_eq!(ColormapName::Grayscale.to_string(), "grayscale");
    assert!(
        "not_a_colormap"
            .parse::<ColormapName>()
            .unwrap_err()
            .to_string()
            .contains("viridis")
    );

    for sel in [
        Selection::First,
        Selection::Highest,
        Selection::Lowest,
        Selection::Mean,
        Selection::Median,
        Selection::Stdev,
        Selection::Count,
        Selection::LastBandLow,
        Selection::LastBandHigh,
        Selection::Percentile(90),
        Selection::Iqr,
        Selection::Medoid,
        Selection::QualityHigh,
        Selection::QualityLow,
    ] {
        assert_eq!(sel.to_string().parse::<Selection>().unwrap(), sel);
    }
    assert!(
        "bogus"
            .parse::<Selection>()
            .unwrap_err()
            .to_string()
            .contains("median")
    );

    for rm in [
        ResampleMode::Nearest,
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Lanczos,
        ResampleMode::Average,
        ResampleMode::Mode,
        ResampleMode::Gauss,
        ResampleMode::Rms,
        ResampleMode::Min,
        ResampleMode::Max,
        ResampleMode::Med,
        ResampleMode::Q1,
        ResampleMode::Q3,
        ResampleMode::Sum,
    ] {
        assert_eq!(rm.to_string().parse::<ResampleMode>().unwrap(), rm);
    }
    assert!(
        "bogus"
            .parse::<ResampleMode>()
            .unwrap_err()
            .to_string()
            .contains("bilinear")
    );

    for fmt in [
        OutputFormat::Png,
        #[cfg(any(
            feature = "webp-encode",
            all(feature = "c-codecs", not(target_arch = "wasm32"))
        ))]
        OutputFormat::Webp {
            quality: Some(82.0),
        },
        #[cfg(any(
            feature = "jpeg-encode",
            all(feature = "mozjpeg", not(target_arch = "wasm32"))
        ))]
        OutputFormat::Jpeg { quality: 85 },
        #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
        OutputFormat::jxl(None, true),
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
        OutputFormat::RawRgba,
    ] {
        assert_eq!(fmt.to_string().parse::<OutputFormat>().unwrap(), fmt);
    }
    assert!(
        "bogus"
            .parse::<OutputFormat>()
            .unwrap_err()
            .to_string()
            .contains("png")
    );

    // Case-insensitivity, whitespace trimming, and canonical aliases across all four enums.
    assert_eq!(
        " NEAR ".parse::<ResampleMode>().unwrap(),
        ResampleMode::Nearest
    );
    assert_eq!(
        "Linear".parse::<ResampleMode>().unwrap(),
        ResampleMode::Bilinear
    );
    assert_eq!(
        "AVG".parse::<ResampleMode>().unwrap(),
        ResampleMode::Average
    );
    assert_eq!("Median".parse::<ResampleMode>().unwrap(), ResampleMode::Med);
    assert_eq!(
        "CubicSpline".parse::<ResampleMode>().unwrap(),
        ResampleMode::CubicSpline
    );

    assert_eq!(
        " VIRIDIS ".parse::<ColormapName>().unwrap(),
        ColormapName::Viridis
    );
    assert_eq!("NDVI".parse::<ColormapName>().unwrap(), ColormapName::Ndvi);
    assert_eq!(
        "grey".parse::<ColormapName>().unwrap(),
        "gray".parse::<ColormapName>().unwrap()
    );

    #[cfg(any(
        feature = "jpeg-encode",
        all(feature = "mozjpeg", not(target_arch = "wasm32"))
    ))]
    assert_eq!(
        " JPG ".parse::<OutputFormat>().unwrap(),
        OutputFormat::Jpeg { quality: 85 }
    );
    assert_eq!("PNG".parse::<OutputFormat>().unwrap(), OutputFormat::Png);

    assert_eq!(
        " Highest ".parse::<Selection>().unwrap(),
        Selection::Highest
    );
    assert_eq!("std".parse::<Selection>().unwrap(), Selection::Stdev);
    assert_eq!("STD".parse::<Selection>().unwrap(), Selection::Stdev);
    assert_eq!(
        "PERCENTILE_25".parse::<Selection>().unwrap(),
        Selection::Percentile(25)
    );
    assert_eq!(
        "QualityHigh".parse::<Selection>().unwrap(),
        Selection::QualityHigh
    );

    // Verify typed error values implement std::error::Error.
    fn assert_error<E: std::error::Error + std::fmt::Debug + std::fmt::Display>(_: &E) {}
    assert_error(&"bogus".parse::<ResampleMode>().unwrap_err());
    assert_error(&"bogus".parse::<ColormapName>().unwrap_err());
    assert_error(&"bogus".parse::<OutputFormat>().unwrap_err());
    assert_error(&"bogus".parse::<Selection>().unwrap_err());
}

#[test]
fn debug_and_default_on_kernel_handles() {
    let lut_dbg = format!("{:?}", ColormapName::Viridis.lut());
    assert!(lut_dbg.contains("ColormapLut"));

    let blocks = [None];
    let src = BandSource::new(256, 256, 256, 256, 0, 0, 1, 1, &blocks);
    let src_dbg = format!("{src:?}");
    assert!(src_dbg.contains("BandSource"));
    assert!(src_dbg.contains("ifd_w: 256"));

    #[cfg(feature = "expr-vm")]
    assert_eq!(
        crate::expr_vm::CompileOptions::default(),
        crate::expr_vm::CompileOptions::new()
    );

    let sb = SingleBandStyle::default()
        .rescale(-1.0, 1.0)
        .colormap(ColormapName::Viridis)
        .resample(ResampleMode::Cubic)
        .format(OutputFormat::Webp {
            quality: Some(80.0),
        });
    assert_eq!(sb.rescale_min, -1.0);
    assert_eq!(sb.rescale_max, 1.0);
    assert_eq!(sb.colormap, ColormapName::Viridis);
    assert_eq!(sb.resample, ResampleMode::Cubic);
    assert_eq!(
        sb.format,
        OutputFormat::Webp {
            quality: Some(80.0)
        }
    );

    let rgb = RgbStyle::default()
        .rescale(0.0, 3000.0)
        .resample(ResampleMode::Lanczos)
        .format(OutputFormat::Jpeg { quality: 90 });
    assert_eq!(rgb.rescale_min, [0.0; 3]);
    assert_eq!(rgb.rescale_max, [3000.0; 3]);
    assert_eq!(rgb.resample, ResampleMode::Lanczos);
    assert_eq!(rgb.format, OutputFormat::Jpeg { quality: 90 });
}
