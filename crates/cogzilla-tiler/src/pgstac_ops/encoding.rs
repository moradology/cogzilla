//! Encoding, colormap, and band-painting helpers for pgSTAC mosaics.

use cogzilla_kernel::pixel_selection::Selected;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap};
use serde_json::Value;

use crate::cog::BandRequest;
use crate::error::TilerError;
use crate::style::paint::Paint;

#[cfg(feature = "server-compat")]
pub use crate::encode::{GEOTIFF_CONTENT_TYPE, as_geotiff, encode_picture};
#[cfg(not(feature = "server-compat"))]
pub(crate) use crate::encode::{GEOTIFF_CONTENT_TYPE, as_geotiff, encode_picture};
pub use crate::encode::{
    grey_png, npy_array, npy_as_geotiff, png_of_16_bits, rgba_to_npy_u8,
};
pub use crate::style::paint::{formula_levels, rescale_byte};

/// The most intervals a colour map may have: each pixel is tried against them all.
pub const MAX_COLORMAP_INTERVALS: usize = 256;

/// A colour map given in the request as JSON, read the way rio-tiler applies one.
#[derive(Debug)]
pub struct MosaicColormap {
    pub map: CustomColormap,
    pub every_byte: bool,
}

impl MosaicColormap {
    /// `None` for a map with nothing in it, which TiTiler takes as no map at all.
    pub fn parse(json: &str) -> Result<Option<Self>, TilerError> {
        let given: Value = serde_json::from_str(json)
            .map_err(|e| TilerError::BadRequest(format!("invalid colormap JSON: {e}")))?;
        let every_byte = match &given {
            Value::Object(classes) if classes.is_empty() => return Ok(None),
            Value::Array(spans) if spans.is_empty() => return Ok(None),
            Value::Array(spans) if spans.len() > MAX_COLORMAP_INTERVALS => {
                return Err(TilerError::BadRequest(format!(
                    "a colormap takes at most {MAX_COLORMAP_INTERVALS} intervals"
                )));
            }
            Value::Object(classes) => classes.len() == 256 && (0..256).all(|k| classes.contains_key(&k.to_string())),
            _ => false,
        };
        let Some(map) = CustomColormap::parse_opt(json, false, false).map_err(TilerError::BadRequest)? else {
            return Ok(None);
        };
        Ok(Some(Self { map, every_byte }))
    }

    /// The colour of a value, with the range `rescale` gave when it gave one.
    pub fn colour(&self, v: f32, scaled: Option<(f32, f32)>) -> [u8; 4] {
        const NOTHING: [u8; 4] = [0; 4];
        match &self.map {
            CustomColormap::Discrete { lut, extra, .. } => {
                let key = match scaled {
                    Some((min, max)) => i64::from(rescale_byte(v, min, max)),
                    None if self.every_byte => (v.trunc() as i64).rem_euclid(256),
                    None if v.fract() == 0.0 => v as i64,
                    None => return NOTHING,
                };
                match usize::try_from(key) {
                    Ok(byte) if byte < 256 => lut.rgba_u32[byte].to_le_bytes(),
                    _ => extra.get(&key).copied().unwrap_or(NOTHING),
                }
            }
            CustomColormap::Intervals { intervals: spans, .. } => {
                let x = scaled.map_or(v, |(min, max)| f32::from(rescale_byte(v, min, max)));
                spans.iter().rev().find(|(low, high, _)| x >= *low && x < *high).map_or(NOTHING, |span| span.2)
            }
            CustomColormap::Linear { .. } => NOTHING,
        }
    }
}

/// A colour formula on one band under a colour map, for a picture the renderer draws.
#[derive(Debug)]
pub struct MapAfterFormula {
    pub levels: [u8; 256],
    pub colormap: ColormapName,
}

impl MapAfterFormula {
    /// Takes the colour map out of `bands`, when they are one band under a map that is not grey.
    pub fn take(formula: &ColorFormula, bands: &mut BandRequest) -> Option<Self> {
        let colormap = match bands {
            BandRequest::Single { colormap, .. }
            | BandRequest::Complex { colormap, .. }
            | BandRequest::ComplexCoherence { colormap, .. }
            | BandRequest::Spectral { colormap, .. }
            | BandRequest::CustomExpr { colormap, .. } => colormap,
            BandRequest::Dem { algorithm, colormap, .. } if !algorithm.is_colorized_rgba() => colormap,
            BandRequest::Speckle { post, bands_1based, colormap, .. }
                if !matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                    && (post.is_some() || bands_1based.len() < 3) =>
            {
                colormap
            }
            _ => return None,
        };
        if *colormap == ColormapName::Grayscale {
            return None;
        }
        let taken = std::mem::replace(colormap, ColormapName::Grayscale);
        Some(Self { levels: formula_levels(formula), colormap: taken })
    }

    /// The grey picture as the coloured one.
    pub fn colour(&self, rgba: &mut [u8]) {
        let lut = self.colormap.lut();
        for px in rgba.chunks_exact_mut(4) {
            if px[3] != 0 {
                let level = self.levels[usize::from(px[0])];
                px[..3].copy_from_slice(&lut.rgb[usize::from(level)]);
            }
        }
    }
}

/// Whether the bands are one band's values shown in grey.
pub fn one_grey_band(bands: &BandRequest) -> bool {
    matches!(
        bands,
        BandRequest::Single { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Complex { colormap: ColormapName::Grayscale, .. }
            | BandRequest::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Spectral { colormap: ColormapName::Grayscale, .. }
            | BandRequest::CustomExpr { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Speckle { post: None, colormap: ColormapName::Grayscale, .. }
            | BandRequest::Speckle { post: Some(cogzilla_kernel::SpectralExpr::Db), colormap: ColormapName::Grayscale, .. }
    ) || matches!(
        bands,
        BandRequest::Dem { algorithm, colormap: ColormapName::Grayscale, .. } if !algorithm.is_colorized_rgba()
    )
}

/// Colours for the bands a mosaic of planes leaves, as TiTiler encodes them.
pub fn paint_bands(
    selected: &Selected,
    pixels: usize,
    rescale: &[(f32, f32)],
    default: (f32, f32),
    colormap: ColormapName,
    custom: Option<&MosaicColormap>,
    before_map: Option<&ColorFormula>,
) -> Result<Vec<u8>, usize> {
    let range = |band: usize| match rescale {
        [] => default,
        several if several.len() == selected.bands => several[band],
        several => several[0],
    };
    match selected.bands {
        1 => {
            let (min, max) = range(0);
            let levels = before_map.map(formula_levels);
            let Some(custom) = custom else {
                let paint = Paint::Gray { min, max, colormap };
                return Ok(match &levels {
                    Some(lv) => paint.rgba_through(selected, pixels, lv),
                    None => paint.rgba(selected, pixels),
                });
            };
            let scaled = (!rescale.is_empty()).then_some((min, max));
            let mut out = vec![0u8; pixels * 4];
            for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                if !v.is_nan() {
                    px.copy_from_slice(&match &levels {
                        Some(lv) => custom.colour(f32::from(lv[usize::from(rescale_byte(*v, min, max))]), Some((0.0, 255.0))),
                        None => custom.colour(*v, scaled),
                    });
                }
            }
            Ok(out)
        }
        3 => {
            let (r, g, b) = (range(0), range(1), range(2));
            Ok(Paint::Rgb { min: [r.0, g.0, b.0], max: [r.1, g.1, b.1] }.rgba(selected, pixels))
        }
        2 => {
            let byte = |v: f32, (min, max): (f32, f32)| if v.is_nan() { 0 } else { rescale_byte(v, min, max) };
            let mut out = vec![255u8; pixels * 4];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let (a, b) = (selected.values[i], selected.values[pixels + i]);
                px[0] = byte(a, range(0));
                px[1] = byte(b, range(1));
                px[2] = if a.is_nan() && b.is_nan() { 0 } else { 255 };
            }
            Ok(out)
        }
        other => Err(other),
    }
}

pub use cogzilla_raster::text::python_float;

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::{ColorFormula, ColormapName, DemAlgorithm, SpectralExpr};
    use cogzilla_raster::SpeckleAlgorithm;

    #[test]
    fn mosaic_colormap_parse_handles_empty_invalid_overflow_and_every_byte() {
        assert!(MosaicColormap::parse("{not valid json").is_err());
        assert!(MosaicColormap::parse("{}").unwrap().is_none());
        assert!(MosaicColormap::parse("[]").unwrap().is_none());

        // > MAX_COLORMAP_INTERVALS intervals must be rejected.
        let too_many: Vec<serde_json::Value> = (0..=MAX_COLORMAP_INTERVALS)
            .map(|i| serde_json::json!([[i, i + 1], [1, 2, 3, 255]]))
            .collect();
        let err = MosaicColormap::parse(&serde_json::to_string(&too_many).unwrap()).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Sparse discrete object: every_byte is false.
        let sparse = MosaicColormap::parse(r#"{"1": [10, 20, 30, 255], "300": [40, 50, 60, 255]}"#)
            .unwrap()
            .expect("sparse colormap");
        assert!(!sparse.every_byte);

        // Full 0..256 discrete object: every_byte is true.
        let mut full_obj = serde_json::Map::new();
        for k in 0..256u16 {
            full_obj.insert(k.to_string(), serde_json::json!([k, 0, 255 - k, 255]));
        }
        let full = MosaicColormap::parse(&serde_json::Value::Object(full_obj).to_string())
            .unwrap()
            .expect("full byte colormap");
        assert!(full.every_byte);
    }

    #[test]
    fn mosaic_colormap_colour_discrete_and_intervals() {
        // Sparse discrete: integer <256, integer >=256 (extra), fractional -> NOTHING, scaled.
        let sparse = MosaicColormap::parse(r#"{"1": [10, 20, 30, 255], "300": [40, 50, 60, 255], "255": [7, 8, 9, 255]}"#)
            .unwrap()
            .unwrap();
        assert_eq!(sparse.colour(1.0, None), [10, 20, 30, 255]);
        assert_eq!(sparse.colour(300.0, None), [40, 50, 60, 255]);
        assert_eq!(sparse.colour(1.5, None), [0, 0, 0, 0]);
        assert_eq!(sparse.colour(999.0, None), [0, 0, 0, 0]);
        // Scaled maps 100.0 in (0.0, 100.0) -> byte 255 -> [7, 8, 9, 255].
        assert_eq!(sparse.colour(100.0, Some((0.0, 100.0))), [7, 8, 9, 255]);

        // Full 256-entry discrete wraps with rem_euclid(256) when unscaled.
        let mut full_obj = serde_json::Map::new();
        for k in 0..256u16 {
            full_obj.insert(k.to_string(), serde_json::json!([k, 1, 2, 255]));
        }
        let full = MosaicColormap::parse(&serde_json::Value::Object(full_obj).to_string())
            .unwrap()
            .unwrap();
        assert_eq!(full.colour(257.9, None), [1, 1, 2, 255]);
        assert_eq!(full.colour(-1.0, None), [255, 1, 2, 255]);

        // Intervals: half-open [low, high), overlapping picks the last matching span.
        let intervals = MosaicColormap::parse(
            r#"[[[0, 10], [255, 0, 0, 255]], [[5, 20], [0, 255, 0, 255]]]"#,
        )
        .unwrap()
        .unwrap();
        assert!(!intervals.every_byte);
        assert_eq!(intervals.colour(2.0, None), [255, 0, 0, 255]);
        assert_eq!(intervals.colour(7.0, None), [0, 255, 0, 255]);
        assert_eq!(intervals.colour(20.0, None), [0, 0, 0, 0]);
        assert_eq!(intervals.colour(-1.0, None), [0, 0, 0, 0]);
        // Scaled interval lookup: 0.0 in (0.0, 255.0) -> 0.0 -> [255, 0, 0, 255].
        assert_eq!(intervals.colour(0.0, Some((0.0, 255.0))), [255, 0, 0, 255]);
    }

    #[test]
    fn map_after_formula_take_and_colour_and_one_grey_band() {
        let formula = ColorFormula::parse("gamma rgb 2").unwrap();

        // Single Grayscale -> None; one_grey_band -> true.
        let mut single_grey = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        assert!(one_grey_band(&single_grey));
        assert!(MapAfterFormula::take(&formula, &mut single_grey).is_none());

        // Single Viridis -> Some, mutates colormap to Grayscale.
        let mut single_viridis = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Viridis,
        };
        assert!(!one_grey_band(&single_viridis));
        let maf = MapAfterFormula::take(&formula, &mut single_viridis).expect("take viridis");
        assert!(one_grey_band(&single_viridis));
        assert_eq!(maf.colormap, ColormapName::Viridis);

        // Apply colour: opaque pixel maps through levels + LUT; transparent pixel untouched.
        let mut rgba = vec![128, 128, 128, 255, 99, 88, 77, 0];
        maf.colour(&mut rgba);
        let expected_level = maf.levels[128];
        let expected_rgb = ColormapName::Viridis.lut().rgb[usize::from(expected_level)];
        assert_eq!(&rgba[0..4], &[expected_rgb[0], expected_rgb[1], expected_rgb[2], 255]);
        assert_eq!(&rgba[4..8], &[99, 88, 77, 0]);

        // RGB -> None and not one_grey_band.
        let mut rgb = BandRequest::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        assert!(!one_grey_band(&rgb));
        assert!(MapAfterFormula::take(&formula, &mut rgb).is_none());

        // DEM: non-colorized (Slope) vs colorized RGBA (Terrarium).
        let mut dem_slope = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Plasma,
            math: None,
        };
        assert!(MapAfterFormula::take(&formula, &mut dem_slope).is_some());
        assert!(one_grey_band(&dem_slope));

        let mut dem_terrarium = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium { nodata_height: None },
            rescale: (0.0, 1.0),
            colormap: ColormapName::Plasma,
            math: None,
        };
        assert!(MapAfterFormula::take(&formula, &mut dem_terrarium).is_none());
        assert!(!one_grey_band(&BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium { nodata_height: None },
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
            math: None,
        }));

        // Speckle: SarRgb -> None; 3 bands post=None -> None; 1 band post=Db -> Some.
        let lee = SpeckleAlgorithm::Lee { window: 3, looks: 1.0, to_db: false };
        let mut speckle_sar = BandRequest::Speckle {
            bands_1based: vec![1, 2],
            algorithm: lee,
            post: Some(SpectralExpr::SarRgb),
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Viridis,
        };
        assert!(MapAfterFormula::take(&formula, &mut speckle_sar).is_none());

        let mut speckle_3 = BandRequest::Speckle {
            bands_1based: vec![1, 2, 3],
            algorithm: lee,
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
            colormap: ColormapName::Viridis,
        };
        assert!(MapAfterFormula::take(&formula, &mut speckle_3).is_none());

        let mut speckle_1 = BandRequest::Speckle {
            bands_1based: vec![1],
            algorithm: lee,
            post: Some(SpectralExpr::Db),
            rescale_min: [-20.0; 3],
            rescale_max: [0.0; 3],
            colormap: ColormapName::Viridis,
        };
        assert!(MapAfterFormula::take(&formula, &mut speckle_1).is_some());
        assert!(one_grey_band(&speckle_1));
    }

    #[test]
    fn paint_bands_covers_one_two_three_and_invalid_band_counts() {
        let formula = ColorFormula::parse("gamma rgb 2").unwrap();

        // 1-band without custom colormap (with and without formula).
        let sel1 = Selected {
            values: vec![0.0, 127.5, f32::NAN],
            bands: 1,
        };
        let rgba_gray =
            paint_bands(&sel1, 3, &[(0.0, 255.0)], (0.0, 1.0), ColormapName::Grayscale, None, None)
                .unwrap();
        assert_eq!(rgba_gray.len(), 12);
        assert_eq!(&rgba_gray[0..4], &[0, 0, 0, 255]);
        assert_eq!(rgba_gray[11], 0); // NaN -> transparent

        let rgba_formula = paint_bands(
            &sel1,
            3,
            &[(0.0, 255.0)],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None,
            Some(&formula),
        )
        .unwrap();
        assert_ne!(rgba_formula[4], rgba_gray[4]);

        // 1-band with custom colormap (unscaled, with NaN staying transparent).
        let custom = MosaicColormap::parse(r#"{"0": [1, 2, 3, 255], "128": [4, 5, 6, 255]}"#)
            .unwrap()
            .unwrap();
        let sel_custom = Selected {
            values: vec![0.0, 128.0, f32::NAN],
            bands: 1,
        };
        let rgba_custom = paint_bands(
            &sel_custom,
            3,
            &[],
            (0.0, 255.0),
            ColormapName::Grayscale,
            Some(&custom),
            None,
        )
        .unwrap();
        assert_eq!(&rgba_custom[0..4], &[1, 2, 3, 255]);
        assert_eq!(&rgba_custom[4..8], &[4, 5, 6, 255]);
        assert_eq!(&rgba_custom[8..12], &[0, 0, 0, 0]);

        // 1-band with custom colormap + before_map formula.
        let custom_all = MosaicColormap::parse(r#"{"0": [9, 9, 9, 255], "255": [200, 100, 50, 255]}"#)
            .unwrap()
            .unwrap();
        let sel_cf = Selected {
            values: vec![0.0, 255.0],
            bands: 1,
        };
        let rgba_cf = paint_bands(
            &sel_cf,
            2,
            &[(0.0, 255.0)],
            (0.0, 255.0),
            ColormapName::Grayscale,
            Some(&custom_all),
            Some(&formula),
        )
        .unwrap();
        assert_eq!(&rgba_cf[0..4], &[9, 9, 9, 255]);
        assert_eq!(&rgba_cf[4..8], &[200, 100, 50, 255]);

        // 2-band encoding: [b0, b1, valid?255:0, 255].
        let sel2 = Selected {
            // band 0: [0.0, 255.0, NaN], band 1: [255.0, NaN, NaN]
            values: vec![0.0, 255.0, f32::NAN, 255.0, f32::NAN, f32::NAN],
            bands: 2,
        };
        let rgba2 = paint_bands(
            &sel2,
            3,
            &[(0.0, 255.0)],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None,
            None,
        )
        .unwrap();
        assert_eq!(&rgba2[0..4], &[0, 255, 255, 255]);
        assert_eq!(&rgba2[4..8], &[255, 0, 255, 255]);
        assert_eq!(&rgba2[8..12], &[0, 0, 0, 255]);

        // 3-band RGB with per-band rescale.
        let sel3 = Selected {
            values: vec![10.0, 50.0, 100.0],
            bands: 3,
        };
        let rgba3 = paint_bands(
            &sel3,
            1,
            &[(0.0, 10.0), (0.0, 100.0), (0.0, 100.0)],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rgba3[0], 255);
        assert!((i16::from(rgba3[1]) - 128).abs() <= 1);
        assert_eq!(rgba3[2], 255);
        assert_eq!(rgba3[3], 255);

        // Unsupported band count returns Err(count).
        let sel4 = Selected {
            values: vec![0.0; 4],
            bands: 4,
        };
        assert_eq!(
            paint_bands(&sel4, 1, &[], (0.0, 1.0), ColormapName::Grayscale, None, None),
            Err(4)
        );
    }
}
