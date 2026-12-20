//! A request's custom colormap plus how pixel values become colormap keys.
//!
//! [`cmaps::CustomColormap`] only maps keys to colours; whether a pixel value is used as the
//! key directly or first rescaled into `0..=255` is a TiTiler request property (an explicit
//! `rescale=` switches classified rasters from raw class lookup to rescaled lookup), so it lives
//! here, next to the map.

use cmaps::{
    ColormapError, ColormapErrorKind, ColormapSpace, ColormapView, CustomColormap, JsonKind,
    Rescale, Rounding,
};

/// How pixel values are turned into [`CustomColormap`] keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColormapKeys {
    /// The raw pixel value is the key (no explicit `rescale`: classified rasters, TIFF palettes).
    Raw,
    /// The value is rescaled from the request's range into `0..=255` first; discrete maps
    /// take the truncated byte, as rio-tiler casts to `uint8`.
    Rescaled,
}

impl ColormapKeys {
    /// [`Self::Rescaled`] when the request supplied an explicit `rescale`, else [`Self::Raw`].
    pub fn from_rescale_explicit(rescale_explicit: bool) -> Self {
        if rescale_explicit {
            Self::Rescaled
        } else {
            Self::Raw
        }
    }
}

/// A [`CustomColormap`] together with its [`ColormapKeys`] mode.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomColormapLookup {
    map: CustomColormap,
    keys: ColormapKeys,
    /// TiTiler rescales into a `uint8` array before `apply_cmap`, so class and interval maps
    /// look up the truncated byte; linear ramps keep their continuous lookup.
    rounding: Rounding,
    /// For class and interval maps under rescaled keys, the colour of each truncated byte
    /// `0..=255`, so [`Self::color`] costs one index per pixel.
    bytes: Option<Box<[[u8; 4]; 256]>>,
}

impl CustomColormapLookup {
    /// Pair `map` with how pixel values become its keys.
    pub fn new(map: CustomColormap, keys: ColormapKeys) -> Self {
        let rounding = if matches!(map.view(), ColormapView::Linear { .. }) {
            Rounding::Nearest
        } else {
            Rounding::Truncate
        };
        let bytes = (keys == ColormapKeys::Rescaled && rounding == Rounding::Truncate)
            .then(|| Box::new(std::array::from_fn(|i| map.color_at(i as f64))));
        Self {
            map,
            keys,
            rounding,
            bytes,
        }
    }

    /// Raw-keyed discrete map from an embedded palette (TIFF `ColorMap` tag): entry `i` is
    /// pixel value `i`.
    pub fn from_rgba_palette(entries: &[[u8; 4]]) -> Self {
        Self::new(
            CustomColormap::from_rgba_palette(entries),
            ColormapKeys::Raw,
        )
    }

    /// Build a continuous 256-entry RGBA LUT colormap (like built-in [`cmaps::ColormapName`] ramps).
    ///
    /// Uses rescaled `[min, max] -> 0..=255` lookup ([`ColormapKeys::Rescaled`]).
    pub fn from_rgba_lut(entries: &[[u8; 4]; 256]) -> Self {
        Self::new(
            CustomColormap::from_rgba_palette(entries),
            ColormapKeys::Rescaled,
        )
    }

    /// Sample this colormap across `0..=255` into a 256-entry `[r, g, b, a]` lookup table
    /// (useful for `/colorMaps/{id}` JSON and legend rendering).
    pub fn to_rgba_lut(&self) -> [[u8; 4]; 256] {
        let mut out = [[0u8; 4]; 256];
        match self.map.view() {
            ColormapView::Discrete { dense, .. } => {
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = dense.rgba_at(i as u8);
                }
            }
            _ => {
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.color(i as f32, 0.0, 255.0);
                }
            }
        }
        out
    }

    /// Return a copy of this colormap using `space` for linear ramp interpolation.
    ///
    /// Discrete and interval colormaps are returned unchanged.
    pub fn with_space(self, space: ColormapSpace) -> Self {
        match self.map.view() {
            ColormapView::Linear { stops, space: cur } if cur != space => {
                if let Ok(rebuilt) = CustomColormap::linear(stops.iter().copied(), space) {
                    Self::new(rebuilt, self.keys)
                } else {
                    self
                }
            }
            _ => self,
        }
    }

    /// Parse a TiTiler custom JSON colormap (`kind` decides what an object is). Empty `{}` /
    /// `[]` is `Ok(None)` — TiTiler's "no colormap"; malformed JSON or entries are `Err`.
    pub fn from_json(
        json: &str,
        kind: JsonKind,
        keys: ColormapKeys,
    ) -> Result<Option<Self>, ColormapError> {
        match CustomColormap::from_json(json, kind) {
            Ok(map) => Ok(Some(Self::new(map, keys))),
            Err(e) if e.kind() == ColormapErrorKind::Empty => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The colormap.
    pub fn map(&self) -> &CustomColormap {
        &self.map
    }

    /// How pixel values become keys.
    pub fn keys(&self) -> ColormapKeys {
        self.keys
    }

    /// Colour of pixel value `v`, rescaled from `[min, max]` unless the keys are
    /// [`ColormapKeys::Raw`]. An empty range (`min == max`) maps every value to key `0`.
    #[inline]
    pub fn color(&self, v: f32, min: f32, max: f32) -> [u8; 4] {
        let rescale = Rescale::new(f64::from(min), f64::from(max));
        match (self.keys, &self.bytes) {
            (ColormapKeys::Raw, _) => self.map.color_at(f64::from(v)),
            (ColormapKeys::Rescaled, Some(bytes)) => {
                if v.is_nan() {
                    return [0; 4];
                }
                let byte = rescale
                    .with_rounding(Rounding::Truncate)
                    .to_index(f64::from(v));
                bytes[usize::from(byte)]
            }
            (ColormapKeys::Rescaled, None) => self.map.color_at_rescaled(f64::from(v), rescale),
        }
    }

    /// [`Self::color`] for every value of `src`, written to `dst`, with the map's dispatch done
    /// once for the slice: use it for whole planes.
    ///
    /// # Panics
    ///
    /// Panics if `src.len() != dst.len()`.
    pub fn colors_into(&self, src: &[f32], min: f32, max: f32, dst: &mut [[u8; 4]]) {
        match self.keys {
            ColormapKeys::Raw => self.map.apply_f32(src, dst),
            ColormapKeys::Rescaled => self.map.apply_f32_rescaled(
                src,
                Rescale::new(f64::from(min), f64::from(max)).with_rounding(self.rounding),
                dst,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmaps::ColormapSpace;

    fn ramp() -> CustomColormap {
        CustomColormap::linear(
            [(0.0, [0, 0, 0, 255]), (255.0, [255, 255, 255, 255])],
            ColormapSpace::Srgb,
        )
        .unwrap()
    }

    #[test]
    fn raw_keys_ignore_the_rescale_range() {
        let classes =
            CustomColormap::discrete([(300, [1, 2, 3, 255]), (7, [9, 9, 9, 255])]).unwrap();
        let lookup = CustomColormapLookup::new(classes, ColormapKeys::Raw);
        assert_eq!(lookup.color(300.0, 0.0, 1.0), [1, 2, 3, 255]);
        assert_eq!(lookup.color(7.0, 0.0, 255.0), [9, 9, 9, 255]);
        assert_eq!(lookup.color(7.5, 0.0, 1.0), [0; 4], "fractional class key");
    }

    #[test]
    fn rescaled_class_and_interval_keys_truncate_and_ramps_do_not() {
        let classes =
            CustomColormap::discrete([(127, [5, 5, 5, 255]), (128, [1, 1, 1, 255])]).unwrap();
        let lookup = CustomColormapLookup::new(classes, ColormapKeys::Rescaled);
        assert_eq!(lookup.color(500.0, 0.0, 1000.0), [5, 5, 5, 255]);
        assert_eq!(lookup.color(503.0, 0.0, 1000.0), [1, 1, 1, 255]);
        // 501.9 rescales to byte 127.98, which TiTiler's uint8 cast puts in [127, 128).
        let spans = CustomColormap::intervals([
            (0.0, 127.5, [5, 5, 5, 255]),
            (127.5, 256.0, [1, 1, 1, 255]),
        ])
        .unwrap();
        let spans = CustomColormapLookup::new(spans, ColormapKeys::Rescaled);
        assert_eq!(spans.color(501.9, 0.0, 1000.0), [5, 5, 5, 255]);
        // NaN stays transparent across normal and degenerate ranges, matching cmaps 0.3.
        let with_zero = CustomColormap::discrete([
            (0, [9, 9, 9, 255]),
            (127, [5, 5, 5, 255]),
            (128, [1, 1, 1, 255]),
        ])
        .unwrap();
        let with_zero = CustomColormapLookup::new(with_zero, ColormapKeys::Rescaled);
        assert_eq!(with_zero.color(f32::NAN, 0.0, 1000.0), [0; 4]);
        assert_eq!(with_zero.color(f32::NAN, 5.0, 5.0), [0; 4]);

        let lookup = CustomColormapLookup::new(ramp(), ColormapKeys::Rescaled);
        assert_eq!(lookup.color(500.0, 0.0, 1000.0), [128, 128, 128, 255]);
        assert_eq!(lookup.color(2000.0, 0.0, 1000.0), [255; 4]);
        assert_eq!(
            lookup.color(5.0, 5.0, 5.0),
            [0, 0, 0, 255],
            "empty range -> key 0"
        );
        assert_eq!(lookup.color(1000.0, 0.0, 1000.0), [255; 4]);
    }

    #[test]
    fn from_json_treats_empty_documents_as_no_colormap() {
        for empty in ["{}", "[]"] {
            assert!(
                CustomColormapLookup::from_json(empty, JsonKind::Discrete, ColormapKeys::Raw)
                    .unwrap()
                    .is_none()
            );
        }
        assert!(
            CustomColormapLookup::from_json("{", JsonKind::Discrete, ColormapKeys::Raw).is_err()
        );
        let lookup = CustomColormapLookup::from_json(
            r##"{"3": "#f00"}"##,
            JsonKind::Discrete,
            ColormapKeys::Raw,
        )
        .unwrap()
        .unwrap();
        assert_eq!(lookup.color(3.0, 0.0, 1.0), [255, 0, 0, 255]);
    }

    #[test]
    fn rgba_lut_round_trips_and_rescales() {
        let mut entries = [[0u8; 4]; 256];
        for (i, dst) in entries.iter_mut().enumerate() {
            *dst = [i as u8, 255 - i as u8, 64, 255];
        }
        let lookup = CustomColormapLookup::from_rgba_lut(&entries);
        assert_eq!(lookup.keys(), ColormapKeys::Rescaled);
        assert_eq!(lookup.to_rgba_lut(), entries);
        // Rescaled lookup: 50.0 in [0, 100] -> index 127
        assert_eq!(lookup.color(50.0, 0.0, 100.0), entries[127]);

        // Linear ramp to_rgba_lut + with_space
        let lin = CustomColormapLookup::new(ramp(), ColormapKeys::Rescaled);
        let lin_lut = lin.to_rgba_lut();
        assert_eq!(lin_lut[0], [0, 0, 0, 255]);
        assert_eq!(lin_lut[255], [255, 255, 255, 255]);
        let oklab = lin.with_space(ColormapSpace::Oklab);
        assert!(matches!(
            oklab.map().view(),
            ColormapView::Linear {
                space: ColormapSpace::Oklab,
                ..
            }
        ));
    }
}
