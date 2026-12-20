//! A request's custom colormap plus how pixel values become colormap keys.
//!
//! [`cmaps::CustomColormap`] only maps keys to colours; whether a pixel value is used as the
//! key directly or first rescaled into `0..=255` is a TiTiler request property (an explicit
//! `rescale=` switches classified rasters from raw class lookup to rescaled lookup), so it lives
//! here, next to the map.

use cmaps::{
    ColormapError, ColormapErrorKind, ColormapSpace, ColormapView, CustomColormap, JsonKind,
    Rescale,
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
    /// Discrete maps take the truncated rescaled byte; ramps and intervals the unrounded one.
    discrete: bool,
}

impl CustomColormapLookup {
    /// Pair `map` with how pixel values become its keys.
    pub fn new(map: CustomColormap, keys: ColormapKeys) -> Self {
        let discrete = matches!(map.view(), ColormapView::Discrete { .. });
        Self {
            map,
            keys,
            discrete,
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
        match self.keys {
            ColormapKeys::Raw => self.map.color_at(f64::from(v)),
            // Not `color_at_rescaled`: since cmaps 0.3 its discrete lookup rounds to the
            // nearest byte, where rio-tiler (and cogzilla's named and pgSTAC discrete/interval
            // colormaps) truncate.
            ColormapKeys::Rescaled if self.discrete => {
                if v.is_nan() {
                    return [0; 4];
                }
                self.byte_key(Rescale::new(f64::from(min), f64::from(max)).to_byte(f64::from(v)))
            }
            ColormapKeys::Rescaled => self
                .map
                .color_at_rescaled(f64::from(v), Rescale::new(f64::from(min), f64::from(max))),
        }
    }

    /// [`Self::color`] for callers holding a reciprocal scale `inv_range = 255 / (max - min)`
    /// instead of the upper endpoint. A value whose own reciprocal span rounds to
    /// `inv_range` is the upper endpoint and maps to `255`.
    #[inline]
    pub fn color_scaled(&self, v: f32, min: f32, inv_range: f32) -> [u8; 4] {
        if self.keys == ColormapKeys::Raw {
            return self.map.color_at(f64::from(v));
        }
        if v.is_nan() {
            return [0; 4];
        }
        let x = if v != min && 255.0 / (v - min) == inv_range {
            255.0
        } else {
            ((f64::from(v) - f64::from(min)) * f64::from(inv_range)).clamp(0.0, 255.0)
        };
        self.byte_key(x)
    }

    /// Colour for an already-rescaled finite key `x` in `0.0..=255.0`.
    #[inline]
    fn byte_key(&self, x: f64) -> [u8; 4] {
        if self.discrete {
            // Index the dense table directly (keys 0..=255 always map to dense), truncating
            // like a `uint8` cast.
            match self.map.view() {
                ColormapView::Discrete { dense, .. } => dense.rgba_at(x as u8),
                _ => self.map.color_at(f64::from(x as u8)),
            }
        } else {
            self.map.color_at(x)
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
        assert_eq!(lookup.color_scaled(7.0, 0.0, 255.0), [9, 9, 9, 255]);
        assert_eq!(lookup.color(7.5, 0.0, 1.0), [0; 4], "fractional class key");
    }

    #[test]
    fn rescaled_discrete_keys_truncate_and_ramps_do_not() {
        let classes =
            CustomColormap::discrete([(127, [5, 5, 5, 255]), (128, [1, 1, 1, 255])]).unwrap();
        let lookup = CustomColormapLookup::new(classes, ColormapKeys::Rescaled);
        assert_eq!(lookup.color(500.0, 0.0, 1000.0), [5, 5, 5, 255]);
        assert_eq!(lookup.color(503.0, 0.0, 1000.0), [1, 1, 1, 255]);
        assert_eq!(
            lookup.color_scaled(500.0, 0.0, 255.0 / 1000.0),
            [5, 5, 5, 255]
        );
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
        assert_eq!(
            with_zero.color_scaled(f32::NAN, 0.0, 255.0 / 1000.0),
            [0; 4]
        );

        let lookup = CustomColormapLookup::new(ramp(), ColormapKeys::Rescaled);
        assert_eq!(lookup.color(500.0, 0.0, 1000.0), [128, 128, 128, 255]);
        assert_eq!(lookup.color(2000.0, 0.0, 1000.0), [255; 4]);
        assert_eq!(
            lookup.color(5.0, 5.0, 5.0),
            [0, 0, 0, 255],
            "empty range -> key 0"
        );
        assert_eq!(lookup.color_scaled(1000.0, 0.0, 255.0 / 1000.0), [255; 4]);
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
