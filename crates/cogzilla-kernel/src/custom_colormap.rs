//! A request's custom colormap plus how pixel values become colormap keys.
//!
//! [`cmaps::CustomColormap`] only maps keys to colours; whether a pixel value is used as the
//! key directly or first rescaled into `0..=255` is a TiTiler request property (an explicit
//! `rescale=` switches classified rasters from raw class lookup to rescaled lookup), so it lives
//! here, next to the map.

use cmaps::{ColormapError, ColormapErrorKind, ColormapView, CustomColormap, JsonKind, Rescale};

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
            ColormapKeys::Rescaled => {
                self.rescaled(v, Rescale::new(f64::from(min), f64::from(max)))
            }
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
        let x = if v != min && 255.0 / (v - min) == inv_range {
            255.0
        } else {
            ((f64::from(v) - f64::from(min)) * f64::from(inv_range)).clamp(0.0, 255.0)
        };
        self.byte_key(x)
    }

    #[inline]
    fn rescaled(&self, v: f32, rescale: Rescale) -> [u8; 4] {
        if self.discrete {
            self.map.color_at(f64::from(rescale.to_index(f64::from(v))))
        } else {
            self.map.color_at(rescale.to_byte(f64::from(v)))
        }
    }

    /// Colour for an already-rescaled key `x` in `0.0..=255.0` (or NaN).
    #[inline]
    fn byte_key(&self, x: f64) -> [u8; 4] {
        if self.discrete {
            // Truncate like a `uint8` cast (NaN -> 0).
            self.map.color_at(f64::from(x as u8))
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
        let classes = CustomColormap::discrete([(127, [5, 5, 5, 255])]).unwrap();
        let lookup = CustomColormapLookup::new(classes, ColormapKeys::Rescaled);
        assert_eq!(lookup.color(500.0, 0.0, 1000.0), [5, 5, 5, 255]);
        assert_eq!(
            lookup.color_scaled(500.0, 0.0, 255.0 / 1000.0),
            [5, 5, 5, 255]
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
}
