//! Checked destination raster grid state machine (SM-2: `ValidatedGrid` / `NorthUp`).
//!
//! `GeoBox` has public fields so callers can construct arbitrary structs directly.
//! [`ValidatedGrid`] is the single entry witness proving non-zero dimensions, finite invertible
//! affine, and non-overflowing pixel count, and explicitly classifies whether the grid is
//! north-up axis-aligned ([`NorthUp`]) or general (south-up, flipped, rotated, or sheared).

use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::Affine2D;
use cogzilla_tms::GeoBox;

use crate::error::TilerError;

/// Request sizing inputs for [`TargetGrid::plan`] (#3303).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizingSpec {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub max_size: crate::MaxSize,
}

/// Resolved output grid and halo-expanded acquisition window for a single render request (#3303).
#[derive(Debug, Clone, PartialEq)]
pub struct TargetGrid {
    pub output: GeoBox,
    pub acquisition: GeoBox,
    pub halo_px: u32,
}

impl TargetGrid {
    /// Plan a validated north-up destination [`GeoBox`] and halo-expanded acquisition window
    /// using the single shared sizing rules in [`crate::plan::dims`].
    ///
    /// - When `native_dims` is `Some((nw, nh))`, uses [`crate::plan::dims::preview_dims`]
    ///   (ceil on derived axis, no upsampling past native under `max_size`).
    /// - When `native_dims` is `None`, uses [`crate::plan::dims::bbox_aspect_dims`].
    pub fn plan(
        extent: [f64; 4],
        crs: CrsModel,
        native_dims: Option<(u32, u32)>,
        sizing: SizingSpec,
        halo_px: u32,
    ) -> Result<Self, TilerError> {
        let max_raw = sizing.max_size.as_limit().map_or(0, std::num::NonZeroU32::get);
        let (w, h) = match native_dims {
            Some((nw, nh)) => {
                crate::plan::dims::preview_dims(nw, nh, max_raw, sizing.width, sizing.height)
            }
            None => crate::plan::dims::bbox_aspect_dims(extent, max_raw, sizing.width, sizing.height),
        };
        let output = GeoBox::from_bounds(
            cogzilla_raster::Bounds::from_array(extent),
            crs,
            cogzilla_raster::Size::new(w, h),
        )
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        let validated = ValidatedGrid::try_new(&output)?;
        let acquisition = if halo_px > 0 {
            validated.padded_geobox(halo_px)?
        } else {
            output.clone()
        };
        Ok(Self {
            output,
            acquisition,
            halo_px,
        })
    }
}

/// Orientation classification of a [`ValidatedGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GridOrientation {
    /// Axis-aligned north-up grid (`b == 0`, `d == 0`, `a > 0`, `e < 0`).
    NorthUp,
    /// South-up (`e > 0`), X-flipped (`a < 0`), rotated, or sheared (`b != 0 || d != 0`).
    General,
}

/// Borrowed, validated destination raster grid witness (zero allocation).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedGrid<'a> {
    geobox: &'a GeoBox,
    orientation: GridOrientation,
    pixel_count: usize,
}

/// Witness proving a [`GeoBox`] is strictly north-up axis-aligned (`a > 0`, `e < 0`,
/// `b == 0`, `d == 0`), where pixel center `(px, py)` maps to
/// `(bbox[0] + (px + 0.5) * dlx, bbox[3] - (py + 0.5) * dly)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NorthUp {
    bbox: [f64; 4],
    dlx: f64,
    dly: f64,
}

impl<'a> ValidatedGrid<'a> {
    /// Validate `geobox` and classify its affine orientation.
    pub(crate) fn try_new(geobox: &'a GeoBox) -> Result<Self, TilerError> {
        if geobox.width == 0 || geobox.height == 0 {
            return Err(TilerError::BadRequest(format!(
                "invalid GeoBox: dimensions must be non-zero (got {}x{})",
                geobox.width, geobox.height
            )));
        }
        let aff = geobox.affine;
        let coeffs = [aff.a, aff.b, aff.c, aff.d, aff.e, aff.f];
        if !coeffs.iter().all(|v| v.is_finite()) {
            return Err(TilerError::BadRequest(
                "invalid GeoBox: affine contains non-finite coefficient".into(),
            ));
        }
        if aff.invert().is_none() {
            return Err(TilerError::BadRequest(
                "invalid GeoBox: affine transform is singular".into(),
            ));
        }
        let pixel_count = (geobox.width as usize)
            .checked_mul(geobox.height as usize)
            .ok_or_else(|| {
                TilerError::BadRequest(format!(
                    "invalid GeoBox: dimensions {}x{} overflow usize",
                    geobox.width, geobox.height
                ))
            })?;
        let orientation = if aff.is_axis_aligned() && aff.a > 0.0 && aff.e < 0.0 {
            GridOrientation::NorthUp
        } else {
            GridOrientation::General
        };
        Ok(Self {
            geobox,
            orientation,
            pixel_count,
        })
    }

    #[inline]
    pub(crate) const fn width(&self) -> u32 {
        self.geobox.width
    }

    #[inline]
    pub(crate) const fn height(&self) -> u32 {
        self.geobox.height
    }

    #[inline]
    pub(crate) const fn pixel_count(&self) -> usize {
        self.pixel_count
    }

    #[inline]
    pub(crate) const fn is_north_up(&self) -> bool {
        matches!(self.orientation, GridOrientation::NorthUp)
    }

    /// Whether this grid is axis-aligned (`b == 0`, `d == 0`, i.e. north-up, south-up, or
    /// X-flipped, with no rotation or shear).
    #[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
    #[inline]
    pub(crate) fn is_axis_aligned(&self) -> bool {
        self.geobox.affine.is_axis_aligned()
    }

    /// Require an axis-aligned grid (north-up, south-up, or X-flipped — no rotation or shear),
    /// returning its CRS envelope `[min_x, min_y, max_x, max_y]`, or
    /// [`TilerError::NotImplemented`] otherwise.
    #[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
    pub(crate) fn require_axis_aligned(&self, operation: &str) -> Result<[f64; 4], TilerError> {
        if self.is_axis_aligned() {
            Ok(self.envelope())
        } else {
            Err(TilerError::NotImplemented(format!(
                "{operation} requires an axis-aligned GeoBox (got affine a={}, b={}, d={}, e={})",
                self.geobox.affine.a,
                self.geobox.affine.b,
                self.geobox.affine.d,
                self.geobox.affine.e,
            )))
        }
    }

    /// Narrow this grid to a [`NorthUp`] witness when axis-aligned north-up.
    #[inline]
    pub(crate) fn north_up(&self) -> Option<NorthUp> {
        if !self.is_north_up() {
            return None;
        }
        let aff = self.geobox.affine;
        let min_x = aff.c;
        let max_x = aff.c + aff.a * f64::from(self.geobox.width);
        let max_y = aff.f;
        let min_y = aff.f + aff.e * f64::from(self.geobox.height);
        Some(NorthUp {
            bbox: [min_x, min_y, max_x, max_y],
            dlx: aff.a,
            dly: -aff.e,
        })
    }

    /// Require a strictly north-up grid, returning [`TilerError::NotImplemented`] otherwise.
    #[cfg_attr(not(any(feature = "zarr", feature = "mosaic")), allow(dead_code))]
    pub(crate) fn require_north_up(&self, operation: &str) -> Result<NorthUp, TilerError> {
        self.north_up().ok_or_else(|| {
            TilerError::NotImplemented(format!(
                "{operation} requires a north-up axis-aligned GeoBox (got affine a={}, b={}, d={}, e={})",
                self.geobox.affine.a,
                self.geobox.affine.b,
                self.geobox.affine.d,
                self.geobox.affine.e,
            ))
        })
    }

    /// Axis-aligned CRS envelope of the 4 outer corners of this grid.
    #[inline]
    pub(crate) fn envelope(&self) -> [f64; 4] {
        self.geobox.bounds()
    }

    /// Pad by `buffer_px` pixels on all sides (or clone if 0).
    pub(crate) fn padded_geobox(&self, buffer_px: u32) -> Result<GeoBox, TilerError> {
        if buffer_px == 0 {
            return Ok(self.geobox.clone());
        }
        self.geobox
            .pad_pixels(buffer_px)
            .map_err(|e| TilerError::BadRequest(format!("invalid buffer_px {buffer_px}: {e}")))
    }

    /// Optional non-north-up affine override to pass into the bbox sampler.
    ///
    /// Returns `None` for north-up grids (keeping the zero-overhead separable fast path) and
    /// `Some(self.affine())` for south-up, rotated, or sheared grids so pixel centers are
    /// projected through the exact destination affine rather than collapsed to an envelope.
    #[inline]
    pub(crate) const fn general_affine(&self) -> Option<Affine2D> {
        match self.orientation {
            GridOrientation::NorthUp => None,
            GridOrientation::General => Some(self.geobox.affine),
        }
    }

    /// Destination CRS coordinates of pixel center `(col + 0.5, row + 0.5)`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn pixel_center(&self, col: f64, row: f64) -> (f64, f64) {
        self.geobox.affine.forward(col + 0.5, row + 0.5)
    }

    /// Detect whether this grid matches a standard WebMercator (`EPSG:3857`) 256×256 or 512×512
    /// XYZ tile.
    pub(crate) fn webmercator_xyz(&self) -> Option<TileCoord> {
        let nu = self.north_up()?;
        if !matches!(self.geobox.crs, CrsModel::WEB_MERCATOR) {
            return None;
        }
        if self.geobox.width != self.geobox.height
            || (self.geobox.width != 256 && self.geobox.width != 512)
        {
            return None;
        }
        const HALF_WORLD: f64 = cogzilla_proj::ORIGIN_SHIFT;
        const FULL_WORLD: f64 = 2.0 * HALF_WORLD;
        let span_x = nu.dlx * f64::from(self.geobox.width);
        let span_y = nu.dly * f64::from(self.geobox.height);
        if (span_x - span_y).abs() > span_x * 1e-6 || span_x <= 0.0 {
            return None;
        }
        let tiles_f = FULL_WORLD / span_x;
        let z_f = tiles_f.log2();
        let z_round = z_f.round();
        if !(0.0..=24.0).contains(&z_round) || (z_f - z_round).abs() > 1e-4 {
            return None;
        }
        let z = z_round as u8;
        let x_f = (self.geobox.affine.c + HALF_WORLD) / span_x;
        let y_f = (HALF_WORLD - self.geobox.affine.f) / span_y;
        let x_round = x_f.round();
        let y_round = y_f.round();
        let max_idx = (1u64 << z) as f64;
        if x_round < 0.0
            || y_round < 0.0
            || x_round >= max_idx
            || y_round >= max_idx
            || (x_f - x_round).abs() > 1e-3
            || (y_f - y_round).abs() > 1e-3
        {
            return None;
        }
        let tc = TileCoord::new(z, x_round as u32, y_round as u32);
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tc).to_array();
        let gb = nu.bbox;
        let tol = span_x * 1e-4;
        if (gb[0] - min_x).abs() <= tol
            && (gb[1] - min_y).abs() <= tol
            && (gb[2] - max_x).abs() <= tol
            && (gb[3] - max_y).abs() <= tol
        {
            Some(tc)
        } else {
            None
        }
    }
}

impl NorthUp {
    #[inline]
    #[cfg_attr(not(any(feature = "zarr", feature = "mosaic")), allow(dead_code))]
    pub(crate) const fn bbox(&self) -> [f64; 4] {
        self.bbox
    }
}

#[cfg(test)]
mod tests;
