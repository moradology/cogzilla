use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::{Affine2D, Bounds, DEFAULT_SUBPIXEL_TOLERANCE, LonSpan, PixelWindow, Size};

use crate::{TmsDef, TmsError, auto_utm_epsg};

/// Subpixel tolerance (in pixels) used by [`GeoBox::window_of`] when checking pixel-basis
/// compatibility and integer lattice alignment, independent of absolute CRS origin coordinates.
pub const SUBPIXEL_TOLERANCE: f64 = DEFAULT_SUBPIXEL_TOLERANCE;

/// Default maximum pixel dimension per axis allowed by [`GeoBox::from_bbox_resolution`].
///
/// Prevents accidentally constructing multi-billion-pixel `GeoBox`es from mismatched CRS units
/// or typo'd resolutions (call [`GeoBox::from_bbox_resolution_capped`] to override).
pub const DEFAULT_MAX_GEOBOX_DIM: u32 = 65_536;

/// Canonical TMS-independent target raster grid geometry: `(crs, affine, width, height)`.
///
/// `affine` maps pixel coordinates `(col, row)` — where `(0, 0)` is the upper-left corner of
/// pixel `(0, 0)` and `(col + 0.5, row + 0.5)` is its center — to target CRS coordinates `(x, y)`.
///
/// Supports north-up (`e < 0`), south-up (`e > 0`), and rotated/sheared (`b != 0 || d != 0`)
/// affine transforms.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoBox {
    pub crs: CrsModel,
    pub affine: Affine2D,
    pub width: u32,
    pub height: u32,
    /// Optional EPSG code identifying [`Self::crs`] for lossless GeoTIFF GeoKey tagging.
    pub epsg: Option<u32>,
}

/// Validate that `epsg` is compatible with `crs`.
///
/// Rejects any EPSG code that resolves to a different [`CrsModel`], as well as any unknown EPSG
/// code when `crs` already has a known canonical EPSG identity.
fn validate_epsg_for_crs(crs: &CrsModel, epsg: u32) -> Result<(), TmsError> {
    match CrsModel::from_epsg(epsg) {
        Ok(expected) if expected == *crs => Ok(()),
        Ok(_) => Err(TmsError::CrsMismatch {
            expected: crs.epsg(),
            actual: epsg,
        }),
        Err(_) => match crs.epsg() {
            Some(known) if known != epsg => Err(TmsError::CrsMismatch {
                expected: Some(known),
                actual: epsg,
            }),
            _ => Ok(()),
        },
    }
}

/// Validate a positive-area render rectangle, keeping geographic grids anchored at the input west.
pub fn normalize_bbox(mut bbox: [f64; 4], crs: &CrsModel) -> Result<[f64; 4], TmsError> {
    if crs.is_geographic()
        && let Some(span) = LonSpan::from_west_east(bbox[0], bbox[2])
        && (bbox[2] < bbox[0] || span.width() == 360.0)
    {
        bbox[2] = bbox[0] + span.width();
    }
    if !bbox.iter().all(|v| v.is_finite()) || bbox[1] >= bbox[3] || bbox[0] >= bbox[2] {
        return Err(TmsError::InvalidGeoBox(format!("invalid bbox: {bbox:?}")));
    }
    Ok(bbox)
}

impl GeoBox {
    /// Construct a validated `GeoBox`.
    ///
    /// Rejects zero dimensions, non-finite affine coefficients, or singular/degenerate affines.
    /// Preserves north-up (`e < 0`), south-up (`e > 0`), and rotated/sheared affines.
    pub fn new(crs: CrsModel, affine: Affine2D, width: u32, height: u32) -> Result<Self, TmsError> {
        if width == 0 || height == 0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let coeffs = [affine.a, affine.b, affine.c, affine.d, affine.e, affine.f];
        if !coeffs.iter().all(|v| v.is_finite()) {
            return Err(TmsError::InvalidGeoBox(
                "affine contains non-finite coefficient".into(),
            ));
        }
        if affine.invert().is_none() {
            return Err(TmsError::InvalidGeoBox(
                "affine transform is singular (non-invertible)".into(),
            ));
        }
        let epsg = crs.epsg();
        Ok(Self {
            crs,
            affine,
            width,
            height,
            epsg,
        })
    }

    /// Return the raster grid dimensions as a [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Validate that `epsg` is compatible with [`Self::crs`] and attach it to this `GeoBox` for
    /// lossless GeoTIFF GeoKey tagging.
    ///
    /// Returns [`TmsError::CrsMismatch`] if `epsg` resolves to a different CRS than [`Self::crs`]
    /// or conflicts with [`Self::crs`]'s known EPSG identity.
    pub fn try_with_epsg(mut self, epsg: u32) -> Result<Self, TmsError> {
        validate_epsg_for_crs(&self.crs, epsg)?;
        self.epsg = Some(epsg);
        Ok(self)
    }

    /// Return the EPSG code of this `GeoBox` after verifying that any explicit [`Self::epsg`]
    /// tag is compatible with [`Self::crs`].
    ///
    /// Returns [`TmsError::CrsMismatch`] if [`Self::epsg`] conflicts with [`Self::crs`].
    pub fn validated_epsg(&self) -> Result<Option<u32>, TmsError> {
        if let Some(code) = self.epsg {
            validate_epsg_for_crs(&self.crs, code)?;
            Ok(Some(code))
        } else {
            Ok(self.crs.epsg())
        }
    }

    /// Return the EPSG code of this `GeoBox` if explicitly set or known from [`Self::crs`].
    #[inline]
    pub fn epsg(&self) -> Option<u32> {
        self.epsg.or_else(|| self.crs.epsg())
    }

    /// Construct a north-up `GeoBox` spanning `bounds` in `crs` with pixel dimensions `size`.
    ///
    /// Geographic antimeridian-crossing bounds (`bounds.min_x > bounds.max_x`) are unwrapped
    /// (`max_x += 360.0`).
    pub fn from_bounds(bounds: Bounds, crs: CrsModel, size: Size) -> Result<Self, TmsError> {
        Self::from_bbox(bounds.to_array(), crs, size.width, size.height)
    }

    /// Construct a north-up `GeoBox` spanning `bbox = [min_x, min_y, max_x, max_y]` in the CRS
    /// identified by `epsg` with fixed pixel dimensions `(width, height)`, preserving `epsg` for
    /// downstream GeoTIFF GeoKey tagging.
    pub fn from_bbox_epsg(
        bbox: [f64; 4],
        epsg: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, TmsError> {
        let crs = CrsModel::from_epsg(epsg)?;
        Self::from_bbox(bbox, crs, width, height)?.try_with_epsg(epsg)
    }

    /// Construct a `GeoBox` for tile `(z, x, y)` in the given [`TmsDef`].
    ///
    /// When `tile_size` is `None`, uses the matrix's native `tile_width` / `tile_height`
    /// (e.g. `256`, or `1`/`2`/`512` in `CDB1GlobalGrid`). When `Some(sz)`, scales pixel
    /// resolution to match `sz × sz` (e.g. `Some(512)` for `@2x`) while keeping the exact
    /// same spatial footprint.
    pub fn from_tms_tile(
        tms: &TmsDef,
        z: u8,
        x: u32,
        y: u32,
        tile_size: Option<u32>,
    ) -> Result<Self, TmsError> {
        let m = tms.matrix(z).ok_or_else(|| TmsError::InvalidTileCoord {
            tms: tms.id.to_string(),
            z,
            x,
            y,
        })?;
        let (min_x, max_y, span_x, span_y) =
            tms.tile_origin_span_for_matrix(m, x, y)
                .ok_or_else(|| TmsError::InvalidTileCoord {
                    tms: tms.id.to_string(),
                    z,
                    x,
                    y,
                })?;
        let out_w = tile_size.unwrap_or(m.tile_width);
        let out_h = tile_size.unwrap_or(m.tile_height);
        if out_w == 0 || out_h == 0 {
            return Err(TmsError::InvalidGeoBox(
                "tile_size must be greater than zero".into(),
            ));
        }
        let crs = tms.crs_model()?;
        let affine = Affine2D {
            a: span_x / (out_w as f64),
            b: 0.0,
            c: min_x,
            d: 0.0,
            e: -span_y / (out_h as f64),
            f: max_y,
        };
        Self::new(crs, affine, out_w, out_h)?.try_with_epsg(tms.epsg)
    }

    /// Construct a north-up `GeoBox` spanning `bbox = [min_x, min_y, max_x, max_y]` in `crs`
    /// with fixed pixel dimensions `(width, height)`.
    ///
    /// Geographic antimeridian bboxes (`bbox[0] > bbox[2]`) are unwrapped (`bbox[2] += 360.0`).
    pub fn from_bbox(
        bbox: [f64; 4],
        crs: CrsModel,
        width: u32,
        height: u32,
    ) -> Result<Self, TmsError> {
        if width == 0 || height == 0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let [min_x, min_y, max_x, max_y] = normalize_bbox(bbox, &crs)?;
        let affine = Affine2D {
            a: (max_x - min_x) / (width as f64),
            b: 0.0,
            c: min_x,
            d: 0.0,
            e: -(max_y - min_y) / (height as f64),
            f: max_y,
        };
        Self::new(crs, affine, width, height)
    }

    /// Construct a north-up `GeoBox` covering `bbox = [min_x, min_y, max_x, max_y]` in `crs`
    /// at pixel resolution `(res_x, res_y)`, rejecting dimensions exceeding
    /// [`DEFAULT_MAX_GEOBOX_DIM`] (`65_536`) per axis.
    ///
    /// When `snap_origin` is `true`, aligns the upper-left corner to integer multiples of
    /// `(res_x, res_y)` so adjacent `GeoBox`es share an exact pixel grid.
    pub fn from_bbox_resolution(
        bbox: [f64; 4],
        crs: CrsModel,
        res_x: f64,
        res_y: f64,
        snap_origin: bool,
    ) -> Result<Self, TmsError> {
        Self::from_bbox_resolution_capped(
            bbox,
            crs,
            res_x,
            res_y,
            snap_origin,
            DEFAULT_MAX_GEOBOX_DIM,
        )
    }

    /// Construct a north-up `GeoBox` covering `bbox = [min_x, min_y, max_x, max_y]` in `crs`
    /// at pixel resolution `(res_x, res_y)` with an explicit per-axis `max_dim` cap.
    ///
    /// Rejects non-finite or non-positive resolution, `max_dim == 0`, and computed dimensions
    /// exceeding `max_dim` on either axis.
    pub fn from_bbox_resolution_capped(
        bbox: [f64; 4],
        crs: CrsModel,
        res_x: f64,
        res_y: f64,
        snap_origin: bool,
        max_dim: u32,
    ) -> Result<Self, TmsError> {
        if max_dim == 0 {
            return Err(TmsError::InvalidGeoBox(
                "max_dim must be greater than zero".into(),
            ));
        }
        if !res_x.is_finite() || res_x <= 0.0 || !res_y.is_finite() || res_y <= 0.0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "resolution must be finite and positive (got {res_x}, {res_y})"
            )));
        }
        let [min_x, min_y, max_x, max_y] = normalize_bbox(bbox, &crs)?;
        // A grid point multiplied by its resolution can divide back a few ULPs off. `scale` is
        // the largest coordinate magnitude that fed `coordinate`: an extent between two large
        // coordinates inherits their rounding error, not just its own.
        let grid_index = |coordinate: f64, resolution: f64, scale: f64| {
            let i = coordinate / resolution;
            let nearest = i.round();
            let noise = 2.0 * f64::EPSILON * (scale / resolution + i.abs());
            if nearest * resolution == coordinate
                || (i - nearest).abs() <= noise.min(SUBPIXEL_TOLERANCE)
            {
                nearest
            } else {
                i
            }
        };
        let (origin_x, origin_y, w_f, h_f) = if snap_origin {
            let left = grid_index(min_x, res_x, min_x.abs()).floor();
            let top = grid_index(max_y, res_y, max_y.abs()).ceil();
            let right = grid_index(max_x, res_x, max_x.abs()).ceil();
            let bottom = grid_index(min_y, res_y, min_y.abs()).floor();
            (left * res_x, top * res_y, right - left, top - bottom)
        } else {
            (
                min_x,
                max_y,
                grid_index(max_x - min_x, res_x, min_x.abs().max(max_x.abs())).ceil(),
                grid_index(max_y - min_y, res_y, min_y.abs().max(max_y.abs())).ceil(),
            )
        };
        if !origin_x.is_finite() || !origin_y.is_finite() {
            return Err(TmsError::InvalidGeoBox(format!(
                "snapped origin is non-finite ({origin_x}, {origin_y})"
            )));
        }
        if !w_f.is_finite() || !h_f.is_finite() || w_f > (max_dim as f64) || h_f > (max_dim as f64)
        {
            return Err(TmsError::InvalidGeoBox(format!(
                "computed dimensions exceed max_dim {max_dim} ({w_f}x{h_f})"
            )));
        }
        let width = (w_f as u32).max(1);
        let height = (h_f as u32).max(1);
        let affine = Affine2D {
            a: res_x,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -res_y,
            f: origin_y,
        };
        Self::new(crs, affine, width, height)
    }

    /// Construct a north-up metric `GeoBox` of `width × height` pixels at `resolution_m` metres
    /// per pixel, centered around WGS84 `(lon, lat)` in its local UTM/UPS CRS and snapped to the
    /// `resolution_m` grid.
    pub fn centered_utm(
        lon: f64,
        lat: f64,
        width: u32,
        height: u32,
        resolution_m: f64,
    ) -> Result<Self, TmsError> {
        if width == 0 || height == 0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "dimensions must be non-zero (got {width}x{height})"
            )));
        }
        if !resolution_m.is_finite() || resolution_m <= 0.0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "resolution_m must be finite and positive (got {resolution_m})"
            )));
        }
        let epsg = auto_utm_epsg(lon, lat)?;
        let crs = CrsModel::from_epsg(epsg)?;
        let lon_norm = normalize_geographic_lon(lon).ok_or(TmsError::InvalidCoord { lon, lat })?;
        let (cx, cy) = crs.from_lonlat_deg(lon_norm, lat);
        if !cx.is_finite() || !cy.is_finite() {
            return Err(TmsError::InvalidGeoBox(format!(
                "failed to project ({lon}, {lat}) into EPSG:{epsg}"
            )));
        }
        let half_w = (width as f64) * 0.5 * resolution_m;
        let half_h = (height as f64) * 0.5 * resolution_m;
        let origin_x = ((cx - half_w) / resolution_m).round() * resolution_m;
        let origin_y = ((cy + half_h) / resolution_m).round() * resolution_m;
        let affine = Affine2D {
            a: resolution_m,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -resolution_m,
            f: origin_y,
        };
        Self::new(crs, affine, width, height)?.try_with_epsg(epsg)
    }

    /// Expand this `GeoBox` by `halo` pixels on all four sides.
    ///
    /// Shifts the origin via `self.affine.forward(-(halo as f64), -(halo as f64))` so north-up,
    /// south-up, and rotated/sheared affines shift accurately along both axes.
    pub fn pad_pixels(&self, halo: u32) -> Result<Self, TmsError> {
        let two_h = halo
            .checked_mul(2)
            .ok_or_else(|| TmsError::InvalidGeoBox("halo overflow".into()))?;
        let width = self
            .width
            .checked_add(two_h)
            .ok_or_else(|| TmsError::InvalidGeoBox("padded width overflow".into()))?;
        let height = self
            .height
            .checked_add(two_h)
            .ok_or_else(|| TmsError::InvalidGeoBox("padded height overflow".into()))?;
        let h = halo as f64;
        let (c, f) = self.affine.forward(-h, -h);
        let affine = Affine2D {
            c,
            f,
            ..self.affine
        };
        Self::new(self.crs.clone(), affine, width, height).map(|mut gb| {
            gb.epsg = self.epsg.or(gb.epsg);
            gb
        })
    }

    /// Shrink this `GeoBox` by `halo` pixels on all four sides (inverse of [`Self::pad_pixels`]).
    ///
    /// Rejects `2 * halo >= width` or `2 * halo >= height`.
    pub fn crop_halo(&self, halo: u32) -> Result<Self, TmsError> {
        let two_h = halo
            .checked_mul(2)
            .ok_or_else(|| TmsError::InvalidGeoBox("halo overflow".into()))?;
        if two_h >= self.width || two_h >= self.height {
            return Err(TmsError::InvalidGeoBox(format!(
                "halo {halo} is too large for {}x{} GeoBox",
                self.width, self.height
            )));
        }
        let width = self.width - two_h;
        let height = self.height - two_h;
        let h = halo as f64;
        let (c, f) = self.affine.forward(h, h);
        let affine = Affine2D {
            c,
            f,
            ..self.affine
        };
        Self::new(self.crs.clone(), affine, width, height).map(|mut gb| {
            gb.epsg = self.epsg.or(gb.epsg);
            gb
        })
    }

    /// Return the axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in `self.crs`,
    /// evaluated across all four outer pixel corners `(0, 0)`, `(w, 0)`, `(0, h)`, `(w, h)`.
    pub fn bounds(&self) -> [f64; 4] {
        let w = self.width as f64;
        let h = self.height as f64;
        let corners = [
            self.affine.forward(0.0, 0.0),
            self.affine.forward(w, 0.0),
            self.affine.forward(0.0, h),
            self.affine.forward(w, h),
        ];
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (x, y) in corners {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        [min_x, min_y, max_x, max_y]
    }

    /// Return the WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`,
    /// delegating to [`CrsModel::wgs84_bounds`].
    pub fn bounds_wgs84(&self) -> [f64; 4] {
        self.crs
            .wgs84_bounds(&self.affine, None, self.width, self.height)
            .to_unwrapped_bounds()
            .to_array()
    }

    /// Return target CRS coordinates `(x, y)` of the center of pixel `(col, row)`.
    #[inline]
    pub fn pixel_center(&self, col: u32, row: u32) -> (f64, f64) {
        self.affine.forward(col as f64 + 0.5, row as f64 + 0.5)
    }

    /// Return target CRS coordinates `(x, y)` of the upper-left corner of pixel `(col, row)`.
    #[inline]
    pub fn pixel_ul(&self, col: u32, row: u32) -> (f64, f64) {
        self.affine.forward(col as f64, row as f64)
    }

    /// Crop this `GeoBox` to the half-open [`PixelWindow`]
    /// `[col_start..col_end) × [row_start..row_end)`.
    ///
    /// Translates the full affine transform by `(window.col_start(), window.row_start())` so
    /// north-up, south-up, and rotated/sheared grids keep their exact pixel lattice, preserves
    /// CRS and EPSG identity, and sets dimensions to `(window.width(), window.height())`.
    ///
    /// Returns [`TmsError::InvalidGeoBox`] if `window` extends outside `0..self.width` or
    /// `0..self.height`.
    pub fn window(&self, window: PixelWindow) -> Result<Self, TmsError> {
        if window.col_end() > self.width || window.row_end() > self.height {
            return Err(TmsError::InvalidGeoBox(format!(
                "window cols={}..{}, rows={}..{} exceeds {}x{} GeoBox",
                window.col_start(),
                window.col_end(),
                window.row_start(),
                window.row_end(),
                self.width,
                self.height
            )));
        }
        let (c, f) = self
            .affine
            .forward(f64::from(window.col_start()), f64::from(window.row_start()));
        let affine = Affine2D {
            c,
            f,
            ..self.affine
        };
        Self::new(self.crs.clone(), affine, window.width(), window.height()).map(|mut gb| {
            gb.epsg = self.epsg.or(gb.epsg);
            gb
        })
    }

    /// Checked inverse of [`Self::window`]: return the half-open [`PixelWindow`] locating
    /// `child` inside `self`.
    ///
    /// Evaluates placement in `self`'s pixel coordinates via `self.affine.invert()` (supporting
    /// north-up, south-up, and rotated/sheared grids). Both linear pixel basis compatibility
    /// (`M_parent⁻¹ * M_child ≈ I`) and integer alignment of all four corners are checked
    /// against [`SUBPIXEL_TOLERANCE`] (`1e-6` pixels), independent of absolute CRS origin
    /// coordinates.
    ///
    /// Returns [`TmsError::InvalidGeoBox`] if:
    /// - `child` has an incompatible CRS (or conflicting EPSG tag),
    /// - `child` has an incompatible linear pixel basis (`a, b, d, e`),
    /// - `child`'s origin does not fall on an integer pixel offset within [`SUBPIXEL_TOLERANCE`],
    ///   or
    /// - `child` extends outside `0..self.width` or `0..self.height` (or has zero dimensions).
    pub fn window_of(&self, child: &Self) -> Result<PixelWindow, TmsError> {
        if self.crs != child.crs
            || matches!((self.epsg(), child.epsg()), (Some(a), Some(b)) if a != b)
        {
            return Err(TmsError::InvalidGeoBox(format!(
                "incompatible CRS between parent (epsg={:?}) and child (epsg={:?}) GeoBox",
                self.epsg(),
                child.epsg()
            )));
        }
        if child.width == 0 || child.height == 0 {
            return Err(TmsError::InvalidGeoBox(format!(
                "child GeoBox dimensions must be non-zero (got {}x{})",
                child.width, child.height
            )));
        }
        let Some(inv) = self.affine.invert() else {
            return Err(TmsError::InvalidGeoBox(
                "parent GeoBox affine transform is singular".into(),
            ));
        };
        if !self.affine.same_basis(&child.affine, SUBPIXEL_TOLERANCE) {
            return Err(TmsError::InvalidGeoBox(
                "child GeoBox has an incompatible pixel basis relative to parent".into(),
            ));
        }
        let Some((col_f, row_f)) = self.affine.pixel_offset_of(&child.affine) else {
            return Err(TmsError::InvalidGeoBox(
                "child GeoBox origin is non-finite in parent pixel coordinates".into(),
            ));
        };
        let col_rounded = col_f.round();
        let row_rounded = row_f.round();
        if (col_f - col_rounded).abs() > SUBPIXEL_TOLERANCE
            || (row_f - row_rounded).abs() > SUBPIXEL_TOLERANCE
        {
            return Err(TmsError::InvalidGeoBox(format!(
                "child GeoBox has fractional pixel offset ({col_f}, {row_f}) relative to parent grid (tolerance {SUBPIXEL_TOLERANCE} px)"
            )));
        }
        let cw = f64::from(child.width);
        let ch = f64::from(child.height);
        for (col, row) in [(cw, 0.0), (0.0, ch), (cw, ch)] {
            let dx = (child.affine.c - self.affine.c) + child.affine.a * col + child.affine.b * row;
            let dy = (child.affine.f - self.affine.f) + child.affine.d * col + child.affine.e * row;
            let col_err = inv.a * dx + inv.b * dy - (col_rounded + col);
            let row_err = inv.d * dx + inv.e * dy - (row_rounded + row);
            if !(col_err.abs() <= SUBPIXEL_TOLERANCE && row_err.abs() <= SUBPIXEL_TOLERANCE) {
                return Err(TmsError::InvalidGeoBox(format!(
                    "child GeoBox pixel basis drifts beyond {SUBPIXEL_TOLERANCE} px at ({col}, {row})"
                )));
            }
        }
        if col_rounded < 0.0
            || row_rounded < 0.0
            || col_rounded > f64::from(self.width)
            || row_rounded > f64::from(self.height)
        {
            return Err(TmsError::InvalidGeoBox(format!(
                "child GeoBox starts at ({col_rounded}, {row_rounded}), outside {}x{} parent",
                self.width, self.height
            )));
        }
        let col_start = col_rounded as u32;
        let row_start = row_rounded as u32;
        let (Some(col_end), Some(row_end)) = (
            col_start.checked_add(child.width),
            row_start.checked_add(child.height),
        ) else {
            return Err(TmsError::InvalidGeoBox(format!(
                "child GeoBox window overflows u32 bounds relative to {}x{} parent",
                self.width, self.height
            )));
        };
        if col_end > self.width || row_end > self.height {
            return Err(TmsError::InvalidGeoBox(format!(
                "child GeoBox window cols={col_start}..{col_end}, rows={row_start}..{row_end} extends outside {}x{} parent",
                self.width, self.height
            )));
        }
        PixelWindow::new(col_start..col_end, row_start..row_end).ok_or_else(|| {
            TmsError::InvalidGeoBox(format!(
                "child GeoBox produces empty window cols={col_start}..{col_end}, rows={row_start}..{row_end}"
            ))
        })
    }
}

#[cfg(test)]
mod tests;
