use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::{Affine2D, Bounds, DEFAULT_SUBPIXEL_TOLERANCE, PixelWindow, Size};

use crate::{TmsDef, TmsError, auto_utm_epsg, tile_origin_span};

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
    pub epsg: Option<u16>,
}

/// Validate that `epsg` is compatible with `crs`.
///
/// Rejects any EPSG code that resolves to a different [`CrsModel`], as well as any unknown EPSG
/// code when `crs` already has a known canonical EPSG identity.
fn validate_epsg_for_crs(crs: &CrsModel, epsg: u16) -> Result<(), TmsError> {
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

fn normalize_bbox(mut bbox: [f64; 4], crs: &CrsModel) -> Result<[f64; 4], TmsError> {
    if !bbox.iter().all(|v| v.is_finite()) || bbox[1] >= bbox[3] {
        return Err(TmsError::InvalidGeoBox(format!(
            "invalid bbox: [{}, {}, {}, {}]",
            bbox[0], bbox[1], bbox[2], bbox[3]
        )));
    }
    if crs.is_geographic() && bbox[0] > bbox[2] {
        bbox[2] += 360.0;
    }
    if bbox[0] >= bbox[2] {
        return Err(TmsError::InvalidGeoBox(format!(
            "invalid bbox: [{}, {}, {}, {}]",
            bbox[0], bbox[1], bbox[2], bbox[3]
        )));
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
    pub fn try_with_epsg(mut self, epsg: u16) -> Result<Self, TmsError> {
        validate_epsg_for_crs(&self.crs, epsg)?;
        self.epsg = Some(epsg);
        Ok(self)
    }

    /// Return the EPSG code of this `GeoBox` after verifying that any explicit [`Self::epsg`]
    /// tag is compatible with [`Self::crs`].
    ///
    /// Returns [`TmsError::CrsMismatch`] if [`Self::epsg`] conflicts with [`Self::crs`].
    pub fn validated_epsg(&self) -> Result<Option<u16>, TmsError> {
        if let Some(code) = self.epsg {
            validate_epsg_for_crs(&self.crs, code)?;
            Ok(Some(code))
        } else {
            Ok(self.crs.epsg())
        }
    }

    /// Return the EPSG code of this `GeoBox` if explicitly set or known from [`Self::crs`].
    #[inline]
    pub fn epsg(&self) -> Option<u16> {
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
        epsg: u16,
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
            tile_origin_span(m, x, y).ok_or_else(|| TmsError::InvalidTileCoord {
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
        let (origin_x, origin_y, w_f, h_f) = if snap_origin {
            // A grid point multiplied by its resolution can divide back one ULP off.
            let grid_index = |coordinate: f64, resolution: f64| {
                let i = coordinate / resolution;
                let nearest = i.round();
                if nearest * resolution == coordinate
                    || (i - nearest).abs() <= (f64::EPSILON * i.abs()).min(SUBPIXEL_TOLERANCE)
                {
                    nearest
                } else {
                    i
                }
            };
            let left = grid_index(min_x, res_x).floor();
            let top = grid_index(max_y, res_y).ceil();
            let right = grid_index(max_x, res_x).ceil();
            let bottom = grid_index(min_y, res_y).floor();
            (left * res_x, top * res_y, right - left, top - bottom)
        } else {
            (
                min_x,
                max_y,
                ((max_x - min_x) / res_x).ceil(),
                ((max_y - min_y) / res_y).ceil(),
            )
        };
        if !origin_x.is_finite() || !origin_y.is_finite() {
            return Err(TmsError::InvalidGeoBox(format!(
                "snapped origin is non-finite ({origin_x}, {origin_y})"
            )));
        }
        if !w_f.is_finite()
            || !h_f.is_finite()
            || w_f > (max_dim as f64)
            || h_f > (max_dim as f64)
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
        let lon_norm =
            normalize_geographic_lon(lon).ok_or(TmsError::InvalidCoord { lon, lat })?;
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
mod tests {
    use super::*;
    use crate::lookup_tms;

    fn assert_bounds_close(a: [f64; 4], b: [f64; 4], tol: f64) {
        for i in 0..4 {
            assert!(
                (a[i] - b[i]).abs() < tol,
                "bounds[{i}] mismatch: {} vs {} (diff {})",
                a[i],
                b[i],
                (a[i] - b[i]).abs()
            );
        }
    }

    #[test]
    fn from_tms_tile_matches_tile_bounds_across_grids() {
        // WebMercatorQuad native 256 and @2x 512
        let wm = lookup_tms("WebMercatorQuad").unwrap();
        let gb_wm = GeoBox::from_tms_tile(wm, 4, 3, 5, None).unwrap();
        assert_eq!((gb_wm.width, gb_wm.height), (256, 256));
        assert_bounds_close(gb_wm.bounds(), wm.tile_bounds(4, 3, 5, 0.0, 256).unwrap(), 1e-9);

        let gb_wm_2x = GeoBox::from_tms_tile(wm, 4, 3, 5, Some(512)).unwrap();
        assert_eq!((gb_wm_2x.width, gb_wm_2x.height), (512, 512));
        assert_bounds_close(
            gb_wm_2x.bounds(),
            wm.tile_bounds(4, 3, 5, 0.0, 512).unwrap(),
            1e-9,
        );

        // WorldCRS84Quad
        let crs84 = lookup_tms("WorldCRS84Quad").unwrap();
        let gb_84 = GeoBox::from_tms_tile(crs84, 2, 3, 1, None).unwrap();
        assert_bounds_close(
            gb_84.bounds(),
            crs84.tile_bounds(2, 3, 1, 0.0, 256).unwrap(),
            1e-9,
        );

        // CDB1GlobalGrid: z=0 has native tile_width = 1024; matrix id "-10" has tile_width = 1
        // Verify z=0 native tile_width=1024 and tile_size=Some(512)
        let cdb = lookup_tms("CDB1GlobalGrid").unwrap();
        let gb_cdb = GeoBox::from_tms_tile(cdb, 0, 10, 20, None).unwrap();
        assert_eq!((gb_cdb.width, gb_cdb.height), (1024, 1024));
        assert_bounds_close(
            gb_cdb.bounds(),
            cdb.tile_bounds(0, 10, 20, 0.0, 1024).unwrap(),
            1e-9,
        );
        // Synthetic single-pixel tile_size=Some(1)
        let gb_cdb_1 = GeoBox::from_tms_tile(cdb, 0, 10, 20, Some(1)).unwrap();
        assert_eq!((gb_cdb_1.width, gb_cdb_1.height), (1, 1));
        assert_bounds_close(
            gb_cdb_1.bounds(),
            cdb.tile_bounds(0, 10, 20, 0.0, 1).unwrap(),
            1e-9,
        );

        // Out-of-bounds tile coord & zero tile_size rejected
        assert!(matches!(
            GeoBox::from_tms_tile(wm, 0, 1, 0, None),
            Err(TmsError::InvalidTileCoord { .. })
        ));
        assert!(matches!(
            GeoBox::from_tms_tile(wm, 0, 0, 0, Some(0)),
            Err(TmsError::InvalidGeoBox(_))
        ));
    }

    #[test]
    fn pad_and_crop_roundtrip_north_up_south_up_and_rotated() {
        let affines = [
            // North-up
            Affine2D {
                a: 10.0,
                b: 0.0,
                c: 500_000.0,
                d: 0.0,
                e: -10.0,
                f: 4_500_000.0,
            },
            // South-up (e > 0)
            Affine2D {
                a: 10.0,
                b: 0.0,
                c: 500_000.0,
                d: 0.0,
                e: 10.0,
                f: 4_500_000.0,
            },
            // Rotated / sheared (b != 0, d != 0)
            Affine2D {
                a: 8.0,
                b: 6.0,
                c: 500_000.0,
                d: 6.0,
                e: -8.0,
                f: 4_500_000.0,
            },
        ];

        let crs = CrsModel::from_epsg(32631).unwrap();
        for affine in affines {
            let orig = GeoBox::new(crs.clone(), affine, 64, 48).unwrap();
            let padded = orig.pad_pixels(4).unwrap();
            assert_eq!((padded.width, padded.height), (72, 56));
            // Pixel (4, 4) of padded must map to the exact same CRS point as pixel (0, 0) of orig
            assert_eq!(padded.pixel_ul(4, 4), orig.pixel_ul(0, 0));
            assert_eq!(padded.pixel_center(4, 4), orig.pixel_center(0, 0));

            let cropped = padded.crop_halo(4).unwrap();
            assert_eq!(cropped, orig);
        }

        // crop_halo rejects 2 * h >= width or height
        let orig = GeoBox::new(crs, affines[0], 16, 10).unwrap();
        assert!(matches!(orig.crop_halo(5), Err(TmsError::InvalidGeoBox(_))));
        assert!(matches!(orig.crop_halo(8), Err(TmsError::InvalidGeoBox(_))));
        assert!(orig.crop_halo(4).is_ok());
    }

    #[test]
    fn bounds_handles_south_up_and_rotated_affines() {
        let crs = CrsModel::from_epsg(32631).unwrap();
        // South-up: x in [100, 200], y in [300, 350]
        let south_up = GeoBox::new(
            crs.clone(),
            Affine2D {
                a: 10.0,
                b: 0.0,
                c: 100.0,
                d: 0.0,
                e: 5.0,
                f: 300.0,
            },
            10,
            10,
        )
        .unwrap();
        assert_eq!(south_up.bounds(), [100.0, 300.0, 200.0, 350.0]);

        // 90-degree rotated: col -> +y, row -> -x
        let rotated = GeoBox::new(
            crs,
            Affine2D {
                a: 0.0,
                b: -10.0,
                c: 100.0,
                d: 10.0,
                e: 0.0,
                f: 200.0,
            },
            4,
            6,
        )
        .unwrap();
        // Corners: (0,0)->(100,200), (4,0)->(100,240), (0,6)->(40,200), (4,6)->(40,240)
        assert_eq!(rotated.bounds(), [40.0, 200.0, 100.0, 240.0]);
    }

    #[test]
    fn bounds_wgs84_handles_antimeridian_and_polar() {
        // Geographic antimeridian-crossing bbox
        let gb_am =
            GeoBox::from_bbox([170.0, -10.0, -170.0, 10.0], CrsModel::Geographic, 64, 64).unwrap();
        let wgs = gb_am.bounds_wgs84();
        assert!(wgs.iter().all(|v| v.is_finite()));
        assert!((wgs[1] - (-10.0)).abs() < 1e-6);
        assert!((wgs[3] - 10.0).abs() < 1e-6);

        // Arctic polar stereographic (UPS North, EPSG:32661) covering the North Pole
        let gb_pole = GeoBox::centered_utm(0.0, 89.0, 64, 64, 10_000.0).unwrap();
        let wgs_pole = gb_pole.bounds_wgs84();
        assert!(wgs_pole.iter().all(|v| v.is_finite()));
        assert!(wgs_pole[3] > 88.0);
    }

    #[test]
    fn from_bbox_resolution_snap_origin_aligns_adjacent_grids() {
        let crs = CrsModel::from_epsg(32631).unwrap();
        let g1 =
            GeoBox::from_bbox_resolution([103.2, 201.7, 248.9, 349.1], crs.clone(), 10.0, 10.0, true)
                .unwrap();
        let g2 =
            GeoBox::from_bbox_resolution([248.9, 201.7, 391.4, 349.1], crs, 10.0, 10.0, true)
                .unwrap();

        // Both origins snap to exact multiples of 10.0
        assert_eq!(g1.affine.c, 100.0);
        assert_eq!(g1.affine.f, 350.0);
        assert_eq!(g2.affine.c, 240.0);
        assert_eq!(g2.affine.f, 350.0);

        // The pixel grid offset between g1 and g2 is an exact integer number of pixels
        let col_offset = (g2.affine.c - g1.affine.c) / g1.affine.a;
        let row_offset = (g2.affine.f - g1.affine.f) / g1.affine.e;
        assert_eq!(col_offset, col_offset.round());
        assert_eq!(row_offset, row_offset.round());

        // Overflow / absurd dimension cap checks
        let huge = GeoBox::from_bbox_resolution(
            [0.0, 0.0, 1e12, 1e12],
            CrsModel::Epsg3857,
            1.0,
            1.0,
            false,
        );
        assert!(matches!(huge, Err(TmsError::InvalidGeoBox(_))));

        // Exceeding DEFAULT_MAX_GEOBOX_DIM (65_536) is rejected by default...
        let over_cap = GeoBox::from_bbox_resolution(
            [0.0, 0.0, 70_000.0, 100.0],
            crate::CrsModel::Epsg3857,
            1.0,
            1.0,
            false,
        );
        assert!(matches!(over_cap, Err(TmsError::InvalidGeoBox(_))));

        // ...while from_bbox_resolution_capped allows overriding the cap explicitly.
        let allowed = GeoBox::from_bbox_resolution_capped(
            [0.0, 0.0, 70_000.0, 100.0],
            crate::CrsModel::Epsg3857,
            1.0,
            1.0,
            false,
            100_000,
        )
        .unwrap();
        assert_eq!((allowed.width, allowed.height), (70_000, 100));
        assert_eq!(allowed.affine, crate::Affine2D::from_gdal([0.0, 1.0, 0.0, 100.0, 0.0, -1.0]));

        // Zero max_dim and non-positive / non-finite resolutions are rejected.
        assert!(matches!(
            GeoBox::from_bbox_resolution_capped([0.0, 0.0, 10.0, 10.0], CrsModel::Epsg3857, 1.0, 1.0, false, 0),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::from_bbox_resolution([0.0, 0.0, 10.0, 10.0], CrsModel::Epsg3857, 0.0, 1.0, false),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::from_bbox_resolution([0.0, 0.0, 10.0, 10.0], CrsModel::Epsg3857, f64::NAN, 1.0, false),
            Err(TmsError::InvalidGeoBox(_))
        ));
    }

    #[test]
    fn centered_utm_constructs_snapped_metric_grid() {
        let gb = GeoBox::centered_utm(-122.4194, 37.7749, 256, 256, 10.0).unwrap();
        assert_eq!(gb.crs, CrsModel::from_epsg(32610).unwrap());
        assert_eq!((gb.width, gb.height), (256, 256));
        assert_eq!(gb.affine.a, 10.0);
        assert_eq!(gb.affine.e, -10.0);
        assert_eq!(gb.affine.c % 10.0, 0.0);
        assert_eq!(gb.affine.f % 10.0, 0.0);

        // Center of GeoBox projects back close to San Francisco
        let (cx, cy) = gb.pixel_ul(128, 128);
        let (lon, lat) = gb.crs.to_lonlat_deg(cx, cy);
        assert!((lon - (-122.4194)).abs() < 1e-3);
        assert!((lat - 37.7749).abs() < 1e-3);
    }

    #[test]
    fn rejects_invalid_geobox_inputs() {
        let crs = CrsModel::Epsg3857;
        let id = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        };
        // Zero dims
        assert!(GeoBox::new(crs.clone(), id, 0, 10).is_err());
        assert!(GeoBox::new(crs.clone(), id, 10, 0).is_err());
        // Singular affine (det = 0)
        let singular = Affine2D {
            a: 1.0,
            b: 2.0,
            c: 0.0,
            d: 2.0,
            e: 4.0,
            f: 0.0,
        };
        assert!(GeoBox::new(crs.clone(), singular, 10, 10).is_err());
        // NaN coefficient
        let nan_aff = Affine2D {
            a: f64::NAN,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        };
        assert!(GeoBox::new(crs.clone(), nan_aff, 10, 10).is_err());
        // Non-geographic inverted X bbox rejected
        assert!(GeoBox::from_bbox([10.0, 0.0, 5.0, 10.0], crs, 10, 10).is_err());
    }

    #[test]
    fn epsg_identity_is_tracked_and_inferred() {
        // Explicit TMS EPSG (projected non-Mercator LAEA)
        let laea = lookup_tms("EuropeanETRS89_LAEAQuad").unwrap();
        let gb_laea = GeoBox::from_tms_tile(laea, 0, 0, 0, None).unwrap();
        assert_eq!(gb_laea.epsg(), Some(3035));
        assert_eq!(gb_laea.pad_pixels(2).unwrap().epsg(), Some(3035));
        assert_eq!(gb_laea.crop_halo(2).unwrap().epsg(), Some(3035));

        // centered_utm populates UTM and UPS codes
        let gb_sf = GeoBox::centered_utm(-122.4194, 37.7749, 64, 64, 10.0).unwrap();
        assert_eq!(gb_sf.epsg(), Some(32610));
        let gb_pole = GeoBox::centered_utm(0.0, 89.0, 64, 64, 10_000.0).unwrap();
        assert_eq!(gb_pole.epsg(), Some(32661));

        // from_bbox_epsg preserves arbitrary EPSG codes
        let gb_5070 =
            GeoBox::from_bbox_epsg([0.0, 0.0, 1000.0, 1000.0], 5070, 32, 32).unwrap();
        assert_eq!(gb_5070.epsg(), Some(5070));

        // from_bbox infers 3857, 4326, 3395, and WGS84 UTM North/South
        assert_eq!(
            GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], CrsModel::Epsg3857, 8, 8)
                .unwrap()
                .epsg(),
            Some(3857)
        );
        assert_eq!(
            GeoBox::from_bbox([0.0, 0.0, 1.0, 1.0], CrsModel::Geographic, 8, 8)
                .unwrap()
                .epsg(),
            Some(4326)
        );
        assert_eq!(
            GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], CrsModel::WorldMercator, 8, 8)
                .unwrap()
                .epsg(),
            Some(3395)
        );
        assert_eq!(
            GeoBox::from_bbox(
                [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0],
                CrsModel::from_epsg(32610).unwrap(),
                8,
                8
            )
            .unwrap()
            .epsg(),
            Some(32610)
        );
        assert_eq!(
            GeoBox::from_bbox(
                [500_000.0, 6_000_000.0, 501_000.0, 6_001_000.0],
                CrsModel::from_epsg(32755).unwrap(),
                8,
                8
            )
            .unwrap()
            .epsg(),
            Some(32755)
        );

        // Resolved projected CRSes (e.g. Albers 5070, LAEA 3035) preserve their EPSG identity
        let albers_5070 = CrsModel::from_epsg(5070).unwrap();
        let gb_5070_from_model =
            GeoBox::from_bbox([0.0, 0.0, 1000.0, 1000.0], albers_5070, 8, 8).unwrap();
        assert_eq!(gb_5070_from_model.epsg(), Some(5070));
        assert_eq!(gb_5070_from_model.clone().try_with_epsg(5070).unwrap().epsg(), Some(5070));
        assert!(matches!(
            gb_5070_from_model.try_with_epsg(4326),
            Err(TmsError::CrsMismatch {
                expected: Some(5070),
                actual: 4326,
            })
        ));

        let laea_3035 = CrsModel::from_epsg(3035).unwrap();
        let gb_3035 = GeoBox::from_bbox([2_500_000.0, 1_500_000.0, 2_501_000.0, 1_501_000.0], laea_3035, 8, 8).unwrap();
        assert_eq!(gb_3035.epsg(), Some(3035));

        // Unregistered custom projection returns None rather than 4326, and rejects conflicting tags
        let custom_crs = CrsModel::TransverseMercator(cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ));
        let gb_custom =
            GeoBox::from_bbox([0.0, 0.0, 1000.0, 1000.0], custom_crs, 8, 8).unwrap();
        assert_eq!(gb_custom.epsg(), None);
        assert!(matches!(
            gb_custom.try_with_epsg(4326),
            Err(TmsError::CrsMismatch {
                expected: None,
                actual: 4326,
            })
        ));
    }

    #[test]
    fn window_of_round_trips_an_integer_window_on_a_rotated_grid() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        let affine = Affine2D {
            a: 10.0,
            b: 3.0,
            c: 500_000.0,
            d: -2.0,
            e: 8.0,
            f: 4_100_000.0,
        };
        let parent = GeoBox::new(crs.clone(), affine, 10, 8).unwrap();
        let window = PixelWindow::new(3..8, 2..6).unwrap();
        let child = parent.window(window.clone()).unwrap();
        assert_eq!(parent.window_of(&child).unwrap(), window);

        let (c, f) = affine.forward(3.49, 2.0);
        let fractional = GeoBox::new(crs, Affine2D { c, f, ..affine }, 5, 4).unwrap();
        assert!(parent.window_of(&fractional).is_err());
    }

    #[test]
    fn window_of_rejects_crs_basis_fractional_and_out_of_parent() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        let affine = Affine2D {
            a: 10.0,
            b: 3.0,
            c: 500_000.0,
            d: -2.0,
            e: 8.0,
            f: 4_100_000.0,
        };
        let parent = GeoBox::new(crs.clone(), affine, 10, 8).unwrap();

        // Full-parent identity window round-trips
        assert_eq!(
            parent.window_of(&parent).unwrap(),
            PixelWindow::new(0..10, 0..8).unwrap()
        );

        // Numerical noise well within SUBPIXEL_TOLERANCE is accepted
        let (c_jit, f_jit) = affine.forward(3.0 + 1e-9, 2.0 - 1e-9);
        let jittered = GeoBox::new(
            crs.clone(),
            Affine2D {
                c: c_jit,
                f: f_jit,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert_eq!(
            parent.window_of(&jittered).unwrap(),
            PixelWindow::new(3..8, 2..6).unwrap()
        );

        // Incompatible CRS
        let other_crs = CrsModel::from_epsg(32611).unwrap();
        let wrong_crs = GeoBox::new(other_crs, affine, 5, 4).unwrap();
        assert!(matches!(
            parent.window_of(&wrong_crs),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Conflicting EPSG tag even with same CrsModel (e.g. direct field mutation)
        let mut wrong_epsg = parent.window(PixelWindow::new(0..5, 0..4).unwrap()).unwrap();
        wrong_epsg.epsg = Some(4326);
        assert!(matches!(
            parent.window_of(&wrong_epsg),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Incompatible pixel basis (scale mismatch)
        let wrong_scale = GeoBox::new(
            crs.clone(),
            Affine2D {
                a: 10.1,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&wrong_scale),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Incompatible pixel basis (rotation/shear mismatch)
        let wrong_rot = GeoBox::new(
            crs.clone(),
            Affine2D {
                b: 3.1,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&wrong_rot),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Fractional row placement
        let (c_fr, f_fr) = affine.forward(3.0, 2.01);
        let frac_row = GeoBox::new(
            crs.clone(),
            Affine2D {
                c: c_fr,
                f: f_fr,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&frac_row),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Negative start (outside parent on left/top)
        let (c_neg, f_neg) = affine.forward(-1.0, 0.0);
        let neg_start = GeoBox::new(
            crs.clone(),
            Affine2D {
                c: c_neg,
                f: f_neg,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&neg_start),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // End exceeding parent width / height
        let (c_oob, f_oob) = affine.forward(6.0, 2.0);
        let oob_col = GeoBox::new(
            crs.clone(),
            Affine2D {
                c: c_oob,
                f: f_oob,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&oob_col),
            Err(TmsError::InvalidGeoBox(_))
        ));

        let (c_oob_r, f_oob_r) = affine.forward(0.0, 5.0);
        let oob_row = GeoBox::new(
            crs,
            Affine2D {
                c: c_oob_r,
                f: f_oob_r,
                ..affine
            },
            5,
            4,
        )
        .unwrap();
        assert!(matches!(
            parent.window_of(&oob_row),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // GeoBox::window rejects out-of-bounds window
        assert!(matches!(
            parent.window(PixelWindow::new(3..11, 2..6).unwrap()),
            Err(TmsError::InvalidGeoBox(_))
        ));
    }

    #[test]
    fn from_bounds_and_from_bbox_edge_cases_and_invalid_bounds() {
        let b = Bounds::new(10.0, 20.0, 30.0, 40.0);
        let gb = GeoBox::from_bounds(b, CrsModel::Geographic, Size::new(20, 40)).unwrap();
        assert_eq!(gb.size(), Size::new(20, 40));
        assert_eq!(gb.bounds(), [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(gb.epsg(), Some(4326));

        // Empty / degenerate / inverted Y / non-finite bounds rejected
        for bad_bbox in [
            [10.0, 20.0, 10.0, 40.0],
            [10.0, 20.0, 30.0, 20.0],
            [10.0, 40.0, 30.0, 20.0],
            [f64::NAN, 0.0, 10.0, 10.0],
            [0.0, 0.0, f64::INFINITY, 10.0],
        ] {
            assert!(
                matches!(
                    GeoBox::from_bbox(bad_bbox, CrsModel::Geographic, 10, 10),
                    Err(TmsError::InvalidGeoBox(_))
                ),
                "expected InvalidGeoBox for {bad_bbox:?}"
            );
        }
        assert!(matches!(
            GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::Geographic, 0, 10),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::Geographic, 10, 0),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Geographic antimeridian bbox unwraps max_x += 360.0
        let am = GeoBox::from_bbox([170.0, -5.0, -170.0, 5.0], CrsModel::Geographic, 20, 10).unwrap();
        assert_bounds_close(am.bounds(), [170.0, -5.0, 190.0, 5.0], 1e-12);

        // Unknown EPSG rejected by from_bbox_epsg
        assert!(matches!(
            GeoBox::from_bbox_epsg([0.0, 0.0, 10.0, 10.0], 65534, 10, 10),
            Err(TmsError::Proj(cogzilla_proj::ProjError::UnsupportedCrs { .. }))
        ));

        // centered_utm invalid arguments
        assert!(matches!(
            GeoBox::centered_utm(0.0, 0.0, 0, 10, 10.0),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::centered_utm(0.0, 0.0, 10, 10, 0.0),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::centered_utm(0.0, 0.0, 10, 10, f64::NAN),
            Err(TmsError::InvalidGeoBox(_))
        ));
        assert!(matches!(
            GeoBox::centered_utm(0.0, 95.0, 10, 10, 10.0),
            Err(TmsError::InvalidCoord { .. })
        ));
    }

    #[test]
    fn pad_crop_snap_and_epsg_validation_edge_cases() {
        let gb = GeoBox::from_bbox([103.2, 201.7, 248.9, 349.1], CrsModel::Epsg3857, 16, 16).unwrap();
        assert_eq!(gb.pad_pixels(0).unwrap(), gb);
        assert_eq!(gb.crop_halo(0).unwrap(), gb);
        assert!(matches!(gb.pad_pixels(u32::MAX), Err(TmsError::InvalidGeoBox(_))));
        assert!(matches!(gb.crop_halo(u32::MAX), Err(TmsError::InvalidGeoBox(_))));

        // Unsnapped from_bbox_resolution preserves exact [min_x, max_y] origin
        let unsnapped =
            GeoBox::from_bbox_resolution([103.2, 201.7, 248.9, 349.1], CrsModel::Epsg3857, 10.0, 10.0, false)
                .unwrap();
        assert_eq!(unsnapped.affine.c, 103.2);
        assert_eq!(unsnapped.affine.f, 349.1);
        assert_eq!((unsnapped.width, unsnapped.height), (15, 15));

        // validated_epsg returns inferred EPSG when None, and detects mutated conflicting EPSG
        let mut tagged = gb.clone();
        tagged.epsg = None;
        assert_eq!(tagged.validated_epsg().unwrap(), Some(3857));
        tagged.epsg = Some(4326);
        assert!(matches!(
            tagged.validated_epsg(),
            Err(TmsError::CrsMismatch {
                expected: Some(3857),
                actual: 4326,
            })
        ));
        // Unknown EPSG code conflicts with known CRS EPSG
        assert!(matches!(
            gb.clone().try_with_epsg(65534),
            Err(TmsError::CrsMismatch {
                expected: Some(3857),
                actual: 65534,
            })
        ));
        // Unregistered custom CRS allows attaching an unknown custom EPSG code
        let custom_crs = CrsModel::TransverseMercator(cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ));
        let custom_gb = GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], custom_crs, 10, 10)
            .unwrap()
            .try_with_epsg(65534)
            .unwrap();
        assert_eq!(custom_gb.validated_epsg().unwrap(), Some(65534));
    }

    #[test]
    fn window_and_window_of_additional_error_paths() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        let parent =
            GeoBox::from_bbox([500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0], crs, 100, 100)
                .unwrap();

        // Row end out of bounds in window()
        assert!(matches!(
            parent.window(PixelWindow::new(0..10, 90..101).unwrap()),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Window preserves EPSG identity
        let sub = parent.window(PixelWindow::new(10..30, 20..50).unwrap()).unwrap();
        assert_eq!(sub.epsg(), Some(32610));
        assert_eq!(parent.window_of(&sub).unwrap(), PixelWindow::new(10..30, 20..50).unwrap());

        // Mutated zero-width child rejected by window_of
        let mut zero_child = sub.clone();
        zero_child.width = 0;
        assert!(matches!(
            parent.window_of(&zero_child),
            Err(TmsError::InvalidGeoBox(_))
        ));

        // Mutated singular parent rejected by window_of
        let mut singular_parent = parent.clone();
        singular_parent.affine.a = 0.0;
        singular_parent.affine.b = 0.0;
        assert!(matches!(
            singular_parent.window_of(&sub),
            Err(TmsError::InvalidGeoBox(_))
        ));
    }
}
