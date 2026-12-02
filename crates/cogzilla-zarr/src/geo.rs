//! Georeferencing from 1-D Zarr coordinate arrays (#369):
//! - X / Y coordinate variable discovery (by dimension names, CF `axis`/`standard_name`, and
//!   TiTiler fallback name lists)
//! - 1-D coordinate array reading through the codec chain
//! - Strict regularity check (refusing irregular or curvilinear grids by name and index)
//! - Half-cell-center affine derivation (handling ascending & descending Y by sign)
//! - `0..360` longitude normalization to `-180..180` reusing `cogzilla_proj::normalize_geographic_lon`

use std::sync::Arc;

use cogzilla_proj::{CrsModel, LonDomain, geodesic_inverse, normalize_geographic_lon};
use cogzilla_raster::Affine2D;
use serde_json::Value;

use crate::crs::{ZarrCrs, resolve_crs, resolve_crs_with_units_inner};
use crate::curvilinear::CurvilinearGrid2D;
use crate::{
    ArrayMeta, ArrangedDims, GroupView, SampleType, ZarrCaps, ZarrError, ZarrStore, arrange_dims,
    ChunkWindowRequest, decode_chunk_bytes, decode_string_chunk,
};

const X_NAMES: &[&str] = &["x", "X", "lon", "LON", "longitude", "LONGITUDE", "long", "nav_lon", "xc"];
const Y_NAMES: &[&str] = &["y", "Y", "lat", "LAT", "latitude", "LATITUDE", "nav_lat", "yc"];

const X_STD_NAMES: &[&str] = &["longitude", "projection_x_coordinate", "grid_longitude"];
const Y_STD_NAMES: &[&str] = &["latitude", "projection_y_coordinate", "grid_latitude"];

/// Strictly monotonic 1-D coordinate axis supporting O(log N) binary-search fractional index lookup.
#[derive(Debug, Clone)]
pub struct RectilinearAxis {
    pub centers: Vec<f64>,
    pub ascending: bool,
    pub edge_lo: f64,
    pub edge_hi: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub median_step: f64,
}

impl RectilinearAxis {
    /// Validate strict monotonicity (ascending or descending) and finite values.
    pub fn from_centers(dim: &str, vals: &[f64]) -> Result<Self, ZarrError> {
        if vals.len() < 2 {
            return Err(ZarrError::IrregularGrid {
                dim: dim.to_string(),
                index: 0,
                detail: format!("need at least 2 coordinate values, got {}", vals.len()),
            });
        }
        for (i, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(ZarrError::IrregularGrid {
                    dim: dim.to_string(),
                    index: i,
                    detail: format!("non-finite coordinate value {v}"),
                });
            }
        }
        let d0 = vals[1] - vals[0];
        if !d0.is_finite() || d0 == 0.0 {
            return Err(ZarrError::IrregularGrid {
                dim: dim.to_string(),
                index: 1,
                detail: format!("duplicate or invalid coordinate spacing ({} -> {})", vals[0], vals[1]),
            });
        }
        let ascending = d0 > 0.0;
        let mut steps = Vec::with_capacity(vals.len() - 1);
        steps.push(d0.abs());
        for i in 1..vals.len() - 1 {
            let d = vals[i + 1] - vals[i];
            let valid = if ascending { d > 0.0 } else { d < 0.0 };
            if !valid || !d.is_finite() {
                return Err(ZarrError::IrregularGrid {
                    dim: dim.to_string(),
                    index: i + 1,
                    detail: format!(
                        "non-monotonic coordinate transition at index {} ({} -> {}, expected {})",
                        i + 1,
                        vals[i],
                        vals[i + 1],
                        if ascending { "strictly increasing" } else { "strictly decreasing" }
                    ),
                });
            }
            steps.push(d.abs());
        }
        steps.sort_by(f64::total_cmp);
        let median_step = steps[steps.len() / 2];

        let n = vals.len();
        let edge_lo = vals[0] - 0.5 * (vals[1] - vals[0]);
        let edge_hi = vals[n - 1] + 0.5 * (vals[n - 1] - vals[n - 2]);
        Ok(Self {
            centers: vals.to_vec(),
            ascending,
            edge_lo,
            edge_hi,
            min_val: edge_lo.min(edge_hi),
            max_val: edge_lo.max(edge_hi),
            median_step,
        })
    }

    /// Shift all coordinate centers and edges uniformly by `delta`.
    pub fn shift(&mut self, delta: f64) {
        for v in &mut self.centers {
            *v += delta;
        }
        self.edge_lo += delta;
        self.edge_hi += delta;
        self.min_val += delta;
        self.max_val += delta;
    }

    /// Outer pixel edge coordinate for pixel boundary `idx` in `0..=centers.len()`.
    #[inline]
    pub fn edge(&self, idx: usize) -> f64 {
        let n = self.centers.len();
        if idx == 0 {
            self.edge_lo
        } else if idx >= n {
            self.edge_hi
        } else {
            0.5 * (self.centers[idx - 1] + self.centers[idx])
        }
    }

    /// Map fractional pixel coordinate `pos` (`0.5` = center of pixel `0`) to CRS coordinate.
    #[inline]
    pub fn pixel_to_coord(&self, pos: f64) -> f64 {
        let n = self.centers.len();
        if pos <= 0.5 {
            self.centers[0] + (pos - 0.5) * (self.centers[1] - self.centers[0])
        } else if pos >= (n as f64) - 0.5 {
            self.centers[n - 1] + (pos - ((n as f64) - 0.5)) * (self.centers[n - 1] - self.centers[n - 2])
        } else {
            let i = ((pos - 0.5).floor() as usize).min(n - 2);
            let t = (pos - 0.5) - (i as f64);
            self.centers[i] + t * (self.centers[i + 1] - self.centers[i])
        }
    }

    /// Map CRS coordinate `val` to fractional pixel coordinate via sign-aware O(log N) binary search.
    #[inline]
    pub fn coord_to_pixel(&self, val: f64) -> f64 {
        let n = self.centers.len();
        if (self.ascending && val < self.centers[0]) || (!self.ascending && val > self.centers[0]) {
            return 0.5 + (val - self.centers[0]) / (self.centers[1] - self.centers[0]);
        }
        if (self.ascending && val > self.centers[n - 1])
            || (!self.ascending && val < self.centers[n - 1])
        {
            return ((n as f64) - 0.5)
                + (val - self.centers[n - 1]) / (self.centers[n - 1] - self.centers[n - 2]);
        }
        let idx = if self.ascending {
            self.centers.partition_point(|&c| c <= val)
        } else {
            self.centers.partition_point(|&c| c >= val)
        };
        let i = idx.saturating_sub(1).min(n - 2);
        let t = (val - self.centers[i]) / (self.centers[i + 1] - self.centers[i]);
        (i as f64) + 0.5 + t
    }
}

/// Non-uniform monotonic 1-D rectilinear grid (`x(col)`, `y(row)`).
#[derive(Debug, Clone)]
pub struct RectilinearGrid {
    pub x: RectilinearAxis,
    pub y: RectilinearAxis,
}

/// Spatial coordinate mapping model for a Zarr array (#369, #783).
#[derive(Debug, Clone)]
pub enum ZarrGrid {
    /// Uniform affine fast path:
    /// `affine.forward(col + 0.5, row + 0.5) == (x[col], y[row])`.
    Regular(Affine2D),
    /// Strictly monotonic (ascending or descending) non-uniform 1-D rectilinear grid.
    Rectilinear1D(RectilinearGrid),
    /// 2-D curvilinear `(lon(y, x), lat(y, x))` grid with `16×16` patch AABB BVH + Newton-Raphson.
    Curvilinear2D(Arc<CurvilinearGrid2D>),
}

/// Complete georeferencing derived for a 2-D or N-D Zarr array.
#[derive(Debug, Clone)]
pub struct ZarrGeo {
    pub crs: ZarrCrs,
    /// Spatial coordinate mapping model (uniform affine, monotonic 1D, or 2D curvilinear).
    pub grid: ZarrGrid,
    /// Array width in pixels along `x_axis`.
    pub width: u32,
    /// Array height in pixels along `y_axis`.
    pub height: u32,
    /// Outer spatial bounds `[minx, miny, maxx, maxy]` in the array's CRS (half a cell outside
    /// the first and last coordinate centers).
    pub bounds: [f64; 4],
    /// Name of the X coordinate variable used.
    pub x_dim: String,
    /// Name of the Y coordinate variable used.
    pub y_dim: String,
    /// True when the source X coordinate array was in `0..360` geographic longitude and normalized
    /// to `[-180..180]`.
    pub lon_0_360: bool,
    /// Column shift when a global `0..360` array wraps across `180°`: logical column `c` maps to
    /// source column `(c + shift) % width`. `0` when no column wrap is needed.
    pub lon_wrap_shift: u32,
}

impl ZarrGeo {
    /// True iff the spatial grid is a uniform affine transform (`ZarrGrid::Regular`).
    #[inline]
    pub fn is_regular(&self) -> bool {
        matches!(self.grid, ZarrGrid::Regular(_))
    }

    /// Borrow the underlying uniform [`Affine2D`] when `self.grid` is [`ZarrGrid::Regular`].
    #[inline]
    pub fn regular_affine(&self) -> Option<&Affine2D> {
        match &self.grid {
            ZarrGrid::Regular(aff) => Some(aff),
            ZarrGrid::Rectilinear1D(_) | ZarrGrid::Curvilinear2D(_) => None,
        }
    }

    /// Machine-readable grid classification (`"regular"`, `"rectilinear"`, or `"curvilinear"`).
    #[inline]
    pub fn grid_type_label(&self) -> &'static str {
        match &self.grid {
            ZarrGrid::Regular(_) => "regular",
            ZarrGrid::Rectilinear1D(_) => "rectilinear",
            ZarrGrid::Curvilinear2D(_) => "curvilinear",
        }
    }

    /// Map pixel coordinate `(col, row)` (where `0.5, 0.5` is pixel `(0, 0)` center) to native CRS
    /// `(x, y)`.
    #[inline]
    pub fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        match &self.grid {
            ZarrGrid::Regular(aff) => aff.forward(col, row),
            ZarrGrid::Rectilinear1D(rect) => {
                (rect.x.pixel_to_coord(col), rect.y.pixel_to_coord(row))
            }
            ZarrGrid::Curvilinear2D(curv) => curv.pixel_to_crs(col, row),
        }
    }

    /// Native longitudinal span `(x_lo, x_hi)` in pixel outer coordinates `[0..width]` when the
    /// grid is geographic and 1-D (regular or rectilinear).
    pub fn native_x_span(&self) -> Option<(f64, f64)> {
        if !self.crs.model.is_geographic() {
            return None;
        }
        match &self.grid {
            ZarrGrid::Regular(aff) => {
                let x0 = aff.forward(0.0, 0.0).0;
                let x1 = aff.forward(self.width as f64, 0.0).0;
                Some((x0.min(x1), x0.max(x1)))
            }
            ZarrGrid::Rectilinear1D(rect) => Some((rect.x.min_val, rect.x.max_val)),
            ZarrGrid::Curvilinear2D(_) => None,
        }
    }

    /// Canonical longitude domain (`0..360` wrap, `[-360..0]` wrap, and `#862` global half-cell
    /// antimeridian clamp) for this Zarr grid.
    #[inline]
    pub fn lon_domain(&self) -> LonDomain {
        match &self.grid {
            ZarrGrid::Regular(aff) => self.crs.model.lon_domain(aff, self.width),
            ZarrGrid::Rectilinear1D(rect) => {
                if !self.crs.model.is_geographic()
                    && !matches!(self.crs.model.unshifted(), CrsModel::RotatedPole(_))
                {
                    return LonDomain::NONE;
                }
                LonDomain::from_bounds(rect.x.min_val, rect.x.max_val, self.width)
            }
            ZarrGrid::Curvilinear2D(_) => LonDomain::NONE,
        }
    }

    /// Returns `Some(min_lon)` when this is a Geographic 1-D grid in `0..360` longitude domain.
    #[inline]
    pub fn geographic_0_360_min_lon(&self) -> Option<f64> {
        self.lon_domain().wrap_lo
    }

    /// Returns `Some(max_lon)` when this is a Geographic 1-D grid in negative `[-360..0]` domain.
    #[inline]
    pub fn geographic_neg_180_max_lon(&self) -> Option<f64> {
        self.lon_domain().wrap_hi
    }

    /// Map native CRS `(sx, sy)` to fractional pixel coordinate `(col, row)`, wrapping `0..360` or
    /// `-180..0` geographic longitudes (and applying the `#862` global half-cell clamp) when needed.
    #[inline]
    pub fn crs_to_pixel(&self, sx: f64, sy: f64) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let sx = self.lon_domain().wrap_lon_into_domain(sx);
        self.crs_to_pixel_unwrapped(sx, sy)
    }

    /// Map native CRS `(sx, sy)` to fractional pixel coordinate `(col, row)` using a coherent
    /// [`crate::CurvilinearCursor`] for 2-D curvilinear swaths (falling back to regular/rectilinear
    /// mapping for non-curvilinear grids).
    #[inline]
    pub fn crs_to_pixel_with_cursor(
        &self,
        sx: f64,
        sy: f64,
        cursor: &mut crate::CurvilinearCursor,
    ) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let sx = self.lon_domain().wrap_lon_into_domain(sx);
        match &self.grid {
            ZarrGrid::Curvilinear2D(curv) => curv.crs_to_pixel_with_cursor(sx, sy, cursor),
            _ => self.crs_to_pixel_unwrapped(sx, sy),
        }
    }

    /// Map native CRS `(sx, sy)` to fractional pixel coordinate `(col, row)` WITHOUT applying
    /// per-point `±360°` wrapping (used when polygon rings have already been uniformly shifted).
    #[inline]
    pub fn crs_to_pixel_unwrapped(&self, sx: f64, sy: f64) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        match &self.grid {
            ZarrGrid::Regular(aff) => aff.invert().map(|inv| inv.forward(sx, sy)),
            ZarrGrid::Rectilinear1D(rect) => {
                Some((rect.x.coord_to_pixel(sx), rect.y.coord_to_pixel(sy)))
            }
            ZarrGrid::Curvilinear2D(curv) => curv.crs_to_pixel(sx, sy),
        }
    }

    /// Map WGS84 `(lon, lat)` degrees to fractional pixel coordinate `(col, row)`.
    #[inline]
    pub fn lonlat_to_pixel(&self, lon: f64, lat: f64) -> Option<(f64, f64)> {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 + 1e-9 {
            return None;
        }
        let (sx, sy) = self.crs.model.from_lonlat_deg(lon, lat);
        self.crs_to_pixel(sx, sy)
    }

    /// Compute covering pixel rectangle `[x0, y0, x1, y1]` (clamped to `[0..width, 0..height]`)
    /// for a bounding box in this grid's native CRS.
    pub fn covering_pixel_bounds_for_crs_bbox(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Option<[u32; 4]> {
        if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
            return None;
        }
        if let ZarrGrid::Curvilinear2D(curv) = &self.grid {
            return curv.covering_pixel_bounds_for_crs_bbox(min_x, min_y, max_x, max_y);
        }
        if let Some(lo) = self.lon_domain().wrap_lo
            && min_x < lo
            && max_x >= lo
        {
            // Bbox straddles the 0° seam of a 0..360 grid: include full longitude range.
            let y_bounds = self.covering_y_bounds(min_y, max_y)?;
            return Some([0, y_bounds[0], self.width, y_bounds[1]]);
        }
        let mut c_min = f64::INFINITY;
        let mut c_max = f64::NEG_INFINITY;
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        for (x, y) in [
            (min_x, min_y),
            (max_x, min_y),
            (min_x, max_y),
            (max_x, max_y),
        ] {
            if let Some((c, r)) = self.crs_to_pixel(x, y) {
                c_min = c_min.min(c);
                c_max = c_max.max(c);
                r_min = r_min.min(r);
                r_max = r_max.max(r);
            }
        }
        if !c_min.is_finite() || !r_min.is_finite() {
            return None;
        }
        let x0 = (c_min.floor().max(0.0) as u32).min(self.width);
        let y0 = (r_min.floor().max(0.0) as u32).min(self.height);
        let x1 = (c_max.ceil().max(0.0) as u32).min(self.width);
        let y1 = (r_max.ceil().max(0.0) as u32).min(self.height);
        (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
    }

    fn covering_y_bounds(&self, min_y: f64, max_y: f64) -> Option<[u32; 2]> {
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        let mid_x = 0.5 * (self.bounds[0] + self.bounds[2]);
        for y in [min_y, max_y] {
            if let Some((_, r)) = self.crs_to_pixel_unwrapped(mid_x, y) {
                r_min = r_min.min(r);
                r_max = r_max.max(r);
            }
        }
        if !r_min.is_finite() {
            return None;
        }
        let y0 = (r_min.floor().max(0.0) as u32).min(self.height);
        let y1 = (r_max.ceil().max(0.0) as u32).min(self.height);
        (y0 < y1).then_some([y0, y1])
    }

    /// Nominal spatial step in native CRS units (used for multiscale overview selection).
    pub fn nominal_resolution(&self) -> f64 {
        match &self.grid {
            ZarrGrid::Regular(aff) => aff.a.abs().min(aff.e.abs()).max(1e-9),
            ZarrGrid::Rectilinear1D(rect) => rect.x.median_step.min(rect.y.median_step).max(1e-9),
            ZarrGrid::Curvilinear2D(curv) => curv.median_step.max(1e-9),
        }
    }

    /// Nominal ground resolution in metres per pixel at raster center.
    pub fn estimate_ground_m_per_px(&self) -> f64 {
        if let ZarrGrid::Curvilinear2D(curv) = &self.grid {
            return curv.estimate_ground_m_per_px(&self.crs.model);
        }
        let cx = (self.width as f64) * 0.5;
        let cy = (self.height as f64) * 0.5;
        let (sx0, sy0) = self.pixel_to_crs(cx, cy);
        let (sxx, syx) = self.pixel_to_crs(cx + 1.0, cy);
        let (sxy, syy) = self.pixel_to_crs(cx, cy + 1.0);
        let (lo0, la0) = self.crs.model.to_lonlat_deg(sx0, sy0);
        let (lox, lax) = self.crs.model.to_lonlat_deg(sxx, syx);
        let (loy, lay) = self.crs.model.to_lonlat_deg(sxy, syy);
        if !(lo0.is_finite()
            && la0.is_finite()
            && lox.is_finite()
            && lax.is_finite()
            && loy.is_finite()
            && lay.is_finite())
        {
            return 0.0;
        }
        let dx_m = geodesic_inverse(lo0, la0, lox, lax).distance_m;
        let dy_m = geodesic_inverse(lo0, la0, loy, lay).distance_m;
        dx_m.min(dy_m).max(0.0)
    }

    /// Outer WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`.
    pub fn wgs84_bounds(&self) -> [f64; 4] {
        match &self.grid {
            ZarrGrid::Regular(aff) => self.crs.model.wgs84_bounds(aff, None, self.width, self.height),
            ZarrGrid::Rectilinear1D(_) => {
                if self.crs.model.is_wgs84_degrees() {
                    if self.lon_0_360
                        && self.lon_wrap_shift > 0
                        && self.bounds[2] - self.bounds[0] >= 359.0
                    {
                        return [-180.0, self.bounds[1], 180.0, self.bounds[3]];
                    }
                    return self.bounds;
                }
                self.sample_edge_wgs84_bounds()
            }
            ZarrGrid::Curvilinear2D(curv) => curv.wgs84_bounds(&self.crs.model),
        }
    }

    fn sample_edge_wgs84_bounds(&self) -> [f64; 4] {
        let w = self.width as f64;
        let h = self.height as f64;
        let mut min_lon = f64::INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut crosses_am = false;
        let steps = 16usize;
        let mut visit_edge = |pts: Vec<(f64, f64)>| {
            let mut prev_lon: Option<f64> = None;
            for (col, row) in pts {
                let (sx, sy) = self.pixel_to_crs(col, row);
                if sx.is_finite() && sy.is_finite() {
                    let (lon, lat) = self.crs.model.to_lonlat_deg(sx, sy);
                    if lon.is_finite() && lat.is_finite() {
                        if let Some(pl) = prev_lon
                            && (lon - pl).abs() > 180.0
                        {
                            crosses_am = true;
                        }
                        prev_lon = Some(lon);
                        min_lon = min_lon.min(lon);
                        max_lon = max_lon.max(lon);
                        min_lat = min_lat.min(lat);
                        max_lat = max_lat.max(lat);
                    }
                }
            }
        };
        visit_edge((0..=steps).map(|i| (i as f64 / steps as f64 * w, 0.0)).collect());
        visit_edge((0..=steps).map(|i| (i as f64 / steps as f64 * w, h)).collect());
        visit_edge((0..=steps).map(|i| (0.0, i as f64 / steps as f64 * h)).collect());
        visit_edge((0..=steps).map(|i| (w, i as f64 / steps as f64 * h)).collect());
        if !min_lon.is_finite() || !min_lat.is_finite() {
            return [
                -180.0,
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                180.0,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            ];
        }
        if crosses_am {
            min_lon = -180.0;
            max_lon = 180.0;
        }
        [min_lon, min_lat, max_lon, max_lat]
    }
}

/// Resolve CRS + grid + bounds for `meta` inside `group` using environment-configured caps.
pub async fn resolve_geo(
    store: &dyn ZarrStore,
    group: &GroupView<'_>,
    meta: &ArrayMeta,
) -> Result<ZarrGeo, ZarrError> {
    let caps = ZarrCaps::from_env();
    resolve_geo_with_caps(store, group, meta, &caps).await
}

/// Resolve CRS + grid + bounds for `meta` inside `group` enforcing `caps`.
pub async fn resolve_geo_with_caps(
    store: &dyn ZarrStore,
    group: &GroupView<'_>,
    meta: &ArrayMeta,
    caps: &ZarrCaps,
) -> Result<ZarrGeo, ZarrError> {
    let dims = arrange_dims(meta)?;
    let initial_crs = resolve_crs(group, meta)?;
    let (h, w) = (meta.shape[dims.y_axis] as usize, meta.shape[dims.x_axis] as usize);

    let (y_name, x_name) = discover_xy_coord_names(group, &dims, meta, &initial_crs, h, w)?;
    let x_units = group
        .array(&x_name)
        .and_then(|a| a.attributes.get("units"))
        .and_then(serde_json::Value::as_str);
    let y_units = group
        .array(&y_name)
        .and_then(|a| a.attributes.get("units"))
        .and_then(serde_json::Value::as_str);
    let (crs, crs_defaulted) = resolve_crs_with_units_inner(group, meta, x_units, y_units)?;
    let y_meta = group.array(&y_name).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("Y coordinate array {y_name:?} not found in group"),
    })?;
    let x_meta = group.array(&x_name).ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!("X coordinate array {x_name:?} not found in group"),
    })?;

    if y_meta.rank() == 1 && x_meta.rank() == 1 {
        let y_vals =
            read_coord_1d_with_caps(store, &group.child_prefix(&y_name), y_meta, caps).await?;
        let x_vals =
            read_coord_1d_with_caps(store, &group.child_prefix(&x_name), x_meta, caps).await?;

        if y_vals.len() != h {
            return Err(ZarrError::IrregularGrid {
                dim: y_name,
                index: 0,
                detail: format!("Y coordinate length {} != array height {h}", y_vals.len()),
            });
        }
        if x_vals.len() != w {
            return Err(ZarrError::IrregularGrid {
                dim: x_name,
                index: 0,
                detail: format!("X coordinate length {} != array width {w}", x_vals.len()),
            });
        }
        if crs_defaulted {
            validate_defaulted_geographic_coords(&x_vals, &y_vals)?;
        }

        return derive_1d_geo_with_dtypes(
            crs,
            x_name,
            &x_vals,
            x_meta.dtype,
            y_name,
            &y_vals,
            y_meta.dtype,
        );
    }

    if y_meta.rank() == 2 && x_meta.rank() == 2 {
        let _ = y_meta.numeric_dtype()?;
        let _ = x_meta.numeric_dtype()?;
        let y_dims = resolve_2d_coord_dims(&y_name, y_meta, &dims, h, w)?;
        let x_dims = resolve_2d_coord_dims(&x_name, x_meta, &dims, h, w)?;

        // Enforce combined decoded byte cap BEFORE fetching any 2D coordinate chunks (#783).
        let y_bytes = (y_meta.shape[0] as usize)
            .saturating_mul(y_meta.shape[1] as usize)
            .saturating_mul(y_meta.dtype.bytes_per_sample());
        let x_bytes = (x_meta.shape[0] as usize)
            .saturating_mul(x_meta.shape[1] as usize)
            .saturating_mul(x_meta.dtype.bytes_per_sample());
        let total_bytes = y_bytes.saturating_add(x_bytes);
        if total_bytes > caps.max_curvilinear_coord_bytes {
            return Err(ZarrError::CapExceeded {
                kind: "curvilinear coordinate bytes",
                computed: total_bytes,
                cap: caps.max_curvilinear_coord_bytes,
            });
        }

        let (ys, xs) = futures_util::future::try_join(
            read_coord_2d_with_dims(store, &group.child_prefix(&y_name), y_meta, &y_dims),
            read_coord_2d_with_dims(store, &group.child_prefix(&x_name), x_meta, &x_dims),
        )
        .await?;
        if crs_defaulted {
            validate_defaulted_geographic_coords(&xs, &ys)?;
        }

        let is_geo = crs.model.is_geographic();
        let grid = Arc::new(CurvilinearGrid2D::new(
            &x_name,
            &y_name,
            w as u32,
            h as u32,
            xs,
            ys,
            is_geo,
        )?);
        let bounds = grid.bounds;
        let lon_0_360 = grid.lon_0_360;
        return Ok(ZarrGeo {
            crs,
            grid: ZarrGrid::Curvilinear2D(grid),
            width: w as u32,
            height: h as u32,
            bounds,
            x_dim: x_name,
            y_dim: y_name,
            lon_0_360,
            lon_wrap_shift: 0,
        });
    }

    Err(ZarrError::IrregularGrid {
        dim: if y_meta.rank() != 1 && y_meta.rank() != 2 {
            y_name
        } else {
            x_name
        },
        index: 0,
        detail: format!(
            "unsupported coordinate ranks (Y={}, X={}); expected both 1D or both 2D",
            y_meta.rank(),
            x_meta.rank()
        ),
    })
}

/// Reject the implicit `EPSG:4326` default when the store declares no CRS metadata and the
/// coordinate values are clearly outside geographic degree bounds (e.g. projected metres).
fn validate_defaulted_geographic_coords(xs: &[f64], ys: &[f64]) -> Result<(), ZarrError> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &x in xs {
        if x.is_finite() {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
        }
    }
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &y in ys {
        if y.is_finite() {
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    if y_min < -90.5 || y_max > 90.5 || x_min < -360.5 || x_max > 360.5 {
        return Err(ZarrError::UnsupportedCrs {
            crs: "missing".into(),
            detail: format!(
                "store declares no CRS metadata and coordinate bounds \
                 x=[{x_min}, {x_max}], y=[{y_min}, {y_max}] are outside geographic degree range"
            ),
        });
    }
    Ok(())
}

/// Derive georeferencing (`Regular` or `Rectilinear1D`) from 1-D cell-center coordinate arrays,
/// enforcing uniform spacing (for `Regular`) or strict monotonicity (for `Rectilinear1D`), and
/// normalizing `0..360` geographic longitudes.
pub fn derive_regular_geo(
    crs: ZarrCrs,
    x_dim: String,
    x_vals: &[f64],
    y_dim: String,
    y_vals: &[f64],
) -> Result<ZarrGeo, ZarrError> {
    derive_1d_geo_with_dtypes(
        crs,
        x_dim,
        x_vals,
        SampleType::Float64,
        y_dim,
        y_vals,
        SampleType::Float64,
    )
}

fn derive_1d_geo_with_dtypes(
    crs: ZarrCrs,
    x_dim: String,
    x_vals: &[f64],
    x_dtype: SampleType,
    y_dim: String,
    y_vals: &[f64],
    y_dtype: SampleType,
) -> Result<ZarrGeo, ZarrError> {
    // Fast path: if both axes have uniform spacing, emit ZarrGrid::Regular(Affine2D).
    if let (Ok(dx), Ok(dy)) = (
        check_regular_axis_with_dtype(&x_dim, x_vals, x_dtype),
        check_regular_axis_with_dtype(&y_dim, y_vals, y_dtype),
    ) {
        let w = x_vals.len() as f64;
        let h = y_vals.len() as f64;
        let mut x_origin = x_vals[0] - 0.5 * dx;
        let y_origin = y_vals[0] - 0.5 * dy;

        let mut lon_0_360 = false;
        let mut lon_wrap_shift = 0u32;
        if crs.model.is_geographic() || matches!(crs.model, cogzilla_proj::CrsModel::RotatedPole(_)) {
            let x_min = x_vals.first().copied().unwrap_or(0.0).min(x_vals.last().copied().unwrap_or(0.0));
            let x_max = x_vals.first().copied().unwrap_or(0.0).max(x_vals.last().copied().unwrap_or(0.0));
            let max_allowed = if matches!(crs.model, cogzilla_proj::CrsModel::RotatedPole(_)) {
                540.0
            } else {
                360.0 + dx.abs()
            };
            if x_min >= -1e-6 && x_max > 180.0 && x_max <= max_allowed {
                lon_0_360 = true;
                if x_min >= 180.0 - 1e-6 {
                    if let Some(norm_first) = normalize_geographic_lon(x_vals[0]) {
                        x_origin = norm_first - 0.5 * dx;
                    }
                } else if dx > 0.0
                    && let Some(split) = x_vals.iter().position(|&lon| lon >= 180.0)
                {
                    lon_wrap_shift = split as u32;
                }
            }
        }

        let affine = Affine2D {
            a: dx,
            b: 0.0,
            c: x_origin,
            d: 0.0,
            e: dy,
            f: y_origin,
        };

        let bounds = if lon_0_360 && lon_wrap_shift > 0 {
            crs.model.wgs84_bounds(&affine, None, x_vals.len() as u32, y_vals.len() as u32)
        } else {
            let (x0, y0) = affine.forward(0.0, 0.0);
            let (x1, y1) = affine.forward(w, h);
            [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
        };

        let width = x_vals.len() as u32;
        let height = y_vals.len() as u32;

        return Ok(ZarrGeo {
            crs,
            grid: ZarrGrid::Regular(affine),
            width,
            height,
            bounds,
            x_dim,
            y_dim,
            lon_0_360,
            lon_wrap_shift,
        });
    }

    // Non-uniform 1-D rectilinear path: validate strict monotonicity (ascending or descending).
    let mut x_axis = RectilinearAxis::from_centers(&x_dim, x_vals)?;
    let y_axis = RectilinearAxis::from_centers(&y_dim, y_vals)?;

    let mut lon_0_360 = false;
    let mut lon_wrap_shift = 0u32;
    if crs.model.is_geographic() || matches!(crs.model, cogzilla_proj::CrsModel::RotatedPole(_)) {
        let x_min = x_axis.centers.first().copied().unwrap_or(0.0).min(x_axis.centers.last().copied().unwrap_or(0.0));
        let x_max = x_axis.centers.first().copied().unwrap_or(0.0).max(x_axis.centers.last().copied().unwrap_or(0.0));
        let end_step = (x_axis.centers[1] - x_axis.centers[0])
            .abs()
            .max((x_axis.centers[x_axis.centers.len() - 1] - x_axis.centers[x_axis.centers.len() - 2]).abs());
        let max_allowed = if matches!(crs.model, cogzilla_proj::CrsModel::RotatedPole(_)) {
            540.0
        } else {
            360.0 + end_step
        };
        if x_min >= -1e-6 && x_max > 180.0 && x_max <= max_allowed {
            lon_0_360 = true;
            if x_min >= 180.0 - 1e-6 {
                x_axis.shift(-360.0);
            } else if x_axis.ascending
                && let Some(split) = x_axis.centers.iter().position(|&lon| lon >= 180.0)
            {
                lon_wrap_shift = split as u32;
            }
        }
    }

    let bounds = if lon_0_360 && lon_wrap_shift > 0 && x_axis.max_val - x_axis.min_val >= 359.0 {
        [-180.0, y_axis.min_val, 180.0, y_axis.max_val]
    } else {
        [x_axis.min_val, y_axis.min_val, x_axis.max_val, y_axis.max_val]
    };
    let width = x_axis.centers.len() as u32;
    let height = y_axis.centers.len() as u32;

    Ok(ZarrGeo {
        crs,
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid { x: x_axis, y: y_axis }),
        width,
        height,
        bounds,
        x_dim,
        y_dim,
        lon_0_360,
        lon_wrap_shift,
    })
}

/// Check that a 1-D coordinate array has uniform spacing within tolerance, returning the step
/// `vals[1] - vals[0]` (or mean step for float32 coordinates). Refuses non-uniform spacing with
/// dimension name and offending index.
pub fn check_regular_axis(dim: &str, vals: &[f64]) -> Result<f64, ZarrError> {
    check_regular_axis_with_dtype(dim, vals, SampleType::Float64)
}

fn check_regular_axis_with_dtype(
    dim: &str,
    vals: &[f64],
    dtype: SampleType,
) -> Result<f64, ZarrError> {
    if vals.len() < 2 {
        return Err(ZarrError::IrregularGrid {
            dim: dim.to_string(),
            index: 0,
            detail: format!("need at least 2 coordinate values, got {}", vals.len()),
        });
    }
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(ZarrError::IrregularGrid {
                dim: dim.to_string(),
                index: i,
                detail: format!("non-finite coordinate value {v}"),
            });
        }
    }
    let step = if matches!(dtype, SampleType::Float32) {
        (vals[vals.len() - 1] - vals[0]) / (vals.len() - 1) as f64
    } else {
        vals[1] - vals[0]
    };
    if !step.is_finite() || step == 0.0 {
        return Err(ZarrError::IrregularGrid {
            dim: dim.to_string(),
            index: 1,
            detail: format!("zero or invalid initial spacing ({} -> {})", vals[0], vals[1]),
        });
    }
    let max_abs = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let base_tol = step.abs() * 1e-4 + 1e-9;
    let tol = if matches!(dtype, SampleType::Float32) {
        base_tol.max((f32::EPSILON as f64) * max_abs.max(1.0) * 4.0)
    } else {
        base_tol
    };
    for i in 0..vals.len() - 1 {
        let d = vals[i + 1] - vals[i];
        if (d - step).abs() > tol {
            return Err(ZarrError::IrregularGrid {
                dim: dim.to_string(),
                index: i + 1,
                detail: format!(
                    "spacing {d} at index {} differs from expected spacing {step} (tolerance {tol:.2e})",
                    i + 1
                ),
            });
        }
        if matches!(dtype, SampleType::Float32) {
            let expected = vals[0] + (i + 1) as f64 * step;
            if (vals[i + 1] - expected).abs() > tol {
                return Err(ZarrError::IrregularGrid {
                    dim: dim.to_string(),
                    index: i + 1,
                    detail: format!(
                        "coordinate {} at index {} drifts from regular grid {expected} (tolerance {tol:.2e})",
                        vals[i + 1],
                        i + 1
                    ),
                });
            }
        }
    }
    Ok(step)
}

pub use crate::sel::CoordValues;

/// Read all chunks of a 1-D Zarr coordinate array (numeric or string) using default caps.
pub async fn read_coord_1d_values(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
) -> Result<CoordValues, ZarrError> {
    read_coord_1d_values_with_caps(store, array_prefix, meta, &ZarrCaps::default()).await
}

/// Read all chunks of a 1-D Zarr coordinate array (numeric or string), enforcing `caps`
/// (`max_chunks_per_request` and `max_curvilinear_coord_bytes`) before allocating or fetching.
pub async fn read_coord_1d_values_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    caps: &ZarrCaps,
) -> Result<CoordValues, ZarrError> {
    meta.require_readable()?;
    if meta.rank() != 1 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected 1D coordinate array, got rank {}", meta.rank()),
        });
    }
    let len_u64 = meta.shape[0];
    let chunk_u64 = meta.chunk_shape[0];
    if chunk_u64 == 0 {
        return Err(ZarrError::InvalidSelection {
            detail: "1D coordinate array has chunk_shape 0".into(),
        });
    }
    let n_chunks_u64 = len_u64.div_ceil(chunk_u64);
    if n_chunks_u64 > caps.max_chunks_per_request as u64 {
        return Err(ZarrError::CapExceeded {
            kind: "1D coordinate chunks",
            computed: usize::try_from(n_chunks_u64).unwrap_or(usize::MAX),
            cap: caps.max_chunks_per_request,
        });
    }
    let bytes_per_elem = if let Some(ref sd) = meta.string_dtype {
        match sd {
            crate::StringDtype::FixedBytes(n) => (*n).max(std::mem::size_of::<String>()),
            crate::StringDtype::FixedUtf32 { len, .. } => {
                len.saturating_mul(4).max(std::mem::size_of::<String>())
            }
            crate::StringDtype::VlenUtf8 => std::mem::size_of::<String>(),
        }
    } else {
        meta.dtype
            .bytes_per_sample()
            .max(std::mem::size_of::<f64>())
    };
    let len = usize::try_from(len_u64).map_err(|_| ZarrError::CapExceeded {
        kind: "1D coordinate bytes",
        computed: usize::MAX,
        cap: caps.max_curvilinear_coord_bytes,
    })?;
    let est_bytes = len
        .checked_mul(bytes_per_elem)
        .ok_or(ZarrError::CapExceeded {
            kind: "1D coordinate bytes",
            computed: usize::MAX,
            cap: caps.max_curvilinear_coord_bytes,
        })?;
    if est_bytes > caps.max_curvilinear_coord_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "1D coordinate bytes",
            computed: est_bytes,
            cap: caps.max_curvilinear_coord_bytes,
        });
    }
    let n_chunks = usize::try_from(n_chunks_u64).map_err(|_| ZarrError::CapExceeded {
        kind: "1D coordinate chunks",
        computed: usize::MAX,
        cap: caps.max_chunks_per_request,
    })?;
    let c = usize::try_from(chunk_u64).unwrap_or(usize::MAX);
    let prefix = array_prefix.trim_matches('/');
    if meta.is_string() {
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| ZarrError::CapExceeded {
            kind: "1D coordinate bytes",
            computed: est_bytes,
            cap: caps.max_curvilinear_coord_bytes,
        })?;
        for ci in 0..n_chunks {
            let rel = meta.chunk_key(&[ci as u64]);
            let full_key = if prefix.is_empty() {
                rel
            } else {
                format!("{prefix}/{rel}")
            };
            let valid_elems = len.saturating_sub(ci.saturating_mul(c)).min(c);
            let Some(raw) = store.get(&full_key).await? else {
                return Err(ZarrError::MissingChunk {
                    chunk_key: full_key,
                });
            };
            let mut decoded = decode_string_chunk(meta, &raw, &full_key, valid_elems)?;
            out.append(&mut decoded);
        }
        return Ok(CoordValues::String(out));
    }

    let mut keys = Vec::new();
    keys.try_reserve_exact(n_chunks)
        .map_err(|_| ZarrError::CapExceeded {
            kind: "1D coordinate chunks",
            computed: n_chunks,
            cap: caps.max_chunks_per_request,
        })?;
    for ci in 0..n_chunks {
        let rel = meta.chunk_key(&[ci as u64]);
        let full_key = if prefix.is_empty() {
            rel
        } else {
            format!("{prefix}/{rel}")
        };
        keys.push(full_key);
    }
    let payloads = crate::virtual_store::fetch_chunk_payloads(
        store,
        &keys,
        meta.fill_value.is_some(),
        16,
    )
    .await?;

    if meta.scale_offset_f64().is_none() && meta.dtype == SampleType::Int64 {
        let fill_i64 = resolve_storage_fill_i64(store, prefix, meta).await;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| ZarrError::CapExceeded {
            kind: "1D coordinate bytes",
            computed: est_bytes,
            cap: caps.max_curvilinear_coord_bytes,
        })?;
        for (ci, (full_key, raw_opt)) in keys.into_iter().zip(payloads).enumerate() {
            let valid_elems = len.saturating_sub(ci.saturating_mul(c)).min(c);
            let Some(raw) = raw_opt else {
                if let Some(fv) = fill_i64 {
                    out.extend(std::iter::repeat_n(fv, valid_elems));
                    continue;
                }
                return Err(ZarrError::MissingChunk {
                    chunk_key: full_key,
                });
            };
            let decoded = decode_chunk_bytes(meta, &raw, &full_key)?;
            for chunk in decoded.chunks_exact(8).take(valid_elems) {
                out.push(i64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
        }
        return Ok(CoordValues::Int64(out));
    }

    if meta.scale_offset_f64().is_none() && meta.dtype == SampleType::Uint64 {
        let fill_u64 = resolve_storage_fill_u64(store, prefix, meta).await;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| ZarrError::CapExceeded {
            kind: "1D coordinate bytes",
            computed: est_bytes,
            cap: caps.max_curvilinear_coord_bytes,
        })?;
        for (ci, (full_key, raw_opt)) in keys.into_iter().zip(payloads).enumerate() {
            let valid_elems = len.saturating_sub(ci.saturating_mul(c)).min(c);
            let Some(raw) = raw_opt else {
                if let Some(fv) = fill_u64 {
                    out.extend(std::iter::repeat_n(fv, valid_elems));
                    continue;
                }
                return Err(ZarrError::MissingChunk {
                    chunk_key: full_key,
                });
            };
            let decoded = decode_chunk_bytes(meta, &raw, &full_key)?;
            for chunk in decoded.chunks_exact(8).take(valid_elems) {
                out.push(u64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
        }
        return Ok(CoordValues::Uint64(out));
    }

    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| ZarrError::CapExceeded {
        kind: "1D coordinate bytes",
        computed: est_bytes,
        cap: caps.max_curvilinear_coord_bytes,
    })?;
    for (ci, (full_key, raw_opt)) in keys.into_iter().zip(payloads).enumerate() {
        let valid_elems = len.saturating_sub(ci.saturating_mul(c)).min(c);
        let Some(raw) = raw_opt else {
            if let Some(fv) = meta.fill_value {
                out.extend(std::iter::repeat_n(fv, valid_elems));
                continue;
            }
            return Err(ZarrError::MissingChunk {
                chunk_key: full_key,
            });
        };
        let decoded = decode_chunk_bytes(meta, &raw, &full_key)?;
        append_native_as_f64(&decoded, meta.dtype, valid_elems, &mut out);
    }
    apply_coord_cf_decode(meta, &mut out);
    Ok(CoordValues::Numeric(out))
}

async fn resolve_storage_fill_i64(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
) -> Option<i64> {
    let fv = meta.fill_value?;
    if fv.is_finite() && fv.abs() >= 9_007_199_254_740_992.0 {
        let meta_file = match meta.version {
            crate::ZarrVersion::V2 => ".zarray",
            crate::ZarrVersion::V3 => "zarr.json",
        };
        let meta_key = if prefix.is_empty() {
            meta_file.to_string()
        } else {
            format!("{prefix}/{meta_file}")
        };
        if let Ok(Some(raw)) = store.get(&meta_key).await
            && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&raw)
            && let Some(v) = parsed.get("fill_value").and_then(serde_json::Value::as_i64)
        {
            return Some(v);
        }
    }
    cogzilla_raster::exact_i64_from_f64(fv)
}

async fn resolve_storage_fill_u64(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
) -> Option<u64> {
    let fv = meta.fill_value?;
    if fv.is_finite() && fv.abs() >= 9_007_199_254_740_992.0 {
        let meta_file = match meta.version {
            crate::ZarrVersion::V2 => ".zarray",
            crate::ZarrVersion::V3 => "zarr.json",
        };
        let meta_key = if prefix.is_empty() {
            meta_file.to_string()
        } else {
            format!("{prefix}/{meta_file}")
        };
        if let Ok(Some(raw)) = store.get(&meta_key).await
            && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&raw)
            && let Some(n) = parsed.get("fill_value")
        {
            if let Some(u) = n.as_u64() {
                return Some(u);
            }
            if meta.cf_unsigned
                && let Some(i) = n.as_i64()
            {
                return Some(i as u64);
            }
        }
    }
    cogzilla_raster::exact_u64_from_f64(fv)
}

/// Apply CF nodata masking and `scale_factor` / `add_offset` unpacking (in `f64`) to decoded
/// raw numeric coordinate samples.
///
/// Nodata sentinels (`_FillValue`, `missing_value`, and Zarr v2 storage `fill_value`) and
/// non-finite values (`NaN`) become `f64::NAN` and are never scaled into finite coordinates.
fn apply_coord_cf_decode(meta: &ArrayMeta, values: &mut [f64]) {
    let nodata_values = meta.nodata_values();
    let scale_offset = meta.scale_offset_f64();
    if nodata_values.is_empty() && scale_offset.is_none() {
        return;
    }
    for v in values.iter_mut() {
        if v.is_nan() {
            continue;
        }
        if nodata_values.iter().any(|nd| !nd.is_nan() && *v == *nd) {
            *v = f64::NAN;
            continue;
        }
        if let Some((scale, offset)) = scale_offset {
            *v = *v * scale + offset;
        }
    }
}

/// Read all chunks of a numeric 1-D Zarr coordinate array into `Vec<f64>` using default caps.
pub async fn read_coord_1d(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
) -> Result<Vec<f64>, ZarrError> {
    read_coord_1d_with_caps(store, array_prefix, meta, &ZarrCaps::default()).await
}

/// Read all chunks of a numeric 1-D Zarr coordinate array into `Vec<f64>`, enforcing `caps`.
pub async fn read_coord_1d_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    caps: &ZarrCaps,
) -> Result<Vec<f64>, ZarrError> {
    match read_coord_1d_values_with_caps(store, array_prefix, meta, caps).await? {
        CoordValues::Numeric(v) => Ok(v),
        CoordValues::Int64(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        CoordValues::Uint64(v) => Ok(v.into_iter().map(|x| x as f64).collect()),
        CoordValues::String(_) => Err(ZarrError::UnsupportedSampleType(meta.dtype_label())),
    }
}

/// Read all chunks of a numeric 2-D Zarr coordinate array into row-major `Vec<f64>` (`height * width`),
/// enforcing `caps.max_curvilinear_coord_bytes` before fetching chunks.
pub async fn read_coord_2d(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    caps: &ZarrCaps,
) -> Result<(u32, u32, Vec<f64>), ZarrError> {
    if meta.rank() != 2 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected 2D coordinate array, got rank {}", meta.rank()),
        });
    }
    let _ = meta.numeric_dtype()?;
    let dims = arrange_dims(meta)?;
    let w = meta.shape[dims.x_axis] as usize;
    let h = meta.shape[dims.y_axis] as usize;
    let total_bytes = w
        .saturating_mul(h)
        .saturating_mul(meta.dtype.bytes_per_sample());
    if total_bytes > caps.max_curvilinear_coord_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "curvilinear coordinate bytes",
            computed: total_bytes,
            cap: caps.max_curvilinear_coord_bytes,
        });
    }
    let vals = read_coord_2d_with_dims(store, array_prefix, meta, &dims).await?;
    Ok((w as u32, h as u32, vals))
}

async fn read_coord_2d_with_dims(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
) -> Result<Vec<f64>, ZarrError> {
    let w = meta.shape[dims.x_axis] as u32;
    let h = meta.shape[dims.y_axis] as u32;
    let coord_caps = ZarrCaps {
        max_chunks_per_request: usize::MAX,
        max_decoded_window_bytes: usize::MAX,
        max_curvilinear_coord_bytes: usize::MAX,
        ..ZarrCaps::default()
    };
    let mut wb = ChunkWindowRequest::new(array_prefix, meta, 0, 0, w, h)
        .with_slices(dims, &[])
        .with_concurrency(16)
        .with_caps(coord_caps)
        .read_chunk_window(store)
        .await?;
    // Apply CF scale_factor / add_offset in full f64 precision rather than WindowBlocks' f32.
    wb.scale_offset = None;
    let scale_offset = meta.scale_offset_f64();
    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for r in 0..h {
        for c in 0..w {
            let v = wb.sample_f64_checked(c, r);
            let v = if let Some((scale, offset)) = scale_offset
                && !v.is_nan()
            {
                v * scale + offset
            } else {
                v
            };
            out.push(v);
        }
    }
    Ok(out)
}

fn resolve_2d_coord_dims(
    coord_name: &str,
    coord_meta: &ArrayMeta,
    data_dims: &ArrangedDims,
    h: usize,
    w: usize,
) -> Result<ArrangedDims, ZarrError> {
    if coord_meta.rank() != 2 {
        return Err(ZarrError::IrregularGrid {
            dim: coord_name.to_string(),
            index: 0,
            detail: format!("expected 2D coordinate array, got rank {}", coord_meta.rank()),
        });
    }
    let (s0, s1) = (coord_meta.shape[0] as usize, coord_meta.shape[1] as usize);
    let mut y_axis = 0usize;
    let mut x_axis = 1usize;
    if let (Some(dn), Some(dy), Some(dx)) = (
        coord_meta.dimension_names.as_ref(),
        data_dims.y_name.as_deref(),
        data_dims.x_name.as_deref(),
    ) {
        let d0 = dn.first().and_then(|o| o.as_deref());
        let d1 = dn.get(1).and_then(|o| o.as_deref());
        if d0 == Some(dx) && d1 == Some(dy) {
            y_axis = 1;
            x_axis = 0;
        }
    } else if s0 == w && s1 == h && h != w {
        y_axis = 1;
        x_axis = 0;
    } else if let Ok(ad) = arrange_dims(coord_meta) {
        y_axis = ad.y_axis;
        x_axis = ad.x_axis;
    }

    if coord_meta.shape[y_axis] as usize != h || coord_meta.shape[x_axis] as usize != w {
        return Err(ZarrError::IrregularGrid {
            dim: coord_name.to_string(),
            index: 0,
            detail: format!(
                "2D coordinate shape ({}, {}) != array spatial shape ({h}, {w})",
                coord_meta.shape[y_axis], coord_meta.shape[x_axis]
            ),
        });
    }
    let dn = coord_meta.dimension_names.clone().unwrap_or_else(|| vec![None, None]);
    Ok(ArrangedDims {
        rank: 2,
        y_axis,
        x_axis,
        y_name: dn.get(y_axis).cloned().flatten(),
        x_name: dn.get(x_axis).cloned().flatten(),
        non_spatial: Vec::new(),
    })
}

fn append_native_as_f64(bytes: &[u8], dtype: SampleType, count: usize, out: &mut Vec<f64>) {
    match dtype {
        SampleType::Float64 => {
            for &c in bytes[..count * 8].as_chunks::<8>().0 {
                out.push(f64::from_ne_bytes(c));
            }
        }
        SampleType::Float32 => {
            for &c in bytes[..count * 4].as_chunks::<4>().0 {
                out.push(f32::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Int64 => {
            for &c in bytes[..count * 8].as_chunks::<8>().0 {
                out.push(i64::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Uint64 => {
            for &c in bytes[..count * 8].as_chunks::<8>().0 {
                out.push(u64::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Int32 => {
            for &c in bytes[..count * 4].as_chunks::<4>().0 {
                out.push(i32::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Uint32 => {
            for &c in bytes[..count * 4].as_chunks::<4>().0 {
                out.push(u32::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Int16 => {
            for &c in bytes[..count * 2].as_chunks::<2>().0 {
                out.push(i16::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Uint16 => {
            for &c in bytes[..count * 2].as_chunks::<2>().0 {
                out.push(u16::from_ne_bytes(c) as f64);
            }
        }
        SampleType::Int8 => {
            for &b in &bytes[..count] {
                out.push((b as i8) as f64);
            }
        }
        SampleType::Uint8 | SampleType::Bool => {
            for &b in &bytes[..count] {
                out.push(b as f64);
            }
        }
        SampleType::Float16 => {
            for c in bytes[..count * 2].chunks_exact(2) {
                let bits = u16::from_ne_bytes([c[0], c[1]]);
                let sign = ((bits & 0x8000) as u32) << 16;
                let exp = ((bits >> 10) & 0x1F) as u32;
                let mant = (bits & 0x03FF) as u32;
                let f = if exp == 0 {
                    f32::from_bits(sign)
                } else if exp == 31 {
                    f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
                } else {
                    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
                };
                out.push(f as f64);
            }
        }
        SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => {
            unreachable!("Zarr coordinate arrays never use bit-packed or complex sample types")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialAxisRole {
    X,
    Y,
}

fn classify_coord_role(name: &str, arr: &ArrayMeta) -> Option<SpatialAxisRole> {
    let axis = arr.attributes.get("axis").and_then(Value::as_str);
    if axis == Some("X") {
        return Some(SpatialAxisRole::X);
    }
    if axis == Some("Y") {
        return Some(SpatialAxisRole::Y);
    }
    let std_name = arr.attributes.get("standard_name").and_then(Value::as_str);
    if std_name.is_some_and(|s| X_STD_NAMES.contains(&s)) {
        return Some(SpatialAxisRole::X);
    }
    if std_name.is_some_and(|s| Y_STD_NAMES.contains(&s)) {
        return Some(SpatialAxisRole::Y);
    }
    let units = arr.attributes.get("units").and_then(Value::as_str);
    if let Some(u) = units {
        let ul = u.to_ascii_lowercase();
        if ul.contains("degree") && ul.contains("east") {
            return Some(SpatialAxisRole::X);
        }
        if ul.contains("degree") && ul.contains("north") {
            return Some(SpatialAxisRole::Y);
        }
    }
    if X_NAMES.contains(&name) {
        return Some(SpatialAxisRole::X);
    }
    if Y_NAMES.contains(&name) {
        return Some(SpatialAxisRole::Y);
    }
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("lon") || lower.ends_with("_lon") || lower.contains("longitude") {
        return Some(SpatialAxisRole::X);
    }
    if lower.starts_with("lat") || lower.ends_with("_lat") || lower.contains("latitude") {
        return Some(SpatialAxisRole::Y);
    }
    None
}

fn coord_matches_spatial_shape(arr: &ArrayMeta, h: usize, w: usize) -> bool {
    arr.rank() == 2
        && ((arr.shape[0] as usize == h && arr.shape[1] as usize == w)
            || (arr.shape[0] as usize == w && arr.shape[1] as usize == h))
}

fn collect_coord_attr_names(meta: &ArrayMeta) -> Vec<String> {
    if let Some(s) = meta.attributes.get("coordinates").and_then(Value::as_str) {
        return s.split_whitespace().map(str::to_string).collect();
    }
    if let Some(arr) = meta.attributes.get("coordinates").and_then(Value::as_array) {
        return arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
    }
    Vec::new()
}

fn discover_xy_coord_names(
    group: &GroupView<'_>,
    dims: &ArrangedDims,
    meta: &ArrayMeta,
    crs: &ZarrCrs,
    h: usize,
    w: usize,
) -> Result<(String, String), ZarrError> {
    // 1. Inspect explicit CF `attributes["coordinates"]` first for 2D curvilinear or invalid >=3D coords.
    let coord_refs = collect_coord_attr_names(meta);
    let mut attr_2d_x: Option<String> = None;
    let mut attr_2d_y: Option<String> = None;
    let mut attr_1d_x: Option<String> = None;
    let mut attr_1d_y: Option<String> = None;

    for name in &coord_refs {
        let Some(arr) = group.array(name) else {
            continue;
        };
        let role = classify_coord_role(name, arr);
        let spans_spatial_dims = arr.dimension_names.as_ref().is_some_and(|ad| {
            ad.iter().flatten().any(|d| {
                dims.x_name.as_deref() == Some(d.as_str())
                    || dims.y_name.as_deref() == Some(d.as_str())
            })
        });
        if arr.rank() >= 3 && (role.is_some() || spans_spatial_dims || arr.dimension_names.is_none()) {
            return Err(ZarrError::IrregularGrid {
                dim: name.clone(),
                index: 0,
                detail: format!(
                    "curvilinear {}D coordinate array {name:?} is not supported",
                    arr.rank()
                ),
            });
        }
        if arr.rank() == 2 {
            match role {
                Some(SpatialAxisRole::X) if attr_2d_x.is_none() => {
                    attr_2d_x = Some(name.clone());
                }
                Some(SpatialAxisRole::Y) if attr_2d_y.is_none() => {
                    attr_2d_y = Some(name.clone());
                }
                Some(SpatialAxisRole::X | SpatialAxisRole::Y) => {}
                None if spans_spatial_dims || arr.dimension_names.is_none() => {
                    return Err(ZarrError::IrregularGrid {
                        dim: name.clone(),
                        index: 0,
                        detail: format!(
                            "unclassified 2D spatial coordinate array {name:?} in coordinates attribute"
                        ),
                    });
                }
                None => {}
            }
        } else if arr.rank() == 1 {
            match role {
                Some(SpatialAxisRole::X) if attr_1d_x.is_none() => attr_1d_x = Some(name.clone()),
                Some(SpatialAxisRole::Y) if attr_1d_y.is_none() => attr_1d_y = Some(name.clone()),
                _ => {}
            }
        }
    }

    // Check if the array's own dimension names resolve to 1D coordinate arrays.
    let dim_1d_pair = match (dims.y_name.as_deref(), dims.x_name.as_deref()) {
        (Some(y), Some(x)) => match (group.array(y), group.array(x)) {
            (Some(ym), Some(xm)) if ym.rank() == 1 && xm.rank() == 1 => {
                Some((y.to_string(), x.to_string()))
            }
            _ => None,
        },
        _ => None,
    };

    match (attr_2d_y, attr_2d_x) {
        (Some(y), Some(x)) => {
            // For projected datasets with native 1-D projected axes AND auxiliary 2-D geographic
            // lat/lon in `coordinates`, prefer the native 1-D projected axes.
            if !crs.model.is_geographic()
                && let Some(pair_1d) = dim_1d_pair
            {
                return Ok(pair_1d);
            }
            return Ok((y, x));
        }
        (Some(only), None) | (None, Some(only)) => {
            return Err(ZarrError::IrregularGrid {
                dim: only.clone(),
                index: 0,
                detail: format!(
                    "incomplete 2D curvilinear coordinate declaration referencing {only:?} without partner axis"
                ),
            });
        }
        (None, None) => {}
    }

    if let (Some(y), Some(x)) = (attr_1d_y, attr_1d_x) {
        return Ok((y, x));
    }

    // 2. Spatial dimension names on the array itself (supports canonical and non-canonical axis orders).
    if let Some(pair_1d) = dim_1d_pair {
        return Ok(pair_1d);
    }

    // 3. CF `axis` ("X"/"Y") or `standard_name` attributes on 1-D arrays in the group.
    let mut found_1d_x = None;
    let mut found_1d_y = None;
    let mut found_2d_x = None;
    let mut found_2d_y = None;
    for (name, arr) in group.arrays() {
        let axis = arr.attributes.get("axis").and_then(Value::as_str);
        let std_name = arr.attributes.get("standard_name").and_then(Value::as_str);
        let units = arr.attributes.get("units").and_then(Value::as_str);
        let is_x = axis == Some("X")
            || std_name.is_some_and(|s| X_STD_NAMES.contains(&s))
            || units.is_some_and(|u| {
                let ul = u.to_ascii_lowercase();
                ul.contains("degree") && ul.contains("east")
            });
        let is_y = axis == Some("Y")
            || std_name.is_some_and(|s| Y_STD_NAMES.contains(&s))
            || units.is_some_and(|u| {
                let ul = u.to_ascii_lowercase();
                ul.contains("degree") && ul.contains("north")
            });
        if arr.rank() == 1 {
            if found_1d_x.is_none() && is_x {
                found_1d_x = Some(name.clone());
            }
            if found_1d_y.is_none() && is_y {
                found_1d_y = Some(name);
            }
        } else if coord_matches_spatial_shape(arr, h, w) {
            if found_2d_x.is_none() && is_x {
                found_2d_x = Some(name.clone());
            }
            if found_2d_y.is_none() && is_y {
                found_2d_y = Some(name);
            }
        }
    }
    if let (Some(y), Some(x)) = (found_1d_y, found_1d_x) {
        return Ok((y, x));
    }
    if let (Some(y), Some(x)) = (found_2d_y, found_2d_x) {
        return Ok((y, x));
    }

    // 4. Fallback to TiTiler's standard coordinate name lists (1-D first, then 2-D matching shape).
    let y_1d_fb = Y_NAMES
        .iter()
        .find(|&&n| group.array(n).is_some_and(|a| a.rank() == 1))
        .map(|&s| s.to_string());
    let x_1d_fb = X_NAMES
        .iter()
        .find(|&&n| group.array(n).is_some_and(|a| a.rank() == 1))
        .map(|&s| s.to_string());
    if let (Some(y), Some(x)) = (y_1d_fb, x_1d_fb) {
        return Ok((y, x));
    }

    let y_2d_fb = Y_NAMES
        .iter()
        .find(|&&n| group.array(n).is_some_and(|a| coord_matches_spatial_shape(a, h, w)))
        .map(|&s| s.to_string());
    let x_2d_fb = X_NAMES
        .iter()
        .find(|&&n| group.array(n).is_some_and(|a| coord_matches_spatial_shape(a, h, w)))
        .map(|&s| s.to_string());
    if let (Some(y), Some(x)) = (y_2d_fb, x_2d_fb) {
        return Ok((y, x));
    }

    // Preserve explicit error if dimension names point to non-1D arrays.
    if let (Some(y), Some(x)) = (dims.y_name.as_deref(), dims.x_name.as_deref())
        && group.array(y).is_some()
        && group.array(x).is_some()
    {
        return Ok((y.to_string(), x.to_string()));
    }

    Err(ZarrError::InvalidSelection {
        detail: "could not identify X and Y coordinate variables in group".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geo_crs() -> ZarrCrs {
        ZarrCrs {
            model: cogzilla_proj::CrsModel::Geographic,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        }
    }

    #[test]
    fn half_cell_convention_round_trips_centers_for_desc_asc_and_nonsquare() {
        // Descending Y, non-square cells: dx = 0.5, dy = -0.25
        let x = [10.25, 10.75, 11.25, 11.75];
        let y = [50.875, 50.625, 50.375];
        let g = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y).unwrap();
        assert_eq!(g.bounds, [10.0, 50.25, 12.0, 51.0]);
        for (c, &xc) in x.iter().enumerate() {
            for (r, &yc) in y.iter().enumerate() {
                let (fx, fy) = g.pixel_to_crs(c as f64 + 0.5, r as f64 + 0.5);
                assert!((fx - xc).abs() < 1e-12);
                assert!((fy - yc).abs() < 1e-12);
            }
        }

        // Ascending Y (south-up): dy > 0, handled by sign without sorting data
        let y_asc = [50.375, 50.625, 50.875];
        let ga = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y_asc).unwrap();
        assert!(ga.regular_affine().unwrap().e > 0.0);
        assert_eq!(ga.bounds, [10.0, 50.25, 12.0, 51.0]);
        let (_, fy0) = ga.pixel_to_crs(0.5, 0.5);
        assert!((fy0 - 50.375).abs() < 1e-12);
    }

    #[test]
    fn non_monotonic_spacing_names_dimension_and_offending_index_while_rectilinear_succeeds() {
        // Non-uniform but strictly monotonic -> Rectilinear1D succeeds
        let x_mono = [0.0, 1.0, 2.0, 4.5, 5.5];
        let y = [10.0, 9.0, 8.0];
        let g = derive_regular_geo(geo_crs(), "lon".into(), &x_mono, "lat".into(), &y).unwrap();
        assert_eq!(g.grid_type_label(), "rectilinear");
        assert!(!g.is_regular());

        // Non-monotonic reversal -> IrregularGrid naming dimension and offending index
        let x_bad = [0.0, 1.0, 2.0, 1.5, 5.5];
        let err = derive_regular_geo(geo_crs(), "lon".into(), &x_bad, "lat".into(), &y).unwrap_err();
        match err {
            ZarrError::IrregularGrid { dim, index, .. } => {
                assert_eq!(dim, "lon");
                assert_eq!(index, 3);
            }
            other => panic!("expected IrregularGrid, got {other:?}"),
        }

        // Duplicate coordinate stop -> IrregularGrid
        let x_dup = [0.0, 1.0, 1.0, 2.0];
        let err_dup =
            derive_regular_geo(geo_crs(), "lon".into(), &x_dup, "lat".into(), &y).unwrap_err();
        assert!(matches!(err_dup, ZarrError::IrregularGrid { ref dim, index: 2, .. } if dim == "lon"));
    }

    #[test]
    fn lon_0_360_normalizes_global_and_regional() {
        // Global 0..360 with 5-degree cells (2.5 .. 357.5)
        let x: Vec<f64> = (0..72).map(|i| i as f64 * 5.0 + 2.5).collect();
        let y: Vec<f64> = (0..36).map(|i| 87.5 - i as f64 * 5.0).collect();
        let g = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y).unwrap();
        assert!(g.lon_0_360);
        assert_eq!(g.lon_wrap_shift, 36);
        assert_eq!(g.bounds, [-180.0, -90.0, 180.0, 90.0]);

        // Regional 190..210 (Pacific)
        let xr = [190.5, 191.5, 192.5, 193.5];
        let yr = [20.5, 19.5];
        let gr = derive_regular_geo(geo_crs(), "x".into(), &xr, "y".into(), &yr).unwrap();
        assert!(gr.lon_0_360);
        assert_eq!(gr.lon_wrap_shift, 0);
        assert_eq!(gr.bounds, [-170.0, 19.0, -166.0, 21.0]);

        // RotatedPole CORDEX/ICON-EU with rlon in [331.75..398.25] wraps cleanly to [-28.25..38.25]
        let rot_crs = ZarrCrs {
            model: CrsModel::RotatedPole(cogzilla_proj::RotatedPole::new(39.25, -162.0, 0.0)),
            epsg: None,
            description: "CF:rotated_latitude_longitude".into(),
        };
        let rlon: Vec<f64> = (0..134).map(|i| 331.75 + i as f64 * 0.5).collect();
        let rlat: Vec<f64> = (0..21).map(|i| -5.0 + i as f64 * 0.5).collect();
        let grot = derive_regular_geo(rot_crs, "rlon".into(), &rlon, "rlat".into(), &rlat).unwrap();
        assert!(grot.lon_0_360);
        assert_eq!(grot.lon_wrap_shift, 0);
        assert!((grot.bounds[0] - (-28.5)).abs() < 1e-9);
        assert!((grot.bounds[2] - 38.5).abs() < 1e-9);
    }

    #[test]
    fn float32_regular_coords_tolerate_f32_ulp_but_refuse_irregular() {
        // 0.01° grid quantized to f32 near -180° (MUR SST pattern)
        let x: Vec<f64> = (0..1000)
            .map(|i| (-179.99f32 + i as f32 * 0.01f32) as f64)
            .collect();
        let step = check_regular_axis_with_dtype("lon", &x, SampleType::Float32).unwrap();
        assert!((step - 0.01).abs() < 1e-6);

        // Genuine irregularity (0.05° jump) is still refused even in Float32
        let mut bad = x.clone();
        bad[500] += 0.05;
        assert!(check_regular_axis_with_dtype("lon", &bad, SampleType::Float32).is_err());
    }

    #[tokio::test]
    async fn allows_non_spatial_2d_aux_coords_and_discovers_2d_curvilinear_pairs() {
        let mut store = crate::MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "latitude": {"zarr_format":3,"node_type":"array","shape":[2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"codecs":["bytes"],"dimension_names":["latitude"],"attributes":{"axis":"Y"}},
                    "longitude": {"zarr_format":3,"node_type":"array","shape":[2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"codecs":["bytes"],"dimension_names":["longitude"],"attributes":{"axis":"X"}},
                    "valid_time": {"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":["bytes"],"dimension_names":["init_time","lead_time"],"attributes":{"standard_name":"time"}},
                    "curv_lat": {"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":["bytes"],"dimension_names":["latitude","longitude"],"attributes":{"standard_name":"latitude"}},
                    "curv_lon": {"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":["bytes"],"dimension_names":["latitude","longitude"],"attributes":{"standard_name":"longitude"}},
                    "temp": {"zarr_format":3,"node_type":"array","shape":[2,2,2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1,2,2]}},"codecs":["bytes"],"dimension_names":["init_time","lead_time","latitude","longitude"],"attributes":{"coordinates":"valid_time"}},
                    "incomplete_curv": {"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":["bytes"],"dimension_names":["latitude","longitude"],"attributes":{"coordinates":"curv_lat"}},
                    "curv_var": {"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":["bytes"],"dimension_names":["latitude","longitude"],"attributes":{"coordinates":"curv_lat curv_lon"}}
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = crate::ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let crs = geo_crs();

        let t = g.array("temp").unwrap();
        let dt = arrange_dims(t).unwrap();
        let (ty, tx) = discover_xy_coord_names(&g, &dt, t, &crs, 2, 2).unwrap();
        assert_eq!((ty.as_str(), tx.as_str()), ("latitude", "longitude"));

        let ic = g.array("incomplete_curv").unwrap();
        let dic = arrange_dims(ic).unwrap();
        let err = discover_xy_coord_names(&g, &dic, ic, &crs, 2, 2).unwrap_err();
        assert!(matches!(err, ZarrError::IrregularGrid { .. }), "{err}");

        let cv = g.array("curv_var").unwrap();
        let dcv = arrange_dims(cv).unwrap();
        let (cy, cx) = discover_xy_coord_names(&g, &dcv, cv, &crs, 2, 2).unwrap();
        assert_eq!((cy.as_str(), cx.as_str()), ("curv_lat", "curv_lon"));
    }

    #[test]
    fn rectilinear_gaussian_ascending_and_descending_round_trips_under_1e4_px() {
        // Synthetic N64-like non-uniform cosine/Gaussian latitude spacing + stretched 0..360 lon
        let h = 64usize;
        let w = 48usize;
        let lats_desc: Vec<f64> = (0..h)
            .map(|i| {
                let u = ((i as f64) + 0.5) / (h as f64);
                let theta = std::f64::consts::PI * (u - 0.5);
                -(theta.sin() * 88.5)
            })
            .collect();
        let lons: Vec<f64> = (0..w)
            .map(|i| {
                let t = (i as f64) / ((w - 1) as f64);
                170.0 + 30.0 * (0.4 * t + 0.6 * t * t) // stretched across 170..200 (0..360° wrapping)
            })
            .collect();
        let g = derive_regular_geo(geo_crs(), "lon".into(), &lons, "lat".into(), &lats_desc).unwrap();
        assert_eq!(g.grid_type_label(), "rectilinear");
        assert!(g.lon_0_360);

        for &(col, row) in &[(0.5, 0.5), (11.25, 19.75), (27.8, 41.3), (47.5, 63.5)] {
            let (sx, sy) = g.pixel_to_crs(col, row);
            let (ic, ir) = g.crs_to_pixel_unwrapped(sx, sy).unwrap();
            let err = (ic - col).hypot(ir - row);
            assert!(err < 1e-4, "rectilinear desc error {err:.2e} px at ({col}, {row})");
        }

        // Ascending Gaussian latitudes
        let mut lats_asc = lats_desc.clone();
        lats_asc.reverse();
        let ga = derive_regular_geo(geo_crs(), "lon".into(), &lons, "lat".into(), &lats_asc).unwrap();
        assert_eq!(ga.grid_type_label(), "rectilinear");
        for &(col, row) in &[(0.5, 0.5), (14.4, 22.9), (46.2, 61.1)] {
            let (sx, sy) = ga.pixel_to_crs(col, row);
            let (ic, ir) = ga.crs_to_pixel_unwrapped(sx, sy).unwrap();
            let err = (ic - col).hypot(ir - row);
            assert!(err < 1e-4, "rectilinear asc error {err:.2e} px at ({col}, {row})");
        }

        // Out of bounds maps outside [0..w, 0..h]
        let (oc, or) = ga.crs_to_pixel(-10.0, 0.0).unwrap();
        assert!(oc < 0.0 || oc >= w as f64 || or < 0.0 || or >= h as f64);
        assert!(ga.crs_to_pixel(175.0, 90.0).is_some_and(|(_, r)| r < 0.0 || r >= h as f64));
    }

    #[tokio::test]
    async fn curvilinear_cap_enforced_before_chunk_fetch_and_transposed_2d_coords() {
        let mut store = crate::MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    // Transposed [x=3, y=2] 2D coords while data array is [y=2, x=3]
                    "lon2d": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [3, 2],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 2]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["x", "y"],
                        "attributes": {"standard_name": "longitude"}
                    },
                    "lat2d": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [3, 2],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 2]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["x", "y"],
                        "attributes": {"standard_name": "latitude"}
                    },
                    "sst": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [2, 3],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
                        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "dimension_names": ["y", "x"],
                        "attributes": {"coordinates": "lat2d lon2d"}
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = crate::ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        // data_variables() must exclude lat2d & lon2d
        assert_eq!(g.data_variables(), vec!["sst".to_string()]);
        let meta = g.array("sst").unwrap();

        // With 16-byte cap (2 * 3*2*8 = 96 bytes), CapExceeded fires BEFORE any chunk read!
        let tiny_caps = ZarrCaps {
            max_curvilinear_coord_bytes: 16,
            ..ZarrCaps::default()
        };
        let err = resolve_geo_with_caps(&store, &g, meta, &tiny_caps).await.unwrap_err();
        assert!(matches!(err, ZarrError::CapExceeded { kind: "curvilinear coordinate bytes", computed: 96, cap: 16 }), "{err:?}");

        // Now write transposed [x=3, y=2] chunks in row-major C order: (x0,y0),(x0,y1),(x1,y0),...
        let lon_vals = [10.0f64, 10.2, 11.0, 11.2, 12.0, 12.2];
        let lat_vals = [40.0f64, 41.0, 40.3, 41.3, 40.6, 41.6];
        let mut lon_bytes = Vec::new();
        for v in lon_vals {
            lon_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut lat_bytes = Vec::new();
        for v in lat_vals {
            lat_bytes.extend_from_slice(&v.to_le_bytes());
        }
        store.insert("lon2d/c/0/0", lon_bytes);
        store.insert("lat2d/c/0/0", lat_bytes);

        let geo = resolve_geo(&store, &g, meta).await.unwrap();
        assert_eq!(geo.grid_type_label(), "curvilinear");
        // col=2, row=1 corresponds to x=2, y=1 -> lon=12.2, lat=41.6
        let (lon, lat) = geo.pixel_to_crs(2.5, 1.5);
        assert!((lon - 12.2).abs() < 1e-12 && (lat - 41.6).abs() < 1e-12);
        let (ic, ir) = geo.crs_to_pixel(11.1, 40.8).unwrap();
        let (rlon, rlat) = geo.pixel_to_crs(ic, ir);
        assert!((rlon - 11.1).abs() < 1e-6 && (rlat - 40.8).abs() < 1e-6);
    }

    #[tokio::test]
    async fn coord_1d_rejects_hostile_shape_and_chunk_count_before_allocating() {
        let store = crate::MemoryStore::new();

        // 1. Huge 1-D numeric shape in a single chunk -> hits byte cap before allocating.
        let hostile_bytes_json = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1_000_000_000_000u64],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1_000_000_000_000u64]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        });
        let meta_bytes = ArrayMeta::from_v3_value(&hostile_bytes_json).unwrap();
        let err = read_coord_1d_values(&store, "x", &meta_bytes)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::CapExceeded { kind: "1D coordinate bytes", .. }),
            "expected CapExceeded for huge 1D coordinate shape, got {err:?}"
        );
        assert_eq!(store.get_count(), 0);

        // 2. Small byte size but too many chunks -> hits max_chunks_per_request before allocating keys.
        let hostile_chunks_json = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [10_000u64],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1u64]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        });
        let meta_chunks = ArrayMeta::from_v3_value(&hostile_chunks_json).unwrap();
        let err = read_coord_1d_values(&store, "x", &meta_chunks)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::CapExceeded { kind: "1D coordinate chunks", .. }),
            "expected CapExceeded for huge 1D chunk count, got {err:?}"
        );
        assert_eq!(store.get_count(), 0);

        // 3. Huge 1-D string shape -> hits byte cap before allocating Vec<String>.
        let hostile_str_json = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1_000_000_000_000u64],
            "data_type": "string",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1_000_000_000_000u64]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "vlen-utf8"}]
        });
        let meta_str = ArrayMeta::from_v3_value(&hostile_str_json).unwrap();
        let err = read_coord_1d_values(&store, "labels", &meta_str)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::CapExceeded { kind: "1D coordinate bytes", .. }),
            "expected CapExceeded for huge 1D string shape, got {err:?}"
        );
        assert_eq!(store.get_count(), 0);
    }

    #[tokio::test]
    async fn coord_1d_and_2d_apply_cf_scale_factor_and_add_offset_issue_1248() {
        let mut store = crate::MemoryStore::new();
        let i16_bytes = |vals: &[i16]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let f64_bytes = |vals: &[f64]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        // 1. Scale-only int16 [0, 2, 4] with scale_factor=0.4 (Zarr v3 with storage fill_value=0).
        // Storage fill_value=0 in Zarr v3 must NOT mask coordinate value 0.
        let scale_only_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0,
            "attributes": {"scale_factor": 0.4}
        }))
        .unwrap();
        store.insert("lon_scale/c/0", i16_bytes(&[0, 2, 4]));
        let got = read_coord_1d(&store, "lon_scale", &scale_only_meta)
            .await
            .unwrap();
        assert_eq!(got.len(), 3);
        assert!((got[0] - 0.0).abs() < 1e-12);
        assert!((got[1] - 0.8).abs() < 1e-12);
        assert!((got[2] - 1.6).abs() < 1e-12);

        // 2. Offset-only int16 [0, 1, 2] with add_offset=10.0 (no scale_factor).
        let offset_only_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0,
            "attributes": {"add_offset": 10.0}
        }))
        .unwrap();
        store.insert("lon_off/c/0", i16_bytes(&[0, 1, 2]));
        let got = read_coord_1d(&store, "lon_off", &offset_only_meta)
            .await
            .unwrap();
        assert_eq!(got, vec![10.0, 11.0, 12.0]);

        // 3. Combined scale_factor + add_offset with CF _FillValue sentinel and NaN handling.
        let combined_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": -9999,
            "attributes": {
                "scale_factor": 0.5,
                "add_offset": 100.0,
                "_FillValue": -9999
            }
        }))
        .unwrap();
        store.insert("combined/c/0", i16_bytes(&[0, 2, 4, -9999]));
        let got = read_coord_1d(&store, "combined", &combined_meta)
            .await
            .unwrap();
        assert_eq!(got[0], 100.0);
        assert_eq!(got[1], 101.0);
        assert_eq!(got[2], 102.0);
        assert!(got[3].is_nan(), "fill value must remain NaN, got {}", got[3]);

        // 4. Float64 NaN stays NaN even with non-zero add_offset / scale_factor.
        let nan_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": "NaN",
            "attributes": {"scale_factor": 0.5, "add_offset": 10.0}
        }))
        .unwrap();
        store.insert("nan_coord/c/0", f64_bytes(&[2.0, f64::NAN, 6.0]));
        let got = read_coord_1d(&store, "nan_coord", &nan_meta).await.unwrap();
        assert_eq!(got[0], 11.0);
        assert!(got[1].is_nan(), "NaN must stay NaN, got {}", got[1]);
        assert_eq!(got[2], 13.0);

        // 5. 2D curvilinear packed int16 coordinates decode in full f64 precision (not f32).
        let coord_2d_meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "int16",
            "dimension_names": ["y", "x"],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": -9999,
            "attributes": {
                "scale_factor": 0.4,
                "add_offset": 1000.0,
                "_FillValue": -9999
            }
        }))
        .unwrap();
        store.insert("lon2d_packed/c/0/0", i16_bytes(&[0, 2, 4, -9999]));
        let (w, h, vals) = read_coord_2d(&store, "lon2d_packed", &coord_2d_meta, &ZarrCaps::default())
            .await
            .unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(vals[0], 1000.0);
        assert!((vals[1] - 1000.8).abs() < 1e-12, "expected f64 1000.8, got {}", vals[1]);
        assert!((vals[2] - 1001.6).abs() < 1e-12, "expected f64 1001.6, got {}", vals[2]);
        assert!(vals[3].is_nan(), "2D fill value must remain NaN, got {}", vals[3]);
    }
}
