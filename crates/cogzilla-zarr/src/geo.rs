//! Georeferencing from 1-D Zarr coordinate arrays (#369):
//! - X / Y coordinate variable discovery (by dimension names, CF `axis`/`standard_name`, and
//!   TiTiler fallback name lists)
//! - 1-D coordinate array reading through the codec chain
//! - Strict regularity check (refusing irregular or curvilinear grids by name and index)
//! - Half-cell-center affine derivation (handling ascending & descending Y by sign)
//! - `0..360` longitude normalization to `-180..180` reusing `cogzilla_proj::normalize_geographic_lon`

use std::sync::Arc;

use cogzilla_proj::{CrsModel, LonDomain, normalize_geographic_lon};
use cogzilla_raster::Affine2D;
use serde_json::Value;

use crate::crs::{ZarrCrs, resolve_crs, resolve_crs_with_units_inner};
use crate::curvilinear::CurvilinearGrid2D;
use crate::{
    ArrayMeta, ArrangedDims, GroupView, SampleType, ZarrCaps, ZarrError, ZarrStore, arrange_dims,
    decode_chunk_bytes, decode_string_chunk,
};

const X_NAMES: &[&str] = &["x", "X", "lon", "LON", "longitude", "LONGITUDE", "long", "nav_lon", "xc"];
const Y_NAMES: &[&str] = &["y", "Y", "lat", "LAT", "latitude", "LATITUDE", "nav_lat", "yc"];

const X_STD_NAMES: &[&str] = &["longitude", "projection_x_coordinate", "grid_longitude"];
const Y_STD_NAMES: &[&str] = &["latitude", "projection_y_coordinate", "grid_latitude"];

/// Strictly monotonic 1-D coordinate axis supporting O(log N) binary-search fractional index lookup.
#[derive(Debug, Clone)]
pub struct RectilinearAxis {
    pub centers: Vec<f64>,
    /// Cell boundaries in axis order when explicitly declared by CF.
    edges: Option<Vec<f64>>,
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
            edges: None,
            ascending,
            edge_lo,
            edge_hi,
            min_val: edge_lo.min(edge_hi),
            max_val: edge_lo.max(edge_hi),
            median_step,
        })
    }

    #[cfg(test)]
    fn with_bounds(self, dim: &str, bounds: &[f64]) -> Result<Self, ZarrError> {
        self.with_bounds_with_dtype(dim, bounds, SampleType::Float64)
    }

    fn with_bounds_with_dtype(mut self, dim: &str, bounds: &[f64], dtype: SampleType) -> Result<Self, ZarrError> {
        if bounds.len() / 2 != self.centers.len() || !bounds.len().is_multiple_of(2) {
            return Err(ZarrError::InvalidSelection { detail: format!("invalid cell bounds length for {dim}") });
        }
        let (eps, min_subnormal) = match dtype {
            SampleType::Float16 => (half::f16::EPSILON.to_f64(), half::f16::from_bits(1).to_f64()),
            SampleType::Float32 => (f32::EPSILON as f64, f32::from_bits(1) as f64),
            _ => (f64::EPSILON, f64::from_bits(1)),
        };
        let mut edges: Vec<f64> = Vec::with_capacity(self.centers.len() + 1);
        let mut prev_width: Option<f64> = None;
        for (i, (&center, &[a, b])) in self.centers.iter().zip(bounds.as_chunks::<2>().0).enumerate() {
            let (lo, hi) = (a.min(b), a.max(b));
            let width = hi - lo;
            let (start, end) = if self.ascending { (lo, hi) } else { (hi, lo) };
            let non_contiguous = edges.last().zip(prev_width).is_some_and(|(&prev, pw)| {
                let min_width = pw.min(width);
                let ulp_tol = 64.0 * (eps * prev.abs().max(start.abs())).max(min_subnormal);
                let tol = (1e-9 * min_width).max(ulp_tol).min(1e-3 * min_width);
                (prev - start).abs() > tol
            });
            if !a.is_finite()
                || !b.is_finite()
                || !(lo < hi && lo <= center && center <= hi)
                || non_contiguous
            {
                return Err(ZarrError::IrregularGrid {
                    dim: dim.into(),
                    index: i,
                    detail: format!("invalid or non-contiguous CF bounds [{a}, {b}] for center {center}"),
                });
            }
            if i == 0 {
                edges.push(start);
            }
            edges.push(end);
            prev_width = Some(width);
        }
        self.edge_lo = edges[0];
        self.edge_hi = edges[self.centers.len()];
        self.min_val = self.edge_lo.min(self.edge_hi);
        self.max_val = self.edge_lo.max(self.edge_hi);
        self.edges = Some(edges);
        Ok(self)
    }

    /// Shift all coordinate centers and edges uniformly by `delta`.
    pub fn shift(&mut self, delta: f64) {
        for v in self.centers.iter_mut().chain(self.edges.iter_mut().flatten()) {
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
        if let Some(edges) = &self.edges {
            edges[idx.min(n)]
        } else if idx == 0 {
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
        if let Some(edges) = &self.edges {
            let i = (pos.floor() as usize).min(n - 1);
            let t = pos - i as f64 - 0.5;
            let half = if t < 0.0 { self.centers[i] - edges[i] } else { edges[i + 1] - self.centers[i] };
            return self.centers[i] + 2.0 * t * half;
        }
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
        if let Some(edges) = &self.edges {
            let precedes = |x| if self.ascending { x <= val } else { x >= val };
            let i = edges.partition_point(|&x| precedes(x)).saturating_sub(1).min(n - 1);
            let center = self.centers[i];
            let half = if precedes(center) { edges[i + 1] - center } else { center - edges[i] };
            if half == 0.0 {
                return i as f64 + (val - edges[i]) / (edges[i + 1] - edges[i]);
            }
            return i as f64 + 0.5 + 0.5 * (val - center) / half;
        }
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
        if let Some((lo, hi)) = self.native_x_span() {
            let span = max_x - min_x;
            if span.abs() >= 360.0 {
                return self.cover_unwrapped(lo, min_y, hi, max_y);
            }
            if min_x >= lo && max_x <= hi && min_x <= max_x {
                return self.cover_unwrapped(min_x, min_y, max_x, max_y);
            }
            let west = lo + (min_x - lo).rem_euclid(360.0);
            let width = span.rem_euclid(360.0);
            // Split at the native seam before taking the covering rectangle.
            return [west - 360.0, west, west + 360.0]
                .into_iter()
                .filter_map(|x| {
                    let (a, b) = (x.max(lo), (x + width).min(hi));
                    (a < b).then(|| self.cover_unwrapped(a, min_y, b, max_y)).flatten()
                })
                .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
        }
        let domain = self.lon_domain();
        self.cover_unwrapped(domain.wrap_lon_into_domain(min_x), min_y, domain.wrap_lon_into_domain(max_x), max_y)
    }

    fn cover_unwrapped(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Option<[u32; 4]> {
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
            if let Some((c, r)) = self.crs_to_pixel_unwrapped(x, y) {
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
        self.crs.model.ground_resolution_m(
            self.pixel_to_crs(cx, cy),
            self.pixel_to_crs(cx + 1.0, cy),
            self.pixel_to_crs(cx, cy + 1.0),
        )
    }

    /// Outer WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`.
    pub fn wgs84_bounds(&self) -> [f64; 4] {
        if self.crs.model.is_wgs84_degrees() && self.native_x_span().is_some_and(|(lo, hi)| hi - lo >= 360.0 - 1e-6) {
            return [-180.0, self.bounds[1], 180.0, self.bounds[3]];
        }
        match &self.grid {
            ZarrGrid::Regular(aff) => self.crs.model.wgs84_bounds(aff, None, self.width, self.height),
            ZarrGrid::Rectilinear1D(_) if self.crs.model.is_wgs84_degrees() => self.bounds,
            ZarrGrid::Rectilinear1D(_) => self.sample_edge_wgs84_bounds(),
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

        let (x_bounds, y_bounds) = futures_util::future::try_join(
            read_axis_bounds(store, group, x_meta, caps),
            read_axis_bounds(store, group, y_meta, caps),
        )
        .await?;
        return derive_1d_geo(
            crs,
            AxisCoordinates { name: x_name, centers: &x_vals, dtype: x_meta.dtype, bounds: x_bounds },
            AxisCoordinates { name: y_name, centers: &y_vals, dtype: y_meta.dtype, bounds: y_bounds },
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
            read_coord_2d_with_dims(store, &group.child_prefix(&y_name), y_meta, &y_dims, caps),
            read_coord_2d_with_dims(store, &group.child_prefix(&x_name), x_meta, &x_dims, caps),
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
    let axis = |name, centers| AxisCoordinates { name, centers, dtype: SampleType::Float64, bounds: None };
    derive_1d_geo(crs, axis(x_dim, x_vals), axis(y_dim, y_vals))
}

struct AxisCoordinates<'a> {
    name: String,
    centers: &'a [f64],
    dtype: SampleType,
    bounds: Option<(Vec<f64>, SampleType)>,
}

impl AxisCoordinates<'_> {
    fn affine_step(&self) -> Option<f64> {
        let step = check_regular_axis_with_dtype(&self.name, self.centers, self.dtype).ok()?;
        if let Some((bounds, _)) = &self.bounds {
            let origin = self.centers[0] - step / 2.0;
            for (i, &[a, b]) in bounds.as_chunks::<2>().0.iter().enumerate() {
                let start = origin + i as f64 * step;
                let end = origin + (i + 1) as f64 * step;
                if !((a == start && b == end) || (a == end && b == start)) {
                    return None;
                }
            }
        }
        Some(step)
    }

    fn rectilinear(&self) -> Result<RectilinearAxis, ZarrError> {
        let axis = RectilinearAxis::from_centers(&self.name, self.centers)?;
        match &self.bounds {
            Some((bounds, bounds_dtype)) => axis.with_bounds_with_dtype(&self.name, bounds, *bounds_dtype),
            None => Ok(axis),
        }
    }
}

fn derive_1d_geo(crs: ZarrCrs, x: AxisCoordinates<'_>, y: AxisCoordinates<'_>) -> Result<ZarrGeo, ZarrError> {
    if let (Some(dx), Some(dy)) = (x.affine_step(), y.affine_step()) {
        let (x_vals, y_vals) = (x.centers, y.centers);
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
            x_dim: x.name,
            y_dim: y.name,
            lon_0_360,
            lon_wrap_shift,
        });
    }

    let mut x_axis = x.rectilinear()?;
    let y_axis = y.rectilinear()?;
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

    let bounds = if crs.model.is_wgs84_degrees() && x_axis.max_val - x_axis.min_val >= 360.0 - 1e-6 {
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
        x_dim: x.name,
        y_dim: y.name,
        lon_0_360,
        lon_wrap_shift,
    })
}

async fn read_axis_bounds(
    store: &dyn ZarrStore,
    group: &GroupView<'_>,
    meta: &ArrayMeta,
    caps: &ZarrCaps,
) -> Result<Option<(Vec<f64>, SampleType)>, ZarrError> {
    let Some(attr) = meta.attributes.get("bounds") else {
        return Ok(None);
    };
    let name = attr
        .as_str()
        .ok_or_else(|| ZarrError::InvalidSelection { detail: "bounds attribute must name an array".into() })?;
    let bounds = group
        .array(name)
        .ok_or_else(|| ZarrError::InvalidSelection { detail: format!("missing bounds array {name:?}") })?;
    if bounds.shape != [meta.shape[0], 2] {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected {name} bounds shape [{}, 2], got {:?}", meta.shape[0], bounds.shape),
        });
    }
    let bytes = usize::try_from(meta.shape[0]).unwrap_or(usize::MAX).saturating_mul(16);
    if bytes > caps.max_curvilinear_coord_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "coordinate bounds bytes",
            computed: bytes,
            cap: caps.max_curvilinear_coord_bytes,
        });
    }
    // CF bounds use (coordinate, vertex), including when the coordinate is X.
    let dims = ArrangedDims { rank: 2, y_axis: 0, x_axis: 1, y_name: None, x_name: None, non_spatial: vec![] };
    let values = read_coord_2d_with_dims(store, &group.child_prefix(name), bounds, &dims, caps).await?;
    Ok(Some((values, bounds.dtype)))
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
    let sharding = crate::ShardingConfig::from_meta(meta)?;
    let chunk_u64 = sharding.as_ref().map_or(meta.chunk_shape[0], |cfg| cfg.inner_chunk_shape[0]);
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
    let mut out = if meta.is_string() {
        CoordValues::String(coord_buffer(len, caps)?)
    } else {
        match meta.numeric_dtype()? {
            SampleType::Int64 => CoordValues::Int64(coord_buffer(len, caps)?),
            SampleType::Uint64 => CoordValues::Uint64(coord_buffer(len, caps)?),
            dt if !dt.is_complex() => CoordValues::Numeric(coord_buffer(len, caps)?),
            _ => return Err(ZarrError::UnsupportedSampleType(meta.dtype_label())),
        }
    };
    let keys: Vec<_> = (0..n_chunks)
        .map(|ci| {
            let key = meta.chunk_key(&[ci as u64]);
            if prefix.is_empty() { key } else { format!("{prefix}/{key}") }
        })
        .collect();
    let inner_meta;
    let (decode_meta, payloads) = if let Some(cfg) = sharding {
        let indices = (0..n_chunks_u64).map(|i| vec![i]).collect::<Vec<_>>();
        let raw = crate::sharding::fetch_sharded_raw_batch(
            store,
            prefix,
            meta,
            &cfg,
            &crate::ShardIndexCache::new(),
            &indices,
            16,
        )
        .await?;
        inner_meta = ArrayMeta { chunk_shape: cfg.inner_chunk_shape, codecs: cfg.inner_codecs, ..meta.clone() };
        (&inner_meta, raw.into_iter().map(|r| r.map(|(bytes, _)| bytes)).collect())
    } else {
        (meta, crate::virtual_store::fetch_chunk_payloads(store, &keys, meta.has_fill_value(), 16).await?)
    };
    for (ci, (key, raw)) in keys.into_iter().zip(payloads).enumerate() {
        let count = (len - ci * c).min(c);
        if let CoordValues::String(strings) = &mut out {
            let raw = raw.ok_or_else(|| ZarrError::MissingChunk { chunk_key: key.clone() })?;
            strings.extend(decode_string_chunk(decode_meta, &raw, &key, count)?);
            continue;
        }
        let bytes = match raw {
            Some(raw) => decode_chunk_bytes(decode_meta, &raw, &key)?,
            None => {
                let (sample, width) = crate::reader::encode_storage_fill_sample_bytes(meta, meta.dtype)
                    .ok_or(ZarrError::MissingChunk { chunk_key: key })?;
                sample[..width].repeat(count)
            }
        };
        match &mut out {
            CoordValues::Int64(v) => {
                v.extend(bytes.as_chunks::<8>().0.iter().take(count).map(|&b| i64::from_ne_bytes(b)))
            }
            CoordValues::Uint64(v) => {
                v.extend(bytes.as_chunks::<8>().0.iter().take(count).map(|&b| u64::from_ne_bytes(b)))
            }
            CoordValues::Numeric(v) => append_native_as_f64(&bytes, meta.dtype, count, v),
            _ => unreachable!(),
        }
    }
    decode_coord_cf(meta, out, caps)
}

fn coord_buffer<T>(len: usize, caps: &ZarrCaps) -> Result<Vec<T>, ZarrError> {
    let bytes = len.saturating_mul(std::mem::size_of::<T>());
    let err = || ZarrError::CapExceeded {
        kind: "1D coordinate bytes",
        computed: bytes,
        cap: caps.max_curvilinear_coord_bytes,
    };
    if bytes > caps.max_curvilinear_coord_bytes {
        return Err(err());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| err())?;
    Ok(out)
}

fn decode_coord_cf(meta: &ArrayMeta, mut out: CoordValues, caps: &ZarrCaps) -> Result<CoordValues, ZarrError> {
    use crate::ZarrWindowData;
    use crate::array::{CfPacking, cf_validity};
    use crate::validity::PackedValidity as P;
    let packing = CfPacking::from_meta(meta);
    let data = match out {
        CoordValues::Int64(v) => ZarrWindowData::I64(v),
        CoordValues::Uint64(v) => ZarrWindowData::U64(v),
        CoordValues::Numeric(ref mut values) => {
            let validity = P::from_meta(meta, None);
            for v in values {
                // Numeric coordinates were widened losslessly. Wide integers have separate buffers.
                let valid = match &validity {
                    P::U8(r) => r.accepts(*v as u8),
                    P::I8(r) => r.accepts(*v as i8),
                    P::U16(r) => r.accepts(*v as u16),
                    P::I16(r) => r.accepts(*v as i16),
                    P::U32(r) => r.accepts(*v as u32),
                    P::I32(r) => r.accepts(*v as i32),
                    P::F16(r) | P::F32(r) => r.accepts(*v as f32),
                    P::F64(r) => r.accepts(*v),
                    _ => unreachable!("numeric coordinate buffer contains only narrow integers or reals"),
                };
                if !valid {
                    *v = f64::NAN;
                } else if let Some(p) = packing {
                    *v = if matches!(meta.dtype, SampleType::Float16 | SampleType::Float32 | SampleType::Float64) {
                        p.unpack(*v)
                    } else {
                        p.unpack_int(*v as i128)
                    };
                }
            }
            return Ok(out);
        }
        _ => return Ok(out),
    };
    let valid = cf_validity(meta, &data);
    match data {
        ZarrWindowData::I64(v) => integer_axis(v, valid, packing, caps, CoordValues::Int64),
        ZarrWindowData::U64(v) => integer_axis(v, valid, packing, caps, CoordValues::Uint64),
        _ => unreachable!(),
    }
}

fn integer_axis<T: Into<i128>>(
    values: Vec<T>,
    valid: Vec<bool>,
    packing: Option<crate::array::CfPacking>,
    caps: &ZarrCaps,
    native: impl FnOnce(Vec<T>) -> CoordValues,
) -> Result<CoordValues, ZarrError> {
    if let Some(p) = packing {
        let values =
            values.into_iter().zip(valid).map(|(n, ok)| if ok { p.unpack_int(n.into()) } else { f64::NAN }).collect();
        return Ok(CoordValues::Numeric(values));
    }
    if valid.iter().all(|&ok| ok) {
        return Ok(native(values));
    }
    let mut masked = coord_buffer(values.len(), caps)?;
    masked.extend(values.into_iter().zip(valid).map(|(n, ok)| ok.then(|| n.into())));
    Ok(CoordValues::MaskedInteger(masked))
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
        v => v.to_f64_vec().ok_or_else(|| ZarrError::UnsupportedSampleType(meta.dtype_label())),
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
    let vals = read_coord_2d_with_dims(store, array_prefix, meta, &dims, caps).await?;
    Ok((w as u32, h as u32, vals))
}

async fn read_coord_2d_with_dims(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    caps: &ZarrCaps,
) -> Result<Vec<f64>, ZarrError> {
    use crate::array::{CfPacking, cf_validity, read_window_data, scale_window_to_f64};
    let extent = |axis: usize| {
        u32::try_from(meta.shape[axis])
            .map_err(|_| ZarrError::InvalidSelection { detail: format!("coordinate axis {axis} exceeds u32") })
    };
    let window = cogzilla_raster::PixelWindow::new(0..extent(dims.x_axis)?, 0..extent(dims.y_axis)?)
        .ok_or_else(|| ZarrError::InvalidSelection { detail: "empty coordinate plane".into() })?;
    let data = read_window_data(store, array_prefix, meta, dims, &[], caps, &window).await?;
    let valid = cf_validity(meta, &data);
    Ok(scale_window_to_f64(&data, &valid, CfPacking::from_meta(meta).unwrap_or(CfPacking::IDENTITY)))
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

#[inline]
fn push_native_chunks<const N: usize>(
    bytes: &[u8],
    count: usize,
    out: &mut Vec<f64>,
    f: impl Fn([u8; N]) -> f64,
) {
    out.extend(bytes[..count * N].as_chunks::<N>().0.iter().map(|&c| f(c)));
}

fn append_native_as_f64(bytes: &[u8], dtype: SampleType, count: usize, out: &mut Vec<f64>) {
    match dtype {
        SampleType::Float64 => push_native_chunks::<8>(bytes, count, out, f64::from_ne_bytes),
        SampleType::Float32 => push_native_chunks::<4>(bytes, count, out, |c| f32::from_ne_bytes(c) as f64),
        SampleType::Int64 => push_native_chunks::<8>(bytes, count, out, |c| i64::from_ne_bytes(c) as f64),
        SampleType::Uint64 => push_native_chunks::<8>(bytes, count, out, |c| u64::from_ne_bytes(c) as f64),
        SampleType::Int32 => push_native_chunks::<4>(bytes, count, out, |c| i32::from_ne_bytes(c) as f64),
        SampleType::Uint32 => push_native_chunks::<4>(bytes, count, out, |c| u32::from_ne_bytes(c) as f64),
        SampleType::Int16 => push_native_chunks::<2>(bytes, count, out, |c| i16::from_ne_bytes(c) as f64),
        SampleType::Uint16 => push_native_chunks::<2>(bytes, count, out, |c| u16::from_ne_bytes(c) as f64),
        SampleType::Int8 => out.extend(bytes[..count].iter().map(|&b| (b as i8) as f64)),
        SampleType::Uint8 | SampleType::Bool => out.extend(bytes[..count].iter().map(|&b| b as f64)),
        SampleType::Float16 => push_native_chunks::<2>(bytes, count, out, |c| {
            half::f16::from_bits(u16::from_ne_bytes(c)).to_f64()
        }),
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
    fn global_bbox_edges_seams_and_descending_bounds() {
        let grid = |xs: &[f64]| derive_regular_geo(geo_crs(), "x".into(), xs, "y".into(), &[0., 1., 3.]).unwrap();
        let g = grid(&[-135., -45., 45., 135.]);
        let bbox = |west, east| g.covering_pixel_bounds_for_crs_bbox(west, -0.5, east, 4.);
        assert_eq!(bbox(90., 180.), Some([3, 0, 4, 3]));
        assert_eq!(bbox(-180., 180.), Some([0, 0, 4, 3]));
        assert_eq!(bbox(170., -170.), Some([0, 0, 4, 3]));
        assert_eq!(grid(&[315., 225., 135., 45.]).wgs84_bounds(), [-180., -0.5, 180., 4.]);
    }

    #[test]
    fn accumulated_f64_axis_drift_requires_rectilinear_lookup() {
        let mut xs = vec![0., 1.];
        xs.extend((1..=32768).map(|i| 1.0 + f64::from(i) * (1.0 + 2f64.powi(-14))));
        let crs = ZarrCrs { model: CrsModel::Epsg3857, epsg: Some(3857), description: "EPSG:3857".into() };
        let geo = derive_regular_geo(crs, "x".into(), &xs, "y".into(), &[0., 1.]).unwrap();
        assert!(!geo.is_regular());
        assert_eq!(geo.pixel_to_crs(32769.5, 0.5).0, 32771.);
    }

    #[tokio::test]
    async fn declared_cf_bounds_control_extent_and_pixel_lookup() {
        use serde_json::json;
        let store = crate::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta("band", &[2, 2], &[2, 2], "uint8", &["y", "x"], json!(0), json!({}))
            .array_meta("x", &[2], &[2], "uint8", &["x"], json!(0), json!({"bounds":"x_bounds"}))
            .array_meta("y", &[2], &[2], "uint8", &["y"], json!(0), json!({}))
            .array_meta("x_bounds", &[2, 2], &[1, 2], "uint8", &["x", "nv"], json!(0), json!({}))
            .chunk("x", &[0], vec![1, 4])
            .chunk("y", &[0], vec![0, 1])
            .chunk("x_bounds", &[0, 0], vec![0, 2])
            .chunk("x_bounds", &[1, 0], vec![2, 6])
            .build_memory();
        let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
        let group = hierarchy.group(None).unwrap();
        let geo = resolve_geo(&store, &group, group.array("band").unwrap()).await.unwrap();
        assert_eq!(geo.bounds, [0., -0.5, 6., 1.5]);
        assert_eq!(geo.crs_to_pixel(2.25, 0.).unwrap().0.floor(), 1.);
        for (pixel, x) in [(0., 0.), (0.5, 1.), (1., 2.), (1.5, 4.), (2., 6.)] {
            assert_eq!(geo.pixel_to_crs(pixel, 0.5).0, x);
        }
    }

    #[tokio::test]
    async fn coordinate_masking_and_exact_integer_selection() {
        use serde_json::json;
        let store = crate::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta("half", &[1], &[1], "float16", &["t"], json!(0), json!({"missing_value":0.1}))
            .array_meta("packed", &[1], &[1], "uint8", &["t"], json!(0), json!({"valid_range":[0,10],"scale_factor":2}))
            .array_meta("time", &[2], &[2], "int64", &["t"], json!(0), json!({"missing_value":99}))
            .chunk("half", &[0], 0x2e66u16.to_le_bytes().to_vec())
            .chunk("packed", &[0], vec![11])
            .chunk("time", &[0], [7i64, 99].into_iter().flat_map(i64::to_le_bytes).collect::<Vec<_>>())
            .build_memory();
        let h = crate::ZarrHierarchy::open(&store).await.unwrap();
        for name in ["half", "packed"] {
            assert!(read_coord_1d(&store, name, h.array(name).unwrap()).await.unwrap()[0].is_nan());
        }
        let axis = read_coord_1d_values(&store, "time", h.array("time").unwrap()).await.unwrap();
        let select = |label: &str| {
            let spec = crate::parse_sel_params(&[format!("t={label}")]).unwrap();
            crate::resolve_sel_indices_values(&spec[0], &axis, None)
        };
        assert!(select("99").is_err());
        assert_eq!(select("7").unwrap(), [0]);
        assert_eq!(axis.format_label(1, None), None);
    }

    #[tokio::test]
    async fn sharded_axis_reads_two_inner_chunks() {
        use serde_json::json;
        let meta = ArrayMeta::from_v3_value(&json!({"zarr_format":3,"node_type":"array","shape":[2],
            "data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},
            "codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[1],"codecs":["bytes"],
            "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_location":"end"}}]}))
        .unwrap();
        let mut shard = vec![10, 20];
        shard.extend([0u64, 1, 1, 1].into_iter().flat_map(u64::to_le_bytes));
        let mut store = crate::MemoryStore::new();
        store.insert("x/c/0", shard);
        assert_eq!(read_coord_1d(&store, "x", &meta).await.unwrap(), [10., 20.]);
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
        let store = crate::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta("latitude", &[2], &[2], "float64", &["latitude"], serde_json::json!("NaN"), serde_json::json!({"axis": "Y"}))
            .array_meta("longitude", &[2], &[2], "float64", &["longitude"], serde_json::json!("NaN"), serde_json::json!({"axis": "X"}))
            .array_meta("valid_time", &[2, 2], &[2, 2], "int64", &["init_time", "lead_time"], serde_json::json!(0), serde_json::json!({"standard_name": "time"}))
            .array_meta("curv_lat", &[2, 2], &[2, 2], "float64", &["latitude", "longitude"], serde_json::json!("NaN"), serde_json::json!({"standard_name": "latitude"}))
            .array_meta("curv_lon", &[2, 2], &[2, 2], "float64", &["latitude", "longitude"], serde_json::json!("NaN"), serde_json::json!({"standard_name": "longitude"}))
            .array_meta("temp", &[2, 2, 2, 2], &[1, 1, 2, 2], "float32", &["init_time", "lead_time", "latitude", "longitude"], serde_json::json!("NaN"), serde_json::json!({"coordinates": "valid_time"}))
            .array_meta("incomplete_curv", &[2, 2], &[2, 2], "float32", &["latitude", "longitude"], serde_json::json!("NaN"), serde_json::json!({"coordinates": "curv_lat"}))
            .array_meta("curv_var", &[2, 2], &[2, 2], "float32", &["latitude", "longitude"], serde_json::json!("NaN"), serde_json::json!({"coordinates": "curv_lat curv_lon"}))
            .build_memory();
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
        // Transposed [x=3, y=2] 2D coords while data array is [y=2, x=3]
        let mut store = crate::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta("lon2d", &[3, 2], &[3, 2], "float64", &["x", "y"], serde_json::json!("NaN"), serde_json::json!({"standard_name": "longitude"}))
            .array_meta("lat2d", &[3, 2], &[3, 2], "float64", &["x", "y"], serde_json::json!("NaN"), serde_json::json!({"standard_name": "latitude"}))
            .array_meta("sst", &[2, 3], &[2, 3], "float32", &["y", "x"], serde_json::json!("NaN"), serde_json::json!({"coordinates": "lat2d lon2d"}))
            .build_memory();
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

    #[test]
    fn rectilinear_cf_bounds_accept_pole_centers_and_ulp_edge_noise() {
        let axis = RectilinearAxis::from_centers("lat", &[-90.0, 0.0, 90.0])
            .unwrap()
            .with_bounds("lat", &[-90.0, -45.0, -45.0 + 1e-13, 45.0, 45.0, 90.0])
            .unwrap();
        assert_eq!(axis.coord_to_pixel(-90.0), 0.5);
        assert!(axis.coord_to_pixel(90.0).is_finite());
        assert!(axis.coord_to_pixel(-90.5).is_finite());
    }

    #[test]
    fn rectilinear_cf_bounds_reject_large_coordinate_gap() {
        let base = 1_000_000_000.0;
        let err = RectilinearAxis::from_centers("x", &[base + 0.05, base + 0.95])
            .unwrap()
            .with_bounds("x", &[base, base + 0.1, base + 0.9, base + 1.0])
            .unwrap_err();
        assert!(matches!(err, ZarrError::IrregularGrid { index: 1, .. }), "unexpected err: {err:?}");

        // Genuine ULP-level rounding noise at 1e9 with 0.1-wide cells is still accepted.
        let ok = RectilinearAxis::from_centers("x", &[base + 0.05, base + 0.15])
            .unwrap()
            .with_bounds("x", &[base, base + 0.1, base + 0.1 + 5e-7, base + 0.2]);
        assert!(ok.is_ok(), "expected ULP-level rounding noise to pass: {ok:?}");

        // Float32 bounds sharing an edge differing by 1 f32 ULP are accepted while real gaps fail.
        let edge_f32 = 0.0001_f32;
        let next_f32 = f32::from_bits(edge_f32.to_bits() + 1);
        let ok_f32 = RectilinearAxis::from_centers("x", &[0.00005, 0.00015])
            .unwrap()
            .with_bounds_with_dtype(
                "x",
                &[0.0, edge_f32 as f64, next_f32 as f64, 0.0002],
                SampleType::Float32,
            );
        assert!(ok_f32.is_ok(), "expected 1-ULP f32 bounds noise to pass: {ok_f32:?}");

        // Float16 bounds sharing an edge at zero differing by 1 f16 subnormal ULP are accepted.
        let sub_f16 = half::f16::from_bits(1).to_f64();
        let ok_f16 = RectilinearAxis::from_centers("x", &[-0.0005, 0.0005])
            .unwrap()
            .with_bounds_with_dtype("x", &[-0.001, 0.0, sub_f16, 0.001], SampleType::Float16);
        assert!(ok_f16.is_ok(), "expected 1-ULP f16 subnormal bounds noise to pass: {ok_f16:?}");
    }
}
